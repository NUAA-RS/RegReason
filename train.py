from pathlib import Path
import math

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

import config as cfg
from geomir.dataset import PairedImageDataset
from geomir.geometry import (
    build_similarity_matrix,
    safe_inverse,
    sample_random_similarity,
    warp_perspective,
)
from geomir.losses import compute_losses
from geomir.model import RECAP
from geomir.utils import aepe_px, save_checkpoint, seed_everything


def get_device():
    if cfg.REQUIRE_CUDA and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required but torch.cuda.is_available() is False.")
    if torch.cuda.is_available():
        if cfg.GPU_ID >= torch.cuda.device_count():
            raise RuntimeError(f"GPU_ID={cfg.GPU_ID}, visible GPUs={torch.cuda.device_count()}")
        device = torch.device(f"cuda:{cfg.GPU_ID}")
        torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark = bool(cfg.CUDNN_BENCHMARK)
        print(f"Device: {device} | {torch.cuda.get_device_name(device)}")
        return device
    print("Device: cpu")
    return torch.device("cpu")


def train_ranges(epoch):
    if not cfg.USE_CURRICULUM:
        return dict(
            rot=cfg.TRAIN_ROT_DEG,
            trans=cfg.TRAIN_TRANS_PX,
            smin=cfg.TRAIN_SCALE_MIN,
            smax=cfg.TRAIN_SCALE_MAX,
        )
    ratio = (epoch + 1) / float(cfg.EPOCHS)
    for upper, rot, trans, smin, smax in cfg.TRAIN_CURRICULUM:
        if ratio <= upper:
            return dict(rot=rot, trans=trans, smin=smin, smax=smax)
    raise RuntimeError("TRAIN_CURRICULUM does not cover the full epoch range.")


def val_ranges():
    return dict(
        rot=cfg.VAL_ROT_DEG,
        trans=cfg.VAL_TRANS_PX,
        smin=cfg.VAL_SCALE_MIN,
        smax=cfg.VAL_SCALE_MAX,
    )


def fixed_val_transform(batch, height, width, device):
    """Build one explicit validation perturbation shared by all samples.

    The same (angle, scale, tx, ty) is used for every validation image and
    every validation epoch. Geometry is constructed by the same
    build_similarity_matrix() function used elsewhere in the project.
    """
    angle = torch.full(
        (batch,), float(cfg.VAL_FIXED_ANGLE), device=device, dtype=torch.float32
    )
    scale = torch.full(
        (batch,), float(cfg.VAL_FIXED_SCALE), device=device, dtype=torch.float32
    )
    tx = torch.full(
        (batch,), float(cfg.VAL_FIXED_TX), device=device, dtype=torch.float32
    )
    ty = torch.full(
        (batch,), float(cfg.VAL_FIXED_TY), device=device, dtype=torch.float32
    )
    H = build_similarity_matrix(angle, scale, tx, ty, height, width)
    return H, {"angle": angle, "scale": scale, "tx": tx, "ty": ty}


def lr_for_epoch(epoch_1based):
    """Learning rate used by one epoch.

    Epoch 1..LR_CONSTANT_EPOCHS:
        keep the base learning rate unchanged.

    Remaining epochs:
        cosine decay from LEARNING_RATE to MIN_LR.

    For the default 20 + 180 schedule:
        epochs 1-20   : 2e-4
        epochs 21-200 : cosine decay to 1e-6
    """
    base_lr = float(cfg.LEARNING_RATE)
    min_lr = float(cfg.MIN_LR)
    constant_epochs = int(cfg.LR_CONSTANT_EPOCHS)
    cosine_epochs = int(cfg.LR_COSINE_EPOCHS)

    if epoch_1based <= constant_epochs:
        return base_lr

    decay_step = epoch_1based - constant_epochs  # 1..cosine_epochs
    decay_step = min(max(decay_step, 1), cosine_epochs)

    # progress: epoch 21 -> 1/180, epoch 200 -> 1.0
    progress = decay_step / float(cosine_epochs)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def set_learning_rate(optimizer, lr):
    for group in optimizer.param_groups:
        group["lr"] = float(lr)


def _finite_loss_dict(losses):
    return all(torch.isfinite(v.detach()).all().item() for v in losses.values())


def _loss_snapshot(losses):
    out = {}
    for k, v in losses.items():
        x = v.detach().float()
        out[k] = float(x.mean()) if torch.isfinite(x).all() else float("nan")
    return out


def run_epoch(model, loader, optimizer, scaler, device, epoch, train=True):
    model.train(train)
    meter = {}
    n_samples = 0

    ranges = train_ranges(epoch) if train else val_ranges()
    perturb_generator = None
    if (not train) and (not cfg.USE_FIXED_VAL_TRANSFORM):
        # Re-create the generator with the same seed at every validation epoch,
        # giving a reproducible random perturbation sequence.
        perturb_generator = torch.Generator(device=device)
        perturb_generator.manual_seed(cfg.VAL_PERTURB_SEED)

    skipped_nonfinite = 0
    for batch_idx, batch in enumerate(loader):
        ref = batch["ref"].to(device, non_blocking=True)
        mov = batch["mov"].to(device, non_blocking=True)
        b, _, h, w = mov.shape

        if (not train) and cfg.USE_FIXED_VAL_TRANSFORM:
            # Strict fixed-validation mode: every image, every epoch receives
            # exactly the same user-defined similarity transform.
            Hpert, _ = fixed_val_transform(b, h, w, device)
        else:
            Hpert, _ = sample_random_similarity(
                b, device, ranges["rot"], ranges["trans"],
                ranges["smin"], ranges["smax"], h, w,
                generator=perturb_generator,
                integer_rot_trans=(train and cfg.TRAIN_INTEGER_ROT_TRANS),
            )

        # Keep perturbation/equivariance boundary handling consistent.
        mov_pert = warp_perspective(mov, Hpert, padding_mode="zeros")

        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx, torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=(cfg.USE_AMP and device.type == "cuda"),
        ):
            out = model(ref, mov_pert, mov_orig=mov)
            losses = compute_losses(
                out, mov, Hpert, cfg.LOSS_WEIGHTS,
                endpoint_grid_size=cfg.ENDPOINT_GRID_SIZE,
            )

        if not _finite_loss_dict(losses):
            snap = _loss_snapshot(losses)
            names = batch.get("name", ["?"])
            msg = (
                f"[Non-finite] {'train' if train else 'val'} epoch={epoch+1} "
                f"batch={batch_idx} names={list(names)} losses={snap}"
            )
            if train:
                print(msg + " -> batch skipped")
                optimizer.zero_grad(set_to_none=True)
                skipped_nonfinite += 1
                continue
            raise FloatingPointError(msg)

        if train:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(losses["total"]).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()
            else:
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
                optimizer.step()

        with torch.no_grad():
            H_gt_corr = safe_inverse(Hpert)
            aepe = aepe_px(
                out["geom"]["H"], H_gt_corr, h, w, cfg.AEPE_GRID_SIZE, reduction="none"
            )

        for k, v in losses.items():
            meter[k] = meter.get(k, 0.0) + float(v.detach()) * b
        meter["aepe"] = meter.get("aepe", 0.0) + float(aepe.sum())
        n_samples += b

    result = {k: v / max(1, n_samples) for k, v in meter.items()}
    result["skipped_nonfinite_batches"] = skipped_nonfinite
    return result


def main():
    seed_everything(cfg.SEED)
    device = get_device()

    expected_epochs = int(cfg.LR_CONSTANT_EPOCHS) + int(cfg.LR_COSINE_EPOCHS)
    if int(cfg.EPOCHS) != expected_epochs:
        raise ValueError(
            f"EPOCHS={cfg.EPOCHS}, but LR_CONSTANT_EPOCHS + LR_COSINE_EPOCHS "
            f"= {expected_epochs}. Keep them consistent."
        )

    train_ds = PairedImageDataset(
        cfg.TRAIN_REF_DIR, cfg.TRAIN_MOV_DIR,
        cfg.REF_CHANNELS, cfg.MOV_CHANNELS, cfg.IMAGE_SIZE
    )
    val_ds = PairedImageDataset(
        cfg.VAL_REF_DIR, cfg.VAL_MOV_DIR,
        cfg.REF_CHANNELS, cfg.MOV_CHANNELS, cfg.IMAGE_SIZE
    )
    print(f"Train pairs: {len(train_ds)} | Val pairs: {len(val_ds)}")
    print(f"Training perturbation mode: {'CURRICULUM' if cfg.USE_CURRICULUM else 'FIXED RANGE'}")
    if cfg.USE_FIXED_VAL_TRANSFORM:
        print(
            f"Validation perturbation mode: FIXED | "
            f"angle={cfg.VAL_FIXED_ANGLE:.3f} deg | "
            f"scale={cfg.VAL_FIXED_SCALE:.5f} | "
            f"tx={cfg.VAL_FIXED_TX:.3f}px | ty={cfg.VAL_FIXED_TY:.3f}px"
        )
    else:
        print(
            f"Validation perturbation mode: REPRODUCIBLE RANDOM | "
            f"rot=±{cfg.VAL_ROT_DEG:.3f} deg | trans=±{cfg.VAL_TRANS_PX:.3f}px | "
            f"scale=[{cfg.VAL_SCALE_MIN:.5f}, {cfg.VAL_SCALE_MAX:.5f}] | "
            f"seed={cfg.VAL_PERTURB_SEED}"
        )
    print(
        f"LR schedule: epochs 1-{cfg.LR_CONSTANT_EPOCHS} constant at "
        f"{cfg.LEARNING_RATE:.2e}; epochs {cfg.LR_CONSTANT_EPOCHS + 1}-{cfg.EPOCHS} "
        f"cosine decay to {cfg.MIN_LR:.2e}."
    )

    train_ld = DataLoader(
        train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True,
        num_workers=cfg.NUM_WORKERS, pin_memory=True, drop_last=True
    )
    val_ld = DataLoader(
        val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
        num_workers=cfg.NUM_WORKERS, pin_memory=True
    )

    model = RECAP(
        cfg.REF_CHANNELS,
        cfg.MOV_CHANNELS,
        angle_candidates=cfg.ANGLE_CANDIDATES,
        scale_candidates=cfg.SCALE_CANDIDATES,
        rs_beta=cfg.RS_BETA,
        coarse_trans_beta=cfg.COARSE_TRANS_BETA,
        fine_trans_beta=cfg.FINE_TRANS_BETA,
        fine_radius_p2=cfg.FINE_RADIUS_P2,
        reason_ch=cfg.IGR_REASON_CHANNELS,
        phase_corr_hann=cfg.PHASE_CORR_HANN,
        phase_corr_zero_mean=cfg.PHASE_CORR_ZERO_MEAN,
    ).to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=cfg.LEARNING_RATE,
        weight_decay=cfg.WEIGHT_DECAY,
    )
    scaler = (
        torch.amp.GradScaler("cuda", enabled=True)
        if cfg.USE_AMP and device.type == "cuda" else None
    )

    out_dir = Path(cfg.OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "training_log.csv"

    keys = ["total", "mod", "equiv", "rel", "endpoint", "corner", "align", "recon"]
    header = ["epoch", "lr_used"] + [f"train_{k}" for k in keys] + [f"val_{k}" for k in keys] + ["val_aepe_px"]
    log_path.write_text(",".join(header) + "\n", encoding="utf-8")

    best_aepe = float("inf")

    for epoch in range(cfg.EPOCHS):
        epoch_1based = epoch + 1

        # Set LR BEFORE training this epoch, so the logged LR is exactly the LR used.
        lr_used = lr_for_epoch(epoch_1based)
        set_learning_rate(optimizer, lr_used)

        tr = run_epoch(model, train_ld, optimizer, scaler, device, epoch, train=True)
        va = run_epoch(model, val_ld, optimizer, scaler, device, epoch, train=False)

        print(
            f"Epoch {epoch_1based:03d}/{cfg.EPOCHS} | lr={lr_used:.3e} | "
            f"train={tr['total']:.4f} | val={va['total']:.4f} | "
            f"AEPE={va['aepe']:.3f}px | endpoint={va['endpoint']:.5f} | "
            f"corner={va['corner']:.5f} | mod={va['mod']:.4f} | "
            f"equiv={va['equiv']:.4f} | rel={va['rel']:.4f} | "
            f"align={va['align']:.4f} | recon={va['recon']:.4f} | "
            f"skipped={int(tr.get('skipped_nonfinite_batches', 0))}"
        )

        row = [epoch_1based, lr_used] + [tr[k] for k in keys] + [va[k] for k in keys] + [va["aepe"]]
        with log_path.open("a", encoding="utf-8") as f:
            f.write(",".join(str(x) for x in row) + "\n")

        is_best = va["aepe"] < best_aepe
        if is_best:
            best_aepe = va["aepe"]

        extra = {
            "val": va,
            "best_metric": "AEPE_px",
            "best_aepe_so_far": best_aepe,
            "model_name": "RECAP",
            "validation_transform": {
                "mode": "fixed" if cfg.USE_FIXED_VAL_TRANSFORM else "reproducible_random",
                "angle_deg": float(cfg.VAL_FIXED_ANGLE) if cfg.USE_FIXED_VAL_TRANSFORM else None,
                "scale": float(cfg.VAL_FIXED_SCALE) if cfg.USE_FIXED_VAL_TRANSFORM else None,
                "tx_px": float(cfg.VAL_FIXED_TX) if cfg.USE_FIXED_VAL_TRANSFORM else None,
                "ty_px": float(cfg.VAL_FIXED_TY) if cfg.USE_FIXED_VAL_TRANSFORM else None,
                "seed": None if cfg.USE_FIXED_VAL_TRANSFORM else int(cfg.VAL_PERTURB_SEED),
            },
            "lr_used": lr_used,
            "lr_schedule": {
                "type": "constant_then_cosine_to_min_lr",
                "constant_epochs": int(cfg.LR_CONSTANT_EPOCHS),
                "cosine_epochs": int(cfg.LR_COSINE_EPOCHS),
                "base_lr": float(cfg.LEARNING_RATE),
                "min_lr": float(cfg.MIN_LR),
            },
        }

        save_checkpoint(out_dir / "last.pt", model, optimizer, epoch, extra)

        if is_best:
            save_checkpoint(out_dir / "best_aepe.pt", model, optimizer, epoch, extra)
            save_checkpoint(out_dir / "best.pt", model, optimizer, epoch, extra)
            print(f"  >>> New best AEPE: {best_aepe:.3f}px. Saved best_aepe.pt")

    print(f"Training finished. Best validation AEPE = {best_aepe:.3f}px")
    print(f"Best checkpoint: {out_dir / 'best_aepe.pt'}")
    print(f"Final training LR: {optimizer.param_groups[0]['lr']:.3e}")


if __name__ == "__main__":
    main()
