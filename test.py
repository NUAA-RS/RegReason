import csv
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import config as cfg
from geomir.dataset import PairedImageDataset
from geomir.geometry import (
    build_similarity_matrix,
    decompose_similarity_matrix,
    safe_inverse,
    sample_random_similarity,
    warp_perspective,
)
from geomir.model import RECAP
from geomir.utils import (
    aepe_px, corner_error_px, load_checkpoint, psnr,
    save_visualization, seed_everything,
)


def get_device():
    if cfg.REQUIRE_CUDA and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required but unavailable.")
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{cfg.GPU_ID}")
        torch.cuda.set_device(device)
        print(f"Device: {device} | {torch.cuda.get_device_name(device)}")
        return device
    return torch.device("cpu")


def fixed_transform(b, h, w, device):
    a = torch.full((b,), float(cfg.TEST_FIXED_ANGLE), device=device)
    s = torch.full((b,), float(cfg.TEST_FIXED_SCALE), device=device)
    tx = torch.full((b,), float(cfg.TEST_FIXED_TX), device=device)
    ty = torch.full((b,), float(cfg.TEST_FIXED_TY), device=device)
    H = build_similarity_matrix(a, s, tx, ty, h, w)
    return H, {"angle": a, "scale": s, "tx": tx, "ty": ty}


def angle_abs_error(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def main():
    seed_everything(cfg.TEST_SEED)
    device = get_device()

    ds = PairedImageDataset(
        cfg.TEST_REF_DIR, cfg.TEST_MOV_DIR,
        cfg.REF_CHANNELS, cfg.MOV_CHANNELS, cfg.IMAGE_SIZE
    )
    ld = DataLoader(
        ds, batch_size=cfg.TEST_BATCH_SIZE, shuffle=False,
        num_workers=cfg.TEST_NUM_WORKERS, pin_memory=True
    )
    print(f"Test pairs: {len(ds)}")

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
    ckpt = load_checkpoint(cfg.CHECKPOINT_PATH, model, map_location=device)
    model.eval()
    print(f"Loaded checkpoint: {cfg.CHECKPOINT_PATH} (epoch {int(ckpt.get('epoch', -1))+1})")

    if cfg.USE_FIXED_TEST_TRANSFORM:
        print(
            f"Test mode: FIXED | angle={cfg.TEST_FIXED_ANGLE:.3f} deg | "
            f"tx={cfg.TEST_FIXED_TX:.3f}px | ty={cfg.TEST_FIXED_TY:.3f}px | "
            f"scale={cfg.TEST_FIXED_SCALE:.5f}"
        )
    else:
        print("Test mode: RANDOM")

    out_dir = Path(cfg.TEST_OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    vis_saved = 0
    gen = torch.Generator(device=device)
    gen.manual_seed(cfg.TEST_SEED)

    with torch.inference_mode():
        for batch in ld:
            ref = batch["ref"].to(device, dtype=torch.float32, non_blocking=True)
            mov = batch["mov"].to(device, dtype=torch.float32, non_blocking=True)
            names = batch["name"]
            b, _, h, w = mov.shape

            if cfg.USE_FIXED_TEST_TRANSFORM:
                Hpert, params = fixed_transform(b, h, w, device)
            else:
                Hpert, params = sample_random_similarity(
                    b, device, cfg.TEST_ROT_DEG, cfg.TEST_TRANS_PX,
                    cfg.TEST_SCALE_MIN, cfg.TEST_SCALE_MAX, h, w, generator=gen
                )

            mov_pert = warp_perspective(mov, Hpert, out_hw=(h, w), padding_mode="zeros")
            pred = model(ref, mov_pert, mov_orig=None)

            Hgt = safe_inverse(Hpert)
            gt = decompose_similarity_matrix(Hgt, h, w)
            aepe = aepe_px(pred["geom"]["H"], Hgt, h, w, cfg.AEPE_GRID_SIZE, reduction="none")
            ce = corner_error_px(pred["geom"]["H"], Hgt, h, w)
            p = psnr(pred["registered"], mov)

            for i in range(b):
                pa = pred["geom"]["angle"][i].float().item()
                ps = pred["geom"]["scale"][i].float().item()
                ptx = pred["geom"]["tx"][i].float().item()
                pty = pred["geom"]["ty"][i].float().item()
                gta = gt["angle"][i].item()
                gts = gt["scale"][i].item()
                gtx = gt["tx"][i].item()
                gty = gt["ty"][i].item()

                rows.append({
                    "name": str(names[i]),
                    "AEPE_px": aepe[i].item(),
                    "corner_error_px": ce[i].item(),
                    "angle_abs_error_deg": angle_abs_error(pa, gta),
                    "scale_abs_error": abs(ps - gts),
                    "translation_endpoint_error_px": math.hypot(ptx - gtx, pty - gty),
                    "PSNR_same_modality": p[i].item(),
                    "input_perturb_angle_deg": params["angle"][i].item(),
                    "input_perturb_scale": params["scale"][i].item(),
                    "input_perturb_tx_px": params["tx"][i].item(),
                    "input_perturb_ty_px": params["ty"][i].item(),
                    "pred_correction_angle_deg": pa,
                    "gt_correction_angle_deg": gta,
                    "pred_correction_scale": ps,
                    "gt_correction_scale": gts,
                    "pred_correction_tx_px": ptx,
                    "gt_correction_tx_px": gtx,
                    "pred_correction_ty_px": pty,
                    "gt_correction_ty_px": gty,
                    "coarse_tx_px": pred["geom"]["tx_coarse"][i].item(),
                    "coarse_ty_px": pred["geom"]["ty_coarse"][i].item(),
                    "residual_tx_px": pred["geom"]["tx_residual"][i].item(),
                    "residual_ty_px": pred["geom"]["ty_residual"][i].item(),
                    "confidence_rs": pred["geom"]["confidence_rs"][i].item(),
                    "confidence_coarse_t": pred["geom"]["confidence_coarse_t"][i].item(),
                    "confidence_fine_t": pred["geom"]["confidence_fine_t"][i].item(),
                    "confidence": pred["geom"]["confidence"][i].item(),
                    "angle_uncertainty_deg": pred["geom"]["angle_uncertainty_deg"][i].item(),
                    "log_scale_uncertainty": pred["geom"]["log_scale_uncertainty"][i].item(),
                    "coarse_translation_uncertainty_px": pred["geom"]["coarse_translation_uncertainty_px"][i].item(),
                    "fine_translation_uncertainty_px": pred["geom"]["fine_translation_uncertainty_px"][i].item(),
                })

                if vis_saved < cfg.SAVE_VIS_NUM:
                    save_visualization(
                        out_dir / "vis", str(names[i]), ref[i], mov_pert[i],
                        pred["registered"][i], mov[i]
                    )
                    vis_saved += 1

    csv_path = out_dir / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    def mean(key):
        return sum(float(r[key]) for r in rows) / len(rows)

    success = sum(float(r["AEPE_px"]) < cfg.TEST_SUCCESS_AEPE_PX for r in rows) / len(rows)
    print("\n================ Test Summary ================")
    print(f"N                          : {len(rows)}")
    print(f"AEPE                       : {mean('AEPE_px'):.4f} px")
    print(f"Corner error               : {mean('corner_error_px'):.4f} px")
    print(f"Angle MAE                  : {mean('angle_abs_error_deg'):.4f} deg")
    print(f"Scale MAE                  : {mean('scale_abs_error'):.6f}")
    print(f"Translation endpoint error : {mean('translation_endpoint_error_px'):.4f} px")
    print(f"Success (AEPE<{cfg.TEST_SUCCESS_AEPE_PX:g}px) : {100*success:.2f}%")
    print(f"Metrics saved to           : {csv_path}")


if __name__ == "__main__":
    main()
