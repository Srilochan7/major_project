"""
Evaluate NeRF quality on the Blender test split: PSNR, SSIM, and side-by-side comparisons.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim

import config as cfg
from train import load_blender_split, load_nerf_checkpoint, render_rays_chunked
from utils.ray_utils import get_rays


def run_evaluation(
    ckpt_path: Path,
) -> tuple[list[list[float | int]], float, float, list[np.ndarray]]:
    """
    Compute per-image PSNR/SSIM and side-by-side comparison images.

    Args:
        ckpt_path: Checkpoint file to load.

    Returns:
        rows: Rows for a table [index, psnr, ssim].
        mean_psnr: Average PSNR.
        mean_ssim: Average SSIM.
        comparisons: RGB uint8 side-by-side images (GT | pred).
    """
    device = torch.device(cfg.device)
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            "No checkpoint found. Please train the model first."
        )

    model, pos_enc, dir_enc, _ = load_nerf_checkpoint(ckpt_path, map_device=device)

    dataset_root = Path(cfg.dataset_path)
    test_json = dataset_root / "transforms_test.json"
    if not test_json.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_root}. Please check the path."
        )

    H, W = cfg.image_height, cfg.image_width
    images, poses, focal = load_blender_split(test_json, (H, W))

    os.makedirs(cfg.output_dir, exist_ok=True)

    rows: list[list[float | int]] = []
    psnrs: list[float] = []
    ssims: list[float] = []
    comparisons: list[np.ndarray] = []
    dtype = torch.float32

    for i in range(images.shape[0]):
        c2w = torch.tensor(poses[i], device=device, dtype=dtype)
        rays_o, rays_d = get_rays(H, W, focal, c2w)
        ro = rays_o.reshape(-1, 3)
        rd = rays_d.reshape(-1, 3)

        with torch.no_grad():
            pred_flat, _ = render_rays_chunked(
                model,
                pos_enc,
                dir_enc,
                ro,
                rd,
                cfg.near,
                cfg.far,
                cfg.num_samples_coarse,
                cfg.render_ray_chunk,
            )

        pred = pred_flat.reshape(H, W, 3).clamp(0.0, 1.0).cpu().numpy()
        gt = images[i]

        mse = float(np.mean((pred - gt) ** 2))
        if mse <= 0:
            psnr = 99.0
        else:
            psnr = float(10.0 * np.log10(1.0 / mse))
        psnrs.append(psnr)

        ssim_val = float(
            ssim(
                gt,
                pred,
                data_range=1.0,
                channel_axis=-1,
            )
        )
        ssims.append(ssim_val)

        pred_u8 = (pred * 255.0).astype(np.uint8)
        gt_u8 = (gt * 255.0).astype(np.uint8)
        side = np.concatenate([gt_u8, pred_u8], axis=1)
        comparisons.append(side)

        rows.append([i, psnr, ssim_val])

        side_bgr = cv2.cvtColor(side, cv2.COLOR_RGB2BGR)
        out_p = Path(cfg.output_dir) / f"comparison_{i:03d}.png"
        cv2.imwrite(str(out_p), side_bgr)

    mean_psnr = float(np.mean(psnrs)) if psnrs else 0.0
    mean_ssim = float(np.mean(ssims)) if ssims else 0.0
    return rows, mean_psnr, mean_ssim, comparisons


def main() -> None:
    """Compute average PSNR/SSIM on the test set and save comparison images."""
    ckpt_path = Path(cfg.checkpoint_dir) / "final.pt"
    _, mean_psnr, mean_ssim, _ = run_evaluation(ckpt_path)
    print(f"Average PSNR: {mean_psnr:.4f}")
    print(f"Average SSIM: {mean_ssim:.4f}")


if __name__ == "__main__":
    main()
