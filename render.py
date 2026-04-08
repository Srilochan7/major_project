"""
Render novel views from a trained NeRF checkpoint using test camera poses.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

import config as cfg
from train import load_nerf_checkpoint, render_rays_chunked
from utils.ray_utils import get_rays


def render_novel_views(
    ckpt_path: Path,
    max_frames: int | None = None,
    save_to_disk: bool = True,
) -> tuple[list[np.ndarray], str | None]:
    """
    Render test-set views from a checkpoint; optionally save PNGs and a GIF.

    Args:
        ckpt_path: Path to a .pt checkpoint.
        max_frames: If set, render at most this many test poses (from the start).
        save_to_disk: When True, write outputs/render_*.png and outputs/render.gif.

    Returns:
        frames: List of uint8 RGB images [H, W, 3].
        gif_path: Path to the GIF if saved, else None.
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
            f"Dataset not found at {test_json}. Please check the path."
        )

    try:
        with open(test_json, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(
            "Invalid dataset format. Expected Blender NeRF format."
        ) from e

    frames_meta = meta["frames"]
    if max_frames is not None:
        frames_meta = frames_meta[:max_frames]

    H, W = cfg.image_height, cfg.image_width
    cam_angle = float(meta["camera_angle_x"])
    focal = (W / 2.0) / np.tan(cam_angle / 2.0)

    if save_to_disk:
        os.makedirs(cfg.output_dir, exist_ok=True)

    dtype = torch.float32
    out_paths: list[str] = []
    rgb_frames: list[np.ndarray] = []

    for fi, frame in enumerate(frames_meta):
        pose = np.array(frame["transform_matrix"], dtype=np.float32)
        c2w = torch.tensor(pose, device=device, dtype=dtype)
        rays_o, rays_d = get_rays(H, W, float(focal), c2w)
        ro = rays_o.reshape(-1, 3)
        rd = rays_d.reshape(-1, 3)

        rgb_flat, _ = render_rays_chunked(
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
        rgb_map = rgb_flat.reshape(H, W, 3).clamp(0.0, 1.0).cpu()
        img = (rgb_map.numpy() * 255).astype('uint8')
        rgb_frames.append(img)
        if save_to_disk:
            outp = Path(cfg.output_dir) / f"render_{fi:03d}.png"
            imageio.imwrite(outp, img)
            out_paths.append(str(outp))

    gif_path_out: str | None = None
    if save_to_disk and out_paths:
        frames_read = [imageio.imread(p) for p in out_paths]
        gif_path = Path(cfg.output_dir) / "render.gif"
        imageio.mimsave(gif_path, frames_read, duration=0.1)
        gif_path_out = str(gif_path)

    return rgb_frames, gif_path_out


def main() -> None:
    """Load final weights, render all test poses, and save PNG frames plus a GIF."""
    ckpt_path = Path(cfg.checkpoint_dir) / "final.pt"
    render_novel_views(ckpt_path, max_frames=None, save_to_disk=True)
    print("Rendering complete. Saved to outputs/")


if __name__ == "__main__":
    main()
