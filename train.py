"""
Train a NeRF model on Blender synthetic data: load rays, optimize MSE, save checkpoints.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

import config as cfg
from models.nerf_model import NeRFModel
from utils.encoding import PositionalEncoder
from utils.ray_utils import get_rays, sample_points_along_ray
from utils.rendering import render_volume


def apply_config_overrides(overrides: dict[str, Any] | None) -> None:
    """
    Mutate `config` module attributes for GUI or CLI runs.

    Args:
        overrides: Keys matching cfg attribute names and new values.
    """
    if not overrides:
        return
    for k, v in overrides.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)


def _resolve_blender_image_path(base: Path, file_path: str) -> Path | None:
    """
    Map a Blender ``file_path`` string to an existing image file on disk.

    Official NeRF synthetic data often lists paths like ``./train/r_0`` while the
    real file is ``train/r_0.png``. This tries the path as given, then adds common
    extensions, and checks ``train/`` / ``val/`` / ``test/`` — it does **not**
    move files to ``dataset_root/r_0`` (which would ignore the ``train/`` folder).

    Args:
        base: Directory containing ``transforms_*.json``.
        file_path: ``frame['file_path']`` from the JSON.

    Returns:
        Path to an existing file, or None if no candidate exists.
    """
    rel = file_path.strip().lstrip("./").replace("\\", "/")
    if not rel:
        return None

    candidates: list[Path] = []
    p = base / rel
    candidates.append(p)
    if p.suffix == "":
        for ext in (".png", ".PNG", ".jpg", ".jpeg"):
            candidates.append(p.with_suffix(ext))

    bn = Path(rel).name
    stem = Path(rel).stem
    for sub in ("train", "val", "test"):
        candidates.append(base / sub / bn)
        if not bn.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):
            candidates.append(base / sub / f"{stem}.png")
            candidates.append(base / sub / f"{stem}.PNG")

    seen: set[str] = set()
    for c in candidates:
        try:
            key = str(c.resolve())
        except OSError:
            key = str(c)
        if key in seen:
            continue
        seen.add(key)
        if c.is_file():
            return c
    return None


def load_blender_split(
    json_path: Path,
    image_hw: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Load one Blender NeRF JSON split: RGB images, camera poses, and focal length.

    Args:
        json_path: Path to transforms_*.json.
        image_hw: Target (height, width) for resizing.

    Returns:
        images: Float array [N, H, W, 3] in [0, 1].
        poses: Camera-to-world matrices [N, 4, 4].
        focal: Pinhole focal length in pixels.
    """
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(
            "Invalid dataset format. Expected Blender NeRF format."
        ) from e

    if "camera_angle_x" not in meta or "frames" not in meta:
        raise ValueError("Invalid dataset format. Expected Blender NeRF format.")

    H, W = image_hw
    cam_angle = float(meta["camera_angle_x"])
    focal = (W / 2.0) / np.tan(cam_angle / 2.0)

    base = json_path.parent
    images_list: list[np.ndarray] = []
    poses_list: list[np.ndarray] = []

    for frame in meta["frames"]:
        rel = frame["file_path"]
        img_path = _resolve_blender_image_path(base, rel)
        if img_path is None:
            warnings.warn(
                f"Skipping missing image for file_path={rel!r} under {base}. "
                "Expected e.g. train/r_0.png next to transforms JSON."
            )
            continue
        try:
            bgr = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
            if bgr is None:
                warnings.warn(f"Skipping missing or unreadable image: {img_path}")
                continue
            if bgr.ndim == 2:
                bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
            if bgr.shape[2] == 4:
                bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
            images_list.append(rgb.astype(np.float32) / 255.0)
        except OSError as e:
            warnings.warn(f"Skipping image {img_path}: {e}")
            continue

        pose = np.array(frame["transform_matrix"], dtype=np.float32)
        poses_list.append(pose)

    if len(images_list) == 0:
        raise ValueError(
            f"No images could be loaded from {json_path}. "
            "Ensure file_path entries match files on disk (e.g. train/r_0.png next to the JSON)."
        )

    images = np.stack(images_list, axis=0)
    poses = np.stack(poses_list, axis=0)
    return images, poses, float(focal)


class BlenderDataset:
    """
    Flatten all training rays and target colors from Blender NeRF train split.
    """

    def __init__(
        self,
        dataset_root: Path,
        image_hw: tuple[int, int],
        device: torch.device,
        split: str = "train",
    ) -> None:
        """
        Args:
            dataset_root: Folder containing transforms_*.json and image subfolders.
            image_hw: (H, W) target resolution.
            device: Torch device for ray tensors.
            split: One of 'train', 'val', 'test' (selects transforms JSON).
        """
        json_name = f"transforms_{split}.json"
        json_path = dataset_root / json_name
        if not json_path.is_file():
            raise FileNotFoundError(
                f"Dataset not found at {dataset_root}. Please check the path."
            )

        images, poses, focal = load_blender_split(json_path, image_hw)
        H, W = image_hw
        dtype = torch.float32

        ro_chunks: list[torch.Tensor] = []
        rd_chunks: list[torch.Tensor] = []
        rgb_chunks: list[torch.Tensor] = []

        for i in range(images.shape[0]):
            c2w = torch.tensor(poses[i], dtype=dtype, device=device)
            rays_o, rays_d = get_rays(H, W, focal, c2w)
            img = torch.tensor(images[i], dtype=dtype, device=device)
            ro_chunks.append(rays_o.reshape(-1, 3))
            rd_chunks.append(rays_d.reshape(-1, 3))
            rgb_chunks.append(img.reshape(-1, 3))

        self.rays_o = torch.cat(ro_chunks, dim=0)
        self.rays_d = torch.cat(rd_chunks, dim=0)
        self.target_rgb = torch.cat(rgb_chunks, dim=0)
        self.focal = focal

    def __len__(self) -> int:
        return int(self.rays_o.shape[0])


def train_one_batch(
    model: nn.Module,
    pos_enc: PositionalEncoder,
    dir_enc: PositionalEncoder,
    rays_o_b: torch.Tensor,
    rays_d_b: torch.Tensor,
    target_b: torch.Tensor,
    near: float,
    far: float,
    num_samples: int,
    pos_scale: float,
) -> torch.Tensor:
    """
    Run one optimization step on a batch of rays (coarse sampling only).

    Returns:
        Scalar MSE loss.
    """
    device = rays_o_b.device
    pts, t_vals = sample_points_along_ray(
        rays_o_b, rays_d_b, near, far, num_samples
    )
    n_rays, n_s, _ = pts.shape
    pts_flat = pts.reshape(-1, 3) / pos_scale
    dirs_flat = rays_d_b[:, None, :].expand(-1, n_s, -1).reshape(-1, 3)

    enc_p = pos_enc(pts_flat)
    enc_d = dir_enc(dirs_flat)
    rgb_s, sig_s = model(enc_p, enc_d)
    rgb_s = rgb_s.view(n_rays, n_s, 3)
    sig_s = sig_s.view(n_rays, n_s, 1)

    pred_rgb, _, _ = render_volume(rgb_s, sig_s, t_vals, rays_d_b)
    loss = torch.mean((pred_rgb - target_b) ** 2)
    return loss


def run_training(
    overrides: dict[str, Any] | None = None,
    resume_path: str | None = None,
    log_callback: Callable[[str], None] | None = None,
    epoch_callback: Callable[[int, float, list[tuple[int, float]]], None] | None = None,
) -> None:
    """
    Full training loop with checkpointing and optional GUI callbacks.

    Args:
        overrides: Optional config overrides (dataset path, epochs, etc.).
        resume_path: Path to a checkpoint to resume from.
        log_callback: Receives log lines (e.g. loss prints).
        epoch_callback: Called as (epoch_index, mean_epoch_loss, loss_history).
    """
    apply_config_overrides(overrides)

    device = torch.device(cfg.device)
    dataset_root = Path(cfg.dataset_path)
    H, W = cfg.image_height, cfg.image_width

    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    os.makedirs(cfg.output_dir, exist_ok=True)

    def log(msg: str) -> None:
        print(msg)
        if log_callback:
            log_callback(msg)

    ds = BlenderDataset(dataset_root, (H, W), device, split="train")

    rays_o = ds.rays_o
    rays_d = ds.rays_d
    target_rgb = ds.target_rgb
    n_rays = rays_o.shape[0]

    pos_enc = PositionalEncoder(3, cfg.pos_encode_dims).to(device)
    dir_enc = PositionalEncoder(3, cfg.dir_encode_dims).to(device)
    model = NeRFModel(pos_enc.output_dim, dir_enc.output_dim).to(device)

    optimizer = torch.optim.Adam(
        list(model.parameters())
        + list(pos_enc.parameters())
        + list(dir_enc.parameters()),
        lr=cfg.learning_rate,
    )

    start_epoch = 0
    loss_history: list[tuple[int, float]] = []
    global_step = 0

    if resume_path and Path(resume_path).is_file():
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        pos_enc.load_state_dict(ckpt["pos_enc_state_dict"])
        dir_enc.load_state_dict(ckpt["dir_enc_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        loss_history = ckpt.get("loss_history", [])
        global_step = ckpt.get("global_step", 0)
        log(f"Resumed from {resume_path} at epoch {start_epoch}")

    pos_scale = float(cfg.pos_world_scale)
    oom_fallback_done = False
    final_epoch_index = start_epoch - 1

    for epoch in range(start_epoch, cfg.num_epochs):
        if cfg.training_stop_event.is_set():
            log("Training stopped by user.")
            break

        perm = torch.randperm(n_rays, device=rays_o.device)
        epoch_losses: list[float] = []
        epoch_start = time.time()

        num_batches = (n_rays + cfg.batch_size - 1) // cfg.batch_size
        pbar = tqdm(
            range(0, n_rays, cfg.batch_size),
            desc=f"Epoch {epoch + 1}/{cfg.num_epochs}",
            total=num_batches,
            unit="batch",
            leave=True,
        )

        for bi, i in enumerate(pbar):
            if cfg.training_stop_event.is_set():
                log("Training stopped by user.")
                break

            idx = perm[i : i + cfg.batch_size]
            ro = rays_o[idx]
            rd = rays_d[idx]
            tg = target_rgb[idx]

            optimizer.zero_grad(set_to_none=True)

            try:
                loss = train_one_batch(
                    model,
                    pos_enc,
                    dir_enc,
                    ro,
                    rd,
                    tg,
                    cfg.near,
                    cfg.far,
                    cfg.num_samples_coarse,
                    pos_scale,
                )
                loss.backward()
                optimizer.step()
            except RuntimeError as e:
                err = str(e).lower()
                if "out of memory" in err and device.type == "cuda" and not oom_fallback_done:
                    warnings.warn(
                        "CUDA out of memory — falling back to CPU. Training will be slower."
                    )
                    device = torch.device("cpu")
                    cfg.device = "cpu"
                    model = model.cpu()
                    pos_enc = pos_enc.cpu()
                    dir_enc = dir_enc.cpu()
                    rays_o = rays_o.cpu()
                    rays_d = rays_d.cpu()
                    target_rgb = target_rgb.cpu()
                    optimizer = torch.optim.Adam(
                        list(model.parameters())
                        + list(pos_enc.parameters())
                        + list(dir_enc.parameters()),
                        lr=cfg.learning_rate,
                    )
                    oom_fallback_done = True
                    torch.cuda.empty_cache()
                    loss = train_one_batch(
                        model,
                        pos_enc,
                        dir_enc,
                        ro.cpu(),
                        rd.cpu(),
                        tg.cpu(),
                        cfg.near,
                        cfg.far,
                        cfg.num_samples_coarse,
                        pos_scale,
                    )
                    loss.backward()
                    optimizer.step()
                else:
                    raise

            loss_val = float(loss.detach().cpu())
            epoch_losses.append(loss_val)
            global_step += 1

            if global_step % cfg.log_every == 0:
                line = f"epoch={epoch + 1} step={global_step} loss={loss_val:.6f}"
                log(line)

            pbar.set_postfix(loss=f"{loss_val:.4f}")

        if cfg.training_stop_event.is_set():
            break

        mean_ep = float(np.mean(epoch_losses)) if epoch_losses else 0.0
        elapsed = time.time() - epoch_start
        rem_epochs = max(0, cfg.num_epochs - epoch - 1)
        log(
            f"Epoch {epoch + 1} mean loss={mean_ep:.6f} | epoch time={elapsed:.1f}s | "
            f"est. time for remaining epochs ~ {elapsed * rem_epochs:.0f}s"
        )
        loss_history.append((epoch + 1, mean_ep))
        if epoch_callback:
            epoch_callback(epoch + 1, mean_ep, list(loss_history))

        final_epoch_index = epoch

        if (epoch + 1) % cfg.save_every == 0 or (epoch + 1) == cfg.num_epochs:
            ckpt_path = Path(cfg.checkpoint_dir) / f"checkpoint_epoch_{epoch + 1:04d}.pt"
            state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "pos_enc_state_dict": pos_enc.state_dict(),
                "dir_enc_state_dict": dir_enc.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": mean_ep,
                "loss_history": loss_history,
                "global_step": global_step,
            }
            torch.save(state, ckpt_path)
            torch.save(state, Path(cfg.checkpoint_dir) / "latest.pt")
            log(f"Saved checkpoint {ckpt_path}")

    final_state = {
        "epoch": final_epoch_index,
        "model_state_dict": model.state_dict(),
        "pos_enc_state_dict": pos_enc.state_dict(),
        "dir_enc_state_dict": dir_enc.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss_history[-1][1] if loss_history else 0.0,
        "loss_history": loss_history,
        "global_step": global_step,
    }
    torch.save(final_state, Path(cfg.checkpoint_dir) / "final.pt")
    torch.save(final_state, Path(cfg.checkpoint_dir) / "latest.pt")
    log("Saved final checkpoint to checkpoints/final.pt")


@torch.no_grad()
def render_rays_chunked(
    model: nn.Module,
    pos_enc: PositionalEncoder,
    dir_enc: PositionalEncoder,
    rays_o: torch.Tensor,
    rays_d: torch.Tensor,
    near: float,
    far: float,
    num_samples: int,
    chunk: int,
    pos_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Volume-render a set of rays in chunks for memory safety.

    Returns:
        rgb_map [N, 3], depth_map [N].
    """
    if pos_scale is None:
        pos_scale = float(cfg.pos_world_scale)
    n = rays_o.shape[0]
    out_rgb: list[torch.Tensor] = []
    out_depth: list[torch.Tensor] = []
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        ro = rays_o[s:e]
        rd = rays_d[s:e]
        pts, t_vals = sample_points_along_ray(ro, rd, near, far, num_samples)
        n_r, n_s, _ = pts.shape
        pts_flat = pts.reshape(-1, 3) / pos_scale
        dirs_flat = rd[:, None, :].expand(-1, n_s, -1).reshape(-1, 3)
        enc_p = pos_enc(pts_flat)
        enc_d = dir_enc(dirs_flat)
        rgb_s, sig_s = model(enc_p, enc_d)
        rgb_s = rgb_s.view(n_r, n_s, 3)
        sig_s = sig_s.view(n_r, n_s, 1)
        pred_rgb, pred_depth, _ = render_volume(rgb_s, sig_s, t_vals, rd)
        out_rgb.append(pred_rgb)
        out_depth.append(pred_depth)
    return torch.cat(out_rgb, dim=0), torch.cat(out_depth, dim=0)


def load_nerf_checkpoint(
    ckpt_path: Path, map_device: torch.device | None = None
) -> tuple[NeRFModel, PositionalEncoder, PositionalEncoder, dict[str, Any]]:
    """
    Load model and encoders from a training checkpoint file.
    """
    if map_device is None:
        map_device = torch.device(cfg.device)
    ckpt = torch.load(ckpt_path, map_location=map_device)
    pos_enc = PositionalEncoder(3, cfg.pos_encode_dims).to(map_device)
    dir_enc = PositionalEncoder(3, cfg.dir_encode_dims).to(map_device)
    model = NeRFModel(pos_enc.output_dim, dir_enc.output_dim).to(map_device)
    model.load_state_dict(ckpt["model_state_dict"])
    pos_enc.load_state_dict(ckpt["pos_enc_state_dict"])
    dir_enc.load_state_dict(ckpt["dir_enc_state_dict"])
    model.eval()
    pos_enc.eval()
    dir_enc.eval()
    return model, pos_enc, dir_enc, ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NeRF on Blender synthetic data.")
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume training.",
    )
    args = parser.parse_args()
    run_training(resume_path=args.resume)


if __name__ == "__main__":
    main()
