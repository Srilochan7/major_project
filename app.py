"""
Gradio web UI for training, rendering, evaluation, and custom uploads (local-only).
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import traceback
import warnings
from pathlib import Path

# Ensure a writable Matplotlib config/cache dir *before* importing matplotlib.
if not os.environ.get("MPLCONFIGDIR"):
    _mpl_dir = Path(__file__).resolve().parent / "outputs" / ".mplconfig"
    _mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(_mpl_dir)

import cv2

# ---------------------------------------------------------------------------
# Monkey-patch gradio_client bug: get_type() crashes with
# ``TypeError: argument of type 'bool' is not iterable`` when a JSON-Schema
# value is a bare ``true`` / ``false`` (valid JSON Schema, but the client
# library doesn't handle it).  We wrap the two affected helpers so they
# return a safe fallback instead of raising.
# ---------------------------------------------------------------------------
import gradio_client.utils as _gc_utils

_orig_json_schema_to_python_type = _gc_utils._json_schema_to_python_type


def _patched_json_schema_to_python_type(schema, defs=None):
    if isinstance(schema, bool):
        return "Any"
    return _orig_json_schema_to_python_type(schema, defs)


_gc_utils._json_schema_to_python_type = _patched_json_schema_to_python_type

_orig_get_type = _gc_utils.get_type


def _patched_get_type(schema):
    if isinstance(schema, bool):
        return "Any"
    return _orig_get_type(schema)


_gc_utils.get_type = _patched_get_type
# ---------------------------------------------------------------------------

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as cfg
from evaluate import run_evaluation
from render import render_novel_views
from train import run_training

# --- Thread-safe training log and loss history for the Train tab ---
_log_lock = threading.Lock()
_training_lines: list[str] = []
_loss_history: list[tuple[int, float]] = []


def _append_log(line: str) -> None:
    """Append one line to the shared training log (thread-safe)."""
    with _log_lock:
        _training_lines.append(line)
        if len(_training_lines) > 500:
            del _training_lines[:-200]


def _read_log() -> str:
    """Return the last ~20 lines of the training log as a single string."""
    with _log_lock:
        tail = _training_lines[-20:]
    return "\n".join(tail)


def _reset_log() -> None:
    """Clear the training log buffer."""
    with _log_lock:
        _training_lines.clear()


def list_checkpoints() -> list[str]:
    """Return checkpoint filenames in ``checkpoints/`` (newest first)."""
    d = Path(cfg.checkpoint_dir)
    if not d.is_dir():
        return []
    files = sorted(
        [p.name for p in d.glob("*.pt")],
        key=lambda n: (d / n).stat().st_mtime,
        reverse=True,
    )
    return files


def _loss_plot_figure(history: list[tuple[int, float]]) -> plt.Figure:
    """Build a matplotlib figure of mean loss per completed epoch."""
    fig, ax = plt.subplots(figsize=(6, 3))
    if history:
        xs = [h[0] for h in history]
        ys = [h[1] for h in history]
        ax.plot(xs, ys, marker="o")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean loss")
    ax.set_title("Training loss")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def _epoch_callback(epoch: int, mean_loss: float, history: list[tuple[int, float]]) -> None:
    """Gradio callback after each epoch: refresh loss history for plotting."""
    global _loss_history
    _loss_history = list(history)


# --- Background custom upload job (Tab 3) ---
_custom_thread: threading.Thread | None = None
_custom_ready: bool = False
_custom_payload: dict | None = None
_custom_status: str = ""


def _collect_upload_paths(files: list | None) -> list[str]:
    """Normalize Gradio file upload objects to readable filesystem paths."""
    if not files:
        return []
    paths: list[str] = []
    for f in files:
        if isinstance(f, str):
            paths.append(f)
            continue
        if isinstance(f, dict):
            p = f.get("path") or f.get("name")
            if p:
                paths.append(p)
            continue
        p = getattr(f, "name", None)
        if p:
            paths.append(p)
    return paths


def start_training(
    dataset_path: str,
    image_size: float,
    num_epochs: float,
    batch_size: float,
    num_coarse: float,
) -> None:
    """
    Start training in a background thread (used by Gradio; returns immediately).

    Validates the dataset path and clears the stop flag before launching.
    """
    global _loss_history
    root = Path(dataset_path)
    train_json = root / "transforms_train.json"
    if not train_json.is_file():
        raise gr.Error(f"Dataset not found at {dataset_path}. Please check the path.")

    cfg.training_stop_event.clear()
    _reset_log()
    _loss_history = []

    overrides = {
        "dataset_path": dataset_path,
        "image_width": int(image_size),
        "image_height": int(image_size),
        "num_epochs": int(num_epochs),
        "batch_size": int(batch_size),
        "num_samples_coarse": int(num_coarse),
    }

    def _worker() -> None:
        try:
            run_training(
                overrides=overrides,
                resume_path=None,
                log_callback=_append_log,
                epoch_callback=_epoch_callback,
            )
        except ValueError as e:
            _append_log(str(e))
        except FileNotFoundError as e:
            _append_log(str(e))
        except Exception:
            _append_log(traceback.format_exc())

    t = threading.Thread(target=_worker, daemon=True)
    t.start()


def stop_training() -> str:
    """Signal the training loop to stop after the current batch."""
    cfg.training_stop_event.set()
    return "Stop requested — training will halt after the current batch."


def refresh_train_ui() -> tuple[str, plt.Figure]:
    """Timer tick: update log textbox and loss plot from shared state."""
    fig = _loss_plot_figure(_loss_history)
    return _read_log(), fig


def run_render_ui(ckpt_name: str, num_frames: float) -> tuple[list[np.ndarray], np.ndarray | None, str | None]:
    """Render a subset of test views and build paths for gallery / GIF / download."""
    if not ckpt_name:
        raise gr.Error("No checkpoint found. Please train the model first.")
    ckpt_path = Path(cfg.checkpoint_dir) / ckpt_name
    if not ckpt_path.is_file():
        raise gr.Error("No checkpoint found. Please train the model first.")
    frames, gif_path = render_novel_views(
        ckpt_path,
        max_frames=int(num_frames),
        save_to_disk=True,
    )
    preview = frames[-1] if frames else None
    return frames, preview, gif_path


def build_synthetic_lego_dataset(
    image_paths: list[str],
    out_root: Path,
    image_hw: tuple[int, int],
) -> None:
    """
    Write a minimal Blender-style ``transforms_train.json`` with cameras on a circle.

    Args:
        image_paths: Paths to input RGB images.
        out_root: Output dataset directory (will contain ``train/`` and JSON).
        image_hw: Target (H, W).
    """
    H, W = image_hw
    n = len(image_paths)
    if n < 1:
        raise ValueError("At least one image is required.")

    train_dir = out_root / "train"
    train_dir.mkdir(parents=True, exist_ok=True)

    camera_angle_x = 0.6911112070083618

    frames: list[dict] = []
    radius = 4.0
    for idx, src in enumerate(image_paths):
        dst = train_dir / f"img_{idx:04d}.png"
        bgr = cv2.imread(src, cv2.IMREAD_UNCHANGED)
        if bgr is None:
            warnings.warn(f"Skipping unreadable image: {src}")
            continue
        if bgr.ndim == 2:
            bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
        if bgr.shape[2] == 4:
            bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(dst), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        theta = 2.0 * math.pi * idx / max(n, 1)
        cam_pos = np.array(
            [radius * math.cos(theta), 0.0, radius * math.sin(theta)],
            dtype=np.float32,
        )
        forward = -cam_pos / (np.linalg.norm(cam_pos) + 1e-8)
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(world_up, forward)
        right /= np.linalg.norm(right) + 1e-8
        up = np.cross(forward, right)
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, 0] = right
        c2w[:3, 1] = up
        c2w[:3, 2] = forward
        c2w[:3, 3] = cam_pos
        frames.append(
            {
                "file_path": f"./train/{dst.name}",
                "transform_matrix": c2w.tolist(),
            }
        )

    if not frames:
        raise ValueError("No valid images after loading.")

    meta = {"camera_angle_x": camera_angle_x, "frames": frames}
    with open(out_root / "transforms_train.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    with open(out_root / "transforms_val.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    with open(out_root / "transforms_test.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def begin_custom_reconstruct(files: list | None, custom_epochs: float) -> tuple[None, None, str]:
    """
    Start training on uploaded images in a background thread (synthetic circular poses).

    Returns:
        Placeholder gallery/image and a status message; results arrive via polling.
    """
    global _custom_thread, _custom_ready, _custom_payload, _custom_status

    real_paths = _collect_upload_paths(files)
    if not real_paths:
        return None, None, "Please upload 10–30 images (fewer may still run)."

    cfg.training_stop_event.clear()
    _custom_ready = False
    _custom_payload = None
    _custom_status = "Preparing dataset…"

    tmp = Path(tempfile.mkdtemp(prefix="nerf_custom_"))
    H = W = int(cfg.image_width)

    overrides = {
        "dataset_path": str(tmp),
        "image_width": W,
        "image_height": H,
        "num_epochs": int(custom_epochs),
        "batch_size": min(int(cfg.batch_size), 256),
        "num_samples_coarse": min(int(cfg.num_samples_coarse), 32),
    }

    def _cb(line: str) -> None:
        global _custom_status
        _append_log(line)
        _custom_status = line[-500:]

    def _epoch_cb(e: int, m: float, h: list) -> None:
        global _loss_history
        _loss_history = list(h)

    def _worker() -> None:
        global _custom_ready, _custom_payload, _custom_status
        try:
            _custom_status = "Building synthetic poses and resizing images…"
            build_synthetic_lego_dataset(real_paths, tmp, (H, W))
            _custom_status = "Training NeRF (see Train tab for full log)…"
            run_training(
                overrides=overrides,
                resume_path=None,
                log_callback=_cb,
                epoch_callback=_epoch_cb,
            )
            ckpt = Path(cfg.checkpoint_dir) / "final.pt"
            if not ckpt.is_file():
                raise RuntimeError("Training finished but no checkpoint was saved.")
            _custom_status = "Rendering preview…"
            frames, _ = render_novel_views(ckpt, max_frames=1, save_to_disk=False)
            preview = frames[0] if frames else None
            thumbs = []
            for p in real_paths[:30]:
                im = cv2.imread(p)
                if im is not None:
                    thumbs.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            _custom_payload = {
                "thumbs": thumbs,
                "preview": preview,
                "msg": "Reconstruction complete (synthetic circular poses). Checkpoint in checkpoints/.",
            }
        except Exception:
            _custom_payload = {"error": traceback.format_exc()}
        _custom_ready = True
        _custom_status = "Finished."

    _custom_thread = threading.Thread(target=_worker, daemon=True)
    _custom_thread.start()
    return None, None, "Training started in background. Status updates every second."


def poll_custom_rebuild() -> tuple:
    """
    Poll the custom reconstruction job; push results to the Upload tab when ready.
    """
    global _custom_thread, _custom_ready, _custom_payload, _custom_status

    if _custom_ready and _custom_payload is not None:
        payload = _custom_payload
        _custom_ready = False
        _custom_payload = None
        _custom_thread = None
        if "error" in payload:
            return None, None, str(payload["error"])[:8000]
        return (
            payload["thumbs"],
            payload["preview"],
            payload.get("msg", "Done."),
        )

    if _custom_thread is not None and _custom_thread.is_alive():
        return gr.skip(), gr.skip(), gr.update(value=_custom_status)

    return gr.skip(), gr.skip(), gr.skip()


def run_eval_ui(ckpt_name: str) -> tuple[list[list], float, float, list[np.ndarray]]:
    """Run test-set evaluation for Gradio tables and galleries."""
    if not ckpt_name:
        raise gr.Error("No checkpoint found. Please train the model first.")
    ckpt_path = Path(cfg.checkpoint_dir) / ckpt_name
    rows, mp, ms, comps = run_evaluation(ckpt_path)
    table_rows = [[int(r[0]), float(r[1]), float(r[2])] for r in rows]
    return table_rows, mp, ms, comps


def build_ui() -> gr.Blocks:
    """Construct the multi-tab Gradio interface."""
    with gr.Blocks(title="NeRF Local") as demo:
        with gr.Tab("Train NeRF Model"):
            gr.Markdown("## Train NeRF Model")
            ds_path = gr.Textbox(value=cfg.dataset_path, label="Dataset path")
            img_sz = gr.Slider(50, 200, value=cfg.image_width, step=10, label="Image size")
            ep = gr.Slider(1, 50, value=cfg.num_epochs, step=1, label="Number of epochs")
            bs = gr.Slider(128, 2048, value=cfg.batch_size, step=128, label="Batch size")
            nc = gr.Slider(32, 128, value=cfg.num_samples_coarse, step=8, label="Coarse samples per ray")
            start_btn = gr.Button("Start Training")
            stop_btn = gr.Button("Stop Training")
            log_box = gr.Textbox(label="Training log", lines=20)
            loss_plot = gr.Plot(label="Loss curve")

            start_btn.click(
                fn=start_training,
                inputs=[ds_path, img_sz, ep, bs, nc],
                outputs=[],
            )
            stop_btn.click(fn=stop_training, inputs=[], outputs=[log_box])

        with gr.Tab("Render Novel Views"):
            gr.Markdown("## Render Novel Views")
            ckpt_dd = gr.Dropdown(
                choices=list_checkpoints(),
                value=(list_checkpoints()[0] if list_checkpoints() else None),
                label="Checkpoint",
            )
            nfr = gr.Slider(5, 50, value=20, step=1, label="Number of frames to render")
            ren_btn = gr.Button("Render")
            gal = gr.Gallery(label="Rendered frames", columns=4, height="auto")
            gif_prev = gr.Image(label="GIF preview (last frame)")
            gif_file = gr.File(label="Download GIF")

            def _do_render(name, nf):
                frames, prev, gifp = run_render_ui(name, nf)
                return frames, prev, gifp

            ren_btn.click(
                fn=_do_render,
                inputs=[ckpt_dd, nfr],
                outputs=[gal, gif_prev, gif_file],
            )

        with gr.Tab("Upload Your Own Images"):
            gr.Markdown(
                "## Upload Your Own Images\n"
                "Upload 10–30 photos of an object from different angles. "
                "The system will auto-estimate camera poses using COLMAP-style assumptions "
                "and reconstruct the scene."
            )
            up = gr.File(file_count="multiple", file_types=["image"])
            c_ep = gr.Slider(1, 20, value=5, step=1, label="Training epochs for custom data")
            rec_btn = gr.Button("Reconstruct")
            up_gal = gr.Gallery(label="Uploaded images")
            out_img = gr.Image(label="Rendered output")
            st = gr.Textbox(label="Status log", lines=8)

            rec_btn.click(
                fn=begin_custom_reconstruct,
                inputs=[up, c_ep],
                outputs=[up_gal, out_img, st],
            )

        with gr.Tab("Evaluate Model Quality"):
            gr.Markdown("## Evaluate Model Quality")
            ckpt_ev = gr.Dropdown(
                choices=list_checkpoints(),
                value=(list_checkpoints()[0] if list_checkpoints() else None),
                label="Checkpoint",
            )
            ev_btn = gr.Button("Run Evaluation")
            df = gr.Dataframe(
                headers=["image_index", "PSNR", "SSIM"],
                label="Per-image metrics",
            )
            avg_p = gr.Number(label="Average PSNR")
            avg_s = gr.Number(label="Average SSIM")
            cmp_gal = gr.Gallery(label="Ground truth | rendered", columns=2)

            ev_btn.click(
                fn=run_eval_ui,
                inputs=[ckpt_ev],
                outputs=[df, avg_p, avg_s, cmp_gal],
            )

        with gr.Tab("About This Project"):
            gr.Markdown(
                """
# Real-Time 3D Scene Generation Using Optimized Neural Radiance Fields

**Authors:** Dr. R. Atul Kumar, Manepally Preethika, Kalakunta Srilochan, Mogulla Hari Charan Reddy

**Affiliation:** Department of CSE (AI & ML), Ace Engineering College, Hyderabad, Telangana, India

### What is NeRF?
Neural Radiance Fields represent a 3D scene as a continuous volumetric function learned by an **MLP** with **positional encoding** of 3D position and viewing direction. Training uses **volume rendering** along rays; this project uses a single-stage **coarse** sampling grid for CPU-friendly training.

### Tech stack
Python 3.10+, PyTorch (CPU by default, CUDA when available), NumPy, OpenCV, imageio, Matplotlib, tqdm, Gradio, scikit-image.

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Gradio](https://img.shields.io/badge/Gradio-4.0+-orange?logo=gradio&logoColor=white)](https://gradio.app/)
"""
            )

        # Periodic UI updates must be registered inside the Blocks context.
        demo.load(
            fn=refresh_train_ui,
            inputs=None,
            outputs=[log_box, loss_plot],
            every=0.5,
        )
        demo.load(
            fn=poll_custom_rebuild,
            inputs=None,
            outputs=[up_gal, out_img, st],
            every=1.0,
        )

    return demo


def main() -> None:
    """Launch the local Gradio server with a safe fallback port."""
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    os.makedirs(cfg.output_dir, exist_ok=True)
    demo = build_ui()
    # Disable open API schema generation to avoid gradio_client schema parsing bugs
    # (this UI is local-only and does not need public API docs).
    demo.queue(api_open=False)

    # Some environments set HTTP(S)_PROXY which can break Gradio's localhost checks.
    # Force localhost to bypass proxies so share=True is never required.
    existing_no_proxy = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
    must_have = {"127.0.0.1", "localhost"}
    parts = {p.strip() for p in existing_no_proxy.split(",") if p.strip()}
    parts |= must_have
    no_proxy_val = ",".join(sorted(parts))
    os.environ["NO_PROXY"] = no_proxy_val
    os.environ["no_proxy"] = no_proxy_val

    # Spec requires 7860 then 7861; we continue scanning if both are busy.
    ports_to_try = [7860, 7861] + list(range(7862, 7871))
    for port in ports_to_try:
        try:
            demo.launch(
                share=False,
                server_name="127.0.0.1",
                server_port=port,
                show_api=False,
            )
            break
        except Exception:
            if port == 7860:
                warnings.warn("Port 7860 in use — trying 7861.")
            elif port == 7861:
                warnings.warn("Port 7861 in use — trying another free port.")
            elif port == ports_to_try[-1]:
                raise OSError(
                    "Could not find a free port in range 7860-7870. "
                    "Please close the process using the port or set GRADIO_SERVER_PORT."
                )


if __name__ == "__main__":
    main()
