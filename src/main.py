"""
src/main.py  —  ĐIỂM VÀO CHÍNH (orchestrator) pipeline 2D -> 3D.

Luồng chuẩn (tách rõ PHẦN LOGIC / PHẦN AI):
    Ảnh 2D (RGB)
      → [AI]  Depth provider sinh "depth map"  (src/ai/depth_providers.py)
      → [LOGIC] Chiếu ngược pinhole → point cloud (src/logic/geometry.py)
      → [LOGIC] Xuất .ply + ảnh depth colormap  (src/logic/io.py)

Chế độ depth (flags dòng lệnh hoặc config AI["mode"]):
    --mode auto      (mặc định) thử gradio online, lỗi mạng → tự fallback synthetic.
    --mode gradio    gọi Depth-Anything-V2 Gradio Space online (cần gradio_client).
    --mode synthetic depth giả lập numpy (chạy ngay, KHÔNG cần mạng/cài gì).
    --mode torch     DepthAnythingV2 local (cần torch + weights).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Nạp PHẦN LOGIC
from src import config as cfg
from src.logic import geometry, io

# Nạp PHẦN AI (depth providers)
from src.ai.depth_providers import (
    build_depth_provider,
    depth_synthetic,
)


# ---------------------------------------------------------------------------
# Hàm chọn depth: thử provider theo mode, tự fallback nếu "auto"
# ---------------------------------------------------------------------------

def _resolve_depth(rgb: np.ndarray, mode: str, size: int) -> tuple[np.ndarray, str]:
    """Trả về (depth, mode_thực_tế_đã_dùng)."""
    if mode == "auto":
        # Thử gradio online trước; nếu không cài gradio_client hoặc lỗi mạng → synthetic.
        try:
            provider = build_depth_provider("gradio", space_url=cfg.AI.get("space_url"))
            depth = provider(rgb, size)
            print("       [AI] Đã lấy depth từ Gradio Space (online).")
            return depth, "gradio"
        except Exception as e:  # noqa: BLE001
            print(f"       [!] Gradio online không dùng được ({type(e).__name__}: {e})")
            print("       → Chuyển sang depth tổng hợp (synthetic).")
            return depth_synthetic(rgb, size), "synthetic"

    provider_kwargs = {k: v for k, v in cfg.AI.items() if k not in ("mode", "input_size")}
    provider = build_depth_provider(mode, **provider_kwargs)
    depth = provider(rgb, input_size=size)
    return depth, mode


# ---------------------------------------------------------------------------
# Pipeline chính
# ---------------------------------------------------------------------------

def run_pipeline(image_path, output_path, mode="auto", input_size=None):
    print("=" * 62)
    print("PIPELINE 2D -> 3D")
    print("=" * 62)

    # ---- [1/4] Đọc ảnh (LOGIC) ----
    print(f"[1/4] Đọc ảnh: {image_path}")
    rgb = io.read_image_rgb(image_path)
    print(f"       Kích thước ảnh: {rgb.shape[1]}x{rgb.shape[0]}")

    # ---- [2/4] Sinh depth (AI) ----
    size = input_size or cfg.AI.get("input_size", 518)
    print(f"[2/4] Sinh depth (mode={mode})...")
    depth, used_mode = _resolve_depth(rgb, mode, size)
    print(f"       Depth shape: {depth.shape}, min={depth.min():.3f}, max={depth.max():.3f}")

    # ---- [3/4] Chiếu ngược depth -> point cloud (LOGIC) ----
    print("[3/4] Chiếu ngược depth -> point cloud (pinhole)...")
    cam = cfg.CAMERA
    pc = cfg.POINTCLOUD
    points, colors = geometry.depth_to_pointcloud(
        depth,
        image_rgb=rgb,
        fx=cam["fx"],
        fy=cam["fy"],
        cx=cam["cx"],
        cy=cam["cy"],
        max_depth=pc["max_depth"],
        subsample_step=pc["subsample_step"],
        with_color=pc["with_color"],
    )
    print(f"       Số điểm 3D: {len(points)}")

    # ---- [4/4] Xuất kết quả (LOGIC) ----
    print("[4/4] Xuất kết quả...")
    io.write_ply(output_path, points, colors)
    depth_png = cfg.OUTPUT_DEPTH_PNG
    io.save_depth_colormap(depth, depth_png)

    if cfg.MESH["enabled"]:
        io.write_mesh_placeholder(
            cfg.OUTPUT_MESH_OBJ,
            "Bật MESH.enabled=True và cài open3d để sinh mesh thật",
        )

    print("-" * 62)
    print(f"HOÀN TẤT (depth: {used_mode}). Mở các file:")
    print(f"  - Point cloud    : {output_path}")
    print(f"  - Depth colormap : {depth_png}")
    print("-" * 62)
    return output_path


# ---------------------------------------------------------------------------
# Web UI (Gradio) — hiển thị demo tương tác trên trình duyệt
# ---------------------------------------------------------------------------

def _ui_predict(image, mode, input_size):
    """Hàm callback cho giao diện web Gradio."""
    import tempfile
    import cv2

    rgb = image  # numpy HxWx3 (RGB)
    depth, used_mode = _resolve_depth(rgb, mode, int(input_size))
    size = int(input_size) or cfg.AI.get("input_size", 518)

    cam = cfg.CAMERA
    pc = cfg.POINTCLOUD
    points, colors = geometry.depth_to_pointcloud(
        depth, image_rgb=rgb,
        fx=cam["fx"], fy=cam["fy"], cx=cam["cx"], cy=cam["cy"],
        max_depth=pc["max_depth"], subsample_step=pc["subsample_step"],
        with_color=pc["with_color"],
    )

    # Lưu tạm để trả file .ply cho người dùng tải
    tmpdir = Path(tempfile.mkdtemp(prefix="pcd_"))
    ply_path = tmpdir / "output.ply"
    io.write_ply(ply_path, points, colors)

    # Ảnh depth colormap để hiển thị
    depth_png = tmpdir / "depth_colormap.png"
    io.save_depth_colormap(depth, depth_png)

    return str(depth_png), str(ply_path), f"{len(points)} điểm — depth mode: {used_mode}"


def launch_ui(mode_default: str = "auto"):
    """Mở giao diện web Gradio trên http://127.0.0.1:7860."""
    try:
        import gradio as gr
    except ImportError:
        raise SystemExit(
            "Chưa cài gradio. Chạy: pip install gradio\n"
            "hoặc dùng CLI: python -m src.main --image inputs/sample.jpg --mode synthetic"
        )

    with gr.Blocks(title="2D → 3D Object Reconstruction") as demo:
        gr.Markdown(
            "# 2D → 3D Object Reconstruction\n"
            "Ảnh 2D → Depth map → Point cloud. Chạy trên máy yếu (online depth hoặc synthetic)."
        )
        with gr.Row():
            with gr.Column():
                img_in = gr.Image(type="numpy", label="Ảnh đầu vào")
                mode = gr.Radio(
                    ["auto", "gradio", "synthetic"],
                    value=mode_default, label="Nguồn depth",
                )
                size = gr.Slider(128, 1024, value=cfg.AI.get("input_size", 518),
                                 step=1, label="Độ phân giải input")
                btn = gr.Button("Tạo 3D")
            with gr.Column():
                depth_out = gr.Image(type="filepath", label="Depth colormap")
                ply_out = gr.File(label="Point cloud (.ply)", file_types=[".ply"])
                info_out = gr.Textbox(label="Thông tin")

        btn.click(_ui_predict, inputs=[img_in, mode, size],
                  outputs=[depth_out, ply_out, info_out])

    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="2D -> 3D reconstruction")
    parser.add_argument("--image", default=str(cfg.DEFAULT_IMAGE), help="Ảnh đầu vào")
    parser.add_argument("--output", default=str(cfg.OUTPUT_PLY), help="File .ply đầu ra")
    parser.add_argument("--mode", default="auto", choices=["auto", "gradio", "synthetic", "torch"],
                        help="Nguồn depth (mặc định auto)")
    parser.add_argument("--input-size", type=int, default=None, help="Độ phân giải inference")
    parser.add_argument("--ui", action="store_true", help="Mở giao diện web Gradio (cần gradio)")
    args = parser.parse_args()

    if args.ui:
        launch_ui(mode_default=args.mode)
    else:
        run_pipeline(args.image, args.output, mode=args.mode, input_size=args.input_size)


if __name__ == "__main__":
    main()