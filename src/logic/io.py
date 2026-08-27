"""
src/logic/io.py  —  PHẦN LOGIC: đọc ảnh & ghi file 3D (.ply / .obj).

Không cần open3d để ghi .ply (tự viết header). Việc này làm project nhẹ.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# ĐỌC ẢNH
# ---------------------------------------------------------------------------

def read_image_rgb(path) -> np.ndarray:
    """Đọc ảnh và trả về mảng RGB (H, W, 3). Ném lỗi rõ ràng nếu không đọc được."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy ảnh: {path}")
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Không đọc được ảnh (hỏng hoặc sai định dạng): {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# GHI POINT CLOUD dạng PLY (ASCII)  —  KHÔNG cần open3d
# ---------------------------------------------------------------------------

def write_ply(
    path,
    points: np.ndarray,
    colors: np.ndarray | None = None,
) -> None:
    """
    Ghi file PLY ASCII chứa điểm (và màu) được mở bằng MeshLab/Blender/CloudCompare.

    Header PLY chuẩn:
        ply
        format ascii 1.0
        element vertex N
        property float x / y / z
        property uchar red / green / blue
        end_header
        <với mỗi điểm: x y z r g b>
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)

    has_color = colors is not None and len(colors) == len(points)
    n = len(points)

    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        if has_color:
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
        f.write("end_header\n")

        if has_color:
            rgb = (np.clip(colors, 0.0, 1.0) * 255.0).astype(np.uint8)
            for i in range(n):
                f.write(
                    f"{points[i, 0]:.6f} {points[i, 1]:.6f} {points[i, 2]:.6f} "
                    f"{rgb[i, 0]} {rgb[i, 1]} {rgb[i, 2]}\n"
                )
        else:
            for i in range(n):
                f.write(f"{points[i, 0]:.6f} {points[i, 1]:.6f} {points[i, 2]:.6f}\n")

    print(f"[IO] Đã ghi point cloud: {path}  ({n} điểm)")


# ---------------------------------------------------------------------------
# LƯU ẢNH DEPTH (colormap) + MESH placeholder  —  KHÔNG cần open3d
# ---------------------------------------------------------------------------

def save_depth_colormap(depth: np.ndarray, path) -> None:
    """
    Chuẩn hóa depth và lưu thành ảnh màu (colormap) để "nhìn thấy" độ sâu.
    Dùng matplotlib để áp colormap jet.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = (depth - depth.min()) / (depth.max() - depth.min() + 1e-9)
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(d, cmap="jet")
    ax.axis("off")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"[IO] Đã lưu depth colormap: {path}")


def write_mesh_placeholder(path, message: str = "Mesh cần open3d") -> None:
    """
    (Tùy chọn) Ghi file .obj trống kèm ghi chú — để mình biết bước mesh
    chưa được bật trong skeleton này.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# {message}\n# Skeleton: bật MESH.enabled=True và cài open3d để sinh mesh thật.\n")
    print(f"[IO] (Placeholder) Đã tạo mesh stub: {path}")