"""
src/logic/geometry.py  —  PHẦN LOGIC: hình học & chuyển đổi depth -> point cloud.

Không phụ thuộc torch/AI. Chỉ dùng numpy. Đây là trái tim của 2D -> 3D:
áp dụng mô hình camera pinhole để chiếu ngược (back-project) từng pixel 2D
thành điểm 3D, dùng giá trị depth làm tọa độ z.
"""

from __future__ import annotations

import numpy as np


def depth_to_pointcloud(
    depth: np.ndarray,
    image_rgb: np.ndarray | None = None,
    fx: float = 518.0,
    fy: float = 518.0,
    cx: float | None = None,
    cy: float | None = None,
    max_depth: float | None = None,
    subsample_step: int = 1,
    with_color: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Chiếu ngược depth map (HxW) thành bộ điểm 3D.

    Công thức pinhole cho pixel (u, v) depth d:
        x = (u - cx) * d / fx
        y = (v - cy) * d / fy
        z = d

    Args:
        depth: mảng 2D (H, W), giá trị depth (càng lớn càng gần đối với DAV2).
        image_rgb: ảnh RGB (H, W, 3) để lấy màu; None => không lấy màu.
        fx, fy: tiêu cự pixel.
        cx, cy: tâm ảnh; None => tự lấy giữa ảnh.
        max_depth: None=giữ hết, ngược lại bỏ pixel vượt ngưỡng (lọc nền xa).
        subsample_step: chỉ giữ pixel theo bước (giảm số điểm, nhẹ hơn máy yếu).
        with_color: có gắn màu hay không.

    Returns:
        points: (N, 3) float32 tọa độ 3D.
        colors: (N, 3) float32 0..1 nếu with_color và có ảnh; ngược lại None.
    """
    h, w = depth.shape[:2]
    if cx is None:
        cx = (w - 1) / 2.0
    if cy is None:
        cy = (h - 1) / 2.0

    # Lưới tọa độ pixel
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    u = u.astype(np.float32)
    v = v.astype(np.float32)

    # Chiếu ngược
    x = (u - cx) * depth / fx
    y = (v - cy) * depth / fy
    z = depth.astype(np.float32)

    points = np.stack([x, y, z], axis=-1)  # (H, W, 3)

    # (Tùy chọn) lọc theo ngưỡng depth
    mask = np.ones((h, w), dtype=bool)
    if max_depth is not None:
        mask &= depth < max_depth

    # (Tùy chọn) subsample
    mask[::subsample_step, ::subsample_step] = True  # giữ điểm ở bước mong muốn
    # Thực ra ta chỉ giữ các pixel thỏa mask VÀ nằm trên lưới subsample:
    sub_u = np.zeros((h, w), dtype=bool)
    sub_u[::subsample_step, ::subsample_step] = True
    mask = mask & sub_u

    idx = np.where(mask)
    pts = points[idx[0], idx[1]]

    colors = None
    if with_color and image_rgb is not None:
        rgb = image_rgb[idx[0], idx[1]].astype(np.float32) / 255.0
        colors = rgb

    return pts.reshape(-1, 3), colors


def remove_outliers_statistical(
    points: np.ndarray,
    k: int = 8,
    std_ratio: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    (Nâng cao) Loại điểm ngoại lai bằng thuật toán statistical outlier
    (gần giống open3d.remove_statistical_outlier) dùng cây KD-tree.

    Skeleton: phần code thật cần thư viện KD-tree (scipy.spatial.cKDTree,
    đã có sẵn scipy). Giữ comment để bạn tự hoàn thiện hoặc thay bằng open3d.

    Returns:
        filtered_points (N', 3), mask (N,)
    """
    # --- Gợi ý triển khai (bỏ comment để dùng) ---
    #
    # from scipy.spatial import cKDTree
    # tree = cKDTree(points)
    # dist, _ = tree.query(points, k=min(k + 1, len(points)))
    # mean_k = dist[:, 1:].mean(axis=1)
    # global_mean = mean_k.mean()
    # global_std = mean_k.std()
    # threshold = global_mean + std_ratio * global_std
    # mask = mean_k < threshold
    # return points[mask], mask
    #
    raise NotImplementedError(
        "Ví dụ: cài open3d và dùng o3d.geometry.PointCloud.remove_statistical_outlier, "
        "hoặc hoàn thiện code KD-tree trong comment bên trên."
    )