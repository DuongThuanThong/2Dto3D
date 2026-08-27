"""
Cấu hình trung tâm cho pipeline 2D -> 3D.

Phần này thuộc nhóm LOGIC / CONFIG (không phụ thuộc AI, không cần torch).
Mọi tham số camera & xử lý tập trung tại đây để dễ chỉnh.
"""

from pathlib import Path

# ============================================================================
# 1. ĐƯỜNG DẪN (Paths)
#    - Sửa theo máy của bạn.
# ============================================================================

BASE_DIR = Path(__file__).resolve().parents[1]   # thư mục gốc project (2Dto3D)
INPUT_DIR = BASE_DIR / "inputs"                  # nơi đặt ảnh đầu vào
OUTPUT_DIR = BASE_DIR / "outputs"                # nơi lưu kết quả

DEFAULT_IMAGE = INPUT_DIR / "sample.jpg"          # ảnh mặc định (nếu dùng CLI)
OUTPUT_PLY = OUTPUT_DIR / "output.ply"           # point cloud đầu ra
OUTPUT_DEPTH_PNG = OUTPUT_DIR / "depth_colormap.png"
OUTPUT_MESH_OBJ = OUTPUT_DIR / "mesh.obj"        # (tùy chọn, cần open3d)


# ============================================================================
# 2. MÔ HÌNH AI (Phần AI — chỉ tham số, logic thật nằm ở src/ai)
#    - encoder = vits (nhỏ nhất, chạy CPU) | vitb | vitl | vitg
#    - input_size: càng nhỏ càng nhanh/đỡ RAM. 518 là mặc định của DAV2.
# ============================================================================

AI = {
    # Chế độ nhà cung cấp depth:
    #   "synthetic"  -> depth giả lập bằng numpy (chạy ngay, KHÔNG cần mạng).
    #   "gradio"     -> gọi Depth-Anything-V2 Gradio Space online (cần `gradio_client` + mạng).
    #   "torch"      -> DepthAnythingV2 local (cần cài torch, dùng GPU nếu có).
    #   "auto"       -> thử gradio, nếu lỗi mạng thì tự fallback về synthetic.
    "mode": "auto",
    "encoder": "vits",            # Depth-Anything-V2-Small (~24.8M params)
    "input_size": 518,            # độ phân giải inference của DAV2
    "device": "auto",             # auto | cpu | cuda | mps
    "space_url": "https://depth-anything-depth-anything-v2.hf.space/",  # dùng cho mode gradio
    # Đường dẫn weights local (nếu tải về thủ công). Bỏ trống: dùng HF.
    "checkpoint": "",
}


# ============================================================================
# 3. CAMERA (THAM SỐ CHIẾU NGƯỢC PINHOLE)  ← phần logic cốt lõi
#    Công thức:  x = (u - cx) * d / fx ;  y = (v - cy) * d / fy ;  z = d
#    - Mặc định dùng tiêu cự giả định kiểu DAV2 (fov ~ 69°, ảnh vuông).
#    - Sửa fx/fy/cx/cy theo camera thật nếu biết.
# ============================================================================

CAMERA = {
    "fx": 518.0,     # tiêu cự trục x (pixel)
    "fy": 518.0,     # tiêu cự trục y (pixel)
    "cx": 257.5,     # tâm ảnh x
    "cy": 257.5,     # tâm ảnh y
}


# ============================================================================
# 4. TIỀN XỬ LÝ / LỌC POINT CLOUD
# ============================================================================

POINTCLOUD = {
    "max_depth": None,     # None = giữ hết; ví dụ 0.8 = bỏ pixel xa hơn 0.8 (depth chuẩn hóa)
    "subsample_step": 1,   # giữ mỗi 'step' pixel (2 = giảm 1/4 số điểm, nhẹ hơn cho máy yếu)
    "with_color": True,    # gắn màu RGB từ ảnh gốc vào point cloud
}


# ============================================================================
# 5. MESH (TÙY CHỌN — cần open3d)
# ============================================================================

MESH = {
    "enabled": False,         # True nếu muốn sinh mesh .obj (cần open3d)
    "ball_pivoting_radii": [0.005, 0.01, 0.02, 0.04],
    "poisson_depth": 8,       # dùng cho Poisson reconstruction (phương án khác)
}