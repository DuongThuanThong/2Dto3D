"""
src/ai/depth_providers.py  —  PHẦN AI: các "nhà cung cấp" depth từ 2D.

Tích hợp 3 chế độ:
  1. LOCAL TORCH    – DepthAnythingV2 nhỏ (nếu cài torch)
  2. HF GRADIO CLIENT – gọi Gradio Space online (nếu cài gradio_client + mạng)
  3. SYNTHETIC      – depth giả lập bằng numpy (luôn chạy được, KHÔNG cần mạng/torch)

Config AI['mode']: "torch" | "gradio" | "synthetic"
"""
from __future__ import annotations

import numpy as np
from pathlib import Path
import sys

# ─── Chế độ 1: TORCH LOCAL (chỉ dùng nếu đã cài torch) ─────────────────────

def depth_torch(rgb: np.ndarray, input_size: int = 518,
                encoder: str = "vits", checkpoint: str = "", device: str = "auto") -> np.ndarray:
    """Gọi DepthAnythingV2 local qua torch. Ném ImportError nếu thiếu torch."""
    try:
        import torch
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gitprojectsthamkhao" / "Depth-Anything-V2"))
        from depth_anything_v2.dpt import DepthAnythingV2
    except ImportError as e:
        raise ImportError(
            "Không tìm thấy torch hoặc depth_anything_v2. "
            "Cài torch: pip install torch --index-url https://download.pytorch.org/whl/cpu"
        ) from e

    cfgs = {
        "vits": {"encoder": "vits", "features": 64,  "out_channels": [48, 96, 192, 384]},
        "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
        "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
    }
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DepthAnythingV2(**cfgs[encoder])
    if checkpoint and Path(checkpoint).exists():
        state = torch.load(checkpoint, map_location="cpu")
    else:
        from huggingface_hub import hf_hub_download
        repo = f"depth-anything/Depth-Anything-V2-{'Small' if encoder=='vits' else 'Base' if encoder=='vitb' else 'Large'}"
        fname = f"depth_anything_v2_{encoder}.pth"
        ckpt = hf_hub_download(repo_id=repo, filename=fname)
        state = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(state)
    model.to(device).eval()
    depth = model.infer_image(rgb, input_size)
    return depth.astype(np.float32)


# ─── Chế độ 2: HF GRADIO SPACE (online, không cần torch) ───────────────────

_SPACE_URL = "https://depth-anything-depth-anything-v2.hf.space/"

def depth_gradio_client(rgb: np.ndarray, input_size: int = 518,
                        space_url: str = _SPACE_URL) -> np.ndarray:
    """
    Gọi Gradio Space online để lấy depth.
    Cần: `pip install gradio_client` + mạng internet.
    Gradio Space thực sự chạy model trên server GPU của HuggingFace.
    """
    import tempfile, cv2, io
    from PIL import Image
    try:
        from gradio_client import Client
    except ImportError as e:
        raise ImportError("Cài gradio_client: pip install gradio_client") from e

    # Ghi ảnh tạm sang file (Gradio cần file hoặc URL)
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    cv2.imwrite(tmp.name, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    client = Client(space_url)
    # Gradio Space Depth-Anything-V2 nhận input: (image, input_size)
    result = client.predict(
        tmp.name,   # file ảnh
        input_size, # slider integer
        api_name="/predict",  # tên endpoint
    )
    # result thường là đường dẫn file depth image (grayscale PNG)
    if isinstance(result, (str, Path)):
        depth_img = cv2.imread(str(result), cv2.IMREAD_UNCHANGED)
        depth = depth_img.astype(np.float32)
    elif isinstance(result, dict) and "value" in result:
        depth_img = cv2.imread(str(result["value"]), cv2.IMREAD_UNCHANGED)
        depth = depth_img.astype(np.float32)
    else:
        # fallback: fetch result image
        depth = np.array(result, dtype=np.float32)
    if depth.ndim == 3:
        depth = depth[..., 0]
    return depth


# ─── Chế độ 3: SYNTHETIC (luôn chạy được, zero dependency) ────────────────

def depth_synthetic(rgb: np.ndarray, input_size: int = 518) -> np.ndarray:
    """
    Depth "giả lập thông minh": ảnh sáng = gần, tối = xa + gradient vàng.
    KHÔNG phải AI, nhưng đủ để minh họa toàn bộ luồng Logic 2D→3D.
    """
    gray = np.mean(rgb.astype(np.float32), axis=2) / 255.0  # 0..1, càng sáng = vật thể gần
    h, w = gray.shape

    # kidding: vật thể chính ở trung tâm
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w / 2.0, h / 2.0
    dist = np.sqrt(((xx - cx) / (w / 2)) ** 2 + ((yy - cy) / (h / 2)) ** 2)
    center_weight = 1.0 - 0.8 * np.clip(dist, 0, 1)

    depth = 0.2 + 0.8 * (0.6 * gray + 0.4 * center_weight)
    return depth.astype(np.float32)


# ─── Factory ────────────────────────────────────────────────────────────────

def build_depth_provider(mode: str = "synthetic", **kwargs):
    """
    Trả về hàm depth(rgb, input_size) theo mode.
    Các kwargs phụ (ví dụ space_url, encoder, checkpoint) được gắn sẵn
    bằng functools.partial để hàm chỉ cần nhận (rgb, input_size).
    """
    from functools import partial

    providers = {
        "torch": depth_torch,
        "gradio": depth_gradio_client,
        "synthetic": depth_synthetic,
    }
    if mode not in providers:
        raise ValueError(f"mode không hợp lệ: {mode}. Chọn {list(providers)}")

    # Lọc các tham số khớp với từng hàm để tránh TypeError
    fn = providers[mode]
    allowed = set(getattr(fn, '__code__').co_varnames)
    bound = {k: v for k, v in kwargs.items() if k in allowed}
    return partial(fn, **bound) if bound else fn