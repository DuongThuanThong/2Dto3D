"""
src/ai/hf_fallback.py  —  PHẦN AI (nhẹ): lấy depth ONLINE qua HuggingFace, KHÔNG cần torch.

Tiện ích cho máy yếu: gửi ảnh lên Inference API của mô hình depth trên HuggingFace,
nhận depth map về. Vì model nằm trên server HF, máy bạn không tốn GPU/RAM.

Yêu cầu: có `requests` (pip install requests) và `huggingface_hub`.

Lưu ý: dùng API công khai có thể bị giới hạn tốc độ (rate limit). Chỉ dùng cho demo nhỏ.
"""

from __future__ import annotations

import io

import cv2
import numpy as np


def depth_from_hf_api(
    rgb: np.ndarray,
    model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
    use_torch: bool = False,
) -> np.ndarray:
    """
    Gửi ảnh lên HF pipeline depth-estimation, trả về depth map (H, W) float32.

    Nếu use_torch=True: dùng transformers pipeline (cần torch nhẹ + transformers).
    Khuyến nghị use_torch=False để không kéo theo torch (dùng Inference API).

    Args:
        rgb: ảnh (H, W, 3).
        model_id: model depth trên HF.
        use_torch: False=dùng Inference API; True=tải model local qua transformers.

    Returns:
        depth: (H, W) float32.
    """
    if use_torch:
        return _depth_with_transformers(rgb, model_id)

    # ---- Chế độ Inference API (không cần torch) ----
    try:
        import requests
        from huggingface_hub import InferenceClient
    except ImportError as e:
        raise ImportError("Cần `pip install requests huggingface_hub`") from e

    client = InferenceClient(model_id)
    # PNG bytes
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("Không encode được ảnh")
    img_bytes = buf.tobytes()

    # HF depth pipeline trả ra "depth" là ảnh PIL grayscale (gần như nghịch đảo depth).
    result = client.image_to_image(  # hoặc client.post tùy model
        image=img_bytes,
        parameters={"version": "2"},  # tùy model; có thể cần chỉnh
    )
    # Gợi ý: với Depth-Anything dùng `depth_anything` backend. Đây là skeleton —
    # endpoint chính xác cần đọc tài liệu model. Nếu model trả value dict có 'depth',
    # parse như dưới:
    if isinstance(result, dict) and "depth" in result:
        raw = result["depth"]
        depth = np.asarray(raw, dtype=np.float32)
    else:
        # Nếu nhận ảnh trực tiếp:
        depth = np.asarray(result, dtype=np.float32)

    if depth.ndim == 3:
        depth = depth[..., 0]
    return depth.astype(np.float32)


def _depth_with_transformers(rgb: np.ndarray, model_id: str) -> np.ndarray:
    """Chế độ dự phòng: transformers pipeline (cần torch nhẹ + transformers)."""
    try:
        from transformers import pipeline
    except ImportError as e:
        raise ImportError("Cần `pip install transformers`") from e
    from PIL import Image

    pipe = pipeline(task="depth-estimation", model=model_id)
    pil = Image.fromarray(rgb)
    out = pipe(pil)["depth"]  # PIL ảnh grayscale
    depth = np.asarray(out, dtype=np.float32)
    if depth.ndim == 3:
        depth = depth[..., 0]
    return depth