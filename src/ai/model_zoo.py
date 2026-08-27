"""
src/ai/model_zoo.py  —  PHẦN AI: nạp mô hình depth và suy luận.

Đây là nơi DUY NHẤT có torch/AI model. Phần Logic (src/logic) gọi kết quả
depth từ đây mà không cần biết chi tiết model.

Hướng dẫn để chạy thật (khi bạn muốn bật AI):
    1. Cài CPU torch:
         pip install torch --index-url https://download.pytorch.org/whl/cpu
       và opencv + huggingface_hub đã có sẵn.
    2. Cài depth-anything-v2 repo (đã clone tại Depth-Anything-V2/).
    3. Đặt Depth-Anything-V2 vào PYTHONPATH, hoặc copy thư mục depth_anything_v2
       vào src/ để import cục bộ. Khai báo qua config AI['repo_path'].
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Cấu hình model (khớp với src/config.py -> AI)
# ---------------------------------------------------------------------------

_MODEL_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
    "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
}

_default_checkpoint_url = {
    "vits": "https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_vits.pth",
    "vitb": "https://huggingface.co/depth-anything/Depth-Anything-V2-Base/resolve/main/depth_anything_v2_vitb.pth",
    "vitl": "https://huggingface.co/depth-anything/Depth-Anything-V2-Large/resolve/main/depth_anything_v2_vitl.pth",
}


class DepthAnythingWrapper:
    """
    Bọc DepthAnythingV2 lại thành interface đơn giản: model.infer_depth(rgb) -> depth.

    Skeleton: __init__ nạp config; load_model() nạp torch model khi được gọi
    (để code không vỡ nếu chưa cài torch).
    """

    def __init__(self, encoder: str = "vits", checkpoint: str = "", device: str = "auto"):
        if encoder not in _MODEL_CONFIGS:
            raise ValueError(f"encoder không hợp lệ: {encoder}. Chọn {list(_MODEL_CONFIGS)}")
        self.encoder = encoder
        self.checkpoint = checkpoint
        self.device = device
        self.model = None  # sẽ gán khi load_model()

    def load_model(self):
        """Nạp model torch. Chỉ gọi cái này khi có torch."""
        try:
            import torch
            from depth_anything_v2.dpt import DepthAnythingV2
        except ImportError as e:
            raise ImportError(
                "Chưa có torch / depth_anything_v2. Xem hướng dẫn trong src/ai/model_zoo.py"
            ) from e

        if self.device == "auto":
            self.device = (
                "cuda"
                if torch.cuda.is_available()
                else "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )

        model = DepthAnythingV2(**_MODEL_CONFIGS[self.encoder])
        state = self._load_weights(torch)
        model.load_state_dict(state)
        model = model.to(self.device).eval()
        self.model = model
        print(f"[AI] Đã nạp DepthAnythingV2-{self.encoder} trên {self.device}")
        return self.model

    def _load_weights(self, torch):
        import os

        if self.checkpoint and os.path.exists(self.checkpoint):
            path = self.checkpoint
        else:
            url = _default_checkpoint_url[self.encoder]
            try:
                from huggingface_hub import hf_hub_download
                repo = {
                    "vits": "depth-anything/Depth-Anything-V2-Small",
                    "vitb": "depth-anything/Depth-Anything-V2-Base",
                    "vitl": "depth-anything/Depth-Anything-V2-Large",
                }[self.encoder]
                fname = {
                    "vits": "depth_anything_v2_vits.pth",
                    "vitb": "depth_anything_v2_vitb.pth",
                    "vitl": "depth_anything_v2_vitl.pth",
                }[self.encoder]
                path = hf_hub_download(repo_id=repo, filename=fname)
            except Exception:
                path = os.path.expanduser(
                    f"~/.cache/depthanything/depth_anything_v2_{self.encoder}.pth"
                )
                if not os.path.exists(path):
                    raise FileNotFoundError(
                        f"Không có weights tại {path} và không tải được từ HF. "
                        f"Tải thủ công: {url}"
                    )
        # map_location='cpu' để nạp rồi chuyển sang device đúng.
        return torch.load(path, map_location="cpu")

    def infer_depth(self, rgb: np.ndarray, input_size: int = 518) -> np.ndarray:
        """rgb: (H,W,3) -> depth (H,W) numpy."""
        if self.model is None:
            self.load_model()
        depth = self.model.infer_image(rgb, input_size)
        return depth


# ---------------------------------------------------------------------------
# Factories thân thiện
# ---------------------------------------------------------------------------

def build_depth_model(ai_cfg: dict) -> DepthAnythingWrapper:
    """Dựng đối tượng depth model từ config dict."""
    return DepthAnythingWrapper(
        encoder=ai_cfg.get("encoder", "vits"),
        checkpoint=ai_cfg.get("checkpoint", ""),
        device=ai_cfg.get("device", "auto"),
    )


def run_depth_model(model: DepthAnythingWrapper, rgb: np.ndarray, input_size: int = 518) -> np.ndarray:
    """Tiện ích: chạy model trên ảnh, trả depth."""
    return model.infer_depth(rgb, input_size)