# 05. Liên hệ với project của bạn (src/)

Tài liệu này nối lý thuyết (file 01–04) vào **code project bạn đang có** tại `E:\ThiGiacMayTinh\2Dto3D\src\`, để bạn biết mỗi khối code đang làm phần nào trong bức tranh 2D → 3D.

---

## 1. Ánh xạ pipeline lý thuyết → code

| Bước lý thuyết | File/hàm trong project | Bắt chước từ |
|----------------|------------------------|--------------|
| ① Tiền xử lý ảnh | `src/logic/io.read_image_rgb()` + `src/ai/...` (resize/normalize) | DAV2 + chuẩn chung |
| ② Ước lượng depth | `src/ai/depth_providers.py` (`synthetic`/`gradio`/`torch`) | DAV2 (rõ nhất) |
| ③ Chiếu ngược pinhole | `src/logic/geometry.depth_to_pointcloud()` | **tinh túy NVIDIA hình học** |
| ④ Xuất point cloud | `src/logic/io.write_ply()` | chuẩn .ply chung |

---

## 2. Code của bạn đang "mượn" ý tưởng gì của NVIDIA

- **Camera pinhole + chiếu ngược** (`geometry.py`): NVIDIA dùng đúng loại toán này để dựng tọa độ 3D từ depth. Project bạn tái hiện phần hình học đó bằng numpy.
- **Tách rõ các giai đoạn** (`logic/` vs `ai/`): NVIDIA cũng tách thành SAM2 / FoundationStereo / BundleSDF / NeRF — mỗi module một việc. Project bạn tách gọn thành 2 nhóm.

> ⚠️ Project bạn **không** làm các phần nặng của NVIDIA: segmentation SAM2, pose tracking (BundleSDF/Theseus), mesh+texture. Đó là điều bình thường — máy yếu, và demo chỉ cần nắm được ý chính.

---

## 3. Code của bạn đang "mượn" ý tưởng gì của DAV2

- **Khái niệm 1 ảnh → depth map**: `depth_synthetic()` (minh họa) và `depth_gradio/torch` (đúng DAV2).
- **Cấu trúc model theo encoder** (vits/vitb/vitl/vitg) trong `model_zoo.py`:
  ```python
  _MODEL_CONFIGS = {
      "vits": {"encoder":"vits","features":64,"out_channels":[48,96,192,384]},
      ...
  }
  ```
  → khớp Y HỆT mô tả model trong `depth_anything_v2/dpt.py` của DAV2.
- **Thư mục tham khảo:** repo DAV2 được gom trong `gitprojectsthamkhao/Depth-Anything-V2` — bạn có thể đối chiếu `dpt.py` với `model_zoo.py`.

---

## 4. Vẽ lại project bạn theo luồng

```
inputs/sample.jpg
      │
      ▼  src/main.py: run_pipeline()
      │
 [1/4] src/logic/io.read_image_rgb()          → RGB (H,W,3)
      │
 [2/4] src/ai/depth_providers (synthetic)     → depth map (H,W)
      │
 [3/4] src/logic/geometry.depth_to_pointcloud()→ points (N,3) + colors (N,3)
      │
 [4/4] src/logic/io.write_ply()               → outputs/output.ply
```

→ **Ngắn gọn:** project bạn là một "DAV2-mini" (1 ảnh → depth) + "NVIDIA-mini" (pinhole → 3D), ghép lại thành pipeline 4 bước.

---

## 5. Nếu muốn "NVIDIA hóa" project (nâng cao, tùy chọn)

Khi đã rảnh và muốn tiến gần NVIDIA:
1. **Nhiều ảnh:** chạy pipeline trên vài góc nhìn của vật, hợp point cloud lại (không cần SAM2/pose vì ảnh tĩnh đã biết).
2. **Mesh:** bật `MESH.enabled=True` + cài open3d (`io.write_mesh_placeholder` sẽ thay bằng mesh thật).
3. **(Khó)** pose tracking như BundleSDF — chỉ khi bạn dựng lại đúng pipeline NVIDIA với GPU mạnh.

> Từng bước này đừng vội — hiểu đúng file 01→04 đã đủ đạt điểm.

---

## 6. Kết luận nối lại toàn bộ

- **File 01** dạy bạn: 2D→3D = bổ sung `depth` + toán pinhole.
- **File 02**: NVIDIA làm cả gói, nặng, chính xác, cần GPU lớn.
- **File 03**: DAV2 làm "1 ảnh → depth" gọn nhẹ.
- **File 04**: so sánh — 2 bài toán khác nhau.
- **File 05 (đây)**: project bạn = kết hợp ý tưởng của cả hai, gọn và chạy được trên máy yếu.

➡️ Quay lại [00. Mục lục](00-MucLuc.md)