# 📘 TÓM TẮT SOURCE CODE — Dự án 2D → 3D

> Tóm tắt từng file, từng hàm trong mã nguồn của dự án `E:\ThiGiacMayTinh\2Dto3D\src`.
> Phân theo 2 nhóm chính (yêu cầu của cô): **PHẦN LOGIC** và **PHẦN AI**.
> Cập nhật ngày: 27/08/2026

---

## 📦 FILE `src/__init__.py`, `src/logic/__init__.py`, `src/ai/__init__.py`

| File | Nội dung |
|------|----------|
| `src/__init__.py` | Gói gốc — chỉ có docstring, không có code (đánh dấu đây là gói Python). |
| `src/logic/__init__.py` | Re-export: `depth_to_pointcloud`, `read_image_rgb`, `write_ply`, `save_depth_colormap`. Cho phép dùng `from src.logic import geometry, io`. |
| `src/ai/__init__.py` | Re-export: `build_depth_provider`, `depth_synthetic`, `depth_gradio_client`, `depth_torch`, `DepthAnythingWrapper`, `build_depth_model`, `run_depth_model`. |

> File `__init__.py` giúp Python coi thư mục là "gói" và cho phép import inline như `from src.logic import geometry`.

---

## 🔗 SƠ ĐỒ LUỒNG TỔNG THỂ

```
              ┌──────────────────────────── src/main.py ───────────────────────────┐
              │  main() → run_pipeline()  (hoặc launch_ui() bản web)             │
              └──────┬───────────────────────────┬───────────────────────────────┘
                     │                           │
       PHẦN LOGIC    │               PHẦN AI      │
   ┌─────────────────▼───────┐      ┌─────────────▼─────────────┐
   │ src/logic/io.py         │      │ src/ai/depth_providers.py │
   │  read_image_rgb()       │      │   depth_torch()           │
   │  write_ply()            │      │   depth_gradio_client()   │
   │  save_depth_colormap()  │      │   depth_synthetic()       │
   └─────────────────┬───────┘      │   build_depth_provider()  │
                     │              └─────────────┬─────────────┘
                     │                            │
   ┌─────────────────▼───────┐                   ▼ (chọn 1 trong 3)
   │ src/logic/geometry.py   │         ┌──  torch ──┬── gradio ──┬── synthetic
   │  depth_to_pointcloud()  │         │            │            │
   │  remove_outliers_stat.()│         ▼            ▼            ▼
   └─────────────────┬───────┘    [HDD V2]   [HF Server]   [numpy giả lập]
                     │              (GPU)      (online)      (không cần gì)
                     ▼                └─────────┬────────┘
   Point cloud (points, colors) ──►  Depth Map (numpy H×W)
```

> Luồng dữ liệu: **Ảnh 2D → depth map (AI) → point cloud 3D (Logic) → file .ply**.

---

## 📁 DANH SÁCH FILE TRONG `src/`

| File | Nhóm | Vai trò |
|------|------|---------|
| `main.py` | Điều phối | Điểm vào CLI & Web UI, nối Logic + AI |
| `config.py` | Cấu hình | Tất cả tham số (đường dẫn, AI, camera, point cloud, mesh) |
| `logic/__init__.py` | Logic | Re-export hàm chính |
| `logic/geometry.py` | Logic | Chiếu ngược pinhole → point cloud |
| `logic/io.py` | Logic | Đọc ảnh, ghi .ply, lưu depth colormap |
| `ai/__init__.py` | AI | Re-export hàm provider |
| `ai/depth_providers.py` | AI | Chọn nguồn depth (torch / gradio / synthetic) |
| `ai/model_zoo.py` | AI | Wrapper Depth-Anything-V2 |
| `ai/hf_fallback.py` | AI | Depth online qua HuggingFace API |

---

# 1️⃣ FILE: `src/config.py` — CẤU HÌNH TRUNG TÂM

> Nhóm: **LOGIC/CONFIG**. Không có hàm — chỉ khai báo hằng số. Nơi duy nhất cần chỉnh cho phù hợp máy bạn.

| Hằng số | Nội dung | Ý nghĩa |
|---------|----------|---------|
| `BASE_DIR` | `Path(__file__).parents[1]` | Thư mục gốc project (tự động, xài máy nào cũng đúng) |
| `INPUT_DIR` | `BASE_DIR / "inputs"` | Nơi đặt ảnh đầu vào |
| `OUTPUT_DIR` | `BASE_DIR / "outputs"` | Nơi lưu kết quả |
| `DEFAULT_IMAGE` | `inputs/sample.jpg` | Ảnh mặc định của CLI |
| `OUTPUT_PLY` | `outputs/output.ply` | Point cloud đầu ra |
| `OUTPUT_DEPTH_PNG` | `outputs/depth_colormap.png` | Ảnh depth dạng màu |
| `OUTPUT_MESH_OBJ` | `outputs/mesh.obj` | Mesh (tùy chọn, cần open3d) |
| `AI` | dict | Cấu hình AI (mode, encoder, input_size, device, space_url, checkpoint) |
| `CAMERA` | dict | Tham số camera `fx/fy/cx/cy` cho chiếu ngược |
| `POINTCLOUD` | dict | max_depth, subsample_step, with_color |
| `MESH` | dict | enabled, ball_pivoting_radii, poisson_depth |

### Chi tiết `AI`
| Key | Giá trị mặc định | Giải thích |
|-----|-----------------|-----------|
| `mode` | `"auto"` | Nguồn depth: `auto` / `gradio` / `synthetic` / `torch` |
| `encoder` | `"vits"` | Model nhỏ nhất (24.8M), chạy CPU |
| `input_size` | `518` | Độ phân giải inference |
| `device` | `"auto"` | auto/cpu/cuda/mps |
| `space_url` | HF gradio space | Dùng cho mode gradio |
| `checkpoint` | `""` | Đường dẫn weights local (trống = tải HF) |

### Chi tiết `CAMERA` (phần logic cốt lõi)
```python
CAMERA = { "fx": 518.0, "fy": 518.0, "cx": 257.5, "cy": 257.5 }
```
Dùng công thức: `x=(u-cx)*d/fx ; y=(v-cy)*d/fy ; z=d`

---

# 2️⃣ FILE: `src/main.py` — ĐIỂM VÀO CHÍNH (Orchestrator)

> Nhóm: **Điều phối cả Logic + AI**. Gồm 4 hàm.

| Hàm | Kiểu | Mô tả |
|-----|------|-------|
| `_resolve_depth(rgb, mode, size)` | private | Chọn & chạy nguồn depth; tự fallback về synthetic nếu mode `auto` lỗi |
| `run_pipeline(image_path, output_path, mode, input_size)` | main | Chạy pipeline 4 bước đầy đủ trên CLI |
| `_ui_predict(image, mode, input_size)` | callback | Hàm xử lý khi bấm nút trên giao diện web |
| `launch_ui(mode_default)` | UI | Mở giao diện web Gradio trên `127.0.0.1:7860` |
| `main()` | entry | Parse CLI args, quyết định `--ui` hay pipeline |

### `_resolve_depth()` — chọn nguồn depth (chi tiết)
```python
def _resolve_depth(rgb, mode, size) -> (depth, mode_da_dung):
    if mode == "auto":
        try: chạy gradio (online) → trả depth, "gradio"
        except: → depth_synthetic(...) , "synthetic"   # fallback
    else:
        provider = build_depth_provider(mode, **cfg.AI)
        depth = provider(rgb, input_size=size)
        return depth, mode
```

### `run_pipeline()` — pipeline 4 bước
| Bước | Thao tác | Module gọi |
|------|----------|-----------|
| 1/4 | Đọc ảnh → RGB | `io.read_image_rgb` (Logic) |
| 2/4 | Sinh depth map | `_resolve_depth` → provider (AI) |
| 3/4 | Chiếu ngược → point cloud | `geometry.depth_to_pointcloud` (Logic) |
| 4/4 | Xuất .ply + colormap | `io.write_ply` + `io.save_depth_colormap` (Logic) |

### Args CLI
| Flag | Mặc định | Ý nghĩa |
|------|----------|---------|
| `--image` | `inputs/sample.jpg` | Ảnh đầu vào |
| `--output` | `outputs/output.ply` | File .ply xuất ra |
| `--mode` | `auto` | auto/gradio/synthetic/torch |
| `--input-size` | `None` | Độ phân giải inference |
| `--ui` | False | Mở giao diện web Gradio |

---

# 3️⃣ FILE: `src/logic/geometry.py` — HÌNH HỌC (TRÁI TIM 2D→3D)

> Nhóm: **PHẦN LOGIC**. Chỉ dùng numpy, KHÔNG cần torch. 2 hàm.

### Hàm `depth_to_pointcloud(...)` — quan trọng nhất
**Mục đích:** Biến depth map 2D thành bộ điểm 3D bằng camera pinhole.

**Tham số:**
| Param | Mặc định | Ý nghĩa |
|-------|----------|---------|
| `depth` | bắt buộc | Mảng 2D (H,W) giá trị chiều sâu |
| `image_rgb` | None | Ảnh RGB lấy màu; None = không lấy màu |
| `fx, fy` | 518.0 | Tiêu cự pixel |
| `cx, cy` | None | Tâm ảnh; None = tự lấy giữa |
| `max_depth` | None | Ngưỡng lọc nền xa |
| `subsample_step` | 1 | Giữ mỗi N pixel (giảm số điểm) |
| `with_color` | True | Có gắn màu không |

**Thuật toán (công thức pinhole):**
```
1. Tạo lưới tọa độ pixel (u, v)
2. Với từng pixel có depth d:
     x = (u - cx) * d / fx
     y = (v - cy) * d / fy
     z = d
3. Gộp thành mảng (H, W, 3)
4. Lọc: max_depth (bỏ điểm xa), subsample (lấy mẫu thưa)
5. Lấy màu RGB từ ảnh gốc (chuẩn hóa về 0..1)
→ trả (points N×3, colors N×3)
```

**Trả về:**
- `points`: (N, 3) float32 — tọa độ 3D
- `colors`: (N, 3) float32 0..1 — màu, hoặc None

### Hàm `remove_outliers_statistical(points, k, std_ratio)`
> SKELETON — chưa hoàn thiện. Dùng để loại điểm nhiễu (outlier).
- **Ý tưởng:** dùng KD-tree tìm k láng giềng gần nhất, tính khoảng cách trung bình; điểm nào vượt ngưỡng `mean + std_ratio*std` thì loại.
- **Hiện tại:** `raise NotImplementedError` — code mẫu nằm trong comment (dùng `scipy.spatial.cKDTree`).
- **Thay thế gợi ý:** `open3d.geometry.PointCloud.remove_statistical_outlier`.

---

# 4️⃣ FILE: `src/logic/io.py` — ĐỌC/GHI FILE

> Nhóm: **PHẦN LOGIC**. 4 hàm.

| Hàm | Mô tả |
|-----|-------|
| `read_image_rgb(path)` | Đọc ảnh → mảng RGB (H,W,3). Ném FileNotFoundError/ValueError nếu lỗi |
| `write_ply(path, points, colors)` | Tự ghi file PLY ASCII chuẩn (không cần open3d) |
| `save_depth_colormap(depth, path)` | Chuẩn hóa depth rồi vẽ colormap jet bằng matplotlib → PNG |
| `write_mesh_placeholder(path, msg)` | Ghi file .obj trống kèm ghi chú (mesh chưa bật) |

### `read_image_rgb()` chi tiết
1. Kiểm tra file tồn tại → nếu không `FileNotFoundError`.
2. `cv2.imread` → nếu None `ValueError` (ảnh hỏng).
3. `cv2.cvtColor(COLOR_BGR2RGB)` → trả RGB.

### `write_ply()` — xuất point cloud
Ghi header PLY chuẩn:
```
ply
format ascii 1.0
element vertex N
property float x/y/z
property uchar red/green/blue   (nếu có màu)
end_header
<dòng: x y z r g b>
```
- Chuyển `points` về float32, `colors` về uint8 (0–255).
- Tự tạo thư mục cha nếu chưa có.

### `save_depth_colormap()` chi tiết
1. Chuẩn hóa: `d=(depth-min)/(max-min)` (tránh chia 0 bằng `+1e-9`).
2. Vẽ bằng `matplotlib` (`Agg` backend — không cần hiển thị cửa sổ).
3. Dùng `cmap="jet"`, thêm colorbar, lưu PNG.

---

# 5️⃣ FILE: `src/ai/depth_providers.py` — CHỌN NGUỒN DEPTH

> Nhóm: **PHẦN AI**. Trái tim của phần AI — bọc 3 nguồn depth. 4 hàm.

| Hàm | Nguồn | Cần gì |
|-----|-------|--------|
| `depth_torch(rgb, input_size, encoder, checkpoint, device)` | Local GPU/CPU | torch + weights |
| `depth_gradio_client(rgb, input_size, space_url)` | Online HF Server | gradio_client + mạng |
| `depth_synthetic(rgb, input_size)` | Giả lập numpy | không (sẵn có) |
| `build_depth_provider(mode, **kwargs)` | Factory | — |

### `depth_torch()` — DepthAnythingV2 local
1. Import torch + thêm repo `gitprojectsthamkhao/Depth-Anything-V2` vào `sys.path`.
2. Import `DepthAnythingV2` từ `depth_anything_v2.dpt`.
3. Chọn config theo encoder (vits/vitb/vitl).
4. Tự chọn device: cuda nếu có GPU, ngược lại cpu.
5. Tải weights: từ checkpoint cục bộ, hoặc `hf_hub_download` từ HuggingFace.
6. `model.infer_image(rgb, input_size)` → depth.
- Ném ImportError nếu thiếu torch.

### `depth_gradio_client()` — online, không cần torch
1. Ghi ảnh tạm `.png`.
2. Tạo `gradio_client.Client(space_url)`.
3. `client.predict(image, input_size, api_name="/predict")`.
4. Parse kết quả (đường dẫn file / dict / mảng) → depth.
- Ném ImportError nếu thiếu gradio_client.

### `depth_synthetic()` — depth giả lập (chạy ngay)
1. Tính ảnh xám trung bình kênh màu → sáng = gần.
2. Tạo lưới, tính khoảng cách tới tâm → trọng số trung tâm (vật chính ở giữa).
3. Kết hợp: `depth = 0.2 + 0.8*(0.6*sáng + 0.4*trungtâm)`.
4. Trả depth float32.

### `build_depth_provider()` — Factory
1. `functools.partial` gắn sẵn tham số khớp với từng hàm.
2. Filter kwargs hợp lệ qua `__code__.co_varnames` để tránh TypeError.
3. Trả về hàm `depth(rgb, input_size)`.

> **Lưu ý:** sau thay đổi gom folder, đường dẫn repo đã được sửa thành `gitprojectsthamkhao`.

---

# 6️⃣ FILE: `src/ai/model_zoo.py` — WRAPPER MODEL AI

> Nhóm: **PHẦN AI**. Nơi DUY NHẤT chứa torch model. Class + 3 hàm.

| Thành phần | Kiểu | Mô tả |
|------------|------|-------|
| `_MODEL_CONFIGS` | dict | Cấu hình 4 encoder (vits/vitb/vitl/vitg) |
| `_default_checkpoint_url` | dict | URL tải weights từ HF |
| `DepthAnythingWrapper` | class | Bọc DepthAnythingV2 |
| `build_depth_model(ai_cfg)` | hàm | Tạo wrapper từ config |
| `run_depth_model(model, rgb, input_size)` | hàm | Chạy model |

### Class `DepthAnythingWrapper`
| Method | Mô tả |
|--------|-------|
| `__init__(encoder, checkpoint, device)` | Nạp config, kiểm tra encoder hợp lệ |
| `load_model()` | Import torch + DAV2, chọn device, tải weights, `eval()` |
| `_load_weights(torch)` | Tải weights từ checkpoint hoặc HF; map_location='cpu' |
| `infer_depth(rgb, input_size)` | Gọi `model.infer_image` → trả depth |

> Class này thuộc phần AI "truyền thống", nhưng pipeline hiện dùng `depth_providers` cho đơn giản hơn.

---

# 7️⃣ FILE: `src/ai/hf_fallback.py` — DEPTH ONLINE (HF API)

> Nhóm: **PHẦN AI** (nhẹ). Lấy depth qua HuggingFace Inference API — không cần torch local.

| Hàm | Mô tả |
|-----|-------|
| `depth_from_hf_api(rgb, model_id, use_torch)` | Gửi ảnh lên HF → trả depth map |
| `_depth_with_transformers(rgb, model_id)` | Fallback dùng transformers pipeline (cần torch) |

### `depth_from_hf_api()` chi tiết
1. Nếu `use_torch=True` → gọi `_depth_with_transformers`.
2. Tạo `huggingface_hub.InferenceClient(model_id)`.
3. Encode ảnh thành PNG bytes.
4. `client.image_to_image(...)` → nhận depth.
5. Parse kết quả (dict có 'depth' hoặc ảnh trực tiếp) → numpy depth.
6. Nếu 3 kênh → lấy channel 0.

> Khuyến nghị `use_torch=False` để tránh kéo torch vào.

---

## 🧾 BẢNG TỔNG HỢP : FILE ↔ HÀM ↔ VAI TRÒ

| File | Hàm | Nhóm | Vai trò ngắn |
|------|-----|------|-------------| 
| `main.py` | `run_pipeline` | Điều phối | Pipeline 4 bước 2D→3D |
| `main.py` | `_resolve_depth` | Điều phối | Chọn nguồn depth + fallback |
| `main.py` | `launch_ui` | UI | Web Gradio demo |
| `main.py` | `_ui_predict` | callback | Xử lý bấm nút web |
| `config.py` | (hằng số) | Cấu hình | Mọi tham số tập trung |
| `logic/geometry.py` | `depth_to_pointcloud` | LOGIC | Chiếu ngược pinhole ★ |
| `logic/geometry.py` | `remove_outliers_statistical` | LOGIC | (skeleton) loại nhiễu |
| `logic/io.py` | `read_image_rgb` | LOGIC | Đọc ảnh RGB |
| `logic/io.py` | `write_ply` | LOGIC | Ghi point cloud .ply |
| `logic/io.py` | `save_depth_colormap` | LOGIC | Lưu ảnh depth màu |
| `logic/io.py` | `write_mesh_placeholder` | LOGIC | Stub mesh |
| `ai/depth_providers.py` | `depth_torch` | AI | Depth local (GPU) |
| `ai/depth_providers.py` | `depth_gradio_client` | AI | Depth online (HF) |
| `ai/depth_providers.py` | `depth_synthetic` | AI | Depth giả lập (no dep) |
| `ai/depth_providers.py` | `build_depth_provider` | AI | Factory chọn nguồn |
| `ai/model_zoo.py` | `DepthAnythingWrapper` | AI | Wrapper DAV2 |
| `ai/model_zoo.py` | `build_depth_model` | AI | Tạo wrapper |
| `ai/model_zoo.py` | `run_depth_model` | AI | Chạy inference |
| `ai/hf_fallback.py` | `depth_from_hf_api` | AI | Depth qua HF API |
| `ai/hf_fallback.py` | `_depth_with_transformers` | AI | Fallback transformers |

---

## ⭐ 3 HÀM QUAN TRỌNG NHẤT ĐỂ BÁO CÁO

1. **`geometry.depth_to_pointcloud()`** — trái tim của bài: nó dùng công thức camera pinhole biến pixel 2D + depth thành tọa độ 3D thật. Đây là nơi "2D thành 3D".
2. **`ai/depth_providers.depth_synthetic()`** — minh chứng cách tạo depth; chọn được nguồn AI khác (torch/gradio) chỉ bằng đổi `mode`.
3. **`main.run_pipeline()`** — bộ khung 4 bước: đọc ảnh → depth → chiếu ngược → xuất file, đúng tinh thần tách Logic/AI.

---

*File dùng khi báo cáo trước lớp hoặc để tự ôn lại từng phần code.*