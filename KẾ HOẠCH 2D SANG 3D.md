# KẾ HOẠCH & PHÂN TÍCH: 2D → 3D Object Reconstruction

> Tài liệu nghiên cứu và kế hoạch xây dựng dự án nhỏ về tái tạo vật thể 3D từ ảnh 2D.
> Áp dụng khung 4 bước của cô: **Refine Requirement → Data Understanding → Feature → Technical Solution**.

---

## Mục lục

1. [Tổng quan 3 dự án nguồn](#1-tổng-quan-3-dự-án-nguồn)
2. [Bước 1 – Refine Requirement (Phân tích yêu cầu)](#bước-1--refine-requirement)
3. [Bước 2 – Data Understanding (Hiểu dữ liệu)](#bước-2--data-understanding)
4. [Bước 3 – Feature (Xác định tính năng)](#bước-3--feature)
5. [Bước 4 – Technical Solution (Giải pháp kỹ thuật)](#bước-4--technical-solution)
6. [Workflow 2D → 3D chi tiết](#6-workflow-2d--3d-chi-tiet)
7. [Kế hoạch build dự án nhỏ (chạy trên máy yếu)](#7-kế-hoạch-build-dự-án-nhỏ)
8. [Lộ trình học tập](#8-lộ-trình-học-tập)

---

## 1. Tổng quan 3 dự án nguồn

| # | Dự án | Stack chính | Nhiệm vụ | Yêu cầu phần cứng |
|---|-------|-------------|----------|--------------------|
| 1 | [NVIDIA/3DObjectReconstruction](https://github.com/NVIDIA/3DObjectReconstruction) | SAM2, FoundationStereo, BundleSDF/Theseus, NeRF/InstantMesh | Pipeline **đầy đủ**: video/ảnh → mesh 3D hoàn chỉnh | GPU **24GB** (cần video, nhiều view) |
| 2 | [Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2) | ViT (DINOv2), depth head DPT | **Single-image depth estimation** (ước lượng chiều sâu từ 1 ảnh) | vits/large/vitg — bản small (24.8M params) chạy **được trên CPU** |
| 3 | [Depth-Anything-V2 HuggingFace Space](https://huggingface.co/spaces/depth-anything/Depth-Anything-V2) | Gradio + DAV2 | Demo web 2D → depth + point cloud | Chạy trên server HF (máy local không cần GPU) |

### Mối quan hệ giữa 3 dự án (điểm mấu chốt)

- **Depth-Anything-V2** là "trái tim" AI: nhận **1 ảnh 2D** → ra **depth map** (bản đồ chiều sâu). Đây là bước biến "phẳng" thành "có độ sâu".
- Project **NVIDIA** là pipeline **hoàn chỉnh cấp nghiên cứu**: dùng nhiều ảnh/video + kỹ thuật nặng (NeRF) để tạo mesh chất lượng cao — không phù hợp máy yếu.
- **HuggingFace Space** chỉ là **giao diện web** đóng gói Depth-Anything-V2 để dùng thử online, không cần cài GPU trên máy.

> **Kết luận chiến lược:** Cho dự án nhỏ chạy trên máy yếu, ta **tận dụng Depth-Anything-V2 (bản small) — không cần NVIDIA pipeline nặng**. NVIDIA project dùng để **học workflow chuẩn ngành**, còn demo thực tế dựa trên DAV2.

---

## Bước 1 – Refine Requirement

### 1.1 Mục tiêu bài toán
Chuyển đổi **một hoặc nhiều ảnh 2D** thành **biểu diễn 3D** (point cloud / mesh) của vật thể, chạy được trên máy tính cấu hình yếu (CPU, RAM hạn chế, không GPU 24GB).

### 1.2 Yêu cầu ràng buộc (Constraints)
- [x] **Phải chạy được trên máy yếu** → không dùng NeRF/SAM2/FoundationStereo nặng, không cần GPU 24GB.
- [x] Ưu tiên model nhỏ: Depth-Anything-V2‑small (~24.8M params).
- [x] Đầu ra phải **xem được**: file 3D chuẩn (.ply / .obj) mở bằng MeshLab / Blender / CloudCompare.
- [x] Chia tách rõ **Logic** (backend/flow) và **AI** (mô hình) theo yêu cầu của cô.
- [x] Tài liệu + code dễ học, có ví dụ.

### 1.3 Phạm vi (In scope / Out of scope)

| In scope | Out of scope (cho demo nhỏ) |
|----------|------------------------------|
| 1 ảnh → depth map | Video tracking (BundleSDF) |
| depth map → điểm 3D (point cloud) | NeRF / Volume Rendering |
| Xuất .ply / .obj | Texture baking phức tạp |
| Chạy CPU với model small | Nhiều view / SLAM |

### 1.4 KPI đánh giá
- Thời gian xử lý < 60s/ảnh trên CPU.
- Đầu ra .ply mở được trong công cụ 3D.
- Depth map trực quan (colormap).

---

## Bước 2 – Data Understanding

### 2.1 Dữ liệu đầu vào
- **Định dạng:** JPG / PNG (RGB 8-bit).
- **Kích thước:** DAV2 tự resize về bội số của 14 (ví dụ 518×518). Ảnh càng lớn → càng lâu trên CPU.
- **Đặc tính quan trọng:** ảnh 1 vật thể, nền đơn giản, ánh sáng rõ → depth chính xác hơn.

### 2.2 Dữ liệu trung gian (bên trong pipeline)
| Dữ liệu | Ý nghĩa | Kích thước |
|---------|---------|-----------|
| **Raw image** | Ảnh RGB đầu vào | H×W×3 |
| **Depth map** | Giá trị chiều sâu mỗi pixel (0..1 hoặc nghịch đảo) | H×W |
| **Colormap depth** | Depth hiển thị màu jet/inferno | H×W×3 |
| **Point cloud** | Bộ điểm (x, y, z) trong không gian 3D | N×3 (N = số pixel giữ lại) |

### 2.3 Dữ liệu đầu ra
- `output.ply` — point cloud chuẩn (có màu RGB từ ảnh gốc).
- (Tùy chọn) `depth_colormap.png` — ảnh depth trực quan.
- (Mở rộng) `mesh.obj` — dùng thêm BPA (Ball Pivoting) từ open3d.

### 2.4 Hiểu về camera model (quan trọng để hiểu depth→3D)
Công thức chiếu ngược (pinhole camera) — **đây là phần logic cốt lõi**:

```
Với mỗi pixel (u, v), depth d:
    x = (u - cx) * d / fx
    y = (v - cy) * d / fy
    z = d
```
Trong đó `fx, fy` = tiêu cự (focal length), `cx, cy` = tâm ảnh.
DAV2 dùng giả định camera tỉ lệ 2 (metric depth, giống script `depth_to_pointcloud.py` của dự án).

---

## Bước 3 – Feature

Từ yêu cầu thực tế, trích xuất các tính năng sản phẩm:

### F1. Tải ảnh đầu vào
- Nhận đường dẫn ảnh hoặc tải lên; kiểm tra tồn tại, đúng định dạng.

### F2. Sinh depth map (AI)
- Gọi Depth-Anything-V2-small → depth map H×W.

### F3. Hiển thị depth (trực quan hóa)
- Tạo colormap, lưu ảnh PNG.

### F4. Chuyển depth → điểm 3D (Logic)
- Áp dụng công thức pinhole → mảng N×3 điểm.
- (Tùy chọn) lọc bớt điểm nền/nhiễu (ngưỡng độ sâu, subsample).

### F5. Tạo point cloud màu (Logic)
- Ghép tọa độ 3D + màu RGB từ ảnh gốc.

### F6. Xuất file 3D
- Ghi `output.ply` (ASCII/binary) — đọc được bằng công cụ 3D phổ biến.

### F7. (Mở rộng) Sinh mesh
- Dùng open3d `create_from_point_cloud_ball_pivoting` → `mesh.obj`.

---

## Bước 4 – Technical Solution

### 4.1 Kiến trúc tổng thể (tách Logic / AI — theo đúng yêu cầu cô)

```
┌─────────────────────────────────────────────────────────┐
│                     MAIN / CLI (điều phối)               │
│  read_image → AI pipeline → logic transform → export    │
└──────────────┬──────────────────────────┬───────────────┘
               │                          │
     ┌─────────▼──────────┐     ┌─────────▼──────────────────┐
     │  PHẦN AI (AI)      │     │  PHẦN LOGIC (Logic/Backend)│
     │  model_zoo.py      │     │  geometry.py               │
     │  - load DAV2       │     │  - pinhole back-projection │
     │  - infer depth     │     │  - depth → pointcloud      │
     │  - (optional)      │     │  - filtering / subsample   │
     │    HF fallback     │     │  io.py                     │
     └────────────────────┘     │  - read image              │
                                │  - write .ply / .obj       │
                                └────────────────────────────┘
```

### 4.2 Phần Logic (Flow / Backend)
- **Đọc ảnh:** opencv / Pillow.
- **Chiếu ngược:** công thức pinhole (mục 2.4).
- **Tiền xử lý point cloud:** ngưỡng depth, loại điểm nền, subsample (giảm số điểm cho máy yếu).
- **Xuất file:** viết .ply (header + đỉnh + màu); tùy chọn mesh bằng open3d.

### 4.3 Phần AI (Mô hình)
- **Mô hình chính:** [Depth-Anything-V2-small](https://github.com/DepthAnything/Depth-Anything-V2) — ViT (DINOv2) encoder + DPT head, 24.8M params, chạy CPU.
- **Inference:** `model.infer_image(raw_image, input_size=518)` → depth numpy (đã khảo sát trong `depth_anything_v2/dpt.py`).
- **Chế độ dự phòng (không cần cài GPU):** gọi API/cache từ HuggingFace Space để sinh depth online — hoàn toàn không tốn tài nguyên máy.

### 4.4 Ngăn xếp công nghệ (cho bản build sau — khi bạn muốn chạy thử)
- Python 3.10 (đã có), numpy (đã có 2.2.6).
- **Bắt buộc cần thêm khi build chạy thật:** `torch` (CPU build: `pip install torch --index-url https://download.pytorch.org/whl/cpu`), `opencv-python`, `open3d` (không bắt buộc nếu chỉ xuất .ply thủ công) hoặc `trimesh`.
- HuggingFace caching: weights `depth-anything/Depth-Anything-V2-Small`.

---

## 6. Workflow 2D → 3D chi tiết

### 6.1 Workflow tổng quát (tóm tắt cả 3 dự án)
```
Ảnh 2D ──► [Depth Estimation] ──► Depth Map ──► [Chiếu ngược] ──► Điểm 3D
                                            └──► [Kết nối / Mesh] ──► Mesh 3D
```

### 6.2 Workflow Depth-Anything-V2 (dự án demo chính)
```
Input Image (RGB)
   │
   ▼
ViT Encoder (DINOv2) ── lấy 4 tầng đặc trưng (multi-scale)
   │
   ▼
DPT Depth Head (fusion + refine + output head)
   │
   ▼
Raw Depth Map (H×W)
   │  (interpolate về kích thước gốc)
   ▼
Depth Map + ColorMap  ──►  [Chiếu ngược pinhole]  ──►  Point Cloud (.ply)
```

### 6.3 Workflow NVIDIA 3DObjectReconstruction (pipeline nặng — học workflow ngành)
```
Video / Ảnh đa view
   │
   ▼
SAM2 (Segment Anything) ──► phân đoạn vật thể khỏi nền
   │
   ▼
FoundationStereo ──► ước lượng depth + normal từ cặp stereo
   │
   ▼
BundleSDF / Theseus ──► theo dõi pose camera (SLAM-like)
   │
   ▼
NeRF / Surface (SDF) ──► tái tạo bề mặt 3D liên tục
   │
   ▼
Texture Baking ──► Mesh 3D có màu hoàn chỉnh
```
> ✍️ **Ý nghĩa cho bài:** DAV2 minh họa bước **Depth Estimation**; ba bước SAM2/FoundationStereo/NeRF là các kỹ thuật nặng để nâng chất lượng, không bắt buộc cho demo nhỏ.

### 6.4 Dòng dữ liệu (`data flow`) giữa AI và Logic
| Giai đoạn | Phần | Dữ liệu vào | Dữ liệu ra |
|-----------|------|-------------|-----------|
| Sinh depth | AI | ảnh RGB | depth map (numpy H×W) |
| Hiển thị depth | Logic | depth map | colormap PNG |
| Chiếu ngược | Logic | depth + camera params | điểm 3D (N×3) |
| Xuất point cloud | Logic | điểm + màu | .ply |

---

## 7. Kế hoạch build dự án nhỏ

> Đây là kế hoạch cho phiên bản **chạy được trên máy yếu**. Bạn đã chọn chưa build code lúc này — mục này để chuẩn bị.

### 7.1 Cấu trúc thư mục đề xuất
```
2Dto3D/
├── README.md                 # Tài liệu hướng dẫn (tiếng Việt)
├── requirements.txt          # torch(cpu), numpy, opencv, open3d/trimesh
├── src/
│   ├── main.py               # CLI điều phối
│   ├── config.py             # cấu hình (focal, input_size, thresholds)
│   ├── logic/
│   │   ├── geometry.py       # pinhole back-projection, filter, subsample
│   │   └── io.py             # đọc ảnh, ghi .ply / .obj
│   └── ai/
│       ├── model_zoo.py      # load DAV2-small, infer depth
│       └── hf_fallback.py    # (tùy chọn) depth online qua HF Space
├── inputs/                   # ảnh mẫu
├── outputs/                  # depth_colormap.png, output.ply, mesh.obj
└── docs/
    ├── 4-steps-analysis.md   # tài liệu 4 bước (bản này)
    └── workflow.md           # sơ đồ workflow
```

### 7.2 Các bước triển khai (khi quyết định build)
1. Cài CPU torch: `pip install torch --index-url https://download.pytorch.org/whl/cpu`
2. Cài phụ thuộc: `pip install numpy opencv-python open3d pillow huggingface_hub`
3. Viết `config.py` (focal, size).
4. Viết `ai/model_zoo.py` load DAV2‑small từ HuggingFace + `infer_image`.
5. Viết `logic/geometry.py`: depth → mảng điểm 3D + lọc nền.
6. Viết `logic/io.py`: ghi `.ply` thủ công (không cần open3d) + tùy chọn mesh.
7. Viết `main.py` nối toàn bộ + CLI args.
8. Test với ảnh mẫu, mở `.ply` bằng MeshLab/Blender/CloudCompare.

### 7.3 Tối ưu cho máy yếu
- Dùng model **small** (24.8M) thay vì large.
- Giảm `input_size` (ví dụ 364 thay vì 518) khi RAM/CPU chật.
- Subsample point cloud (lấy 1/4 pixel) để giảm N điểm.
- Không load toàn bộ ảnh quá lớn; resize trước.

### 7.4 Rủi ro & phòng ngừa
| Rủi ro | Giải pháp |
|--------|-----------|
| Cài torch trên máy yếu chậm | Dùng CPU wheel, hoặc chọn chế độ HF online (không cài torch) |
| Depth nền nhiễu | Ngưỡng + chỉ giữ vật thể trung tâm |
| Chậm | Giảm input_size, subsample |
| Không có GPU | Dùng model small / HF Space fallback |

---

## 8. Lộ trình học tập (để hiểu sâu workflow)

1. **Hiểu depth estimation:** đọc README DAV2 + thử HF Space online (chạy 1 ảnh → depth, quan sát).
2. **Hiểu chiếu ngược:** vẽ mô hình pinhole; nắm công thức `x=(u-cx)d/fx`.
3. **Hiểu point cloud:** mở .ply trong CloudCompare; liên hệ tọa độ pixel ↔ 3D.
4. **Hiểu pipeline ngành (NVIDIA):** đọc README, xem trước/sau mỗi stage; biết vì sao cần pose tracking & NeRF.
5. **Triển khai demo nhỏ:** làm theo mục 7.2 → chạy được 2D→3D trên máy của bạn.

---

## Tài liệu tham khảo
- NVIDIA 3DObjectReconstruction: https://github.com/NVIDIA/3DObjectReconstruction
- Depth-Anything-V2: https://github.com/DepthAnything/Depth-Anything-V2
- DAV2 HF Space: https://huggingface.co/spaces/depth-anything/Depth-Anything-V2
- Depth-Anything-V2-Small weights: https://huggingface.co/depth-anything/Depth-Anything-V2-Small
