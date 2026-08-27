# 🧭 DỰ ÁN 2D → 3D OBJECT RECONSTRUCTION

> **Mục đích:** Tìm hiểu & xây dựng một pipeline biến ảnh **2D** thành mô hình **3D** (point cloud / mesh), học theo 2 hệ thống nổi tiếng:
> - **NVIDIA 3DObjectReconstruction** — pipeline nhiều view, chất lượng cao.
> - **Depth-Anything-V2** — model nhẹ, 1 ảnh → depth.
>
> ✅ Code chạy được trên máy yếu (CPU hoặc GPU RTX 3050 4GB). Không cần GPU 24GB như NVIDIA.

---

# 📖 CÁCH ĐỌC DỰ ÁN NÀY (THEO TRÌNH TỰ)

> 👉 Đây là **bản dẫn đường** chính. Đọc lần lượt để hiểu từ nền tảng → chi tiết → code.

---

## BƯỚC 1 — Hiểu TỔNG QUAN & LÝ THUYẾT (đọc trước, đừng đọc code vội)

Đọc các file trong **`docs/`** theo đúng số thứ tự:

| Bước | File | Bạn sẽ nắm được |
|------|------|-----------------|
| 1.1 | [`docs/00-MucLuc.md`](docs/00-MucLuc.md) | Bản đồ toàn bộ tài liệu, cách đọc tối ưu |
| 1.2 | [`docs/01-2D-to-3D-TongQuan.md`](docs/01-2D-to-3D-TongQuan.md) | **Nền tảng:** vì sao 2D thiếu chiều sâu, 4 bước chính, công thức pinhole |
| 1.3 | [`docs/06-NguyenLy-ChiTiet.md`](docs/06-NguyenLy-ChiTiet.md) | **Đào sâu:** disparity, pose tracking, bundle adjustment, SDF/NeRF, SAM2, self-attention... |
| 1.4 | [`docs/02-CoChe-NVIDIA.md`](docs/02-CoChe-NVIDIA.md) | Cách NVIDIA giải quyết (4 giai đoạn) |
| 1.5 | [`docs/03-CoChe-DepthAnythingV2.md`](docs/03-CoChe-DepthAnythingV2.md) | Cách Depth-Anything-V2 giải quyết (1 ảnh → depth) |
| 1.6 | [`docs/04-SoSanh-NVIDIA-vs-DAV2.md`](docs/04-SoSanh-NVIDIA-vs-DAV2.md) | So sánh 2 hệ, khi nào dùng cái nào |
| 1.7 | [`docs/07-Khong-AI-Va-YeuCauMay.md`](docs/07-Khong-AI-Va-YeuCauMay.md) | Có cách KHÔNG-AI không? + Yêu cầu máy khi tải model về |

> ⏱️ Mất khoảng **30–60 phút** để đọc trọn bước này. Nếu chỉ xem nhanh: đọc tóm tắt đầu file `01` + bảng so sánh file `04`.

---

## BƯỚC 2 — Đọc SOURCE CODE của project (sau khi hiểu lý thuyết)

Đọc [`docs/TOM TAT SOURCE CODE.md`](docs/TOM%20TAT%20SOURCE%20CODE.md) để biết **từng file, từng hàm làm gì**. Trình tự đề xuất:

| Thứ tự | File | Vai trò |
|--------|------|---------|
| 1 | `src/main.py` | Điểm vào: nối toàn bộ pipeline |
| 2 | `src/config.py` | Mọi tham số (camera, AI, paths) |
| 3 | `src/logic/geometry.py` | ⭐ Chiếu ngược pinhole → point cloud |
| 4 | `src/logic/io.py` | Đọc ảnh, ghi .ply, lưu depth |
| 5 | `src/ai/depth_providers.py` | Chọn nguồn depth (synthetic/gradio/torch) |
| 6 | `src/ai/model_zoo.py` | Wrapper Depth-Anything-V2 |
| 7 | `src/ai/hf_fallback.py` | Depth online qua HuggingFace |

> Sau bước này đọc [`docs/05-LienHe-ProjectCuaBan.md`](docs/05-LienHe-ProjectCuaBan.md) để nối lý thuyết vào code bạn vừa đọc.

---

## BƯỚC 3 — Xem SOURCE GỐC tham khảo (trong `gitprojectsthamkhao/` — CHỈ LOCAL)

> ⚠️ **LƯU Ý QUAN TRỌNG:** `gitprojectsthamkhao/` chứa 2 repo của **giảng viên/người khác** (Depth-Anything-V2 & NVIDIA 3DObjectReconstruction). Tôi **KHÔNG push folder này lên GitHub** (không phải code của bạn, tránh vấn đề bản quyền & rác repo). Nó chỉ tồn tại **trên máy bạn** để tham khảo.
>
> - Trên GitHub, bạn không thấy folder này.
> - Nếu clone repo GitHub về máy khác và muốn tham khảo, tự clone lại:
>   ```powershell
>   git clone https://github.com/DepthAnything/Depth-Anything-V2.git
>   git clone https://github.com/NVIDIA/3DObjectReconstruction.git
>   ```

Cấu trúc 2 repo gốc (chỉ có trên máy bạn):

```
gitprojectsthamkhao/
├── Depth-Anything-V2/              # model depth 1-ảnh (thầy giao)
│   ├── README.md                   # đọc đầu tiên
│   ├── depth_anything_v2/dpt.py    # model chính (DINOv2 + DPT head)
│   ├── depth_anything_v2/dinov2.py # backbone ViT
│   ├── run.py                      # chạy depth trên ảnh
│   ├── app.py                      # demo Gradio
│   └── metric_depth/               # bản depth có đơn vị mét
└── NVIDIA-3DObjectReconstruction/  # pipeline 3D nặng (thầy giao)
    ├── README.md                   # đọc đầu tiên
    ├── data/configs/base.yaml      # cấu hình toàn pipeline
    ├── src/nvidia/objectreconstruction/
    │   ├── cli/main.py             # điều phối 4 giai đoạn
    │   ├── networks/sam2infer.py   # giai đoạn 1: segmentation
    │   ├── networks/foundationstereo_onnx.py  # giai đoạn 2: depth stereo
    │   ├── networks/nvbundlesdf.py # giai đoạn 3: pose tracking
    │   └── networks/nerf_runner.py # giai đoạn 4: SDF/NeRF + texture
    └── notebooks/3d_object_reconstruction_demo.ipynb  # demo hướng dẫn
```

> 🔍 Mẹo đọc: đừng đọc hết code NVIDIA. Chỉ đọc `README.md`, `configs/base.yaml`, `cli/main.py`, và nhìn vào cấu trúc `networks/` để hiểu **4 giai đoạn được tổ chức ra sao**.

---

## BƯỚC 4 — CHẠY demo (sau khi đã hiểu)

### 4.1 Chạy NGAY (không cần cài thêm — máy có numpy/opencv/matplotlib)

```powershell
cd E:\ThiGiacMayTinh\2Dto3D
python -m src.main --image inputs/sample.jpg --mode synthetic
```

Kết quả trong `outputs/`:
- `output.ply` — point cloud, mở bằng **CloudCompare / MeshLab / Blender**
- `depth_colormap.png` — ảnh depth dạng màu

### 4.2 Các chế độ depth

| Mode | Mô tả | Cần |
|------|-------|-----|
| `synthetic` | depth tổng hợp (minh họa, chạy ngay) | không |
| `gradio` | Depth-Anything-V2 online (AI thật, không cần GPU) | `pip install gradio_client` + mạng |
| `torch` | Depth-Anything-V2 local (AI thật, dùng GPU 3050) | `pip install torch` |
| `auto` | thử gradio → lỗi mạng tự fallback synthetic | tùy |

```powershell
python -m src.main --image inputs/sample.jpg --mode gradio    # online
python -m src.main --image inputs/sample.jpg --mode torch     # GPU local
python -m src.main --image inputs/sample.jpg --mode auto      # tự động
```

### 4.3 Giao diện web (Gradio)

```powershell
pip install gradio
python -m src.main --ui
# mở http://127.0.0.1:7860
```

---

## 🗂️ CẤU TRÚC THƯ MỤC TỔNG THỂ

```
2Dto3D/
├── README.md                     # ← BẠN ĐANG Ở ĐÂY (bản dẫn đường)
├── docs/                         # 📚 TÀI LIỆU — đọc theo BƯỚC 1 & 2
│   ├── 00-MucLuc.md
│   ├── 01-2D-to-3D-TongQuan.md
│   ├── 02-CoChe-NVIDIA.md
│   ├── 03-CoChe-DepthAnythingV2.md
│   ├── 04-SoSanh-NVIDIA-vs-DAV2.md
│   ├── 05-LienHe-ProjectCuaBan.md
│   ├── 06-NguyenLy-ChiTiet.md
│   ├── 07-Khong-AI-Va-YeuCauMay.md
│   └── TOM TAT SOURCE CODE.md
├── src/                          # 💻 CODE CHÍNH
│   ├── main.py
│   ├── config.py
│   ├── logic/                    # PHẦN LOGIC (không cần AI)
│   │   ├── geometry.py
│   │   └── io.py
│   └── ai/                       # PHẦN AI
│       ├── depth_providers.py
│       ├── model_zoo.py
│       └── hf_fallback.py
├── gitprojectsthamkhao/          # 📦 (CHỈ LOCAL — KHÔNG push lên GitHub)
│   │                             #    2 repo gốc tham khảo, tự clone nếu cần
├── inputs/                       # 🖼️ ẢNH đầu vào
├── outputs/                      # 📤 KẾT QUẢ (.ply, depth_colormap.png)
├── KẾ HOẠCH 2D SANG 3D.md        # Kế hoạch 4 bước (Refine→Data→Feature→Technical)
├── requirements.txt
└── .gitignore
```

---

## 📌 TÓM TẮT 4 BƯỚC ĐỌC

| Bước | Làm gì | Để nắm |
|------|--------|--------|
| **1** | Đọc `docs/00 → 07` theo thứ tự | Lý thuyết 2D→3D, cơ chế 2 hệ |
| **2** | Đọc `docs/TOM TAT SOURCE CODE.md` + code `src/` | Từng file, từng hàm |
| **3** | Xem source gốc trong `gitprojectsthamkhao/` | Cấu trúc 2 repo chuẩn |
| **4** | Chạy demo + mở `outputs/*.ply` | Thấy kết quả thực tế |

> 💡 **Nguyên tắc vàng:** hiểu lý thuyết (bước 1) TRƯỚC rồi mới đọc code (bước 2). Đừng đọc code khi chưa hiểu depth là gì.
