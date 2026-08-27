# 03. Cơ chế Depth-Anything-V2

> Depth-Anything-V2 (DAV2) **chỉ cần 1 ảnh** để đoán ra depth map. Toàn bộ "trí thông minh" nằm trong một **mạng neural** mà ta gọi là **DepthAnythingV2**. 
> File thật trong repo: `depth_anything_v2/dpt.py` (model), `depth_anything_v2/dinov2.py` (encoder).

---

## 1. Bức tranh tổng thể

```
ẢNH RGB 1 tấm (H×W×3)
        │
        ▼
┌──────────────────────────────────────────┐
│  BACKBONE: DINOv2 (Vision Transformer)   │  ← phần "hiểu hình ảnh"
│  - cắt ảnh thành 14×14 patch            │
│  - nhìn toàn cảnh + chi tiết             │
│  - trích 4 cấp đặc trưng (multi-scale)  │
└──────────────────────────────────────────┘
        │  đặc trưng
        ▼
┌──────────────────────────────────────────┐
│  HEAD: DPT ("Depth Prediction ...")       │  ← phần "đoán độ sâu"
│  - hợp nhất 4 cấp đặc trưng              │
│  - tinh lọc từng bước                    │
│  - xuất 1 kênh = depth                   │
└──────────────────────────────────────────┘
        │
        ▼
   DEPTH MAP (H×W) — mỗi pixel = độ sâu
```

---

## 2. Hai khối chính

### Khối A: **Backbone DINOv2** (encoder)
- Là một **Vision Transformer (ViT)**, kế thừa từ model DINOv2 (Meta) — một model "hiểu hình ảnh" nổi tiếng.
- **Cách hoạt động:**
  1. Cắt ảnh thành các **patch 14×14 pixel** (như cắt tranh thành ô).
  2. Xếp chúng thành chuỗi, chèn thêm **token vị trí** để máy biết thứ tự.
  3. Chạy qua nhiều lớp **Self-Attention**: mỗi ô "nhìn" tất cả các ô khác → hiểu ngữ cảnh toàn cục.
- **Vì sao tốt cho depth:** Attention cho phép model thấy **quan hệ xa** (vd: biết trần nhà ở trên, sàn ở dưới → suy diễn chiều sâu hợp lý).
- Trong source code (`dpt.py`), mỗi encoder có các tầng đặc trưng lấy ra (intermediate layers):
  - `vits`/`vitb` → tầng `[2,5,8,11]`
  - `vitl` → tầng `[4,11,17,23]`
  - `vitg` → tầng `[9,19,29,39]`

### Khối B: **DPT Head** (decoder)
- **DPT = Dense Prediction Transformer** — "bộ não nhỏ" chuyên **dựng dự đoán dày đặc** (dự đoán 1 giá trị cho MỌI pixel).
- Nhận **4 cấp đặc trưng** từ backbone (thô → tinh), rồi:
  1. **Project + upscale** từng cấp về cùng kích thước.
  2. **RefineNet** hợp nhất từng bước (đặc trưng tinh + thô) — như ráp tranh từ mờ đến rõ.
  3. **Output head**: 2 khối conv → ép về **1 kênh = depth** (với `relu` để depth luôn ≥ 0).

---

## 3. Chuyện Ảnh → Tensor (tiền xử lý trong `infer_image`)

Hàm `infer_image` (trong `dpt.py`) làm:
1. Đọc ảnh thô `(BGR)`.
2. **Resize** về kích thước là **bội số của 14** (14 là kích thước patch), mặc định `input_size=518`.
3. **Chuyển RGB**, chia `255`.
4. **Normalize** theo mean/std chuẩn ImageNet (`[0.485,0.456,0.406]` / `[0.229,0.224,0.225]`).
5. Chạy qua model → depth ở kích thước ảnh nhỏ.
6. **Upscale** về đúng kích thước ảnh gốc.

→ Nói gọn: **chuẩn hóa → dự đoán → phóng lại đúng kích thước gốc**.

---

## 4. Sinh 4 model có kích thước khác nhau

| Model | Params | Đặc trưng `features` | out_channels | Khả năng |
|-------|--------|---------------------|--------------|----------|
| `vits` (Small) | **24.8M** | 64 | [48,96,192,384] | Nhẹ, chạy CPU ⭐ |
| `vitb` (Base) | 97.5M | 128 | [96,192,384,768] | Cân bằng |
| `vitl` (Large) | 335M | 256 | [256,512,1024,1024] | Chất lượng cao, cần GPU |
| `vitg` (Giant) | 1.3B | 384 | [1536,...] | Tốt nhất (nếu đủ VRAM) |

→ Project của bạn dùng `vits` vì chạy vừa máy yếu (có thể chạy CPU).

---

## 5. Depth của DAV2 là "độ sâu tương đối" hay "tuyệt đối"?

- **Bản gốc (relative depth):** giá trị depth là **tương đối** (vật nào gần/vật nào xa), **chưa có đơn vị mét**.
- Có bản **metric depth** (trong `metric_depth/`): fine-tune thêm trên **Hypersim** (trong nhà) hoặc **Virtual KITTI** (ngoài trời) để ra depth **có đơn vị mét**.

> Project của bạn dùng bản tương đối + công thức pinhole. Tỉ lệ 3D giữ nguyên form vật, dù chưa có "mét" đúng thực tế — đủ để xem và hiểu hình dạng 3D.

---

## 6. Nó khác NVIDIA thế nào? (sơ bộ)

| | DAV2 | NVIDIA |
|---|------|--------|
| Số ảnh cần | **1** | Nhiều view / video |
| Depth từ | Suy luận AI (1 ảnh) | Disparity stereo (2 mắt) + nhiều view |
| Mặt sau vật | Không thấy | Thấy đủ (quay quanh) |
| Độ chính xác | Tương đối | Tuyệt đối, cao |
| Yêu cầu máy | Nhẹ (vits chạy CPU) | GPU 24GB |

> **Vai trò trong bài của bạn:** DAV2 giữ vai trò **bước ② ước lượng depth** (file 01). NVIDIA làm "cả gói" từ nhiều view.

➡️ Kế tiếp: [04. So sánh NVIDIA vs DAV2](04-SoSanh-NVIDIA-vs-DAV2.md) · quay lại [01](01-2D-to-3D-TongQuan.md)