# 07. Depth KHÔNG-AI có không? + Yêu cầu máy khi tải NVIDIA / DAV2

> Trả lời 2 câu hỏi quan trọng:
> 1. Có thuật toán **không-AI** tính depth từ màu sắc không?
> 2. Tải NVIDIA / Depth-Anything-V2 về máy cần **thông số gì**?

---

## PHẦN 1 — KHÔNG PHẢI CHỈ CÓ AI MỚI LÀM ĐƯỢC DEPTH

### 1. Sự thật: Có nhiều cách tính depth KHÔNG dùng AI

AI (học sâu) là cách **phổ biến nhất hiện nay** vì chính xác và linh hoạt. Nhưng trước khi có học sâu, người ta vẫn tính depth bằng **toán + hình học + giả định vật lý**:

| Phương pháp | Loại | Nguyên lý | Cần gì | Độ chính xác |
|-------------|------|-----------|--------|--------------|
| **Stereo matching cổ điển** (SGBM trong OpenCV) | Không AI | So disparity 2 mắt (xem file 06-B) | 2 camera | Tốt |
| **Structure from Motion (SfM)** (vd COLMAP) | Không AI | Nhiều ảnh + khớp điểm → dựng lại điểm 3D | Nhiều ảnh từ góc khác | Tốt |
| **Shape from Shading (SFS)** | Không AI | Độ sáng/tối bề mặt → suy độ nghiêng → depth | 1 ảnh + giả định ánh sáng | Thấp, dễ sai |
| **Depth from Focus/Defocus** | Không AI | Ảnh nét vs mờ → suy khoảng cách | Ảnh đặc biệt (nhiều tiêu cự) | Trung bình |
| **Photometric stereo** | Không AI | Nhiều ảnh cùng vật, đổi hướng đèn | Thiết bị đặc biệt | Cao |

→ **Vậy từ "màu sắc" thuần túy (1 ảnh RGB duy nhất, không có điều kiện) thì KHÓ**: màu sắc không nói lên khoảng cách. Nhưng từ **độ sáng/shading** có thể suy luận gián tiếp (Shape from Shading) — chỉ là kết quả mơ hồ và dễ sai (vật cùng màu, cùng độ sáng ở nhiều chỗ khác nhau).

### 2. Vậy AI giỏi hơn ở chỗ nào?

- AI (DAV2) **học từ hàng triệu ảnh** → "đoán" depth hợp lý ngay cả ảnh không có giả định rõ (bóng đổ, mờ, kích thước, kinh nghiệm thế giới).
- Các thuật toán cổ điển dựa **giả định cứng** (ánh sáng 1 hướng, bề mặt mịn...) → dễ sập với ảnh thực.
- AI **một ảnh** trong khi cổ điển thường cần **điều kiện** (2 mắt, nhiều ảnh, thiết bị).

> Kết luận PHẦN 1: **Có thuật toán không-AI**, nhưng để "1 ảnh bình thường → depth" thì **AI là lựa chọn thực dụng nhất**. Nếu bạn có **2 camera** hoặc **nhiều ảnh**, có thể dùng OpenCV SGBM / COLMAP (không AI, chạy CPU, nhẹ) — đây chính là hướng "nhẹ" bạn hỏi.

---

## PHẦN 2 — TRONG NVIDIA vs DAV2 CÓ MODEL NÀO NHẸ KHÔNG?

### 1. Depth-Anything-V2: CÓ model rất nhẹ

| Model | Params | Checkpoint | Yêu cầu |
|-------|--------|-----------|---------|
| **`vits` (Small)** | 24.8M | ~50MB | **Chạy được trên CPU**, RAM thấp ⭐ |
| `vitb` (Base) | 97.5M | ~400MB | GPU nhỏ / CPU chậm hơn |
| `vitl` (Large) | 335M | ~1.3GB | GPU ≥ 8GB |
| `vitg` (Giant) | 1.3B | ~5GB | GPU ≥ 24GB |

→ `vits` là model nhẹ bạn cần. Đây là lý do project của bạn mặc định `encoder="vits"`.

### 2. NVIDIA 3DObjectReconstruction: Không có phiên bản nhẹ

Pipeline NVIDIA yêu cầu **4 module AI cùng lúc** (SAM2 + FoundationStereo + BundleSDF + NeRF) → **không có bản "nhẹ"**. Đó là pipeline hạng nặng, thiết kế cho GPU chuyên nghiệp.

### 3. Nếu muốn nhẹ thật sự (KHÔNG AI)

- **OpenCV StereoSGBM** (stereo cổ điển): chạy CPU, chỉ cần numpy + opencv — bạn ĐÃ có sẵn.
- **COLMAP / OpenMVG** (SfM): chạy CPU với vài chục ảnh.
- → Đây là hướng "không tải AI" phù hợp máy yếu nếu bạn chấp nhận phức tạp hơn (cần 2 ảnh / nhiều ảnh).

---

## PHẦN 3 — YÊU CẦU MÁY KHI TẢI VỀ

### Bảng yêu cầu tổng hợp

| | **Depth-Anything-V2 `vits`** | **DAV2 `vitl`** | **DAV2 `vitg`** | **NVIDIA full pipeline** |
|---|:---:|:---:|:---:|:---:|
| GPU | Không bắt buộc (CPU OK) | ≥ 8GB VRAM | ≥ 24GB VRAM | **24GB VRAM** (CUDA 7.0+) |
| CPU | Yếu OK | Trung bình | Mạnh | 8-core |
| RAM | 4GB là đủ | 16GB | 32GB | **32GB** |
| Ổ cứng | ~2GB | ~5GB | ~10GB | **100GB+** |
| Hệ điều hành | Windows/Linux/Mac | Linux | Linux | **Linux Ubuntu 22.04** + Docker |
| Đơn vị đo depth | Relative (tương đối) | Relative | Relative | Metric (mét) |

> Nguồn: README chính thức của NVIDIA (hardware requirements) + thông số model DAV2.

### Với MÁY CỦA BẠN (RTX 3050 4GB)

| Việc bạn muốn | Chạy được? |
|---------------|-----------|
| DAV2 `vits` trên GPU 3050 | ✅ **Rất mượt** (model nhỏ, 4GB thừa sức) |
| DAV2 `vitl` (335M) trên 3050 4GB | ⚠️ Có thể chạy nhưng **đầy VRAM**, nên giảm `input_size` |
| DAV2 `vitg` (1.3B) | ❌ Không (cần ≥24GB) |
| NVIDIA full pipeline | ❌ **Không** (cần 24GB + Linux + 32GB RAM + 100GB) |

→ **Kết luận thực tế:** máy bạn **chạy tốt DAV2 `vits`** (thậm chí `vitb`). **Không chạy nổi NVIDIA.** Vì vậy project dùng `vits` là lựa chọn tối ưu cho máy bạn.

---

## 🧭 Gợi ý kết hợp cho máy yếu

1. **Muốn AI, nhẹ nhất:** DAV2 `vits` — chạy CPU hoặc GPU 3050 (cài torch CPU/GPU).
2. **Muốn không AI, nhẹ nhất:** OpenCV StereoSGBM — cần 2 ảnh, chạy CPU.
3. **Muốn chất lượng hơn (nhiều ảnh):** COLMAP (SfM cổ điển) — chạy CPU với vài chục ảnh quay quanh vật.

---

➡️ Quay lại [00. Mục lục](00-MucLuc.md)