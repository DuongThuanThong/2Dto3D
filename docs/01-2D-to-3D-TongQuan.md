# 01. 2D → 3D: Chuyện gì thực sự xảy ra?

> Đây là tài liệu **nền tảng**. Đọc xong bạn sẽ hiểu vì sao "ảnh 2D" không đủ để làm 3D, và vì sao phải cần những bước xử lý dưới đây.

---

## 🧪 Tóm tắt 6 dòng (đọc nhanh)

1. Ảnh 2D chỉ có `x, y` (vị trí) + màu RGB — **thiếu chiều sâu `z`**.
2. Để 3D, mỗi pixel cần thêm con số `depth` (khoảng cách từ camera).
3. Depth không có sẵn trong 1 ảnh → phải **đoán/ước lượng** (đây là lúc AI vào).
4. Kiểu ước lượng khác nhau → 2 trường phái: **nhiều ảnh/video** (NVIDIA) vs **1 ảnh** (DepthV2).
5. Có depth rồi → dùng **toán hình học (pinhole)** chiếu pixel 2D thành tọa độ 3D.
6. Gộp các điểm 3D → **point cloud** hoặc **mesh** = mô hình 3D hoàn chỉnh.

---

## 1. Vấn đề gốc: ảnh 2D thiếu cái gì?

Một bức ảnh kỹ thuật số là một **lưới pixel** `(chiều dài W, chiều cao H)`. Mỗi pixel chứa:

| Thành phần | Ký hiệu | Mô tả |
|-----------|---------|-------|
| Tọa độ ngang | `x` (hay `u`) | Cột bao nhiêu |
| Tọa độ dọc | `y` (hay `v`) | Hàng bao nhiêu |
| Màu sắc | `R, G, B` | Đỏ - Lục - Lam |

→ **Không có `z`, không có khoảng cách.** Bức ảnh là một "mặt phẳng", thiếu hoàn toàn chiều sâu.

> Mắt bạn thấy "cái cốc gần, cái ghế xa" là do **não** suy luận từ kinh nghiệm (bóng, kích thước, tương quan giữa 2 mắt). Máy tính nhìn file ảnh thì không có suy luận đó — nó chỉ thấy ma trận màu.

---

## 2. Vậy cần gì để 1 ảnh thành 3D?

Về cơ bản, phải bổ sung **một con số depth `d` cho mỗi pixel**:

```
pixel (u, v) + depth d  =  một điểm trong không gian 3D
```

Con số `d` này là toàn bộ "bí mật". Có đúng depth → hoàn toàn dựng được 3D bằng toán. **Thiếu depth → không có gì để dựng.**

→ **Vì việc phải "đoán ra depth" từ hình ảnh, ta cần AI.** Đây chính là lý do dự án của bạn cần AI (mà bạn từng thắc mắc — câu trả lời đã ở phần đầu file này).

---

## 3. Quy trình chung: 1 ảnh phải qua những bước nào?

Toàn bộ pipeline 2D → 3D có thể gói trong **4 bước lớn**:

```
① ĐỌC & TIỀN XỬ LÝ ẢNH
     ảnh RGB → chuẩn hóa, resize (bội số của 14), màu [0,1]
          │
          ▼
② ƯỚC LƯỢNG DEPTH (chữ "AI" nằm ở đây)
     ảnh → [AI] → depth map (ma trận H×W, mỗi ô = độ sâu)
          │
          ▼
③ CHIẾU NGƯỢC / TÁI TẠO HÌNH HỌC (chữ "Logic/Toán" nằm ở đây)
     depth + tham số camera → tọa độ 3D (point cloud)
          │
          ▼
④ TẠO BỀ MẶT & XUẤT FILE
     point cloud → mesh (tùy chọn) → file .ply / .obj
```

Dưới đây là chi tiết từng bước xử lý ảnh.

---

## 4. Từng bước xử lý hình ảnh (chi tiết)

### Bước ① — Đọc & tiền xử lý ảnh
**Vấn đề:** ảnh thô khó đưa vào mạng AI.

Xử lý:
- Đọc ảnh → mảng `(H, W, 3)` RGB.
- **Regsize** về kích thước chuẩn mà mạng yêu cầu (DepthV2 dùng bội số của 14, ví dụ `518×518`).
- **Chuẩn hóa màu:** chia `255` → về `[0,1]`, rồi normalize theo mean/std chuẩn (với DAV2: mean `[0.485,0.456,0.406]`, std `[0.229,0.224,0.225]` — giống mọi mạng ViT).
- (NVIDIA) còn có bước **calibration camera** (chỉnh nội/ngoại tham số) vì cần tọa độ chính xác.

### Bước ② — Ước lượng depth (AI)
Đây là bước **then chốt, do AI làm**. Có 2 phong cách (chi tiết ở file 02, 03):

| Phong cách | Dữ liệu cần | Nguyên lý |
|-----------|-------------|-----------|
| **1 ảnh** (DepthV2) | 1 ảnh duy nhất | Mạng học "nhìn một chỗ, đoán xa gần" từ kinh nghiệm huấn luyện |
| **Nhiều view / stereo** (NVIDIA) | video / cặp ảnh trái-phải | Dùng **sai thị sai (disparity)** giữa các góc nhìn để tính depth chính xác |

> **Sai thị sai** giải thích đơn giản: nhìn vật bằng mắt trái và mắt phải, vị trí vật lệch đi một chút. Độ lệch càng lớn = vật càng gần. Từ độ lệch này tính được khoảng cách bằng tam giác.

### Bước ③ — Chiếu ngược (pinhole) / tái tạo hình học
**Vấn đề:** có depth rồi, nhưng mà đang nằm trong "tọa độ pixel" — cần đưa về tọa độ 3D thật.

Dùng **mô hình camera pinhole** (camera lỗ kim — mô hình chuẩn nhất):

```
Mỗi pixel (u, v) với depth d:
    x = (u - cx) * d / fx
    y = (v - cy) * d / fy
    z = d
```
Trong đó:
- `fx, fy` = **tiêu cự** (focal length, đơn vị pixel) — độ "phóng to" của ống kính.
- `cx, cy` = **tâm ảnh** — điểm trung tâm của ảnh.

> Đây CHÍNH LÀ công thức trong hàm `geometry.depth_to_pointcloud()` của project bạn. Vậy bước ③ là phần **Logic/Toán** (không phải AI).

### Bước ④ — Tạo bề mặt & xuất file
- Gộp tất cả các điểm 3D → **point cloud** (một "đám mây điểm").
- Mỗi điểm lấy màu RGB từ ảnh gốc (đã gắn khi chiếu ngược).
- **(NVIDIA)** nối điểm thành lưới tam giác → **mesh** (bề mặt liền lạc, không còn lỗ hổng), rồi **bake texture** (ở màu lên bề mặt).
- Xuất file chuẩn:
  - `.ply` — point cloud (project của bạn tạo file này).
  - `.obj` / `.glb` — mesh có texture (dùng trong game, CAD).

---

## 5. Vì sao NVIDIA cần NHIỀU ẢNH còn DepthV2 chỉ cần 1?

| Tiêu chí | DepthV2 (1 ảnh) | NVIDIA (nhiều view) |
|----------|-----------------|----------------------|
| Depth chính xác | **Tương đối** (đoán) | **Tuyệt đối, chính xác** (từ disparity) |
| Góc khuất, mặt sau | Không thấy được | Thấy được (quay quanh vật) |
| Chi phí / yêu cầu | Nhẹ, 1 ảnh | Nặng: GPU lớn, video, calibrat |
| Ứng dụng | Web, mobile, nhanh | Sản phẩm chất lượng cao, bán chuyên |

- **DepthV2** chọn chiều "đơn giản, nhanh": đoán depth từ **1 ảnh**. Đánh đổi là sai số và không thấy mặt phía sau.
- **NVIDIA** chọn "đầy đủ, chính xác": quay quét xung quanh vật bằng video → hợp nhất nhiều góc nhìn → mô hình đầy đủ 360°. Đánh đổi là phức tạp và nặng (GPU 24GB).

---

## 6. Điểm mấu chốt để nhớ

1. **2D → 3D = bổ sung chiều sâu `depth` cho từng pixel.**
2. **AI sinh depth** (vì ảnh không có sẵn).
3. **Toán/Logic (pinhole)** biến depth thành tọa độ 3D.
4. **Hai cách sinh depth:** 1 ảnh (DepthV2) vs nhiều view/stereo (NVIDIA).
5. Project của bạn hiện dùng cả 2 ý tưởng này trong một — xem file `05`.

---

➡️ **Tiếp theo:** [02. Cơ chế NVIDIA](02-CoChe-NVIDIA.md) · [03. Cơ chế Depth-Anything-V2](03-CoChe-DepthAnythingV2.md)