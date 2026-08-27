# 📚 MỤC LỤC TÀI LIỆU — 2D → 3D OBJECT RECONSTRUCTION

Tài liệu giải thích chi tiết **quá trình biến ảnh 2D thành mô hình 3D**, và cách **2 hệ thống** giải quyết:

- **NVIDIA 3DObjectReconstruction** (pipeline nặng, nhiều view)
- **Depth-Anything-V2** (một ảnh, ước lượng chiều sâu)

---

## 📖 Các file

| # | File | Nội dung |
|---|------|----------|
| 1 | [`01-2D-to-3D-TongQuan.md`](01-2D-to-3D-TongQuan.md) | **Bắt buộc đọc trước** — Chuyện gì xảy ra để 1 ảnh 2D thành 3D: các vấn đề phải giải quyết, các bước xử lý ảnh, công thức toán cốt lõi |
| 2 | [`02-CoChe-NVIDIA.md`](02-CoChe-NVIDIA.md) | Cơ chế NVIDIA 3DObjectReconstruction — 4 giai đoạn, từng thành phần AI, dữ liệu vào/ra mỗi bước |
| 3 | [`03-CoChe-DepthAnythingV2.md`](03-CoChe-DepthAnythingV2.md) | Cơ chế Depth-Anything-V2 — ViT / DINOv2 / DPT head, cách nó tạo depth map từ 1 ảnh |
| 4 | [`04-SoSanh-NVIDIA-vs-DAV2.md`](04-SoSanh-NVIDIA-vs-DAV2.md) | So sánh 2 cách tiếp cận — khi nào dùng cái nào, ưu nhược điểm |
| 5 | [`05-LienHe-ProjectCuaBan.md`](05-LienHe-ProjectCuaBan.md) | Liên hệ với project nhỏ của bạn đang có (src/) — phần nào là NVIDIA, phần nào là DAV2 |
| 6 | [`06-NguyenLy-ChiTiet.md`](06-NguyenLy-ChiTiet.md) | **Đào sâu nguyên lý** — giải thích tận gốc disparity, epipolar, feature matching, pose tracking, bundle adjustment, SDF/NeRF, SAM2, ViT/self-attention, DPT... |
| 7 | [`07-Khong-AI-Va-YeuCauMay.md`](07-Khong-AI-Va-YeuCauMay.md) | Depth KHÔNG-AI có không? + Yêu cầu máy khi tải NVIDIA / DAV2 về |

---

## 🧭 Đọc theo thứ tự nào?

- **Bắt đầu:** file `01` — nó dạy bạn *ý nghĩa* của 2D → 3D (vì sao 1 ảnh không đủ, cần thêm gì).
- **Sau đó:** file `02` (NVIDIA) và `03` (DepthV2) — hai cách giải quyết cụ thể.
- **Rồi:** file `04` so sánh, file `05` nối vào project thực tế của bạn.
- **Chưa hiểu nguyên lý sâu?** file `06` — mỗi khái niệm được giải bằng ví dụ đời thường → nguyên lý → vị trí trong project.

> Muốn chỉ xem nhanh: đọc tóm tắt 6-dòng ở đầu file `01`, rồi phần so sánh trong `04`.