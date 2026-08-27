# 02. Cơ chế NVIDIA 3DObjectReconstruction

> NVIDIA dùng **video / ảnh đa khung nhìn** để dựng mô hình 3D **đầy đủ, chính xác** cho 1 vật thể.
> Pipeline gồm **4 giai đoạn** lớn, mỗi giai đoạn do một **thành phần AI/Toán riêng** đảm nhiệm.

---

## 1. Vòng đời tổng quan (4 giai đoạn)

```
VIDEO / ẢNH ĐA VIEW
   (cặp trái-phải hoặc quay vòng quanh vật)
        │
        ▼
① SEGMENTATION  ── SAM2 ────────────────────────► tìm & bám vật thể khỏi nền
        │
        ▼
② DEPTH ESTIMATION ── FoundationStereo ────────► depth + normal từ cặp stereo
        │
        ▼
③ POSE TRACKING ── BundleSDF / Theseus optimizer ─► biết vị trí camera mỗi khung
        │
        ▼
④ NEURAL SDF + TEXTURE ── NeRF / Surface ──────► bề mặt 3D + texture
        │
        ▼
   Mesh 3D (.obj / USD) + texture đầy đủ
```

> Bức ảnh `data/docs/pipeline_overview.png` trong repo minh họa đúng luồng này.

---

## 2. Giai đoạn ① — Phân đoạn đối tượng: **SAM2**

**Vấn đề:** Tái dựng toàn cảnh thì rối. Cần tách riêng **vật thể mục tiêu** khỏi nền.

**AI dùng: SAM 2** (Segment Anything 2 — của Meta).

**Cơ chế SAM2:**
- Người dùng vẽ **một ô chứa (bounding box)** hoặc một chấm quanh vật trên khung đầu tiên.
- SAM2 **bám theo vật trên toàn bộ video** (video object segmentation) → sinh **mask** (mặt nạ) nhất quán ở **mọi khung hình**.
- Mask này cho hình học biết "chỉ quan tâm vùng này".

**Dữ liệu vào → ra:**
- Vào: khung hình + bounding box (`bbox: [1144,627,2227,2232]` trong `base.yaml`)
- Ra: **mask nhị phân** mỗi khung (1 = vật, 0 = nền)

**Trong `base.yaml`:** phần `sam2` (checkpoint `sam2.1_hiera_large.pt`, `bbox`, `device`).

---

## 3. Giai đoạn ② — Ước lượng depth & chuẩn: **FoundationStereo**

**Vấn đề:** Cần biết vật ở xa bao nhiêu với độ chính xác cao để dựng đúng tỉ lệ.

**AI dùng: FoundationStereo** (stereo matching dùng Transformer, của NVIDIA).

**Cơ chế:**
- Nhận **cặp ảnh trái/phải** (stereo) cùng lúc.
- Tính **disparity** (chênh lệch vị trí pixel giữa 2 mắt) → từ đó suy ra **depth** bằng tam giác học.
- Transformer giúp khớp đặc trưng chính xác → **sub-pixel accuracy** (độ chính xác dưới 1 pixel).

**Dữ liệu vào → ra:**
- Vào: ảnh trái `left/`, phải `right/` + tiêu cự + **baseline** (khoảng cách 2 mắt, trong `foundation_stereo.baseline`)
- Ra: **depth map** + **normal map**

**Trong `base.yaml`:** `foundation_stereo` (scale, baseline `0.0657`, intrinsic, ONNX path).

---

## 4. Giai đoạn ③ — Theo dõi vị trí camera: **BundleSDF + Theseus**

**Vấn đề:** Khi quay quanh vật, camera di chuyển. Máy phải biết **chính xác camera ở đâu, xoay hướng nào** ở mỗi khung, nếu không các khung không khớp vào nhau (nhăn nhúm).

**AI/Thuật toán dùng:**
- **RoMa** — đối sánh đặc trưng robust (tìm điểm tương ứng giữa 2 khung).
- **BundleSDF** — theo dõi vật trong 6 bậc tự do (6-DoF: 3 tịnh tiến + 3 xoay).
- **Theseus optimizer** — tối ưu pose (vị trí/xoay) camera, làm các khung khớp nhau.

**Cơ chế:**
1. RoMa tìm **cặp điểm tương ứng** giữa khung hiện tại và khung đã có.
2. Từ đó BundleSDF ước lượng **pose camera** (Pose = vị trí + hướng).
3. Theseus **tối ưu** pose trên cửa sổ nhiều khung (bundle adjustment) → giảm sai số tích lũy.

**Dữ liệu vào → ra:**
- Vào: depth + mask + đặc trưng RoMa của các khung
- Ra: **bộ pose camera** chính xác, gắn hệ tọa độ chung cho toàn video

**Trong `base.yaml`:** `bundletrack` (theseus: num_iter_*, w_sparse, ...), `roma` (coarse_res, upsample_res, weights).

---

## 5. Giai đoạn ④ — Tái dựng bề mặt & texture: **Neural SDF / NeRF**

**Vấn đề:** Điểm rời rạc (point cloud) chưa thành "vật thể liền lạc". Cần tạo **bề mặt 3D liên tục** + phủ màu.

**Cơ chế (Neural Implicit Surface – SDF):**
- Thay vì lưu danh sách điểm, dùng **mạng neural** lưu hàm `SDF(x,y,z)` = khoảng cách có dấu tới bề mặt.
- Ở đâu `SDF = 0` → chính là bề mặt vật. Nhờ vậy bề mặt **trơn, không lỗ hổng**.
- Đào bề mặt ra = **mesh** (lưới tam giác).

**Texture baking:**
- Với mỗi mặt tam giác, tìm khung hình "nhìn rõ nhất" góc đó → lấy màu → dán vào (UV mapping).
- `texture_bake` trong config: `texture_res: 2048`, `color_fusion.choose_top_n` (chọn N góc tốt nhất để hợp nhất màu).

**Dữ liệu vào → ra:**
- Vào: depth + mask + pose đã khớp
- Ra: **mesh 3D + texture** (xuất OBJ / USD / USDZ)

**Trong `base.yaml`:** `nerf` (n_step, batch_size, sdf/trunc params, `mode: sdf`), `texture_bake`.

---

## 6. Tóm tắt NVIDIA theo "ai làm gì"

| Giai đoạn | Thành phần | Vai trò | Loại |
|-----------|-----------|---------|------|
| ① Phân đoạn | SAM2 | Tách vật khỏi nền | AI (segment) |
| ② Depth | FoundationStereo | Depth từ cặp stereo | AI (stereo) |
| ③ Pose | RoMa + BundleSDF + Theseus | Biết camera ở đâu | Thuật toán/học máy |
| ④ Bề mặt | Neural SDF + NeRF | Bề mặt liên tục + texture | AI (neural rendering) |

**Nét độc đáo NVIDIA:** kết hợp **nhiều khung nhìn + tối ưu pose + neural implicit surface** → mô hình **360°, chính xác, có texture đẹp** — chuẩn sản phẩm.

> ⚠️ **Vì sao không chạy trên máy bạn?** Yêu cầu GPU **24GB** + video multi-view. Máy RTX 3050 4GB không đủ. Đó là lý do ta dùng DepthV2 cho demo nhẹ.

➡️ **Kế tiếp:** [03. Cơ chế Depth-Anything-V2](03-CoChe-DepthAnythingV2.md) · quay lại [01. Tổng quan](01-2D-to-3D-TongQuan.md)