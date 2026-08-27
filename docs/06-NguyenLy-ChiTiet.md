# 06. Nguyên lý sâu — Hiểu rõ từng khái niệm "khó nuốt"

> Tài liệu này giải thích **tận gốc** các thuật ngữ trong NVIDIA & Depth-Anything-V2 mà bạn còn thấy "đọc qua chưa hiểu":
> **disparity stereo, pose tracking, bundle adjustment, feature matching, SDF/NeRF, SAM2, self-attention (ViT/DINOv2)...**
> Mỗi khái niệm được giải bằng: **ví dụ đời thường → nguyên lý → trong project** .

---

## 📑 Mục lục khái niệm

| # | Khái niệm | Thuộc hệ | Tóm tắt 1 câu |
|---|-----------|----------|---------------|
| A | [Camera Pinhole & Ảnh chiếu](#a-camera-pinhole--ảnh-chiếu) | nền tảng | Camera "bấm nút" tạo ảnh bằng cách đâm tia sáng xuyên qua một lỗ nhỏ |
| B | [Disparity (sai thị sai) & Stereo](#b-disparity-sai-thị-sai--stereo) | NVIDIA | Đo khoảng cách bằng độ lệch của vật ở 2 mắt |
| C | [Epipolar Geometry (hình học kinh tuyến)](#c-epipolar-geometry) | NVIDIA | Khi đã biết 2 camera, vật ở mắt này chắc chắn nằm trên 1 đường thẳng ở mắt kia |
| D | [Feature Matching (đối sánh đặc trưng)](#d-feature-matching--roma) | NVIDIA | Tìm "cùng một điểm" xuất hiện ở 2 khung hình khác nhau |
| E | [Pose tracking (theo dõi vị trí camera)](#e-pose-tracking) | NVIDIA | Biết camera đang đứng ở đâu, quay về đâu ở mỗi khung |
| F | [Bundle Adjustment (BA)](#f-bundle-adjustment-ba) | NVIDIA | Điều chỉnh cả pose + điểm 3D cùng lúc để "khớp nhất" |
| G | [Neural SDF (khoảng cách có dấu)](#g-neural-sdf) | NVIDIA | Dùng mạng neural để lưu "mặt nạ khoảng cách" thay vì danh sách điểm |
| H | [NeRF / Volume Rendering](#h-nerf--volume-rendering) | NVIDIA | Mạng nhớ "màu + mật độ" tại mỗi điểm trong không gian, quét tia để vẽ lại |
| I | [Texture baking (nướng màu)](#i-texture-baking) | NVIDIA | Dán màu từ ảnh lên bề mặt mesh |
| J | [Segmentation (SAM2)](#j-segmentation-sam2) | NVIDIA | Khoanh vùng "đây là vật, đây là nền" |
| K | [ViT / Self-Attention (DINOv2)](#k-vit--self-attention-dinov2) | DAV2 | Model "nhìn một ô, đọc thấu cả ảnh" để suy diễn ngữ cảnh |
| L | [DPT head (decoder)](#l-dpt-head) | DAV2 | Gộp đặc trưng nhiều cấp để dự đoán 1 giá trị cho mọi pixel |

---

## A. Camera Pinhole & Ảnh chiếu

### Ví dụ
Lấy 1 hộp bìa, khoét 1 lỗ nhỏ ở mặt trước, đặt tờ giấy ở mặt sau. Ánh sáng từ vật xuyên qua lỗ → hiện ảnh ngược trên giấy. Đó là máy ảnh pinhole.

### Nguyên lý
- Tất cả tia sáng đi qua **1 điểm duy nhất** (lỗ kim) → tạo hình ảnh lên **mặt phẳng ảnh** (sensor).
- Từ đó suy ra công thức chiếu:
```
x = (u - cx) * d / fx
y = (v - cy) * d / fy
z = d
```
- `fx, fy` (tiêu cự): "độ rộng góc nhìn". `cx, cy`: tâm ảnh.

### Trong project của bạn
Hàm `geometry.depth_to_pointcloud()` áp đúng công thức này: mỗi pixel `(u,v)` có depth `d` → tính `x,y,z`.

---

## B. Disparity (sai thị sai) & Stereo

### Ví dụ đời thường
Đưa ngón tay lên trước mũi, nhìn bằng mắt trái rồi mắt phải — ngón tay **nhảy qua lại rất nhiều**. Đưa tay ra xa, nó **nhảy ít hơn**. Độ "nhảy" đó chính là disparity: **vật gần → disparity lớn, vật xa → disparity nhỏ**.

### Nguyên lý
- **Stereo = 2 camera** (giống 2 mắt), đặt cách nhau 1 khoảng gọi là **baseline**.
- Cùng 1 điểm vật `P`, ở ảnh trái nó tại pixel `u_L`, ở ảnh phải tại `u_R`. Chênh lệch `d = u_L - u_R` gọi là **disparity**.
- Tam giác học:
```
depth = (baseline × fx) / disparity
```
→ Nắm được disparity = nắm được khoảng cách. Đây là cách máy "mắt kép" đo depth **chính xác tuyệt đối** (đơn vị mét).

### Ai làm điều này trong NVIDIA?
**FoundationStereo**: 1 mạng Transformer nhận cặp ảnh trái/phải, tính disparity cho từng pixel → depth + normal.

### Vì sao DAV2 không dùng cách này?
DAV2 chỉ có **1 ảnh** — không có cặp mắt để so disparity. Nó phải "đoán" bằng kinh nghiệm đã học (xem khái niệm K).

---

## C. Epipolar Geometry

### Ví dụ
Hai người cùng nhìn 1 ngôi sao. Người A thấy nó ở hướng A. Với người B, ngôi sao **chắc chắn** nằm trên một đường thẳng cụ thể trên bầu trời của B — không thể ở chỗ khác.

### Nguyên lý
- Khi đã biết mối quan hệ giữa 2 camera, một điểm trên ảnh camera 1 sẽ nằm trên **1 đường thẳng (epipolar line)** trên ảnh camera 2.
- Thay vì tìm điểm tương ứng trên cả ảnh, chỉ cần tìm trên **1 đường** → nhanh và ít sai.

### Ứng dụng
FoundationStereo và RoMa dùng nguyên tắc này để giảm không gian tìm kiếm → tăng tốc, tăng độ chính xác khi khớp pixel.

---

## D. Feature Matching (đối sánh đặc trưng) — RoMa

### Ví dụ
Bạn chụp 2 ảnh cùng 1 góc phòng, nhưng máy lùi và xoay nhẹ. Làm sao máy biết "góc bàn này" ở ảnh 1 chính là "góc bàn này" ở ảnh 2? → Dùng **đặc trưng**: điểm sắc nét, mép, góc — dễ nhận dạng và ít đổi theo góc nhìn.

### Nguyên lý
1. Mỗi ảnh → tìm **điểm đặc trưng** (điểm góc, vân) + mô tả chúng bằng 1 vector số.
2. So sánh vector mô tả giữa 2 ảnh → tìm **cặp điểm tương ứng** (cùng 1 vị trí vật).
3. Từ nhiều cặp → suy ra ảnh đã xoay/dịch bao nhiêu.

### Trong NVIDIA
**RoMa** (Robust Matching) là module làm việc này, rất mạnh với ảnh thiếu texture. Kết quả (các cặp điểm) là "nguyên liệu" cho pose tracking (E).

---

## E. Pose tracking

### Ví dụ
Bạn quay video quanh bức tượng. Video là chuỗi khung, nhưng máy **không biết camera đứng ở đâu**. Để ghép các khung thành mô hình 3D duy nhất, máy phải gán cho **mỗi khung một vị trí + hướng camera** — đó gọi là **pose**.

### Nguyên lý
- **Pose = 6 con số** (6-DoF): 3 giá trị tịnh tiến `(tx,ty,tz)` + 3 góc xoay `(rx,ry,rz)`.
- Camera di chuyển 1 chút giữa 2 khung → vật trong ảnh dịch chuyển theo một cách **có thể dự đoán** được nếu biết pose.
- Mạng/giải thuật tìm pose sao cho: chiếu vật thể qua pose dự đoán phải **khớp với ảnh thực quan sát**.

### Vì sao khó?
Sai pose nhỏ cộng dồn qua nhiều khung → mô hình "nhoè" (drift). Cần sửa liên tục bằng **bundle adjustment** (F).

### Trong NVIDIA
**BundleSDF** + **Theseus optimizer** thực hiện việc này. Mỗi khung, máy ước lượng pose rồi tối ưu với các khung gần đó.

---

## F. Bundle Adjustment (BA)

### Ví dụ
Bạn ghép ảnh panorama bằng cách xếp từng tấm "đè lên" nhau. Xếp riêng từng cặp thì lệch nhẹ; đến cuối tấm cuối không khớp tấm đầu. → Phải **quay lại chỉnh tất cả cùng lúc** cho tổng thể khớp.

### Nguyên lý
- Gọi **bundle** = bó các tia sáng (từ camera → điểm 3D).
- BA điều chỉnh **đồng thời**:
  - Vị trí/hướng camera (pose) của mọi khung.
  - Vị trí các điểm 3D.
- Mục tiêu: giảm **tổng sai số tái chiếu** — tức là "điểm 3D, khi chiếu qua pose mới, phải trúng đúng pixel đã quan sát".

### Trong NVIDIA
**Theseus** (optimizer của Meta) làm BA trên cửa sổ N khung gần nhau (`window_size`, `max_BA_frames` trong `base.yaml`), với robust loss (Huber) để chống điểm lạ.

---

## G. Neural SDF (khoảng cách có dấu)

### Ví dụ
Thay vì ghi danh sách triệu điểm, bạn ghi **một công thức**: "với mọi điểm (x,y,z), khoảng cách tới bề mặt là bao nhiêu". Bề mặt chính là nơi khoảng cách = 0. Công thức đó là một **mạng neural** — gọi là **Neural SDF**.

### Nguyên lý
- `SDF(x,y,z) = d` với quy ước:
  - `d > 0`: nằm ngoài vật.
  - `d < 0`: nằm trong vật.
  - `d = 0`: **chính là bề mặt**.
- Muốn ra mesh: chạy **marching cubes** — quét không gian, tìm nơi SDF chuyển dấu → tạo lưới tam giác.
- Ưu điểm: bề mặt **trơn, liên tục, không lỗ hổng**; nhớ bởi 1 mạng nhỏ gọn thay vì lưu điểm.

### Trong NVIDIA
`nerf.mode = "sdf"` trong config. Trong project bạn: chưa dùng (bạn chỉ tạo point cloud, chưa ra bề mặt).

---

## H. NeRF / Volume Rendering

### Ví dụ
Mạng neural được dạy: "tại điểm (x,y,z), màu và độ đậm đặc là bao nhiêu". Khi muốn vẽ lại từ 1 góc nhìn, máy **phóng tia sáng** qua từng pixel, cộng dồn màu + độ trong suốt dọc tia → ra ảnh.

### Nguyên lý
- Mỗi pixel = 1 tia `t`.
- Dọc tia lấy mẫu nhiều điểm → hỏi mạng (màu, density).
- Cộng dồn theo công thức volume rendering → màu cuối của pixel.
- Huấn luyện: so ảnh vẽ lại với ảnh thật → mạng tự học được mô hình 3D.

### Liên hệ NVIDIA
NVIDIA pipeline dùng **Neural SDF + view synthesis** để tái tạo bề mặt. NeRF đời đầu là "màu+mật độ"; bản SDF (Instant-NGP hash embedding trong config) thêm độ chính xác bề mặt.

---

## I. Texture baking

### Ví dụ
Bạn tô màu cho tượng đất. Màu sơn không "mọc" trong đất sét — nó được **dán lên bề mặt** từ một tờ giấy màu (texture map). "Nướng" (bake) = dán màu này lên mesh.

### Nguyên lý
1. Có mesh (bề mặt 3D) + các ảnh thật từ nhiều góc.
2. Với mỗi mặt tam giác, tìm khung hình **nhìn rõ nhất** (góc nhìn vuông góc, không bị che) → lấy màu.
3. Gán lên lưới UV → `texture_res: 2048` (độ phân giải texture).
4. (Nâng cao) hợp màu từ nhiều view bằng `color_fusion.choose_top_n`.

### Trong NVIDIA
`texture_bake` config (texture_res, color_fusion, export_usd). Project bạn chưa cần.

---

## J. Segmentation (SAM2)

### Ví dụ
Muốn chụp riêng cái bình, bạn lấy tay che bớt nền. SAM2 giống vậy nhưng tự động: tách vật khỏi nền ở **mọi khung video**, không cần che lại từng khung.

### Nguyên lý
- **Segment Anything 2** (Meta): model nhận 1 prompt (ô chứa, điểm, hoặc tự động).
- Tạo **mask** (mặt nạ) nhị phân cho vật → theo dõi object qua các khung (video object segmentation).
- Kết quả giúp các bước sau chỉ xử lý vùng vật → giảm nhiễu nền, nhanh & chính xác.

### Trong NVIDIA
`sam2infer.py` + config `sam2` (bbox, checkpoint). Dữ liệu ra: `masks/` cho từng khung.

---

## K. ViT / Self-Attention (DINOv2)

### Ví dụ
Đọc câu "Con mèo ngồi cạnh cái bát... nó đói". Từ "nó" muốn hiểu phải nhìn lại "con mèo" ở đầu câu. **Self-attention** làm điều đó với ảnh: mỗi vùng ảnh "liên hệ" với mọi vùng khác để hiểu ngữ cảnh.

### Nguyên lý (Vision Transformer)
1. Cắt ảnh thành **patch 14×14** → biến thành chuỗi token.
2. Mỗi token có vector **query**, **key**, **value**.
3. Độ "liên quan" giữa 2 token = tích query·key → làm trọng số gộp value.
4. Sau nhiều lớp, mỗi patch "nắm" được thông tin toàn ảnh.

### Vì sao tốt cho depth
Depth cần **ngữ cảnh toàn cục**: biết trần nhà trên, sàn dưới, bàn ngang → suy ra tương quan chiều sâu. Attention cho phép liên kết xa, không như CNN chỉ nhìn cục bộ.

### DINOv2
Là phiên bản ViT của Meta được "tự học" (self-supervised) trên hàng triệu ảnh → đặc trưng rất chất lượng. DAV2 mượn nó làm backbone.

---

## L. DPT head (decoder)

### Ví dụ
DPT như thợ lắp ráp: nhận các mảnh thông tin ở **độ phân giải khác nhau** (thô, vừa, mịn) → ráp lại thành 1 bức tranh **dày đặc** (dự đoán cho từng pixel).

### Nguyên lý
1. Backbone trả 4 cấp đặc trưng (lớp giữa của ViT).
2. Mỗi cấp qua conv `1×1` (project) + upscale (kích thước lớn dần).
3. **RefineNet** hợp từng cặp (tinh + thô) để giữ chi tiết + ngữ cảnh.
4. Output head: conv → **1 kênh = depth** (relu để ≥ 0).

### Trong DAV2
`dpt.py`: `DPTHead`, `FeatureFusionBlock`, `_make_scratch` — đúng cấu trúc mô tả trên.

---

## 🧠 Bảng "ai cần gì" tổng kết

| Khái niệm | NVIDIA | DAV2 | Project bạn |
|-----------|:------:|:----:|:-----------:|
| Pinhole / chiếu ngược | ✅ | ✅ (qua point cloud) | ✅ `geometry.py` |
| Disparity / Stereo | ✅ FoundationStereo | ❌ | ❌ |
| Epipolar | ✅ | ❌ | ❌ |
| Feature matching | ✅ RoMa | ❌ | ❌ |
| Pose tracking | ✅ BundleSDF | ❌ | ❌ |
| Bundle adjustment | ✅ Theseus | ❌ | ❌ |
| Neural SDF / NeRF | ✅ | ❌ | ❌ |
| Texture baking | ✅ | ❌ | ❌ |
| Segmentation | ✅ SAM2 | ❌ | ❌ |
| ViT / Self-attention | ❌ | ✅ DINOv2 | ❌ |
| DPT head | ❌ | ✅ | ❌ |
| **1 ảnh → depth** | ❌ | ✅ | ✅ (synthetic/gradio/torch) |

> **Kết luận:** NVIDIA = "nhiều camera + nhiều phép toán hình học phức tạp". DAV2 = "1 mạng neural khổng lồ đoán depth". Project bạn = dùng **ý tưởng DAV2** để lấy depth + **ý tưởng NVIDIA (pinhole)** để dựng 3D.

➡️ Quay lại [00. Mục lục](00-MucLuc.md)