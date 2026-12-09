# SceneTIQ: nguồn chuẩn cho khoá luận

Mọi tài liệu nộp trường, slide và báo cáo về SceneTIQ lấy tên gọi, mô tả và số liệu từ tệp này. Tệp chỉ gồm bài toán, phương pháp, kiến trúc, cách đánh giá, kết quả và hạn chế. Khi số liệu hay kiến trúc thay đổi, sửa tệp này trước rồi mới sửa các tài liệu khác.

## 1. Bài toán

Đầu vào là một tập **ảnh RGB chưa hiệu chỉnh** chụp một không gian trong nhà: không có depth, không có pose camera, không có intrinsics. Hệ thống dựng lại cảnh 3D, tách cảnh thành các vật thể (Instance) và cho phép người dùng tìm vật thể bằng câu truy vấn tự do tiếng Việt hoặc tiếng Anh. Câu truy vấn có thể nêu tên vật, thuộc tính (màu, kích thước, hình dạng) và quan hệ không gian với vật khác.

Các phương pháp 3D visual grounding hiện nay đều giả định đã có sẵn mesh hoặc point cloud 3D, hoặc chuỗi ảnh RGB-D đã biết pose. SceneTIQ bỏ giả định này: chỉ cần ảnh chụp thông thường.

**Đóng góp chính** nằm ở tầng Grounding: phân tích câu truy vấn thành cấu trúc ép theo schema, chấm thuộc tính và quan hệ không gian trong không gian 3D, và xếp hạng các Instance. Hai tầng đầu dùng các phương pháp đã công bố và thay thế được bằng phương pháp khác.

## 2. Kiến trúc tổng thể

```
Ảnh RGB chưa hiệu chỉnh
  │
  ▼ Tầng 1. Reconstruction ──► SceneGeometry (đám mây điểm, camera, hướng trọng lực)
  │
  ▼ Tầng 2. Perception     ──► InstanceMap (các Instance 3D và độ tin cậy)
  │
  ▼ Tầng 3. Grounding      ──► Instance đã mô tả (embedding, caption, màu, kích thước, ảnh crop)
  │
  ▼ Truy vấn               ──► danh sách Instance xếp hạng theo câu truy vấn
```

Hệ thống gồm một backend GPU (FastAPI) và một trình xem 3D chạy trên trình duyệt (React). Người dùng tải ảnh lên, theo dõi tiến trình dựng cảnh, xem cảnh 3D và gõ câu truy vấn; các Instance tìm được được tô sáng trong cảnh.

### Mô hình sử dụng

| Vai trò | Mô hình |
|---|---|
| Depth, pose, intrinsics | Depth Anything 3 (`DA3NESTED-GIANT-LARGE-1.1`) |
| Hướng trọng lực | GeoCalib |
| Mask 2D | SAM 2.1 Hiera-Large |
| Embedding ảnh và văn bản | SigLIP2 Giant (patch16, 384) |
| Caption, phân tích truy vấn, xác nhận nhãn, xác nhận ứng viên | Qwen3-VL-8B-Instruct |
| Embedding văn bản caption | Qwen3-Embedding-0.6B |

## 3. Phương pháp từng tầng

### 3.1 Tầng 1: Reconstruction

1. **Ước lượng hình học:** DA3 dự đoán depth metric, pose và intrinsics cho mọi ảnh trong một lượt.
2. **Dựng đám mây điểm:** chiếu ngược mọi pixel depth hợp lệ ra không gian 3D, gộp theo voxel 1,5 cm (trung bình vị trí và màu trong mỗi voxel).
3. **Căn trọng lực:** GeoCalib ước lượng hướng thẳng đứng; cảnh được xoay để trục đứng trùng với trục trọng lực, phục vụ các quan hệ trên/dưới và trái/phải.

### 3.2 Tầng 2: Perception

1. **Mask 2D:** SAM 2 sinh mask không phân lớp trên mọi ảnh.
2. **Gộp đa góc nhìn (MaskClustering):** mỗi mask được chiếu lên đám mây điểm qua depth và pose. Hai mask được gộp khi các góc nhìn cùng thấy vùng điểm của chúng đồng thuận rằng chúng là một vật (tỉ lệ chứa và tỉ lệ đồng thuận giữa các View). Mỗi điểm được gán cho cụm thắng phiếu.
3. **Độ tin cậy Instance:** ở mỗi góc nhìn thấy Instance, lấy mask SAM 2 khớp nhất theo tích độ phủ × độ thuần × điểm của mask; độ tin cậy là trung bình qua các góc nhìn. Dùng để xếp hạng khi chấm AP.

### 3.3 Tầng 3: Grounding

Với mỗi Instance:

- **Embedding ảnh:** SigLIP2 trên ảnh crop của Instance từ các góc nhìn tốt nhất.
- **Caption nhiều khía cạnh:** Qwen3-VL mô tả loại vật, màu, chất liệu, hình dạng; caption được nhúng bằng Qwen3-Embedding.
- **Thuộc tính hình học:** màu trung vị trong không gian CIELAB, kích thước theo hộp bao (xếp hạng theo thể tích).
- **Ảnh crop có khung đánh dấu** để hiển thị và xác nhận.

### 3.4 Truy vấn

1. **Phân tích câu (Parser):** Qwen3-VL sinh đầu ra ép theo JSON schema: các vật được nhắc đến, loại vật, thuộc tính, và tối đa 4 ràng buộc `(quan hệ, chủ thể, vật mốc, thứ tự)`.
2. **Cổng nhãn:** loại vật trong câu được so khớp với nhãn của các Instance, có bước xác nhận có/không bằng Qwen3-VL; câu hỏi về vật không có trong cảnh trả về rỗng.
3. **Điểm ngữ nghĩa:** kết hợp độ tương đồng giữa câu và embedding ảnh SigLIP2 với độ tương đồng giữa câu và caption.
4. **Điểm thuộc tính:** màu (khoảng cách trong CIELAB tới bảng màu), kích thước (thể tích hộp bao so với các Instance cùng loại).
5. **Điểm quan hệ không gian 3D**, tính trên cảnh đã căn trọng lực:
   - Theo phương đứng: above, below, on, on top of, under.
   - Theo khoảng cách: near, next to, far from, between.
   - Chứa: inside.
   - Theo góc nhìn: left, right, in front of, behind; leftmost, rightmost, middle; vị trí thứ n (“cái ghế thứ hai từ bên phải”).
   - Các quan hệ theo góc nhìn dùng camera của người xem; nếu không có, dùng camera đã chụp cảnh nhìn thẳng nhất vào vật mốc.
6. **Xếp hạng:** kết hợp các điểm trên thành danh sách Instance có thứ tự.
7. **Xác nhận bằng VLM (dùng trong ứng dụng tương tác):** Qwen3-VL xem ảnh crop của 5 ứng viên đầu và chọn vật khớp với câu.

## 4. Cách đánh giá

- **Dữ liệu:** ScanNet++ (tập val, 10 cảnh, truy vấn sinh tự động theo 4 nhóm) và ScanNet (tập val, 5 cảnh, ScanRefer).
- **Cách chấm từng tầng:**
  - Reconstruction: Reconstruction so với mesh và pose thật của ScanNet++.
  - Grounding: Grounding chạy trên Instance thật của bộ dữ liệu, nên kết quả chỉ phản ánh tầng Grounding.
  - Perception được chấm đầu-cuối từ ảnh: ảnh RGB thật của ScanNet++ qua DA3 (tự ước lượng depth và pose, dựng đám mây điểm 1,5 cm; không dùng mesh, depth hay pose thật), rồi qua SAM 2 và MaskClustering. Các Instance tạo ra được so với Instance thật của ScanNet++ để tính AP. Kết quả vì vậy gồm cả sai số dựng hình.
- **Chỉ số:**
  - Reconstruction: ATE (sau căn Sim(3) theo tâm camera).
  - Perception: AP, AP50, AP25 theo code benchmark ScanNet, không phân lớp.
  - Grounding: Acc@0,25 (Instance đầu tiên có IoU ≥ 0,25 với vật đúng; câu không có kết quả tính là sai), tỉ lệ từ chối đúng vật không có trong cảnh.
  - ScanRefer: top-1 đúng Instance.
- **Kết quả Grounding đo trên chuỗi xếp hạng** (mục 3.4, bước 1–6).

## 5. Kết quả

### 5.1 Reconstruction (ScanNet++)

| Chỉ số | Kết quả |
|---|---|
| ATE | 5,1 cm |

### 5.2 Perception (ScanNet++, đầu-cuối từ ảnh, gồm cả sai số dựng hình)

| Phương pháp | Đầu vào | AP | AP50 | AP25 |
|---|---|---|---|---|
| SceneTIQ (DA3 + SAM 2 + MaskClustering) | Ảnh RGB chưa hiệu chỉnh | 8,4 | 19,8 | 36,5 |
| ISBNet (tham chiếu, có giám sát 3D) | Mesh thật | 6,1 | 12,8 | 21,1 |

### 5.3 Grounding (ScanNet++, 588 truy vấn, Instance thật)

| Nhóm | Số truy vấn | Acc@0,25 |
|---|---|---|
| A. Ngữ nghĩa | 90 | 67,8% |
| B. Thuộc tính | 101 | 50,5% |
| C. Quan hệ không gian | 307 | 45,9% |
| D. Tổ hợp | 90 | 45,6% |
| **Toàn bộ** | **588** | **50,0%** |

Chi tiết:

- Ngữ nghĩa: tên gọi 83,3%, đồng nghĩa 66,7%, vật hiếm 53,3%.
- Thuộc tính: màu 63,3%, kích thước 50,0%, hình dạng 52,0%, màu + kích thước 25,0%.
- Quan hệ không gian theo họ: phương đứng 40,7%, trái/phải 45,0%, khoảng cách 50,0%, trước/sau 48,2%, chứa 50,0%, nhiều vật mốc (between) 37,9%.
- Tổ hợp: thuộc tính + không gian 46,7%, không gian + không gian 46,7%, vật mốc có thuộc tính 43,3%.

**Vai trò của Parser (ablation):**

| Nhóm | Acc@0,25 có Parser | Acc@0,25 không Parser |
|---|---|---|
| A. Ngữ nghĩa | 67,8% | 72,2% |
| B. Thuộc tính | 50,5% | 25,7% |
| C. Quan hệ không gian | 45,9% | 22,8% |
| D. Tổ hợp | 45,6% | 15,6% |

**Từ chối vật không có trong cảnh (50 truy vấn):** có Parser và cổng nhãn 78,0%; không có 0%.

**Phân đoạn từ vựng mở (23 lớp xuất hiện trong 10 cảnh):** mAP 67,9 (lớp phổ biến 79,3, lớp thường 51,9, lớp hiếm 66,7).

**Thời gian truy vấn:** trung bình 0,37 s, p95 1,25 s.

### 5.4 ScanRefer (ScanNet val, 5 cảnh, 229 câu, Instance thật)

| Chỉ số | Kết quả |
|---|---|
| Top-1 đúng Instance | 44,5% |

## 6. Hạn chế

- Từ ảnh thuần, chất lượng tách vật thể (AP50 19,8) là nút thắt của toàn hệ thống: tầng Grounding phụ thuộc trực tiếp vào việc vật thể có được tách đúng hay không.
- Quan hệ theo góc nhìn (trái/phải/trước/sau) phụ thuộc camera người xem; khi gọi không kèm camera, góc nhìn mặc định có thể khác góc nhìn của người viết câu.
- Nhãn màu trong bộ truy vấn tự động được sinh từ màu điểm 3D, nên kết quả nhóm thuộc tính có thể khác với câu do người viết.
- Chưa hỗ trợ truy vấn đếm (“có hai cái ghế bên trái”).
- Bộ đánh giá chỉ gồm truy vấn tiếng Anh; truy vấn tiếng Việt chưa có bộ dữ liệu để đo.

## 7. Hướng phát triển

- Thay tầng Perception bằng phương pháp tách vật thể 3D mạnh hơn; kiến trúc ba tầng cho phép thay mà không đổi tầng Grounding.
- Đánh giá trên Nr3D và Multi3DRefer, và trên bộ truy vấn do người viết.
- Mở rộng truy vấn đếm và truy vấn nhiều đáp án.
