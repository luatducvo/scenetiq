# SceneTIQ — Technical Report

> Phân tích chuyên sâu (sơ đồ pipeline, Instance Embedding, Captioning, Hybrid Ranking, Spatial Reasoning): [technical-deep-dive.md](technical-deep-dive.md).
>
> Tài liệu tổng hợp kiến trúc kỹ thuật của SceneTIQ để làm nền cho báo cáo. Mỗi thành phần được xếp vào một trong ba nhóm: **(A) công nghệ có sẵn, dùng nguyên**, **(B) mã nguồn mở được tích hợp và chỉnh sửa**, **(C) phần tự thiết kế và phát triển**. Phần (C) được mô tả kỹ kiến trúc bên trong và thuật toán. Các phần chỉ dùng để sửa lỗi hay vận hành hệ thống được lược bỏ.

---

## 1. Tổng quan

**Bài toán.** Đầu vào là một tập ảnh chụp thông thường của một căn phòng (không cần hiệu chỉnh camera, không cần biết vị trí chụp). Đầu ra là:

1. Một **Reconstruction 3D**: đám mây điểm có màu của cả cảnh.
2. Đám mây điểm được tách thành các **Instance** (từng đồ vật riêng: ghế, bàn, đèn, sàn, tường…).
3. Người dùng gõ **Query** tự do bằng ngôn ngữ tự nhiên (tiếng Việt hoặc tiếng Anh), ví dụ “ghế đỏ”, “cái hộp trên kệ”, “đèn gần sofa nhất”, và hệ thống tô sáng các Instance khớp ngay trên mô hình 3D.

Đây là bài toán **open-vocabulary 3D instance segmentation + 3D visual grounding** từ ảnh chưa hiệu chỉnh.

**Ý tưởng chính.** Kết hợp các foundation model có sẵn (ước lượng độ sâu và pose, phân đoạn 2D, nhúng ảnh và văn bản, mô hình thị giác–ngôn ngữ) bằng một pipeline hình học và một bộ máy truy vấn tự thiết kế:

- Dựng hình học 3D từ ảnh → gộp mask 2D thành Instance 3D.
- Mỗi Instance được mô tả theo **hai kênh độc lập**: embedding hình ảnh (SigLIP2) và **Caption có cấu trúc** do VLM sinh ra (Qwen3-VL), Caption được nhúng theo từng khía cạnh (Qwen3-Embedding).
- Query được LLM phân tích thành một **cấu trúc có kiểu** (các đối tượng, đối tượng đích, các quan hệ không gian), sau đó được xếp hạng bằng kết hợp điểm hai kênh và **chấm điểm quan hệ không gian trên hình học 3D**.

---

## 2. Kiến trúc tổng thể

```mermaid
flowchart LR
  subgraph Browser["Trình duyệt (React + Three.js)"]
    U[Chọn ảnh] --> P[Resize + nén JPEG phía client]
    V[Viewer 3D + heatmap]
    Q[Ô Query]
  end
  subgraph GPU["GPU runtime (FastAPI)"]
    API[REST API + token]
    JR[JobRunner: 1 job / lần, thread nền]
    MP[Model Pipeline: 8 Stage]
    QE[Query Engine]
    ST[(SQLite + artifact files)]
    RM[Model thường trú: SigLIP2, Qwen3-VL, Qwen3-Embedding]
  end
  P -- "upload từng View" --> API
  API --> JR --> MP --> ST
  Q --> API --> QE
  QE --> RM
  MP --> RM
  ST -- "points.ply, instance_ids.bin, instances" --> V
  QE -- "matches + score" --> V
```

- **Backend:** Python 3.13, FastAPI, chạy trên máy có GPU (một Jupyter GPU runtime, khởi động bằng `notebooks/gpu_server.ipynb`).
- **Frontend:** React 19 + TypeScript + Vite + Three.js (react-three-fiber), chạy trên trình duyệt.
- **Kết nối:** frontend gọi backend qua Cloudflare named tunnel (hostname cố định khi runtime khởi động lại).

### 2.1 Cấu trúc mã nguồn backend

| Thư mục | Vai trò |
|---|---|
| `domain/` | Mô hình miền thuần (Scene, Capture, View, Camera, Instance, Caption, Aspect, ParsedQuery, Relation…), không phụ thuộc framework |
| `pipeline/` | Model Pipeline: điều phối + 8 Stage + wrapper các model |
| `query/` | Query Engine: parser, ranking, spatial reasoning, answer |
| `storage/` | SQLite (scene, job, sự kiện) + định dạng artifact trên đĩa |
| `api/` | Route FastAPI + schema Pydantic |
| `jobs.py` | JobRunner: chạy pipeline ở thread nền, báo tiến độ, huỷ |
| `vendor/` | Mã nguồn mở bên thứ ba được nhúng và chỉnh sửa (MV3DIS, ScanNet Segmentator) |

Các model được truy cập qua **Protocol** (giao diện kiểu cấu trúc) do nơi dùng khai báo (`Reconstructor`, `Masker`, `ImageEncoder`, `Captioner`, `QueryParser`…). Chỉ `main.build_models` tạo model thật, nên toàn bộ logic thuật toán được unit test bằng fake mà không cần GPU.

---

## 3. Phân loại công nghệ

### 3.1 (A) Công nghệ có sẵn, dùng nguyên

| Công nghệ | Model / phiên bản | Dùng để làm gì trong SceneTIQ |
|---|---|---|
| **Depth Anything 3 (DA3)** | `DA3NESTED-GIANT-LARGE-1.1` | Từ N ảnh chưa hiệu chỉnh, dự đoán đồng thời depth map metric, độ tin cậy, intrinsics và pose camera của mọi ảnh trong **một lần chạy** |
| **GeoCalib** | (cvg/GeoCalib) | Ước lượng hướng trọng lực (gravity) trong hệ toạ độ camera của từng ảnh |
| **Open3D** | 0.20, tensor `VoxelBlockGrid` | TSDF fusion thành mesh; RANSAC tìm mặt phẳng |
| **SAM2** | `sam2.1-hiera-large`, Automatic Mask Generator | Sinh mask 2D không phân lớp cho mọi vật trong từng ảnh |
| **SigLIP2** | `siglip2-giant-opt-patch16-384` | Nhúng ảnh crop của Instance và nhúng văn bản Query vào cùng không gian |
| **Qwen3-VL** | `Qwen3-VL-8B-Instruct` | (1) Sinh Caption cho từng Instance; (2) phân tích Query thành cấu trúc |
| **Qwen3-Embedding** | `Qwen3-Embedding-0.6B` | Nhúng Caption và Query (truy hồi văn bản bất đối xứng) |
| **xgrammar** | 0.2.8 | Constrained decoding: ép đầu ra của Qwen3-VL đúng một JSON Schema |
| **Hugging Face Transformers, PyTorch** | | Chạy các model trên |
| **FastAPI, Uvicorn, Pydantic, SQLite, loguru** | | Web API, lưu trữ, log |
| **React, Three.js, react-three-fiber, drei, Vite, Bun** | | Giao diện và render đám mây điểm |
| **Cloudflare Tunnel** | | Đưa backend trên GPU runtime ra Internet |

### 3.2 (B) Mã nguồn mở được tích hợp và chỉnh sửa

| Thành phần | Nguồn gốc | Phần đã thay đổi |
|---|---|---|
| **MV3DIS** (gộp mask 2D đa góc nhìn thành instance 3D) | github.com/zybjn/MV3DIS, MIT | Viết adapter `InMemoryMV3DIS` nhận mảng numpy thay vì đọc file định dạng ScanNet; bỏ nhánh `point_level` bị lỗi ở upstream; tính khoảng cách tâm bằng `cdist` để tránh ma trận tạm (S,S,3); cho phép chạy trên CPU |
| **ScanNet Segmentator** (superpoint trên mesh) | ScanNet, C++ | **Port từng dòng sang Python/numpy** (không cần build C++); vector hoá tính normal; xử lý mặt suy biến; sắp xếp ổn định; đánh lại id liên tục |
| **Depth Anything 3** | Bản fork riêng | Chỉ sửa packaging (ràng buộc Python/numpy) để cài được cùng stack |

### 3.3 (C) Phần tự thiết kế và phát triển

1. Model Pipeline: điều phối 8 Stage và chính sách bộ nhớ GPU (§4.1)
2. Lọc độ sâu theo độ tin cậy sau DA3 (§4.2)
3. **Căn chỉnh theo trọng lực (Gravity Alignment)**: đồng thuận đa ảnh + mặt sàn (§4.4)
4. Chọn và tiền xử lý mask SAM2 cho MV3DIS; hậu xử lý nhãn instance (§4.6–4.7)
5. **Instance Embedding đa góc nhìn**: lập kế hoạch View theo độ hiển thị, splat mask, crop đa tỉ lệ (§4.8)
6. **Captioning có cấu trúc theo Aspect**: visual prompting + schema-forced generation (§4.9)
7. **Query Parser**: chuyển câu tự nhiên thành ParsedQuery có kiểu với 13 Relation (§5.1)
8. **Hybrid Ranking** hai kênh ảnh + Caption, bộ lọc tên (§5.2)
9. **Spatial Reasoning**: hàm điểm cho 13 Relation và bộ giải ràng buộc (§5.3)
10. Hệ thống Job, định dạng lưu trữ, giao thức upload và viewer heatmap (§6–7)

---

## 4. Model Pipeline (dựng cảnh và tách Instance)

### 4.1 Điều phối và quản lý bộ nhớ GPU — *(C)*

`ModelPipeline.run(capture, reporter)` chạy tuần tự 8 Stage:

```
RECONSTRUCTING → FUSING → ALIGNING → SUPERPOINTS → MASKING → MERGING → EMBEDDING → CAPTIONING
```

| Stage | Đầu vào | Đầu ra |
|---|---|---|
| Reconstructing | N ảnh | depth (N,H,W), ảnh đã xử lý, Camera (pose + intrinsics) |
| Fusing | depth + camera | mesh: vertices (điểm), màu, tam giác |
| Aligning | mesh + camera + ảnh | mesh và camera đã xoay theo trọng lực |
| Superpoints | mesh | id superpoint của mỗi điểm |
| Masking | ảnh | các mask 2D + điểm tin cậy cho từng ảnh |
| Merging | điểm, superpoint, camera, depth, mask | instance id của mỗi điểm |
| Embedding | điểm, instance id, ảnh gốc | embedding SigLIP2 cho mỗi Instance |
| Captioning | kế hoạch View, ảnh gốc | Caption + embedding theo Aspect |

**Quy ước bất biến quan trọng:** từ Fusing trở đi, thứ tự và số lượng điểm **luôn giữ nguyên** theo thứ tự vertex của mesh TSDF. Nhờ vậy `points.ply`, `instance_ids.bin` và đầu vào MV3DIS khớp nhau theo chỉ số, không cần lưu ánh xạ.

**Chính sách GPU:**
- DA3, SAM2, GeoCalib là **model tạm**: nạp khi Stage bắt đầu, giải phóng ngay khi Stage kết thúc (kể cả khi lỗi, nhờ `try/finally`).
- SigLIP2, Qwen3-Embedding, Qwen3-VL là **model thường trú**: tạo một lần, nạp trọng số lười (lần dùng đầu), dùng chung cho Pipeline và API Query. Giải phóng DA3 + SAM2 trả lại khoảng 17 GB cho các model thường trú.
- Việc nạp model thường trú có lock vì Query và Job chạy ở các thread khác nhau. Qwen3-VL được bọc trong `ResidentModel.use()`: lock giữ trong suốt một lần generate.
- Đầu ra của mọi Stage chỉ chứa dữ liệu CPU (numpy).

**Huỷ hợp tác (cooperative cancel):** Pipeline chỉ dừng tại `reporter.stage()` hoặc `checkpoint()`. Các vòng lặp dài (SAM2 từng ảnh, Caption từng Instance) nhận một callable `progress(total)` vừa ghi tiến độ vừa kiểm tra cờ huỷ.

### 4.2 Reconstructing — DA3 *(A)* + lọc độ sâu *(C)*

- DA3 nhận toàn bộ ảnh trong **một lần chạy** (độ phân giải xử lý cạnh dài 504, `ref_view_strategy="saddle_balanced"`), trả về depth metric, confidence, extrinsics (world→camera) và intrinsics.
- Phần tự viết:
  - Đổi extrinsics sang `cam_to_world`: `R_c2w = Rᵀ, t_c2w = −Rᵀ t`.
  - **Lọc độ sâu:** ngưỡng tin cậy là **phân vị 30% của confidence trên toàn bộ ảnh** (một ngưỡng chung cho cả Capture). Một pixel được giữ khi depth hữu hạn, > 0, ≤ 12 m và confidence ≥ ngưỡng; còn lại đặt depth = 0 (không biết). Việc này loại nhiễu ở vùng phản chiếu, bầu trời, mép vật trước khi fusion.

### 4.3 Fusing — Open3D TSDF *(A, cấu hình C)*

- `VoxelBlockGrid` dạng tensor, voxel **2 cm**, truncation = 4 voxel (8 cm), block 16³; tích hợp lần lượt từng View (depth + màu), bỏ qua View không chạm block nào.
- Trích mesh bằng marching cubes, xoá vertex trùng và vertex không được tham chiếu. **Vertex của mesh chính là các điểm của Reconstruction**; tam giác được giữ lại cho Stage Superpoints.
- Lý do dùng API tensor: `ScalableTSDFVolume` kiểu cũ của Open3D 0.20 gần như không giữ lại gì với depth metric (Open3D#7592).

### 4.4 Aligning — Căn chỉnh theo trọng lực — *(C, dùng GeoCalib + RANSAC)*

**Vì sao cần:** DA3 trả về hệ toạ độ tuỳ ý (gắn với một camera tham chiếu). Các Relation “trên, dưới, cao nhất, thấp nhất” cần biết đâu là “lên”. Stage này xoay cả cảnh sao cho hướng lên trùng trục `(0, −1, 0)` (quy ước camera: Y hướng xuống).

**Thuật toán (`gravity_align`):**

1. **Chọn View:** tối đa 12 View cách đều nhau trong Capture.
2. **Ước lượng “lên” từng ảnh:** GeoCalib nhận ảnh + **prior tiêu cự** lấy từ intrinsics của DA3 (`(fx+fy)/2`), trả vector trọng lực trong hệ camera.
3. **Đưa về hệ thế giới:** `up_world_i = R_c2w,i · up_cam_i`.
4. **Tìm đồng thuận (`find_up_consensus`):** chuẩn hoá các vector; với mỗi vector đếm số vector khác lệch không quá 10°; chọn vector có nhiều “hàng xóm” nhất làm tâm. Nếu tỉ lệ đồng thuận ≤ 50% → **không xoay** và ghi chú cho người dùng (các Relation theo phương đứng có thể sai). Ngược lại, hướng lên = trung bình các vector trong cụm, chuẩn hoá.
5. **Tinh chỉnh bằng mặt phẳng (`find_planes` + `select_plane`):** lấy mẫu tối đa 200k điểm; chạy RANSAC lặp tối đa 5 lần (ngưỡng 3 cm, 1000 vòng), mỗi lần bóc ra một mặt phẳng. Trong các mặt phẳng chứa ≥ 5% số điểm và có pháp tuyến lệch ≤ 10° so với hướng đồng thuận, chọn mặt **lớn nhất** (thường là sàn) và lật pháp tuyến cùng chiều với hướng đồng thuận. Pháp tuyến này chính xác hơn trung bình của GeoCalib nên được dùng làm hướng lên cuối cùng; nếu không có mặt nào thì dùng hướng đồng thuận.
6. **Xoay (`rotation_between`):** ma trận xoay từ `up` về `(0,−1,0)` theo công thức Rodrigues
   `R = I + [v]ₓ + [v]ₓ² / (1 + cos θ)`, với `v = src × dst`; trường hợp ngược chiều (cos θ ≈ −1) dùng phép xoay 180° quanh một trục vuông góc.
7. Áp R cho mọi vertex và mọi `cam_to_world`, để camera vẫn khớp với điểm cho các Stage sau.

Đây là kết hợp **hai nguồn tín hiệu**: tín hiệu ngữ nghĩa từ ảnh (GeoCalib, bền nhưng nhiễu) dùng để chọn đúng mặt phẳng, và tín hiệu hình học (mặt sàn RANSAC, chính xác) dùng để lấy hướng cuối.

### 4.5 Superpoints — ScanNet Segmentator *(B)*

- Phân đoạn đồ thị **Felzenszwalb–Huttenlocher** trên mesh: mỗi cạnh tam giác (a,b) có trọng số `w = 1 − n_a·n_b` (bình phương nếu bề mặt lồi, để ưu tiên cắt ở chỗ lõm), hợp nhất bằng union-find với ngưỡng thích nghi `τ = w + k/|C|` (k = 0.01), sau đó gộp các vùng < 20 vertex.
- Kết quả: vài nghìn **superpoint**, những mảnh bề mặt nhỏ, phẳng, gần như chắc chắn chỉ thuộc một vật. Đây là đơn vị nguyên tử để MV3DIS gộp (MV3DIS luôn được truyền id superpoint vì chế độ point-level ở upstream bị lỗi).

### 4.6 Masking — SAM2 *(A)* + chọn mask *(C)*

- SAM2 Automatic Mask Generator, lưới 32×32 điểm prompt, `pred_iou ≥ 0.8`, `stability ≥ 0.9`, chạy bfloat16.
- **Chọn mask (`select_masks`):** bỏ mask có diện tích < 0.1% ảnh, sắp theo predicted IoU giảm dần, giữ tối đa **255 mask/ảnh** (MV3DIS mã hoá nhãn pixel bằng uint8).

### 4.7 Merging — MV3DIS *(B)* + hậu xử lý *(C)*

MV3DIS gộp superpoint thành instance dựa trên **mức độ nhất quán của chúng với mask 2D qua nhiều góc nhìn**:

1. Chiếu mọi điểm vào mọi View; một điểm “được nhìn thấy” nếu độ sâu chiếu khớp depth map trong sai số tương đối 5%.
2. NMS mask theo từng View.
3. **Region growing lần 1:** hai superpoint kề nhau (theo k-NN, tối đa 2 bước) có độ tương đồng cao nếu chúng thường rơi vào cùng một mask trong các View cùng nhìn thấy cả hai → ma trận kề có trọng số → tăng trưởng vùng.
4. **Mask matching refinement:** với mỗi vùng chọn các View nhìn rõ nhất, tính lại trọng số mask theo mức độ khớp vùng 3D, NMS lại, rồi region growing lại.
5. Gộp vùng nhỏ (< 200 điểm) vào vùng kề giống nhất.

**Phần tự viết:** adapter in-memory (nhận đúng các View có mask, pose, intrinsics, depth đã lọc), kiểm tra đầu vào tối thiểu (≥ 8 điểm, ≥ 2 superpoint, có ít nhất một mask), và `labels_to_instance_ids`: bỏ instance < 50 điểm, **đánh lại id theo kích thước giảm dần** (id 0 là vật lớn nhất), điểm không thuộc instance nào có id −1.

### 4.8 Embedding — Instance Embedding đa góc nhìn — *(C)*

Mục tiêu: mỗi Instance 3D có **một vector ảnh** trong không gian SigLIP2, so sánh trực tiếp được với văn bản.

**Bước 1 — Lập kế hoạch View (`plan_views`):** với từng Instance:
- Chiếu các điểm của Instance vào mọi View: `u = fx·X/Z + cx`, `v = fy·Y/Z + cy`.
- **Kiểm tra che khuất bằng depth:** điểm chỉ được tính là hiển thị nếu nằm trước camera, nằm trong ảnh, và `|Z − depth(u,v)| ≤ 5% · depth(u,v)`. Nhờ vậy loại được View mà vật bị vật khác che.
- Chọn **tối đa 5 View** có số điểm hiển thị nhiều nhất (tối thiểu 30 điểm).
- Tính **bán kính splat** cho mỗi điểm theo độ sâu, để các điểm thưa phủ kín bề mặt vật trên ảnh:
  `r = ceil(spacing · f / (2Z))`, kẹp trong [1, 12] pixel, với spacing = kích thước voxel fusion (2 cm).

**Bước 2 — Dựng mask Instance (`instance_mask`):** mỗi điểm vẽ một hình vuông bán kính r. Thay vì vẽ từng hình vuông, dùng **kỹ thuật bảng tổng tiền tố 2D (summed-area table)**: cộng +1/−1 vào bốn góc của mỗi hình vuông, rồi `cumsum` theo hai trục; pixel > 0 thuộc mask. Độ phức tạp O(số điểm + số pixel) thay vì O(số điểm · r²).

**Bước 3 — Crop trên ảnh gốc độ phân giải đầy đủ** (toạ độ được scale từ độ phân giải DA3 504 lên ảnh gốc). Với mỗi View đã chọn tạo 3 crop:
- 2 crop ngữ cảnh: bbox của các pixel hiển thị nới rộng 10% và 40%.
- 1 crop **chỉ có vật**: bbox nới 10%, pixel ngoài mask tô xám (127,127,127).

**Bước 4 — Gộp vector:** tất cả crop của mọi Instance được SigLIP2 mã hoá theo batch 64, chuẩn hoá L2.
```
e_context = normalize(mean(crop ngữ cảnh))
e_masked  = normalize(mean(crop chỉ có vật))
e         = normalize(0.5 · e_masked + 0.5 · e_context)
```
Crop ngữ cảnh giúp nhận diện vật nhỏ (cần xung quanh để hiểu), crop có mask giúp không lẫn với vật bên cạnh.

**Bước 5:** Instance không có View nào nhìn đủ rõ bị loại (điểm của nó đổi về −1) và ghi chú số lượng bị loại cho người dùng.

### 4.9 Captioning — Caption có cấu trúc theo Aspect — *(C, dùng Qwen3-VL + xgrammar + Qwen3-Embedding)*

**Visual prompting (`boxed_crop`):** với 3 View tốt nhất của mỗi Instance (dùng lại kế hoạch View của Embedding):
- Crop nới rộng 60% để VLM thấy ngữ cảnh.
- **Làm tối nền:** pixel ngoài mask Instance giảm còn 35% độ sáng.
- **Vẽ khung đỏ** quanh bbox chặt của Instance (độ dày tỉ lệ với kích thước crop).
- Resize để mỗi ảnh ≤ 448×448 pixel.

**Prompt:** các ảnh là cùng một vật từ nhiều góc nhìn, vật là phần sáng trong khung đỏ; nếu phần sáng là bề mặt (sàn, tường, trần) thì vật chính là bề mặt đó; chỉ mô tả vật, không mô tả xung quanh.

**Schema đầu ra (CAPTION_SCHEMA):**
```json
{
  "name": "≤ 40 ký tự, bắt buộc không rỗng",
  "synonyms": ["tối đa 3 tên khác, mỗi tên ≤ 40 ký tự"],
  "identity":   "vật là gì, người ta gọi nó là gì (≤ 200 ký tự)",
  "appearance": "màu, hình dạng, kích thước",
  "material":   "chất liệu, các bộ phận nhìn thấy",
  "use":        "dùng để làm gì"
}
```
Bốn **Aspect** (identity, appearance, material, use) là trục chính của hệ thống: Query sau này cũng được gán Aspect để so khớp đúng khía cạnh.

**Schema-forced generation:**
- xgrammar biên dịch JSON Schema thành grammar (một lần, cache theo schema); mỗi lần generate tạo một `LogitsProcessor` mới để **che mọi token làm JSON sai schema**. Đầu ra luôn là JSON hợp lệ với đúng các khoá và giới hạn độ dài.
- Kích thước vocabulary lấy theo lớp output của model (không theo tokenizer, vì hai số này khác nhau ở Qwen).
- `any_whitespace=False`: nếu cho phép khoảng trắng tuỳ ý giữa các token JSON, không ngân sách token nào đủ.
- **Ngân sách token được suy ra từ schema** để reply luôn đóng được:
  `max_new_tokens = len(JSON khung rỗng) + 12 × (40 × (1 + 3) + 200 × 4)`
  (12 token/ký tự là trường hợp xấu nhất: một cặp surrogate bị escape).
- Greedy decoding (`do_sample=False`) để kết quả tái lập được.
- Vẫn kiểm tra lại bằng `parse_caption` (phòng reply bị cắt). Nếu `identity` rỗng thì tự sinh câu từ name + synonyms (“A chair, also called a seat or stool.”). Mọi Instance **bắt buộc** có Caption; reply không dùng được là lỗi và làm job thất bại, không lặng lẽ bỏ qua.

**Nhúng Caption:** mỗi Aspect không rỗng được Qwen3-Embedding mã hoá riêng (pooling token cuối, chuẩn hoá L2) → mỗi Instance có tối đa 4 vector Caption.

### 4.10 Kết quả của Pipeline

Mỗi `Instance` gồm: id, centroid, bbox (min/max) trong hệ đã căn trọng lực, embedding SigLIP2, Caption, và dict `Aspect → embedding`.

---

## 5. Query Engine — *(C)*

```mermaid
flowchart TD
  T[Query text] --> PA[Query Parser: Qwen3-VL + JSON Schema]
  PA -->|lỗi parse| PL[Plain Query với toàn bộ câu]
  PA -->|không có constraint| PL2[Plain Query với phrase của target]
  PA -->|có constraint| SP[Spatial Query]
  SP -->|điểm Relation tốt nhất = 0| PL2
  PL --> R[Hybrid Ranking]
  PL2 --> R
  SP --> R2[Rank từng phrase] --> SO[Solver ràng buộc] --> OUT
  R --> OUT[Matches + score + anchors]
```

### 5.1 Query Parser

**Biểu diễn có kiểu (`ParsedQuery`):**
- `objects`: tối đa 4 đối tượng, id `a..d`, mỗi đối tượng có `phrase` (cụm danh từ **tiếng Anh**, chỉ thuộc tính của riêng nó) và `aspects` (các Aspect mà phrase nói tới).
- `target`: id của đối tượng người dùng muốn tìm.
- `constraints`: tối đa 4 ràng buộc `(relation, subject, anchors)`.
- `unsupported`: các phần câu không biểu diễn được (trái/phải, trước/sau, phủ định, đếm, thứ tự), trích nguyên văn để báo cho người dùng thay vì ép sai.

**Từ vựng 13 Relation:**

| Nhóm | Relation | Số anchor |
|---|---|---|
| Phương đứng | above, below, on, under | 1 |
| Khoảng cách | near, far_from | 1 |
| Ba ngôi | between | 2 |
| So sánh trong tập ứng viên | nearest_to, farthest_from | 1 |
| Cực trị | largest, smallest, tallest, lowest | 0 |

**Cách hoạt động:**
- Prompt mô tả nghĩa từng Relation và Aspect; câu Query được nhúng dưới dạng **chuỗi JSON** ở dòng cuối và được ghi rõ là dữ liệu để phân tích, không phải lệnh (chống prompt injection).
- Ví dụ: “cái đèn gần sofa” →
  `objects=[{a,"lamp",[identity]},{b,"sofa",[identity]}], target=a, constraints=[{near, a, [b]}]`.
- Hỗ trợ đa ngôn ngữ một cách tự nhiên: Query tiếng Việt được LLM dịch sang phrase tiếng Anh, vốn là ngôn ngữ của Caption và SigLIP2.
- Dùng chung cơ chế schema-forced generation như Captioning (schema có enum cho id, relation, aspect; số anchor tối đa theo Relation).
- **Kiểm tra ngữ nghĩa** sau khi parse (`ParsedQuery.__post_init__`): target phải là một object, id không trùng, đúng số anchor theo Relation, không tự làm anchor của mình, anchor không lặp. Vi phạm → `QueryParseError` → hệ thống **suy biến an toàn** về Plain Query (lỗi model/CUDA thì vẫn báo lỗi request).
- Nguyên tắc: **định tuyến dựa trên Query đã parse, không bao giờ dựa trên từ khoá**.

### 5.2 Hybrid Ranking (`run_query`)

Cho một phrase `p` với Aspect `A`:

1. **Điểm ảnh:** `s_img(i) = e_i · SigLIP2_text(p)`. Văn bản ngắn (≤ 4 từ) được bọc template “this is a photo of {p}.”, viết thường, cắt tối đa 64 token.
2. **Điểm Caption:** `s_cap(i) = max_{a ∈ A ∩ Aspect(i)} c_{i,a} · Qwen3Emb_query(p)`; nếu Instance không có Aspect nào trong A thì lấy max trên mọi Aspect. Query được thêm instruction (“Given a description of an object in a scene, retrieve the caption of that object”), Caption thì không: đây là kiểu **truy hồi bất đối xứng** mà Qwen3-Embedding được huấn luyện. Aspect thắng được trả về để giải thích kết quả.
3. **Chuẩn hoá z-score trong cảnh** cho từng kênh rồi lấy trung bình:
   `fused(i) = (z(s_img)(i) + z(s_cap)(i)) / 2`.
   Hai kênh đến từ hai model khác nhau nên thang cosine khác nhau; z-score trong phạm vi cảnh đưa chúng về cùng thang mà không cần hiệu chỉnh bằng tay.
4. **Bộ lọc tên (`is_semantic_match`):** giữ Instance khi (a) phrase và name/synonyms của Caption có chung từ, sau khi tách token, bỏ stopword và stem số nhiều đơn giản; hoặc (b) chung từ với mô tả của các Aspect được hỏi; hoặc (c) `s_cap ≥ 0.35`. Bộ lọc này chặn các Instance chỉ “giống về hình ảnh” nhưng sai loại vật.
5. **Cắt theo tỉ lệ điểm:** `score(i) = fused(i) / max fused`; Plain Query chỉ giữ `score ≥ 0.5`.

**Không có top_k (ADR 0001):** Query trả về **mọi** Instance liên quan; số kết quả chỉ bị chặn bởi bộ lọc tên và tỉ lệ điểm. Ví dụ cảnh có 10 cái ghế thì “chair” trả về cả 9 ghế vượt ngưỡng thay vì cắt còn 5.

### 5.3 Spatial Reasoning (`run_spatial_query`)

**Các đại lượng hình học** (trên bbox của Instance, trục lên là −Y sau khi căn trọng lực, mặt nằm ngang là XZ):
- `D` = đường chéo bbox của toàn cảnh (để mọi khoảng cách tương đối với kích thước cảnh, không phụ thuộc thang đo).
- `box_gap(a,b)` = khoảng cách Euclid giữa hai bbox (0 nếu chạm hoặc giao).
- Hàm suy giảm: `f(d, s) = 1 nếu d ≤ 0, ngược lại exp(−d / (0.1 · s))`.

**Hàm điểm cho từng Relation (giá trị trong [0, 1]):**

| Relation | Công thức |
|---|---|
| near(s, a) | `f(box_gap(s,a), D)` |
| far_from | `1 − near` |
| above(s, a) | 0 nếu tâm s không cao hơn tâm a; ngược lại `f(khoảng cách hình chiếu XZ, D)` |
| below(s, a) | `above(a, s)` |
| on(s, a) | `above(s,a) × tỉ lệ chồng hình chiếu XZ (so với vật nhỏ hơn) × f(|đáy s − đỉnh a|, D)` |
| under(s, a) | `on(a, s)` |
| between(s, a, b) | `f(khoảng cách từ tâm s đến đoạn tâm a–tâm b, độ dài đoạn)` |
| nearest_to / farthest_from | xếp hạng `box_gap` tới anchor trong các ứng viên của subject, điểm `1 − hạng/(n−1)` |
| largest / smallest | xếp hạng thể tích bbox |
| tallest | xếp hạng chiều cao bbox |
| lowest | xếp hạng độ cao của đáy |

**Thuật toán:**
1. Mỗi phrase khác nhau được rank một lần bằng Hybrid Ranking (không cắt theo tỉ lệ điểm).
2. **Ứng viên target:** mọi Instance qua bộ lọc tên, **không giới hạn số lượng** (để không bỏ sót target đúng quan hệ nhưng điểm phrase thấp).
3. **Ứng viên anchor:** top 5, sau đó lọc theo biên (giữ nếu `s_img ≥ max − 0.05` **hoặc** `s_cap ≥ max − 0.1`; luôn còn ít nhất một ứng viên).
4. **Solver (`solve`):** duyệt **tích Descartes** các ứng viên của mọi object, bỏ tổ hợp dùng một Instance hai lần; điểm tổ hợp = **tích** điểm mọi ràng buộc. Với mỗi Instance target giữ tổ hợp tốt nhất (đồng thời biết anchor nào đã thoả, trả về để viewer tô cùng). Sắp theo điểm, hoà thì theo thứ hạng phrase.
5. Giữ đáp án có điểm Relation ≥ 0.5 × điểm tốt nhất. Nếu điểm tốt nhất = 0 (không tổ hợp nào thoả) → trả lời như Plain Query, và cờ `relations_applied=false` báo cho người dùng.

Không gian tìm kiếm có giới hạn: tối đa 4 object, anchor ≤ 5 ứng viên; chỉ target là không giới hạn, nên chi phí xấp xỉ `|target| × 5³`.

### 5.4 Kết quả trả về

`QueryOut`: danh sách match (instance_id, score, image_score, caption_score, caption_aspect, anchors) cùng các cờ `relations_stated`, `relations_applied`, `unsupported`, `parse_failed` để giao diện giải thích hệ thống đã hiểu Query đến đâu.

---

## 6. Hệ thống Job, lưu trữ và API — *(C)*

### 6.1 Giao thức upload Capture

1. **Phía trình duyệt** (`photos.ts`): đọc ảnh với hướng EXIF, resize theo cạnh dài tối đa và nén lại thành JPEG (tham số lấy từ backend), tạo thumbnail, chạy 3 worker song song.
2. `POST /captures {view_count}` → `capture_id`.
3. `POST /captures/{id}/views`: **mỗi request một ảnh**, vì Cloudflare chặn body lớn (một POST 105 MB bị trả 413). Backend kiểm tra phần mở rộng **và** định dạng thật của file (Pillow verify).
4. Tạo Scene → JobRunner chạy Pipeline.

### 6.2 JobRunner

- **Một job tại một thời điểm** (GPU chỉ đủ cho một Pipeline): `reserve()` có lock, job thứ hai nhận 409.
- Chạy ở thread nền; `_JobReporter` ghi Stage hiện tại và ghi chú (note) vào SQLite; frontend poll `/jobs/{id}` để hiển thị tiến độ từng Stage.
- Huỷ: bật `threading.Event`, Pipeline dừng ở checkpoint kế tiếp, thư mục Scene bị xoá, bản ghi và sự kiện được giữ.
- Khởi động lại backend → job đang chạy dở bị đánh dấu failed (“interrupted by restart”).

### 6.3 Định dạng lưu trữ

SQLite: bảng `scenes` (trạng thái, Stage, lỗi, thời gian, số Instance) và `job_events` (nhật ký Stage/note). Mỗi Scene có thư mục:

| File | Nội dung |
|---|---|
| `points.ply` | PLY nhị phân little-endian: x,y,z float32 + r,g,b uint8 (tự encode/decode) |
| `instance_ids.bin` | int32 LE, **một giá trị cho mỗi điểm, cùng thứ tự với PLY** (−1 = không thuộc Instance) |
| `instances.json` | id, centroid, bbox, Caption |
| `embeddings.npy` | (N, D) embedding SigLIP2 |
| `caption_embeddings.npy` | (N, 4, D'): mỗi Instance một hàng cho mỗi Aspect **theo đúng thứ tự enum**, hàng toàn 0 nghĩa là Aspect trống |

Lưu ý: Scene lưu embedding của model đã dựng nó; đổi model SigLIP2/Qwen3-Embedding thì Scene cũ sẽ bị xếp hạng sai mà không báo lỗi.

### 6.4 API

| Route | Chức năng |
|---|---|
| `POST /captures`, `POST /captures/{id}/views` | Upload Capture |
| `POST /scenes`, `GET /scenes`, `DELETE /scenes/{id}` | Tạo, liệt kê, xoá Scene |
| `GET /scenes/{id}/points`, `GET /scenes/{id}/instance-ids`, `GET /scenes/{id}/instances` | Tải PLY, instance id theo điểm, danh sách Instance + Caption |
| `GET /jobs/{id}`, `POST /jobs/{id}/cancel` | Trạng thái, Stage, sự kiện; huỷ job |
| `POST /scenes/{id}/query` | Query |
| `GET /health`, `GET /options` | Trạng thái backend; tham số cho frontend (giới hạn số ảnh, kích thước và chất lượng ảnh upload) |

Mọi route yêu cầu token (`SCENETIQ_TOKEN`). Schema OpenAPI được export và sinh type TypeScript tự động (`openapi-typescript`), nên frontend và backend luôn khớp kiểu.

---

## 7. Viewer 3D — *(C, trên Three.js)*

- Tải `points.ply` + `instance_ids.bin`, render bằng `THREE.Points`; kích thước điểm tỉ lệ với bán kính bounding sphere; camera đặt hướng `up = (0,−1,0)` khớp với Stage Aligning.
- **Chế độ tô theo Instance:** màu của Instance thứ i có hue `(i · 0.618034) mod 1` (bước tỉ lệ vàng, để các id liền nhau có màu khác hẳn nhau), luân phiên 3 mức sáng; điểm không thuộc Instance tô xám. Rê chuột (hoặc chạm trên thiết bị cảm ứng) để xem tên vật (raycast điểm → instance_id → Caption.name).
- **Heatmap kết quả Query:** mỗi match được tô theo `score ∈ [0,1]` trên thang màu HSL từ xanh dương (0.66) đến đỏ (0); kèm thông tin anchor của Spatial Query.

---

## 8. Chất lượng mã và kiểm thử

- Unit test chỉ chứa logic thuần (không filesystem, SQLite, thread, torch, open3d); model được thay bằng fake tuân theo Protocol, nên test chạy trên CI không cần GPU.
- Các phần được test: domain, đổi camera, căn trọng lực (đồng thuận, chọn mặt phẳng, phép xoay), chọn mask, gộp nhãn, lập kế hoạch View, crop/mask, parse Caption, parser Query, ranking, spatial, answer.
- Kiểm tra tĩnh: ruff, ty (type checker), ESLint, typecheck TypeScript; mọi warning khi test đều là lỗi.

---

## 9. Hạn chế đã biết

- Các hằng số ranking và spatial (tỉ lệ điểm 0.5, tỉ lệ Relation 0.5, ngưỡng Caption 0.35, falloff 0.1, các biên anchor) **chưa được đo trên benchmark**; thư mục `datasets/scannet`, `datasets/scanrefer` đã chuẩn bị cho việc đánh giá.
- Chưa hỗ trợ quan hệ phụ thuộc góc nhìn (trái/phải, trước/sau), phủ định, đếm: những phần này được tách vào `unsupported` và báo cho người dùng.
- DA3 xử lý mọi View trong một lần chạy; chưa có giới hạn số View theo dung lượng GPU.
- Dữ liệu nằm trên đĩa cục bộ của GPU runtime và mất khi runtime bị thu hồi.
- Nếu các View không đồng thuận về hướng lên, cảnh không được căn trọng lực và các Relation theo phương đứng có thể sai (hệ thống có báo cho người dùng).

---

## Phụ lục — Bảng tham số chính

| Stage | Tham số | Giá trị |
|---|---|---|
| Reconstructing | độ phân giải xử lý / phân vị confidence / depth tối đa | 504 / 30% / 12 m |
| Fusing | voxel / truncation | 2 cm / 4 voxel |
| Aligning | số View / góc đồng thuận / tỉ lệ đồng thuận | 12 / 10° / > 50% |
| Aligning | RANSAC: ngưỡng / số mặt / mặt tối thiểu / góc tối đa | 3 cm / 5 / 5% / 10° |
| Superpoints | k / số vertex tối thiểu | 0.01 / 20 |
| Masking | lưới điểm / pred IoU / stability / diện tích tối thiểu / số mask tối đa | 32² / 0.8 / 0.9 / 0.1% / 255 |
| Merging | sai số hiển thị / gộp vùng nhỏ / Instance tối thiểu | 5% / 200 điểm / 50 điểm |
| Embedding | View/Instance / pixel tối thiểu / nới crop / trọng số crop có mask / bán kính splat tối đa | 5 / 30 / 10%, 40% / 0.5 / 12 px |
| Captioning | View/Instance / nới crop / độ sáng nền / pixel tối đa mỗi ảnh | 3 / 60% / 35% / 448² |
| Ranking | tỉ lệ điểm / ngưỡng Caption của bộ lọc tên | 0.5 / 0.35 |
| Spatial | falloff / ứng viên anchor / biên Caption / biên ảnh / tỉ lệ Relation | 0.1·D / 5 / 0.1 / 0.05 / 0.5 |
