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

### 1.1 So sánh với các nghiên cứu liên quan

Các phương pháp zero-shot 3D visual grounding và open-vocabulary 3D scene graph tiêu biểu gần đây đều giả định đã có sẵn mô hình 3D (mesh/point cloud) hoặc chuỗi ảnh RGB-D đã biết camera pose và intrinsics chuẩn:

| Phương pháp | Đầu vào bắt buộc | Cần mesh/point cloud 3D có sẵn? | Cần depth + camera pose/intrinsics? | Cơ chế biểu diễn & truy vấn |
|---|---|---|---|---|
| **ConceptGraphs** (ICRA 2024) | Chuỗi ảnh RGB-D đã hiệu chỉnh kèm pose | Không (gộp từ depth + pose) | **Có** | SAM + CLIP + VLM caption từng nút, LLM suy luận cạnh trên 3D scene graph |
| **LLM-Grounder** (ICRA 2024) | 3D scene / open-vocab 3D features (LERF/OpenScene) từ ảnh đã có pose | **Có** | **Có** | LLM Agent phân rã câu hỏi, gọi công cụ visual grounding và kiểm tra hình học 3D |
| **ZSVG3D** (CVPR 2024) | Point cloud 3D + 3D detector (Mask3D/GT) + ảnh chiếu theo pose | **Có** | **Có** | LLM Visual Programming sinh chuỗi hàm hình học 3D |
| **VLM-Grounder** (CoRL 2024) | Chuỗi ảnh RGB-D đã hiệu chỉnh kèm pose (ScanNet) | Không (tìm trên 2D rồi chiếu lên 3D) | **Có** | VLM Agent chọn ảnh + Grounded-SAM + chiếu đa góc nhìn ra bbox 3D |
| **Transcrib3D** (IROS 2024) | Point cloud 3D + 3D detector (Mask3D/GT) | **Có** | Không trực tiếp (đã nằm trong scan 3D) | Chuyển danh sách vật thể 3D sang văn bản, LLM sinh mã giải biểu thức quy chiếu |
| **SceneTIQ** | **Chỉ cần ảnh RGB chưa hiệu chỉnh** | **Không** (tự dựng bằng DA3 + GeoCalib + TSDF) | **Không** (tự ước lượng bằng DA3) | SAM2 + MV3DIS; SigLIP2 + multi-aspect VLM Caption; Schema-forced Parser + Label Gate + chấm điểm không gian 3D |

Điểm khác biệt chính của SceneTIQ là chạy **end-to-end từ ảnh chụp thường không hiệu chỉnh** (chế độ `da3`), đồng thời vẫn giữ kiến trúc tách lớp để đánh giá công bằng trên cùng điều kiện dữ liệu 3D chuẩn (`gt-mesh`, `gt-instances`) khi đối chiếu với các phương pháp trên.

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
    MP[Model Pipeline: Reconstruction → Perception → Grounding]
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
| `reconstruction/` | **Reconstruction Layer:** DA3, TSDF fusion, căn trọng lực → `SceneGeometry` |
| `perception/` | **Perception Layer:** superpoint, mask SAM2, gộp MV3DIS, độ tin cậy Instance → `InstanceMap` |
| `grounding/` | **Grounding Layer:** embedding và Caption của Instance → `GroundedScene`; `grounding/query/` là Query Engine (parser, ranking, spatial reasoning, answer) |
| `pipeline.py` | `ModelPipeline`: chỉ nối ba tầng và dựng `Reconstruction` để lưu |
| `models/` | Wrapper các model dùng chung (SigLIP2, Qwen3-VL, Qwen3-Embedding) và giải phóng bộ nhớ GPU |
| `evaluation/` | Chỉ số đánh giá và đầu vào ground truth cho từng tầng |
| `storage/` | SQLite (scene, job, sự kiện) + định dạng artifact trên đĩa |
| `api/` | Route FastAPI + schema Pydantic |
| `jobs.py` | JobRunner: chạy pipeline ở thread nền, báo tiến độ, huỷ |
| `vendor/` | Mã nguồn mở bên thứ ba được nhúng và chỉnh sửa (MV3DIS, ScanNet Segmentator) |

Ba tầng độc lập: mỗi tầng nhận một kết quả có kiểu rõ ràng và chỉ import từ các tầng trước nó, không bao giờ từ tầng sau. Nhờ vậy khi đánh giá, đầu vào của một tầng có thể thay bằng ground truth (mục 9), và sai số của tầng trước không lẫn vào điểm của tầng sau.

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
| **MV3DIS** (gộp mask 2D đa góc nhìn thành instance 3D) | github.com/zybjn/MV3DIS, MIT | Viết adapter `InMemoryMV3DIS` nhận mảng numpy thay vì đọc file định dạng ScanNet; bỏ nhánh `point_level` bị lỗi ở upstream; tính khoảng cách tâm bằng `cdist` để tránh ma trận tạm (S,S,3); ma trận tương đồng chỉ cộng dồn các cặp siêu điểm lân cận trên GPU (`neighbor_adjacency`, cho cùng kết quả) thay vì ba ma trận đặc S×S (13 GB mỗi ma trận với 59 324 siêu điểm); cho phép chạy trên CPU |
| **ScanNet Segmentator** (superpoint trên mesh) | ScanNet, C++ | **Port từng dòng sang Python/numpy** (không cần build C++); vector hoá tính normal; xử lý mặt suy biến; sắp xếp ổn định; đánh lại id liên tục |
| **Depth Anything 3** | Bản fork riêng | Chỉ sửa packaging (ràng buộc Python/numpy) để cài được cùng stack |

### 3.3 (C) Phần tự thiết kế và phát triển

1. **Instance Embedding đa góc nhìn**: lập kế hoạch View theo độ hiển thị, splat mask, crop đa tỉ lệ
2. **Captioning có cấu trúc theo Aspect**: visual prompting + schema-forced generation
3. **Query Parser**: chuyển câu tự nhiên thành ParsedQuery có kiểu với 18 Relation và loại vật (`categories`) của từng đối tượng
4. **Hybrid Ranking** hai kênh ảnh + Caption, với cổng nhãn (label gate) quyết định Instance nào liên quan
5. **Spatial Reasoning**: hàm điểm cho 18 Relation (gồm trái/phải/trước/sau theo camera người xem) và bộ giải ràng buộc
6. **Bộ đánh giá trên ScanNet++ và ScanNet (ScanRefer / Nr3D)**: AP phân đoạn Instance, độ chính xác Query theo từng tầng, đánh giá ScanRefer/Nr3D và chế độ replay chạy lại phần xếp hạng trên CPU

---

## 4. Model Pipeline: ba tầng Reconstruction, Perception, Grounding

### 4.1 Điều phối và quản lý bộ nhớ GPU — *(C)*

`ModelPipeline.run(capture, reporter)` chạy lần lượt ba tầng, tổng cộng 8 Stage. Reconstruction gồm 4.2–4.4 và trả về `SceneGeometry`. Perception gồm 4.5–4.7 và trả về `InstanceMap`. Grounding gồm 4.8–4.9 và trả về các Instance đã mô tả:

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

### 4.2 Reconstructing — DA3 *(A)*

- DA3 nhận toàn bộ ảnh trong **một lần chạy** (độ phân giải xử lý cạnh dài 504, `ref_view_strategy="saddle_balanced"`), trả về depth metric, confidence, extrinsics (world→camera) và intrinsics.
- Đổi extrinsics sang `cam_to_world`: `R_c2w = Rᵀ, t_c2w = −Rᵀ t`.
- **Lọc độ sâu:** ngưỡng tin cậy là **phân vị 30% của confidence trên toàn bộ ảnh** (một ngưỡng chung cho cả Capture). Một pixel được giữ khi depth hữu hạn, > 0, ≤ 12 m và confidence ≥ ngưỡng; còn lại đặt depth = 0 (không biết). Việc này loại nhiễu ở vùng phản chiếu, bầu trời, mép vật trước khi fusion.

### 4.3 Fusing — Open3D TSDF *(A)*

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

- Phân đoạn đồ thị **Felzenszwalb–Huttenlocher** trên mesh: mỗi cạnh tam giác (a,b) có trọng số `w = 1 − n_a·n_b` (bình phương nếu bề mặt lồi, để ưu tiên cắt ở chỗ lõm), hợp nhất bằng union-find với ngưỡng thích nghi `τ = w + k/|C|` (k = 0.01), sau đó gộp các vùng < 5 vertex. Ngưỡng cũ 20 vertex làm superpoint quá thô trên mesh TSDF 2 cm: gán cho mỗi superpoint nhãn GT đa số chỉ đạt AP50 26, và đây là trần của mọi bước gộp phía sau; với 5 vertex trần lên AP50 46.
- Kết quả: vài nghìn **superpoint**, những mảnh bề mặt nhỏ, phẳng, gần như chắc chắn chỉ thuộc một vật. Đây là đơn vị nguyên tử để MV3DIS gộp (MV3DIS luôn được truyền id superpoint vì chế độ point-level ở upstream bị lỗi).

### 4.6 Masking — SAM2 *(A)* + chọn mask *(C)*

- SAM2 Automatic Mask Generator chạy trên **ảnh gốc thu về cạnh dài tối đa 1024 px** (không phải ảnh 504 px của DA3, để giữ vật nhỏ), lưới 48×48 điểm prompt, `pred_iou ≥ 0.8`, `stability ≥ 0.9`, bfloat16. Mỗi mask được thu nhỏ về độ phân giải depth bằng box filter (pixel thuộc mask khi ít nhất một nửa diện tích nằm trong mask).
- **Chọn mask (`select_masks`):** bỏ mask có diện tích < 0.1% ảnh, sắp theo predicted IoU giảm dần, giữ tối đa **255 mask/ảnh** (MV3DIS mã hoá nhãn pixel bằng uint8).

### 4.7 Merging — MV3DIS *(B)* + hậu xử lý *(C)*

MV3DIS gộp superpoint thành instance dựa trên **mức độ nhất quán của chúng với mask 2D qua nhiều góc nhìn**:

1. Chiếu mọi điểm vào mọi View; một điểm “được nhìn thấy” nếu độ sâu chiếu khớp depth map trong sai số tương đối 5%.
2. NMS mask theo từng View.
3. **Region growing lần 1:** hai superpoint kề nhau (theo k-NN, tối đa 2 bước) có độ tương đồng cao nếu chúng thường rơi vào cùng một mask trong các View cùng nhìn thấy cả hai → ma trận kề có trọng số → tăng trưởng vùng.
4. **Mask matching refinement:** với mỗi vùng chọn các View nhìn rõ nhất, tính lại trọng số mask theo mức độ khớp vùng 3D, NMS lại, rồi region growing lại.
5. Gộp vùng nhỏ (< 200 điểm) vào vùng kề giống nhất.

**Độ tin cậy Instance (`instance_confidence`):** ở mỗi View nhìn thấy ít nhất 20 điểm của Instance, lấy mask SAM2 có `độ phủ × độ thuần × predicted IoU` lớn nhất (độ phủ là tỉ lệ điểm nhìn thấy của Instance nằm trong mask, độ thuần là tỉ lệ điểm trong mask thuộc Instance), rồi lấy trung bình qua các View. Điểm này được lưu cùng Instance và dùng để xếp hạng khi tính AP.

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
- **Sinh theo lô:** các Instance được caption theo lô 32 (`CAPTION_BATCH_SIZE`). Tokenizer đệm bên trái; mỗi hàng của lô có một grammar matcher riêng. Nếu hết bộ nhớ GPU, lô được chia đôi rồi chạy lại, và kích thước nhỏ hơn được giữ cho các lô sau. Mỗi job ghi số lô, số token prompt và token sinh ra, thời gian prefill và tổng thời gian vào ghi chú của Stage.
- Vẫn kiểm tra lại bằng `parse_caption` (phòng reply bị cắt). Nếu `identity` rỗng thì tự sinh câu từ name + synonyms (“A chair, also called a seat or stool.”). Mọi Instance **bắt buộc** có Caption; reply không dùng được là lỗi và làm job thất bại, không lặng lẽ bỏ qua.

**Nhúng Caption:** mỗi Aspect không rỗng được Qwen3-Embedding mã hoá riêng (pooling token cuối, chuẩn hoá L2) → mỗi Instance có tối đa 4 vector Caption.

### 4.10 Kết quả của Pipeline

Mỗi `Instance` gồm: id, số điểm, centroid, bbox (min/max) trong hệ đã căn trọng lực, embedding SigLIP2, Caption, và dict `Aspect → embedding`.

---

## 5. Query Engine — *(C)*

```mermaid
flowchart TD
  T[Query text + camera người xem] --> PA[Query Parser: Qwen3-VL + JSON Schema]
  PA -->|lỗi parse| PL[Plain Query với toàn bộ câu]
  PA -->|không có constraint| PL2[Plain Query với phrase của target]
  PA -->|có constraint| SP[Spatial Query]
  SP -->|điểm tốt nhất = 0| PL2
  PL --> G[Cổng nhãn theo categories]
  PL2 --> G
  G --> R[Hybrid Ranking]
  SP --> G2[Cổng nhãn + rank từng phrase] --> SO[Solver ràng buộc] --> OUT
  R --> OUT[Matches + score + anchors]
```

### 5.1 Query Parser

**Biểu diễn có kiểu (`ParsedQuery`):**
- `objects`: tối đa 4 đối tượng, id `a..d`, mỗi đối tượng có `phrase` (cụm danh từ **tiếng Anh**, chỉ thuộc tính của riêng nó) và `aspects` (các Aspect mà phrase nói tới), cùng `categories` (tối đa 3 tên loại vật tiếng Anh, ví dụ `chair`; để trống khi câu không nêu loại vật, như “thứ gì đó màu đỏ”).
- `target`: id của đối tượng người dùng muốn tìm.
- `constraints`: tối đa 4 ràng buộc `(relation, subject, anchors, ordinal)`; `ordinal` (1–9, mặc định 1) là vị trí thứ n cho các Relation chọn một vật trong nhóm (“cái ghế thứ hai từ bên phải”, “cái hộp lớn thứ hai”).
- `unsupported`: các phần câu không biểu diễn được (phủ định, đếm…), trích nguyên văn để báo cho người dùng thay vì ép sai. `clean_unsupported` bỏ khỏi danh sách này cả câu Query, phrase của một object, từ của một Relation đã được biểu diễn và các cụm chỉ dẫn nhập như “this is a”, “there is”, vì model đôi khi chép lại chúng.

**Từ vựng 21 Relation:**

| Nhóm | Relation | Số anchor |
|---|---|---|
| Phương đứng | above, below, on, under | 1 |
| Khoảng cách | near, far_from | 1 |
| Ba ngôi | between | 2 |
| So sánh trong tập ứng viên | nearest_to, farthest_from | 1 |
| Cực trị | largest, smallest, tallest, lowest | 0 |
| Theo góc nhìn người xem | left_of, right_of, in_front_of, behind | 1 |
| Thứ tự theo góc nhìn | leftmost, rightmost, middle | 0 |
| Chứa | inside | 1 |

**Cách hoạt động:**
- Prompt mô tả nghĩa từng Relation và Aspect; câu Query được nhúng dưới dạng **chuỗi JSON** ở dòng cuối và được ghi rõ là dữ liệu để phân tích, không phải lệnh (chống prompt injection).
- Ví dụ: “cái đèn gần sofa” →
  `objects=[{a,"lamp",[identity],[lamp]},{b,"sofa",[identity],[sofa]}], target=a, constraints=[{near, a, [b]}]`.
- Hỗ trợ đa ngôn ngữ một cách tự nhiên: Query tiếng Việt được LLM dịch sang phrase tiếng Anh, vốn là ngôn ngữ của Caption và SigLIP2.
- Dùng chung cơ chế schema-forced generation như Captioning (schema có enum cho id, relation, aspect; số anchor tối đa theo Relation).
- **Kiểm tra ngữ nghĩa** sau khi parse (`ParsedQuery.__post_init__`): target phải là một object, id không trùng, đúng số anchor theo Relation, không tự làm anchor của mình, anchor không lặp. Bộ đọc bỏ riêng ràng buộc vi phạm (id lạ, sai số anchor, tự làm anchor) thay vì bỏ cả câu, và lấy object đầu tiên khi target không phải một object; chỉ reply không dùng được mới gây `QueryParseError` → hệ thống **suy biến an toàn** về Plain Query (lỗi model/CUDA thì vẫn báo lỗi request).
- Nguyên tắc: **định tuyến dựa trên Query đã parse, không bao giờ dựa trên từ khoá**.
- Prompt có 9 ví dụ mẫu tiếng Anh và tiếng Việt (có một câu mô tả kiểu ScanRefer và một câu có thứ tự); một unit test đọc lại các ví dụ để chắc chúng vẫn là reply hợp lệ.
- Kết quả parse được cache LRU 256 câu trong bộ nhớ, nên đổi prompt cần khởi động lại backend.
- Trái/phải/trước/sau và leftmost/rightmost/middle cần camera người xem. Query không kèm camera thì hệ thống dùng **viewer mặc định**: trong các camera đã chụp cảnh (lưu ở `cameras.npz` của Reconstruction), chọn camera có trục nhìn hướng gần nhất về anchor (với Relation không anchor: về tâm các ứng viên). Chỉ khi cảnh không có camera nào, các ràng buộc này mới bị bỏ và ghi vào `unsupported` (ví dụ “left of (no viewer camera)”).

### 5.2 Hybrid Ranking (`run_query`)

Cho một phrase `p` với Aspect `A`:

1. **Điểm ảnh:** `s_img(i) = e_i · SigLIP2_text(p)`. Văn bản ngắn (≤ 4 từ) được bọc template “this is a photo of {p}.”, viết thường, cắt tối đa 64 token.
2. **Điểm Caption:** `s_cap(i) = max_{a ∈ A ∩ Aspect(i)} c_{i,a} · Qwen3Emb_query(p)`; nếu Instance không có Aspect nào trong A thì lấy max trên mọi Aspect. Query được thêm instruction (“Given a description of an object in a scene, retrieve the caption of that object”), Caption thì không: đây là kiểu **truy hồi bất đối xứng** mà Qwen3-Embedding được huấn luyện. Aspect thắng được trả về để giải thích kết quả.
3. **Chuẩn hoá z-score trong cảnh** cho từng kênh rồi lấy trung bình:
   `fused(i) = (z(s_img)(i) + z(s_cap)(i)) / 2`.
   Hai kênh đến từ hai model khác nhau nên thang cosine khác nhau; z-score trong phạm vi cảnh đưa chúng về cùng thang mà không cần hiệu chỉnh bằng tay.
4. **Cổng nhãn (`gate_instances`):** quyết định Instance nào liên quan, trước khi xét điểm.
   - Object có `categories`: giữ Instance có name hoặc synonym của Caption khớp một category. Các từ được đưa về số ít. **Khớp đúng** (cùng các từ khi ghép liền: “book shelf” = “bookshelf”) nhận hệ số 1. **Khớp lỏng** (cùng danh từ chính và mọi từ của category đều có trong nhãn: “chair” với “office chair”) nhận hệ số 0.9.
   - Không nhãn nào khớp: Qwen3-VL chọn trong danh sách tên của cảnh những tên chỉ cùng loại vật (schema `enum` chỉ cho phép tên có thật; cache LRU 512). Mỗi tên được chọn còn phải qua một câu hỏi xác nhận yes/no (“tên này có phải loại vật đó không?”), vì ở lần đánh giá đầu, model một mình hay chọn bừa một tên không liên quan; tên được xác nhận nhận hệ số 0.9. Vẫn không có thì câu trả lời rỗng: vật không có trong cảnh.
   - Object không có `categories`: giữ mọi Instance trừ tường, sàn, trần (trừ khi Query gọi tên chúng).
   - Lý do: đo trên dữ liệu thật, điểm ảnh và điểm Caption thô của vật đúng, vật sai loại và vật không có trong cảnh chồng lấn nhau, nên không ngưỡng cố định nào trên điểm thô tách được chúng. Tên trong Caption là tín hiệu rời rạc, ổn định hơn.
5. **Điểm phrase:** `score(i) = (fused(i) − min fused của cả cảnh) / (max fused trong các Instance được giữ − min fused của cả cảnh) × hệ số nhãn`. Plain Query có `categories` trả về mọi Instance qua cổng; không có `categories` thì chỉ giữ `score ≥ 0.5 × score tốt nhất`. Không có top-k.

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
| nearest_to / farthest_from | xếp hạng `box_gap` tới anchor (hoà thì theo khoảng cách tâm) trong các ứng viên của subject, điểm `1 − hạng/(n−1)` |
| largest / smallest | xếp hạng thể tích bbox (mét khối), hoà thì xét số điểm |
| leftmost / rightmost / middle | xếp hạng tâm Instance trên trục phải của viewer |
| tallest | xếp hạng chiều cao bbox |
| lowest | xếp hạng độ cao của đáy |
| left_of / right_of(s, a) | camera người xem cho hướng tới `f` (chiếu lên mặt ngang) và trục phải `r = f × lên`; với `δ = tâm s − tâm a`: 0 nếu s nằm sai phía, ngược lại `|δ·r| / (|δ·r| + |δ·f|) × f(box_gap(s,a), D)` |
| in_front_of / behind(s, a) | như trên nhưng theo trục `f`; “trước” là gần người xem hơn anchor |
| inside(s, a) | thể tích phần bbox của s nằm trong bbox của a / thể tích bbox của s |

**Thuật toán:**
1. Mỗi object qua cổng nhãn theo `categories` của nó, rồi được rank bằng Hybrid Ranking (không cắt theo tỉ lệ điểm). Mỗi tổ hợp (phrase, Aspect, categories) chỉ rank một lần.
2. **Ứng viên target:** mọi Instance qua cổng nhãn, **không giới hạn số lượng** (để không bỏ sót target đúng quan hệ nhưng điểm phrase thấp). Riêng target không có `categories` thì chỉ giữ điểm phrase ≥ 0.5 × tốt nhất.
3. **Ứng viên anchor:** top 5, sau đó lọc theo biên (giữ nếu `s_img ≥ max − 0.05` **hoặc** `s_cap ≥ max − 0.1`; luôn còn ít nhất một ứng viên).
4. Target không còn ứng viên nào → câu trả lời rỗng. Anchor không còn ứng viên nào (ví dụ không có sofa trong cảnh) → bỏ quan hệ, trả lời như Plain Query của target với `relations_applied=false` (trên 229 câu ScanRefer, top-1 tăng từ 37,1% lên 44,5%).
5. **Solver (`solve`):** duyệt **tích Descartes** các ứng viên của mọi object, bỏ tổ hợp dùng một Instance hai lần. Điểm tổ hợp = **tích** điểm mọi ràng buộc × `phrase(target)^1` × `Π phrase(anchor)^0.5`, nên khi nhiều anchor cùng thoả quan hệ, anchor khớp tên hơn được chọn. Với mỗi Instance target giữ tổ hợp tốt nhất (đồng thời biết anchor nào đã thoả, trả về để viewer tô cùng). Sắp theo điểm, hoà thì theo thứ hạng phrase.
6. Giữ đáp án có điểm ≥ 0.5 × điểm tốt nhất. Nếu điểm tốt nhất = 0 (không tổ hợp nào thoả) → trả lời như Plain Query, và cờ `relations_applied=false` báo cho người dùng.

Không gian tìm kiếm có giới hạn: tối đa 4 object, anchor ≤ 5 ứng viên; chỉ target là không giới hạn, nên chi phí xấp xỉ `|target| × 5³`.

**Thuộc tính tính từ dữ liệu 3D (`attributes.py`).** Từ chỉ màu (12 màu cơ bản, ví dụ black, white, gray, brown) và kích thước/hình dạng (large, small, tall, short, wide, narrow, long, flat) trong phrase tiếng Anh do parser sinh ra được chấm trên dữ liệu 3D của các Instance qua cổng nhãn: màu là xác suất của màu đó theo khoảng cách Lab từ màu trung vị của các điểm Instance (lưu ở `instances.json`); kích thước là thứ hạng thể tích, chiều cao, cạnh đáy lớn nhất, độ thuôn hay độ dẹt của bbox. Mỗi thuộc tính nhân điểm phrase với `0.5 + 0.5 × điểm thuộc tính`. Trên 588 truy vấn ScanNet++ với thực thể chuẩn, nhóm thuộc tính tăng từ 27,7% lên 50,5% Acc@0,25 (câu trả lời rỗng tính là sai).

**Xếp hạng lại bằng Qwen3-VL (`rerank.py`).** Khi câu nêu nhiều hơn một loại vật (có quan hệ, thuộc tính, phần `unsupported`, hoặc parse lỗi), tối đa 5 ứng viên đầu được đưa cho Qwen3-VL dưới dạng ảnh crop có khung đỏ (lưu ở `crops/<id>.jpg` khi chạy Grounding), kèm câu gốc; model chọn một số thứ tự hoặc “none” bằng schema enum. Ứng viên được chọn lên đầu, thứ tự còn lại giữ nguyên. Hiệu quả của bước này cần một lượt chạy GPU mới để đo.

### 5.4 Kết quả trả về

`QueryIn`: `text` và `viewer` tuỳ chọn (vị trí và hướng nhìn của camera viewer 3D, trong hệ toạ độ Reconstruction); frontend luôn gửi camera hiện tại.

`QueryOut`: danh sách match (instance_id, score, image_score, caption_score, caption_aspect, anchors) cùng các cờ `relations_stated`, `relations_applied`, `unsupported`, `parse_failed` để giao diện giải thích hệ thống đã hiểu Query đến đâu.

---

## 6. Hệ thống Job, lưu trữ và API — *(C)*

### 6.1 Giao thức upload Capture

1. **Phía trình duyệt** (`photos.ts`): đọc ảnh với hướng EXIF, resize theo cạnh dài tối đa và nén lại thành JPEG (tham số lấy từ backend), tạo thumbnail, chạy 3 worker song song.
2. `POST /captures {view_count}` → `capture_id`.
3. `POST /captures/{id}/views`: **mỗi request một ảnh**
4. Tạo Scene → JobRunner chạy Pipeline.

### 6.2 JobRunner

- Chạy ở thread nền; `_JobReporter` ghi Stage hiện tại và ghi chú (note) vào SQLite; frontend poll `/jobs/{id}` để hiển thị tiến độ từng Stage.
- Huỷ: bật `threading.Event`, Pipeline dừng ở checkpoint kế tiếp, thư mục Scene bị xoá, bản ghi và sự kiện được giữ.

### 6.3 Định dạng lưu trữ

SQLite: bảng `scenes` (trạng thái, Stage, lỗi, thời gian, số Instance) và `job_events` (nhật ký Stage/note). Mỗi Scene có thư mục:

| File | Nội dung |
|---|---|
| `points.ply` | PLY nhị phân little-endian: x,y,z float32 + r,g,b uint8 (tự encode/decode) |
| `instance_ids.bin` | int32 LE, **một giá trị cho mỗi điểm, cùng thứ tự với PLY** (−1 = không thuộc Instance) |
| `instances.json` | id, số điểm, centroid, bbox, Caption |
| `embeddings.npy` | (N, D) embedding SigLIP2 |
| `caption_embeddings.npy` | (N, 4, D'): mỗi Instance một hàng cho mỗi Aspect **theo đúng thứ tự enum**, hàng toàn 0 nghĩa là Aspect trống |

### 6.4 API

| Route | Chức năng |
|---|---|
| `POST /captures`, `POST /captures/{id}/views` | Upload Capture |
| `POST /scenes`, `GET /scenes`, `DELETE /scenes/{id}` | Tạo, liệt kê, xoá Scene |
| `GET /scenes/{id}/points`, `GET /scenes/{id}/instance-ids`, `GET /scenes/{id}/instances` | Tải PLY, instance id theo điểm, danh sách Instance + Caption |
| `GET /jobs/{id}`, `POST /jobs/{id}/cancel` | Trạng thái, Stage, sự kiện; huỷ job |
| `POST /scenes/{id}/query` | Query (kèm camera người xem tuỳ chọn) |
| `GET /health`, `GET /options` | Trạng thái backend; tham số cho frontend (giới hạn số ảnh, kích thước và chất lượng ảnh upload) |

---

## 7. Viewer 3D — *(C, trên Three.js)*

- Tải `points.ply` + `instance_ids.bin`, render bằng `THREE.Points`; kích thước điểm tỉ lệ với bán kính bounding sphere; camera đặt hướng `up = (0,−1,0)` khớp với Stage Aligning.
- **Chế độ tô theo Instance:** màu của Instance thứ i có hue `(i · 0.618034) mod 1` (bước tỉ lệ vàng, để các id liền nhau có màu khác hẳn nhau), luân phiên 3 mức sáng; điểm không thuộc Instance tô xám. Rê chuột (hoặc chạm trên thiết bị cảm ứng) để xem tên vật (raycast điểm → instance_id → Caption.name).
- **Heatmap kết quả Query:** mỗi match được tô theo `score ∈ [0,1]` trên thang màu HSL từ xanh dương (0.66) đến đỏ (0); kèm thông tin anchor của Spatial Query.
- Mỗi Query gửi kèm vị trí và hướng của camera đang xem, để trái/phải/trước/sau được hiểu theo góc nhìn của người dùng.

---

## 8. Chất lượng mã và kiểm thử

- Unit test chỉ chứa logic thuần (không filesystem, SQLite, thread, torch, open3d); model được thay bằng fake tuân theo Protocol, nên test chạy trên CI không cần GPU.
- Các phần được test: domain, đổi camera, căn trọng lực (đồng thuận, chọn mặt phẳng, phép xoay), chọn mask, gộp nhãn, lập kế hoạch View, crop/mask, parse Caption, Captioning theo lô, parser Query, cổng nhãn, LRU cache, ranking, spatial, answer, và các module đánh giá (căn hệ toạ độ, AP, sinh Query, replay).
- Kiểm tra tĩnh: ruff, ty (type checker), ESLint, typecheck TypeScript; mọi warning khi test đều là lỗi.

---

## 9. Đánh giá trên ScanNet++ và ScanNet (ScanRefer / Nr3D)

Hướng dẫn chạy từng bước: [scannetpp-evaluation-colab.md](../guides/scannetpp-evaluation-colab.md). Quy tắc chi tiết: [docs/agents/evaluation.md](../agents/evaluation.md).

### 9.1 Đánh giá tách lớp trên ScanNet++

- **Dữ liệu:** ScanNet++ val theo bố cục của Open3DIS; mỗi cảnh lấy 80 khung hình. Chỉ chấm các điểm ground truth mà các khung đã chọn nhìn thấy, và chỉ các instance có ít nhất 30% điểm được thấy.
- **Quy trình:** `prepare.py` (CPU) đóng gói ảnh, depth, mesh và ground truth. Notebook `gpu_server.ipynb` ở chế độ `MODE = "evaluation"` chạy SceneTIQ trên GPU. Cuối cùng `score.py` (CPU) chấm từng tầng; có thể chấm riêng một tầng bằng `eval_reconstruction.py`, `eval_perception.py` hoặc `eval_grounding.py`.
- **Đánh giá độc lập từng tầng:** mỗi tầng được chạy trên đầu vào không mang sai số của các tầng trước:

| Run | Reconstruction | Perception | Dùng để chấm |
|---|---|---|---|
| `da3` | DA3 từ ảnh | SAM2 + MV3DIS | Reconstruction, và cả hệ thống end-to-end |
| `gt-mesh` | mesh, depth và pose thật | SAM2 + MV3DIS | Perception, trên cùng mesh với Open3DIS và ISBNet |
| `gt-instances` | mesh, depth và pose thật | Instance thật | Grounding |

- **Reconstruction Layer:** ATE của tâm camera sau Umeyama Sim(3); AbsRel và δ<1.25 của depth từng View so với depth thật, sau khi nhân tỉ lệ Sim(3); accuracy, completeness, Chamfer và F-score ở 5 cm so với mesh, sau ICP.
- **Perception Layer:** AP theo code benchmark ScanNet (IoU 0.5:0.95, 0.5, 0.25), class-agnostic, xếp hạng theo độ tin cậy Instance; so với proposal của ISBNet. Kèm tỉ lệ vật tìm được ở IoU 0.25 và 0.5. `resegment.py` chạy lại Superpoints và Merging trên CPU từ mask SAM2 đã ghi (`masks.npz`). Thử với mask 2D dựng từ ground truth cho thấy giới hạn đầu tiên là superpoint chứ không phải SAM2: với 20 vertex/superpoint, MV3DIS chỉ đạt AP50 22.6; với 5 vertex đạt 33.9.
- **Grounding Layer:** Query chia bốn nhóm: A ngữ nghĩa, B thuộc tính, C không gian (14 quan hệ trong 6 họ), D kết hợp. Mọi Query đều được sinh tự động từ bbox ground truth theo cùng một cách cho mọi cảnh, tối đa 3 Query cho mỗi loại trong mỗi cảnh. Query trái/phải/trước/sau lấy khung hình nhìn thấy anchor gần tâm ảnh nhất làm camera người xem. Chỉ số gồm P/R/F1 và Acc ở IoU 0.25 và 0.5, AP theo lớp trên 84 lớp benchmark (chia head/common/tail), tỉ lệ từ chối vật vắng mặt và ablation không parser. Con số của run `gt-instances` là con số đo riêng tầng này.
- **Căn hệ toạ độ:** kết quả được đưa về hệ của ground truth bằng Umeyama Sim(3) trên tâm camera, tinh chỉnh bằng ICP. Nhãn được gán cho điểm ground truth bằng láng giềng gần nhất trong 5 cm. Mesh ScanNet++ có trục z hướng lên, nên được xoay về quy ước −y hướng lên của SceneTIQ cùng với camera.
- **Replay:** lần chạy GPU ghi lại mọi lần parse, khớp nhãn và embedding. `replay.py` trả lời lại cùng các Query bằng code xếp hạng hiện tại trên CPU, để đo tác động của từng hằng số mà không cần GPU.
- **Depth thật:** chỉ giữ các pixel khớp mesh ground truth (sai lệch ≤ 5%), vì depth iPhone nhìn xuyên qua cửa ra vùng mà mesh không có.
- **Tốc độ:** các run chạy chung một process; Query của mỗi cảnh được parse theo lô trước khi trả lời, và các run sau dùng lại kết quả parse của run đầu.

### 9.2 Đánh giá 3D Visual Grounding trên ScanNet (ScanRefer và Nr3D)

- **Dữ liệu:** 5 cảnh thuộc tập `scannetv2_val` (`datasets/scannet/scenes.txt`: `scene0011_00`, `scene0231_00`, `scene0458_00`, `scene0607_00`, `scene0665_00`), mỗi cảnh lấy 50 Query cho ScanRefer và 50 Query cho Nr3D (tổng 250 Query mỗi benchmark, tương đương quy mô mẫu 250 của VLM-Grounder). Đóng gói bằng `prepare_referit.py`, chấm điểm bằng `eval_referit.py` (tích hợp trong `score.py`).
- **Ba cấu hình chạy để đối chiếu với các nghiên cứu trước:**
  - `gt-instances`: dùng mesh và đối tượng GT (không cấp nhãn lớp) — chấm **Nr3D** theo đúng thiết lập chuẩn và **ScanRefer** với GT proposals để đo riêng năng lực tầng Grounding.
  - `gt-mesh`: dùng mesh ScanNet thật + `SAM2 + MV3DIS` — chấm **ScanRefer** trong điều kiện có sẵn dữ liệu 3D chuẩn, tương đương mặt bằng so sánh với các phương pháp dùng mesh/RGB-D có pose.
  - `da3`: chỉ dùng **ảnh RGB chưa hiệu chỉnh** qua toàn bộ pipeline (`DA3` + `SAM2 + MV3DIS` + `GroundingLayer`), sau đó căn về hệ GT bằng Umeyama Sim(3) + ICP — phản ánh kịch bản thực tế không cần máy quét RGB-D hay pose có sẵn.
- **Chỉ số & đối chiếu:** dự đoán lấy top-1 của câu trả lời (`system` và ablation `no_parser`). **ScanRefer** chấm Acc@0.25 và Acc@0.5 theo box căn trục (chia nhánh Unique / Multiple); **Nr3D** chấm Overall, Easy, Hard, View-Dependent và View-Independent. Bảng kết quả kèm các mốc zero-shot đã công bố (ZSVG3D, SeeGround, View-on-Graph, Z3D, DUSt3R→Z3D, VLM-Grounder, QVR3D) lưu trong `eval_referit.py` để đối chiếu.

---

## 10. Hạn chế

- Chưa hỗ trợ phủ định và đếm: những phần này được tách vào `unsupported` và báo cho người dùng.
- Trái/phải/trước/sau khi gọi API không kèm camera được tính theo viewer mặc định (camera chụp nhìn thẳng nhất vào anchor), có thể khác góc nhìn người viết câu.
- Cổng nhãn dựa vào tên trong Caption: Caption gọi sai tên vật thì Instance đó bị loại dù hình ảnh khớp.
- Bbox căn theo trục là một xấp xỉ hình dạng của vật.
- Nếu các View không đồng thuận về hướng lên, cảnh không được căn trọng lực và các Relation theo phương đứng có thể sai (hệ thống có báo cho người dùng).
- Các hằng số ranking và spatial được chọn theo kinh nghiệm; bộ replay ScanNet++ là công cụ để đo chúng.

---

## Phụ lục — Bảng tham số chính

| Stage | Tham số | Giá trị |
|---|---|---|
| Reconstructing | độ phân giải xử lý / phân vị confidence / depth tối đa | 504 / 30% / 12 m |
| Fusing | voxel / truncation | 2 cm / 4 voxel |
| Aligning | số View / góc đồng thuận / tỉ lệ đồng thuận | 12 / 10° / > 50% |
| Aligning | RANSAC: ngưỡng / số mặt / mặt tối thiểu / góc tối đa | 3 cm / 5 / 5% / 10° |
| Superpoints | k / số vertex tối thiểu | 0.01 / 5 |
| Masking | cạnh dài ảnh / lưới điểm / pred IoU / stability / diện tích tối thiểu / số mask tối đa | 1024 px / 48² / 0.8 / 0.9 / 0.1% / 255 |
| Merging | sai số hiển thị / gộp vùng nhỏ / Instance tối thiểu | 5% / 200 điểm / 50 điểm |
| Embedding | View/Instance / pixel tối thiểu / nới crop / trọng số crop có mask / bán kính splat tối đa | 5 / 30 / 10%, 40% / 0.5 / 12 px |
| Captioning | View/Instance / nới crop / độ sáng nền / pixel tối đa mỗi ảnh / lô | 3 / 60% / 35% / 448² / 32 |
| Query Parser | cache parse / cache khớp nhãn | 256 / 512 câu |
| Ranking | tỉ lệ điểm (Query không nêu loại vật) / hệ số nhãn khớp lỏng | 0.5 / 0.9 |
| Spatial | falloff / ứng viên anchor / biên Caption / biên ảnh / tỉ lệ Relation / tỉ lệ cắt target không có loại vật | 0.1·D / 5 / 0.1 / 0.05 / 0.5 / 0.5 |
| Spatial | số mũ điểm phrase của target / anchor | 1 / 0.5 |
