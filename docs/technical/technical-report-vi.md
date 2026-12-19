# SceneTIQ — Báo cáo kỹ thuật chi tiết

> Tài liệu mô tả kỹ thuật đầy đủ của SceneTIQ, làm nguồn cho các chương phương pháp, kiến trúc, đánh giá của khoá luận và cho phần trình bày bảo vệ. Tài liệu đi theo đúng thứ tự pipeline: mỗi tầng một mục, mỗi Stage một tiểu mục với mục đích, đầu vào, các bước thuật toán, đầu ra và tham số. Mọi hằng số, công thức và tên hàm đều lấy từ mã nguồn `src/scenetiq`; tên hàm và tên tệp được ghi kèm để đối chiếu. Số liệu kết quả lấy từ [canonical.md](../thesis/canonical.md).
>
> Mỗi thành phần được xếp vào một trong ba nhóm: **(A) công nghệ có sẵn, dùng nguyên**, **(B) mã nguồn mở hoặc thuật toán đã công bố, được tích hợp và cài đặt lại**, **(C) phần tự thiết kế và phát triển**. Phần (C) được mô tả kỹ kiến trúc bên trong và thuật toán.

---

## 1. Tổng quan

### 1.1 Bài toán

**Đầu vào** là một tập ảnh RGB chụp thông thường của một không gian trong nhà: không có depth, không có pose camera, không có intrinsics. **Đầu ra** gồm:

1. Một **Reconstruction 3D**: đám mây điểm có màu của cả cảnh, cùng camera của mọi ảnh, đã căn theo trọng lực.
2. Đám mây điểm được tách thành các **Instance** (từng đồ vật riêng: ghế, bàn, đèn, sàn, tường…), mỗi Instance có độ tin cậy, embedding ảnh, Caption có cấu trúc, màu trung vị và hộp bao.
3. Người dùng gõ **Query** tự do bằng ngôn ngữ tự nhiên, ví dụ "the red chair", "cái hộp trên kệ", "đèn gần sofa nhất", và hệ thống tô sáng các Instance khớp ngay trên mô hình 3D, kèm các Instance làm mốc (Anchor) của quan hệ không gian.

Đây là bài toán **open-vocabulary 3D instance segmentation + 3D visual grounding** từ ảnh chưa hiệu chỉnh.

### 1.2 Ý tưởng chính

Kết hợp các foundation model có sẵn (ước lượng độ sâu và pose, phân đoạn 2D, nhúng ảnh và văn bản, mô hình thị giác–ngôn ngữ) bằng một pipeline hình học và một bộ máy truy vấn tự thiết kế:

- Dựng hình học 3D từ ảnh (Reconstruction Layer) → gộp mask 2D đa góc nhìn thành Instance 3D (Perception Layer).
- Mỗi Instance được mô tả theo **hai kênh độc lập** (Grounding Layer): embedding hình ảnh đa góc nhìn (SigLIP2) và **Caption có cấu trúc** do VLM sinh ra (Qwen3-VL), Caption được nhúng theo từng khía cạnh (Aspect) bằng Qwen3-Embedding.
- Query được VLM phân tích thành một **cấu trúc có kiểu** ép theo JSON Schema (các đối tượng, loại vật, đối tượng đích, các ràng buộc quan hệ). Một **cổng nhãn** quyết định Instance nào liên quan; các Instance qua cổng được xếp hạng bằng kết hợp điểm hai kênh, **điểm thuộc tính tính trên dữ liệu 3D** (màu, kích thước, hình dạng) và **điểm quan hệ không gian tính trên hình học 3D** đã căn trọng lực.

### 1.3 So sánh với các nghiên cứu liên quan

Các phương pháp zero-shot 3D visual grounding và open-vocabulary 3D scene graph tiêu biểu gần đây đều giả định đã có sẵn mô hình 3D (mesh/point cloud) hoặc chuỗi ảnh RGB-D đã biết camera pose và intrinsics:

| Phương pháp | Đầu vào bắt buộc | Cần mesh/point cloud 3D có sẵn? | Cần depth + camera pose/intrinsics? | Cơ chế biểu diễn & truy vấn |
|---|---|---|---|---|
| **ConceptGraphs** (ICRA 2024) | Chuỗi ảnh RGB-D đã hiệu chỉnh kèm pose | Không (gộp từ depth + pose) | **Có** | SAM + CLIP + VLM caption từng nút, LLM suy luận cạnh trên 3D scene graph |
| **LLM-Grounder** (ICRA 2024) | 3D scene / open-vocab 3D features (LERF/OpenScene) từ ảnh đã có pose | **Có** | **Có** | LLM Agent phân rã câu hỏi, gọi công cụ visual grounding và kiểm tra hình học 3D |
| **ZSVG3D** (CVPR 2024) | Point cloud 3D + 3D detector (Mask3D/GT) + ảnh chiếu theo pose | **Có** | **Có** | LLM Visual Programming sinh chuỗi hàm hình học 3D |
| **VLM-Grounder** (CoRL 2024) | Chuỗi ảnh RGB-D đã hiệu chỉnh kèm pose (ScanNet) | Không (tìm trên 2D rồi chiếu lên 3D) | **Có** | VLM Agent chọn ảnh + Grounded-SAM + chiếu đa góc nhìn ra bbox 3D |
| **Transcrib3D** (IROS 2024) | Point cloud 3D + 3D detector (Mask3D/GT) | **Có** | Không trực tiếp (đã nằm trong scan 3D) | Chuyển danh sách vật thể 3D sang văn bản, LLM sinh mã giải biểu thức quy chiếu |
| **SceneTIQ** | **Chỉ cần ảnh RGB chưa hiệu chỉnh** | **Không** (tự dựng bằng DA3 + GeoCalib, đám mây điểm 1,5 cm) | **Không** (tự ước lượng bằng DA3) | SAM2 + MaskClustering; SigLIP2 + Caption VLM theo Aspect; Query Parser ép schema + cổng nhãn + chấm điểm thuộc tính và quan hệ không gian 3D |

Điểm khác biệt chính của SceneTIQ là chạy **end-to-end từ ảnh chụp thường không hiệu chỉnh** (run `photos`), đồng thời giữ kiến trúc tách lớp để đánh giá từng tầng trên dữ liệu 3D chuẩn (`gt`, `gt-mesh`, `gt-instances`) khi đối chiếu với các phương pháp trên.

### 1.4 Phân loại công nghệ

#### (A) Công nghệ có sẵn, dùng nguyên

| Công nghệ | Model / phiên bản | Dùng để làm gì trong SceneTIQ |
|---|---|---|
| **Depth Anything 3 (DA3)** | `DA3NESTED-GIANT-LARGE-1.1` | Từ N ảnh chưa hiệu chỉnh, dự đoán đồng thời depth map metric, độ tin cậy, intrinsics và pose camera của mọi ảnh trong **một lần chạy** |
| **GeoCalib** | cvg/GeoCalib | Ước lượng hướng trọng lực trong hệ toạ độ camera của từng ảnh |
| **Open3D** | 0.20 | RANSAC tìm mặt phẳng khi căn trọng lực |
| **SAM2** | `sam2.1-hiera-large`, Automatic Mask Generator | Sinh mask 2D không phân lớp cho mọi vật trong từng ảnh |
| **SigLIP2** | `siglip2-giant-opt-patch16-384` | Nhúng ảnh crop của Instance và nhúng văn bản Query vào cùng không gian |
| **Qwen3-VL** | `Qwen3-VL-8B-Instruct` | (1) Sinh Caption cho từng Instance; (2) phân tích Query; (3) chọn và xác nhận nhãn; (4) xếp hạng lại ứng viên |
| **Qwen3-Embedding** | `Qwen3-Embedding-0.6B` | Nhúng Caption và Query (truy hồi văn bản bất đối xứng) |
| **xgrammar** | 0.2.8 | Constrained decoding: ép đầu ra của Qwen3-VL đúng một JSON Schema |
| **Hugging Face Transformers, PyTorch** | | Chạy các model trên |
| **FastAPI, Uvicorn, Pydantic, SQLite, loguru** | | Web API, lưu trữ, log |
| **React, Three.js, react-three-fiber, drei, Vite, Bun** | | Giao diện và render đám mây điểm |
| **Cloudflare Tunnel** | | Đưa backend trên GPU runtime ra Internet |

#### (B) Thuật toán đã công bố, được tích hợp và cài đặt lại

| Thành phần | Nguồn gốc | Phần cài đặt trong SceneTIQ |
|---|---|---|
| **MaskClustering** (gộp mask 2D đa góc nhìn thành Instance 3D, CVPR 2024) | Ý tưởng và thuật toán từ bài báo | **Cài đặt lại bằng numpy/scipy** trực tiếp trên đám mây điểm: ma trận thưa điểm × mask, đồ thị đồng thuận giữa các mask, gộp bằng union-find, gán điểm bằng bỏ phiếu; ngưỡng chứa và đồng thuận là 0,3 cho mask SAM2 tự động (mục 4.2) |

#### (C) Phần tự thiết kế và phát triển

1. **Fusing — depth point cloud** và **Aligning — GeoCalib + RANSAC**: dựng đám mây điểm voxel từ depth và căn trọng lực bằng hai nguồn tín hiệu (mục 3.2, 3.3).
2. **Độ tin cậy Instance** từ mask SAM2 (mục 4.3).
3. **Embedding đa góc nhìn**: lập kế hoạch View theo độ hiển thị có kiểm tra che khuất, splat mask, crop đa tỉ lệ (mục 5.1).
4. **Captioning có cấu trúc theo Aspect**: visual prompting + schema-forced generation + nhúng theo Aspect (mục 5.2).
5. **Query Parser**: chuyển câu tự nhiên thành `ParsedQuery` có kiểu với 21 Relation và loại vật (`categories`) của từng đối tượng (mục 6.2).
6. **Cổng nhãn** quyết định Instance nào liên quan, và **Hybrid Ranking** hai kênh ảnh + Caption (mục 6.3, 6.4).
7. **Thuộc tính tính từ dữ liệu 3D**: màu trong CIELAB, kích thước và hình dạng từ hộp bao (mục 6.5).
8. **Spatial Reasoning**: hàm điểm cho 21 Relation (gồm trái/phải/trước/sau theo camera người xem) và bộ giải ràng buộc vét cạn (mục 6.6).
9. **Xếp hạng lại bằng Qwen3-VL** trên ảnh crop có khung đánh dấu (mục 6.7).
10. **Bộ đánh giá trên ScanNet++ và ScanNet (ScanRefer / Nr3D)**: chạy tách lớp, AP phân đoạn Instance, độ chính xác Query theo nhóm, và chế độ replay chạy lại phần xếp hạng trên CPU (mục 9).

### 1.5 Ký hiệu dùng chung

| Ký hiệu | Ý nghĩa |
|---|---|
| $\mathcal{P}=\{\mathbf{p}_j\}_{j=1}^{N}$ | Đám mây điểm dựng từ depth (voxel 1,5 cm), $\mathbf{p}_j\in\mathbb{R}^3$ |
| $\ell_j\in\{-1,0,1,\dots\}$ | Instance id của điểm $j$ ($-1$: không thuộc Instance nào) |
| $\mathcal{P}_i=\{\mathbf{p}_j:\ell_j=i\}$ | Tập điểm của Instance $i$ |
| $V_k=(I_k, D_k, K_k, T_k)$ | View $k$: ảnh, depth map, intrinsics, pose $T_k=[R_k\mid\mathbf{t}_k]$ (camera→world) |
| $\hat{\mathbf{x}}=\mathbf{x}/\lVert\mathbf{x}\rVert_2$ | Chuẩn hoá L2 |
| $\mathcal{A}=\{\text{identity},\text{appearance},\text{material},\text{use}\}$ | Tập Aspect, theo đúng thứ tự enum `Aspect` |
| $\mathbf{u}=(0,-1,0)$ | Hướng lên sau Stage Aligning (quy ước camera: trục Y hướng xuống) |

---

## 2. Kiến trúc tổng thể

### 2.1 Hệ thống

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
    MP[ModelPipeline: Reconstruction → Perception → Grounding]
    QE[Query Engine: grounding.query]
    ST[(SQLite + artifact files)]
    RM[Model thường trú: SigLIP2, Qwen3-VL, Qwen3-Embedding]
  end
  P -- "upload từng View" --> API
  API --> JR --> MP --> ST
  Q --> API --> QE
  QE --> RM
  MP --> RM
  ST -- "points.ply, instance_ids.bin, instances" --> V
  QE -- "matches + score + anchors" --> V
```

- **Backend:** Python 3.13, FastAPI, chạy trên máy có GPU (một Jupyter GPU runtime, khởi động bằng `notebooks/gpu_server.ipynb`). Mọi route yêu cầu token (`SCENETIQ_TOKEN`).
- **Frontend:** React 19 + TypeScript + Vite + Three.js (react-three-fiber), chạy trên trình duyệt.
- **Kết nối:** frontend gọi backend qua Cloudflare named tunnel, nên hostname giữ nguyên khi runtime khởi động lại. Cloudflare từ chối request body lớn, vì vậy một Capture được upload mỗi request một ảnh.
- **JobRunner** (`application/jobs/job_runner.py`): mỗi lúc chỉ một job; job chạy `ModelPipeline.run` ở thread nền, ghi Stage và ghi chú vào SQLite, hỗ trợ huỷ (mục 7.2).
- **Lưu trữ** (`infrastructure/storage/`): SQLite cho Scene, job và sự kiện; mỗi Scene một thư mục artifact (mục 7.3).

### 2.2 Vòng đời một Scene (từ upload đến truy vấn)

> Sơ đồ: [Vòng đời Scene, phần a — tải ảnh và xây dựng Reconstruction](../assets/diagrams/06-sequence-tao-canh.drawio)

> Sơ đồ: [Vòng đời Scene, phần b — nạp Reconstruction và trả lời Query](../assets/diagrams/07-sequence-truy-van.drawio)

Phần a: trình duyệt resize ảnh, mở một Capture, upload từng View, tạo Scene; JobRunner chạy pipeline và lưu Reconstruction. Phần b: viewer tải đám mây điểm, instance id và danh sách Instance; mỗi Query được gửi kèm camera đang xem và kết quả được tô lên mô hình.

### 2.3 Cấu trúc mã nguồn backend

| Thư mục / tệp | Vai trò |
|---|---|
| `domain/` | Mô hình miền thuần (Scene, Capture, View, Camera, Instance, Caption, Aspect, Stage, ParsedQuery, Relation, Viewer…), không phụ thuộc framework nào |
| `application/reconstruction/` | **Reconstruction Layer:** đám mây điểm từ depth (`point_cloud_fusion.py`), căn trọng lực (`gravity_alignment.py`) → `SceneGeometry` |
| `application/perception/` | **Perception Layer:** MaskClustering (`mask_clustering.py`), độ tin cậy Instance (`instance_confidence.py`) → `InstanceMap` |
| `application/grounding/` | **Grounding Layer:** chọn View (`view_planning.py`), embedding (`instance_embedding.py`), Caption (`captioning.py`), ảnh crop đánh dấu (`instance_crops.py`) → `GroundedScene`; `application/grounding/query/` là Query Engine (parser, cổng nhãn, xếp hạng, thuộc tính, Relation, reranker, `QueryAnswerer`) |
| `application/jobs/` | `ModelPipeline` nối ba tầng và dựng `Reconstruction` để lưu; `JobRunner` chạy nó ở thread nền, báo tiến độ, huỷ |
| `application/use_cases/` | Mỗi hành động của API một lớp: tải Capture, tạo hoặc xoá Scene, huỷ job, trả lời Query |
| `infrastructure/models/` | Wrapper các model (DA3, GeoCalib, SAM2, SigLIP2, Qwen3-VL, Qwen3-Embedding) và Open3D, `ResidentModel` và giải phóng bộ nhớ GPU |
| `infrastructure/storage/` | SQLite (Scene, job, sự kiện) + định dạng artifact trên đĩa |
| `presentation/api/` | Route FastAPI + schema Pydantic |
| `src/scenetiq_eval/` | Chỉ số đánh giá và đầu vào ground truth cho từng tầng (numpy/scipy thuần) |
| `bootstrap.py` | `build_models`: nơi duy nhất tạo model thật; nối các kho lưu trữ và use case |
| `main.py` | `create_app`, `build_app` |

### 2.4 Ba tầng và các contract giữa chúng

| Tầng | Package | Nhận | Trả về (contract) | Stage |
|---|---|---|---|---|
| Reconstruction | `scenetiq.application.reconstruction` | Các View (ảnh) | `SceneGeometry`: điểm, màu, tam giác, `ViewData` (ảnh, depth, camera), khoảng cách điểm, cờ trọng lực | Reconstructing, Fusing, Aligning |
| Perception | `scenetiq.application.perception` | `SceneGeometry` + đường dẫn ảnh gốc | `InstanceMap`: Instance id cho mỗi điểm, độ tin cậy cho mỗi Instance | Masking, Merging |
| Grounding | `scenetiq.application.grounding` | `SceneGeometry` + `InstanceMap` + ảnh gốc | `GroundedScene`: instance id đã lọc, các Instance đã mô tả, ảnh crop đánh dấu; `grounding.query` trả lời Query trên chúng | Embedding, Captioning |

Contract nội bộ của Reconstruction: `ViewData` (ảnh đã xử lý, depth đã lọc, camera) là đầu ra của Reconstructing; `FusedGeometry` (đỉnh, màu, tam giác) là đầu ra của Fusing và đầu vào của Aligning.

Luồng contract: **`SceneGeometry` → `InstanceMap` → `GroundedScene`**. `ModelPipeline.run(capture, reporter)` gọi lần lượt ba tầng rồi dựng `Reconstruction` (điểm, màu, instance id, camera, Instance, crop) để lưu; nó không chứa logic của Stage nào.

**Nguyên tắc phụ thuộc.** `domain` không import gì khác trong dự án, `application` chỉ import `domain`, còn `infrastructure` (model, lưu trữ) hiện thực các Protocol mà `application` khai báo; các quy tắc import được kiểm thử trong `tests/architecture/`. Mỗi tầng chỉ import từ `scenetiq.domain`, các lỗi dùng chung và chính nó, không bao giờ từ tầng khác. Một hàm hai tầng cùng cần nằm ở `domain` (ví dụ `project_visible` ở `domain.camera`). Nhờ vậy khi đánh giá, đầu vào của một tầng có thể thay bằng ground truth (mục 9), và sai số của tầng trước không lẫn vào điểm của tầng sau.

**Các Protocol.** Hai tầng đầu là Protocol (giao diện kiểu cấu trúc) để có thể thay thế:

| Protocol | Cài đặt |
|---|---|
| `ReconstructionMethod.run(views, reporter) -> SceneGeometry` | `ReconstructionLayer` (DA3, depth point cloud 1,5 cm, căn trọng lực); `TruthReconstruction` (đánh giá: mesh ScanNet++) |
| `PerceptionMethod.run(scene, image_paths, reporter) -> InstanceMap` | `PerceptionLayer` (SAM2, `cluster_masks`); `TruthPerception` (đánh giá: Instance ScanNet++) |

`GroundingLayer` là một lớp cụ thể duy nhất, không thay thế: đây là đóng góp chính và là tầng mà phần đánh giá tập trung. Bên trong mỗi tầng, model được truy cập qua Protocol do nơi dùng khai báo: `Reconstructor`, `UpEstimator`, `Masker`, `ImageEncoder`, `Captioner`, `DocumentEncoder`, `ImageTextEncoder`, `CaptionQueryEncoder`, `QueryParser`, `LabelMatcher`, `Reranker`, `SchemaGenerator`. Chỉ `bootstrap.build_models` tạo model thật, nên toàn bộ logic thuật toán được unit test bằng fake mà không cần GPU.

**Design pattern.** Cấu trúc dựa trên bốn pattern:

| Pattern | Cách dùng trong SceneTIQ |
|---|---|
| Adapter | `infrastructure/models/`: mỗi model hoặc thư viện (DA3, GeoCalib, Open3D, SAM2, SigLIP2, Qwen3-VL, Qwen3-Embedding) được bọc sau một Protocol do nơi dùng khai báo |
| Strategy | `ReconstructionMethod` và `PerceptionMethod` có bản thật và bản ground truth; `RELATION_SCORES` gán mỗi Relation với hàm chấm điểm của nó |
| Repository | `SceneRepository`, `JobRepository`, `CaptureRepository` và `ReconstructionRepository` (`application/repositories.py`) giấu SQLite và file khỏi các use case |
| Factory | `bootstrap.build_models` tạo model thật; `create_layer_methods` (`scenetiq_eval/layer_factory.py`) tạo cặp tầng cho mỗi run đánh giá |

### 2.5 Bảy Stage của ModelPipeline

> Sơ đồ: [Pipeline 3 tầng và luồng dữ liệu giữa các giai đoạn](../assets/diagrams/01-pipeline-3-tang.drawio)

```
RECONSTRUCTING → FUSING → ALIGNING → MASKING → MERGING → EMBEDDING → CAPTIONING
```

| Stage | Tầng | Đầu vào | Đầu ra |
|---|---|---|---|
| ① Reconstructing — DA3 | Reconstruction | N ảnh | `ViewData`: depth đã lọc (N,H,W), ảnh đã xử lý, Camera (pose + intrinsics) |
| ② Fusing — depth point cloud | Reconstruction | depth + camera + ảnh | `FusedGeometry`: vị trí và màu của các điểm |
| ③ Aligning — GeoCalib + RANSAC | Reconstruction | điểm + camera + ảnh | `SceneGeometry`: điểm và camera đã xoay theo trọng lực, cờ `gravity_aligned` |
| ④ Masking — SAM2 | Perception | ảnh gốc + `ViewData` | các mask 2D ở độ phân giải depth + predicted IoU cho từng ảnh |
| ⑤ Merging — MaskClustering | Perception | điểm, camera, depth, mask | `InstanceMap`: instance id của mỗi điểm + độ tin cậy |
| ⑥ Embedding — multi-view SigLIP2 | Grounding | điểm, instance id, ảnh gốc | kế hoạch View + embedding SigLIP2 cho mỗi Instance |
| ⑦ Captioning — Qwen3-VL | Grounding | kế hoạch View, ảnh gốc | Caption + embedding theo Aspect; dựng Instance và ảnh crop đánh dấu |

**Bất biến về điểm.** Từ sau Stage ② số điểm $N$ và thứ tự điểm cố định tới cuối pipeline, không bị lọc hay sắp lại. Mọi mảng theo điểm (màu, instance id) dùng cùng chỉ số $j$, nên `points.ply` và `instance_ids.bin` ghép với nhau theo vị trí.

**Tiến độ và huỷ.** Mỗi tầng gọi `reporter.stage(...)` khi bắt đầu một Stage; các vòng lặp dài (Masking theo ảnh, Captioning theo Instance) gọi một hàm checkpoint lấy từ `reporter.progress(total)`. Việc huỷ là hợp tác: pipeline chỉ dừng ở `stage()` hoặc checkpoint. Thứ tự và tên các `Stage` là một phần của API (sự kiện của job).

### 2.6 Quản lý bộ nhớ GPU

Hai loại model:

- **Model tạm** (DA3, GeoCalib, SAM2): được nạp khi Stage của chúng bắt đầu và được giải phóng trong khối `finally` (kể cả khi lỗi) bằng `free_gpu_memory` (`gc.collect` + `torch.cuda.empty_cache`). Đầu ra của mỗi Stage chỉ chứa dữ liệu CPU.
- **Model thường trú** (SigLIP2, Qwen3-Embedding, Qwen3-VL; khoảng 20,9 GB khi đã nạp): được tạo một lần trong `bootstrap.build_models`, dùng chung giữa Pipeline và API Query; trọng số được nạp ở lần dùng đầu tiên.

**Lock.** Mỗi model thường trú nằm sau một `ResidentModel` có `threading.Lock`. Mọi lần dùng đi qua `ResidentModel.use()`, giữ lock trong suốt một lần gọi (một lần encode hay một lần generate), vì Query (thread của API) và job (thread nền) có thể gọi cùng một model. Lock không re-entrant.

**Parking.** `ResidentModelPool.parked()` chuyển các model thường trú đã nạp sang CPU trong suốt Reconstruction và Perception rồi đưa về GPU sau đó, kể cả khi lỗi. Lý do: DA3 xử lý mọi View trong một lượt; với 80 View và các model thường trú vẫn trên GPU, đỉnh bộ nhớ lên tới 37,3 GB, quá sát mức 40 GB của GPU A100 để DA3 chạy ổn định. Parking giữ lock của từng model, nên một Query đến trong lúc đó sẽ chờ đến khi Perception xong.

**Qwen3-VL qua OpenRouter (tuỳ chọn).** Với `vlm_backend = "openrouter"`, `OpenRouterGenerator` gọi cùng model `Qwen3-VL-8B-Instruct` qua API của OpenRouter thay cho bản chạy trên GPU; các model khác vẫn chạy trên GPU. Ảnh crop và câu Query khi đó được gửi ra ngoài, với yêu cầu nhà cung cấp không lưu dữ liệu (`zdr`, `data_collection: deny`). Lỗi của dịch vụ trả về mã 503. Mặc định là `local`, và mọi số liệu trong báo cáo này đo bằng bản `local`.

---

## 3. Reconstruction Layer

> Sơ đồ: [Tầng Tái tạo — tái tạo và hợp nhất đám mây điểm 3D](../assets/diagrams/14-reconstructing-fusing.drawio)

`ReconstructionLayer.run(views, reporter)` (`application/reconstruction/reconstruction_layer.py`) chạy ba Stage và trả về `SceneGeometry`. Tầng nhận ảnh chưa hiệu chỉnh và trả về đám mây điểm có màu, camera của mọi View (đã căn trọng lực) và depth đã lọc của từng View, là dữ liệu mà hai tầng sau dùng để chiếu điểm vào ảnh.

### 3.1 Reconstructing — DA3 *(A)*

**Mục đích.** Từ N ảnh chưa hiệu chỉnh, ước lượng depth metric, intrinsics và pose của mọi ảnh trong một hệ toạ độ chung.

**Đầu vào.** Danh sách `View` (đường dẫn ảnh đã upload).

**Các bước (`DA3Reconstructor.reconstruct`, `infrastructure/models/da3_reconstructor.py`):**

1. **Suy luận một lượt.** DA3 nhận toàn bộ ảnh trong **một lần chạy** với `process_res=504` (cạnh dài tối đa 504 px, `process_res_method="upper_bound_resize"`), `ref_view_strategy="saddle_balanced"`, `use_ray_pose=False`. Kết quả: depth metric $D_k$, confidence $C_k$, ảnh đã xử lý, extrinsics (world→camera) và intrinsics $K_k$ cho mỗi View.
2. **Giải phóng model.** Model DA3 được bỏ và `free_gpu_memory` được gọi trong `finally`, trước mọi xử lý tiếp theo.
3. **Đổi pose sang camera→world** (`w2c_to_c2w`): với extrinsics $[R\mid\mathbf{t}]$,
   $$R_{c2w}=R^{\top},\qquad \mathbf{t}_{c2w}=-R^{\top}\mathbf{t}.$$
4. **Lọc độ sâu** (`_confident_depth`). Ngưỡng tin cậy là **phân vị 30% của confidence trên toàn bộ ảnh của Capture** (một ngưỡng chung):
   $$c_{\min}=\operatorname{percentile}_{30}\bigl(\{C_k(v,u)\}_{k,u,v}\bigr)$$
   Một pixel được giữ khi depth hữu hạn, $0<D_k(v,u)\le 12$ m và $C_k(v,u)\ge c_{\min}$; pixel còn lại có depth $=0$ (không biết). Việc này loại nhiễu ở vùng phản chiếu, cửa sổ, mép vật trước khi dựng đám mây điểm; mọi kiểm tra hiển thị ở các Stage sau đều bỏ qua pixel có depth $0$.

**Đầu ra.** `ViewData(images, depth, cameras)`: ảnh đã xử lý (N,H,W,3), depth đã lọc (N,H,W), và `Camera(cam_to_world, intrinsics, width, height)` cho mỗi View.

**Tham số.** Độ phân giải xử lý 504; phân vị confidence 30%; depth tối đa 12 m.

### 3.2 Fusing — depth point cloud *(C)*

**Mục đích.** Gộp depth của mọi View thành một đám mây điểm có màu, mật độ đều, làm tập điểm cố định của Reconstruction.

**Đầu vào.** `ViewData` và kích thước voxel `VOXEL_SIZE = 0.015` (1,5 cm).

**Các bước (`depth_point_cloud`, `application/reconstruction/point_cloud_fusion.py`):**

1. **Chiếu ngược** mỗi pixel $(u,v)$ có depth hợp lệ $Z=D_k(v,u)$ (`_view_pixels`):
   $$X=\frac{(u-c_x)\,Z}{f_x},\qquad Y=\frac{(v-c_y)\,Z}{f_y},\qquad \mathbf{p}^{\text{world}}=R_{c2w}\,[X,Y,Z]^{\top}+\mathbf{t}_{c2w}$$
   Màu của điểm là màu pixel trong ảnh đã xử lý.
2. **Khoá voxel** (`_voxel_keys`): ô $\lfloor\mathbf{p}/s\rfloor$ (với $s=1{,}5$ cm) được cộng offset $2^{20}$ rồi mã hoá ba trục vào một số nguyên 63 bit (21 bit mỗi trục).
3. **Gộp theo voxel** (`_reduce`): `np.unique` trên khoá + `np.bincount` có trọng số cho tổng vị trí, tổng màu và số pixel của mỗi voxel. Mỗi View được gộp riêng trước; khi tổng số dòng tạm vượt 4 triệu, các phần đã gộp được gộp tiếp (`_merge`) để giới hạn bộ nhớ.
4. **Lấy trung bình:** mỗi voxel cho một điểm có vị trí và màu là trung bình (có trọng số theo số pixel) của mọi pixel rơi vào nó:
   $$\mathbf{p}_v=\frac{\sum_{q\in v}\mathbf{p}_q}{|v|},\qquad \mathbf{c}_v=\operatorname{round}\Bigl(\frac{\sum_{q\in v}\mathbf{c}_q}{|v|}\Bigr)$$

**Đầu ra.** `FusedGeometry` với các điểm (float32), màu (uint8) và tập tam giác rỗng. Một cảnh 80 View cho khoảng 1,16 triệu điểm (cảnh ScanNet++ `0d2ee665be`). Khoảng cách điểm `point_spacing` của `SceneGeometry` bằng kích thước voxel; Grounding dùng giá trị này để tính bán kính splat (mục 5.1).

**Tham số.** Voxel 1,5 cm; ngưỡng gộp tạm 4 triệu dòng.

### 3.3 Aligning — GeoCalib + RANSAC *(C, dùng GeoCalib và Open3D)*

**Mục đích.** DA3 trả về hệ toạ độ tuỳ ý (gắn với một camera tham chiếu). Các Relation "above, below, on, under, tallest, lowest" và thuộc tính chiều cao cần biết đâu là "lên". Stage này xoay cả cảnh sao cho hướng lên trùng trục $\mathbf{u}=(0,-1,0)$ (`CONVENTIONAL_UP`).

**Đầu vào.** `FusedGeometry`, `ViewData` và một `UpEstimator` (`GeoCalibUpEstimator`).

**Các bước (`align_scene` → `gravity_align`, `application/reconstruction/gravity_alignment.py`):**

1. **Chọn View** (`evenly_spaced_views`): tối đa 12 View cách đều nhau trong Capture.
2. **Ước lượng "lên" từng ảnh:** GeoCalib nhận ảnh và **prior tiêu cự** lấy từ intrinsics của DA3, $f=(f_x+f_y)/2$, trả vector trọng lực `gravity.vec3d` trong hệ camera (vector này hướng lên). Model GeoCalib được giải phóng trong `finally`.
3. **Đưa về hệ thế giới:** $\mathbf{g}_i = R_{c2w,i}\,\mathbf{g}^{\text{cam}}_i$.
4. **Tìm đồng thuận** (`find_up_consensus`): chuẩn hoá các vector; với mỗi vector đếm số vector lệch không quá 10° ($\hat{\mathbf{g}}_i\cdot\hat{\mathbf{g}}_k\ge\cos 10^\circ$); vector có nhiều "hàng xóm" nhất là tâm. Nếu tỉ lệ đồng thuận $\le 50\%$ thì **không xoay**, đặt `gravity_aligned=False` và ghi chú cho người dùng rằng above, below, on, under, tallest và lowest có thể sai. Ngược lại, hướng đồng thuận $\mathbf{g}^*$ là trung bình chuẩn hoá của các vector trong cụm.
5. **Tìm mặt phẳng** (`Open3DPlaneFinder.find`): lấy mẫu tối đa 200 000 điểm (seed cố định); chạy RANSAC của Open3D (`segment_plane`, ngưỡng 3 cm, 3 điểm mỗi mẫu, 1000 vòng) tối đa 5 lần, mỗi lần bóc ra một mặt phẳng và loại các inlier của nó; dừng sớm khi số điểm còn lại ít hơn 5% tổng.
6. **Chọn mặt phẳng** (`select_plane`): trong các mặt chứa $\ge 5\%$ số điểm và có pháp tuyến lệch $\le 10^\circ$ so với $\mathbf{g}^*$ (theo $|\cos|$), chọn mặt **lớn nhất** (thường là sàn) và lật pháp tuyến cùng chiều với $\mathbf{g}^*$. Hướng lên cuối cùng là pháp tuyến này; nếu không có mặt nào thoả thì dùng $\mathbf{g}^*$.
7. **Phép xoay** (`rotation_between`): ma trận xoay đưa hướng lên $\mathbf{a}$ về $\mathbf{b}=\mathbf{u}$ theo công thức Rodrigues
   $$R = I + [\mathbf{v}]_\times + \frac{[\mathbf{v}]_\times^2}{1+\cos\theta},\qquad \mathbf{v}=\hat{\mathbf{a}}\times\hat{\mathbf{b}},\ \cos\theta=\hat{\mathbf{a}}\cdot\hat{\mathbf{b}}$$
   Trường hợp ngược chiều ($\cos\theta<-1+10^{-9}$) dùng phép xoay 180° quanh một trục vuông góc: $R=2\,\mathbf{n}\mathbf{n}^{\top}-I$.
8. **Áp dụng** (`apply_rotation`): xoay mọi điểm và nhân $R$ vào mọi `cam_to_world`, để camera vẫn khớp với điểm cho các Stage sau.

Đây là kết hợp **hai nguồn tín hiệu**: tín hiệu ngữ nghĩa từ ảnh (GeoCalib, bền nhưng nhiễu) dùng để biết hướng gần đúng và chọn đúng mặt phẳng, và tín hiệu hình học (mặt sàn từ RANSAC, chính xác) dùng để lấy hướng cuối cùng. Một nguồn hình học khác (ví dụ mesh ScanNet++ khi đánh giá) cũng đi qua `align_scene` hoặc được xoay về cùng quy ước, nên mọi `SceneGeometry` đều có hướng lên là $-Y$.

**Đầu ra.** `SceneGeometry(points, colors, triangles, views, point_spacing, gravity_aligned)`.

**Tham số.** 12 View; góc đồng thuận 10°; tỉ lệ đồng thuận $>50\%$; RANSAC 3 cm / 1000 vòng / tối đa 5 mặt / mặt tối thiểu 5% / góc tối đa 10°; tối đa 200 000 điểm.

---

## 4. Perception Layer

> Sơ đồ: [Tầng Nhận thức — phân đoạn 2D và gom cụm thực thể 3D](../assets/diagrams/12-tang-perception.drawio)

`PerceptionLayer.run(scene, image_paths, reporter)` (`application/perception/perception_layer.py`) chạy hai Stage và trả về `InstanceMap`. Tầng nhận đám mây điểm, camera và depth của `SceneGeometry` cùng ảnh gốc, và gán mỗi điểm cho một Instance (hoặc $-1$).

### 4.1 Masking — SAM2 *(A)* + chọn mask *(C)*

**Mục đích.** Sinh mask 2D không phân lớp cho mọi vật trong từng ảnh, ở cùng độ phân giải với depth để bước gộp chiếu điểm qua depth.

**Đầu vào.** Ảnh gốc độ phân giải đầy đủ và `ViewData` (để biết độ phân giải depth).

**Các bước (`SAM2Masker.masks_for`, `infrastructure/models/sam2_masker.py`):**

1. **Chuẩn bị ảnh:** mở **ảnh gốc** và thu về cạnh dài tối đa 1024 px (`mask_input_size`), không dùng ảnh 504 px của DA3, để giữ các vật nhỏ.
2. **SAM2 Automatic Mask Generator** (`sam2.1-hiera-large`): lưới 48×48 điểm prompt, `pred_iou_thresh=0.8`, `stability_score_thresh=0.9`, chạy dưới `torch.autocast(bfloat16)`. Mỗi ảnh gọi một checkpoint để hỗ trợ huỷ.
3. **Thu nhỏ mask về độ phân giải depth** (`downsample_masks`): resize bằng box filter; một pixel thuộc mask khi ít nhất một nửa diện tích của nó nằm trong mask.
4. **Chọn mask** (`select_masks`): bỏ mask có diện tích nhỏ hơn 0,1% ảnh, sắp theo predicted IoU giảm dần (sắp ổn định), giữ tối đa **255 mask mỗi ảnh** (`MAX_MASKS_PER_VIEW`).
5. Model SAM2 được giải phóng trong `finally`.

**Tuỳ chọn số View được mask.** `PerceptionLayer(mask_views=n)` chỉ mask $n$ View, chọn tham lam bằng `view_selection.covering_views`: lấy mẫu 50 000 điểm, mỗi bước chọn View thấy nhiều điểm nhất trong số các điểm chưa được hai View đã chọn nhìn thấy; các View còn lại không có mask. Cấu hình mặc định mask mọi View.

**Đầu ra.** Danh sách `ViewMasks(masks, scores)`, mỗi View một tập mask nhị phân (uint8, độ phân giải depth) và predicted IoU tương ứng.

**Tham số.** Cạnh dài 1024 px; lưới 48²; pred IoU 0,8; stability 0,9; diện tích tối thiểu 0,1%; tối đa 255 mask/ảnh.

### 4.2 Merging — MaskClustering *(B, theo bài báo MaskClustering, CVPR 2024)*

**Mục đích.** Gộp các mask 2D ở nhiều View thành Instance 3D. Ý tưởng: hai mask ở hai View khác nhau thuộc cùng một vật nếu **các View cùng nhìn thấy cả hai đều đồng thuận** rằng chúng là một vật. Bước gộp làm việc trực tiếp trên các điểm của đám mây điểm.

**Đầu vào.** Điểm, `ViewData` (camera + depth), `ViewMasks` của mọi View và `ClusterSettings`.

**Phép chiếu dùng chung** (`project_visible`, `domain/camera.py`): điểm được đổi sang hệ camera, chiếu bằng intrinsics, làm tròn về pixel; điểm **nhìn thấy** khi nằm trước camera ($Z>10^{-6}$), trong ảnh, depth tại pixel $>0$ và $|Z-D_k(v,u)|\le 0{,}05\,D_k(v,u)$ (sai số tương đối 5%). Công thức đầy đủ ở mục 5.1, bước 1.

**Các bước (`cluster_masks`, `application/perception/mask_clustering.py`):**

1. **Ma trận điểm × mask** (`_membership`): với mỗi View $k$, chiếu mọi điểm; điểm nhìn thấy nằm trong mask nào thì thuộc mask đó. Ghép các View thành một ma trận thưa $M\in\{0,1\}^{N\times|\text{mask}|}$, kèm vector "điểm được View $k$ nhìn thấy".
2. **Mask được View $k$ "thấy":** mask $m$ có ít nhất 20 điểm, và số điểm của $m$ được View $k$ nhìn thấy $\ge 30\%$ số điểm của $m$ (và $>0$).
3. **Mask được View $k$ "chứa":** trong View $k$, một mask $m'$ của View $k$ chứa ít nhất 30% số điểm của $m$ mà View $k$ nhìn thấy. Hai mask cùng được một mask của View $k$ chứa thì View $k$ **ủng hộ** việc gộp chúng.
4. **Tỉ lệ đồng thuận** của một cặp mask ở hai View khác nhau:
   $$\text{rate}(m_1,m_2)=\frac{\#\{k:\ k\text{ ủng hộ }(m_1,m_2)\}}{\#\{k:\ k\text{ thấy cả } m_1 \text{ và } m_2\}}$$
   Giữ cặp có ít nhất 2 View quan sát và $\text{rate}\ge 0{,}3$ (`_consensus_edges`).
5. **Gộp** (`_cluster_masks`): duyệt các cặp theo tỉ lệ đồng thuận giảm dần, gộp bằng union-find; không gộp hai cụm đã có mask từ cùng một View (mỗi cụm giữ bitmask các View của nó). Bỏ cụm có ít hơn 2 mask.
6. **Gán điểm bằng bỏ phiếu:** mỗi điểm nhận một phiếu cho mỗi cụm có mask chứa nó ở một View (mỗi View tối đa một phiếu cho mỗi cụm); điểm thuộc cụm nhiều phiếu nhất nếu có ít nhất 1 phiếu (`min_votes=1`), ngược lại là $-1$.
7. **Đánh số Instance** (`labels_to_instance_ids`): bỏ Instance có ít hơn 50 điểm; đánh số Instance theo kích thước giảm dần.
8. **Độ tin cậy** cho mỗi Instance (`instance_confidence`, mục 4.3).

Các ngưỡng chứa và đồng thuận là 0,3 thay vì 0,8 và 0,9 của bài báo gốc, vì mask SAM2 tự động thường chia một vật thành nhiều mảnh, và các mảnh của cùng một vật hiếm khi đạt các ngưỡng gốc; ngưỡng 0,3 cho phép các mảnh này gộp lại thành một Instance.

**Đầu ra.** `InstanceMap(instance_ids, confidences)`. Sau Merging, `free_gpu_memory` được gọi.

**Tham số (`ClusterSettings`).** Sai số hiển thị 5%; tỉ lệ thấy 0,3; tỉ lệ chứa 0,3; đồng thuận 0,3; View quan sát tối thiểu 2; điểm tối thiểu mỗi mask 20; mask tối thiểu mỗi cụm 2; phiếu tối thiểu 1; điểm tối thiểu mỗi Instance 50.

### 4.3 Độ tin cậy Instance *(C)*

**Mục đích.** Cho mỗi Instance một điểm tin cậy trong $[0,1]$, dùng làm điểm xếp hạng khi tính AP.

**Các bước (`instance_confidence`, `application/perception/instance_confidence.py`).** Ở mỗi View có mask và nhìn thấy ít nhất 20 điểm của Instance $i$, với mỗi mask $m$ có predicted IoU $q_m$:
$$\text{coverage}_{i,m}=\frac{|\text{điểm thấy của } i \text{ nằm trong } m|}{|\text{điểm thấy của } i|},\qquad \text{purity}_{i,m}=\frac{|\text{điểm thấy của } i \text{ nằm trong } m|}{|\text{điểm thấy nằm trong } m|}$$
$$s_{i,k}=\max_m\ \text{coverage}_{i,m}\cdot\text{purity}_{i,m}\cdot q_m,\qquad \text{conf}_i=\frac{1}{|\mathcal{K}_i|}\sum_{k\in\mathcal{K}_i}s_{i,k}$$
với $\mathcal{K}_i$ là các View thoả điều kiện; View không có mask bị bỏ qua.

**Đầu ra.** `Instance.confidence`, lưu trong `instances.json` (tệp không có trường này được đọc là 1,0).

---

## 5. Grounding Layer

> Sơ đồ: [Tổng quan kiến trúc 3 tầng (Tái tạo, Nhận thức, Định vị)](../assets/diagrams/13-mo-ta-3-tang-kien-truc.drawio)

`GroundingLayer.run(scene, instance_map, image_paths, reporter)` (`application/grounding/grounding_layer.py`) chạy hai Stage và trả về `GroundedScene(instance_ids, instances, crops)`. Tầng mô tả mỗi Instance theo hai kênh độc lập để Query tìm được: một vector ảnh trong không gian SigLIP2 và một Caption có cấu trúc được nhúng theo Aspect. Tầng dùng `SceneGeometry.point_spacing` cho bán kính splat, nên chạy được trên cả đám mây điểm từ depth lẫn mesh ground truth.

### 5.1 Embedding — multi-view SigLIP2 *(C)*

**Mục đích.** Mỗi Instance 3D có **một vector** $\mathbf{e}_i$ trong không gian chung ảnh–văn bản của SigLIP2, để một câu văn bản bất kỳ so được với nó bằng tích vô hướng. SigLIP2 chỉ hiểu ảnh 2D, nên phải chọn những góc nhìn tốt nhất của vật, cắt đúng vùng ảnh chứa vật và gộp các vector lại.

| Thách thức | Giải pháp |
|---|---|
| Vật bị che khuất ở nhiều View | Kiểm tra độ sâu khi chiếu điểm (z-test) |
| Đám mây điểm thưa, chiếu xuống thành các chấm rời rạc | Splat mỗi điểm thành hình vuông có bán kính theo độ sâu |
| Vật nhỏ cần ngữ cảnh, nhưng ngữ cảnh làm lẫn sang vật bên cạnh | Kết hợp crop có ngữ cảnh và crop chỉ có vật, trọng số 0,5 / 0,5 |

**Đầu vào.** Điểm, instance id, `ViewData`, ảnh gốc, `point_spacing`.

> Sơ đồ: [Nhúng thực thể, phần a — kiểm tra hiển thị Z-test và lập lịch góc nhìn](../assets/diagrams/16-view-planning-ztest.drawio)

> Sơ đồ: [Nhúng thực thể, phần b — chiếu splat, cắt ảnh, SigLIP 2 và hợp nhất có trọng số](../assets/diagrams/17-splat-siglip2-embedding.drawio)

**Bước 1 — Chiếu điểm và kiểm tra hiển thị** (`visible_pixels` / `project_visible`). Đổi điểm của Instance sang hệ camera của View $k$ (world→camera $=T_k^{-1}$):

$$
\begin{bmatrix} X \\ Y \\ Z \end{bmatrix} = R_k^{\top}\left(\mathbf{p}_j - \mathbf{t}_k\right),
\qquad
u = \operatorname{round}\!\left(f_x\frac{X}{Z} + c_x\right),\quad
v = \operatorname{round}\!\left(f_y\frac{Y}{Z} + c_y\right)
$$

Điểm $j$ được coi là **nhìn thấy** trong View $k$ khi và chỉ khi:

$$
Z > 10^{-6}\;\wedge\; 0\le u< W\;\wedge\; 0\le v< H\;\wedge\; D_k(v,u)>0\;\wedge\;\bigl|Z - D_k(v,u)\bigr| \le \rho\, D_k(v,u),\qquad \rho = 0.05
$$

Điều kiện cuối là **z-test**: nếu ở pixel đó camera thấy một bề mặt gần hơn đáng kể (vật khác che), độ sâu không khớp và điểm bị loại. Sai số tương đối 5% thích nghi với khoảng cách: vật ở xa được phép sai lệch tuyệt đối lớn hơn, đúng với tính chất sai số của depth ước lượng. Điều kiện $D_k>0$ loại các pixel đã bị bỏ khi lọc confidence ở Stage ①.

**Bước 2 — Chọn View** (`select_views`, trong `plan_views`). Gọi $n_{ik}$ là số điểm của Instance $i$ nhìn thấy trong View $k$:

$$
\mathcal{V}_i = \operatorname{top\text{-}5}_k\; n_{ik}\quad\text{với điều kiện } n_{ik}\ge 30
$$

(sắp xếp ổn định, hoà thì theo thứ tự View). Số điểm nhìn thấy là đại diện đơn giản cho "View này thấy vật rõ và đầy đủ": vừa phản ánh vật không bị che, vừa phản ánh vật chiếm diện tích lớn trong khung hình. Kế hoạch View (`ViewPlans`) được **dùng lại** cho Captioning và cho ảnh crop đánh dấu, nên cả hai kênh mô tả cùng nhìn một tập View nhất quán.

**Bước 3 — Splat và dựng mask** (`splat_radius`, `instance_mask`). Hai điểm kề nhau cách nhau khoảng $s$ = `point_spacing` (1,5 cm với đám mây điểm). Ở độ sâu $Z$, khoảng cách đó chiếu xuống ảnh dài $s f / Z$ pixel. Mỗi điểm được vẽ thành hình vuông bán kính bằng nửa khoảng cách này, để các hình vuông kề nhau phủ kín bề mặt:

$$
r_j = \operatorname{clip}\!\left(\left\lceil \frac{s\, f_x}{2 Z_j} \right\rceil,\; 1,\; 12\right)
$$

Mask $M_{ik}$ là hợp của các hình vuông $[u_j-r_j,\,u_j+r_j]\times[v_j-r_j,\,v_j+r_j]$. Thay vì tô từng hình vuông (chi phí $O(\sum_j r_j^2)$), mã dùng **kỹ thuật hiệu 2D / summed-area table**:

$$
C(t_j,l_j)\mathrel{+}=1,\quad C(t_j,r'_j)\mathrel{-}=1,\quad C(b_j,l_j)\mathrel{-}=1,\quad C(b_j,r'_j)\mathrel{+}=1
$$

$$
M(v,u) = \Bigl[\textstyle\sum_{v'\le v}\sum_{u'\le u} C(v',u') > 0\Bigr]
$$

trong đó $l_j=u_j-r_j$, $r'_j=u_j+r_j+1$, $t_j=v_j-r_j$, $b_j=v_j+r_j+1$ (đã kẹp vào biên ảnh). Tổng tiền tố hai chiều tại mỗi pixel bằng số hình vuông phủ pixel đó, nên chi phí chỉ còn $O(|\mathcal{P}_i| + HW)$.

**Bước 4 — Crop đa tỉ lệ trên ảnh gốc** (`photo_pixels`, `crop_box`). DA3 làm việc ở độ phân giải nhỏ (cạnh dài 504), còn crop được cắt từ **ảnh gốc độ phân giải đầy đủ** để SigLIP2 thấy chi tiết. Toạ độ được scale theo $s_x = W_{\text{gốc}}/W$, $s_y = H_{\text{gốc}}/H$; mask được resize bilinear lên kích thước ảnh gốc. Mỗi ảnh gốc chỉ được mở một lần cho mọi Instance dùng nó (duyệt theo View, không theo Instance).

Hộp bao của các pixel hiển thị $[u_{\min},u_{\max}+1)\times[v_{\min},v_{\max}+1)$, rộng $w$, cao $h$, được nới với hệ số $\alpha$:

$$
g_u = \max\!\left(\alpha w,\; \tfrac{16-w}{2}\right),\qquad g_v = \max\!\left(\alpha h,\; \tfrac{16-h}{2}\right)
$$

$$
\text{box} = \bigl[\lfloor u_{\min}-g_u\rfloor,\ \lceil u_{\max}+1+g_u\rceil\bigr]\times\bigl[\lfloor v_{\min}-g_v\rfloor,\ \lceil v_{\max}+1+g_v\rceil\bigr]\ \cap\ \text{ảnh}
$$

(số hạng thứ hai bảo đảm crop rộng tối thiểu 16 pixel). Với mỗi View $k\in\mathcal{V}_i$ sinh ra **3 crop**:

| Crop | $\alpha$ | Nội dung | Vai trò |
|---|---|---|---|
| $x^{(1)}_{ik}$ | 0,1 | Ảnh gốc | Vật + một chút xung quanh |
| $x^{(2)}_{ik}$ | 0,4 | Ảnh gốc | Ngữ cảnh rộng (giúp nhận ra vật nhỏ như cốc, điều khiển) |
| $x^{(m)}_{ik}$ | 0,1 | Pixel ngoài $M_{ik}$ tô xám $(127,127,127)$ (`MASK_FILL`) | Chỉ có vật, không lẫn vật bên cạnh |

**Bước 5 — Mã hoá và gộp** (`embed_instances`). Tất cả crop của mọi Instance được SigLIP2 mã hoá theo batch 64; mỗi vector đã chuẩn hoá L2: $\phi(x)=\widehat{\text{SigLIP2}_{\text{img}}(x)}$.

$$
\mathbf{e}^{\text{ctx}}_i = \widehat{\frac{1}{|\mathcal{C}_i|}\sum_{x\in\mathcal{C}_i}\phi(x)},\qquad
\mathcal{C}_i=\{x^{(1)}_{ik},x^{(2)}_{ik}: k\in\mathcal{V}_i\}
$$

$$
\mathbf{e}^{\text{mask}}_i = \widehat{\frac{1}{|\mathcal{V}_i|}\sum_{k\in\mathcal{V}_i}\phi\bigl(x^{(m)}_{ik}\bigr)}
$$

$$
\boxed{\;\mathbf{e}_i = \widehat{\lambda\,\mathbf{e}^{\text{mask}}_i + (1-\lambda)\,\mathbf{e}^{\text{ctx}}_i},\qquad \lambda = 0.5\;}
$$

Trung bình trên nhiều View là một dạng **multi-view pooling**: giảm ảnh hưởng của một View xấu (bị nhoè, góc lạ) và cho vector mang thông tin từ nhiều phía của vật. Mỗi Instance được biểu diễn bởi tối đa $5\times 3=15$ crop.

**Bước 6 — Loại Instance không nhìn thấy.** Instance có $\mathcal{V}_i=\varnothing$ không có embedding và bị loại: mọi điểm của nó đổi về $\ell_j=-1$ (quy tắc này áp dụng cả cho Instance ground truth khi đánh giá). Stage ghi chú số Instance tìm được và số bị loại.

**Độ phức tạp.** Lập kế hoạch: $O(N_{\text{inst}}\cdot N_{\text{view}}\cdot |\mathcal{P}_i|)$ phép chiếu (vector hoá bằng numpy). Mã hoá: tối đa $15\,N_{\text{inst}}$ ảnh qua SigLIP2.

**Đầu ra.** Kế hoạch View cho mỗi Instance; `dict[instance_id → embedding]`; instance id đã lọc.

**Tham số.** 5 View/Instance; tối thiểu 30 điểm nhìn thấy; sai số hiển thị 5%; nới crop 10% và 40%; trọng số crop có mask 0,5; bán kính splat tối đa 12 px; batch SigLIP2 64.

### 5.2 Captioning — Qwen3-VL structured captions per Aspect *(C, dùng Qwen3-VL + xgrammar + Qwen3-Embedding)*

**Mục đích.** Embedding ảnh mạnh về hình thức nhưng yếu với những câu hỏi về **công dụng** ("chỗ để ngồi"), **chất liệu** ("đồ bằng gỗ") hay **tên gọi khác** ("couch" và "sofa"). Kênh thứ hai biến mỗi Instance thành **văn bản có cấu trúc**: VLM viết riêng từng khía cạnh của vật, mỗi khía cạnh được nhúng thành một vector riêng. Khi truy vấn, Query chỉ được so với đúng khía cạnh mà nó hỏi tới. Tên và các tên gọi khác trong Caption còn là nhãn rời rạc mà cổng nhãn dùng (mục 6.3).

**Đầu vào.** Kế hoạch View của các Instance còn lại sau Embedding, ảnh gốc, camera.

> Sơ đồ: [Tạo mô tả, phần a — gợi ý trực quan trên các góc nhìn tốt nhất](../assets/diagrams/18-visual-prompting-captioning.drawio)

> Sơ đồ: [Tạo mô tả, phần b — giải mã ràng buộc XGrammar và nhúng theo khía cạnh](../assets/diagrams/19-xgrammar-constrained-decoding.drawio)

**Bước 1 — Visual prompting** (`boxed_crop`, trong `caption_instances`). VLM cần biết **chính xác vật nào** đang được hỏi, trong khi vẫn thấy đủ ngữ cảnh để gọi đúng tên. Mỗi Instance dùng 3 View đầu tiên của kế hoạch (theo thứ hạng độ hiển thị), và ba kỹ thuật được kết hợp:

1. **Crop rộng** ($\alpha=0{,}6$, tối thiểu 16 px): giữ ngữ cảnh (một cái "hộp" trên bàn làm việc khác một cái "hộp" trong bếp).
2. **Làm tối nền:** với mask mềm $\tilde M\in[0,1]$ (mask splat đã resize bilinear),
   $$I'(\mathbf{x}) = \tilde M(\mathbf{x})\, I(\mathbf{x}) + \bigl(1-\tilde M(\mathbf{x})\bigr)\,\operatorname{round}\bigl(\beta\, I(\mathbf{x})\bigr),\qquad \beta = 0.35$$
   Vật giữ nguyên độ sáng, mọi thứ khác tối đi nhưng vẫn nhìn thấy được.
3. **Khung đỏ** $(255,0,0)$ quanh bbox chặt ($\alpha=0$) của các pixel hiển thị, độ dày $\max\bigl(2,\operatorname{round}(\max(w,h)/150)\bigr)$ pixel với $w,h$ là kích thước crop.

Trước khi đưa vào Qwen3-VL, mỗi ảnh được thu nhỏ sao cho $w\cdot h\le 448^2$, giữ tỉ lệ (`fit_pixels`), để giới hạn số token hình ảnh.

**Bước 2 — Prompt** (`CAPTION_PROMPT`). Prompt giải thích quy ước hình ảnh và đưa ra các quy tắc:
- Các ảnh là cùng một vật từ nhiều góc nhìn; vật là phần **sáng** bên trong khung đỏ; phần tối là vật khác, kể cả khi nằm trong khung.
- Nếu phần sáng là một **bề mặt** (sàn, tường, trần) thì vật chính là bề mặt đó, không phải thứ đặt hay treo trên nó. Quy tắc này xử lý trường hợp VLM mô tả cái bàn khi được hỏi về sàn nhà bên dưới.
- Chỉ mô tả vật, không mô tả xung quanh; mỗi Aspect là một câu tiếng Anh tối đa 25 từ, hoặc chuỗi rỗng nếu ảnh không cho thấy khía cạnh đó.

**Bước 3 — Schema đầu ra** (`CAPTION_SCHEMA`):

```json
{
  "name": "1–40 ký tự, bắt buộc không rỗng",
  "synonyms": ["tối đa 3 tên khác, mỗi tên ≤ 40 ký tự"],
  "identity":   "vật là gì, người ta còn gọi nó là gì (≤ 200 ký tự)",
  "appearance": "màu, hình dạng, kích thước (≤ 200 ký tự)",
  "material":   "chất liệu, các bộ phận nhìn thấy (≤ 200 ký tự)",
  "use":        "dùng để làm gì (≤ 200 ký tự)"
}
```

Mọi khoá đều bắt buộc, không có khoá thừa (`additionalProperties: false`). Một Aspect được để chuỗi rỗng nếu ảnh không cho thấy khía cạnh đó, ví dụ không nhìn ra chất liệu; cách này tốt hơn ép VLM bịa thông tin. Bốn **Aspect** (identity, appearance, material, use) là trục chính của hệ thống: Query sau này cũng được gán Aspect để so khớp đúng khía cạnh.

**Bước 4 — Schema-forced generation (constrained decoding).** Ở mỗi bước sinh token $t$, Qwen3-VL cho ra logits $\mathbf{z}_t\in\mathbb{R}^{|\mathcal{V}|}$. xgrammar duy trì trạng thái của một automaton đẩy xuống (pushdown automaton) biên dịch từ JSON Schema, và tính tập token hợp lệ $\mathcal{V}_t^{\text{ok}}$ (những token mà sau khi nối vào vẫn còn là tiền tố của một JSON đúng schema):

$$
\tilde z_{t,v} = \begin{cases} z_{t,v} & v\in \mathcal{V}_t^{\text{ok}} \\ -\infty & \text{ngược lại}\end{cases},
\qquad
y_t = \arg\max_v \tilde z_{t,v}\quad(\text{greedy})
$$

Hệ quả: **đầu ra luôn đúng cú pháp và đúng cấu trúc** (đủ khoá, đúng kiểu, độ dài trong giới hạn), không cần sinh lại hay sửa JSON bằng regex. Các chi tiết kỹ thuật (`infrastructure/models/qwen3_vl.py`), dùng chung cho Captioning, Query Parser, bộ khớp nhãn và bộ xếp hạng lại:

- Grammar được biên dịch **một lần** và cache theo nội dung schema; `LogitsProcessor` của xgrammar giữ trạng thái nên được tạo mới cho mỗi lần generate.
- Kích thước vocabulary $|\mathcal{V}|$ lấy theo **lớp output** của model, không theo tokenizer (Qwen đệm thêm hàng vào ma trận embedding).
- `any_whitespace=False`: nếu cho phép khoảng trắng tuỳ ý giữa các token JSON, model có thể sinh khoảng trắng mãi mà vẫn hợp lệ, và không ngân sách token nào đủ để JSON đóng lại.
- Chuỗi có `minLength`/`maxLength` không dùng thêm `pattern`, vì xgrammar 0.2.8 khi đó bỏ qua giới hạn độ dài.
- Greedy decoding (`do_sample=False`) cho kết quả **tái lập được**.

**Bước 5 — Ngân sách token suy ra từ schema** (`CAPTION_MAX_NEW_TOKENS`), không chọn tay:

$$
T_{\max} = \underbrace{|\text{JSON khung rỗng}|}_{99} + \underbrace{12}_{\text{token/ký tự, xấu nhất}}\times\bigl(\underbrace{40\times(1+3)}_{\text{name + synonyms}} + \underbrace{200\times 4}_{\text{4 Aspect}}\bigr) = 99 + 12\times 960 = 11\,619
$$

Hệ số 12 token/ký tự là trường hợp xấu nhất: một ký tự ngoài BMP bị escape thành cặp surrogate `\uXXXX\uXXXX`. Với ngân sách này, một reply đúng schema luôn có đủ chỗ để đóng ngoặc. Trong thực tế reply ngắn hơn nhiều và dừng ngay khi JSON đóng. Khi schema thay đổi, ngân sách được tính lại từ chính các giới hạn của schema.

**Bước 6 — Sinh theo lô** (`caption_batches`, `Qwen3VL.generate_many`). Các Instance được caption theo lô 32 (`CAPTION_BATCH_SIZE`). Prompt được đệm bên trái để token cuối của mọi hàng thẳng cột; mỗi hàng có một grammar matcher riêng nên mỗi reply vẫn đúng schema. Nếu một lô hết bộ nhớ GPU, lô được chia đôi và chạy lại, và kích thước nhỏ hơn được giữ cho schema đó trong suốt process; một mục đơn lẻ không vừa thì báo lỗi. Một `LogitsProcessor` đo thời điểm bước sinh đầu tiên để tách thời gian prefill khỏi thời gian sinh; `GenerationStats` (số reply, số lô, token prompt, token sinh, thời gian prefill, tổng thời gian) được ghi vào ghi chú của Stage. Mỗi Instance gọi một checkpoint để hỗ trợ huỷ.

**Bước 7 — Kiểm tra lần hai** (`parse_caption`). Dù decoding đã có ràng buộc, reply vẫn được kiểm tra lại (phòng trường hợp bị cắt ở `max_new_tokens`): cắt từ `{` đầu tiên đến `}` cuối cùng, parse JSON, `name` phải khác rỗng, `synonyms` lấy tối đa 3 phần tử, mọi chuỗi được `strip`. Nếu `identity` rỗng thì sinh tự động từ tên:

> name = "sofa", synonyms = ["couch", "settee"] → *"A sofa, also called a couch or settee."*

Nhờ vậy mọi Instance **luôn có ít nhất một Aspect** để nhúng. Mọi Instance **bắt buộc** có Caption với ít nhất một embedding (`Instance`, `build_instances` và tầng lưu trữ đều từ chối Instance thiếu Caption): reply không dùng được là lỗi và làm job thất bại thay vì lặng lẽ bỏ qua Instance, vì một Instance không có Caption sẽ không bao giờ qua được cổng nhãn.

**Bước 8 — Nhúng theo Aspect** (`embed_descriptions`). Với mỗi Instance $i$ và mỗi Aspect $a$ có mô tả không rỗng $d_{i,a}$:

$$
\mathbf{c}_{i,a} = \widehat{\mathbf{h}_{\text{last}}\bigl(\text{Qwen3Emb}(d_{i,a})\bigr)}
$$

(last-token pooling, tokenizer padding bên trái, tối đa 256 token, batch 32). Văn bản tài liệu được nhúng **không có instruction**; Query được nhúng **có instruction** (mục 6.4). Đây là thiết kế truy hồi bất đối xứng mà Qwen3-Embedding được huấn luyện. Mỗi Instance có tối đa 4 vector Caption.

**Vì sao tách theo Aspect thay vì một câu mô tả dài?**

| Một caption dài | Caption theo Aspect |
|---|---|
| Vector bị "pha loãng" bởi mọi thông tin | Mỗi vector tập trung vào một khía cạnh |
| Query "đồ bằng gỗ" bị nhiễu bởi phần màu sắc, công dụng | So khớp riêng với `material` |
| Không giải thích được vì sao khớp | Trả về **Aspect thắng** (`caption_aspect`) cho giao diện |
| Đầu ra tự do, khó kiểm soát | Schema bảo đảm cấu trúc, độ dài và tên gọi khác |

**Tham số.** 3 View/Instance; nới crop 60%; độ sáng nền 35%; khung đỏ dày $\max(2, \max(w,h)/150)$; tối đa $448^2$ pixel mỗi ảnh; lô 32; ngân sách 11 619 token; Qwen3-Embedding tối đa 256 token.

### 5.3 Dựng Instance và ảnh crop đánh dấu

Sau Captioning, `GroundingLayer` hoàn tất `GroundedScene`:

- **Dựng Instance** (`build_instances`, `domain/instance.py`): với mỗi Instance còn lại, tính centroid (trung bình điểm), bbox (min/max theo trục) trong hệ đã căn trọng lực, số điểm, độ tin cậy từ `InstanceMap`, và **màu trung vị** của các điểm (`median_color`, theo từng kênh RGB), kèm embedding SigLIP2, Caption và `dict[Aspect → embedding]`.
- **Ảnh crop đánh dấu** (`marked_crops`, `application/grounding/instance_crops.py`): với View tốt nhất của mỗi Instance, cắt crop nới 40% (tối thiểu 32 px), vẽ khung đỏ quanh bbox nới 5% của vật, thu nhỏ để cạnh dài $\le 448$ px và nén JPEG chất lượng 90. Các crop này được lưu ở `crops/<id>.jpg` và dùng cho bước xếp hạng lại (mục 6.7).

**Đầu ra của Grounding Layer.** `GroundedScene(instance_ids, instances, crops)`; `ModelPipeline` ghép thêm điểm, màu và camera thành `Reconstruction` để lưu.

---

## 6. Query

Query Engine nằm ở `application/grounding/query/` và dùng các model thường trú: Qwen3-VL (parser, bộ khớp nhãn, bộ xếp hạng lại), SigLIP2 (văn bản → kênh ảnh) và Qwen3-Embedding (văn bản → kênh Caption). Toàn bộ tính toán hình học chạy trên dữ liệu đã lưu của Scene (`instances.json`, embedding, camera).

### 6.1 Luồng trả lời một Query (`QueryAnswerer.answer`)

> Sơ đồ: [Luồng xử lý truy vấn (`QueryAnswerer.answer`) — nhánh không gian và dự phòng](../assets/diagrams/04-luong-truy-van.drawio)

**Đầu vào.** Câu Query, các Instance của Scene, camera người xem `viewer` (tuỳ chọn), danh sách camera chụp `viewers` (đọc từ `cameras.npz` bằng `load_viewers`), hàm đọc ảnh crop.

**Các bước (`application/grounding/query/query_answerer.py`):**

1. **Parse** Query bằng `VLMQueryParser.parse` (mục 6.2). Nếu parser báo `QueryParseError` (reply không dùng được), Query được trả lời như một Plain Query với toàn bộ câu và cờ `parse_failed=true`; lỗi model hay CUDA vẫn làm request thất bại.
2. **Relation cần camera.** Nếu không có `viewer` và Scene không lưu camera nào, các ràng buộc cần camera (left_of, right_of, in_front_of, behind, leftmost, rightmost, middle) bị bỏ và được ghi vào `unsupported` (ví dụ "left of (no viewer camera)").
3. **Spatial Query.** Nếu còn ràng buộc: mỗi object được qua cổng nhãn và xếp hạng theo phrase của nó (không cắt theo tỉ lệ điểm), rồi `rank_by_relations` giải các ràng buộc (mục 6.6).
4. **Plain Query.** Nếu không có ràng buộc, hoặc Spatial Query trả về `None` (một Anchor không có ứng viên, hoặc điểm tốt nhất bằng 0): xếp hạng một phrase duy nhất (`_plain_object`): toàn bộ câu nếu parse lỗi, hoặc nếu câu có nhiều object nhưng không nêu quan hệ; ngược lại là phrase của target. `relations_applied=false` khi không áp dụng được quan hệ.
5. **Xếp hạng lại** bằng Qwen3-VL khi cần (mục 6.7).
6. Trả về `Answer` (mục 6.8).

Mỗi tổ hợp (phrase, phrase của object, Aspect, categories, có cắt hay không) chỉ được xếp hạng một lần, và mỗi tập `categories` chỉ qua cổng nhãn một lần trong một Query. **Định tuyến luôn dựa trên Query đã parse, không bao giờ dựa trên từ khoá.**

### 6.2 Query Parser *(C)*

**Mục đích.** Chuyển câu tự nhiên (tiếng Việt hoặc tiếng Anh) thành một cấu trúc có kiểu mà bộ xếp hạng và bộ giải quan hệ dùng được.

**Biểu diễn có kiểu (`ParsedQuery`, `domain/query.py`):**

- `objects`: tối đa 4 đối tượng, id `a..d`. Mỗi đối tượng có `phrase` (cụm danh từ **tiếng Anh**, tối đa 120 ký tự, chỉ chứa thuộc tính của riêng nó, không chứa quan hệ hay đối tượng khác), `aspects` (các Aspect mà phrase nói tới, ít nhất một) và `categories` (tối đa 3 tên loại vật tiếng Anh số ít, mỗi tên ≤ 40 ký tự, tên thường gặp đứng đầu, ví dụ `["table", "desk"]` cho "bàn"; để trống khi câu không nêu loại vật, như "something to sit on").
- `target`: id của đối tượng người dùng muốn tìm; các đối tượng khác chỉ giúp định vị nó.
- `constraints`: tối đa 4 ràng buộc `(relation, subject, anchors, ordinal)`. `ordinal` (1–9, mặc định 1) là vị trí thứ $n$ cho các Relation chọn một vật trong nhóm (`Relation.takes_ordinal`: largest, smallest, tallest, lowest, leftmost, rightmost, nearest_to, farthest_from), ví dụ "cái ghế thứ hai từ bên phải", "cái hộp lớn thứ hai".
- `unsupported`: tối đa 4 phần câu (mỗi phần ≤ 80 ký tự) không biểu diễn được (phủ định, đếm, tên phòng…), trích nguyên văn để báo cho người dùng thay vì ép sai.

**Từ vựng 21 Relation** (enum `Relation`):

| Nhóm | Relation | Số Anchor |
|---|---|---|
| Phương đứng | above, below, on, under | 1 |
| Khoảng cách | near, far_from | 1 |
| Ba ngôi | between | 2 |
| So sánh trong tập ứng viên | nearest_to, farthest_from | 1 |
| Cực trị | largest, smallest, tallest, lowest | 0 |
| Theo góc nhìn người xem | left_of, right_of, in_front_of, behind | 1 |
| Thứ tự theo góc nhìn | leftmost, rightmost, middle | 0 |
| Chứa | inside | 1 |

**Cách hoạt động (`application/grounding/query/query_parser.py`):**

- **Prompt** (`parse_prompt`) mô tả nghĩa của từng Relation và Aspect, số Anchor của mỗi Relation, cách chọn on/under/inside, và quy tắc cho `unsupported`. Câu Query được đặt ở dòng cuối dưới dạng **chuỗi JSON** và được ghi rõ là dữ liệu để phân tích, không phải lệnh (chống prompt injection).
- **9 ví dụ mẫu** tiếng Anh và tiếng Việt, gồm một câu mô tả kiểu ScanRefer, một câu có thứ tự ("the second chair from the right" → `rightmost` với `ordinal=2`), một câu không có loại vật và một câu có phần `unsupported`. Một unit test đọc lại các ví dụ để chắc chúng vẫn là reply hợp lệ.
- **Đa ngôn ngữ:** Query tiếng Việt được chuyển thành phrase tiếng Anh, là ngôn ngữ của Caption và của SigLIP2.
- **Schema-forced generation** như Captioning (mục 5.2, bước 4) với `PARSE_SCHEMA`: enum cho id, relation và aspect; số Anchor tối đa 2; ordinal là số nguyên 1–9; tối đa 1024 token mới.

Ví dụ đầu ra cho "cái đèn gần sofa":

```json
{
  "objects": [
    {"id": "a", "phrase": "lamp", "aspects": ["identity"], "categories": ["lamp"]},
    {"id": "b", "phrase": "sofa", "aspects": ["identity"], "categories": ["sofa"]}
  ],
  "target": "a",
  "constraints": [{"relation": "near", "subject": "a", "anchors": ["b"], "ordinal": 1}],
  "unsupported": []
}
```

**Đọc và kiểm tra reply** (`read_parsed_query`):

1. Cắt từ `{` đầu tiên đến `}` cuối cùng và parse JSON; reply không có JSON đầy đủ (ví dụ bị cắt) gây `QueryParseError`.
2. Đọc các object; `categories` được viết thường và bỏ trùng; giữ object đầu tiên khi một id lặp lại; câu không có object nào gây `QueryParseError`.
3. Target không phải id của một object thì lấy object đầu tiên.
4. **Bỏ riêng ràng buộc vi phạm** (`_usable`) thay vì bỏ cả câu: nêu id lạ, sai số Anchor theo Relation, dùng subject làm Anchor của chính nó, hoặc lặp Anchor. `ordinal` của Relation không nhận thứ tự được đặt về 1.
5. **Kiểm tra ngữ nghĩa cuối** (`ParsedQuery.__post_init__`): có ít nhất một object, tối đa 4 object và 4 ràng buộc, id không trùng, target là một object, đúng số Anchor, không tự làm Anchor, Anchor không lặp.
6. **Làm sạch `unsupported`** (`clean_unsupported`): bỏ phần trùng cả câu Query, trùng phrase của một object, chỉ gồm từ của một Relation đã được biểu diễn (ví dụ "next to" khi đã có `near`), hoặc chỉ gồm từ dẫn nhập ("this is a", "there is").

**Cache và theo lô.** Kết quả parse được cache LRU 256 câu trong bộ nhớ theo nguyên văn câu. `parse_many` điền cache theo lô 32 câu qua `generate_many` (phần đánh giá parse trước mọi Query của một Scene rồi mới trả lời).

### 6.3 Cổng nhãn (`gate_instances`) *(C)*

**Mục đích.** Quyết định Instance nào **liên quan** tới một object của Query, trước khi xét điểm. Đo trên dữ liệu thật, khoảng điểm ảnh và điểm Caption thô của vật đúng, vật sai loại và vật không có trong cảnh chồng lấn nhau, nên không ngưỡng cố định nào trên điểm thô tách được chúng. Tên trong Caption là tín hiệu rời rạc, ổn định hơn.

**Khớp nhãn** (`application/grounding/query/label_gate.py`). Gọi $T(\cdot)$ là dãy từ `[a-z0-9]+` sau khi viết thường và đưa về số ít (`singular`: chairs→chair, shelves→shelf, boxes→box, people→person…; giữ nguyên từ ≤ 3 ký tự và từ tận cùng "ss", "us", "is", "ics"), và $L_i=\{\text{name}_i\}\cup\text{synonyms}_i$ là nhãn của Instance $i$:

$$
\text{exact}(c,\ell) \iff \operatorname{join}T(c) = \operatorname{join}T(\ell),
\qquad
\text{fits}(c,\ell) \iff \text{exact}(c,\ell)\ \vee\ \bigl(\operatorname{last}T(c)=\operatorname{last}T(\ell)\ \wedge\ T(c)\subseteq T(\ell)\bigr)
$$

$$
\lambda_i = \begin{cases}
1 & \exists\, c\in C,\ \ell\in L_i:\ \text{exact}(c,\ell)\\
0.9 & \exists\, c\in C,\ \ell\in L_i:\ \text{fits}(c,\ell)\quad(\texttt{INEXACT\_LABEL\_FACTOR})\\
\text{bị loại} & \text{ngược lại}
\end{cases}
$$

"book shelf" khớp đúng "bookshelf" (ghép liền), "chair" khớp lỏng "office chair" (cùng danh từ chính và mọi từ của category có trong nhãn), còn "chair" không khớp "chair cushion" (danh từ chính khác).

**Bộ khớp nhãn bằng VLM** (`VLMLabelMatcher`). Chỉ khi **không Instance nào** khớp theo chữ:

1. Qwen3-VL được hỏi một lần: chọn trong danh sách tên Caption của cảnh (viết thường, bỏ trùng, sắp xếp) những tên chỉ cùng loại vật, loại cụ thể hơn của nó hoặc từ đồng nghĩa, và bỏ những vật chỉ liên quan, là bộ phận hoặc đi kèm (ví dụ "toilet paper" với "toilet"). Schema là `enum` của chính các tên này, nên model chỉ chọn được tên có thật; mỗi danh sách tên khác nhau biên dịch một grammar; ngân sách token $16 + 2\sum(\lvert\text{json(tên)}\rvert + 1)$.
2. Mỗi tên được chọn còn phải qua một câu hỏi **xác nhận yes/no** (`CONFIRM_SCHEMA`, tối đa 16 token, chạy theo lô): "một vật tên $\ell$ có phải là loại $c$ không?". Bước xác nhận cần thiết vì khi chọn một mình, Qwen3-VL có xu hướng trả về một tên không liên quan (thường là "office chair") cho những loại vật cảnh không có.
3. Instance có tên được xác nhận nhận $\lambda=0.9$; nhờ vậy "couch" vẫn tìm được Instance tên "sofa". Không còn tên nào thì cổng rỗng: vật không có trong cảnh. Kết quả được cache LRU 512 theo (category, danh sách tên); reply không dùng được thì không giữ tên nào.

**Object không có `categories`:** giữ mọi Instance trừ tường, sàn, trần (`STRUCTURAL_NAMES`); một Query gọi tên chúng (categories "wall") thì khớp bình thường qua nhãn.

Cổng áp dụng cho target lẫn Anchor. Không có ứng viên nào qua cổng nghĩa là câu trả lời rỗng (với target) hoặc bỏ quan hệ (với Anchor, mục 6.6).

### 6.4 Hybrid Ranking (`rank_instances`) *(C)*

**Đầu vào.** Phrase $p$, tập Aspect được hỏi $A_p\subseteq\mathcal{A}$, các Instance $i=1..n$ của Scene, hệ số $w_i$ của các Instance qua cổng (bằng $\lambda_i$ nhân hệ số thuộc tính ở mục 6.5), và tỉ lệ cắt (0,5 hoặc không cắt).

> Sơ đồ: [Xếp hạng lai (`rank_instances`) — chuẩn hóa z-score, cổng nhãn và điểm tương đối](../assets/diagrams/20-hybrid-ranking-label-gate.drawio)

**(1) Điểm kênh ảnh.** Văn bản ngắn được bọc template giống cách SigLIP2 được huấn luyện (`siglip_query_text`):

$$
\tau(p) = \begin{cases}\texttt{lower}(\text{"This is a photo of } p\text{."}) & 1\le |\text{từ}(p)|\le 4\\ \texttt{lower}(p) & \text{ngược lại}\end{cases}
$$

$$
\mathbf{q}^{\text{img}} = \widehat{\text{SigLIP2}_{\text{text}}(\tau(p))}\ (\text{cắt tối đa 64 token}),\qquad s^{\text{img}}_i = \mathbf{e}_i^{\top}\mathbf{q}^{\text{img}}
$$

Việc cắt 64 token được bật tường minh (`truncation=True, max_length=64`) vì `SiglipProcessor` không tự cắt.

**(2) Điểm kênh Caption, chọn Aspect tốt nhất** (`best_description`). Query được nhúng **có instruction**:

$$
\mathbf{q}^{\text{cap}} = \widehat{\mathbf{h}_{\text{last}}\bigl(\text{Qwen3Emb}(\iota \,\Vert\, p)\bigr)}
$$

với $\iota$ = `Instruct: Given a description of an object in a scene, retrieve the caption of that object\nQuery:`. Gọi $\mathcal{A}_i$ là các Aspect không rỗng của Instance $i$:

$$
\Omega_i = \begin{cases} A_p\cap\mathcal{A}_i & \text{nếu khác rỗng}\\ \mathcal{A}_i & \text{ngược lại}\end{cases},
\qquad
s^{\text{cap}}_i = \max_{a\in\Omega_i}\ \mathbf{c}_{i,a}^{\top}\mathbf{q}^{\text{cap}},
\qquad
a^*_i = \arg\max_{a\in\Omega_i}\ \mathbf{c}_{i,a}^{\top}\mathbf{q}^{\text{cap}}
$$

"ghế gỗ" (aspects = identity, material) chỉ được so với mô tả identity và material, không bị nhiễu bởi phần mô tả màu sắc hay công dụng. Aspect thắng $a^*_i$ được trả về để giải thích kết quả.

**(3) Chuẩn hoá z-score trong Scene và hợp nhất** (`standardize`). Hai model có phân phối cosine khác nhau nên không cộng trực tiếp được. Mỗi kênh được chuẩn hoá trên **mọi** Instance của Scene (độ lệch chuẩn tổng thể):

$$
z(s)_i = \frac{s_i - \mu_s}{\sigma_s},\qquad \mu_s=\frac1n\sum_i s_i,\quad \sigma_s=\sqrt{\frac1n\sum_i (s_i-\mu_s)^2}
\quad(\text{nếu } \sigma_s<10^{-12}\text{ thì } z\equiv 0)
$$

$$
\boxed{\;f_i = \tfrac12\Bigl(z(s^{\text{img}})_i + z(s^{\text{cap}})_i\Bigr)\;}
$$

Điều quan trọng không phải cosine tuyệt đối mà là **Instance này nổi bật đến mức nào so với phần còn lại của cảnh** theo từng kênh; z-score trong phạm vi cảnh đưa hai thang về cùng thang mà không cần hiệu chỉnh bằng tay. Hai kênh có trọng số bằng nhau.

**(4) Cổng nhãn** (mục 6.3) cho tập $\mathcal{K}$ các Instance được giữ cùng hệ số $w_i$.

**(5) Điểm tương đối và cắt.** Mức sàn là điểm hợp nhất thấp nhất **của cả cảnh**, mức trần là Instance tốt nhất trong $\mathcal{K}$:

$$
\text{score}_i = \frac{f_i - \min_{j} f_j}{\max_{k\in\mathcal{K}} f_k - \min_{j} f_j}\cdot w_i,\qquad i\in\mathcal{K}
\quad(\text{mẫu}\le 10^{-12}\Rightarrow \text{score}_i=w_i)
$$

Thứ tự xếp hạng: $\text{score}_i$ giảm dần, hoà thì theo $s^{\text{img}}_i$ giảm dần, rồi theo id. Plain Query có `categories` trả về **mọi** Instance qua cổng, vì cổng đã quyết định liên quan; object không có `categories` thì chỉ giữ $\{i : \text{score}_i \ge 0.5\cdot\max_k \text{score}_k\}$.

**Không có top-k**: số kết quả do mức liên quan quyết định, không do một hằng số đếm. Với 10 cái ghế, cả 10 đều được trả về.

#### Ví dụ số

Query "red chair" (categories = chair, aspects = identity, appearance; "red" là từ chỉ màu, mục 6.5), Scene có 3 Instance:

| Instance | Caption name | màu trung vị | $s^{\text{img}}$ | $s^{\text{cap}}$ | $z_{\text{img}}$ | $z_{\text{cap}}$ | $f$ | $\lambda$ | hệ số màu | score |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | chair | (190, 35, 35) đỏ | 0,18 | 0,72 | 1,373 | 1,177 | **1,275** | 1 (khớp đúng) | 1,00 | **1,00** ✓ |
| 1 | office chair | (45, 85, 190) xanh | 0,12 | 0,60 | −0,392 | 0,091 | −0,151 | 0,9 (khớp lỏng) | 0,50 | 0,18 ✓ |
| 2 | table | (190, 35, 35) đỏ | 0,10 | 0,45 | −0,981 | −1,268 | −1,124 | bị loại | — | — |

Với $\min f = -1{,}124$ và trần $1{,}275$: score của Instance 1 là $\frac{-0{,}151+1{,}124}{1{,}275+1{,}124}\times 0{,}9\times 0{,}50 = 0{,}18$. Cả hai ghế được trả về, ghế đỏ đứng đầu và có màu nóng nhất trên heatmap. Cái bàn đỏ bị cổng loại dù có màu đỏ.

### 6.5 Thuộc tính tính từ dữ liệu 3D (`attribute_scoring.py`) *(C)*

**Mục đích.** Chấm từ chỉ màu và kích thước/hình dạng trực tiếp trên dữ liệu 3D của Instance, thay vì chỉ dựa vào embedding.

**Đọc thuộc tính** (`phrase_attributes`): từ phrase tiếng Anh do parser sinh ra cho một object (một từ cũng là từ của `categories` thì không đọc, ví dụ "box" trong "box"); Query parse lỗi không đọc thuộc tính.

- **Màu:** 12 màu bảng (`PALETTE`: black, white, gray, red, orange, yellow, green, blue, purple, pink, brown, beige) và các từ đồng nghĩa (grey, silver → gray; tan, cream → beige; navy → blue; violet → purple; gold, golden → yellow).
- **Kích thước/hình dạng** (12 từ): large, big, huge, small, little, tiny (thể tích bbox); tall, short (chiều cao theo trục đứng); wide, narrow (cạnh đáy lớn nhất trên mặt XZ); long (tỉ lệ cạnh đáy lớn/nhỏ); flat (cạnh đáy lớn nhất / chiều cao).

**Điểm màu** (`color_likelihoods`): màu trung vị của Instance (`Instance.color`) và các màu bảng được đổi sang CIELAB (sRGB → tuyến tính → XYZ D65 → Lab). Khả năng của màu $c$:

$$
P(c\mid\mathbf{x}) = \frac{\exp\bigl(-d_c^2/(2\sigma^2)\bigr)}{\sum_{c'}\exp\bigl(-d_{c'}^2/(2\sigma^2)\bigr)},\qquad d_c = \lVert \text{Lab}(\mathbf{x})-\text{Lab}(c)\rVert,\ \sigma=20
$$

Với nhiều từ màu thì cộng các khả năng; điểm màu của mỗi Instance là giá trị đó chia cho giá trị lớn nhất trong các Instance qua cổng (Instance không có màu nhận 0,5 trước khi chia).

**Điểm kích thước** (`_rank_scores`): thứ hạng của độ đo trong các Instance qua cổng, chuẩn hoá về $[0,1]$ (lớn nhất là 1 với large/tall/wide/long/flat, nhỏ nhất là 1 với small/short/narrow; hoà lấy hạng trung bình; một Instance duy nhất nhận 1).

**Hệ số** (`attribute_factors`): mỗi thuộc tính nhân hệ số của Instance với $(1-\omega) + \omega\cdot\text{điểm}$, $\omega=0{,}5$ (`ATTRIBUTE_WEIGHT`):

$$
w_i = \lambda_i\cdot\prod_{\text{thuộc tính } t}\bigl(0{,}5 + 0{,}5\cdot \text{score}_t(i)\bigr)
$$

Hệ số này đi vào điểm phrase (mục 6.4, bước 5) của cả Plain Query lẫn từng object của Spatial Query. Ablation trên 588 Query ScanNet++ với Instance ground truth: nhóm thuộc tính đạt 50,5% Acc@0,25 khi có điểm thuộc tính, 27,7% khi không có.

### 6.6 Spatial Reasoning (`rank_by_relations`) *(C)*

#### 6.6.1 Hệ toạ độ và đại lượng hình học

Sau Stage Aligning, trục **lên là $-Y$** và mặt phẳng ngang là **XZ**. Mỗi Instance được tóm tắt bằng centroid $\mathbf{m}$ và bbox $[\mathbf{b}^{\min},\mathbf{b}^{\max}]$ trong hệ này. Vì lên là $-Y$: "cao hơn" nghĩa là $y$ **nhỏ hơn**, đỉnh vật là $b^{\min}_y$, đáy vật là $b^{\max}_y$.

| Đại lượng | Công thức |
|---|---|
| Kích thước cảnh (`scene_extent`) | $D = \bigl\lVert \max_i \mathbf{b}^{\max}_i - \min_i \mathbf{b}^{\min}_i\bigr\rVert$ |
| Khoảng cách hai hộp (`box_gap`) | $\operatorname{gap}(a,b) = \bigl\lVert \max\bigl(0,\ \mathbf{b}^{\min}_a-\mathbf{b}^{\max}_b,\ \mathbf{b}^{\min}_b-\mathbf{b}^{\max}_a\bigr)\bigr\rVert$ (0 nếu chạm/giao) |
| Khoảng cách hình chiếu ngang | $\operatorname{gap}_{xz}(a,b)$: như trên nhưng chỉ trên hai trục X, Z |
| Tỉ lệ chồng hình chiếu | $\operatorname{share}(a,b) = \min\Bigl(1,\ \dfrac{\operatorname{area}(\text{fp}_a\cap\text{fp}_b)}{\min(\operatorname{area}\,\text{fp}_a,\ \operatorname{area}\,\text{fp}_b)}\Bigr)$ |
| Hàm suy giảm (`falloff_score`) | $\varphi(d, L) = \begin{cases}1 & d\le 0\\ \exp\!\bigl(-d/(\gamma L)\bigr) & d>0\end{cases},\ \gamma = 0.1$ |

Mọi khoảng cách đều **tương đối với kích thước cảnh $D$**: "gần" trong một căn phòng 5 m khác với trong một hội trường 30 m, và depth của DA3 có thể sai lệch về thang đo. $\varphi$ giảm còn $e^{-1}\approx 0{,}37$ khi khoảng cách bằng 10% kích thước cảnh.

#### 6.6.2 Hàm điểm của 21 Relation (đều nằm trong $[0,1]$)

**Nhóm metric** (subject $s$, Anchor $a$):

$$
\begin{aligned}
\text{near}(s,a) &= \varphi\bigl(\operatorname{gap}(s,a),\,D\bigr)\\
\text{far\_from}(s,a) &= 1-\text{near}(s,a)\\
\text{above}(s,a) &= \mathbb{1}\bigl[m_{s,y} < m_{a,y}\bigr]\cdot\varphi\bigl(\operatorname{gap}_{xz}(s,a),\,D\bigr)\\
\text{below}(s,a) &= \text{above}(a,s)\\
\text{on}(s,a) &= \text{above}(s,a)\cdot\operatorname{share}(s,a)\cdot\varphi\bigl(\lvert b^{\max}_{s,y}-b^{\min}_{a,y}\rvert,\,D\bigr)\\
\text{under}(s,a) &= \text{on}(a,s)\\
\text{between}(s,a_1,a_2) &= \varphi\bigl(\lVert \mathbf{m}_s - \operatorname{proj}_{[\mathbf{m}_{a_1},\mathbf{m}_{a_2}]}(\mathbf{m}_s)\rVert,\ \lVert\mathbf{m}_{a_2}-\mathbf{m}_{a_1}\rVert\bigr)\\
\text{inside}(s,a) &= \frac{\operatorname{vol}(\text{box}_s\cap\text{box}_a)}{\operatorname{vol}(\text{box}_s)}
\end{aligned}
$$

Diễn giải:
- **above**: tâm subject phải cao hơn tâm Anchor; điểm giảm khi hai vật lệch nhau theo phương ngang.
- **on** = above × hình chiếu chồng lên nhau × **đáy subject sát đỉnh Anchor** ($b^{\max}_{s,y}$ là đáy subject, $b^{\min}_{a,y}$ là đỉnh Anchor). Cái cốc trên bàn có cả ba thừa số gần 1; cái đèn treo phía trên bàn có thừa số tiếp xúc nhỏ.
- **between**: chiếu tâm subject lên đoạn nối hai Anchor, $t=\operatorname{clip}\bigl(\frac{(\mathbf{m}_s-\mathbf{m}_{a_1})\cdot(\mathbf{m}_{a_2}-\mathbf{m}_{a_1})}{\lVert\mathbf{m}_{a_2}-\mathbf{m}_{a_1}\rVert^2},0,1\bigr)$; thang đo là độ dài đoạn, không phải $D$ (đoạn dài 0 cho điểm 0).
- **inside**: tỉ lệ thể tích bbox của subject nằm trong bbox của Anchor (bbox suy biến: 1 nếu nằm trọn trong, ngược lại 0).

**Nhóm so sánh** (xếp hạng trong tập ứng viên $\mathcal{S}$ của chính subject, `ordering_score`). Với độ đo $g$ và vị trí mong muốn $n$ (`ordinal`):

$$
U = \operatorname{sort}\bigl(\{g(c):c\in\mathcal{S}\}\cup\{g(s)\}\bigr),\qquad
\operatorname{rank\_score}(s) = 1 - \frac{\bigl|\operatorname{idx}_U\bigl(g(s)\bigr)-(\min(n,|U|)-1)\bigr|}{|U|-1}
$$

(giá trị trùng gộp làm một; nếu $|U|=1$ thì điểm là 1). Với $n=1$ đây là $1-\operatorname{idx}/(|U|-1)$; với $n>1$ ("thứ hai từ bên phải") điểm bằng 1 ở vị trí thứ $n$ và giảm tuyến tính ra hai phía. **middle** (`middle_score`) cho điểm 1 ở vị trí giữa và giảm tuyến tính ra hai đầu: $1-|\operatorname{idx}-c|/c$ với $c=(|U|-1)/2$.

| Relation | $g$ | Thứ tự |
|---|---|---|
| nearest_to($a$) | $\bigl(\operatorname{gap}(c,a),\ \lVert\mathbf{m}_c-\mathbf{m}_a\rVert\bigr)$, hoà gap thì xét khoảng cách tâm | tăng dần |
| farthest_from($a$) | như trên | giảm dần |
| largest / smallest | (thể tích bbox, số điểm): hoà thể tích thì xét số điểm | giảm / tăng |
| tallest | chiều cao bbox $b^{\max}_y-b^{\min}_y$ | giảm dần |
| lowest | $-b^{\max}_y$ (độ cao của đáy) | tăng dần |
| leftmost / rightmost | $\mathbf{m}_c\cdot\hat{\mathbf{r}}$ (trục phải của viewer) | tăng / giảm |
| middle | $\mathbf{m}_c\cdot\hat{\mathbf{r}}$ | vị trí giữa |

Nhóm này cho điểm theo **thứ hạng**, không theo khoảng cách tuyệt đối: "cái ghế gần cửa nhất" luôn có đúng một đáp án điểm 1, kể cả khi mọi ghế đều xa cửa.

**Nhóm theo góc nhìn người xem** (cần một `Viewer`: vị trí và hướng nhìn $\mathbf{v}$ của camera trong hệ Reconstruction). Hướng nhìn được chiếu lên mặt ngang và chuẩn hoá thành $\hat{\mathbf{f}}$; trục phải là $\hat{\mathbf{r}}=\hat{\mathbf{f}}\times\mathbf{u}$ với $\mathbf{u}=(0,-1,0)$ (`viewer_axes`). Với $\boldsymbol\delta=\mathbf{m}_s-\mathbf{m}_a$, $x=\boldsymbol\delta\cdot\hat{\mathbf{r}}$, $z=\boldsymbol\delta\cdot\hat{\mathbf{f}}$:

$$
\begin{aligned}
\text{right\_of}(s,a) &= \mathbb{1}[x>0]\cdot\frac{|x|}{|x|+|z|}\cdot\varphi\bigl(\operatorname{gap}(s,a),D\bigr), & \text{left\_of}&:\ \mathbb{1}[x<0]\ \text{thay cho}\ \mathbb{1}[x>0]\\
\text{behind}(s,a) &= \mathbb{1}[z>0]\cdot\frac{|z|}{|x|+|z|}\cdot\varphi\bigl(\operatorname{gap}(s,a),D\bigr), & \text{in\_front\_of}&:\ \mathbb{1}[z<0]\ \text{thay cho}\ \mathbb{1}[z>0]
\end{aligned}
$$

"Trước" là gần người xem hơn Anchor. Phân số $|x|/(|x|+|z|)$ thưởng cho vật nằm rõ về một phía hơn vật lệch chéo. Camera nhìn thẳng lên hoặc xuống (không có hướng ngang) hoặc thiếu camera cho điểm 0.

**Viewer mặc định** (`default_viewer`). Khi request không kèm `viewer` nhưng Scene có camera chụp, mỗi ràng buộc cần camera chọn trong các camera đã chụp cảnh camera có **trục nhìn hướng thẳng nhất** về Anchor (cosine giữa trục quang học và hướng tới tâm Anchor lớn nhất, phải dương); với Relation không có Anchor, điểm nhắm là tâm của các ứng viên của subject. Lựa chọn được nhớ theo (Anchor, Instance) trong một lần giải.

#### 6.6.3 Thuật toán và bộ giải ràng buộc

> Sơ đồ: [Bộ giải không gian (`rank_by_relations`) — tập ứng viên, duyệt tổ hợp và dự phòng](../assets/diagrams/21-spatial-solver-fallback.drawio)

**Các bước:**

1. **Xếp hạng từng object.** Mỗi object qua cổng nhãn theo `categories` của nó (kèm hệ số thuộc tính), rồi được xếp hạng bằng Hybrid Ranking theo phrase của nó, không cắt theo tỉ lệ điểm.
2. **Ứng viên target:** mọi Instance qua cổng nhãn, **không giới hạn số lượng**, để không bỏ sót target đúng quan hệ nhưng điểm phrase thấp. Riêng target không có `categories` thì chỉ giữ điểm phrase $\ge 0{,}5\times$ điểm tốt nhất (`_TARGET_PHRASE_RATIO`).
3. **Ứng viên Anchor:** top 5 theo điểm phrase, sau đó lọc theo biên (`apply_candidate_margin`): giữ nếu $s^{\text{img}}\ge \max s^{\text{img}} - 0{,}05$ **hoặc** $s^{\text{cap}}\ge \max s^{\text{cap}} - 0{,}1$ (luôn còn ít nhất ứng viên tốt nhất).
4. **Không có ứng viên.** Target không còn ứng viên → câu trả lời rỗng (giữ khả năng từ chối vật không có trong cảnh). Một Anchor không còn ứng viên (ví dụ trong cảnh không có sofa) → bỏ quan hệ (`rank_by_relations` trả về `None`), target được trả lời như Plain Query với `relations_applied=false`.
5. **Solver** (`solve`): duyệt **tích Descartes** các ứng viên của mọi object, bỏ tổ hợp dùng một Instance hai lần. Hình thức hoá: với các object $o\in O$ ($|O|\le 4$), tập ứng viên $\mathcal{S}_o$, ràng buộc $\{(\rho_c, s_c, \mathbf{a}_c)\}_{c=1}^{m}$ ($m\le4$); một **phép gán** là ánh xạ đơn ánh $\pi: O\to$ Instance với $\pi(o)\in\mathcal{S}_o$:

$$
\operatorname{Score}(\pi) = \prod_{c=1}^{m} \rho_c\bigl(\pi(s_c),\ \pi(\mathbf{a}_c)\bigr)\cdot \text{score}_{t}\bigl(\pi(t)\bigr)^{\alpha}\cdot\prod_{o\ne t}\text{score}_{o}\bigl(\pi(o)\bigr)^{\beta},\qquad \alpha=1,\ \beta=0.5
$$

$$
\operatorname{Score}^*(t) = \max_{\pi:\ \pi(\text{target})=t}\ \operatorname{Score}(\pi),
\qquad
\text{kết quả} = \Bigl\{t : \operatorname{Score}^*(t) \ge 0.5\cdot\max_{t'}\operatorname{Score}^*(t')\Bigr\}
$$

   Với mỗi Instance target giữ phép gán tốt nhất (đồng thời biết Anchor nào đã thoả, trả về để viewer tô cùng). Sắp theo điểm, hoà thì theo thứ hạng phrase của target.
6. **Suy biến an toàn:** nếu không tổ hợp nào có điểm dương (ví dụ trong cảnh có sofa nhưng không đèn nào thoả quan hệ), hệ thống trả lời như Plain Query với phrase của target và đặt `relations_applied=false` để giao diện báo cho người dùng.

**Vì sao dùng tích.** Đây là phép AND mềm: một ràng buộc bằng 0 loại cả tổ hợp, và mọi ràng buộc phải được thoả cùng lúc. Điểm phrase cũng vào tích: khi nhiều Anchor cùng thoả quan hệ, Anchor khớp tên hơn được chọn; số mũ $\beta=0{,}5$ làm ảnh hưởng của Anchor nhẹ hơn target.

**Bất đối xứng giữa target và Anchor** là quyết định thiết kế chính:
- **Target không giới hạn:** cái đèn đúng quan hệ "gần sofa" có thể có điểm phrase thấp hơn những cái đèn khác; nếu chỉ lấy top-5 theo phrase thì nó bị bỏ trước khi được chấm quan hệ.
- **Anchor có giới hạn (top 5 + biên):** Anchor chỉ là mốc. Biên 0,05 / 0,1 loại các ứng viên yếu rõ rệt (một cái gối bị nhận nhầm là "sofa").

**Độ phức tạp:** $O\bigl(|\mathcal{S}_{\text{target}}|\cdot 5^{|O|-1}\cdot m\bigr)$; với $|O|\le4$ thì tối đa $125\,|\mathcal{S}_{\text{target}}|$ tổ hợp. Duyệt vét cạn cho lời giải **tối ưu toàn cục** mà vẫn nhanh vì không gian nhỏ.

**Ablation cơ chế bỏ quan hệ khi Anchor vắng mặt.** Trên 229 mô tả ScanRefer chạy lại được, top-1 đạt 44,5% khi bỏ quan hệ và trả lời target như Plain Query, so với 37,1% khi trả lời rỗng; tỉ lệ từ chối vật vắng mặt giữ nguyên 78%.

#### Ví dụ số

"the lamp near the sofa", kích thước cảnh $D=8$ m, $\gamma D = 0{,}8$ m. Một sofa (Anchor duy nhất, khớp đúng nhãn, điểm phrase 1, nên $1^{0{,}5}=1$), hai đèn có điểm phrase 1,0 và 0,8:

| Đèn | $\operatorname{gap}(\text{đèn},\text{sofa})$ | $\text{near}=e^{-\text{gap}/0.8}$ | phrase(đèn) | Score | Ngưỡng $0{,}5\times0{,}779=0{,}389$ |
|---|---|---|---|---|---|
| A | 0,2 m | 0,779 | 1,0 | **0,779** | ✓ |
| B | 2,5 m | 0,044 | 0,8 | 0,035 | ✗ |

Chỉ đèn A được trả về, kèm Anchor là sofa để viewer tô cùng.

### 6.7 Xếp hạng lại bằng Qwen3-VL (`reranker.py`) *(C)*

**Khi nào chạy** (`wants_rerank`): khi parse lỗi, câu có nhiều hơn một object, có ràng buộc, có phần `unsupported`, hoặc phrase của target có từ chỉ màu hay kích thước; và câu trả lời có ít nhất 2 match.

**Các bước (`VLMReranker.choose`, `_rerank`):**

1. Lấy tối đa 5 match đầu (`RERANK_COUNT`) có ảnh crop đã lưu (`crops/<id>.jpg`, mục 5.3); cần ít nhất 2 crop.
2. Gửi Qwen3-VL các ảnh, mỗi ảnh có nhãn "Object n:", cùng câu Query gốc dưới dạng chuỗi JSON (được ghi rõ là dữ liệu, không phải lệnh).
3. Model trả lời bằng schema enum `{"choice": "1".."k" | "none"}` (tối đa 16 token).
4. Ứng viên được chọn lên đầu, thứ tự còn lại giữ nguyên; "none" hoặc reply không dùng được giữ nguyên thứ tự.

Bước này dùng trong ứng dụng tương tác; số liệu Grounding ở mục 9 được đo trên chuỗi xếp hạng không có bước xếp hạng lại.

### 6.8 Kết quả trả về

`QueryIn`: `text` (tối đa 500 ký tự) và `viewer` tuỳ chọn (vị trí và hướng nhìn của camera viewer 3D, trong hệ toạ độ Reconstruction); frontend luôn gửi camera hiện tại.

`QueryOut`:

| Trường | Ý nghĩa |
|---|---|
| `matches[].score` | Plain: $\text{score}_i$ ở mục 6.4 bước (5); Spatial: $\operatorname{Score}^*(t)$. Dùng làm vị trí trên thang màu heatmap |
| `image_score`, `caption_score`, `caption_aspect` | $s^{\text{img}}_i$, $s^{\text{cap}}_i$, $a^*_i$: giải thích vì sao khớp |
| `anchors` | Các Instance làm mốc trong phép gán tốt nhất (id + phrase) |
| `relations_stated` / `relations_applied` | Query có nêu quan hệ không / quan hệ có được áp dụng không |
| `unsupported` | Phần câu không biểu diễn được (phủ định, đếm…; Relation theo góc nhìn khi cảnh không có camera nào) |
| `parse_failed` | Parser thất bại, hệ thống đã dùng toàn bộ câu như một phrase |

`Answer` nội bộ có thêm cờ `reranked` (Qwen3-VL đã chọn lại ứng viên đầu), được ghi trong kết quả đánh giá.

---

## 7. Lưu trữ, API và Viewer 3D *(C)*

### 7.1 Giao thức upload Capture

1. **Phía trình duyệt** (`frontend/src/features/upload/photos.ts`, `frontend/src/api/client.ts`): đọc ảnh theo hướng EXIF (`imageOrientation: 'from-image'`), resize theo cạnh dài tối đa và nén lại thành JPEG theo tham số lấy từ `GET /options` (cạnh dài 2048 px, chất lượng 0,9), tạo thumbnail 160 px, upload bằng tối đa 8 worker song song.
2. `POST /captures {view_count}` → `capture_id` (số ảnh trong khoảng `min_views`–`max_views`, mặc định 1–2000; bị từ chối khi đang có job chạy).
3. `POST /captures/{id}/views`: **mỗi request một ảnh** kèm chỉ số; backend kiểm tra định dạng JPEG/PNG thật của dữ liệu.
4. `POST /scenes {name, capture_id}`: kiểm tra đã nhận đủ ảnh, giữ chỗ JobRunner, tạo Scene và chạy Pipeline trên các View (lấy mỗi `view_stride` ảnh một, mặc định 1).

### 7.2 JobRunner

- Mỗi lúc chỉ một job (`reserve`/`release`); job chạy ở thread nền.
- `StoreJobReporter` ghi Stage hiện tại, thời điểm bắt đầu từng Stage và các ghi chú (note) vào SQLite; `progress(total)` trả về hàm checkpoint vừa kiểm tra huỷ vừa log tiến độ. Frontend poll `GET /jobs/{id}` để hiển thị tiến độ và thời gian từng Stage.
- Huỷ: `POST /jobs/{id}/cancel` bật một `threading.Event`; Pipeline dừng ở checkpoint kế tiếp (`JobCancelledError`), thư mục Scene bị xoá, bản ghi và sự kiện được giữ.
- Khi backend khởi động lại, các job chưa xong được đánh dấu thất bại.

### 7.3 Định dạng lưu trữ

SQLite: bảng Scene (trạng thái, Stage, lỗi, thời gian, số Instance) và sự kiện job (Stage/note). Mỗi Scene có thư mục:

| Tệp | Nội dung |
|---|---|
| `points.ply` | PLY nhị phân little-endian: x, y, z float32 + r, g, b uint8 (tự encode/decode) |
| `instance_ids.bin` | int32 LE, **một giá trị cho mỗi điểm, cùng thứ tự với PLY** ($-1$ = không thuộc Instance) |
| `instances.json` | Mỗi Instance: id, centroid, bbox_min, bbox_max, Caption (name, synonyms, 4 Aspect), số điểm, độ tin cậy, màu trung vị |
| `embeddings.npy` | $(N_{\text{inst}}, D)$ embedding SigLIP2 |
| `caption_embeddings.npy` | $(N_{\text{inst}}, 4, D')$: mỗi Instance một hàng cho mỗi Aspect **theo đúng thứ tự enum** identity, appearance, material, use; hàng toàn 0 nghĩa là Aspect trống. Thứ tự này là một phần của định dạng lưu trữ |
| `cameras.npz` | `cam_to_world` của mọi camera chụp, dùng cho viewer mặc định |
| `crops/<id>.jpg` | Ảnh crop đánh dấu của mỗi Instance, dùng cho bước xếp hạng lại |

Một Scene đã lưu giữ embedding của các model đã dựng nó; vì vậy model SigLIP2 và Qwen3-Embedding phải giữ nguyên giữa lúc dựng Scene và lúc truy vấn.

### 7.4 API

| Route | Chức năng |
|---|---|
| `POST /captures`, `POST /captures/{id}/views` | Upload Capture |
| `POST /scenes`, `GET /scenes`, `DELETE /scenes/{id}` | Tạo, liệt kê, xoá Scene |
| `GET /scenes/{id}/points`, `GET /scenes/{id}/instance-ids`, `GET /scenes/{id}/instances` | Tải PLY, instance id theo điểm, danh sách Instance (id, centroid, bbox, tên trong Caption) |
| `GET /jobs/{id}`, `POST /jobs/{id}/cancel` | Trạng thái, Stage và thời gian từng Stage, ghi chú; huỷ job |
| `POST /scenes/{id}/query` | Query (kèm camera người xem tuỳ chọn) |
| `GET /health`, `GET /options` | Trạng thái backend (có job đang chạy không); tham số cho frontend (giới hạn số ảnh, kích thước và chất lượng ảnh upload) |

### 7.5 Viewer 3D (Three.js)

- Tải `points.ply` + `instance_ids.bin`, render bằng `THREE.Points`; kích thước điểm là $\max(r/400,\ 0{,}004)$ nhân hệ số người dùng chọn, với $r$ là bán kính bounding sphere; camera đặt hướng `up = (0, −1, 0)` khớp với Stage Aligning.
- **Chế độ tô theo Instance** (`highlight.ts`): Instance thứ $i$ có hue $(i \cdot 0{,}618034) \bmod 1$ (bước tỉ lệ vàng, để các id liền nhau có màu khác hẳn nhau), độ bão hoà 0,85, luân phiên 3 mức sáng (0,5 / 0,65 / 0,38); điểm không thuộc Instance tô xám. Rê chuột (hoặc chạm trên thiết bị cảm ứng) để xem tên vật (raycast điểm → instance id → tên trong Caption).
- **Heatmap kết quả Query:** mỗi match được tô theo `score` $\in[0,1]$ trên thang HSL từ xanh dương (hue 0,66) đến đỏ (hue 0); kèm thông tin Anchor của Spatial Query.
- Mỗi Query gửi kèm vị trí và hướng của camera đang xem, để trái/phải/trước/sau được hiểu theo góc nhìn của người dùng.

---

## 8. Kiểm thử

- Unit test (`tests/unit/`) chỉ chứa logic thuần: không filesystem, SQLite, thread, FastAPI, `torch` hay `open3d`. Test không bao giờ nạp model hay tải trọng số: model được truy cập qua các Protocol mà nơi dùng khai báo, và các fake trong `tests/support/fakes.py` tuân theo các Protocol đó nên được type checker kiểm tra. Test chạy trên CI không cần GPU.
- Các phần được test: domain (Scene, Instance, ParsedQuery), Reconstruction (đổi camera, lọc depth, đám mây điểm, căn trọng lực: đồng thuận, chọn mặt phẳng, phép xoay), Perception (chọn mask, MaskClustering, độ tin cậy, chọn View phủ), Grounding (lập kế hoạch View, splat/crop, parse Caption, Captioning theo lô), Query (parser và các ví dụ trong prompt, cổng nhãn, LRU cache, ranking, thuộc tính, spatial, rerank, answer), model wrapper (Qwen3-VL theo lô, `ResidentModel`, SigLIP2), cấu hình, và các module đánh giá (căn hệ toạ độ, AP, depth, sinh Query, ScanRefer/Nr3D, replay).
- Kiểm tra tĩnh: ruff (lint + format), ty (type checker), ESLint, Prettier, typecheck TypeScript; mọi warning khi chạy test đều là lỗi (`filterwarnings = ["error"]`).

---

## 9. Đánh giá

### 9.1 Đánh giá tách lớp trên ScanNet++

**Dữ liệu.** ScanNet++ tập val theo bố cục của Open3DIS; 10 cảnh (`0d2ee665be` và 9 cảnh rải đều trong 50 cảnh val), mỗi cảnh lấy 80 khung hình. Chỉ chấm các điểm ground truth mà các khung đã chọn nhìn thấy (theo depth và pose thật), và chỉ các instance có ít nhất 30% điểm được thấy; quy tắc này áp dụng như nhau cho SceneTIQ và cho ISBNet.

**Quy trình.** `prepare.py` (CPU) đóng gói ảnh, depth, mesh và ground truth. Notebook `gpu_server.ipynb` ở chế độ `MODE = "evaluation"` chạy `run_gpu.py` trên GPU. Cuối cùng `score.py` (CPU) chấm từng tầng thành một báo cáo; có thể chấm riêng một tầng bằng `eval_reconstruction.py`, `eval_perception.py` hoặc `eval_grounding.py`.

**Các run.** Mỗi run là một cặp cài đặt của hai Protocol đầu (`create_layer_methods`), luôn theo sau bởi cùng một `GroundingLayer`, nên mỗi tầng được chấm trên đầu vào không mang sai số của các tầng trước:

| Run | Reconstruction | Perception | Dùng để chấm |
|---|---|---|---|
| `photos` | `ReconstructionLayer`: DA3 từ ảnh, đám mây điểm 1,5 cm | `PerceptionLayer`: SAM2 + MaskClustering | Reconstruction; Perception đầu-cuối từ ảnh; cả hệ thống |
| `gt` | `ReconstructionLayer` trên depth và pose thật của ScanNet++ (đám mây điểm 1,5 cm) | SAM2 + MaskClustering | Perception khi depth và pose hoàn hảo |
| `gt-mesh` | `TruthReconstruction`: mesh, depth và pose thật | SAM2 + MaskClustering | Perception trên mesh thật, cùng mesh với Open3DIS và ISBNet |
| `gt-instances` | `TruthReconstruction` | `TruthPerception`: Instance thật | Grounding không có sai số phân đoạn |

**Chỉ số từng tầng:**

- **Reconstruction Layer:** ATE của tâm camera sau căn Umeyama Sim(3); AbsRel và $\delta<1{,}25$ của depth từng View so với depth thật, sau khi nhân tỉ lệ Sim(3); accuracy, completeness, Chamfer và F-score ở 5 cm so với mesh, sau ICP.
- **Perception Layer:** AP theo code benchmark ScanNet (IoU 0,5:0,95, 0,5, 0,25), không phân lớp, xếp hạng theo `Instance.confidence` (và với mọi Instance ở 1,0); so với proposal của ISBNet; kèm tỉ lệ vật có Instance tốt nhất đạt IoU 0,25 và 0,5. `resegment.py` chạy lại Merging trên CPU từ mask SAM2 đã ghi (`masks.npz`) để đo các biến thể của `ClusterSettings`.
- **Grounding Layer:** Query chia bốn nhóm: A ngữ nghĩa (tên benchmark, tên ScanNet++ khác, đồng nghĩa, vật vắng mặt), B thuộc tính (màu, kích thước, hình dạng, màu + kích thước), C không gian (14 quan hệ trong 6 họ: phương đứng, trái/phải, khoảng cách, trước/sau, chứa, nhiều Anchor), D kết hợp (thuộc tính + không gian, không gian + không gian, Anchor có thuộc tính). Mọi Query được sinh tự động từ bbox ground truth theo cùng một cách cho mọi cảnh (`build_queries`), tối đa 3 Query cho mỗi loại trong mỗi cảnh (`MAX_PER_KIND`), tổng 638 Query (588 Query có vật đích và 50 Query vật vắng mặt). Mỗi Query không gian phải thật sự cần quan hệ của nó (có vật cùng lớp không thoả quan hệ); Anchor tối thiểu 20 lít và được gọi tên không nhập nhằng. Query trái/phải/trước/sau lấy khung hình nhìn thấy Anchor gần tâm ảnh nhất làm camera người xem; camera này được đưa vào hệ Reconstruction bằng nghịch đảo phép Umeyama rồi truyền vào `QueryAnswerer.answer` như camera của viewer. Chỉ số: Acc@0,25 và Acc@0,5 (Instance đầu tiên có IoU ≥ ngưỡng với vật đúng; câu trả lời rỗng cho Query có vật đích tính là sai), P/R/F1, AP theo lớp trên 84 lớp benchmark (chia head/common/tail, chỉ tính trên các cảnh có lớp đó), tỉ lệ từ chối vật vắng mặt, ablation không parser, và đánh giá đặt tên mở theo OE-3DIS (tên trong Caption được gán về lớp ScanNet++ gần nhất bằng `all-MiniLM-L6-v2`). Con số của run `gt-instances` là con số đo riêng tầng này.

**Căn hệ toạ độ.** Kết quả được đưa về hệ của ground truth bằng Umeyama Sim(3) trên tâm camera, tinh chỉnh bằng ICP cứng. Nhãn được gán cho điểm ground truth bằng láng giềng gần nhất trong 5 cm. Mesh ScanNet++ có trục z hướng lên, nên được xoay về quy ước $-y$ hướng lên của SceneTIQ cùng với camera (`mesh_scene`); phép Umeyama trên tâm camera đưa nó về lại khi chấm.

**Depth thật.** `prepare.py` chỉ giữ các pixel depth khớp depth render từ mesh ground truth (sai lệch ≤ 5%, nới thêm một pixel, `mesh_consistent_depth`), vì depth iPhone nhìn xuyên qua cửa và cửa sổ ra vùng mà mesh không có: dựng hình từ depth thô để 18% số điểm lệch quá 20 cm khỏi mesh, so với 0,4% sau khi lọc. Kiểm tra hiển thị vẫn dùng depth thô.

**Replay.** Lần chạy GPU ghi lại mọi lần parse, khớp nhãn và embedding phrase (`replay.json`, `replay_embeddings.npz`). `replay.py` trả lời lại cùng các Query bằng code xếp hạng, cổng nhãn và spatial hiện tại trên CPU (dùng camera chụp đã lưu làm viewer mặc định, không có bước xếp hạng lại) và ghi một bản kết quả mà `score.py` đọc được; nhờ vậy tác động của từng hằng số xếp hạng được đo mà không cần GPU.

**Tốc độ.** Các run chạy chung một process, theo từng cảnh, nên các run sau dùng lại kết quả parse của run đầu; Query của mỗi cảnh được parse theo lô trước khi trả lời.

### 9.2 Đánh giá 3D Visual Grounding trên ScanNet (ScanRefer và Nr3D)

- **Dữ liệu:** 5 cảnh thuộc `scannetv2_val` (`datasets/scannet/scenes.txt`: `scene0011_00`, `scene0231_00`, `scene0458_00`, `scene0607_00`, `scene0665_00`), mỗi cảnh 50 Query ScanRefer và 50 Query Nr3D (250 Query mỗi benchmark, cùng quy mô mẫu 250 của VLM-Grounder). Đóng gói bằng `prepare_referit.py`, chấm bằng `eval_referit.py` (tích hợp trong `score.py`). Toạ độ được đưa về hệ z hướng lên bằng `axisAlignment` của ScanNet; Instance id là `objectId` của tệp aggregation, khớp với id mà ScanRefer và Nr3D dùng.
- **Cấu hình chạy:**
  - `gt-instances`: mesh và đối tượng ground truth (không cấp nhãn lớp): chấm **Nr3D** theo thiết lập chuẩn và **ScanRefer** với GT proposals, đo riêng tầng Grounding.
  - `gt-mesh`: mesh ScanNet thật + SAM2 + MaskClustering: chấm **ScanRefer** với proposal dự đoán.
  - `photos`: chỉ ảnh RGB chưa hiệu chỉnh qua toàn bộ pipeline, sau đó căn về hệ ground truth bằng Umeyama Sim(3) + ICP: chấm **ScanRefer** từ ảnh.
- **Chỉ số:** dự đoán là top-1 của câu trả lời (câu trả lời rỗng tính là sai; vật không View nào thấy bị Grounding loại và tính là sai). **ScanRefer**: Acc@0,25 và Acc@0,5 giữa box căn trục của các điểm Instance và box của vật trên mesh đầy đủ, chia Unique / Multiple (unique: lớp của vật xuất hiện đúng một lần trong cảnh sau khi ánh xạ về 18 lớp ScanRefer). **Nr3D**: Overall, Easy, Hard, View-Dependent, View-Independent (bỏ câu không có vật gây nhiễu cùng lớp). Bảng kết quả kèm các mốc zero-shot đã công bố (ZSVG3D, SeeGround, View-on-Graph, Z3D, DUSt3R→Z3D, VLM-Grounder, QVR3D) lưu trong `eval_referit.py` để đối chiếu.

### 9.3 Kết quả

**Reconstruction (ScanNet++, run `photos`):**

| Chỉ số | Kết quả |
|---|---|
| ATE (sau căn Sim(3) theo tâm camera) | 5,1 cm |

**Perception (ScanNet++, đầu-cuối từ ảnh, gồm cả sai số dựng hình):**

| Phương pháp | Đầu vào | AP | AP50 | AP25 |
|---|---|---|---|---|
| SceneTIQ (DA3 + SAM2 + MaskClustering) | Ảnh RGB chưa hiệu chỉnh | 8,4 | 19,8 | 36,5 |
| ISBNet (tham chiếu, có giám sát 3D) | Mesh thật | 6,1 | 12,8 | 21,1 |

**Grounding (ScanNet++, 588 Query, Instance thật, run `gt-instances`):**

| Nhóm | Số Query | Acc@0,25 |
|---|---|---|
| A. Ngữ nghĩa | 90 | 67,8% |
| B. Thuộc tính | 101 | 50,5% |
| C. Quan hệ không gian | 307 | 45,9% |
| D. Tổ hợp | 90 | 45,6% |
| **Toàn bộ** | **588** | **50,0%** |

Chi tiết:

- Ngữ nghĩa: tên gọi 83,3%, đồng nghĩa 66,7%, vật hiếm 53,3%.
- Thuộc tính: màu 63,3%, kích thước 50,0%, hình dạng 52,0%, màu + kích thước 25,0%.
- Quan hệ không gian theo họ: phương đứng 40,7%, trái/phải 45,0%, khoảng cách 50,0%, trước/sau 48,2%, chứa 50,0%, nhiều Anchor (between) 37,9%.
- Tổ hợp: thuộc tính + không gian 46,7%, không gian + không gian 46,7%, Anchor có thuộc tính 43,3%.

**Vai trò của Query Parser (ablation):**

| Nhóm | Acc@0,25 có Parser | Acc@0,25 không Parser |
|---|---|---|
| A. Ngữ nghĩa | 67,8% | 72,2% |
| B. Thuộc tính | 50,5% | 25,7% |
| C. Quan hệ không gian | 45,9% | 22,8% |
| D. Tổ hợp | 45,6% | 15,6% |

**Từ chối vật không có trong cảnh (50 Query):** có Parser và cổng nhãn 78,0%; không có 0%.

**Phân đoạn từ vựng mở (23 lớp benchmark xuất hiện trong 10 cảnh):** mAP 67,9 (lớp phổ biến 79,3, lớp thường 51,9, lớp hiếm 66,7).

**Thời gian trả lời Query:** trung bình 0,37 s, p95 1,25 s.

**Ablation trong tầng Grounding:** điểm thuộc tính 3D (mục 6.5): nhóm thuộc tính 50,5% có so với 27,7% không có; bỏ quan hệ khi Anchor vắng mặt (mục 6.6.3): ScanRefer top-1 44,5% so với 37,1% khi trả lời rỗng.

**ScanRefer (ScanNet val, 5 cảnh, 229 câu có đủ dữ liệu đã ghi để chấm, Instance thật):**

| Chỉ số | Kết quả |
|---|---|
| Top-1 đúng Instance | 44,5% |

---

## 10. Hạn chế

- Từ ảnh thuần, chất lượng tách vật thể (AP50 19,8) là nút thắt của toàn hệ thống: tầng Grounding phụ thuộc trực tiếp vào việc vật thể có được tách đúng hay không.
- Chưa hỗ trợ phủ định và đếm ("có hai cái ghế bên trái"): những phần này được tách vào `unsupported` và báo cho người dùng.
- Quan hệ theo góc nhìn (trái/phải/trước/sau, leftmost/rightmost/middle) phụ thuộc camera người xem; khi gọi API không kèm camera, viewer mặc định (camera chụp nhìn thẳng nhất vào Anchor) có thể khác góc nhìn của người viết câu.
- Cổng nhãn dựa vào tên trong Caption: Caption gọi sai tên vật thì Instance đó bị loại dù hình ảnh khớp.
- Bbox căn theo trục là một xấp xỉ hình dạng của vật cho mọi Relation và thuộc tính kích thước.
- Nếu các View không đồng thuận về hướng lên, cảnh không được căn trọng lực và các Relation theo phương đứng có thể sai (hệ thống có báo cho người dùng).
- Nhãn màu trong bộ Query tự động được sinh từ màu điểm 3D, nên kết quả nhóm thuộc tính có thể khác với câu do người viết.
- Bộ đánh giá chỉ gồm Query tiếng Anh; Query tiếng Việt được parser chuyển thành phrase tiếng Anh nhưng không có bộ Query tiếng Việt để đo.
- Các hằng số xếp hạng và spatial (tỉ lệ điểm, số mũ phrase, hệ số nhãn khớp lỏng, độ suy giảm, biên ứng viên) được chọn theo kinh nghiệm và được kiểm tra bằng chế độ replay trên CPU.
- Một Scene đã lưu gắn với các model nhúng đã dựng nó; đổi model SigLIP2 hoặc Qwen3-Embedding đòi hỏi dựng lại Scene.

---

## Phụ lục A — Bảng tham số

| Stage / bước | Tham số | Giá trị |
|---|---|---|
| Reconstructing | độ phân giải xử lý / phân vị confidence / depth tối đa | 504 / 30% / 12 m |
| Fusing | voxel / ngưỡng gộp tạm | 1,5 cm / 4 triệu dòng |
| Aligning | số View / góc đồng thuận / tỉ lệ đồng thuận | 12 / 10° / > 50% |
| Aligning | RANSAC: ngưỡng / số vòng / số mặt / mặt tối thiểu / góc tối đa / số điểm mẫu | 3 cm / 1000 / 5 / 5% / 10° / 200 000 |
| Masking | cạnh dài ảnh / lưới điểm / pred IoU / stability / diện tích tối thiểu / số mask tối đa | 1024 px / 48² / 0,8 / 0,9 / 0,1% / 255 |
| Merging | sai số hiển thị / tỉ lệ thấy / tỉ lệ chứa / tỉ lệ đồng thuận / View quan sát tối thiểu / điểm mỗi mask / mask mỗi cụm / phiếu tối thiểu / điểm mỗi Instance | 5% / 0,3 / 0,3 / 0,3 / 2 / 20 / 2 / 1 / 50 |
| Độ tin cậy | điểm nhìn thấy tối thiểu mỗi View | 20 |
| Embedding | View/Instance / điểm tối thiểu / nới crop / trọng số crop có mask / bán kính splat tối đa / batch SigLIP2 | 5 / 30 / 10%, 40% / 0,5 / 12 px / 64 |
| Captioning | View/Instance / nới crop / độ sáng nền / pixel tối đa mỗi ảnh / lô / ngân sách token | 3 / 60% / 35% / 448² / 32 / 11 619 |
| Caption schema | name / synonyms / mỗi Aspect | 1–40 ký tự / ≤ 3 × 40 ký tự / ≤ 200 ký tự |
| Qwen3-Embedding | độ dài tối đa / batch | 256 token / 32 |
| Ảnh crop đánh dấu | nới crop / nới khung / cạnh dài / JPEG | 40% / 5% / 448 px / 90 |
| Query Parser | object / ràng buộc / categories / ordinal / token mới / lô / cache | 4 / 4 / 3 / 1–9 / 1024 / 32 / 256 câu |
| Cổng nhãn | hệ số khớp lỏng / cache bộ khớp nhãn / token xác nhận | 0,9 / 512 / 16 |
| Ranking | template SigLIP2 (≤ 4 từ) / token văn bản SigLIP2 / tỉ lệ điểm (object không có categories) | "This is a photo of {}." / 64 / 0,5 |
| Thuộc tính | trọng số / σ màu trong Lab / điểm màu khi không có màu | 0,5 / 20 / 0,5 |
| Spatial | falloff $\gamma$ / ứng viên Anchor / biên Caption / biên ảnh / tỉ lệ Relation / tỉ lệ cắt target không có categories | 0,1·D / 5 / 0,1 / 0,05 / 0,5 / 0,5 |
| Spatial | số mũ điểm phrase của target / Anchor | 1 / 0,5 |
| Xếp hạng lại | số ứng viên / token | 5 / 16 |

---

## Phụ lục B — Câu hỏi hội đồng có thể đặt ra (gợi ý trả lời)

| Câu hỏi | Ý trả lời |
|---|---|
| Vì sao cần hai kênh, không dùng mỗi SigLIP2? | SigLIP2 mạnh về hình thức nhưng yếu với công dụng, chất liệu, tên gọi khác; Caption theo Aspect bù phần đó. z-score trong Scene cho phép hợp nhất hai thang khác nhau mà không cần tinh chỉnh. |
| Vì sao không dùng top-k? | Số lượng không nói lên mức liên quan: 10 cái ghế thì phải trả về 10. Thay bằng cổng nhãn (loại vật trong Caption) và tỉ lệ điểm. |
| Vì sao lọc bằng tên trong Caption mà không dùng ngưỡng điểm? | Điểm thô của vật đúng, vật sai và vật không có trong cảnh chồng lấn nhau, còn tên là tín hiệu rời rạc. Khi tên không khớp chữ, Qwen3-VL chọn trong danh sách tên của cảnh và xác nhận từng tên bằng câu hỏi yes/no, nên từ đồng nghĩa ("couch"/"sofa") vẫn được nhận mà vật vắng mặt vẫn bị từ chối (78% trên 50 Query vật vắng mặt). |
| Constrained decoding có làm giảm chất lượng không? | Grammar chỉ loại các token làm JSON sai; trong những token còn lại, model vẫn chọn theo phân phối của nó. Đổi lại không bao giờ phải sinh lại vì JSON hỏng, và ngân sách token suy ra từ schema bảo đảm reply luôn đóng được. |
| Parser đóng góp bao nhiêu? | Ablation không parser: thuộc tính 50,5% → 25,7%, không gian 45,9% → 22,8%, tổ hợp 45,6% → 15,6%, từ chối vật vắng mặt 78% → 0%. Nhóm ngữ nghĩa đơn thuần (67,8% so với 72,2%) không cần cấu trúc. |
| Spatial phụ thuộc vào gì? | Bbox và hướng trọng lực. Nếu các View không đồng thuận về hướng lên, cảnh không được xoay và hệ thống báo cho người dùng. Bbox căn theo trục là một xấp xỉ. |
| Vì sao khoảng cách tương đối với kích thước cảnh? | Thang đo của depth ước lượng có thể lệch, và "gần" phụ thuộc kích thước không gian. |
| Các hằng số (0,5, 0,9, 0,1…) lấy từ đâu? | Chọn theo kinh nghiệm. Bộ đánh giá ScanNet++ ghi lại mọi lần parse, khớp nhãn và embedding trên GPU; `replay.py` chạy lại phần xếp hạng trên CPU để đo tác động của từng hằng số trên cùng bộ Query. |
| Trái/phải phụ thuộc góc nhìn, xử lý thế nào? | Frontend gửi kèm vị trí và hướng của camera đang xem; trái/phải/trước/sau được tính theo trục của camera đó trên mặt phẳng ngang. Gọi API không kèm camera thì dùng camera chụp nhìn thẳng nhất vào Anchor làm viewer mặc định; cảnh không có camera nào thì các quan hệ này bị bỏ và báo trong `unsupported`. |
| Vì sao ngưỡng MaskClustering thấp hơn bài báo? | Mask SAM2 tự động chia một vật thành nhiều mảnh, nên các mảnh của cùng một vật hiếm khi đạt tỉ lệ chứa 0,8 và đồng thuận 0,9 của bài báo; ngưỡng 0,3 cho phép các mảnh này gộp lại. |
| Vì sao hai tầng đầu là Protocol? | Để đánh giá từng tầng trên đầu vào ground truth (`gt`, `gt-mesh`, `gt-instances`) và để thay phương pháp dựng hình hay phân đoạn mà không đổi tầng Grounding. |
