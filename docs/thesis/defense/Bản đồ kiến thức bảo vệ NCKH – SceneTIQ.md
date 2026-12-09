# Bản đồ Kiến thức Bảo vệ NCKH – SceneTIQ

> Tài liệu luyện tập tổng hợp toàn bộ kiến thức cốt lõi của **SceneTIQ** (đồng bộ 100% với [canonical.md](file:///D:/repos/scenetiq/docs/thesis/canonical.md), [scenetiq-defense.pptx](file:///D:/repos/scenetiq/docs/thesis/defense/scenetiq-defense.pptx) và [Kịch bản thuyết trình](file:///D:/repos/scenetiq/docs/thesis/defense/Kịch%20bản%20thuyết%20trình%20bảo%20vệ%20NCKH%20–%20SceneTIQ.md)).
> Mọi sơ đồ dùng **Mermaid** — mở trực tiếp bằng VS Code Markdown Preview, GitHub, Obsidian hoặc Notion để xem trực quan.

---

## 1. Sơ đồ Tổng thể — Big Picture (Nhìn 1 lần nhớ cả đề tài)

```mermaid
flowchart LR
    P["VẤN ĐỀ<br/>Cần RGB-D / LiDAR<br/>Closed-vocabulary<br/>Không hiểu Spatial"]
    I["INPUT<br/>Uncalibrated RGB<br/>(Ảnh chụp thường)"]

    subgraph OFF["OFFLINE PIPELINE (3 Layers · 7 Stages)"]
        L1["1. Reconstruction<br/>DA3 + Voxel + GeoCalib"]
        L2["2. Perception<br/>SAM 2 + MaskClustering"]
        L3["3. Grounding ★<br/>SigLIP2 + Qwen3-VL + 3D Attr"]
        L1 --> L2 --> L3
    end

    subgraph ON["ONLINE QUERY ENGINE ★"]
        Q["VI / EN Query"] --> QP["Query Parser"]
        QP --> HR["Hybrid Ranking<br/>(z-score + Label Gate)"]
        HR --> SP["3D Spatial Solver<br/>(21 relations)"]
    end

    OUT["OUTPUT<br/>Web 3D Viewer<br/>Heatmap + Anchor<br/>(Absent → Empty)"]

    P -.->|"SceneTIQ giải quyết"| I
    I --> L1
    L3 --> HR
    SP --> OUT
```

> **Ghi nhớ 1 câu:** SceneTIQ đi trọn vòng từ **Uncalibrated RGB** → **3 Layers (7 Stages)** → **Query Engine** trả lời truy vấn Việt/Anh trên **Web 3D Viewer**. Đóng góp trọng tâm nằm ở **Grounding Layer & Query Engine** (★).

---

## 2. Sơ đồ Kiến trúc 3 Layer & Hợp đồng dữ liệu (Offline)

```mermaid
flowchart TD
    IN["Uncalibrated RGB Photos<br/>(Không depth, không pose, không intrinsics)"]

    subgraph R["LAYER 1: RECONSTRUCTION (3 Stages)"]
        R1["Stage 1: Reconstructing<br/>Depth Anything 3 (DA3)<br/>→ Metric depth + Pose + Intrinsics"]
        R2["Stage 2: Fusing<br/>Unproject → Voxelized Point Cloud (1.5 cm)"]
        R3["Stage 3: Aligning ★<br/>GeoCalib consensus + RANSAC floor + Rodrigues"]
        R1 --> R2 --> R3
    end

    C1(["Contract: SceneGeometry<br/>Point cloud · Camera poses · Gravity axis"])

    subgraph P["LAYER 2: PERCEPTION (2 Stages)"]
        P1["Stage 4: Masking<br/>SAM 2 → Class-agnostic 2D masks"]
        P2["Stage 5: Merging (Adapted)<br/>MaskClustering trên Point Cloud<br/>→ Multi-view consensus + Instance confidence"]
        P1 --> P2
    end

    C2(["Contract: InstanceMap<br/>Class-agnostic 3D instances + Confidence"])

    subgraph G["LAYER 3: GROUNDING ★ (2 Stages)"]
        G1["Stage 6: Embedding ★<br/>Visibility filtering → Mask splatting<br/>→ Multi-scale crop → SigLIP2 (mask + context)"]
        G2["Stage 7: Captioning ★<br/>Qwen3-VL → Structured JSON (4 aspects)<br/>→ Qwen3-Embedding + 3D Attribute (CIELAB, BBox)"]
        G1 --> G2
    end

    C3(["Contract: GroundedScene<br/>Image emb · 4-Aspect emb · 3D Color & Size"])

    IN --> R1
    R3 --> C1 --> P1
    P2 --> C2 --> G1
    G2 --> C3
```

### Tại sao tách 3 Layer qua Contract cố định?
1. **Modular (Thay thế được):** Có thể thay **Reconstruction** hoặc **Perception** bằng model mạnh hơn mà **không sửa Grounding**.
2. **Đánh giá độc lập:** Chấm riêng từng tầng để biết chính xác lỗi nằm ở đâu (không bị lỗi tầng trước che mất hiệu năng tầng sau).
3. **Offline vs Online:** Toàn bộ 7 stage nặng chạy 1 lần offline → truy vấn online chỉ mất **0.37 s**.

---

## 3. Sơ đồ Luồng Truy vấn — Query Engine (Online)

```mermaid
flowchart TD
    Q["Natural Language Query (VI / EN)<br/>VD: 'the lamp near the sofa'"]
    QP["1. Query Parser (Qwen3-VL · Structured JSON)<br/>Tách: Target · Anchor · Attribute · Spatial (≤ 4) · Unsupported"]

    LG{"2. Label Gate<br/>Có instance đúng loại?"}
    EMPTY["Trả về RỖNG (Empty)<br/>→ Từ chối Absent object (78.0%)"]

    subgraph RANK["3. Hybrid Ranking (per scene)"]
        IMG["Image Score (SigLIP2)<br/>z-score"]
        CAP["Caption Score (Qwen3-Embedding)<br/>max over selected aspects → z-score"]
        ATT["3D Attribute Score<br/>CIELAB color · Bounding box volume"]
        COMB["score = 0.5·z_img + 0.5·z_cap + Attr"]
        IMG --> COMB
        CAP --> COMB
        ATT --> COMB
    end

    CAND["Tập ứng viên bất đối xứng<br/>Targets (không cắt) · Anchors (Top-5)"]
    SOLVER["4. 3D Spatial Solver (21 relations)<br/>score_total = s_rel × s_target^α × Π s_anchor^β<br/>(α = 1, β = 0.5)"]
    VLM["5. Interactive VLM Check (chỉ trên Web App)<br/>Qwen3-VL xem ảnh crop Top-5 để chọn cuối"]
    RES["Web 3D Viewer<br/>Heatmap + Highlight Anchor"]

    Q --> QP --> LG
    LG -->|"Không"| EMPTY
    LG -->|"Có"| IMG
    LG -->|"Có"| CAP
    LG -->|"Có"| ATT
    COMB --> CAND --> SOLVER --> VLM --> RES
```

### 4 Họ của 21 Spatial Relations (dễ thuộc trong 15 giây)

| Họ quan hệ | Các quan hệ cụ thể | Cơ sở hình học 3D |
| --- | --- | --- |
| **1. Vertical (5)** | `above`, `below`, `on`, `on top of`, `under` | Trục thẳng đứng sau **Gravity Alignment** |
| **2. Distance (4)** | `near`, `next to`, `far from`, `between` | Khoảng cách hình học 3D chuẩn hoá theo kích thước phòng |
| **3. Containment (1)** | `inside` | Mức độ nằm trong Bounding Box |
| **4. View-dependent (11)** | `left`, `right`, `in front of`, `behind`, `leftmost`, `rightmost`, `middle`, `n-th from ...` | Camera người xem (fallback: camera chụp nhìn thẳng nhất vào Anchor) |

---

## 4. Sơ đồ Đánh giá & Bản đồ Kết quả (Evaluation Map)

```mermaid
flowchart LR
    subgraph DATA["BENCHMARK"]
        D1["ScanNet++ (val)<br/>10 scenes<br/>588 Target + 50 Absent"]
        D2["ScanNet / ScanRefer (val)<br/>5 scenes<br/>229 queries"]
    end

    subgraph EVAL["ĐÁNH GIÁ TỪNG TẦNG"]
        E1["Reconstruction<br/>Input: RGB (4 scenes)<br/>ATE = 5.1 cm"]
        E2["Perception (End-to-End)<br/>Input: RGB (4 scenes)<br/>AP50 = 19.8 | AP25 = 36.5<br/>(Ref ISBNet GT mesh: 12.8)"]
        E3["Grounding (Ranking-only)<br/>Input: GT Instances<br/>ScanNet++: 50.0% Acc@0.25<br/>ScanRefer: 44.5% Top-1<br/>Absent Rejection: 78.0%"]
    end

    BN["KẾT LUẬN NÚT THẮT<br/>RGB-only Instance Segmentation<br/>(AP50 = 19.8)"]

    D1 --> E1
    D1 --> E2
    D1 --> E3
    D2 --> E3
    E2 --> BN
```

### Bảng Số liệu Chuẩn — Thuộc lòng trước khi vào phòng bảo vệ

| Hạng mục | Con số chuẩn | Điều kiện đo bắt buộc phải nói kèm |
| --- | --- | --- |
| **Reconstruction — ATE** | **5.1 cm** | 4 cảnh ScanNet++, RGB-only, sau căn Sim(3) |
| **Perception — AP / AP50 / AP25** | **8.4 / 19.8 / 36.5** | 4 cảnh ScanNet++, end-to-end từ RGB (gồm sai số dựng hình) |
| **Tham chiếu — ISBNet** | **6.1 / 12.8 / 21.1** | Mốc tham chiếu: GT mesh, có giám sát 3D (không so trực tiếp hơn/thua) |
| **Grounding — Overall Acc@0.25** | **50.0%** | 588 câu, 10 cảnh ScanNet++, **GT instances**, **ranking-only** |
| — Nhóm A (Semantic) | **67.8%** *(không Parser: 72.2%)* | 90 câu (tên gọi 83.3%, đồng nghĩa 66.7%, vật hiếm 53.3%) |
| — Nhóm B (Attribute) | **50.5%** *(không Parser: 25.7%)* | 101 câu (màu 63.3%, kích thước 50.0%, hình dạng 52.0%) |
| — Nhóm C (Spatial) | **45.9%** *(không Parser: 22.8%)* | 307 câu (khoảng cách 50.0%, chứa 50.0%, trước/sau 48.2%, trái/phải 45.0%) |
| — Nhóm D (Composite) | **45.6%** *(không Parser: 15.6%)* | 90 câu (tổ hợp nhiều ràng buộc) |
| **Absent Object Rejection** | **78.0%** *(không Parser: 0%)* | 50 câu vật không có trong phòng |
| **ScanRefer Top-1** | **44.5%** | 229 câu, 5 cảnh ScanNet val, **GT instances** |
| **Open-Vocab Segmentation (23 lớp)** | **67.9 mAP** | 10 cảnh ScanNet++, GT instances |
| **Query Latency** | **0.37 s** *(p95: 1.25 s)* | Trung bình 1 câu truy vấn online |

---

## 5. Bản đồ Ranh giới Đóng góp (A – B – C)

```mermaid
flowchart LR
    A["NHÓM A: Pretrained Models<br/>(Kế thừa nguyên bản, Zero-shot)<br/>• Depth Anything 3<br/>• GeoCalib<br/>• SAM 2<br/>• SigLIP2<br/>• Qwen3-VL<br/>• Qwen3-Embedding"]
    B["NHÓM B: Adapted<br/>(Cài đặt lại & Tích hợp)<br/>• MaskClustering<br/>  chạy trực tiếp trên Point Cloud"]
    C["NHÓM C: Contribution ★<br/>(Nhóm tự thiết kế & xây dựng)<br/>• Gravity Alignment (2 tín hiệu)<br/>• Multi-view Image Embedding<br/>• 4-Aspect Captioning<br/>• Query Engine (Parser + Hybrid + Solver)<br/>• Web 3D Viewer & Eval Framework"]

    A --> B --> C
```

---

## 6. Ma trận "Bẫy Hội đồng & Cách gỡ an toàn"

| Câu hỏi dễ bị bắt bẻ | Bẫy cần TRÁNH | Câu chốt AN TOÀN (30 giây) |
| --- | --- | --- |
| *“Chỉ ghép model có sẵn, đóng góp gì?”* | Tránh nói tự xây hết hoặc lảng tránh. | Thừa nhận thẳng 2 tầng đầu dùng phương pháp đã công bố; đóng góp chính là **Grounding Layer + Query Engine** (chứng minh bằng ablation Query Parser: Spatial `45.9%` vs `22.8%`, Absent `78%` vs `0%`). |
| *“Tại sao ISBNet thấp hơn SceneTIQ?”* | **KHÔNG** nói SceneTIQ “vượt trội” ISBNet. | Hai điều kiện khác nhau (ISBNet dùng GT mesh có giám sát 3D; SceneTIQ RGB-only). Đưa vào chỉ làm **mốc tham chiếu** thấy độ khó của ScanNet++. |
| *“Số 50.0% là kết quả end-to-end à?”* | **KHÔNG** để hội đồng hiểu nhầm là end-to-end. | Nói rõ ngay từ đầu: `50.0%` đo trên **GT instances** và **ranking-only** để cô lập đánh giá tầng Grounding; nút thắt end-to-end là Perception (`AP50 19.8`). |
| *“Tại sao α = 1, β = 0.5?”* | **KHÔNG** nói là giá trị tối ưu. | Nói thẳng **chưa ablation**; đây là thiết kế từ phân tích lỗi (giữ nguyên trọng số Target, lấy căn bậc hai cho Anchor để giảm nhạy nhiễu mốc). Nêu kế hoạch dò tham số tách 5/5 cảnh. |
| *“Nhóm A (Semantic) bỏ Parser lại cao hơn (72.2% vs 67.8%)?”* | Không né tránh con số này. | Giải thích tự nhiên: câu chỉ nêu tên vật không cần tách cấu trúc; khi qua **Label gate** có thể loại nhầm nếu caption gọi lệch tên. Bù lại Parser giúp tăng gấp 2–3 lần ở nhóm B, C, D và tăng Absent Rejection từ `0%` lên `78%`. |
| *“Có đo tiếng Việt / Nr3D chưa?”* | Không đoán hoặc ước lượng. | Nói thẳng **chưa đo**, nêu lý do (bộ benchmark chuẩn là tiếng Anh) và đưa vào **Hướng phát triển**. |

---

## 7. Bộ 10 Flashcard Tự luyện Phản biện (Che cột phải để tự trả lời)

1. **Input của SceneTIQ khác gì các hệ thống 3D Grounding truyền thống?**
   → Chỉ cần **Uncalibrated RGB** (không RGB-D, không LiDAR, không GT mesh, không camera pose).
2. **Kiến trúc gồm mấy Layer, mấy Stage? Tên từng Layer?**
   → **3 Layers · 7 Stages**: Reconstruction (3) → Perception (2) → Grounding (2) + Query Engine online.
3. **Tại sao phải có bước Gravity Alignment?**
   → Vì DA3 đặt hệ trục tuỳ ý; cần căn trục đứng theo trọng lực để tính đúng các quan hệ `above / below / on / under` và `left / right`.
4. **MaskClustering gộp các 2D mask bằng nguyên lý gì?**
   → **Multi-view consensus**: hai mask được gộp khi các góc nhìn cùng thấy vùng điểm đó đồng thuận chúng thuộc cùng một vật.
5. **Tại sao Grounding dùng 2 kênh (Image + Caption) thay vì chỉ 1 kênh?**
   → 1 kênh ảnh dễ nhầm ngữ nghĩa/thuộc tính trừu tượng; kết hợp **SigLIP2** + **4-Aspect Caption** (*Identity, Appearance, Material, Use*) giúp hiểu cả hình ảnh lẫn công dụng/chất liệu.
6. **Tại sao phải chuẩn hoá z-score khi gộp 2 kênh?**
   → Vì SigLIP2 và Qwen3-Embedding có thang điểm cosine lệch nhau; z-score trong từng cảnh đưa về cùng thang đo trước khi cộng 50/50.
7. **Tập ứng viên bất đối xứng (Target vs Anchor) là gì?**
   → Target không cắt top-k (lọc qua Label gate, có thể trả rỗng); Anchor giới hạn **Top-5** để tránh bùng nổ tổ hợp khi chạy Spatial Solver.
8. **Nút thắt lớn nhất của toàn hệ thống hiện tại là gì?**
   → **RGB-only Instance Segmentation** ở tầng Perception (`AP50 = 19.8` trên 4 cảnh).
9. **Bỏ Query Parser thì điều gì xảy ra?**
   → Nhóm Attribute, Spatial, Composite giảm 2–3 lần (`50.5→25.7`, `45.9→22.8`, `45.6→15.6`); **Absent Rejection** tụt từ `78.0%` xuống **`0%`**.
10. **3 Hướng phát triển tiếp theo là gì?**
    → (1) Nâng cấp **Perception Layer**; (2) Benchmark **Nr3D, Multi3DRefer**, câu hỏi người viết & tiếng Việt; (3) Hỗ trợ **Counting & Multi-target queries**.
