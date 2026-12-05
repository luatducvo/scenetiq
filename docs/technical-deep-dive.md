# SceneTIQ — Phân tích chuyên sâu các thành phần cốt lõi

> Tài liệu bổ sung cho [technical-report.md](technical-report.md), dùng để viết chương phương pháp và trình bày bảo vệ khoá luận. Gồm bốn phần: (1) sơ đồ toàn bộ pipeline, (2) Instance Embedding đa góc nhìn, (3) Captioning có cấu trúc theo Aspect, (4) Hybrid Ranking và Spatial Reasoning. Mọi công thức và tham số đều lấy từ mã nguồn; tên hàm được ghi kèm để đối chiếu.

**Ký hiệu dùng chung**

| Ký hiệu | Ý nghĩa |
|---|---|
| $\mathcal{P}=\{\mathbf{p}_j\}_{j=1}^{N}$ | Đám mây điểm (các vertex của mesh TSDF), $\mathbf{p}_j\in\mathbb{R}^3$ |
| $\ell_j\in\{-1,0,1,\dots\}$ | Instance id của điểm $j$ ($-1$: không thuộc Instance nào) |
| $\mathcal{P}_i=\{\mathbf{p}_j:\ell_j=i\}$ | Tập điểm của Instance $i$ |
| $V_k=(I_k, D_k, K_k, T_k)$ | View $k$: ảnh, depth map, intrinsics, pose $T_k=[R_k\mid\mathbf{t}_k]$ (camera→world) |
| $\hat{\mathbf{x}}=\mathbf{x}/\lVert\mathbf{x}\rVert_2$ | Chuẩn hoá L2 |
| $\mathcal{A}=\{\text{identity},\text{appearance},\text{material},\text{use}\}$ | Tập Aspect |

---

## 1. Sơ đồ toàn bộ pipeline

### 1.1 Vòng đời một Scene (từ upload đến truy vấn)

```mermaid
sequenceDiagram
    autonumber
    actor U as Người dùng
    participant FE as Frontend (trình duyệt)
    participant API as FastAPI
    participant JR as JobRunner (thread nền)
    participant MP as Model Pipeline
    participant DB as SQLite + thư mục Scene
    participant QE as Query Engine

    U->>FE: Chọn N ảnh
    FE->>FE: Xoay theo EXIF, resize, nén JPEG
    FE->>API: POST /captures {view_count}
    API-->>FE: capture_id
    loop Mỗi ảnh một request
        FE->>API: POST /captures/{id}/views (index, image)
        API->>API: Kiểm tra đuôi file + định dạng thật
    end
    FE->>API: POST /scenes
    API->>JR: reserve() + start()
    API-->>FE: scene_id, job_id
    JR->>MP: run(capture, reporter)
    loop 8 Stage
        MP->>DB: start_stage / add_note
        FE->>API: GET /jobs/{id} (poll)
        API-->>FE: Stage hiện tại + ghi chú
    end
    MP-->>JR: Reconstruction
    JR->>DB: save_reconstruction (PLY, ids, json, npy)
    FE->>API: GET points / instance-ids / instances
    U->>FE: Gõ Query
    FE->>API: POST /scenes/{id}/query
    API->>QE: answer_query(text, instances)
    QE-->>FE: matches + score + anchors
    FE->>U: Heatmap trên đám mây điểm
```

### 1.2 Core logic: 8 Stage của `ModelPipeline.run`

```mermaid
flowchart TD
    IN[/"Capture: N ảnh RGB chưa hiệu chỉnh"/] --> S1

    subgraph G1["Hình học 3D"]
        S1["① RECONSTRUCTING<br/>DA3: depth, conf, K, pose cho N View<br/>+ lọc depth theo confidence"]
        S2["② FUSING<br/>Open3D TSDF, voxel 2 cm<br/>marching cubes → mesh"]
        S3["③ ALIGNING<br/>GeoCalib + đồng thuận + RANSAC mặt sàn<br/>xoay cảnh: up → (0,−1,0)"]
        S1 -->|"ViewData: ảnh (N,H,W,3), depth (N,H,W), Camera×N"| S2
        S2 -->|"FusedGeometry: vertices (P,3), màu, tam giác"| S3
    end

    subgraph G2["Tách Instance"]
        S4["④ SUPERPOINTS<br/>Felzenszwalb–Huttenlocher trên normal mesh"]
        S5["⑤ MASKING<br/>SAM2 tự sinh mask, ≤255 mask/View"]
        S6["⑥ MERGING<br/>MV3DIS: gộp superpoint theo<br/>độ nhất quán mask đa góc nhìn"]
        S4 -->|"primitive id (P,)"| S6
        S5 -->|"ViewMasks×N"| S6
    end

    subgraph G3["Mô tả ngữ nghĩa"]
        S7["⑦ EMBEDDING<br/>lập kế hoạch View, crop đa tỉ lệ<br/>SigLIP2 → e_i"]
        S8["⑧ CAPTIONING<br/>visual prompt + Qwen3-VL ép JSON Schema<br/>Qwen3-Embedding theo Aspect → c_i,a"]
        S7 -->|"ViewPlans (dùng lại)"| S8
    end

    S3 -->|"điểm đã căn trọng lực"| S4
    S3 -->|"ảnh + camera đã xoay"| S5
    S6 -->|"instance id (P,)"| S7
    S8 --> OUT[/"Reconstruction: points, colors, instance_ids,<br/>Instance{centroid, bbox, e_i, Caption, c_i,a}"/]

    S7 -.->|"Instance không View nào thấy → id = −1"| OUT
```

**Luồng dữ liệu và bất biến.** Sau Stage ② số điểm $P$ và thứ tự điểm cố định cho tới cuối. Mọi mảng theo điểm (màu, primitive id, instance id) đều dùng cùng chỉ số $j$, nên `points.ply` và `instance_ids.bin` ghép với nhau theo vị trí.

### 1.3 Chi tiết tuần tự bên trong từng Stage

```mermaid
flowchart LR
    subgraph R["① Reconstructing"]
        direction TB
        r1["DA3.inference(N ảnh, res 504)"] --> r2["depth, conf, extrinsics w2c, K"]
        r2 --> r3["τ = phân vị 30% của conf toàn Capture"]
        r3 --> r4["giữ pixel: d trong (0, 12 m] và conf ≥ τ<br/>còn lại đặt d = 0"]
        r4 --> r5["w2c → c2w; giải phóng DA3 khỏi GPU"]
    end
    subgraph F["② Fusing"]
        direction TB
        f1["VoxelBlockGrid: tsdf, weight, color"] --> f2["mỗi View: tìm block chạm tới → integrate"]
        f2 --> f3["extract_triangle_mesh"] --> f4["xoá vertex trùng / thừa"]
    end
    subgraph A["③ Aligning"]
        direction TB
        a1["chọn ≤12 View cách đều"] --> a2["GeoCalib: up trong hệ camera"]
        a2 --> a3["đổi sang hệ world: R_k · up_k"]
        a3 --> a4{"đồng thuận trên 50%<br/>trong 10°?"}
        a4 -- không --> a5["giữ nguyên + ghi chú"]
        a4 -- có --> a6["RANSAC ≤5 mặt phẳng"]
        a6 --> a7["chọn mặt lớn nhất, lệch ≤10°<br/>→ up = pháp tuyến"]
        a7 --> a8["xoay Rodrigues: điểm + mọi camera"]
    end
    R --> F --> A
```

```mermaid
flowchart LR
    subgraph SP["④ Superpoints"]
        direction TB
        s1["normal vertex = TB normal mặt kề"] --> s2["trọng số cạnh w = 1 − n_a·n_b<br/>(bình phương nếu lồi)"]
        s2 --> s3["union-find, ngưỡng w + k / kích thước vùng, k = 0.01"] --> s4["gộp vùng dưới 20 vertex"]
    end
    subgraph MK["⑤ Masking"]
        direction TB
        m1["SAM2 AMG, lưới 32×32, bf16"] --> m2["lọc pred_iou ≥ .8, stability ≥ .9"]
        m2 --> m3["bỏ mask dưới 0.1% diện tích ảnh"] --> m4["giữ top 255 theo IoU dự đoán"]
    end
    subgraph MG["⑥ Merging"]
        direction TB
        g1["chiếu điểm → View, kiểm tra depth 5%"] --> g2["NMS mask từng View"]
        g2 --> g3["region growing superpoint<br/>theo độ đồng mask"]
        g3 --> g4["refinement: tính lại trọng số mask"]
        g4 --> g5["gộp vùng dưới 200 điểm"]
        g5 --> g6["bỏ Instance dưới 50 điểm<br/>đánh id theo kích thước giảm dần"]
    end
    SP --> MG
    MK --> MG
```

Stage ⑦ và ⑧ được trình bày ở mục 2 và 3.

### 1.4 Quản lý GPU theo thời gian

```mermaid
gantt
    title Model trên GPU trong một job (minh hoạ thứ tự, không theo tỉ lệ)
    dateFormat X
    axisFormat %s
    section Model tạm
    DA3            :0, 2
    GeoCalib       :3, 4
    SAM2           :5, 7
    section Model thường trú
    SigLIP2 (nạp lần đầu, giữ lại)          :8, 12
    Qwen3-VL (nạp lần đầu, giữ lại)         :9, 12
    Qwen3-Embedding (nạp lần đầu, giữ lại)  :10, 12
```

Model tạm được giải phóng trong `finally` (kể cả khi lỗi). Model thường trú được dùng chung với API Query, có lock khi nạp; lock của Qwen3-VL được giữ trong suốt một lần generate, vì Query và Captioning có thể gọi nó từ hai thread khác nhau.

---

## 2. Instance Embedding đa góc nhìn (Stage ⑦)

### 2.1 Mục tiêu và ý tưởng

Mỗi Instance 3D cần **một vector** $\mathbf{e}_i$ trong không gian chung ảnh–văn bản của SigLIP2, để một câu văn bản bất kỳ so sánh được với nó bằng tích vô hướng. SigLIP2 chỉ hiểu ảnh 2D, nên ta phải chọn những góc nhìn tốt nhất của vật, cắt đúng vùng ảnh chứa vật và gộp các vector lại.

Ba thách thức và cách giải quyết:

| Thách thức | Giải pháp |
|---|---|
| Vật bị che khuất ở nhiều View | Kiểm tra độ sâu khi chiếu điểm (z-test) |
| Đám mây điểm thưa, chiếu xuống thành các chấm rời rạc | Splat mỗi điểm thành hình vuông có bán kính theo độ sâu |
| Vật nhỏ cần ngữ cảnh, nhưng ngữ cảnh làm lẫn sang vật bên cạnh | Kết hợp crop có ngữ cảnh và crop chỉ có vật, trọng số 0.5 / 0.5 |

### 2.2 Sơ đồ thuật toán

```mermaid
flowchart TD
    A[/"Instance i: tập điểm P_i"/] --> B["Với mọi View k:<br/>chiếu P_i vào ảnh"]
    B --> C{"z dương, (u,v) trong ảnh,<br/>abs(z − D_k) ≤ 5% · D_k ?"}
    C -- không --> X["bỏ điểm"]
    C -- có --> D["điểm hiển thị (u, v, z)"]
    D --> E["n_k = số điểm hiển thị trong View k"]
    E --> F["Chọn ≤5 View có n_k lớn nhất,<br/>n_k ≥ 30"]
    F --> G{"Có View nào?"}
    G -- không --> DROP["Loại Instance: ℓ_j ← −1"]
    G -- có --> H["Bán kính splat r = ceil(s·f / 2z) ∈ [1, 12]"]
    H --> I["Mask nhị phân M_ik<br/>bằng summed-area table"]
    I --> J["Scale (u,v) và M lên ảnh gốc"]
    J --> K1["Crop ngữ cảnh 10%"]
    J --> K2["Crop ngữ cảnh 40%"]
    J --> K3["Crop có mask 10%<br/>nền xám 127"]
    K1 & K2 --> L1["SigLIP2 → trung bình → e_ctx"]
    K3 --> L2["SigLIP2 → trung bình → e_mask"]
    L1 & L2 --> M["e_i = norm(0.5·e_mask + 0.5·e_ctx)"]
```

### 2.3 Bước 1 — Chiếu điểm và kiểm tra hiển thị (`_visible`)

Đổi điểm sang hệ camera của View $k$ (world→camera $=T_k^{-1}$):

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

### 2.4 Bước 2 — Chọn View (`select_views`)

Gọi $n_{ik}$ là số điểm của Instance $i$ nhìn thấy trong View $k$. Tập View được chọn:

$$
\mathcal{V}_i = \operatorname{top\text{-}5}_k\; n_{ik}\quad\text{với điều kiện } n_{ik}\ge 30
$$

(sắp xếp ổn định, hoà thì theo thứ tự View). Số điểm nhìn thấy là đại diện đơn giản cho “View này thấy vật rõ và đầy đủ”: vừa phản ánh vật không bị che, vừa phản ánh vật chiếm diện tích lớn trong khung hình. Nếu $\mathcal{V}_i=\varnothing$, Instance bị loại khỏi kết quả và toàn bộ điểm của nó được gán $\ell_j=-1$.

### 2.5 Bước 3 — Splat và dựng mask (`splat_radius`, `instance_mask`)

Hai điểm cạnh nhau cách nhau khoảng $s$ = kích thước voxel fusion = 2 cm. Ở độ sâu $Z$, khoảng cách đó chiếu xuống ảnh dài $s f / Z$ pixel. Mỗi điểm được vẽ thành hình vuông bán kính bằng nửa khoảng cách này, để các hình vuông kề nhau phủ kín bề mặt:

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

### 2.6 Bước 4 — Crop đa tỉ lệ trên ảnh gốc (`photo_pixels`, `crop_box`)

DA3 làm việc ở độ phân giải nhỏ (cạnh dài 504), còn crop được cắt từ **ảnh gốc độ phân giải đầy đủ** để SigLIP2 thấy chi tiết. Toạ độ được scale theo $s_x = W_{\text{gốc}}/W$, $s_y = H_{\text{gốc}}/H$; mask được resize bilinear lên kích thước ảnh gốc.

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
| $x^{(1)}_{ik}$ | 0.1 | Ảnh gốc | Vật + một chút xung quanh |
| $x^{(2)}_{ik}$ | 0.4 | Ảnh gốc | Ngữ cảnh rộng (giúp nhận ra vật nhỏ như cốc, điều khiển) |
| $x^{(m)}_{ik}$ | 0.1 | Pixel ngoài $M_{ik}$ tô xám $(127,127,127)$ | Chỉ có vật, không lẫn vật bên cạnh |

### 2.7 Bước 5 — Mã hoá và gộp (`embed_instances`)

Tất cả crop của mọi Instance được SigLIP2 mã hoá theo batch 64; mỗi vector đã chuẩn hoá L2: $\phi(x)=\widehat{\text{SigLIP2}_{\text{img}}(x)}$.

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

**Độ phức tạp.** Lập kế hoạch: $O(N_{\text{inst}}\cdot N_{\text{view}}\cdot |\mathcal{P}_i|)$ phép chiếu (vector hoá bằng numpy). Mã hoá: tối đa $15\,N_{\text{inst}}$ ảnh qua SigLIP2. Mỗi ảnh gốc chỉ được mở một lần cho mọi Instance dùng nó (duyệt theo View, không theo Instance).

### 2.8 Ý cho slide

- Chiếu 3D→2D có **kiểm tra che khuất** bằng depth, sai số tương đối 5%.
- **Splat thích nghi theo độ sâu** + summed-area table: dựng mask liền từ điểm thưa trong thời gian tuyến tính.
- **3 crop / View × 5 View**: hai crop ngữ cảnh và một crop chỉ có vật, gộp với trọng số 50/50.
- Kế hoạch View được **dùng lại** cho Captioning: hai kênh mô tả cùng nhìn một tập View nhất quán.

---

## 3. Captioning có cấu trúc theo Aspect (Stage ⑧)

### 3.1 Mục tiêu và ý tưởng

Embedding ảnh mạnh về hình thức nhưng yếu với những câu hỏi về **công dụng** (“chỗ để ngồi”), **chất liệu** (“đồ bằng gỗ”) hay **tên gọi khác** (“couch” và “sofa”). Kênh thứ hai biến mỗi Instance thành **văn bản có cấu trúc**: VLM viết riêng từng khía cạnh của vật, mỗi khía cạnh được nhúng thành một vector riêng. Khi truy vấn, Query chỉ được so với đúng khía cạnh mà nó hỏi tới.

### 3.2 Sơ đồ tổng thể

```mermaid
flowchart TD
    P[/"ViewPlans từ Stage ⑦"/] --> V["Lấy 3 View tốt nhất của Instance i"]
    V --> BC["boxed_crop cho mỗi View"]
    subgraph VP["Visual prompting"]
        BC --> c1["crop nới 60% (ngữ cảnh)"]
        c1 --> c2["nền ngoài mask: độ sáng × 0.35"]
        c2 --> c3["vẽ khung đỏ quanh bbox chặt"]
        c3 --> c4["resize ≤ 448×448 px"]
    end
    c4 --> Q["Qwen3-VL-8B: 3 ảnh + CAPTION_PROMPT"]
    G["CAPTION_SCHEMA → xgrammar<br/>grammar biên dịch 1 lần"] --> LP["LogitsProcessor mới mỗi lần generate"]
    LP --> Q
    Q --> J["JSON hợp lệ theo schema<br/>(greedy, ≤ 11 619 token)"]
    J --> PC["parse_caption: kiểm tra lần 2,<br/>tự sinh identity nếu rỗng"]
    PC --> CAP[/"Caption{name, synonyms, identity,<br/>appearance, material, use}"/]
    CAP --> E["Qwen3-Embedding-0.6B<br/>mỗi Aspect không rỗng → 1 vector"]
    E --> T[/"c_i,a, lưu thành tensor (N, 4, D')"/]
```

### 3.3 Visual prompting (`boxed_crop`)

VLM cần biết **chính xác vật nào** đang được hỏi, trong khi vẫn thấy đủ ngữ cảnh để gọi đúng tên. Ba kỹ thuật được kết hợp:

1. **Crop rộng** ($\alpha=0.6$): giữ ngữ cảnh (một cái “hộp” trên bàn làm việc khác một cái “hộp” trong bếp).
2. **Làm tối nền:** với mask mềm $\tilde M\in[0,1]$ (mask đã resize bilinear),
   $$I'(\mathbf{x}) = \tilde M(\mathbf{x})\, I(\mathbf{x}) + \bigl(1-\tilde M(\mathbf{x})\bigr)\,\operatorname{round}\bigl(\beta\, I(\mathbf{x})\bigr),\qquad \beta = 0.35$$
   Vật giữ nguyên độ sáng, mọi thứ khác tối đi nhưng vẫn nhìn thấy được.
3. **Khung đỏ** $(255,0,0)$ quanh bbox chặt ($\alpha=0$) của các pixel hiển thị, độ dày $\max\bigl(2,\operatorname{round}(\max(w,h)/150)\bigr)$ pixel.

Mỗi Instance dùng 3 View đầu tiên của kế hoạch, theo thứ hạng độ hiển thị. Ảnh được thu nhỏ sao cho $w\cdot h\le 448^2$, giữ tỉ lệ, để giới hạn số token hình ảnh của Qwen3-VL.

**Prompt** (`CAPTION_PROMPT`) giải thích quy ước hình ảnh và đưa ra hai quy tắc quan trọng:
- Vật là phần sáng bên trong khung đỏ; phần tối là vật khác, kể cả khi nằm trong khung.
- Nếu phần sáng là một **bề mặt** (sàn, tường, trần) thì vật chính là bề mặt đó, không phải thứ đặt trên nó. Quy tắc này xử lý lỗi thường gặp: VLM mô tả cái bàn khi được hỏi về sàn nhà bên dưới.

### 3.4 Schema đầu ra

```mermaid
classDiagram
    class Caption {
        +str name
        +list synonyms
        +str identity
        +str appearance
        +str material
        +str use
    }
    class EmbeddedCaption {
        +Caption caption
        +dict embeddings
    }
    class Instance {
        +int instance_id
        +vec3 centroid
        +vec3 bbox_min
        +vec3 bbox_max
        +vector embedding
        +Caption caption
        +dict caption_embeddings
    }
    EmbeddedCaption --> Caption
    Instance --> Caption
```

Giới hạn của schema: `name` 1–40 ký tự; `synonyms` tối đa 3 phần tử, mỗi phần tử ≤ 40 ký tự; mỗi Aspect ≤ 200 ký tự (`identity`: vật là gì và còn gọi là gì; `appearance`: màu, hình dạng, kích thước; `material`: chất liệu, các bộ phận; `use`: dùng để làm gì). Mọi khoá đều bắt buộc, không được có khoá thừa (`additionalProperties: false`). Một Aspect được để chuỗi rỗng nếu ảnh không cho thấy khía cạnh đó, ví dụ không nhìn ra chất liệu. Cách này tốt hơn việc ép VLM bịa ra thông tin.

### 3.5 Schema-forced generation (constrained decoding)

Ở mỗi bước sinh token $t$, Qwen3-VL cho ra logits $\mathbf{z}_t\in\mathbb{R}^{|\mathcal{V}|}$. xgrammar duy trì trạng thái của một automaton đẩy xuống (pushdown automaton) biên dịch từ JSON Schema, và tính tập token hợp lệ $\mathcal{V}_t^{\text{ok}}$ (những token mà sau khi nối vào vẫn còn là tiền tố của một JSON đúng schema):

$$
\tilde z_{t,v} = \begin{cases} z_{t,v} & v\in \mathcal{V}_t^{\text{ok}} \\ -\infty & \text{ngược lại}\end{cases},
\qquad
y_t = \arg\max_v \tilde z_{t,v}\quad(\text{greedy})
$$

```mermaid
flowchart LR
    A["prompt + ảnh"] --> B["Qwen3-VL: logits z_t"]
    B --> C["xgrammar: mask token<br/>không hợp lệ → −∞"]
    C --> D["argmax → token y_t"]
    D --> E["cập nhật trạng thái grammar"]
    E --> F{"JSON đã đóng<br/>hoặc hết ngân sách?"}
    F -- chưa --> B
    F -- rồi --> G["chuỗi JSON"]
```

Hệ quả: **đầu ra luôn đúng cú pháp và đúng cấu trúc** (đủ khoá, đúng kiểu, độ dài trong giới hạn), không cần sinh lại hay sửa JSON bằng regex.

**Các chi tiết kỹ thuật:**

- Grammar được biên dịch **một lần** và cache theo nội dung schema; `LogitsProcessor` giữ trạng thái nên phải tạo mới cho mỗi lần generate.
- Kích thước vocabulary $|\mathcal{V}|$ lấy theo **lớp output** của model, không theo tokenizer (Qwen đệm thêm hàng vào ma trận embedding).
- `any_whitespace=False`: nếu cho phép khoảng trắng tuỳ ý giữa các token JSON, model có thể sinh khoảng trắng mãi mà vẫn hợp lệ, và không ngân sách nào đủ để JSON đóng lại.
- **Ngân sách token được suy ra từ schema**, không chọn tay:

$$
T_{\max} = \underbrace{|\text{JSON khung rỗng}|}_{99} + \underbrace{12}_{\text{token/ký tự, xấu nhất}}\times\bigl(\underbrace{40\times(1+3)}_{\text{name + synonyms}} + \underbrace{200\times 4}_{\text{4 Aspect}}\bigr) = 99 + 12\times 960 = 11\,619
$$

  Hệ số 12 token/ký tự là trường hợp xấu nhất: một ký tự ngoài BMP bị escape thành cặp surrogate `\uXXXX\uXXXX`. Với ngân sách này, một reply đúng schema luôn có đủ chỗ để đóng ngoặc. Trong thực tế reply ngắn hơn nhiều và dừng ngay khi JSON đóng.
- Greedy decoding (`do_sample=False`) cho kết quả **tái lập được**.

### 3.6 Kiểm tra lần hai và chuẩn hoá (`parse_caption`)

Dù decoding đã có ràng buộc, kết quả vẫn được kiểm tra lại: cắt từ `{` đầu tiên đến `}` cuối cùng, parse JSON, `name` phải khác rỗng, `synonyms` lấy tối đa 3 phần tử, mọi chuỗi được `strip`. Nếu `identity` rỗng thì sinh tự động từ tên:

> name = "sofa", synonyms = ["couch", "settee"] → *"A sofa, also called a couch or settee."*

Nhờ vậy mọi Instance **luôn có ít nhất một Aspect** để nhúng. Reply không dùng được làm job thất bại thay vì lặng lẽ bỏ qua Instance: một Instance không có Caption sẽ làm hỏng bộ lọc tên khi truy vấn.

### 3.7 Nhúng theo Aspect (`embed_descriptions`)

Với mỗi Instance $i$ và mỗi Aspect $a$ có mô tả không rỗng $d_{i,a}$:

$$
\mathbf{c}_{i,a} = \widehat{\mathbf{h}_{\text{last}}\bigl(\text{Qwen3Emb}(d_{i,a})\bigr)}
$$

(last-token pooling, tokenizer padding bên trái, tối đa 256 token). Văn bản tài liệu được nhúng **không có instruction**; Query được nhúng **có instruction**. Đây là thiết kế truy hồi bất đối xứng mà Qwen3-Embedding được huấn luyện:

$$
\mathbf{q}^{\text{cap}} = \widehat{\mathbf{h}_{\text{last}}\bigl(\text{Qwen3Emb}(\iota \,\Vert\, p)\bigr)}
$$

với $\iota$ = `Instruct: Given a description of an object in a scene, retrieve the caption of that object\nQuery:`.

**Lưu trữ.** `caption_embeddings.npy` có dạng $(N_{\text{inst}}, 4, D')$, mỗi hàng ứng với một Aspect theo **đúng thứ tự enum** `identity, appearance, material, use`; hàng toàn số 0 nghĩa là Aspect trống. Thứ tự này là một phần của định dạng lưu trữ, nên không được đổi.

### 3.8 Vì sao tách theo Aspect thay vì một câu mô tả dài?

| Một caption dài | Caption theo Aspect |
|---|---|
| Vector bị “pha loãng” bởi mọi thông tin | Mỗi vector tập trung vào một khía cạnh |
| Query “đồ bằng gỗ” bị nhiễu bởi phần màu sắc, công dụng | So khớp riêng với `material` |
| Không giải thích được vì sao khớp | Trả về **Aspect thắng** (`caption_aspect`) cho giao diện |
| Đầu ra tự do, khó kiểm soát | Schema bảo đảm cấu trúc, độ dài và tên gọi khác |

### 3.9 Ý cho slide

- **Visual prompt 3 lớp:** crop ngữ cảnh, làm tối nền, khung đỏ.
- **Caption = JSON 6 trường**, được ép bằng grammar ngay lúc decode, nên luôn hợp lệ.
- **Ngân sách token chứng minh được** từ schema (11 619).
- **4 vector / Instance**, nhúng bất đối xứng (Query có instruction, tài liệu thì không).

---

## 4. Hybrid Ranking và Spatial Reasoning

### 4.1 Luồng trả lời một Query (`answer_query`)

```mermaid
flowchart TD
    T[/"Query text, ví dụ: cái đèn gần sofa"/] --> P["VLMQueryParser<br/>Qwen3-VL + PARSE_SCHEMA"]
    P --> OK{"Parse hợp lệ?"}
    OK -- "QueryParseError" --> PL1["Plain Query<br/>phrase = toàn bộ câu, không Aspect"]
    OK -- có --> C{"Có constraint?"}
    C -- không --> M{"Nhiều object?"}
    M -- có --> PL1
    M -- không --> PL2["Plain Query<br/>phrase + aspects của target"]
    C -- có --> SQ["run_spatial_query"]
    SQ --> Z{"Điểm Relation<br/>tốt nhất dương?"}
    Z -- không --> PL2
    Z -- có --> RES1["Matches + anchors<br/>relations_applied = true"]
    PL1 --> HR["run_query, score ratio 0.5"]
    PL2 --> HR
    HR --> RES2["Matches<br/>relations_applied = false"]
```

Ví dụ đầu ra của parser cho “cái đèn gần sofa”:

```json
{
  "objects": [
    {"id": "a", "phrase": "lamp", "aspects": ["identity"]},
    {"id": "b", "phrase": "sofa", "aspects": ["identity"]}
  ],
  "target": "a",
  "constraints": [{"relation": "near", "subject": "a", "anchors": ["b"]}],
  "unsupported": []
}
```

Câu tiếng Việt được chuyển thành phrase tiếng Anh, là ngôn ngữ của Caption và của SigLIP2. Parser dùng cùng cơ chế schema-forced generation như ở mục 3.5, sau đó kiểm tra ngữ nghĩa (target phải tồn tại, đúng số anchor theo Relation, không tự làm anchor của mình…).

### 4.2 Hybrid Ranking (`run_query`)

Đầu vào: phrase $p$, tập Aspect được hỏi $A_p\subseteq\mathcal{A}$, các Instance $i=1..n$ của Scene.

```mermaid
flowchart LR
    p[/"phrase p, aspects A_p"/] --> T1["SigLIP2 text<br/>q_img"]
    p --> T2["Qwen3-Emb query<br/>q_cap"]
    T1 --> S1["s_img(i) = e_i · q_img"]
    T2 --> S2["s_cap(i) = max_a c_i,a · q_cap"]
    S1 --> Z1["z-score trong Scene"]
    S2 --> Z2["z-score trong Scene"]
    Z1 & Z2 --> F["fused = trung bình"]
    F --> O["sắp xếp giảm dần"]
    O --> NF{"Bộ lọc tên"}
    NF --> R["score = fused / max fused"]
    R --> CUT{"score ≥ 0.5?<br/>(chỉ Plain Query)"}
    CUT --> OUT[/"Matches"/]
```

**(1) Điểm kênh ảnh.** Văn bản ngắn được bọc template giống cách SigLIP2 được huấn luyện:

$$
\tau(p) = \begin{cases}\texttt{lower}(\text{"This is a photo of } p\text{."}) & 1\le |\text{từ}(p)|\le 4\\ \texttt{lower}(p) & \text{ngược lại}\end{cases}
$$

$$
\mathbf{q}^{\text{img}} = \widehat{\text{SigLIP2}_{\text{text}}(\tau(p))}\ (\le 64\text{ token}),\qquad s^{\text{img}}_i = \mathbf{e}_i^{\top}\mathbf{q}^{\text{img}}
$$

**(2) Điểm kênh Caption, chọn Aspect tốt nhất.** Gọi $\mathcal{A}_i$ là các Aspect không rỗng của Instance $i$:

$$
\Omega_i = \begin{cases} A_p\cap\mathcal{A}_i & \text{nếu khác rỗng}\\ \mathcal{A}_i & \text{ngược lại}\end{cases},
\qquad
s^{\text{cap}}_i = \max_{a\in\Omega_i}\ \mathbf{c}_{i,a}^{\top}\mathbf{q}^{\text{cap}},
\qquad
a^*_i = \arg\max_{a\in\Omega_i}\ \mathbf{c}_{i,a}^{\top}\mathbf{q}^{\text{cap}}
$$

“ghế gỗ” (aspects = identity, material) chỉ được so với mô tả identity và material, không bị nhiễu bởi phần mô tả màu sắc hay công dụng.

**(3) Chuẩn hoá z-score trong Scene và hợp nhất.** Hai model có phân phối cosine khác nhau nên không cộng trực tiếp được. Mỗi kênh được chuẩn hoá trên chính các Instance của Scene (độ lệch chuẩn tổng thể):

$$
z(s)_i = \frac{s_i - \mu_s}{\sigma_s},\qquad \mu_s=\frac1n\sum_i s_i,\quad \sigma_s=\sqrt{\frac1n\sum_i (s_i-\mu_s)^2}
\quad(\text{nếu } \sigma_s<10^{-12}\text{ thì } z\equiv 0)
$$

$$
\boxed{\;f_i = \tfrac12\Bigl(z(s^{\text{img}})_i + z(s^{\text{cap}})_i\Bigr)\;}
$$

Thứ tự xếp hạng: $f_i$ giảm dần, hoà thì theo $s^{\text{img}}_i$ giảm dần, rồi theo id. Ý nghĩa của z-score: điều quan trọng không phải cosine tuyệt đối mà là **Instance này nổi bật đến mức nào so với phần còn lại của cảnh** theo từng kênh. Hai kênh có trọng số bằng nhau.

**(4) Bộ lọc tên (`is_semantic_match`).** Gọi $W(\cdot)$ là tập từ sau khi tách token `[a-z0-9]+`, bỏ stopword (a, the, of, object, thing…), bỏ từ một ký tự, và thêm dạng stem số nhiều (bỏ “-es” nếu từ dài hơn 3 ký tự, bỏ “-s” nếu dài hơn 2). Instance $i$ được giữ nếu:

$$
W(p)=\varnothing
\;\vee\; W(p)\cap W\bigl(\text{name}_i\cup\text{synonyms}_i\bigr)\neq\varnothing
\;\vee\; \exists a\in A_p\,(\text{hoặc }\mathcal{A}\text{ nếu }A_p=\varnothing):\ W(p)\cap W(d_{i,a})\ne\varnothing
\;\vee\; s^{\text{cap}}_i \ge 0.35
$$

Bộ lọc này chặn trường hợp “giống về hình ảnh nhưng sai loại vật” (ví dụ một cái ghế đôn bị SigLIP2 cho điểm cao khi tìm “bàn nhỏ”). Điều kiện cuối là lối thoát ngữ nghĩa cho từ đồng nghĩa không trùng chữ (“couch” với “sofa”).

**(5) Điểm tương đối và cắt.** Trên các Instance qua bộ lọc $\mathcal{K}$:

$$
\text{score}_i = \begin{cases} f_i / \max_{k\in\mathcal{K}} f_k & \max f > 10^{-12}\\ 1 & \text{ngược lại}\end{cases},
\qquad
\text{Plain Query giữ } \{i\in\mathcal{K} : \text{score}_i \ge 0.5\}
$$

**Không có top-k** (ADR 0001): số kết quả do mức liên quan quyết định, không do một hằng số đếm. Với 10 cái ghế, cả 10 đều có thể được trả về.

#### Ví dụ số

Query “red chair” (aspects = identity, appearance), Scene có 3 Instance:

| Instance | Caption | $s^{\text{img}}$ | $s^{\text{cap}}$ | $z_{\text{img}}$ | $z_{\text{cap}}$ | $f$ | Bộ lọc tên | score |
|---|---|---|---|---|---|---|---|---|
| 0 | red chair | 0.18 | 0.72 | 1.373 | 1.177 | **1.275** | ✓ (“chair”) | **1.00** ✓ |
| 1 | blue chair | 0.12 | 0.60 | −0.392 | 0.091 | −0.151 | ✓ (“chair”) | −0.12 ✗ |
| 2 | table, appearance “a red wooden table” | 0.10 | 0.45 | −0.981 | −1.268 | −1.124 | ✓ (“red” trong appearance) | −0.88 ✗ |

Kết quả: chỉ Instance 0. Ví dụ này cho thấy bộ lọc tên khá rộng (Instance 2 lọt qua nhờ chữ “red”); chính ngưỡng tỉ lệ điểm mới loại các ứng viên yếu.

### 4.3 Spatial Reasoning (`run_spatial_query`)

#### 4.3.1 Hệ toạ độ và đại lượng hình học

Sau Stage ③, trục **lên là $-Y$** và mặt phẳng ngang là **XZ**. Mỗi Instance được tóm tắt bằng centroid $\mathbf{m}$ và bbox $[\mathbf{b}^{\min},\mathbf{b}^{\max}]$ trong hệ này. Vì lên là $-Y$: “cao hơn” nghĩa là $y$ **nhỏ hơn**, đỉnh vật là $b^{\min}_y$, đáy vật là $b^{\max}_y$.

| Đại lượng | Công thức |
|---|---|
| Kích thước cảnh | $D = \bigl\lVert \max_i \mathbf{b}^{\max}_i - \min_i \mathbf{b}^{\min}_i\bigr\rVert$ |
| Khoảng cách hai hộp | $\operatorname{gap}(a,b) = \bigl\lVert \max\bigl(0,\ \mathbf{b}^{\min}_a-\mathbf{b}^{\max}_b,\ \mathbf{b}^{\min}_b-\mathbf{b}^{\max}_a\bigr)\bigr\rVert$ (0 nếu chạm/giao) |
| Khoảng cách hình chiếu ngang | $\operatorname{gap}_{xz}(a,b)$: như trên nhưng chỉ trên hai trục X, Z |
| Tỉ lệ chồng hình chiếu | $\operatorname{share}(a,b) = \min\Bigl(1,\ \dfrac{\operatorname{area}(\text{fp}_a\cap\text{fp}_b)}{\min(\operatorname{area}\,\text{fp}_a,\ \operatorname{area}\,\text{fp}_b)}\Bigr)$ |
| Hàm suy giảm | $\varphi(d, L) = \begin{cases}1 & d\le 0\\ \exp\!\bigl(-d/(\gamma L)\bigr) & d>0\end{cases},\ \gamma = 0.1$ |

Mọi khoảng cách đều **tương đối với kích thước cảnh $D$**: “gần” trong một căn phòng 5 m khác với trong một hội trường 30 m, và depth của DA3 có thể sai lệch về thang đo. $\varphi$ giảm còn $e^{-1}\approx 0.37$ khi khoảng cách bằng 10% kích thước cảnh.

#### 4.3.2 Hàm điểm của 13 Relation (đều nằm trong $[0,1]$)

**Nhóm metric** (subject $s$, anchor $a$):

$$
\begin{aligned}
\text{near}(s,a) &= \varphi\bigl(\operatorname{gap}(s,a),\,D\bigr)\\
\text{far\_from}(s,a) &= 1-\text{near}(s,a)\\
\text{above}(s,a) &= \mathbb{1}\bigl[m_{s,y} < m_{a,y}\bigr]\cdot\varphi\bigl(\operatorname{gap}_{xz}(s,a),\,D\bigr)\\
\text{below}(s,a) &= \text{above}(a,s)\\
\text{on}(s,a) &= \text{above}(s,a)\cdot\operatorname{share}(s,a)\cdot\varphi\bigl(\lvert b^{\max}_{s,y}-b^{\min}_{a,y}\rvert,\,D\bigr)\\
\text{under}(s,a) &= \text{on}(a,s)\\
\text{between}(s,a_1,a_2) &= \varphi\bigl(\lVert \mathbf{m}_s - \operatorname{proj}_{[\mathbf{m}_{a_1},\mathbf{m}_{a_2}]}(\mathbf{m}_s)\rVert,\ \lVert\mathbf{m}_{a_2}-\mathbf{m}_{a_1}\rVert\bigr)
\end{aligned}
$$

Diễn giải:
- **above**: tâm subject phải cao hơn tâm anchor; điểm giảm khi hai vật lệch nhau theo phương ngang.
- **on** = above × hình chiếu chồng lên nhau × **đáy subject sát đỉnh anchor** ($b^{\max}_{s,y}$ là đáy subject, $b^{\min}_{a,y}$ là đỉnh anchor). Cái cốc trên bàn có cả ba thừa số gần 1; cái đèn treo phía trên bàn có thừa số tiếp xúc nhỏ.
- **between**: chiếu tâm subject lên đoạn nối hai anchor, $t=\operatorname{clip}\bigl(\frac{(\mathbf{m}_s-\mathbf{m}_{a_1})\cdot(\mathbf{m}_{a_2}-\mathbf{m}_{a_1})}{\lVert\mathbf{m}_{a_2}-\mathbf{m}_{a_1}\rVert^2},0,1\bigr)$; thang đo là độ dài đoạn, không phải $D$.

**Nhóm so sánh** (xếp hạng trong tập ứng viên $\mathcal{S}$ của chính subject). Với độ đo $g$:

$$
\operatorname{rank\_score}(s;\mathcal{S},g) = 1 - \frac{\operatorname{idx}\bigl(g(s)\bigr)}{|U|-1},\qquad U = \operatorname{sort}\bigl(\{g(c):c\in\mathcal{S}\}\cup\{g(s)\}\bigr)
$$

(giá trị trùng gộp làm một; nếu $|U|=1$ thì điểm là 1).

| Relation | $g$ | Thứ tự |
|---|---|---|
| nearest_to($a$) | $\operatorname{gap}(c,a)$ | tăng dần |
| farthest_from($a$) | $\operatorname{gap}(c,a)$ | giảm dần |
| largest / smallest | thể tích bbox | giảm / tăng |
| tallest | chiều cao bbox $b^{\max}_y-b^{\min}_y$ | giảm dần |
| lowest | $-b^{\max}_y$ (độ cao của đáy) | tăng dần |

Nhóm này cho điểm theo **thứ hạng**, không theo khoảng cách tuyệt đối: “cái ghế gần cửa nhất” luôn có đúng một đáp án điểm 1, kể cả khi mọi ghế đều xa cửa.

#### 4.3.3 Thuật toán và bộ giải ràng buộc

```mermaid
flowchart TD
    PQ[/"ParsedQuery: objects, target, constraints"/] --> RK["Rank mỗi phrase khác nhau một lần<br/>bằng Hybrid Ranking (không cắt score ratio)"]
    RK --> TG["Ứng viên target:<br/>MỌI Instance qua bộ lọc tên"]
    RK --> AN["Ứng viên anchor:<br/>top 5 → lọc biên"]
    AN --> MG{"s_img ≥ max − 0.05<br/>HOẶC s_cap ≥ max − 0.1"}
    TG --> SV
    MG --> SV["solve: duyệt tích Descartes<br/>các ứng viên, bỏ tổ hợp trùng Instance"]
    SV --> SC["điểm tổ hợp = tích điểm<br/>mọi constraint"]
    SC --> BEST["mỗi target giữ tổ hợp tốt nhất<br/>(nhớ anchor tương ứng)"]
    BEST --> SORT["sắp theo điểm,<br/>hoà → thứ hạng phrase"]
    SORT --> Z{"điểm tốt nhất dương?"}
    Z -- không --> FB["→ Plain Query"]
    Z -- có --> CUT["giữ điểm ≥ 0.5 × tốt nhất"]
    CUT --> OUT[/"Matches + anchors"/]
```

Hình thức hoá: với các object $o\in O$ ($|O|\le 4$), tập ứng viên $\mathcal{S}_o$, ràng buộc $\{(\rho_c, s_c, \mathbf{a}_c)\}_{c=1}^{m}$ ($m\le4$). Một **phép gán** là ánh xạ đơn ánh $\pi: O\to$ Instance với $\pi(o)\in\mathcal{S}_o$.

$$
\operatorname{Score}(\pi) = \prod_{c=1}^{m} \rho_c\bigl(\pi(s_c),\ \pi(\mathbf{a}_c)\bigr)
$$

$$
\operatorname{Score}^*(t) = \max_{\pi:\ \pi(\text{target})=t}\ \operatorname{Score}(\pi),
\qquad
\text{kết quả} = \Bigl\{t : \operatorname{Score}^*(t) \ge 0.5\cdot\max_{t'}\operatorname{Score}^*(t')\Bigr\}
$$

Lý do chọn **tích**: đây là phép AND mềm. Một ràng buộc bằng 0 sẽ loại cả tổ hợp, và mọi ràng buộc đều phải được thoả cùng lúc.

**Bất đối xứng giữa target và anchor**, là quyết định thiết kế chính (ADR 0001):
- **Target không giới hạn:** cái đèn đúng quan hệ “gần sofa” có thể có điểm phrase thấp hơn những cái đèn khác. Nếu chỉ lấy top-5 theo phrase thì nó bị bỏ trước khi được chấm quan hệ.
- **Anchor có giới hạn (top 5 + biên):** anchor chỉ là mốc. Biên $0.05$ / $0.1$ loại các ứng viên yếu rõ rệt (một cái gối bị nhận nhầm là “sofa”), và luôn giữ lại ít nhất ứng viên tốt nhất.

**Độ phức tạp:** $O\bigl(|\mathcal{S}_{\text{target}}|\cdot 5^{|O|-1}\cdot m\bigr)$, với $|O|\le4$ thì tối đa $125\,|\mathcal{S}_{\text{target}}|$ tổ hợp. Duyệt vét cạn cho lời giải **tối ưu toàn cục** mà vẫn chạy nhanh vì không gian nhỏ.

**Suy biến an toàn:** nếu không tổ hợp nào có điểm dương (ví dụ trong cảnh không có sofa nào gần đèn), hệ thống trả lời như Plain Query với phrase của target và đặt `relations_applied=false` để giao diện báo cho người dùng.

#### Ví dụ số

“the lamp near the sofa”, kích thước cảnh $D=8$ m, $\gamma D = 0.8$ m. Một sofa (anchor duy nhất qua biên), hai đèn:

| Đèn | $\operatorname{gap}(\text{đèn},\text{sofa})$ | $\text{near}=e^{-\text{gap}/0.8}$ | Ngưỡng $0.5\times0.779=0.389$ |
|---|---|---|---|
| A | 0.2 m | **0.779** | ✓ |
| B | 2.5 m | 0.044 | ✗ |

Chỉ đèn A được trả về, kèm anchor là sofa để viewer tô cùng.

### 4.4 Tổng hợp đầu ra

| Trường | Ý nghĩa |
|---|---|
| `score` | Plain: $f_i/\max f$; Spatial: $\operatorname{Score}^*(t)$. Dùng làm vị trí trên thang màu heatmap |
| `image_score`, `caption_score`, `caption_aspect` | $s^{\text{img}}_i$, $s^{\text{cap}}_i$, $a^*_i$: giải thích vì sao khớp |
| `anchors` | Các Instance làm mốc trong phép gán tốt nhất |
| `relations_stated` / `relations_applied` | Query có nêu quan hệ không / quan hệ có được áp dụng không |
| `unsupported` | Phần câu không biểu diễn được (trái/phải, phủ định, đếm…) |
| `parse_failed` | Parser thất bại, hệ thống đã dùng toàn bộ câu như một phrase |

### 4.5 Ý cho slide

- **Hai kênh, một thang:** SigLIP2 (hình thức) + Caption theo Aspect (ngữ nghĩa), hợp nhất bằng z-score trong Scene.
- **Bộ lọc tên** chống nhầm loại vật; **tỉ lệ điểm 0.5** thay cho top-k.
- **13 Relation, điểm trong [0,1], tương đối với kích thước cảnh**; nhóm so sánh dùng thứ hạng.
- **Bộ giải vét cạn có giới hạn:** tích các ràng buộc, tối ưu toàn cục, target không giới hạn, anchor top-5 + biên.
- **Luôn có câu trả lời:** parse lỗi hoặc quan hệ không thoả → Plain Query, kèm cờ giải thích.

---

## 5. Câu hỏi hội đồng có thể đặt ra (gợi ý trả lời)

| Câu hỏi | Ý trả lời |
|---|---|
| Vì sao cần hai kênh, không dùng mỗi SigLIP2? | SigLIP2 mạnh về hình thức nhưng yếu với công dụng, chất liệu, tên gọi khác; Caption theo Aspect bù phần đó. z-score cho phép hợp nhất hai thang khác nhau mà không cần tinh chỉnh. |
| Vì sao không dùng top-k? | Số lượng không nói lên mức liên quan (ADR 0001): 10 cái ghế thì phải trả về 10. Thay bằng bộ lọc tên + tỉ lệ điểm. |
| Constrained decoding có làm giảm chất lượng không? | Grammar chỉ loại các token làm JSON sai; trong những token còn lại, model vẫn chọn theo phân phối của nó. Đổi lại không bao giờ phải sinh lại vì JSON hỏng. |
| Spatial phụ thuộc vào gì? | Bbox và hướng trọng lực. Nếu các View không đồng thuận về hướng lên, cảnh không được xoay và hệ thống báo cho người dùng. Bbox căn theo trục là một xấp xỉ. |
| Vì sao khoảng cách tương đối với kích thước cảnh? | Thang đo của depth ước lượng có thể lệch, và “gần” phụ thuộc kích thước không gian. |
| Các hằng số (0.5, 0.35, 0.1…) lấy từ đâu? | Chọn theo kinh nghiệm, chưa được đo trên benchmark. Đây là hạn chế và là hướng phát triển (đánh giá trên ScanNet / ScanRefer). |
| Vì sao không xử lý trái/phải? | Trái/phải phụ thuộc góc nhìn của người nói, mà Query không cho biết góc nhìn. Hệ thống tách các phần này vào `unsupported` thay vì đoán. |
