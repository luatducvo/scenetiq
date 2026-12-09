# Kịch bản Thuyết trình Bảo vệ NCKH – SceneTIQ (Chuẩn 3-3-3)

> **Quy tắc 3-3-3 cho bài nói:**
> - **3 Chặng lớn:** (1) Vấn đề & Mục tiêu → (2) Kiến trúc & Demo → (3) Thực nghiệm & Kết luận.
> - **3 Ý cốt lõi mỗi slide:** Không đọc văn xuôi — chỉ nhớ đúng 3 ý ngắn để nói tự nhiên.
> - **3 Giây chuyển ý & 3 Nguyên tắc trung thực:** Chuyển mạch rõ ràng, nói đúng phạm vi dữ liệu, không phóng đại.

---

## 0. Bản đồ 3-3-3 toàn bài (~15 phút | bản rút gọn 10 phút ở cuối)

| Chặng | Slide | 3 Ý cốt lõi cần đọng lại | Thời lượng |
| --- | --- | --- | --- |
| **Chặng 1: WHY**<br>Vấn đề & Mục tiêu | 1–8 | 1. Bài toán: từ Uncalibrated RGB → hỏi đáp không gian 3D tự nhiên.<br>2. Khoảng trống: hệ thống cũ cần RGB-D/LiDAR, Closed-vocabulary.<br>3. Đóng góp: tập trung ở **Grounding Layer & Query Engine** (Zero-shot). | ~4:30 |
| **Chặng 2: HOW**<br>Giải pháp & Demo | 9–17 | 1. Kiến trúc **3 Layers · 7 Stages** tách biệt, thay thế được 2 tầng đầu.<br>2. Grounding 2 kênh (**Image + 4-Aspect Caption**) + **3D Spatial Solver (21 relations)**.<br>3. Demo end-to-end trên **Web 3D Viewer** (VI/EN + từ chối Absent object). | ~6:30 |
| **Chặng 3: WHAT**<br>Kết quả & Kết luận | 18–25 | 1. Đánh giá riêng từng tầng: ATE `5.1 cm` (4 cảnh), AP50 `19.8` (4 cảnh), Grounding `50.0%` (10 cảnh), ScanRefer `44.5%` (5 cảnh).<br>2. Nút thắt rõ ràng: **RGB-only Instance Segmentation** (`AP50 19.8`).<br>3. Hướng tới: nâng cấp Perception, mở rộng benchmark (Nr3D, Multi3DRefer), thêm Counting. | ~4:30 |

### 3 Nguyên tắc trung thực bắt buộc khi trình bày
1. **Nói số luôn kèm phạm vi:** ATE `5.1 cm` và AP50 `19.8` đo trên **4 cảnh**; Grounding đo trên **GT instances** (10 cảnh ScanNet++, 5 cảnh ScanNet), **ranking-only** (chưa gồm VLM reranking).
2. **Không dùng từ phóng đại:** Tránh *“vượt trội”, “tốt nhất”, “tối ưu”, “SOTA”*; mọi số của công trình khác (kể cả ISBNet) chỉ nêu làm **mốc tham chiếu**.
3. **Thẳng thắn phần chưa đo:** Chưa benchmark tiếng Việt, chưa đo Nr3D / Multi3DRefer / câu hỏi do người viết; không dùng Bảng 3.3 vs Bảng 3.10 để chứng minh cải tiến P1–P4.

---

## CHẶNG 1: VẤN ĐỀ & MỤC TIÊU (Slide 1–8 · ~4:30)

### Slide 1–3. Mở đầu & Mục lục (0:40)
- **Chào hỏi:** Kính chào Hội đồng. Em là Võ Đức Luật, đại diện nhóm cùng bạn Trần Duy Khải, dưới sự hướng dẫn của TS. Đặng Việt Hùng, xin trình bày đề tài **SceneTIQ**.
- **1 câu định vị:** Hệ thống nhận thức và suy luận không gian 3D với **Open-Vocabulary**, đi thẳng từ ảnh chụp thường đến câu trả lời bằng ngôn ngữ tự nhiên.
- **Lộ trình 3 chặng:** Em xin trình bày qua 3 phần chính: (1) Vấn đề & Mục tiêu, (2) Phương pháp & Demo, (3) Thực nghiệm & Kết luận.

### Slide 4. Đặt vấn đề (0:50)
1. **Nhu cầu thực tế:** Chụp vài chục ảnh phòng bằng điện thoại rồi hỏi trực tiếp: *“Cái đèn gần ghế sofa ở đâu?”* — ứng dụng cho quản lý tài sản, nội thất, Service Robot.
2. **3 Hạn chế hiện nay:** Phụ thuộc phần cứng đắt tiền (RGB-D, LiDAR, camera pose); chỉ nhận **Closed-vocabulary**; chưa hiểu **Attribute & Spatial relation**.
3. **Hướng của SceneTIQ:** Đầu vào chỉ cần **Uncalibrated RGB** → dựng **3D Scene + Instance** → truy vấn bằng **Natural language**.

### Slide 5. Mục tiêu & Phạm vi (0:50)
1. **Mục tiêu trọn vòng:** Ảnh RGB thường → Metric 3D scene → Class-agnostic 3D instance → Query Việt/Anh trên **Web 3D Viewer**.
2. **4 nhóm Query hỗ trợ:** (A) **Semantic** (kể cả từ chối **Absent object**), (B) **Attribute**, (C) **Spatial relation**, (D) **Multi-constraint**.
3. **Phạm vi rõ ràng:** **Static indoor scene**, chạy **Zero-shot** (không huấn luyện lại); chưa xét **Negation** và **Counting**.

### Slide 6–7. Nghiên cứu liên quan & Khoảng trống (1:00)
1. **3D Reconstruction:** SfM chậm, thiếu metric scale, hệ trục tuỳ ý → SceneTIQ dùng **DA3** (metric depth + pose) + **Auto Gravity Alignment**.
2. **Zero-shot 3D Instance:** Các hướng cũ phụ thuộc GT mesh & RGB-D → SceneTIQ dùng **SAM 2** trên ảnh RGB + **Multi-view MaskClustering**.
3. **3D Visual Grounding:** 1 kênh ảnh dễ nhầm nghĩa, LLM đoán toạ độ kém → SceneTIQ dùng **Hybrid (Image + 4-Aspect Caption)** + **3D Geometric Spatial Solver**.

### Slide 8. Nền tảng công nghệ & Đóng góp (0:45)
1. **Nhóm A — Pretrained Models (kế thừa):** DA3, GeoCalib, SAM 2, SigLIP2, Qwen3-VL, Qwen3-Embedding.
2. **Nhóm B — Tích hợp & mở rộng:** Cài đặt lại **MaskClustering** chạy trực tiếp trên Point Cloud.
3. **Nhóm C — Đóng góp chính của nhóm:** **Gravity Alignment**, **Multi-view Embedding**, **4-Aspect Captioning**, **Query Engine** và **Web 3D Viewer**.

---

## CHẶNG 2: PHƯƠNG PHÁP & DEMO (Slide 9–17 · ~6:30)

### Slide 9–10. Tổng quan Pipeline (0:40)
1. **Luồng xử lý offline:** Uncalibrated RGB → **Reconstruction** (Point cloud + Gravity Align) → **Perception** (3D Instances) → **Grounding** (SigLIP2 + Qwen3-VL).
2. **Luồng truy vấn online:** Câu hỏi tự nhiên → **Query Parser** → **Hybrid Ranking** → **Spatial Solver** → Heatmap + Anchor trên 3D.
3. **Điểm mạnh kiến trúc:** Toàn bộ đặc trưng được tính sẵn offline, nên truy vấn online phản hồi nhanh (~0.37 s).

### Slide 11. Kiến trúc 3 Layer · 7 Stage (0:45)
1. **Cấu trúc 3 tầng một chiều:** Reconstruction (3 stage) → Perception (2 stage) → Grounding (2 stage) + Query Engine trực tuyến.
2. **Tách biệt theo giao tiếp chuẩn:** Có thể thay thế 2 tầng đầu mà không sửa tầng Grounding, đồng thời đánh giá độc lập từng tầng.
3. **Trọng tâm đóng góp:** Nằm ở **Grounding Layer** và **Query Engine**.

### Slide 12. Reconstruction Layer (0:45)
1. **Dựng hình học:** **DA3** ước lượng đồng thời metric depth và camera pose → chiếu ngược tạo **Voxelized Point Cloud**.
2. **Vấn đề hệ trục:** Hệ toạ độ ban đầu bị lệch so với phương thẳng đứng, không thể suy luận *trên / dưới*.
3. **Gravity Alignment 3 bước:** **GeoCalib** đồng thuận đa góc nhìn (kèm ngưỡng an toàn) → **RANSAC** tinh chỉnh theo mặt sàn → **Rodrigues rotation** xoay cả cảnh và camera.

### Slide 13. Perception Layer (0:40)
1. **Phân đoạn 2D:** **SAM 2** sinh các 2D mask không phân lớp trên từng ảnh.
2. **Gộp 3D đa góc nhìn:** Chiếu mask lên Point Cloud, **MaskClustering** gộp các vùng có **Multi-view consensus** thành 3D instance.
3. **Đầu ra Class-agnostic:** Mỗi instance có điểm **Instance confidence**, chưa cần biết tên lớp.

### Slide 14. Grounding Layer (1:00)
1. **Kênh Image:** Lọc view bị che (**Visibility filtering**) → **Mask splatting** → cắt đa tỉ lệ đưa qua **SigLIP2** (gộp mask + context).
2. **Kênh Caption:** **Qwen3-VL** sinh mô tả **Structured JSON** theo 4 khía cạnh (*Identity, Appearance, Material, Use*) → nhúng riêng từng khía cạnh bằng **Qwen3-Embedding**.
3. **3D Attribute:** Trích xuất trực tiếp màu **CIELAB** và kích thước **Bounding box** từ hình học 3D.

### Slide 15. Query Engine (1:15)
1. **Query Parser:** Tách câu hỏi thành Target, Anchor, Attribute và tối đa 4 ràng buộc trong **21 Spatial relations**; phần ngoài phạm vi đưa vào trường *unsupported*.
2. **Hybrid Ranking:** Chuẩn hoá **z-score** hai kênh Image & Caption trong từng cảnh, cộng với **Label gate** (từ chối khi không có vật đúng loại) và chấm **3D Attribute**.
3. **3D Spatial Solver:** Chấm hình học 3D cho các cặp ứng viên — ví dụ *“the lamp near the sofa”*: Lamp A (0.2 m) đạt `0.78 ✓`, Lamp B (2.5 m) chỉ `0.04` → chọn đúng Lamp A và đánh dấu sofa làm Anchor.

### Slide 16–17. Demo Hệ thống (1:00)
- *[Mở video quay sẵn 45–60s — lưu ý: đây là minh hoạ luồng hoạt động, không nói là kết quả điển hình]*
1. **Bước 1 — Upload & Xử lý:** Tải tập ảnh RGB → chạy 7 stage → hiển thị Point Cloud phân màu từng instance trên **Web 3D Viewer**.
2. **Bước 2 — Query có quan hệ:** Gõ câu tiếng Việt *“cái ghế gần cái bàn”* → Heatmap tô sáng ghế đích kèm Anchor là cái bàn.
3. **Bước 3 — Absent object:** Gõ vật không có trong phòng (vd *“sofa”*) → hệ thống trả về rỗng thay vì đoán bừa.

---

## CHẶNG 3: THỰC NGHIỆM & KẾT LUẬN (Slide 18–25 · ~4:30)

### Slide 18–19. Evaluation Setup (0:40)
1. **Chấm riêng từng tầng:** Tránh lỗi tầng trước che khuất hiệu năng tầng sau (Perception chấm end-to-end từ RGB; Grounding chấm trên **GT instances**).
2. **2 Bộ dữ liệu chuẩn:** **ScanNet++** (10 cảnh: 588 Target + 50 Absent queries) và **ScanNet / ScanRefer** (5 cảnh: 229 queries).
3. **Quy ước chấm nghiêm ngặt:** Đánh giá **ranking-only** (không gồm VLM reranking); câu không có kết quả tính là sai.

### Slide 20. Kết quả Reconstruction & Perception (1:00)
1. **Reconstruction:** Sai số quỹ đạo camera **ATE `5.1 cm`** (trên 4 cảnh ScanNet++).
2. **Perception (RGB-only end-to-end):** Đạt **AP `8.4` · AP50 `19.8` · AP25 `36.5`** (4 cảnh); mốc tham chiếu **ISBNet** (GT mesh, có giám sát 3D) đạt `6.1 / 12.8 / 21.1`.
3. **Kết luận nút thắt:** **RGB-only Instance Segmentation** là nút thắt lớn nhất quyết định chất lượng toàn hệ thống.

### Slide 21. Kết quả Grounding (1:05)
1. **Độ chính xác trên GT instances:** Đạt **Acc@0.25 `50.0%`** trên 588 câu ScanNet++ (Semantic `67.8%`, Attribute `50.5%`, Spatial `45.9%`, Composite `45.6%`) và **ScanRefer Top-1 `44.5%`** (229 câu).
2. **Tác động của Query Parser:** Bỏ Parser, các nhóm có cấu trúc giảm mạnh (Attribute `25.7%`, Spatial `22.8%`, Composite `15.6%`); khả năng từ chối **Absent object** đạt **`78.0%`** (bỏ Parser tụt về **`0%`**).
3. **Tốc độ phản hồi:** Trung bình **`0.37 s` / query** (`p95: 1.25 s`), đủ mượt cho tương tác web.

### Slide 22–23. Hạn chế (0:50)
1. **Về Hệ thống:** Nút thắt **RGB-only Instance Segmentation** (`AP50 19.8`); quan hệ trái/phải/trước/sau phụ thuộc góc nhìn camera; chưa hỗ trợ **Counting query**.
2. **Về Đánh giá:** Nhãn màu sinh tự động từ màu điểm 3D (có thể lệch cách gọi của người thật); chưa benchmark truy vấn tiếng Việt.
3. **Về Quy mô đo:** Reconstruction và Perception mới đánh giá trên 4 cảnh.

### Slide 24–25. Kết luận & Hướng phát triển (0:40)
1. **Đạt được:** Hoàn chỉnh pipeline **3 Layers · 7 Stages** từ RGB thường đến truy vấn 3D song ngữ trên trình duyệt; 2 tầng đầu thay thế linh hoạt.
2. **Kết quả chính:** ATE `5.1 cm`, AP50 `19.8`, Grounding `50.0%`, ScanRefer `44.5%`, Absent Rejection `78.0%`.
3. **3 Hướng phát triển:** (1) Thay **Perception Layer** mạnh hơn; (2) Mở rộng benchmark (**Nr3D, Multi3DRefer**, câu hỏi người viết & tiếng Việt); (3) Hỗ trợ **Counting & Multi-target queries**.
- **Kết lời:** Em xin cảm ơn quý Thầy Cô đã lắng nghe và rất mong nhận được câu hỏi, góp ý của Hội đồng.

---

## Bản đồ Phụ lục (Slide 26–29 — Chỉ mở khi Hội đồng hỏi)

| Phụ lục | Nội dung | Mở khi bị hỏi về |
| --- | --- | --- |
| **PL1** | Multi-View Image Embedding | Cách chọn góc nhìn, splatting & gộp SigLIP2 |
| **PL2** | 4-Aspect Captioning | Cấu trúc JSON 4 khía cạnh & Qwen3-Embedding |
| **PL3** | Hybrid Ranking (z-score) | Vì sao dùng z-score, Label gate & Top-K anchor |
| **PL4** | Gravity Alignment (Rodrigues) | Công thức xoay trục trọng lực & camera pose |

---

## Phương án rút gọn 10 phút (nếu Hội đồng giới hạn thời gian)
- **Chặng 1 (2:30):** Lướt Slide 1–3 (0:30), nói nhanh Slide 4–5 (1:10), bỏ Slide 7, nói gọn Slide 8 (0:45).
- **Chặng 2 (4:00):** Bỏ Slide 11, nói Slide 10 (0:30), gộp Slide 12–13 (1:00), Slide 14–15 mỗi slide (0:50), Demo rút còn 0:45.
- **Chặng 3 (3:30):** Slide 19 (0:25), **giữ nguyên Slide 20, 21, 23** (2:35), chốt nhanh Slide 24–25 (0:30).

---

## Q&A Hội đồng theo 3 Nhóm · Cấu trúc 3 bước (Chốt → Lý do → Dẫn chứng)

### Nhóm 1: Phương pháp & Thiết kế

**1. Đóng góp thực sự của nhóm là gì, hay chỉ ghép model có sẵn?**
- **Chốt:** Hai tầng đầu dùng phương pháp đã công bố (báo cáo ghi rõ ở Mục 6); đóng góp chính của nhóm nằm ở **Grounding Layer & Query Engine**.
- **Lý do:** Nhóm tự thiết kế Multi-view Embedding, 4-Aspect Captioning, Query Parser song ngữ (21 relations), Hybrid Ranking (z-score + Label gate), 3D Attribute & Spatial Solver, cộng thêm Gravity Alignment 2 tín hiệu và cài đặt lại MaskClustering trên Point Cloud.
- **Dẫn chứng:** Kiến trúc tách tầng giúp đánh giá độc lập và chứng minh vai trò của Query Parser (bỏ Parser, Spatial giảm từ `45.9%` → `22.8%`).

**2. Vì sao dùng z-score mà không dùng top-k hay ngưỡng cosine? *(Mở PL3)***
- **Chốt:** Vì 2 kênh lệch thang đo và số lượng vật đúng trong mỗi phòng không cố định.
- **Lý do:** SigLIP2 và Qwen3-Embedding có biên độ cosine khác nhau, z-score đưa cả hai về cùng phân phối chuẩn trong từng cảnh. Label gate lọc đúng loại (cho phép trả rỗng), còn Anchor cắt top-5 để tránh bùng nổ tổ hợp.
- **Dẫn chứng:** Nhờ Label gate, Absent Rejection đạt `78.0%` (so với `0%` khi không có Parser).

**3. Vì sao chọn α = 1 và β = 0.5? Đã ablation chưa?**
- **Chốt:** Chưa chạy ablation nên không khẳng định là tối ưu; đây là thiết kế dựa trên phân tích lỗi đợt chạy thử (Mục 2.4.4).
- **Lý do:** `α = 1` giữ nguyên trọng số cho Target; `β = 0.5` lấy căn bậc hai cho Anchor để tránh mốc khớp vừa phải kéo tụt điểm tổ hợp.
- **Dẫn chứng:** Nhóm ghi nhận trên 23 lớp chuẩn, chỉ dùng kênh ảnh đạt mAP `77.8` cao hơn 50/50 (`67.9`), nên kế hoạch (Mục 3.3.4) là dò tham số trên CPU với tách 5 cảnh chọn / 5 cảnh báo cáo.

**4. Công thức Rodrigues dùng để làm gì? *(Mở PL4)***
- **Chốt:** Tính trực tiếp ma trận xoay `R` đưa vector hướng lên của cảnh về trục chuẩn mà không qua góc Euler.
- **Lý do:** Tránh gimbal lock; trường hợp hai vector ngược chiều (`c ≈ -1`) được xử lý bằng phép quay 180° quanh trục vuông góc.
- **Dẫn chứng:** Ma trận `R` được áp đồng thời cho cả Point Cloud và Camera Poses để giữ khớp 2D–3D (Mục 1.2.4).

**5. Vì sao không fine-tune mô hình?**
- **Chốt:** Đề tài hướng tới **Open-Vocabulary / Zero-shot** và giới hạn tài nguyên GPU sinh viên.
- **Lý do:** Fine-tune VLM 8B tham số vượt quá hạ tầng hiện có và dễ làm hẹp khả năng tổng quát từ vựng mở.
- **Dẫn chứng:** Chế độ Zero-shot đã đạt `50.0%` trên ScanNet++ và `44.5%` trên ScanRefer; fine-tune là hướng mở rộng sau khi đủ benchmark.

### Nhóm 2: Thực nghiệm & Số liệu

**6. Vì sao bảng so sánh có số của phương pháp khác? ISBNet trên Slide 20 là gì?**
- **Chốt:** Các số ở Bảng 3.6 do tác giả công bố trên tập cảnh khác, chỉ mang tính tham chiếu độ khó của ScanNet++.
- **Lý do:** Riêng **ISBNet** trên Slide 20 (`6.1 / 12.8 / 21.1`) do nhóm chấm lại theo cùng quy tắc trên 4 cảnh; lưu ý ISBNet dùng GT mesh & giám sát 3D, còn SceneTIQ chạy RGB-only.
- **Dẫn chứng:** Hai điều kiện đầu vào khác nhau nên không so sánh trực tiếp hơn/thua.

**7. Cải tiến P1–P4 giúp tăng bao nhiêu (Bảng 3.3 vs Bảng 3.10)?**
- **Chốt:** Không dùng hai bảng này để kết luận mức tăng, vì khác tập câu hỏi (78 câu tay vs 638 câu tự động), khác số cảnh và khác cấu hình.
- **Lý do:** Chỉ đặt cạnh nhau có lưu ý cho 2 chỉ số hành vi: Absent Rejection (`0/4` → `78%` trên 50 câu) và Latency (`~1.5 s` → `0.37 s`).
- **Dẫn chứng:** Đánh giá trước/sau trên cùng 100 câu thủ công là kế hoạch tiếp theo.

**8. Số trên slide khác báo cáo v5 (vd Acc@0.25 52.7%)?**
- **Chốt:** Số trên slide đo trên phiên bản hệ thống mới nhất và tính **câu không có kết quả là sai**.
- **Lý do:** Báo cáo v5 trước đó bỏ qua các câu trả rỗng khi tính mẫu số.
- **Dẫn chứng:** Mọi số liệu chuẩn đều đồng bộ theo `canonical.md`.

### Nhóm 3: Hệ thống & Triển khai

**9. Hệ thống xử lý giới hạn VRAM GPU như thế nào?**
- **Chốt:** Chuyển 3 model thường trú sang CPU khi chạy 2 tầng đầu, rồi nạp lại GPU sau đó.
- **Lý do:** 3 model thường trú chiếm ~21 GB, nếu chạy chung DA3 sẽ chạm ~37.3/40 GB VRAM; còn MaskClustering chạy trên CPU bằng ma trận thưa.
- **Dẫn chứng:** Cách này giúp toàn bộ pipeline chạy ổn định trên 1 GPU mà không tràn bộ nhớ (truy vấn gửi đúng lúc dựng cảnh sẽ chờ).

**10. Unit test có chứng minh độ chính xác mô hình không?**
- **Chốt:** Không. 289 unit test chỉ kiểm tra logic toán học, xử lý biên và data contract trên CPU với fake model.
- **Lý do:** Độ chính xác thật phải đo trên ScanNet++ và ScanRefer với model thật.
- **Dẫn chứng:** Giới hạn này được nêu rõ ở Mục 3.1.4 của báo cáo.

**11. Phân công trong nhóm thế nào?**
- **Chốt:** Em (Võ Đức Luật) phụ trách backend, 3 tầng xử lý, Query Engine và đánh giá; bạn Trần Duy Khải phụ trách Web App & 3D Viewer. *(Xác nhận lại phân công thực tế trước buổi bảo vệ.)*

---

## Checklist 3 việc cần chốt trước giờ G
1. **Xác nhận thời lượng** (15 phút hay 10 phút) và **chạy thử bấm giờ** tối thiểu 2 lần theo mốc từng Chặng.
2. **Kiểm tra video Demo** chạy offline mượt trên máy trình chiếu (không phụ thuộc mạng/GPU runtime).
3. **Thống nhất với bạn Khải** phần trả lời Q&A về Web 3D Viewer và mang bản in báo cáo để tra nhanh số bảng.
