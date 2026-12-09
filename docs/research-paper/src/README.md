# 3D Scene Understanding & Multimodal AI — Research Library

Thư viện tổng hợp có hệ thống **50 công trình nghiên cứu học thuật tiêu biểu (2004–2026)** thuộc 4 chuyên đề cốt lõi của **3D Vision**, **Open-Vocabulary 3D Scene Understanding**, **Multimodal 3D Visual Grounding** và **3D Indoor Benchmarks**.

<div class="stat-bar">
  <div class="stat-item"><span class="stat-num">50</span><span class="stat-label">Verified Papers</span></div>
  <div class="stat-item"><span class="stat-num">4</span><span class="stat-label">Collections</span></div>
  <div class="stat-item"><span class="stat-num">2004–2026</span><span class="stat-label">Time Span</span></div>
  <div class="stat-item"><span class="stat-num">Q1 / A*</span><span class="stat-label">Venues</span></div>
</div>

---

## Library Shelves (Collections)

<div class="pillar-grid">
  <div class="pillar-card">
    <h3><a href="collections/3d-reconstruction/index.html">C1. 3D Reconstruction, Depth Estimation & Camera Calibration (11 papers)</a></h3>
    <p><strong>2016–2026</strong> — Tập hợp các công trình nền tảng về 3D geometry reconstruction từ ảnh RGB, từ classical SfM/MVS, Zero-Shot Monocular Depth, Neural Radiance Fields / 3D Gaussian Splatting đến Feed-Forward Uncalibrated 3D Reconstruction (DUSt3R, VGGT, Depth Anything 3, MapAnything) và Differentiable Camera Calibration.</p>
  </div>
  <div class="pillar-card">
    <h3><a href="collections/3d-instance-segmentation/index.html">C2. 2D Foundation Segmentation & Open-Vocabulary 3D Instance Segmentation (16 papers)</a></h3>
    <p><strong>2004–2026</strong> — Tập hợp các công trình cốt lõi về nhận diện và phân tách thực thể 3D: từ Graph-Based Superpoints (Felzenszwalb–Huttenlocher), Point Cloud Deep Learning, Closed-Set 3D Instance Segmentation (PointGroup, Mask3D, ISBNet), 2D Foundation Segmentation (SAM / Grounded-SAM / SAM 2) đến Open-Vocabulary và Zero-Shot 3D Instance Segmentation qua 2D-to-3D mask lifting.</p>
  </div>
  <div class="pillar-card">
    <h3><a href="collections/multimodal-3d-grounding/index.html">C3. Multimodal Representation, 3D Scene Graphs, Constrained Decoding & 3D Visual Grounding (14 papers)</a></h3>
    <p><strong>2021–2026</strong> — Tập hợp các nghiên cứu kết nối thị giác 3D với ngôn ngữ tự nhiên: Vision-Language Pre-Training (CLIP, SigLIP, Qwen3-VL), 3D Dense Captioning, Open-Vocabulary 3D Scene Graphs, Zero-Shot LLM/VLM Agents & Visual Reasoning cho 3D Visual Grounding (VLM-Grounder, SeeGround, View-on-Graph, Z3D, QVR3D) và Constrained Decoding.</p>
  </div>
  <div class="pillar-card">
    <h3><a href="collections/3d-datasets-benchmarks/index.html">C4. 3D Indoor Scene Datasets & Benchmarks (9 papers)</a></h3>
    <p><strong>2015–2023</strong> — Tập hợp các bộ dữ liệu và chuẩn đánh giá quan trọng nhất của 3D Indoor Scene Understanding, 3D Instance Segmentation, 3D Scene Graphs và 3D Visual Grounding từ 2015 đến 2023.</p>
  </div>
</div>

---

## Browse by Index

- **[Chronological Index (2004–2026)](catalog/timeline.md)** — Theo dõi tiến hoá nghiên cứu theo từng năm.
- **[Index by Paper Role](catalog/roles.md)** — Phân loại toàn bộ 50 công trình theo 5 vai trò: **Foundation** (11), **Pioneer** (13), **Follow-up** (17), **Benchmark** (9) và **Survey** (0).
- **[Index by Venue & Rank](catalog/venues.md)** — Tra cứu theo tạp chí Q1 (*IEEE TPAMI, IJCV, ACM TOG*), hội nghị (*CVPR, ICCV, ECCV, NeurIPS, ICML, ICLR, AAAI, ACL, CoRL, ICRA, 3DV, WACV, MLSys*) và báo cáo kỹ thuật.
- **[Complete Bibliography (IEEE Style)](references.md)** — Danh mục đầy đủ 50 trích dẫn chuẩn IEEE.

---

## Phân loại vai trò bài báo (Paper Taxonomy)

Mỗi bài báo trong thư viện đều được gắn nhãn vai trò nghiên cứu ngay trong Metadata Card và các bảng so sánh:

- <span class="role-badge role-foundation">Foundation</span> **Foundation paper:** Mô hình nền tảng / hạ tầng cốt lõi quy mô lớn, đa dụng, dùng chung cho nhiều tác vụ hạ nguồn *(VD: CLIP, SigLIP, SAM, SAM 2, MiDaS, Depth Anything, VGGT, DA3, MapAnything, Qwen3-VL, XGrammar)*.
- <span class="role-badge role-pioneer">Pioneer</span> **Pioneer paper:** Định nghĩa bài toán, tạo dataset/hướng tiếp cận và baseline đầu tiên *(VD: COLMAP, MVSNet, NeRF, 3DGS, DUSt3R, PointNet, OpenScene, OpenMask3D, ConceptGraphs, LLM-Grounder, ZSVG3D)*.
- <span class="role-badge role-followup">Follow-up</span> **Follow-up paper:** Cải thiện kiến trúc, độ chính xác, tốc độ hoặc khả năng tổng quát hóa *(VD: PointNet++, PointGroup, ISBNet, Mask3D, Grounded-SAM, MaskClustering, Open3DIS, SAI3D, MV3DIS, VLM-Grounder, SeeGround, View-on-Graph, Z3D, QVR3D)*.
- <span class="role-badge role-benchmark">Benchmark</span> **Benchmark paper:** Chuẩn hóa bộ dữ liệu, giao thức đánh giá và chỉ số so sánh *(VD: SUN RGB-D, S3DIS, ScanNet, 3DSSG, ScanRefer, Nr3D, ScanNet200, Multi3DRefer, ScanNet++)*.
- <span class="role-badge role-survey">Survey</span> **Survey paper:** Tổng hợp và phân loại toàn bộ lĩnh vực *(sẵn sàng mở rộng khi bổ sung bài khảo sát)*.

---

## Cấu trúc chuẩn của mỗi Library Card (Paper Page)

Mỗi bài báo được tổ chức thành 1 tệp Markdown độc lập với 6 mục nhất quán để dễ tra cứu và so sánh:

1. **Metadata Card & Tags:** Tác giả, năm, hội nghị/tạp chí & phân hạng, chuyên đề và từ khoá kỹ thuật.
2. **Problem & Motivation:** Bài toán trung tâm và động lực nghiên cứu.
3. **Core Idea & Architecture:** Thành phần đầu vào, ý tưởng cốt lõi và pipeline/kiến trúc.
4. **Datasets & Evaluation Metrics:** Tập dữ liệu và chỉ số đánh giá định lượng.
5. **Key Results & Limitations:** Kết quả nổi bật cùng hạn chế / đánh đổi còn tồn tại.
6. **Research Lineage & Citation:** Liên kết trực tiếp với các bài báo tiền đề–kế thừa trong thư viện và trích dẫn chuẩn IEEE.
