# View-on-Graph (2026)

> **View-on-Graph: Zero-shot 3D Visual Grounding via Vision-Language Reasoning on Scene Graphs**

<span class="tag">3D Visual Grounding</span> <span class="tag">Scene Graph</span> <span class="tag">Active VLM Agent</span> <span class="tag">Zero-Shot</span>

| Metadata | Details |
|---|---|
| **Authors** | Yuanyuan Liu, Haiyang Mei, Dongyang Zhan, Jiayue Zhao, Dongsheng Zhou, Bo Dong, Xin Yang |
| **Year** | 2026 *(arXiv 2025)* |
| **Venue & Rank** | AAAI Conference on Artificial Intelligence (**AAAI 2026**) — CORE A\*, Scopus |
| **Collection** | [C3 — Multimodal Representation, 3D Scene Graphs, Constrained Decoding & 3D Visual Grounding](README.md) |
| **Paper Type** | <span class="role-badge role-followup">Follow-up</span> — Cải thiện VLM 3D visual grounding bằng duyệt chủ động trên Multi-Modal Multi-Layered Scene Graph. |

---

## 1. Problem & Motivation

**Zero-Shot 3D Visual Grounding** khắc phục tình trạng quá tải thị giác của các phương pháp đưa thụ động toàn bộ thông tin cảnh vào VLM (*VLM + Spatial Information*) bằng cơ chế suy luận chủ động trên đồ thị cảnh đa phương thức.

## 2. Core Idea & Architecture

- **Key Components & Input:** 3D scene + camera views + 3D object proposals (Mask3D hoặc GT) + câu truy vấn ngôn ngữ; **Multi-Modal, Multi-Layered Scene Graph (MMMG)** kết nối tầng nút góc nhìn camera (view nodes) với tầng nút đối tượng 3D ngữ nghĩa (object nodes).
- **Method & Pipeline:** Chuyển sang mô hình chủ động **VLM ⊗ Spatial Information**: VLM đóng vai trò agent duyệt và truy vấn tăng dần trên MMMG để chỉ lấy đúng lân cận không gian–ngữ nghĩa và góc nhìn liên quan nhất tới câu hỏi, tạo ra chuỗi suy luận từng bước minh bạch.

## 3. Datasets & Evaluation Metrics

**Datasets:** ScanRefer (full val), Nr3D (Easy/Hard, View-Dep/View-Indep). **Metrics:** Zero-shot Acc@0.25, Acc@0.5 (ScanRefer) và Overall Accuracy (Nr3D).

## 4. Key Results & Limitations

- **Key Results:** Đạt **44.8% Acc@0.25 / 40.3% Acc@0.5** trên ScanRefer (Mask3D proposals) và **47.6% Overall** trên Nr3D (**58.9%** Easy, **37.2%** Hard, **52.1%** View-Indep), vượt [SeeGround](2025-seeground.md) và [ZSVG3D](2024-zsvg3d.md) đồng thời giảm độ phức tạp suy luận.
- **Limitations / Trade-offs:** Cần xây dựng sẵn cấu trúc đồ thị cảnh đa tầng từ dữ liệu 3D và camera poses; nhánh *View-Dependent* trên Nr3D (**39.4%**) vẫn thách thức khi câu hỏi phụ thuộc chặt vào góc đứng người xem.

## 5. Research Lineage

Kết hợp tư duy 3D Scene Graph của [ConceptGraphs](2024-conceptgraphs.md) với cơ chế VLM visual prompting của [SeeGround](2025-seeground.md), mở ra hướng agentic graph traversal cho zero-shot 3D visual grounding.

## 6. Citation (IEEE)

> Y. Liu, H. Mei, D. Zhan, J. Zhao, D. Zhou, B. Dong, and X. Yang, "View-on-Graph: Zero-shot 3D Visual Grounding via Vision-Language Reasoning on Scene Graphs," in *Proc. AAAI Conf. Artif. Intell. (AAAI)*, 2026.
