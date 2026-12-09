# SeeGround (2025)

> **SeeGround: See and Ground for Zero-Shot Open-Vocabulary 3D Visual Grounding**

<span class="tag">3D Visual Grounding</span> <span class="tag">2D VLM</span> <span class="tag">Perspective Adaptation</span> <span class="tag">Zero-Shot</span>

| Metadata | Details |
|---|---|
| **Authors** | Rong Li, Shijie Li, Lingdong Kong, Xulei Yang, Junwei Liang |
| **Year** | 2025 |
| **Venue & Rank** | IEEE/CVF Conference on Computer Vision and Pattern Recognition (**CVPR 2025**) — CORE A\*, Scopus |
| **Collection** | [C3 — Multimodal Representation, 3D Scene Graphs, Constrained Decoding & 3D Visual Grounding](README.md) |
| **Paper Type** | <span class="role-badge role-followup">Follow-up</span> — Cải thiện zero-shot 3D visual grounding bằng kết hợp Perspective Adaptation render 2D với 3D spatial text cho 2D VLM. |

---

## 1. Problem & Motivation

**Zero-Shot Open-Vocabulary 3D Visual Grounding** bằng cách khai thác sức mạnh của 2D VLMs (như Qwen2-VL) trên dữ liệu 3D mà không đánh mất thông tin bố cục không gian 3D hay phải render mù quáng quá nhiều góc nhìn.

## 2. Core Idea & Architecture

- **Key Components & Input:** 3D scene + 3D object proposals (Mask3D hoặc GT) + câu truy vấn ngôn ngữ; **Perspective Adaptation Module (PAM)** và **Fusion Alignment Module (FAM)** kết hợp 2D VLM.
- **Method & Pipeline:** PAM chọn và render động góc nhìn 2D tối ưu theo ngữ cảnh của câu truy vấn (gắn visual prompts/ID lên từng đối tượng); FAM hợp nhất ảnh 2D vừa render với mô tả không gian 3D dạng văn bản (toạ độ, kích thước, quan hệ) để 2D VLM định vị chính xác đối tượng đích.

## 3. Datasets & Evaluation Metrics

**Datasets:** ScanRefer (full val), Nr3D (Easy/Hard, View-Dep/View-Indep). **Metrics:** Zero-shot Acc@0.25, Acc@0.5 (ScanRefer) và Overall Accuracy (Nr3D).

## 4. Key Results & Limitations

- **Key Results:** Đạt **44.1% Acc@0.25 / 39.4% Acc@0.5** trên ScanRefer với Mask3D proposals (**59.5% Acc@0.25** với GT proposals — tăng ~7.7% so với [ZSVG3D](2024-zsvg3d.md)) và **46.1% Overall** trên Nr3D (**54.5%** Easy, **38.3%** Hard).
- **Limitations / Trade-offs:** Giả định đã có sẵn mô hình 3D sạch (point cloud/mesh) và bộ phát hiện 3D proposals đầu vào; chất lượng ảnh render từ point cloud có thể bị lỗ hổng hoặc thiếu chi tiết tinh so với ảnh chụp gốc.

## 5. Research Lineage

Khắc phục nhược điểm thiếu thông tin thị giác chi tiết của [ZSVG3D](2024-zsvg3d.md) bằng cách kết hợp 2D rendered views (visual prompting) với 3D spatial text, mở đường cho các hướng duyệt đồ thị góc nhìn như [View-on-Graph](2026-view-on-graph.md) và [QVR3D](2026-qvr3d.md).

## 6. Citation (IEEE)

> R. Li, S. Li, L. Kong, X. Yang, and J. Liang, "SeeGround: See and Ground for Zero-Shot Open-Vocabulary 3D Visual Grounding," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2025.
