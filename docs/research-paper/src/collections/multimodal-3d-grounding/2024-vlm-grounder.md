# VLM-Grounder (2024)

> **VLM-Grounder: A VLM Agent for Zero-Shot 3D Visual Grounding**

<span class="tag">3D Visual Grounding</span> <span class="tag">VLM Agent</span> <span class="tag">Zero-Shot</span> <span class="tag">Multi-View Projection</span>

| Metadata | Details |
|---|---|
| **Authors** | Runsen Xu, Zhiwei Huang, Tai Wang, Yilun Chen, Jiangmiao Pang, Dahua Lin |
| **Year** | 2024 |
| **Venue & Rank** | Conference on Robot Learning (**CoRL 2024**) — Top Robot Learning Conference |
| **Collection** | [C3 — Multimodal Representation, 3D Scene Graphs, Constrained Decoding & 3D Visual Grounding](README.md) |
| **Paper Type** | <span class="role-badge role-followup">Follow-up</span> — Cải thiện zero-shot 3D visual grounding bằng VLM Agent trực tiếp trên chuỗi ảnh 2D + multi-view projection. |

---

## 1. Problem & Motivation

**Zero-Shot 3D Visual Grounding chỉ từ chuỗi ảnh 2D (kèm depth/pose)** mà không cần tái dựng trước 3D point cloud toàn cảnh, không cần bộ phát hiện 3D có giám sát hay dữ liệu huấn luyện 3D–text.

## 2. Core Idea & Architecture

- **Key Components & Input:** Chuỗi ảnh RGB-D có camera poses + câu truy vấn ngôn ngữ tự nhiên; **Dynamic Image Sequence Stitching**, **VLM Grounding-and-Feedback Loop**, **Grounded-SAM** và **Multi-View Ensemble Projection**.
- **Method & Pipeline:** Ghép động chuỗi ảnh thành lưới ảnh để VLM Agent rà soát và chọn khung hình chứa đối tượng đích + vòng phản hồi tự kiểm chứng; dùng [Grounded-SAM](../3d-instance-segmentation/2024-grounded-sam.md) phân đoạn 2D rồi chiếu đa góc nhìn bằng depth & pose để ước lượng 3D bounding box.

## 3. Datasets & Evaluation Metrics

**Datasets:** ScanRefer (tập mẫu 250 câu), Nr3D. **Metrics:** Zero-shot 3D Visual Grounding Acc@0.25, Acc@0.5 (ScanRefer) và Overall Accuracy (Nr3D).

## 4. Key Results & Limitations

- **Key Results:** Đạt **51.6% Acc@0.25 / 32.8% Acc@0.5** trên ScanRefer (250 samples) và **48.0% Acc** trên Nr3D, vượt xa các phương pháp zero-shot dùng LLM thuần văn bản như [LLM-Grounder](2024-llm-grounder.md) và [ZSVG3D](2024-zsvg3d.md).
- **Limitations / Trade-offs:** Vẫn phụ thuộc depth & camera poses hiệu chỉnh sẵn để chiếu 2D→3D; độ chính xác Acc@0.5 giảm đáng kể do ước lượng hộp bao 3D từ phép chiếu 2D dễ thiếu phần bị che khuất; chi phí gọi API VLM lớn qua nhiều vòng lặp.

## 5. Research Lineage

Mở ra nhánh **VLM Agent 2D-first** cho zero-shot 3D visual grounding tiếp nối [LLM-Grounder](2024-llm-grounder.md), sử dụng [Grounded-SAM](../3d-instance-segmentation/2024-grounded-sam.md) làm công cụ thị giác và truyền cảm hứng cho các phương pháp VLM reasoning sau này như [SeeGround](2025-seeground.md) và [QVR3D](2026-qvr3d.md).

## 6. Citation (IEEE)

> R. Xu, Z. Huang, T. Wang, Y. Chen, J. Pang, and D. Lin, "VLM-Grounder: A VLM Agent for Zero-Shot 3D Visual Grounding," in *Proc. Conf. Robot Learn. (CoRL)*, 2024.
