# ConceptGraphs (2024)

> **ConceptGraphs: Open-Vocabulary 3D Scene Graphs for Perception and Planning**

<span class="tag">3D Scene Graph</span> <span class="tag">Open-Vocabulary</span> <span class="tag">LVLM Captioning</span> <span class="tag">Robotics Planning</span>

| Metadata | Details |
|---|---|
| **Authors** | Alihusein Kuwajerwala, Qiao Gu, Sacha Morin, Krishna Murthy Jatavallabhula, Bipasha Sen, Aditya Agarwal, Corban Rivera, William Paul, Kirsty Ellis, Rama Chellappa, Chuang Gan, Celso Miguel de Melo, Joshua B. Tenenbaum, Antonio Torralba, Florian Shkurti, Liam Paull |
| **Year** | 2024 |
| **Venue & Rank** | IEEE International Conference on Robotics and Automation (**ICRA 2024**) — Scopus |
| **Collection** | [C3 — Multimodal Representation, 3D Scene Graphs, Constrained Decoding & 3D Visual Grounding](README.md) |
| **Paper Type** | <span class="role-badge role-pioneer">Pioneer</span> — Khởi xướng hướng Open-Vocabulary 3D Scene Graphs tích hợp SAM + CLIP + VLM/LLM không cần huấn luyện 3D. |

---

## 1. Problem & Motivation

**Open-Vocabulary 3D Scene Graphs** kết hợp object-centric 3D mapping, VLM captioning và LLM spatial relation reasoning.

## 2. Core Idea & Architecture

- **Key Components & Input:** Posed RGB-D sequence; SAM + CLIP; multi-view geometric & semantic object association; LVLM node captioning và LLM edge relation inference.
- **Method & Pipeline:** Training-free incremental graph construction pipeline; đánh giá định lượng trên Replica và triển khai thực tế trên wheeled/legged robots.

## 3. Datasets & Evaluation Metrics

**Datasets:** Replica + real-world indoor mobile robot environments. **Metrics:** 3D segmentation/grounding accuracy, memory footprint, robot task success rate.

## 4. Key Results & Limitations

- **Key Results:** Nhẹ và mở rộng tốt hơn nhiều so với dense per-point features; xử lý tốt abstract queries, attributes và spatial planning mà không cần 3D training.
- **Limitations / Trade-offs:** Cần chuỗi ảnh RGB-D đã biết pose; chi phí gọi LVLM/LLM theo từng nút tăng tuyến tính theo số lượng vật thể trong cảnh lớn.

## 5. Research Lineage

Kết nối [SAM](../3d-instance-segmentation/2023-sam.md) + [CLIP](2021-clip.md) với cấu trúc đồ thị cảnh 3D của [3DSSG](../3d-datasets-benchmarks/2020-3dssg.md), mở ra xu hướng object-centric open-vocabulary scene graphs.

## 6. Citation (IEEE)

> A. Kuwajerwala, Q. Gu, S. Morin, K. M. Jatavallabhula *et al.*, "ConceptGraphs: Open-Vocabulary 3D Scene Graphs for Perception and Planning," in *Proc. IEEE Int. Conf. Robot. Autom. (ICRA)*, 2024.
