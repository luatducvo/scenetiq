# LLM-Grounder (2024)

> **LLM-Grounder: Open-Vocabulary 3D Visual Grounding with Large Language Model as an Agent**

<span class="tag">3D Visual Grounding</span> <span class="tag">LLM Agent</span> <span class="tag">Zero-Shot</span> <span class="tag">Spatial Reasoning</span>

| Metadata | Details |
|---|---|
| **Authors** | Jianing Yang, Xuweiyi Chen, Shengyi Qian, Nikhil Madaan, Madhavan Iyengar, David F. Fouhey, Joyce Chai |
| **Year** | 2024 |
| **Venue & Rank** | IEEE International Conference on Robotics and Automation (**ICRA 2024**) — Scopus |
| **Collection** | [C3 — Multimodal Representation, 3D Scene Graphs, Constrained Decoding & 3D Visual Grounding](README.md) |
| **Paper Type** | <span class="role-badge role-pioneer">Pioneer</span> — Định nghĩa hướng dùng LLM làm Agent cho Zero-Shot Open-Vocabulary 3D Visual Grounding. |

---

## 1. Problem & Motivation

**Zero-Shot Open-Vocabulary 3D Visual Grounding** cho complex multi-clause queries bằng **LLM Agent**.

## 2. Core Idea & Architecture

- **Key Components & Input:** Natural language query + 3D scene (OpenScene / LERF); LLM phân rã query thành target & landmark objects, gọi 3D grounding tools và suy luận spatial + commonsense relations.
- **Method & Pipeline:** Zero-shot LLM-agent pipeline kết hợp language planner với open-vocabulary 3D visual grounding tools, không cần 3D–text training pairs.

## 3. Datasets & Evaluation Metrics

**Datasets:** ScanRefer (overall & complex multi-clause subsets). **Metrics:** Zero-shot 3D Visual Grounding Acc@0.25, Acc@0.5.

## 4. Key Results & Limitations

- **Key Results:** Đạt SOTA zero-shot trên ScanRefer thời điểm công bố, chứng minh LLM reasoning giúp cải thiện rõ rệt trên complex multi-clause queries.
- **Limitations / Trade-offs:** Chuỗi gọi LLM agent lặp nhiều vòng gây độ trễ cao và phụ thuộc vào độ chính xác của công cụ grounding 3D nền (OpenScene/LERF).

## 5. Research Lineage

Tiên phong dùng LLM làm reasoning agent gọi công cụ 3D ([OpenScene](../3d-instance-segmentation/2023-openscene.md)) trên [ScanRefer](../3d-datasets-benchmarks/2020-scanrefer.md), song hành cùng hướng lập trình thị giác mô-đun của [ZSVG3D](2024-zsvg3d.md).

## 6. Citation (IEEE)

> J. Yang, X. Chen, S. Qian, N. Madaan, M. Iyengar, D. F. Fouhey, and J. Chai, "LLM-Grounder: Open-Vocabulary 3D Visual Grounding with Large Language Model as an Agent," in *Proc. IEEE Int. Conf. Robot. Autom. (ICRA)*, 2024.
