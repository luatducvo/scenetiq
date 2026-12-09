# OpenScene (2023)

> **OpenScene: 3D Scene Understanding with Open Vocabularies**

<span class="tag">Open-Vocabulary 3D</span> <span class="tag">2D-3D Distillation</span> <span class="tag">Per-Point CLIP</span> <span class="tag">Zero-Shot 3D</span>

| Metadata | Details |
|---|---|
| **Authors** | Songyou Peng, Kyle Genova, Chiyu Jiang, Andrea Tagliasacchi, Marc Pollefeys, Thomas A. Funkhouser |
| **Year** | 2023 |
| **Venue & Rank** | IEEE/CVF Conference on Computer Vision and Pattern Recognition (**CVPR 2023**) — CORE A\*, Scopus |
| **Collection** | [C2 — 2D Foundation Segmentation & Open-Vocabulary 3D Instance Segmentation](README.md) |
| **Paper Type** | <span class="role-badge role-pioneer">Pioneer</span> — Định nghĩa hướng Open-Vocabulary 3D Scene Understanding mức điểm không cần nhãn 3D qua chưng cất CLIP. |

---

## 1. Problem & Motivation

**Per-Point Open-Vocabulary 3D Scene Understanding** cho semantic segmentation, material retrieval và affordance querying.

## 2. Core Idea & Architecture

- **Key Components & Input:** 3D point cloud + multi-view RGB-D images; multi-view fusion của 2D pixel features (OpenSeg/LSeg trong CLIP space) kết hợp **2D–3D feature distillation**.
- **Method & Pipeline:** Không dùng 3D ground-truth labels; hợp nhất multi-view CLIP features lên 3D points và chưng cất vào 3D sparse CNN để suy luận ngay cả khi chỉ có point cloud.

## 3. Datasets & Evaluation Metrics

**Datasets:** ScanNet, Matterport3D, nuScenes. **Metrics:** Zero-shot 3D Semantic Segmentation mIoU, cross-modal retrieval accuracy.

## 4. Key Results & Limitations

- **Key Results:** Đạt SOTA zero-shot 3D semantic segmentation, cross-dataset transfer tốt và hỗ trợ free-form queries về materials, activities, affordances.
- **Limitations / Trade-offs:** Biểu diễn ở mức per-point nên không tách biệt được từng instance riêng lẻ cùng lớp (ví dụ hai chiếc ghế cạnh nhau).

## 5. Research Lineage

Tiên phong đưa không gian [CLIP](../multimodal-3d-grounding/2021-clip.md) vào cảnh 3D không cần 3D labels, làm nền cho các công trình instance-level như [OpenMask3D](2023-openmask3d.md) và công cụ grounding trong [LLM-Grounder](../multimodal-3d-grounding/2024-llm-grounder.md).

## 6. Citation (IEEE)

> S. Peng, K. Genova, C. Jiang, A. Tagliasacchi, M. Pollefeys, and T. Funkhouser, "OpenScene: 3D Scene Understanding with Open Vocabularies," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2023, pp. 815–824.
