# OpenMask3D (2023)

> **OpenMask3D: Open-Vocabulary 3D Instance Segmentation**

<span class="tag">Open-Vocabulary 3D</span> <span class="tag">3D Instance Segmentation</span> <span class="tag">Multi-View Cropping</span> <span class="tag">Zero-Shot</span>

| Metadata | Details |
|---|---|
| **Authors** | Ayça Takmaz, Elisabetta Fedele, Robert W. Sumner, Marc Pollefeys, Federico Tombari, Francis Engelmann |
| **Year** | 2023 |
| **Venue & Rank** | Advances in Neural Information Processing Systems (**NeurIPS 2023**) — CORE A\*, Scopus |
| **Collection** | [C2 — 2D Foundation Segmentation & Open-Vocabulary 3D Instance Segmentation](README.md) |
| **Paper Type** | <span class="role-badge role-pioneer">Pioneer</span> — Định nghĩa bài toán và baseline đầu tiên cho Zero-Shot Open-Vocabulary 3D Instance Segmentation. |

---

## 1. Problem & Motivation

Zero-shot **Open-Vocabulary 3D Instance Segmentation** trên indoor scenes giàu long-tail categories (ScanNet200, Replica).

## 2. Core Idea & Architecture

- **Key Components & Input:** 3D point cloud + RGB-D views; **class-agnostic 3D mask proposals**; top-k view selection, **multi-scale cropping** và multi-view CLIP feature aggregation.
- **Method & Pipeline:** Zero-shot pipeline: tách biệt geometric 3D mask proposal (Mask3D) với bước chọn top-k góc nhìn rõ nhất, cắt ảnh đa tỉ lệ và tổng hợp đặc trưng CLIP cho từng mask.

## 3. Datasets & Evaluation Metrics

**Datasets:** ScanNet200 (Head / Common / Tail), Replica. **Metrics:** Open-Vocabulary 3D Instance AP, AP50, AP25.

## 4. Key Results & Limitations

- **Key Results:** Đạt ~**15.4 AP / 19.9 AP50 / 23.1 AP25** (full config trên ScanNet200), vượt xa baselines trên long-tail classes và hỗ trợ queries về geometry, materials, affordances.
- **Limitations / Trade-offs:** Chất lượng phụ thuộc mạnh vào bộ đề xuất 3D (Mask3D), dễ bỏ sót các vật thể nhỏ, mỏng hoặc mờ về hình học 3D.

## 5. Research Lineage

Nâng cấp [OpenScene](2023-openscene.md) từ per-point lên per-instance dựa trên proposals của [Mask3D](2023-mask3d.md); sau đó được [Open3DIS](2024-open3dis.md) cải thiện rõ rệt trên small/thin objects nhờ 2D mask guidance.

## 6. Citation (IEEE)

> A. Takmaz, E. Fedele, R. W. Sumner, M. Pollefeys, F. Tombari, and F. Engelmann, "OpenMask3D: Open-Vocabulary 3D Instance Segmentation," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 36, 2023.
