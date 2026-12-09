# Open3DIS (2024)

> **Open3DIS: Open-Vocabulary 3D Instance Segmentation with 2D Mask Guidance**

<span class="tag">Open-Vocabulary 3D</span> <span class="tag">2D Mask Guidance</span> <span class="tag">3D Superpoints</span> <span class="tag">ScanNet++</span>

| Metadata | Details |
|---|---|
| **Authors** | Phuc D. A. Nguyen, Tuan Duc Ngo, Evangelos Kalogerakis, Chuang Gan, Anh Tran, Cuong Pham, Khoi Nguyen |
| **Year** | 2024 |
| **Venue & Rank** | IEEE/CVF Conference on Computer Vision and Pattern Recognition (**CVPR 2024**) — CORE A\*, Scopus |
| **Collection** | [C2 — 2D Foundation Segmentation & Open-Vocabulary 3D Instance Segmentation](README.md) |
| **Paper Type** | <span class="role-badge role-followup">Follow-up</span> — Cải thiện OpenMask3D bằng 2D mask-guided superpoint clustering và point-wise 3D CLIP features. |

---

## 1. Problem & Motivation

**Open-Vocabulary 3D Instance Segmentation** trên ScanNet200, S3DIS, Replica và **ScanNet++**.

## 2. Core Idea & Architecture

- **Key Components & Input:** 3D point cloud + RGB-D frames; **2D-mask-guided 3D proposal aggregation** (SAM / Grounding DINO) kết hợp 3D class-agnostic proposals (ISBNet).
- **Method & Pipeline:** Hierarchical superpoint clustering dẫn đường bởi multi-view 2D masks kết hợp 3D proposals + point-wise 3D CLIP feature extraction.

## 3. Datasets & Evaluation Metrics

**Datasets:** ScanNet200, S3DIS, Replica, ScanNet++. **Metrics:** Open-Vocabulary 3D Instance AP, AP50, AP25, mAP.

## 4. Key Results & Limitations

- **Key Results:** Đạt **~23.7 AP / 29.4 AP50 / 32.8 AP25** trên ScanNet200 (~1.5× OpenMask3D) và **~20.7 mAP** trên ScanNet++, cải thiện mạnh small & rare objects.
- **Limitations / Trade-offs:** Vẫn cần dữ liệu RGB-D đã hiệu chỉnh và hiệu năng bị ảnh hưởng bởi độ chính xác của mô hình 2D mask + chất lượng siêu điểm.

## 5. Research Lineage

Khắc phục điểm mù vật thể nhỏ của [OpenMask3D](2023-openmask3d.md) bằng cách kết hợp 2D masks ([SAM](2023-sam.md)) với 3D superpoints, thiết lập chuẩn so sánh quan trọng trên [ScanNet200](../3d-datasets-benchmarks/2022-scannet200.md) và [ScanNet++](../3d-datasets-benchmarks/2023-scannetpp.md).

## 6. Citation (IEEE)

> P. D. A. Nguyen, T. D. Ngo, E. Kalogerakis, C. Gan, A. Tran, C. Pham, and K. Nguyen, "Open3DIS: Open-Vocabulary 3D Instance Segmentation with 2D Mask Guidance," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2024, pp. 4018–4028.
