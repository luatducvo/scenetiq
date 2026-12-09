# PointGroup (2020)

> **PointGroup: Dual-Set Point Grouping for 3D Instance Segmentation**

<span class="tag">3D Instance Segmentation</span> <span class="tag">Dual-Set Clustering</span> <span class="tag">Sparse 3D U-Net</span> <span class="tag">Closed-Set</span>

| Metadata | Details |
|---|---|
| **Authors** | Li Jiang, Hengshuang Zhao, Shaoshuai Shi, Shu Liu, Chi-Wing Fu, Jiaya Jia |
| **Year** | 2020 |
| **Venue & Rank** | IEEE/CVF Conference on Computer Vision and Pattern Recognition (**CVPR 2020**) — CORE A\*, Scopus |
| **Collection** | [C2 — 2D Foundation Segmentation & Open-Vocabulary 3D Instance Segmentation](README.md) |
| **Paper Type** | <span class="role-badge role-followup">Follow-up</span> — Cải thiện bottom-up 3D instance segmentation bằng dual-set point grouping và ScoreNet. |

---

## 1. Problem & Motivation

Supervised **Closed-Set 3D Instance Segmentation** trên indoor scenes phức tạp (ScanNet v2, S3DIS).

## 2. Core Idea & Architecture

- **Key Components & Input:** 3D point cloud; dự đoán song song semantic labels và centroid **offset vectors**; clustering trên **dual coordinate sets** (original & offset-shifted) + **ScoreNet**.
- **Method & Pipeline:** Bottom-up 3D Sparse U-Net kết hợp dual-set clustering và ScoreNet để đánh giá, xếp hạng các proposal masks.

## 3. Datasets & Evaluation Metrics

**Datasets:** ScanNet v2, S3DIS. **Metrics:** 3D Instance Segmentation AP, AP50, AP25.

## 4. Key Results & Limitations

- **Key Results:** Đạt SOTA 3D instance segmentation thời điểm công bố, đặt nền móng cho chuỗi nghiên cứu bottom-up 3D instance segmentation.
- **Limitations / Trade-offs:** Bị giới hạn trong tập nhãn đóng (*closed-set*), cần nhãn 3D tốn kém và nhạy cảm với ngưỡng bán kính clustering.

## 5. Research Lineage

Trở thành bộ đề xuất 3D tiêu biểu (được dùng trong baseline M3DRef-CLIP của [Multi3DRefer](../3d-datasets-benchmarks/2023-multi3drefer.md)), trước khi kiến trúc Transformer như [Mask3D](2023-mask3d.md) thay thế bước clustering thủ công.

## 6. Citation (IEEE)

> L. Jiang, H. Zhao, S. Shi, S. Liu, C.-W. Fu, and J. Jia, "PointGroup: Dual-Set Point Grouping for 3D Instance Segmentation," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2020, pp. 4867–4876.
