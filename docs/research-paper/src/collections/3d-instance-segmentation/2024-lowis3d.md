# Lowis3D (2024)

> **Lowis3D: Language-Driven Open-World Instance-Level 3D Scene Understanding**

<span class="tag">Open-World 3D</span> <span class="tag">Language-Driven</span> <span class="tag">Debiased Localization</span> <span class="tag">Panoptic 3D</span>

| Metadata | Details |
|---|---|
| **Authors** | Runyu Ding, Jihan Yang, Chuhui Xue, Wenqing Zhang, Song Bai, Xiaojuan Qi |
| **Year** | 2024 |
| **Venue & Rank** | **IEEE Transactions on Pattern Analysis and Machine Intelligence (IEEE TPAMI)** — **SCIE/Scopus Q1** |
| **Collection** | [C2 — 2D Foundation Segmentation & Open-Vocabulary 3D Instance Segmentation](README.md) |
| **Paper Type** | <span class="role-badge role-followup">Follow-up</span> — Cải thiện khả năng tổng quát hóa open-world 3D semantic, instance và panoptic segmentation trên novel classes. |

---

## 1. Problem & Motivation

**Open-World 3D Scene Understanding** (semantic, instance, panoptic segmentation) không phụ thuộc closed-set 3D annotations.

## 2. Core Idea & Architecture

- **Key Components & Input:** 3D point cloud + multi-view images; **image-bridged point-language association** (VLM/captioning + CLIP); **debiased instance localization** module.
- **Method & Pipeline:** Chưng cất 2D vision-language knowledge (captioning + CLIP) sang 3D backbone kết hợp cơ chế localization khử thiên lệch về base classes.

## 3. Datasets & Evaluation Metrics

**Datasets:** ScanNet, ScanNet200, Replica. **Metrics:** 3D Semantic mIoU, Instance AP/AP50, Panoptic PQ (base vs. novel).

## 4. Key Results & Limitations

- **Key Results:** Cải thiện mạnh trên novel classes ở cả 3 tác vụ (tăng từ ~34.5% lên ~65.3% ở semantic, 21.8%–54.0% ở instance và 14.7%–43.3% ở panoptic segmentation).
- **Limitations / Trade-offs:** Cần quá trình huấn luyện chưng cất 3D phức tạp, kém linh hoạt hơn các pipeline training-free khi nâng cấp mô hình nền tảng 2D mới.

## 5. Research Lineage

Công trình tạp chí Q1 hệ thống hoá hướng học open-world 3D cấp thực thể bắc cầu qua captioning + CLIP, song hành với nhánh training-free như [Open3DIS](2024-open3dis.md) và [MV3DIS](2026-mv3dis.md).

## 6. Citation (IEEE)

> R. Ding, J. Yang, C. Xue, W. Zhang, S. Bai, and X. Qi, "Lowis3D: Language-Driven Open-World Instance-Level 3D Scene Understanding," *IEEE Trans. Pattern Anal. Mach. Intell.*, 2024.
