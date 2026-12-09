# ScanNet (2017)

> **ScanNet: Richly-Annotated 3D Reconstructions of Indoor Scenes**

<span class="tag">Benchmark</span> <span class="tag">3D Reconstruction</span> <span class="tag">3D Instance Segmentation</span> <span class="tag">Superpoints</span>

| Metadata | Details |
|---|---|
| **Authors** | Angela Dai, Angel X. Chang, Manolis Savva, Maciej Halber, Thomas Funkhouser, Matthias Nießner |
| **Year** | 2017 |
| **Venue & Rank** | IEEE/CVF Conference on Computer Vision and Pattern Recognition (**CVPR 2017**) — CORE A\*, Scopus |
| **Collection** | [C4 — 3D Indoor Scene Datasets & Benchmarks](README.md) |
| **Paper Type** | <span class="role-badge role-benchmark">Benchmark</span> — Chuẩn vàng cho 3D indoor reconstruction, semantic & instance segmentation và CAD alignment. |

---

## 1. Problem & Motivation

Large-scale **3D Indoor Reconstruction** & **3D Instance Segmentation** benchmark kèm CAD model alignment cho 3D deep learning.

## 2. Core Idea & Architecture

- **Key Components & Input:** 2.5M RGB-D frames trên **1,513 scans**, tái dựng bằng BundleFusion và gán nhãn 3D instance segmentation qua crowdsourced web UI.
- **Method & Pipeline:** Thiết kế scalable RGB-D capture pipeline trên iPad/handheld sensors, web 3D annotation tool và hidden test evaluation server.

## 3. Datasets & Evaluation Metrics

**Scale:** 2.5M RGB-D frames, 1,513 indoor scans, 20 benchmark classes + CAD models. **Metrics:** Semantic mIoU, Instance AP/AP50/AP25, CAD Retrieval.

## 4. Key Results & Limitations

- **Key Results:** Đặt chuẩn vàng cho toàn bộ cộng đồng 3D Scene Understanding, 3D Instance Segmentation và 3D Visual Grounding.
- **Limitations / Trade-offs:** Độ phân giải hình học từ cảm biến cầm tay bị mờ trên vật thể nhỏ/mỏng và bộ chuẩn gốc chỉ đánh giá 20 lớp phổ biến.

## 5. Research Lineage

Nền tảng dữ liệu trực tiếp sinh ra [ScanRefer](2020-scanrefer.md), [Nr3D / ReferIt3D](2020-nr3d-referit3d.md), [Scan2Cap](../multimodal-3d-grounding/2021-scan2cap.md), [ScanNet200](2022-scannet200.md) và [Multi3DRefer](2023-multi3drefer.md).

## 6. Citation (IEEE)

> A. Dai, A. X. Chang, M. Savva, M. Halber, T. Funkhouser, and M. Nießner, "ScanNet: Richly-Annotated 3D Reconstructions of Indoor Scenes," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2017, pp. 5828–5839.
