# ScanNet++ (2023)

> **ScanNet++: A High-Fidelity Dataset of 3D Indoor Scenes**

<span class="tag">Benchmark</span> <span class="tag">Sub-Millimeter Laser</span> <span class="tag">Long-Tail 3D</span> <span class="tag">Novel View Synthesis</span>

| Metadata | Details |
|---|---|
| **Authors** | Chandan Yeshwanth, Yueh-Cheng Liu, Matthias Nießner, Angela Dai |
| **Year** | 2023 |
| **Venue & Rank** | IEEE/CVF International Conference on Computer Vision (**ICCV 2023**) — CORE A\*, Scopus |
| **Collection** | [C4 — 3D Indoor Scene Datasets & Benchmarks](README.md) |
| **Paper Type** | <span class="role-badge role-benchmark">Benchmark</span> — Chuẩn benchmark thế hệ mới độ chính xác sub-millimeter với đa cảm biến và >1,000 lớp long-tail. |

---

## 1. Problem & Motivation

Next-generation **High-Fidelity 3D Indoor Benchmark** độ chính xác sub-millimeter, multi-sensor và long-tail annotations.

## 2. Core Idea & Architecture

- **Key Components & Input:** Sub-millimeter laser scanner + high-res DSLR + iPhone RGB-D streams; gán nhãn >1,000 semantic classes (**84 instance benchmark classes**).
- **Method & Pipeline:** Multi-device synchronized capture, dense 3D annotation pipeline và public benchmark suite.

## 3. Datasets & Evaluation Metrics

**Scale:** Sub-millimeter laser + DSLR + iPhone RGB-D trên hàng trăm cảnh, >1,000 semantic classes (84 instance benchmark classes). **Metrics:** PSNR/SSIM/LPIPS, Semantic mIoU, Instance AP/AP50/AP25.

## 4. Key Results & Limitations

- **Key Results:** Đặt chuẩn đánh giá khắc nghiệt và chân thực hơn nhiều so với ScanNet cổ điển nhờ sub-millimeter geometry và long-tail objects phong phú.
- **Limitations / Trade-offs:** Dung lượng dữ liệu rất lớn (laser + DSLR + iPhone) và độ khó cao khiến các mô hình hiện tại vẫn đạt mAP còn khiêm tốn.

## 5. Research Lineage

Thế hệ kế nhiệm toàn diện của [ScanNet](2017-scannet.md) và [ScanNet200](2022-scannet200.md), phục vụ đồng thời Novel View Synthesis ([NeRF](../3d-reconstruction/2020-nerf.md), [3DGS](../3d-reconstruction/2023-3dgs.md)) và Open-Vocabulary 3D Instance Segmentation ([Open3DIS](../3d-instance-segmentation/2024-open3dis.md), [SAI3D](../3d-instance-segmentation/2024-sai3d.md), [MV3DIS](../3d-instance-segmentation/2026-mv3dis.md)).

## 6. Citation (IEEE)

> C. Yeshwanth, Y.-C. Liu, M. Nießner, and A. Dai, "ScanNet++: A High-Fidelity Dataset of 3D Indoor Scenes," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2023, pp. 12–22.
