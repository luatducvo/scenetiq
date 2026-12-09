# MiDaS (2022)

> **Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-Shot Cross-Dataset Transfer**

<span class="tag">Monocular Depth</span> <span class="tag">Zero-Shot Transfer</span> <span class="tag">Scale-Invariant Loss</span> <span class="tag">Multi-Dataset Mixing</span>

| Metadata | Details |
|---|---|
| **Authors** | René Ranftl, Katrin Lasinger, David Hafner, Konrad Schindler, Vladlen Koltun |
| **Year** | 2022 |
| **Venue & Rank** | **IEEE Transactions on Pattern Analysis and Machine Intelligence (IEEE TPAMI)**, Vol. 44, No. 3 — **SCIE/Scopus Q1** |
| **Collection** | [C1 — 3D Reconstruction, Depth Estimation & Camera Calibration](README.md) |
| **Paper Type** | <span class="role-badge role-foundation">Foundation</span> — Mô hình nền tảng đầu tiên cho Zero-Shot Monocular Depth Estimation đa miền qua trộn dữ liệu quy mô lớn. |

---

## 1. Problem & Motivation

**Zero-Shot Monocular Depth Estimation** tổng quát trên nhiều môi trường indoor và outdoor chưa từng thấy khi huấn luyện.

## 2. Core Idea & Architecture

- **Key Components & Input:** Multi-dataset mixing (bao gồm 3D movie frames); **scale- and shift-invariant loss** kết hợp Pareto-optimal multi-objective optimization.
- **Method & Pipeline:** Multi-dataset training với chiến lược mixing tối ưu và hàm mất mát bất biến theo tỉ lệ/độ dịch; đánh giá hoàn toàn zero-shot cross-dataset.

## 3. Datasets & Evaluation Metrics

**Datasets:** 6 zero-shot benchmarks (NYUv2, KITTI, TUM, ETH3D, Sintel, DIW). **Metrics:** AbsRel, δ1 threshold accuracy, depth ranking error.

## 4. Key Results & Limitations

- **Key Results:** Chứng minh trộn dữ liệu quy mô lớn cùng loss bất biến tỉ lệ giúp monocular depth tổng quát vượt trội trên dữ liệu chưa thấy, mở đường cho Depth Foundation Models.
- **Limitations / Trade-offs:** Chỉ dự đoán relative depth (thiếu scale metric tuyệt đối), cần bước căn chỉnh scale/shift nếu dùng cho tái dựng 3D metric.

## 5. Research Lineage

Đặt nền tảng lý thuyết và chiến lược huấn luyện đa tập dữ liệu trực tiếp dẫn tới thế hệ Depth Foundation Models quy mô hàng chục triệu ảnh như [Depth Anything](2024-depth-anything.md).

## 6. Citation (IEEE)

> R. Ranftl, K. Lasinger, D. Hafner, K. Schindler, and V. Koltun, "Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-Shot Cross-Dataset Transfer," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 44, no. 3, pp. 1623–1637, 2022.
