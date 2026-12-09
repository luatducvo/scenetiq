# Depth Anything 3 (2026)

> **Depth Anything 3: Recovering the Visual Space from Any Views**

<span class="tag">Feed-Forward 3D</span> <span class="tag">Depth-Ray Prediction</span> <span class="tag">Multi-View Geometry</span> <span class="tag">Camera Pose</span>

| Metadata | Details |
|---|---|
| **Authors** | Haotong Lin, Sili Chen, Jun Hao Liew, Donny Y. Chen, Zhenyu Li, Yang Zhao, Sida Peng, Hengkai Guo, Xiaowei Zhou, Guang Shi, Jiashi Feng, Bingyi Kang |
| **Year** | 2026 *(arXiv 2025, arXiv:2511.10647)* |
| **Venue & Rank** | International Conference on Learning Representations (**ICLR 2026**) — CORE A\*, Scopus |
| **Collection** | [C1 — 3D Reconstruction, Depth Estimation & Camera Calibration](README.md) |
| **Paper Type** | <span class="role-badge role-foundation">Foundation</span> — Universal 3D Visual Geometry Foundation Model từ số lượng góc nhìn bất kỳ bằng plain ViT và depth-ray prediction. |

---

## 1. Problem & Motivation

**Universal Feed-Forward 3D Spatial Geometry Recovery** từ số lượng góc nhìn bất kỳ (đơn ảnh, đa ảnh hoặc video), có hoặc không có camera poses đi kèm, sử dụng thiết kế tối giản thay vì các kiến trúc đa nhánh phức tạp.

## 2. Core Idea & Architecture

- **Key Components & Input:** 1 đến $N$ ảnh RGB (kèm camera poses tuỳ chọn); một **plain Vision Transformer backbone** (DINOv2) với cross-view self-attention thích ứng theo đầu vào + Camera Encoder tuỳ chọn + **Dual-DPT Head**.
- **Method & Pipeline:** Dự đoán thống nhất cặp mục tiêu **depth map và ray map** cho từng khung hình (thay vì tách rời nhiều nhánh multi-task), đủ để suy ra đồng thời camera extrinsics/intrinsics và 3D geometry nhất quán đa góc nhìn chỉ qua một lượt suy luận.

## 3. Datasets & Evaluation Metrics

**Datasets:** Huấn luyện trên tập dữ liệu học thuật công khai; đánh giá trên **DA3-BENCH** (7-Scenes, DTU, ETH3D, HiRoom, ScanNet++) cùng các benchmark monocular depth chuẩn. **Metrics:** Camera pose AUC, geometric accuracy/completeness, AbsRel, δ1.

## 4. Key Results & Limitations

- **Key Results:** Vượt mạnh [VGGT](2025-vggt.md) trung bình **+35.7%–44.3%** về độ chính xác camera pose và **+23.6%–25.1%** về độ chính xác hình học đa góc nhìn; đồng thời ngang bằng hoặc vượt Depth Anything V2 ở monocular depth.
- **Limitations / Trade-offs:** Độ phân giải xử lý nội bộ còn bị giới hạn bởi bộ nhớ GPU khi số lượng khung hình lớn; tái dựng cảnh rất rộng hoặc chuỗi video dài vẫn cần chia đoạn (chunking) hoặc kết hợp TSDF/SLAM.

## 5. Research Lineage

Mở rộng trực tiếp dòng [Depth Anything](2024-depth-anything.md) từ monocular depth sang multi-view feed-forward 3D foundation model kế thừa tinh thần của [DUSt3R](2024-dust3r.md) và [VGGT](2025-vggt.md), đồng thời đặt nền tảng cho các hệ thống tái dựng 3D không cần hiệu chỉnh camera.

## 6. Citation (IEEE)

> H. Lin, S. Chen, J. H. Liew, D. Y. Chen, Z. Li, Y. Zhao, S. Peng, H. Guo, X. Zhou, G. Shi, J. Feng, and B. Kang, "Depth Anything 3: Recovering the Visual Space from Any Views," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2026.
