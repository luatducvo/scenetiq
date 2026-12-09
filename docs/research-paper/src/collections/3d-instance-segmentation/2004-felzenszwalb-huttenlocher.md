# Felzenszwalb–Huttenlocher (2004)

> **Efficient Graph-Based Image Segmentation**

<span class="tag">Graph Segmentation</span> <span class="tag">Superpoints</span> <span class="tag">Over-Segmentation</span> <span class="tag">Minimum Spanning Tree</span>

| Metadata | Details |
|---|---|
| **Authors** | Pedro F. Felzenszwalb, Daniel P. Huttenlocher |
| **Year** | 2004 |
| **Venue & Rank** | **International Journal of Computer Vision (IJCV)**, Vol. 59, No. 2, pp. 167–181 — **SCIE/Scopus Q1** |
| **Collection** | [C2 — 2D Foundation Segmentation & Open-Vocabulary 3D Instance Segmentation](README.md) |
| **Paper Type** | <span class="role-badge role-pioneer">Pioneer</span> — Định nghĩa thuật toán phân đoạn đồ thị MST ngưỡng thích ứng O(m log m), nền tảng sinh 3D superpoints. |

---

## 1. Problem & Motivation

**Efficient Graph-Based Segmentation** phân hoạch đồ thị biểu diễn ảnh (hoặc mesh 3D) thành các vùng đồng nhất bảo toàn ranh giới chi tiết mà vẫn đạt thời gian chạy gần tuyến tính $O(m \log m)$.

## 2. Core Idea & Architecture

- **Key Components & Input:** Đồ thị vô hướng $G = (V, E)$ với trọng số cạnh đo độ khác biệt cục bộ (màu sắc/cường độ trên ảnh, hoặc pháp tuyến & độ cong hình học trên 3D mesh); tiêu chí gộp thích ứng phụ thuộc kích thước vùng thông qua tham số ngưỡng $k$.
- **Method & Pipeline:** Sắp xếp các cạnh theo trọng số tăng dần (tương tự thuật toán Kruskal cho Minimum Spanning Tree) và gộp hai thành phần liên thông khi trọng số cạnh nối nhỏ hơn độ biến thiên nội tại tối thiểu của hai thành phần cộng biên thích ứng $k / |C|$.

## 3. Datasets & Evaluation Metrics

**Datasets:** Ảnh tự nhiên (BSDS / ảnh thực tế trong bài báo gốc); về sau được mở rộng chuẩn hoá cho 3D mesh over-segmentation trên [ScanNet](../3d-datasets-benchmarks/2017-scannet.md) và [ScanNet++](../3d-datasets-benchmarks/2023-scannetpp.md). **Metrics:** Độ giữ biên (boundary recall), tính đồng nhất vùng và tốc độ thực thi.

## 4. Key Results & Limitations

- **Key Results:** Thuật toán cực nhanh ($O(m \log m)$), không cần biết trước số cụm, có chứng minh lý thuyết tránh đồng thời *over-segmentation* lẫn *under-segmentation* và trở thành bộ tạo **3D superpoints** mặc định trên mesh trong hệ sinh thái ScanNet.
- **Limitations / Trade-offs:** Hoàn toàn dựa trên đặc trưng hình học/màu sắc bậc thấp (không có ngữ nghĩa); chọn sai tham số $k$ dễ gây gộp nhầm các vật thể tiếp xúc cùng mặt phẳng hoặc chia vụn bề mặt nhiễu.

## 5. Research Lineage

Đặt nền móng cho bước tạo **3D superpoints** trên mesh trong [ScanNet](../3d-datasets-benchmarks/2017-scannet.md), trực tiếp cung cấp các đơn vị cơ sở cho hầu hết phương pháp 2D-to-3D mask lifting và 3D instance segmentation hiện đại như [Open3DIS](2024-open3dis.md), [SAI3D](2024-sai3d.md) và [MV3DIS](2026-mv3dis.md).

## 6. Citation (IEEE)

> P. F. Felzenszwalb and D. P. Huttenlocher, "Efficient Graph-Based Image Segmentation," *Int. J. Comput. Vis. (IJCV)*, vol. 59, no. 2, pp. 167–181, 2004.
