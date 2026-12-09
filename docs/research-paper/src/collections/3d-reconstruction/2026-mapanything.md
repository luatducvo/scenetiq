# MapAnything (2026)

> **MapAnything: Universal Feed-Forward Metric 3D Reconstruction**

<span class="tag">Metric 3D Reconstruction</span> <span class="tag">Feed-Forward 3D</span> <span class="tag">Factored Geometry</span> <span class="tag">Multi-Modal Inputs</span>

| Metadata | Details |
|---|---|
| **Authors** | Nikhil Keetha, Norman Müller, Johannes Schönberger, Lorenzo Porzi, Yuchen Zhang, Tobias Fischer, Arno Knapitsch, Duncan Zauss, Ethan Weber, Nelson Antunes, Jonathon Luiten, Manuel Lopez-Antequera, Samuel Rota Bulò, Christian Richardt, Deva Ramanan, Sebastian Scherer, Peter Kontschieder |
| **Year** | 2026 *(arXiv 2025, arXiv:2509.13414)* |
| **Venue & Rank** | International Conference on 3D Vision (**3DV 2026**) — CORE B / Top 3D Vision Conference, Scopus |
| **Collection** | [C1 — 3D Reconstruction, Depth Estimation & Camera Calibration](README.md) |
| **Paper Type** | <span class="role-badge role-foundation">Foundation</span> — Universal Feed-Forward Metric 3D Foundation Model giải quyết >12 tác vụ tái dựng 3D trong một kiến trúc thống nhất. |

---

## 1. Problem & Motivation

**Universal Feed-Forward Metric 3D Reconstruction** giải quyết đồng thời hơn 12 tác vụ tái dựng 3D (uncalibrated SfM, MVS, depth completion, camera calibration, localization…) trong một kiến trúc thống nhất, nhận đầu vào linh hoạt từ ảnh thuần RGB đến các thông tin hình học phụ trợ tuỳ chọn.

## 2. Core Idea & Architecture

- **Key Components & Input:** $N$ ảnh RGB cùng các tín hiệu hình học tuỳ chọn (camera intrinsics, poses, sparse/dense depth); Transformer backbone hợp nhất visual tokens và geometric tokens với probabilistic input dropout khi huấn luyện.
- **Method & Pipeline:** Thay biểu diễn pointmap gắn chặt bằng **factored multi-view scene geometry** gồm: (1) per-view ray maps, (2) local up-to-scale depth maps, (3) camera poses tương đối và (4) **global metric scale factor** nâng toàn bộ tái dựng lên hệ toạ độ mét nhất quán.

## 3. Datasets & Evaluation Metrics

**Datasets:** Huấn luyện trên 13 bộ dữ liệu thực và tổng hợp (>200k cảnh: ScanNet, ScanNet++ v2, TartanAirV2, Mapillary, BlendedMVS, ETH3D…); đánh giá đa tác vụ trên ETH3D, ScanNet++ v2, TartanAirV2. **Metrics:** Metric 3D pointmap accuracy, camera pose AUC, depth AbsRel, single-view calibration error.

## 4. Key Results & Limitations

- **Key Results:** Đạt SOTA hoặc vượt trội các mô hình chuyên biệt (như [VGGT](2025-vggt.md) và Pow3R-BA) trên nhiều tác vụ tái dựng metric 3D; độ chính xác tăng mượt khi bổ sung intrinsics, pose hoặc depth đầu vào.
- **Limitations / Trade-offs:** Độ phức tạp bộ nhớ tăng theo số lượng góc nhìn đầu vào đồng thời; các cảnh quy mô cực lớn vẫn cần ghép nối nhiều cụm khung hình hoặc tinh chỉnh hậu kỳ.

## 5. Research Lineage

Khắc phục nhược điểm biểu diễn pointmap rối (entangled) và thiếu tỉ lệ mét tuyệt đối của [DUSt3R](2024-dust3r.md) và [VGGT](2025-vggt.md), kết nối trực tiếp giữa [COLMAP](2016-colmap.md) cổ điển và thế hệ feed-forward metric 3D foundation models (song hành cùng [Depth Anything 3](2026-depth-anything-3.md)).

## 6. Citation (IEEE)

> N. Keetha *et al.*, "MapAnything: Universal Feed-Forward Metric 3D Reconstruction," in *Proc. Int. Conf. 3D Vis. (3DV)*, 2026.
