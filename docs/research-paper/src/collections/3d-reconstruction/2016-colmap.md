# COLMAP (2016)

> **Structure-from-Motion Revisited**

<span class="tag">Structure-from-Motion</span> <span class="tag">Bundle Adjustment</span> <span class="tag">Sparse 3D Reconstruction</span> <span class="tag">Camera Pose</span>

| Metadata | Details |
|---|---|
| **Authors** | Johannes L. Schönberger, Jan-Michael Frahm |
| **Year** | 2016 |
| **Venue & Rank** | IEEE/CVF Conference on Computer Vision and Pattern Recognition (**CVPR 2016**) — CORE A\*, Scopus |
| **Collection** | [C1 — 3D Reconstruction, Depth Estimation & Camera Calibration](README.md) |
| **Paper Type** | <span class="role-badge role-pioneer">Pioneer</span> — Chuẩn hóa hệ thống Incremental SfM thực tế và đặt baseline chuẩn vàng cho classical 3D reconstruction. |

---

## 1. Problem & Motivation

Sparse **3D Reconstruction** và camera pose estimation từ bộ ảnh không có thứ tự (*unordered image collections*) trong môi trường thực tế đa dạng.

## 2. Core Idea & Architecture

- **Key Components & Input:** Uncalibrated RGB images; quy trình augmented **geometric verification**, chọn initial image pair, **next best view selection** và incremental **Bundle Adjustment (BA)**.
- **Method & Pipeline:** Thiết kế hệ thống Incremental SfM mã nguồn mở (COLMAP) cải tiến đồng thời bước kiểm chứng hình học, triangulation bền vững và Bundle Adjustment gia tăng; đánh giá đối chứng trên các bộ dữ liệu quy mô lớn ngoài thực tế.

## 3. Datasets & Evaluation Metrics

**Datasets:** Internet photo collections, ETH3D / real-world benchmarks. **Metrics:** Registered images, track length, reprojection error, reconstruction completeness.

## 4. Key Results & Limitations

- **Key Results:** Trở thành chuẩn vàng (*de facto standard*) cho classical SfM trong gần một thập kỷ, cải thiện mạnh completeness, accuracy và khả năng mở rộng so với VisualSFM và Bundler.
- **Limitations / Trade-offs:** Chậm khi số lượng ảnh lớn, dễ thất bại trên vùng ít kết cấu (*textureless*), phản chiếu hoặc view overlap thấp.

## 5. Research Lineage

Đóng vai trò bước tiền xử lý camera pose tiêu chuẩn cho gần như toàn bộ thế hệ sau như [MVSNet](2018-mvsnet.md), [NeRF](2020-nerf.md) và [3D Gaussian Splatting](2023-3dgs.md), trước khi các mô hình feed-forward như [DUSt3R](2024-dust3r.md) và [VGGT](2025-vggt.md) loại bỏ sự phụ thuộc vào SfM truyền thống.

## 6. Citation (IEEE)

> J. L. Schönberger and J.-M. Frahm, "Structure-from-Motion Revisited," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 4104–4113.
