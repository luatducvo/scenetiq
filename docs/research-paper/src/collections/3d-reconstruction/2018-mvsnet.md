# MVSNet (2018)

> **MVSNet: Depth Inference for Unstructured Multi-view Stereo**

<span class="tag">Multi-View Stereo</span> <span class="tag">Dense Depth</span> <span class="tag">3D Cost Volume</span> <span class="tag">Homography Warping</span>

| Metadata | Details |
|---|---|
| **Authors** | Yao Yao, Zixin Luo, Shiwei Li, Tian Fang, Long Quan |
| **Year** | 2018 |
| **Venue & Rank** | European Conference on Computer Vision (**ECCV 2018**) — CORE A\*, Scopus |
| **Collection** | [C1 — 3D Reconstruction, Depth Estimation & Camera Calibration](README.md) |
| **Paper Type** | <span class="role-badge role-pioneer">Pioneer</span> — Khởi xướng nhánh Deep Multi-View Stereo đầu-cuối với 3D cost volume khả vi. |

---

## 1. Problem & Motivation

**Dense Depth Estimation** từ unstructured multi-view images đã biết camera poses phục vụ 3D surface reconstruction.

## 2. Core Idea & Architecture

- **Key Components & Input:** Reference image + source images kèm camera matrices; **differentiable homography warping**, **variance-based 3D cost volume** và 3D CNN regularization.
- **Method & Pipeline:** End-to-end Deep MVS: trích đặc trưng 2D, warp sang frustum của reference camera qua differentiable homography để xây dựng variance-based 3D cost volume độc lập số lượng view, rồi dự đoán depth qua *soft argmin* và residual refinement.

## 3. Datasets & Evaluation Metrics

**Datasets:** DTU, Tanks & Temples. **Metrics:** Accuracy (mm), Completeness (mm), Overall score.

## 4. Key Results & Limitations

- **Key Results:** Khởi xướng làn sóng Deep MVS; đạt kết quả vượt trội trên benchmark DTU (Overall ~0.462 mm) và nhanh hơn nhiều lần so với classical MVS.
- **Limitations / Trade-offs:** Phụ thuộc vào camera poses đã hiệu chỉnh trước (thường từ COLMAP) và tiêu tốn nhiều bộ nhớ GPU với 3D cost volume ở độ phân giải cao.

## 5. Research Lineage

Nối tiếp camera poses từ [COLMAP](2016-colmap.md) bằng học sâu end-to-end cho dense depth, đặt tiền đề cho dòng nghiên cứu multi-view depth inference trước kỷ nguyên [DUSt3R](2024-dust3r.md) và [VGGT](2025-vggt.md).

## 6. Citation (IEEE)

> Y. Yao, Z. Luo, S. Li, T. Fang, and L. Quan, "MVSNet: Depth Inference for Unstructured Multi-View Stereo," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2018, pp. 767–783.
