# PointNet (2017)

> **PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation**

<span class="tag">Point Cloud</span> <span class="tag">Permutation Invariance</span> <span class="tag">3D Segmentation</span> <span class="tag">T-Net</span>

| Metadata | Details |
|---|---|
| **Authors** | Charles R. Qi, Hao Su, Kaichun Mo, Leonidas J. Guibas |
| **Year** | 2017 |
| **Venue & Rank** | IEEE/CVF Conference on Computer Vision and Pattern Recognition (**CVPR 2017**) — CORE A\*, Scopus |
| **Collection** | [C2 — 2D Foundation Segmentation & Open-Vocabulary 3D Instance Segmentation](README.md) |
| **Paper Type** | <span class="role-badge role-pioneer">Pioneer</span> — Khởi xướng nhánh Point Cloud Deep Learning xử lý trực tiếp tập điểm 3D bất biến hoán vị. |

---

## 1. Problem & Motivation

Học trực tiếp trên unordered **3D point clouds** mà không cần voxelization hay multi-view 2D projection.

## 2. Core Idea & Architecture

- **Key Components & Input:** Unordered 3D point sets `(x, y, z, ...)`; shared MLP kết hợp symmetric **max pooling** (permutation-invariant) và spatial transformer network **T-Net**.
- **Method & Pipeline:** Kiến trúc mạng đầu tiên xử lý trực tiếp point sets bất biến hoán vị, kèm chứng minh lý thuyết về khả năng xấp xỉ hàm tập hợp phổ quát (*universal set function approximation*).

## 3. Datasets & Evaluation Metrics

**Datasets:** ModelNet40, ShapeNet Part, S3DIS. **Metrics:** Overall / Mean-class Accuracy, Part & Semantic mIoU.

## 4. Key Results & Limitations

- **Key Results:** Mở ra toàn bộ nhánh **Point Cloud Deep Learning**, đạt hiệu năng cao và tốc độ vượt trội so với 3D voxel CNNs.
- **Limitations / Trade-offs:** Không khai thác được cấu trúc hình học cục bộ (*local neighborhood geometry*), hạn chế độ chính xác trên cảnh 3D phức tạp.

## 5. Research Lineage

Khởi nguyên của học sâu trực tiếp trên đám mây điểm 3D, được mở rộng ngay sau đó về ngữ cảnh cục bộ phân cấp bởi [PointNet++](2017-pointnet-plusplus.md).

## 6. Citation (IEEE)

> C. R. Qi, H. Su, K. Mo, and L. J. Guibas, "PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2017, pp. 652–660.
