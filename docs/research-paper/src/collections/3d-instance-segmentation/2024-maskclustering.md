# MaskClustering (2024)

> **MaskClustering: View Consensus based Mask Graph Clustering for Open-Vocabulary 3D Instance Segmentation**

<span class="tag">Open-Vocabulary 3D</span> <span class="tag">View Consensus</span> <span class="tag">Mask Graph Clustering</span> <span class="tag">Training-Free</span>

| Metadata | Details |
|---|---|
| **Authors** | Mi Yan, Jiazhao Zhang, Yan Zhu, He Wang |
| **Year** | 2024 |
| **Venue & Rank** | IEEE/CVF Conference on Computer Vision and Pattern Recognition (**CVPR 2024**) — CORE A\*, Scopus |
| **Collection** | [C2 — 2D Foundation Segmentation & Open-Vocabulary 3D Instance Segmentation](README.md) |
| **Paper Type** | <span class="role-badge role-followup">Follow-up</span> — Cải thiện open-vocabulary 3D instance segmentation training-free bằng View Consensus Mask Graph Clustering. |

---

## 1. Problem & Motivation

**Training-Free Open-Vocabulary 3D Instance Segmentation** khắc phục lỗi tích luỹ của các thuật toán gộp mask theo từng cặp khung hình liền kề bằng cơ chế đồng thuận toàn cục trên toàn bộ các góc nhìn (**View Consensus**).

## 2. Core Idea & Architecture

- **Key Components & Input:** Chuỗi ảnh RGB-D có camera poses + 3D point cloud + multi-view 2D masks (SAM / Mask2Former); **Mask Graph** với các nút là 2D masks và trọng số cạnh đo bằng **View Consensus Rate**.
- **Method & Pipeline:** Xây dựng đồ thị toàn cục của mọi 2D masks trong cảnh → đánh giá hai mask có thuộc cùng một vật thể 3D hay không dựa trên tỉ lệ các khung hình khác cùng nhìn thấy cả hai nằm trong cùng một 2D mask (view consensus) → gom cụm lặp trên đồ thị và gán nhãn open-vocabulary qua CLIP.

## 3. Datasets & Evaluation Metrics

**Datasets:** ScanNet200, ScanNet++, Matterport3D. **Metrics:** Class-agnostic và Open-Vocabulary 3D Instance Segmentation AP, AP50, AP25.

## 4. Key Results & Limitations

- **Key Results:** Đạt SOTA training-free trên ScanNet200, Matterport3D và ScanNet++; vượt rõ rệt các phương pháp gộp cục bộ và thậm chí cạnh tranh/vượt các pipeline dùng 3D proposal có giám sát như [OpenMask3D](2023-openmask3d.md).
- **Limitations / Trade-offs:** Không tận dụng triệt để 3D mesh superpoint priors nên biên vật thể có thể kém sắc nét ở vùng ít góc nhìn chồng lấn; hiệu năng phụ thuộc vào độ chính xác của depth và camera poses khi chiếu đa góc nhìn.

## 5. Research Lineage

Giải quyết bài toán bất nhất đa góc nhìn của [OpenMask3D](2023-openmask3d.md) và song hành với [Open3DIS](2024-open3dis.md), [SAI3D](2024-sai3d.md) trước khi [MV3DIS](2026-mv3dis.md) bổ sung 3D-guided mask matching; đồng thời được dùng trực tiếp làm bộ đề xuất 3D không giám sát trong [Z3D](../multimodal-3d-grounding/2026-z3d.md).

## 6. Citation (IEEE)

> M. Yan, J. Zhang, Y. Zhu, and H. Wang, "MaskClustering: View Consensus based Mask Graph Clustering for Open-Vocabulary 3D Instance Segmentation," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2024, pp. 28274–28284.
