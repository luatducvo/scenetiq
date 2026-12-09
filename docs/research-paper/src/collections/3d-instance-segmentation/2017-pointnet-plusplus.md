# PointNet++ (2017)

> **PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space**

<span class="tag">Point Cloud</span> <span class="tag">Hierarchical Features</span> <span class="tag">Farthest Point Sampling</span> <span class="tag">Multi-Scale Grouping</span>

| Metadata | Details |
|---|---|
| **Authors** | Charles R. Qi, Li Yi, Hao Su, Leonidas J. Guibas |
| **Year** | 2017 |
| **Venue & Rank** | Advances in Neural Information Processing Systems (**NeurIPS 2017**) — CORE A\*, Scopus |
| **Collection** | [C2 — 2D Foundation Segmentation & Open-Vocabulary 3D Instance Segmentation](README.md) |
| **Paper Type** | <span class="role-badge role-followup">Follow-up</span> — Cải thiện PointNet bằng học đặc trưng hình học phân cấp đa tỉ lệ trong không gian metric. |

---

## 1. Problem & Motivation

Khắc phục hạn chế thiếu local geometric context của PointNet bằng **hierarchical multi-scale feature learning**.

## 2. Core Idea & Architecture

- **Key Components & Input:** Non-uniform 3D point clouds; **Farthest Point Sampling (FPS)**, **Multi-Scale / Multi-Resolution Grouping (MSG/MRG)** và hierarchical feature propagation.
- **Method & Pipeline:** Áp dụng đệ quy PointNet trên các local neighborhoods lồng nhau trong metric space để học cấu trúc hình học từ fine đến coarse.

## 3. Datasets & Evaluation Metrics

**Datasets:** ModelNet40, ScanNet, SHREC15. **Metrics:** Classification Accuracy, 3D Semantic Segmentation mIoU.

## 4. Key Results & Limitations

- **Key Results:** Cải thiện rõ rệt local geometric representation và độ bền trước non-uniform point clouds; trở thành backbone chuẩn cho nhiều mạng 3D.
- **Limitations / Trade-offs:** Bước lấy mẫu FPS và tìm lân cận đa tỉ lệ chậm hơn mạng sparse convolution khi xử lý cảnh lớn hàng trăm nghìn điểm.

## 5. Research Lineage

Kế thừa [PointNet](2017-pointnet.md) và trở thành backbone tiêu chuẩn cho thế hệ mạng phát hiện/định vị 3D như VoteNet trong [ScanRefer](../3d-datasets-benchmarks/2020-scanrefer.md).

## 6. Citation (IEEE)

> C. R. Qi, L. Yi, H. Su, and L. J. Guibas, "PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 30, 2017.
