# ISBNet (2023)

> **ISBNet: A 3D Point Cloud Instance Segmentation Network With Instance-Aware Sampling and Box-Aware Dynamic Convolution**

<span class="tag">3D Instance Segmentation</span> <span class="tag">Dynamic Convolution</span> <span class="tag">Cluster-Free</span> <span class="tag">3D Proposals</span>

| Metadata | Details |
|---|---|
| **Authors** | Tuan Duc Ngo, Binh-Son Hua, Khoi Nguyen |
| **Year** | 2023 |
| **Venue & Rank** | IEEE/CVF Conference on Computer Vision and Pattern Recognition (**CVPR 2023**) — CORE A\*, Scopus |
| **Collection** | [C2 — 2D Foundation Segmentation & Open-Vocabulary 3D Instance Segmentation](README.md) |
| **Paper Type** | <span class="role-badge role-followup">Follow-up</span> — Cải thiện 3D instance segmentation theo hướng cluster-free với IA-FPS và Box-Aware Dynamic Convolution. |

---

## 1. Problem & Motivation

**Cluster-Free 3D Point Cloud Instance Segmentation** khắc phục nhược điểm tốc độ chậm và nhạy cảm tham số của các phương pháp clustering truyền thống (như PointGroup) bằng kiến trúc sinh kernel động nhận thức thực thể và hộp bao 3D.

## 2. Core Idea & Architecture

- **Key Components & Input:** 3D point cloud; 3D Sparse U-Net backbone; **Instance-Aware Farthest Point Sampling (IA-FPS)** + Local Aggregation Layer; **Box-Aware Dynamic Convolution (BADC)** giải mã đồng thời 3D binary masks và semantic classes.
- **Method & Pipeline:** Lấy mẫu ứng viên có độ phủ cao (IA-FPS) để tạo instance kernels giàu ngữ cảnh, dự đoán 3D bounding boxes phụ trợ rồi đưa thông tin hộp bao vào phép tích chập động (BADC) nhằm tách sạch các vật thể đặt sát nhau mà không cần clustering hậu kỳ.

## 3. Datasets & Evaluation Metrics

**Datasets:** ScanNetV2, ScanNet200, S3DIS, STPLS3D. **Metrics:** 3D Instance Segmentation AP, AP50, AP25, mPrec, mRec, thời gian suy luận.

## 4. Key Results & Limitations

- **Key Results:** Đạt SOTA trên nhiều benchmarks: **55.9 AP / 76.3 AP50 / 84.5 AP25** trên ScanNetV2, **60.8 AP / 70.5 AP50** trên S3DIS và **49.2 AP** trên STPLS3D, đồng thời chạy nhanh hơn đáng kể so với các mô hình clustering.
- **Limitations / Trade-offs:** Là mô hình supervised closed-set, hiệu năng giảm mạnh khi áp dụng zero-shot sang tập dữ liệu có phân bố hình học và phân loại mới (như class-agnostic proposals trên ScanNet++).

## 5. Research Lineage

Cải tiến trực tiếp dòng bottom-up [PointGroup](2020-pointgroup.md) sang hướng cluster-free dynamic convolution song song với [Mask3D](2023-mask3d.md), và được dùng làm **class-agnostic 3D proposal generator** trong [Open3DIS](2024-open3dis.md).

## 6. Citation (IEEE)

> T. D. Ngo, B.-S. Hua, and K. Nguyen, "ISBNet: A 3D Point Cloud Instance Segmentation Network With Instance-Aware Sampling and Box-Aware Dynamic Convolution," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2023, pp. 13550–13559.
