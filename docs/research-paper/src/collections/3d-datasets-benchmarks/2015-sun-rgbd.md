# SUN RGB-D (2015)

> **SUN RGB-D: A RGB-D Scene Understanding Benchmark Suite**

<span class="tag">Benchmark</span> <span class="tag">RGB-D</span> <span class="tag">3D Object Detection</span> <span class="tag">Room Layout</span>

| Metadata | Details |
|---|---|
| **Authors** | Shuran Song, Samuel P. Lichtenberg, Jianxiong Xiao |
| **Year** | 2015 |
| **Venue & Rank** | IEEE/CVF Conference on Computer Vision and Pattern Recognition (**CVPR 2015**) — CORE A\*, Scopus |
| **Collection** | [C4 — 3D Indoor Scene Datasets & Benchmarks](README.md) |
| **Paper Type** | <span class="role-badge role-benchmark">Benchmark</span> — Chuẩn hóa benchmark đa cảm biến cho RGB-D scene understanding (3D detection, segmentation, room layout). |

---

## 1. Problem & Motivation

Chuẩn hoá đánh giá **RGB-D Scene Understanding** (3D object detection, semantic segmentation, room layout estimation) trên dữ liệu multi-sensor.

## 2. Core Idea & Architecture

- **Key Components & Input:** 10,335 RGB-D frames từ 4 sensors (Kinect v1/v2, Intel RealSense, Asus Xtion) kèm 146,617 2D polygons và 64,595 3D bounding boxes.
- **Method & Pipeline:** Thu thập, gán nhãn thủ công quy mô lớn và thiết lập open benchmark suite cho 4 tác vụ RGB-D scene understanding.

## 3. Datasets & Evaluation Metrics

**Scale:** 10,335 RGB-D frames (4 sensors), 146,617 2D polygons, 64,595 3D bounding boxes. **Metrics:** 3D Detection mAP, Semantic Accuracy, Room Layout IoU.

## 4. Key Results & Limitations

- **Key Results:** Trở thành benchmark nền tảng đầu tiên thúc đẩy nhánh **3D Object Detection** trong nhà (như Frustum PointNets, VoteNet).
- **Limitations / Trade-offs:** Chỉ là các khung hình RGB-D đơn lẻ (*single-view*), thiếu tái dựng toàn phòng 3D đầy đủ và độ phân giải cảm biến cũ thấp.

## 5. Research Lineage

Điểm khởi đầu của chuẩn đánh giá 3D indoor từ ảnh RGB-D đơn khung hình, trước khi cộng đồng chuyển sang tái dựng toàn phòng như [S3DIS](2016-s3dis.md) và [ScanNet](2017-scannet.md).

## 6. Citation (IEEE)

> S. Song, S. P. Lichtenberg, and J. Xiao, "SUN RGB-D: A RGB-D Scene Understanding Benchmark Suite," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2015, pp. 567–576.
