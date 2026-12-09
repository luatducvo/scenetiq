# ScanRefer (2020)

> **ScanRefer: 3D Object Localization in RGB-D Scans using Natural Language**

<span class="tag">Benchmark</span> <span class="tag">3D Visual Grounding</span> <span class="tag">Natural Language</span> <span class="tag">Single-Target</span>

| Metadata | Details |
|---|---|
| **Authors** | Dave Zhenyu Chen, Angel X. Chang, Matthias Nießner |
| **Year** | 2020 |
| **Venue & Rank** | European Conference on Computer Vision (**ECCV 2020**) — CORE A\*, Scopus |
| **Collection** | [C4 — 3D Indoor Scene Datasets & Benchmarks](README.md) |
| **Paper Type** | <span class="role-badge role-benchmark">Benchmark</span> — Chuẩn hóa benchmark 3D Visual Grounding trên ScanNet (kiêm Pioneer khai sinh bài toán 3D Visual Grounding). |

---

## 1. Problem & Motivation

Khai sinh benchmark **3D Visual Grounding** (định vị 3D bounding box của target object trong RGB-D scans từ natural language descriptions).

## 2. Core Idea & Architecture

- **Key Components & Input:** 3D point cloud (kèm RGB/multi-view features) + text query; 3D object detector (VoteNet) + text encoder + multimodal fusion; tập **ScanRefer** (51,583 descriptions cho 11,046 objects trên 800 ScanNet scenes).
- **Method & Pipeline:** Xây dựng dataset gán nhãn ngôn ngữ tự nhiên quy mô lớn trên ScanNet và mạng multimodal 3D grounding đầu-cuối, so sánh với 2D-to-3D projection baselines.

## 3. Datasets & Evaluation Metrics

**Scale:** 51,583 natural language descriptions cho 11,046 objects trên 800 ScanNet scenes (Unique / Multiple). **Metrics:** Acc@0.25, Acc@0.5.

## 4. Key Results & Limitations

- **Key Results:** Vượt xa các 2D-to-3D baselines (bị giới hạn single-frame FoV); trở thành benchmark cốt lõi cho hầu hết nghiên cứu 3D Visual Grounding.
- **Limitations / Trade-offs:** Giả định cứng mỗi câu mô tả chỉ ánh xạ tới đúng 1 đối tượng duy nhất (*single-target*), chưa xử lý truy vấn 0 hoặc nhiều đích.

## 5. Research Lineage

Xây dựng trên [ScanNet](2017-scannet.md), trực tiếp mở đường cho [Scan2Cap](../multimodal-3d-grounding/2021-scan2cap.md), [Multi3DRefer](2023-multi3drefer.md), [LLM-Grounder](../multimodal-3d-grounding/2024-llm-grounder.md) và [ZSVG3D](../multimodal-3d-grounding/2024-zsvg3d.md).

## 6. Citation (IEEE)

> D. Z. Chen, A. X. Chang, and M. Nießner, "ScanRefer: 3D Object Localization in RGB-D Scans Using Natural Language," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2020, pp. 202–221.
