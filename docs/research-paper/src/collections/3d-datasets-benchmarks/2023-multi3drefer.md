# Multi3DRefer (2023)

> **Multi3DRefer: Grounding Text Description to Multiple 3D Objects**

<span class="tag">Benchmark</span> <span class="tag">Multi-Target Grounding</span> <span class="tag">Zero-Target</span> <span class="tag">F1@IoU</span>

| Metadata | Details |
|---|---|
| **Authors** | Yiming Zhang, ZeMing Gong, Angel X. Chang |
| **Year** | 2023 |
| **Venue & Rank** | IEEE/CVF International Conference on Computer Vision (**ICCV 2023**) — CORE A\*, Scopus |
| **Collection** | [C4 — 3D Indoor Scene Datasets & Benchmarks](README.md) |
| **Paper Type** | <span class="role-badge role-benchmark">Benchmark</span> — Mở rộng chuẩn đánh giá 3D Visual Grounding sang số lượng đối tượng đích linh hoạt (Zero/Single/Multiple Targets). |

---

## 1. Problem & Motivation

Tổng quát hoá bài toán **3D Visual Grounding** từ single-target (ScanRefer) sang **flexible number of targets**: **Zero Target (ZT)**, **Single Target (ST)** và **Multiple Targets (MT)**.

## 2. Core Idea & Architecture

- **Key Components & Input:** Tập **Multi3DRefer** (61,926 natural language descriptions cho 11,609 objects trên ScanNet, tăng cường bằng ChatGPT + kiểm duyệt thủ công); mô hình baseline **M3DRef-CLIP** (PointGroup + CLIP text & online rendered 2D features + contrastive multimodal Transformer).
- **Method & Pipeline:** Mở rộng ScanRefer với quy trình tạo và kiểm duyệt mô tả cho 0, 1 hoặc nhiều đối tượng đích; đề xuất baseline M3DRef-CLIP kết hợp online 2D rendering để tận dụng CLIP.

## 3. Datasets & Evaluation Metrics

**Scale:** 61,926 descriptions cho 11,609 objects (Zero Target / Single Target / Multiple Targets, w/ & w/o distractors). **Metrics:** Modified F1@0.25, F1@0.5.

## 4. Key Results & Limitations

- **Key Results:** Phơi bày thách thức lớn khi mô hình phải quyết định **không trả về hộp nào** (Zero Target) hoặc **trả về đầy đủ mọi đối tượng khớp** (Multiple Targets); đồng thời M3DRef-CLIP vượt SOTA trên cả ScanRefer gốc.
- **Limitations / Trade-offs:** Một phần mô tả mở rộng được sinh bán tự động qua LLM nên vẫn cần kiểm soát độ tự nhiên và sai số kế thừa từ ScanNet.

## 5. Research Lineage

Khắc phục giả định cứng *mỗi câu chỉ có đúng 1 target* của [ScanRefer](2020-scanrefer.md) và [Nr3D / ReferIt3D](2020-nr3d-referit3d.md), tiến gần hơn tới ứng dụng truy vấn thực tế và robot học.

## 6. Citation (IEEE)

> Y. Zhang, Z. Gong, and A. X. Chang, "Multi3DRefer: Grounding Text Description to Multiple 3D Objects," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2023, pp. 15225–15236.
