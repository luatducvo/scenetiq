# Scan2Cap (2021)

> **Scan2Cap: Context-Aware Dense Captioning in RGB-D Scans**

<span class="tag">3D Dense Captioning</span> <span class="tag">Relational Graph</span> <span class="tag">Context-Aware</span> <span class="tag">RGB-D</span>

| Metadata | Details |
|---|---|
| **Authors** | Zhenyu Chen, Ali Gholami, Matthias Nießner, Angel X. Chang |
| **Year** | 2021 |
| **Venue & Rank** | IEEE/CVF Conference on Computer Vision and Pattern Recognition (**CVPR 2021**) — CORE A\*, Scopus |
| **Collection** | [C3 — Multimodal Representation, 3D Scene Graphs, Constrained Decoding & 3D Visual Grounding](README.md) |
| **Paper Type** | <span class="role-badge role-pioneer">Pioneer</span> — Định nghĩa bài toán 3D Dense Captioning trong RGB-D scans cùng baseline context-aware đầu tiên. |

---

## 1. Problem & Motivation

**3D Dense Captioning**: sinh mô tả ngôn ngữ tự nhiên cho từng đối tượng trong cảnh 3D có xét đến spatial context xung quanh.

## 2. Core Idea & Architecture

- **Key Components & Input:** 3D point cloud + multi-view 2D features; **relational message-passing graph** giữa 3D object proposals và context-aware caption decoder.
- **Method & Pipeline:** Joint 3D detection + relational graph + context-aware attention captioning decoder.

## 3. Datasets & Evaluation Metrics

**Datasets:** ScanRefer, Nr3D. **Metrics:** CIDEr, BLEU-4, METEOR, ROUGE-L at 0.25 & 0.5 3D IoU (m@0.25IoU, m@0.5IoU).

## 4. Key Results & Limitations

- **Key Results:** Vượt xa các baselines captioning độc lập từng vật, chứng minh giá trị của per-instance semantic descriptions trong kết nối 3D geometry với ngôn ngữ.
- **Limitations / Trade-offs:** Phụ thuộc tập nhãn huấn luyện 3D–text cố định trên ScanNet, khó tổng quát sang vật thể ngoài phân bố (*out-of-distribution*).

## 5. Research Lineage

Bài toán đối ngẫu với [ScanRefer](../3d-datasets-benchmarks/2020-scanrefer.md) (3D-to-text thay vì text-to-3D), đặt tiền đề cho việc gán mô tả cấp thực thể bằng VLM trong [ConceptGraphs](2024-conceptgraphs.md).

## 6. Citation (IEEE)

> Z. Chen, A. Gholami, M. Nießner, and A. X. Chang, "Scan2Cap: Context-Aware Dense Captioning in RGB-D Scans," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2021, pp. 3193–3203.
