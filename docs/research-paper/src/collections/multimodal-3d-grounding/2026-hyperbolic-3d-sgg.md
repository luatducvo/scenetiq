# Hyperbolic 3D SGG (2026)

> **Hyperbolic Hierarchical 3D Scene Representations for Open-Vocabulary 3D Scene Graph Generation**

<span class="tag">3D Scene Graph</span> <span class="tag">Hyperbolic Geometry</span> <span class="tag">Hierarchical 3D</span> <span class="tag">Open-Vocabulary</span>

| Metadata | Details |
|---|---|
| **Authors** | Haoran Hou, Mingtao Feng, Qing Zhu, Zijie Wu, Jianqiao Luo, Min Liu, Yaonan Wang |
| **Year** | 2026 |
| **Venue & Rank** | **IEEE Transactions on Pattern Analysis and Machine Intelligence (IEEE TPAMI)**, Vol. 48, No. 11, pp. 15365–15381 — **SCIE/Scopus Q1** |
| **Collection** | [C3 — Multimodal Representation, 3D Scene Graphs, Constrained Decoding & 3D Visual Grounding](README.md) |
| **Paper Type** | <span class="role-badge role-followup">Follow-up</span> — Cải thiện Open-Vocabulary 3D Scene Graph Generation bằng biểu diễn phân cấp trong không gian Hyperbolic. |

---

## 1. Problem & Motivation

**Open-Vocabulary 3D Scene Graph Generation (3D SGG)** mô hình hoá đồng thời objects và spatial/semantic predicates trong non-Euclidean space.

## 2. Core Idea & Architecture

- **Key Components & Input:** 3D point cloud; cấu trúc phân cấp 3 tầng (**Scene – Region – Instance**) nhúng trong **Hyperbolic space**; bottom-up optimization và adaptive outlier distance mitigation.
- **Method & Pipeline:** Hyperbolic representation learning kết hợp multi-level hierarchical context; đánh giá định lượng trên 3DSSG và ScanNet ở cả 3 regimes.

## 3. Datasets & Evaluation Metrics

**Datasets:** 3DSSG, ScanNet (closed-set, open-vocabulary, zero-shot). **Metrics:** Object Recall@K, Predicate Recall@K, Relationship Recall@K.

## 4. Key Results & Limitations

- **Key Results:** Giảm mạnh overfitting và semantic mismatch so với flat Euclidean space; đạt SOTA trong open-vocabulary object & predicate prediction.
- **Limitations / Trade-offs:** Tối ưu hoá trong không gian Hyperbolic nhạy cảm với độ cong (*curvature*) và nhiễu ngoại lai, đòi hỏi thiết kế khoảng cách ổn định số học.

## 5. Research Lineage

Mở rộng bài toán đồ thị cảnh 3D từ [3DSSG](../3d-datasets-benchmarks/2020-3dssg.md) và [ConceptGraphs](2024-conceptgraphs.md) sang hình học Hyperbolic để biểu diễn tự nhiên cấu trúc phân cấp Scene–Region–Instance.

## 6. Citation (IEEE)

> H. Hou, M. Feng, Q. Zhu, Z. Wu, J. Luo, M. Liu, and Y. Wang, "Hyperbolic Hierarchical 3D Scene Representations for Open-Vocabulary 3D Scene Graph Generation," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 48, no. 11, pp. 15365–15381, 2026.
