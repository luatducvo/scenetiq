# Nr3D / ReferIt3D (2020)

> **ReferIt3D: Neural Listeners for Fine-Grained 3D Object Identification in Real-World Scenes**

<span class="tag">Benchmark</span> <span class="tag">Nr3D</span> <span class="tag">Sr3D</span> <span class="tag">View-Dependent Relations</span>

| Metadata | Details |
|---|---|
| **Authors** | Panos Achlioptas, Ahmed Abdelreheem, Fei Xia, Mohamed Elhoseiny, Leonidas J. Guibas |
| **Year** | 2020 |
| **Venue & Rank** | European Conference on Computer Vision (**ECCV 2020**) — CORE A\*, Scopus |
| **Collection** | [C4 — 3D Indoor Scene Datasets & Benchmarks](README.md) |
| **Paper Type** | <span class="role-badge role-benchmark">Benchmark</span> — Chuẩn hóa benchmark fine-grained 3D Visual Grounding tách biệt Easy/Hard và View-Dependent/Independent. |

---

## 1. Problem & Motivation

Benchmark **Fine-Grained 3D Visual Grounding** (**Nr3D** & **Sr3D**) khi cảnh có nhiều same-class distractors, phân tách rõ **view-dependent** và **view-independent** spatial relations.

## 2. Core Idea & Architecture

- **Key Components & Input:** 3D scene objects + utterances (**Nr3D**: 41.5k human utterances thu qua 2-player communication game; **Sr3D**: 83.5k synthetic spatial utterances); graph neural network (**ReferIt3DNet**).
- **Method & Pipeline:** Xây dựng hai benchmarks bổ trợ nhau (Nr3D tự nhiên và Sr3D có cấu trúc) kết hợp neural listener dựa trên GNN.

## 3. Datasets & Evaluation Metrics

**Scale:** Nr3D (41.5k human utterances) + Sr3D (83.5k synthetic utterances) trên ScanNet (Easy/Hard, View-Dep/View-Indep). **Metrics:** Overall Grounding Accuracy.

## 4. Key Results & Limitations

- **Key Results:** Chỉ rõ thách thức lớn nhất của 3D grounding nằm ở nhóm *Hard* và *View-Dependent* (`left`, `right`, `in front of`, `behind`).
- **Limitations / Trade-offs:** Giả định đã biết sẵn ground-truth 3D bounding boxes của mọi vật thể trong cảnh (tách riêng bài toán nhận diện khỏi bài toán phát hiện 3D).

## 5. Research Lineage

Song hành cùng [ScanRefer](2020-scanrefer.md) trở thành cặp benchmark tiêu chuẩn cho mọi mô hình 3D Visual Grounding và spatial reasoning như [ZSVG3D](../multimodal-3d-grounding/2024-zsvg3d.md).

## 6. Citation (IEEE)

> P. Achlioptas, A. Abdelreheem, F. Xia, M. Elhoseiny, and L. J. Guibas, "ReferIt3D: Neural Listeners for Fine-Grained 3D Object Identification in Real-World Scenes," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2020, pp. 422–440.
