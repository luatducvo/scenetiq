# SigLIP (2023)

> **Sigmoid Loss for Language Image Pre-Training**

<span class="tag">Vision-Language</span> <span class="tag">Sigmoid Loss</span> <span class="tag">SigLiT</span> <span class="tag">Zero-Shot Retrieval</span>

| Metadata | Details |
|---|---|
| **Authors** | Xiaohua Zhai, Basil Mustafa, Alexander Kolesnikov, Lucas Beyer |
| **Year** | 2023 |
| **Venue & Rank** | IEEE/CVF International Conference on Computer Vision (**ICCV 2023**, Oral) — CORE A\*, Scopus |
| **Collection** | [C3 — Multimodal Representation, 3D Scene Graphs, Constrained Decoding & 3D Visual Grounding](README.md) |
| **Paper Type** | <span class="role-badge role-foundation">Foundation</span> — Vision-Language Foundation Model thay softmax contrastive loss bằng pairwise sigmoid loss hiệu quả và bền vững hơn. |

---

## 1. Problem & Motivation

**Vision-Language Pre-Training** dùng pairwise sigmoid loss thay thế global softmax contrastive loss của CLIP.

## 2. Core Idea & Architecture

- **Key Components & Input:** **Pairwise sigmoid loss**; batch sizes từ nhỏ đến 1M; **Locked-image Tuning (SigLiT)**.
- **Method & Pipeline:** Thực nghiệm đối chứng quy mô lớn giữa Sigmoid loss và Softmax contrastive loss trên WebLI, khảo sát ảnh hưởng của batch size và label noise.

## 3. Datasets & Evaluation Metrics

**Datasets:** WebLI + ImageNet zero-shot & multilingual retrieval benchmarks. **Metrics:** ImageNet Zero-Shot Top-1, Recall@K, TPU training efficiency.

## 4. Key Results & Limitations

- **Key Results:** Đạt **84.5% ImageNet zero-shot accuracy** chỉ với 4 TPUv4 trong 2 ngày (SigLiT); vượt Softmax ở batch nhỏ, đạt đỉnh hiệu quả quanh batch 32k và bền vững hơn trước label noise.
- **Limitations / Trade-offs:** Vẫn giới hạn độ dài văn bản đầu vào (thường 64 tokens) và kém chính xác hơn VLM sinh ngôn ngữ khi xử lý quan hệ không gian phức tạp.

## 5. Research Lineage

Cải tiến trực tiếp hàm mất mát của [CLIP](2021-clip.md), trở thành bộ mã hoá ảnh–văn bản thế hệ mới (SigLIP / SigLIP2) cho các hệ thống truy hồi đa phương thức hiện đại.

## 6. Citation (IEEE)

> X. Zhai, B. Mustafa, A. Kolesnikov, and L. Beyer, "Sigmoid Loss for Language Image Pre-Training," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2023, pp. 11975–11986.
