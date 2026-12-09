# Qwen3-VL (2025)

> **Qwen3-VL Technical Report**

<span class="tag">Multimodal LLM</span> <span class="tag">Vision-Language Model</span> <span class="tag">DeepStack</span> <span class="tag">Interleaved-MRoPE</span>

| Metadata | Details |
|---|---|
| **Authors** | Shuai Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui Chen, Zesen Cheng *et al.* (Qwen Team, Alibaba Group) |
| **Year** | 2025 |
| **Venue & Rank** | **arXiv Technical Report** (`arXiv:2511.21631`, Alibaba Qwen Team) — Foundation Vision-Language Model |
| **Collection** | [C3 — Multimodal Representation, 3D Scene Graphs, Constrained Decoding & 3D Visual Grounding](README.md) |
| **Paper Type** | <span class="role-badge role-foundation">Foundation</span> — Multimodal Foundation VLM thế hệ mới với DeepStack, Interleaved-MRoPE và ngữ cảnh 256K tokens. |

---

## 1. Problem & Motivation

**General-Purpose Multimodal Foundation Model** thế hệ mới thống nhất năng lực hiểu văn bản thuần, thị giác độ phân giải cao, video dài (256K context), suy luận không gian 2D/3D và năng lực agentic tool-use trên cả cấu hình Dense (2B–32B) và MoE (30B-A3B, 235B-A22B).

## 2. Core Idea & Architecture

- **Key Components & Input:** Interleaved text, multi-resolution images và long videos (tối đa **256K tokens**); Vision Transformer với **DeepStack** multi-level visual feature injection và **Interleaved-MRoPE** (Multimodal Rotary Position Embedding) kèm text-based timestamp alignment.
- **Method & Pipeline:** DeepStack trích xuất đặc trưng thị giác từ 3 tầng (thấp, trung, cao) của ViT rồi cộng thẳng vào 3 tầng đầu của LLM giúp giữ trọn chi tiết nhỏ mà không phình độ dài chuỗi; kết hợp huấn luyện cân bằng text–vision để duy trì năng lực ngôn ngữ ngang LLM thuần văn bản.

## 3. Datasets & Evaluation Metrics

**Datasets:** MMMU, MathVista, MathVision, DocVQA, InfoVQA, ChartQA, OCRBench, 256K video needle-in-a-haystack và các benchmark spatial/agentic grounding. **Metrics:** Accuracy, ANLS, retrieval accuracy, agentic task success rate.

## 4. Key Results & Limitations

- **Key Results:** Thiết lập SOTA trong nhóm open-weight VLMs trên đa dạng tác vụ từ multimodal reasoning, OCR/document understanding đến spatial grounding; bản nhỏ gọn (như **Qwen3-VL-8B-Instruct**) đủ mạnh cho multi-view captioning, structured query parsing (kết hợp [XGrammar](2025-xgrammar.md)) và 3D visual reasoning (như trong [QVR3D](2026-qvr3d.md)).
- **Limitations / Trade-offs:** Chưa có đầu vào 3D point cloud gốc (vẫn suy luận 3D gián tiếp qua ảnh đa góc nhìn/tọa độ văn bản); suy luận ngữ cảnh rất dài với nhiều ảnh độ phân giải cao vẫn đòi hỏi VRAM đáng kể.

## 5. Research Lineage

Kế thừa thế hệ Qwen2/Qwen2.5-VL và bổ trợ cho các bộ nhúng [CLIP](2021-clip.md) / [SigLIP](2023-siglip.md), trở thành VLM xương sống phổ biến cho các hệ thống 3D visual grounding zero-shot hiện đại như [QVR3D](2026-qvr3d.md) và các pipeline structured captioning/parsing dùng [XGrammar](2025-xgrammar.md).

## 6. Citation (IEEE)

> S. Bai *et al.*, "Qwen3-VL Technical Report," *arXiv preprint arXiv:2511.21631*, 2025.
