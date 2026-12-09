# XGrammar (2025)

> **XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models**

<span class="tag">Constrained Decoding</span> <span class="tag">JSON Schema</span> <span class="tag">Context-Free Grammar</span> <span class="tag">LLM Systems</span>

| Metadata | Details |
|---|---|
| **Authors** | Yixin Dong, Charlie F. Ruan, Yaxing Cai, Ruihang Lai, Ziyi Xu, Yilong Zhao, Tianqi Chen |
| **Year** | 2025 |
| **Venue & Rank** | Conference on Machine Learning and Systems (**MLSys 2025**) — Top ML Systems Conference |
| **Collection** | [C3 — Multimodal Representation, 3D Scene Graphs, Constrained Decoding & 3D Visual Grounding](README.md) |
| **Paper Type** | <span class="role-badge role-foundation">Foundation</span> — Hệ thống hạ tầng nền tảng cho Constrained Decoding / Structured Generation đạt tăng tốc đến 100× với overhead gần bằng 0. |

---

## 1. Problem & Motivation

**Structured Generation / Constrained Decoding** theo JSON Schema & CFG cho LLM agents và multimodal pipelines.

## 2. Core Idea & Architecture

- **Key Components & Input:** JSON Schema / CFG grammar; vocabulary splitting thành **context-independent tokens** (>99%) và **context-dependent tokens**; adaptive mask caching, persistent stack và GPU inference co-design.
- **Method & Pipeline:** Systems co-design kết hợp tối ưu hoá Pushdown Automaton (PDA) và benchmarking trên nhiều open-source LLMs.

## 3. Datasets & Evaluation Metrics

**Datasets:** JSON Schema & CFG structured generation workloads trên nhiều open-source LLMs (Llama, Qwen…). **Metrics:** Per-token mask latency, end-to-end throughput, 100% schema validity.

## 4. Key Results & Limitations

- **Key Results:** Đạt **up to 100× speedup** cho grammar execution so với baselines; tích hợp vào LLM serving đạt **near-zero overhead** trong khi đảm bảo 100% valid structured output.
- **Limitations / Trade-offs:** Ép cứng cú pháp schema không tự động đảm bảo tính đúng ngữ nghĩa; văn phạm đệ quy quá sâu vẫn tạo chi phí xử lý stack runtime.

## 5. Research Lineage

Giải quyết nút thắt độ trễ của constrained decoding, cho phép các hệ thống LLM/VLM (như visual programming, structured captioning và tool-calling agents) đảm bảo đầu ra đúng lược đồ ở tốc độ production.

## 6. Citation (IEEE)

> Y. Dong, C. F. Ruan, Y. Cai, R. Lai, Z. Xu, Y. Zhao, and T. Chen, "XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models," in *Proc. Conf. Mach. Learn. Syst. (MLSys)*, 2025.
