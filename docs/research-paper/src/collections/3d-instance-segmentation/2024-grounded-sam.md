# Grounded-SAM (2024)

> **Grounded SAM: Assembling Open-World Models for Diverse Visual Tasks**

<span class="tag">Open-Vocabulary 2D</span> <span class="tag">Grounding DINO</span> <span class="tag">SAM</span> <span class="tag">Text-Prompted Segmentation</span>

| Metadata | Details |
|---|---|
| **Authors** | Tianhe Ren, Shilong Liu, Ailing Zeng, Jing Lin, Kunchang Li, He Cao, Jiayu Chen, Xinyu Huang, Yukang Chen, Feng Yan, Zhaoyang Zeng, Hao Zhang, Feng Li, Jie Yang, Hongyang Li, Qing Jiang, Lei Zhang |
| **Year** | 2024 |
| **Venue & Rank** | **arXiv Preprint** (`arXiv:2401.14159`, IDEA Research) — High-Impact Open-World Vision Framework |
| **Collection** | [C2 — 2D Foundation Segmentation & Open-Vocabulary 3D Instance Segmentation](README.md) |
| **Paper Type** | <span class="role-badge role-followup">Follow-up</span> — Mở rộng SAM sang text-prompted open-world segmentation bằng cách ghép Grounding DINO + SAM. |

---

## 1. Problem & Motivation

**Open-World Text-Prompted Detection & Segmentation** khắc phục giới hạn của [SAM](2023-sam.md) (chỉ nhận geometric prompts như điểm/hộp chứ không hiểu trực tiếp văn bản tự do) bằng cách ghép nối các foundation models chuyên biệt.

## 2. Core Idea & Architecture

- **Key Components & Input:** Ảnh 2D + văn bản tự do (text prompt); ghép nối **Grounding DINO** (open-set object detector) với **SAM** (promptable segmenter), có thể mở rộng thêm RAM/BLIP (auto-tagging) hoặc Stable Diffusion (inpainting).
- **Method & Pipeline:** Grounding DINO định vị các 2D bounding boxes ứng với mọi cụm từ trong câu truy vấn → truyền trực tiếp các boxes này làm box prompts cho SAM (hoặc HQ-SAM / [SAM 2](2025-sam2.md)) để sinh pixel-level masks có nhãn mở mà không cần huấn luyện lại.

## 3. Datasets & Evaluation Metrics

**Datasets:** SegInW (Segmentation in the Wild — 25 zero-shot benchmarks) cùng nhiều tác vụ open-world detection, automatic labeling và controllable editing. **Metrics:** Zero-shot mAP, mask quality.

## 4. Key Results & Limitations

- **Key Results:** Đạt **48.7 mAP** zero-shot trên SegInW (Grounding DINO-Base + SAM-Huge), vượt các mô hình thống nhất cùng thời như OpenSeeD và UNINEXT; trở thành bộ trích xuất 2D open-vocabulary mask tiêu chuẩn trong nhiều hệ thống 3D.
- **Limitations / Trade-offs:** Độ chính xác của mask phụ thuộc trực tiếp vào recall/precision của hộp bao do Grounding DINO dự đoán; chạy tuần tự hai mô hình lớn làm tăng độ trễ suy luận.

## 5. Research Lineage

Kết nối ngôn ngữ tự do với [SAM](2023-sam.md) (và phiên bản kế nhiệm Grounded-SAM 2 cùng [SAM 2](2025-sam2.md)), đóng vai trò là bộ sinh 2D mask nền tảng trong [MV3DIS](2026-mv3dis.md), [ConceptGraphs](../multimodal-3d-grounding/2024-conceptgraphs.md) và [VLM-Grounder](../multimodal-3d-grounding/2024-vlm-grounder.md).

## 6. Citation (IEEE)

> T. Ren *et al.*, "Grounded SAM: Assembling Open-World Models for Diverse Visual Tasks," *arXiv preprint arXiv:2401.14159*, 2024.
