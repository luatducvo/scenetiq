# Depth Anything (2024)

> **Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data**

<span class="tag">Monocular Depth</span> <span class="tag">Foundation Model</span> <span class="tag">Semi-Supervised Learning</span> <span class="tag">Data Engine</span>

| Metadata | Details |
|---|---|
| **Authors** | Lihe Yang, Bingyi Kang, Zilong Huang, Xiaogang Xu, Jiashi Feng, Hengshuang Zhao |
| **Year** | 2024 |
| **Venue & Rank** | IEEE/CVF Conference on Computer Vision and Pattern Recognition (**CVPR 2024**) — CORE A\*, Scopus |
| **Collection** | [C1 — 3D Reconstruction, Depth Estimation & Camera Calibration](README.md) |
| **Paper Type** | <span class="role-badge role-foundation">Foundation</span> — Monocular Depth Foundation Model huấn luyện semi-supervised trên 62M ảnh không nhãn. |

---

## 1. Problem & Motivation

**Monocular Depth Foundation Model** quy mô lớn học từ hàng chục triệu ảnh không nhãn ngoài thực tế.

## 2. Core Idea & Architecture

- **Key Components & Input:** ~62M unlabeled images + 1.5M labeled images; strong data augmentation (**challenging optimization targets**) và semantic auxiliary supervision từ DINOv2 encoder.
- **Method & Pipeline:** Large-scale semi-supervised teacher–student training kết hợp automated **data engine** tự động tạo pseudo-labels trên 62M ảnh không nhãn.

## 3. Datasets & Evaluation Metrics

**Datasets:** Zero-shot relative benchmarks (KITTI, NYUv2, Sintel, DDAD, ETH3D, DIODE) + metric fine-tuning (NYUv2, KITTI). **Metrics:** AbsRel, δ1.

## 4. Key Results & Limitations

- **Key Results:** Vượt trội MiDaS v3.1 và ZoeDepth trên các benchmark zero-shot; thiết lập SOTA mới trên NYUv2 và KITTI khi fine-tune metric depth.
- **Limitations / Trade-offs:** Dự đoán đơn ảnh nên dễ bị lệch scale giữa các góc nhìn khi ghép đa khung hình nếu không có ràng buộc multi-view.

## 5. Research Lineage

Mở rộng trực tiếp hướng zero-shot depth của [MiDaS](2022-midas.md) lên quy mô foundation model, chứng minh sức mạnh của semi-supervised data scaling kết hợp semantic priors cho 3D perception.

## 6. Citation (IEEE)

> L. Yang, B. Kang, Z. Huang, X. Xu, J. Feng, and H. Zhao, "Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2024, pp. 10371–10381.
