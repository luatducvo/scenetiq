# GeoCalib (2024)

> **GeoCalib: Learning Single-image Calibration with Geometric Optimization**

<span class="tag">Camera Calibration</span> <span class="tag">Gravity Estimation</span> <span class="tag">Perspective Fields</span> <span class="tag">Levenberg-Marquardt</span>

| Metadata | Details |
|---|---|
| **Authors** | Alexander Veicht, Paul-Edouard Sarlin, Philipp Lindenberger, Marc Pollefeys |
| **Year** | 2024 |
| **Venue & Rank** | European Conference on Computer Vision (**ECCV 2024**) — CORE A\*, Scopus |
| **Collection** | [C1 — 3D Reconstruction, Depth Estimation & Camera Calibration](README.md) |
| **Paper Type** | <span class="role-badge role-followup">Follow-up</span> — Cải thiện single-image camera calibration và ước lượng trọng lực bằng Perspective Fields + tối ưu LM khả vi. |

---

## 1. Problem & Motivation

**Single-Image Camera Calibration** & **Gravity Direction Estimation** (roll/pitch, focal length) trên ảnh indoor và outdoor.

## 2. Core Idea & Architecture

- **Key Components & Input:** Single RGB image (có hoặc không có focal length prior); mạng SegNeXt dự đoán dense **Perspective Fields** kết hợp differentiable **Levenberg–Marquardt** geometric optimization.
- **Method & Pipeline:** Kiến trúc lai hai giai đoạn: mạng học sâu dự đoán Perspective Fields kèm độ tin cậy, sau đó bộ tối ưu Levenberg–Marquardt khả vi khớp tham số camera và hướng trọng lực tuân thủ chặt chẽ 3D projective geometry.

## 3. Datasets & Evaluation Metrics

**Datasets:** MegaDepth, Stanford2D3D, TartanAir, LaMAR, OpenImages. **Metrics:** Gravity angular error (roll/pitch), focal length error, uncertainty calibration.

## 4. Key Results & Limitations

- **Key Results:** Vượt trội cả classical line/vanishing-point methods (về robustness) lẫn pure deep networks (về geometric accuracy); hỗ trợ partial calibration khi biết trước focal length.
- **Limitations / Trade-offs:** Ước lượng đơn ảnh vẫn có thể sai lệch trên ảnh chụp cận cảnh hoàn toàn không có manh mối phối cảnh hoặc góc nghiêng cực đoan.

## 5. Research Lineage

Bổ sung mảnh ghép còn thiếu về hướng trọng lực và chuẩn hoá hệ trục thế giới cho các hệ thống uncalibrated 3D reconstruction (như [DUSt3R](2024-dust3r.md), [VGGT](2025-vggt.md)) và 3D spatial reasoning.

## 6. Citation (IEEE)

> A. Veicht, P.-E. Sarlin, P. Lindenberger, and M. Pollefeys, "GeoCalib: Learning Single-image Calibration with Geometric Optimization," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2024.
