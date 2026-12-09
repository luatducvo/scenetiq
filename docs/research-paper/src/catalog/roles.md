# Index by Paper Role (Foundation / Pioneer / Follow-up / Benchmark / Survey)

Phân loại toàn bộ **50 công trình** theo vai trò khoa học trong dòng chảy nghiên cứu:

- <span class="role-badge role-foundation">Foundation</span> **Foundation Paper (11 papers):** Mô hình nền tảng (foundation model / core infrastructure) quy mô lớn, đa dụng, làm xương sống cho nhiều hệ thống và tác vụ hạ nguồn.
- <span class="role-badge role-pioneer">Pioneer</span> **Pioneer Paper (13 papers):** Định nghĩa bài toán hoặc hướng tiếp cận mới, đề xuất mô hình, dataset mở đường và baseline đầu tiên.
- <span class="role-badge role-followup">Follow-up</span> **Follow-up Paper (17 papers):** Cải thiện kiến trúc, độ chính xác, tốc độ hoặc khả năng tổng quát hóa dựa trên các công trình tiền đề.
- <span class="role-badge role-benchmark">Benchmark</span> **Benchmark Paper (9 papers):** Xây dựng bộ dữ liệu, chuẩn hóa giao thức đánh giá và chỉ số so sánh cho toàn lĩnh vực *(nhiều công trình như 3DSSG, ScanRefer, Nr3D đồng thời mang vai trò Pioneer khai sinh tác vụ)*.
- <span class="role-badge role-survey">Survey</span> **Survey Paper (0 papers):** Tổng hợp, hệ thống hóa và phân loại toàn bộ một lĩnh vực nghiên cứu *(mục dự phòng cho các bài khảo sát tổng quan sẽ bổ sung)*.

---

## Foundation Papers (11 papers)

| Year | Paper | Authors | Venue | Collection | Vai trò nền tảng |
|---|---|---|---|---|---|
| 2021 | [**CLIP**](../collections/multimodal-3d-grounding/2021-clip.md) | Radford et al. | ICML 2021 | [C3](../collections/multimodal-3d-grounding/README.md) | Vision-Language Foundation Model học tương phản 400M cặp ảnh–văn bản, nền tảng cho hệ sinh thái Open-Vocabulary. |
| 2022 | [**MiDaS**](../collections/3d-reconstruction/2022-midas.md) | Ranftl et al. | IEEE TPAMI 2022 | [C1](../collections/3d-reconstruction/README.md) | Mô hình nền tảng đầu tiên cho Zero-Shot Monocular Depth Estimation đa miền qua trộn dữ liệu quy mô lớn. |
| 2023 | [**SAM**](../collections/3d-instance-segmentation/2023-sam.md) | Kirillov et al. | ICCV 2023 | [C2](../collections/3d-instance-segmentation/README.md) | 2D Promptable Segmentation Foundation Model huấn luyện trên SA-1B (1.1 tỷ masks). |
| 2023 | [**SigLIP**](../collections/multimodal-3d-grounding/2023-siglip.md) | Zhai et al. | ICCV 2023 | [C3](../collections/multimodal-3d-grounding/README.md) | Vision-Language Foundation Model thay softmax contrastive loss bằng pairwise sigmoid loss hiệu quả và bền vững hơn. |
| 2024 | [**Depth Anything**](../collections/3d-reconstruction/2024-depth-anything.md) | Yang et al. | CVPR 2024 | [C1](../collections/3d-reconstruction/README.md) | Monocular Depth Foundation Model huấn luyện semi-supervised trên 62M ảnh không nhãn. |
| 2025 | [**VGGT**](../collections/3d-reconstruction/2025-vggt.md) | Wang et al. | CVPR 2025 | [C1](../collections/3d-reconstruction/README.md) | 3D Vision Foundation Model feed-forward đơn lượt dự đoán đồng thời camera pose, depth, pointmap và point tracks. |
| 2025 | [**SAM 2**](../collections/3d-instance-segmentation/2025-sam2.md) | Ravi et al. | ICLR 2025 | [C2](../collections/3d-instance-segmentation/README.md) | Foundation Model thế hệ 2 thống nhất promptable segmentation cho cả ảnh tĩnh và video với streaming memory. |
| 2025 | [**XGrammar**](../collections/multimodal-3d-grounding/2025-xgrammar.md) | Dong et al. | MLSys 2025 | [C3](../collections/multimodal-3d-grounding/README.md) | Hệ thống hạ tầng nền tảng cho Constrained Decoding / Structured Generation đạt tăng tốc đến 100× với overhead gần bằng 0. |
| 2025 | [**Qwen3-VL**](../collections/multimodal-3d-grounding/2025-qwen3-vl.md) | Bai et al. (Qwen Team) | arXiv 2025 | [C3](../collections/multimodal-3d-grounding/README.md) | Multimodal Foundation VLM thế hệ mới với DeepStack, Interleaved-MRoPE và ngữ cảnh 256K tokens. |
| 2026 | [**Depth Anything 3**](../collections/3d-reconstruction/2026-depth-anything-3.md) | Lin et al. | ICLR 2026 | [C1](../collections/3d-reconstruction/README.md) | Universal 3D Visual Geometry Foundation Model từ số lượng góc nhìn bất kỳ bằng plain ViT và depth-ray prediction. |
| 2026 | [**MapAnything**](../collections/3d-reconstruction/2026-mapanything.md) | Keetha et al. | 3DV 2026 | [C1](../collections/3d-reconstruction/README.md) | Universal Feed-Forward Metric 3D Foundation Model giải quyết >12 tác vụ tái dựng 3D trong một kiến trúc thống nhất. |

---

## Pioneer Papers (13 papers)

| Year | Paper | Authors | Venue | Collection | Đóng góp khai phá |
|---|---|---|---|---|---|
| 2004 | [**Felzenszwalb–Huttenlocher**](../collections/3d-instance-segmentation/2004-felzenszwalb-huttenlocher.md) | Felzenszwalb & Huttenlocher | IJCV 2004 | [C2](../collections/3d-instance-segmentation/README.md) | Định nghĩa thuật toán phân đoạn đồ thị MST ngưỡng thích ứng $O(m \log m)$, nền tảng sinh 3D superpoints. |
| 2016 | [**COLMAP**](../collections/3d-reconstruction/2016-colmap.md) | Schönberger & Frahm | CVPR 2016 | [C1](../collections/3d-reconstruction/README.md) | Chuẩn hóa hệ thống Incremental SfM thực tế và đặt baseline chuẩn vàng cho classical 3D reconstruction. |
| 2017 | [**PointNet**](../collections/3d-instance-segmentation/2017-pointnet.md) | Qi et al. | CVPR 2017 | [C2](../collections/3d-instance-segmentation/README.md) | Khởi xướng nhánh Point Cloud Deep Learning xử lý trực tiếp tập điểm 3D bất biến hoán vị. |
| 2018 | [**MVSNet**](../collections/3d-reconstruction/2018-mvsnet.md) | Yao et al. | ECCV 2018 | [C1](../collections/3d-reconstruction/README.md) | Khởi xướng nhánh Deep Multi-View Stereo đầu-cuối với 3D cost volume khả vi. |
| 2020 | [**NeRF**](../collections/3d-reconstruction/2020-nerf.md) | Mildenhall et al. | ECCV 2020 | [C1](../collections/3d-reconstruction/README.md) | Định nghĩa biểu diễn Neural Radiance Fields cho Novel View Synthesis và 3D scene representation. |
| 2021 | [**Scan2Cap**](../collections/multimodal-3d-grounding/2021-scan2cap.md) | Chen et al. | CVPR 2021 | [C3](../collections/multimodal-3d-grounding/README.md) | Định nghĩa bài toán 3D Dense Captioning trong RGB-D scans cùng baseline context-aware đầu tiên. |
| 2023 | [**3D Gaussian Splatting**](../collections/3d-reconstruction/2023-3dgs.md) | Kerbl et al. | ACM TOG 2023 | [C1](../collections/3d-reconstruction/README.md) | Khởi xướng biểu diễn explicit 3D Gaussians kết hợp differentiable tile rasterizer cho real-time rendering. |
| 2023 | [**OpenScene**](../collections/3d-instance-segmentation/2023-openscene.md) | Peng et al. | CVPR 2023 | [C2](../collections/3d-instance-segmentation/README.md) | Định nghĩa hướng Open-Vocabulary 3D Scene Understanding mức điểm không cần nhãn 3D qua chưng cất CLIP. |
| 2023 | [**OpenMask3D**](../collections/3d-instance-segmentation/2023-openmask3d.md) | Takmaz et al. | NeurIPS 2023 | [C2](../collections/3d-instance-segmentation/README.md) | Định nghĩa bài toán và baseline đầu tiên cho Zero-Shot Open-Vocabulary 3D Instance Segmentation. |
| 2024 | [**DUSt3R**](../collections/3d-reconstruction/2024-dust3r.md) | Wang et al. | CVPR 2024 | [C1](../collections/3d-reconstruction/README.md) | Định nghĩa bài toán Uncalibrated Multi-View 3D Reconstruction qua hồi quy trực tiếp 3D pointmaps. |
| 2024 | [**ConceptGraphs**](../collections/multimodal-3d-grounding/2024-conceptgraphs.md) | Kuwajerwala / Gu et al. | ICRA 2024 | [C3](../collections/multimodal-3d-grounding/README.md) | Khởi xướng hướng Open-Vocabulary 3D Scene Graphs tích hợp SAM + CLIP + VLM/LLM không cần huấn luyện 3D. |
| 2024 | [**LLM-Grounder**](../collections/multimodal-3d-grounding/2024-llm-grounder.md) | Yang et al. | ICRA 2024 | [C3](../collections/multimodal-3d-grounding/README.md) | Định nghĩa hướng dùng LLM làm Agent cho Zero-Shot Open-Vocabulary 3D Visual Grounding. |
| 2024 | [**ZSVG3D**](../collections/multimodal-3d-grounding/2024-zsvg3d.md) | Yuan et al. | CVPR 2024 | [C3](../collections/multimodal-3d-grounding/README.md) | Định nghĩa hướng LLM Visual Programming với các module hình học 3D tường minh cho Zero-Shot 3D Visual Grounding. |

---

## Follow-up Papers (17 papers)

| Year | Paper | Authors | Venue | Collection | Cải tiến cốt lõi |
|---|---|---|---|---|---|
| 2017 | [**PointNet++**](../collections/3d-instance-segmentation/2017-pointnet-plusplus.md) | Qi et al. | NeurIPS 2017 | [C2](../collections/3d-instance-segmentation/README.md) | Cải thiện PointNet bằng học đặc trưng hình học phân cấp đa tỉ lệ trong không gian metric. |
| 2020 | [**PointGroup**](../collections/3d-instance-segmentation/2020-pointgroup.md) | Jiang et al. | CVPR 2020 | [C2](../collections/3d-instance-segmentation/README.md) | Cải thiện bottom-up 3D instance segmentation bằng dual-set point grouping và ScoreNet. |
| 2023 | [**ISBNet**](../collections/3d-instance-segmentation/2023-isbnet.md) | Ngo et al. | CVPR 2023 | [C2](../collections/3d-instance-segmentation/README.md) | Cải thiện 3D instance segmentation theo hướng cluster-free với IA-FPS và Box-Aware Dynamic Convolution. |
| 2023 | [**Mask3D**](../collections/3d-instance-segmentation/2023-mask3d.md) | Schult et al. | ICRA 2023 | [C2](../collections/3d-instance-segmentation/README.md) | Cải thiện 3D instance segmentation bằng kiến trúc Mask Transformer đầu-cuối, loại bỏ clustering thủ công. |
| 2024 | [**GeoCalib**](../collections/3d-reconstruction/2024-geocalib.md) | Veicht et al. | ECCV 2024 | [C1](../collections/3d-reconstruction/README.md) | Cải thiện single-image camera calibration và ước lượng trọng lực bằng Perspective Fields + tối ưu LM khả vi. |
| 2024 | [**Grounded-SAM**](../collections/3d-instance-segmentation/2024-grounded-sam.md) | Ren et al. | arXiv 2024 | [C2](../collections/3d-instance-segmentation/README.md) | Mở rộng SAM sang text-prompted open-world segmentation bằng cách ghép Grounding DINO + SAM. |
| 2024 | [**MaskClustering**](../collections/3d-instance-segmentation/2024-maskclustering.md) | Yan et al. | CVPR 2024 | [C2](../collections/3d-instance-segmentation/README.md) | Cải thiện open-vocabulary 3D instance segmentation training-free bằng View Consensus Mask Graph Clustering. |
| 2024 | [**Open3DIS**](../collections/3d-instance-segmentation/2024-open3dis.md) | Nguyen et al. | CVPR 2024 | [C2](../collections/3d-instance-segmentation/README.md) | Cải thiện OpenMask3D bằng 2D mask-guided superpoint clustering và point-wise 3D CLIP features. |
| 2024 | [**SAI3D**](../collections/3d-instance-segmentation/2024-sai3d.md) | Yin et al. | CVPR 2024 | [C2](../collections/3d-instance-segmentation/README.md) | Cải thiện zero-shot class-agnostic 3D instance segmentation bằng progressive hierarchical region growing. |
| 2024 | [**Lowis3D**](../collections/3d-instance-segmentation/2024-lowis3d.md) | Ding et al. | IEEE TPAMI 2024 | [C2](../collections/3d-instance-segmentation/README.md) | Cải thiện khả năng tổng quát hóa open-world 3D semantic, instance và panoptic segmentation trên novel classes. |
| 2024 | [**VLM-Grounder**](../collections/multimodal-3d-grounding/2024-vlm-grounder.md) | Xu et al. | CoRL 2024 | [C3](../collections/multimodal-3d-grounding/README.md) | Cải thiện zero-shot 3D visual grounding bằng VLM Agent trực tiếp trên chuỗi ảnh 2D + multi-view projection. |
| 2025 | [**SeeGround**](../collections/multimodal-3d-grounding/2025-seeground.md) | Li et al. | CVPR 2025 | [C3](../collections/multimodal-3d-grounding/README.md) | Cải thiện zero-shot 3D visual grounding bằng kết hợp Perspective Adaptation render 2D với 3D spatial text cho 2D VLM. |
| 2026 | [**MV3DIS**](../collections/3d-instance-segmentation/2026-mv3dis.md) | Zhao et al. | CVPR 2026 | [C2](../collections/3d-instance-segmentation/README.md) | Cải thiện SAI3D/Open3DIS bằng 3D-guided mask matching hai giai đoạn và depth consistency weighting. |
| 2026 | [**Hyperbolic 3D SGG**](../collections/multimodal-3d-grounding/2026-hyperbolic-3d-sgg.md) | Hou et al. | IEEE TPAMI 2026 | [C3](../collections/multimodal-3d-grounding/README.md) | Cải thiện Open-Vocabulary 3D Scene Graph Generation bằng biểu diễn phân cấp trong không gian Hyperbolic. |
| 2026 | [**View-on-Graph**](../collections/multimodal-3d-grounding/2026-view-on-graph.md) | Liu et al. | AAAI 2026 | [C3](../collections/multimodal-3d-grounding/README.md) | Cải thiện VLM 3D visual grounding bằng duyệt chủ động trên Multi-Modal Multi-Layered Scene Graph. |
| 2026 | [**Z3D**](../collections/multimodal-3d-grounding/2026-z3d.md) | Drozdov et al. | ACL 2026 | [C3](../collections/multimodal-3d-grounding/README.md) | Cải thiện zero-shot 3D visual grounding từ ảnh bằng kết hợp MaskClustering/DUSt3R và VLM reasoning. |
| 2026 | [**QVR3D**](../collections/multimodal-3d-grounding/2026-qvr3d.md) | Kao et al. | WACV 2027 / arXiv 2026 | [C3](../collections/multimodal-3d-grounding/README.md) | Cải thiện training-free 3D grounding bằng Query-Guided Maximum Coverage chọn góc nhìn và Grounding Probability Estimation. |

---

## Benchmark Papers (9 papers)

| Year | Paper | Authors | Venue | Collection | Chuẩn đánh giá & bộ dữ liệu |
|---|---|---|---|---|---|
| 2015 | [**SUN RGB-D**](../collections/3d-datasets-benchmarks/2015-sun-rgbd.md) | Song et al. | CVPR 2015 | [C4](../collections/3d-datasets-benchmarks/README.md) | Chuẩn hóa benchmark đa cảm biến cho RGB-D scene understanding (3D detection, segmentation, room layout). |
| 2016 | [**S3DIS**](../collections/3d-datasets-benchmarks/2016-s3dis.md) | Armeni et al. | CVPR 2016 | [C4](../collections/3d-datasets-benchmarks/README.md) | Chuẩn hóa benchmark 3D semantic & instance parsing quy mô toà nhà (Area-5 / 6-fold CV). |
| 2017 | [**ScanNet**](../collections/3d-datasets-benchmarks/2017-scannet.md) | Dai et al. | CVPR 2017 | [C4](../collections/3d-datasets-benchmarks/README.md) | Chuẩn vàng cho 3D indoor reconstruction, semantic & instance segmentation và CAD alignment. |
| 2020 | [**3DSSG**](../collections/3d-datasets-benchmarks/2020-3dssg.md) | Wald et al. | CVPR 2020 | [C4](../collections/3d-datasets-benchmarks/README.md) | Chuẩn hóa benchmark 3D Semantic Scene Graph Generation *(kiêm Pioneer định nghĩa bài toán 3D SGG)*. |
| 2020 | [**ScanRefer**](../collections/3d-datasets-benchmarks/2020-scanrefer.md) | Chen et al. | ECCV 2020 | [C4](../collections/3d-datasets-benchmarks/README.md) | Chuẩn hóa benchmark 3D Visual Grounding trên ScanNet *(kiêm Pioneer khai sinh bài toán 3D Visual Grounding)*. |
| 2020 | [**Nr3D / ReferIt3D**](../collections/3d-datasets-benchmarks/2020-nr3d-referit3d.md) | Achlioptas et al. | ECCV 2020 | [C4](../collections/3d-datasets-benchmarks/README.md) | Chuẩn hóa benchmark fine-grained 3D Visual Grounding tách biệt Easy/Hard và View-Dependent/Independent. |
| 2022 | [**ScanNet200**](../collections/3d-datasets-benchmarks/2022-scannet200.md) | Rozenberszki et al. | ECCV 2022 | [C4](../collections/3d-datasets-benchmarks/README.md) | Chuẩn hóa benchmark long-tail 200 lớp (Head/Common/Tail) cho Open-Vocabulary 3D. |
| 2023 | [**Multi3DRefer**](../collections/3d-datasets-benchmarks/2023-multi3drefer.md) | Zhang et al. | ICCV 2023 | [C4](../collections/3d-datasets-benchmarks/README.md) | Mở rộng chuẩn đánh giá 3D Visual Grounding sang số lượng đối tượng đích linh hoạt (Zero/Single/Multiple Targets). |
| 2023 | [**ScanNet++**](../collections/3d-datasets-benchmarks/2023-scannetpp.md) | Yeshwanth et al. | ICCV 2023 | [C4](../collections/3d-datasets-benchmarks/README.md) | Chuẩn benchmark thế hệ mới độ chính xác sub-millimeter với đa cảm biến và >1,000 lớp long-tail. |

---

## Survey Papers (0 papers)

> Hiện tại thư viện tập trung vào các công trình gốc (*Foundation, Pioneer, Follow-up, Benchmark*) và chưa bổ sung bài báo tổng quan (*Survey*). Danh mục này được chuẩn bị sẵn để phân loại các bài Survey về 3D Vision, Open-Vocabulary 3D và Multimodal 3D Grounding khi mở rộng thư viện.
