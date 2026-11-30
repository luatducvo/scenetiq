# SceneTIQ: đóng góp và công nghệ dùng lại

## Công nghệ có sẵn (dùng lại)

| Bước | Công nghệ |
|---|---|
| Pose + depth từ ảnh chưa hiệu chỉnh | Depth Anything 3 |
| Fusion | Open3D TSDF `VoxelBlockGrid` |
| Hướng trọng lực từng View | GeoCalib |
| Mặt phẳng | Open3D RANSAC |
| Superpoint | ScanNet Segmentator (port sang Python) |
| Mask 2D | SAM2 |
| Gộp Mask thành Instance | MV3DIS (vendored, adapter in-memory) |
| Embedding ảnh / text | SigLIP2 |
| Caption + parse Query | Qwen3-VL-8B |
| Embedding câu | Qwen3-Embedding-0.6B |
| Ép JSON schema | xgrammar |

## Đóng góp: Instance mức câu

1. **Caption theo Aspect**: Name, ≤3 Synonyms, 4 Description (Identity, Appearance, Material, Use), mỗi Aspect một câu, để trống nếu không thấy.
2. **Một vector cho mỗi Description**, lưu tensor `(Instance × 4 Aspect × D)`.
3. **Aspect routing**: parser gán Aspect cho từng cụm từ trong Query; chỉ max-sim trên đúng các Description đó; trả về Aspect đã khớp.
4. **Trộn ảnh + câu bằng z-score trong Scene**.
5. **Cổng từ chối**: không Instance nào khớp Name/Synonyms/Description hoặc đủ ngưỡng thì không có Match.
6. **Visual prompt đa view**: khung đỏ, làm tối nền theo mask chiếu từ 3D (kiểm tra depth, splat).
7. **Parser Query đa ngôn ngữ**: objects, target, constraints, unsupported; lỗi thì quay về Query thường.

## Đóng góp: Spatial reasoning

1. **Gravity alignment cho ảnh chưa hiệu chỉnh**: đồng thuận GeoCalib đa View, tinh chỉnh bằng mặt phẳng sàn.
2. **13 Relation không phụ thuộc người nhìn**, điểm mềm [0, 1], **chuẩn hoá theo kích thước Scene**.
3. **Hình học riêng**: `near` theo khoảng hở AABB; `on` = above × chồng footprint × khe tiếp xúc; `between` theo chiếu lên đoạn nối hai Anchor.
4. **Superlative theo thứ hạng**, ra điểm mềm.
5. **Soft CSP**: duyệt toàn bộ tổ hợp ứng viên, điểm = tích các Relation; ứng viên lấy từ xếp hạng open-vocabulary có biên.
6. **Báo phần không hỗ trợ** (`unsupported`, `relations_applied`, `parse_failed`).

## Paper gần nhất (cần so sánh)

| Paper | Giống | Khác SceneTIQ |
|---|---|---|
| FRAME (2609.08886) | Caption có trường thuộc tính, tách Query theo thuộc tính | 1 vector/caption, cần huấn luyện probe, không từ chối |
| OpenVoxel (2601.09575) | Caption theo khuôn có slot | Không embed, MLLM đọc caption |
| Descrip3D (2507.14555) | Embed mô tả object | 1 vector, cần fine-tune LLM |
| ConceptGraphs, OpenSU3D, BBQ | Caption từng object | 1 caption, không embed theo câu |
| Details Matter (ICCV 2025) | z-score trong Scene | Dùng để lọc proposal |
| CSVG (2411.14594) | Tìm toàn cục trên mọi cách gán | Ngưỡng cứng, nhãn lớp đóng |
| LaSP / EaSe (2502.01401) | Điểm Relation mềm, nhân điểm | Không tìm toàn cục, relation do LLM viết code |
| ZSVG3D (CVPR 2024), SORT3D (IROS 2025) | LLM tách Query thành target/anchor/relation | Argmin/lọc cứng, tuần tự |

Mọi paper spatial trên đều giả định Scene đã thẳng trục (ScanNet); không paper nào dựng từ ảnh chưa hiệu chỉnh.

## Hạn chế

- Chưa có left/right, trước/sau, phủ định, đếm.
- Hằng số (ngưỡng, falloff, biên) chưa đo; `benchmark/` trống. Cần ablation trên ScanRefer / Nr3D / Sr3D.
