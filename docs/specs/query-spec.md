# Đặc tả Query của SceneTIQ

Gộp ba tài liệu trước đó (bài toán Query, cải thiện sau đợt chạy thử, evaluation). Phần chính ngắn gọn; định nghĩa Relation và bộ 100 Query nằm ở phụ lục.

## 1. Bài toán

- **Đầu vào:** một Scene đã dựng (các Instance có hộp bao 3D, embedding ảnh SigLIP2, Caption gồm tên, từ đồng nghĩa và 4 Aspect: identity, appearance, material, use) và một Query tự nhiên tiếng Việt hoặc tiếng Anh, kèm tư thế camera của người xem.
- **Đầu ra:** tập **các Instance liên quan**, mỗi cái có `score` ∈ [0, 1], hiển thị bằng **heatmap** trên mô hình 3D, kèm Anchor đã dùng và các cờ `relations_applied`, `unsupported`, `parse_failed`.
- **Quy tắc liên quan:** khi Query nêu loại vật, chỉ Instance có nhãn (tên hoặc từ đồng nghĩa) thuộc loại đó mới vào kết quả, áp dụng cho cả target và Anchor. Không có Instance nào khớp thì trả rỗng.
- **Cách giải:** Parser (Qwen3-VL, JSON schema) tách Query thành các object (phrase, Aspect, loại vật) và Relation → lọc theo nhãn và xếp hạng phrase (ảnh + Caption) → giải Relation trên hình học 3D → điểm cuối cho heatmap.

## 2. Phạm vi

| Nhóm | Nội dung | Hiện tại | Mục tiêu |
|---|---|---|---|
| A. Loại vật | Tên loại, từ vựng mở | Có | Lọc chặt theo nhãn, trả rỗng khi vắng mặt |
| B. Thuộc tính | Màu, hình dạng, chất liệu, ngoại hình (không có kích thước) | Có | Giữ nguyên |
| C1 Thẳng đứng | above, below, on, under | Có | Giữ nguyên |
| C2 Ngang | left, right | Chưa có | Thêm, theo hệ quy chiếu người xem |
| C3 Khoảng cách | near, next to, far from | Có | Giữ nguyên |
| C4 Chiều sâu | in front of, behind | Chưa có | Thêm, theo hệ quy chiếu người xem |
| C5 Chứa | inside, on top of | Chỉ on top of | Thêm `inside` |
| C6 Nhiều mốc | between | Có | Giữ nguyên |
| D. Kết hợp | Loại + thuộc tính + nhiều quan hệ | Cấu trúc có, điểm sai | Điểm kết hợp Relation và độ khớp phrase |

**Ngoài phạm vi:** kích thước, phủ định, đếm, số thứ tự, nhiều target hoặc AND/OR, so sánh hơn giữa hai vật, ràng buộc có đơn vị đo, hướng của vật, hỏi đáp, Query bằng ảnh. Các Relation thứ tự có sẵn (nearest/farthest, largest/smallest, tallest, lowest) được giữ nhưng không bắt buộc.

## 3. Quyết định

| # | Nội dung | Trạng thái |
|---|---|---|
| 1 | Đầu ra là tập Instance liên quan, hiển thị heatmap theo `score` | Đã chốt |
| 2 | Nhóm B không có kích thước | Đã chốt |
| 3 | Nhóm C đủ 6 nhóm C1–C6 | Đã chốt |
| 4 | Trái/phải, trước/sau theo camera người xem lúc gửi Query | Đã chốt |
| 5 | Chỉ Instance đúng loại vật vào kết quả, cả target và Anchor | Đã chốt |
| 6 | Công thức điểm nhóm D: `Relation × phrase(target)^α × Π phrase(anchor)^β`, chuẩn hoá [0, 1]; khởi đầu α = 1, β = 0.5 | Đã chốt |
| 7 | `inside` = thể tích giao / thể tích subject | Đã chốt |

## 4. Hiện trạng (đợt chạy thử 2026-12-08)

Scene `test1` (ScanNet++ `0d2ee665be`, 98 Instance), 78 Query, đáp án gán tay.

| Nhóm | Số Query | Top-1 đúng | Số kết quả TB |
|---|---|---|---|
| A | 25 | 21 | 4.8 |
| B | 6 | 4 | 5.2 |
| Tiếng Việt | 14 | 7 | 10.1 |
| C | 15 | **3** | 25.1 |
| Vật vắng mặt (trả rỗng) | 4 | **0** | 7.8 |

| Lỗi | Ví dụ | Nguyên nhân |
|---|---|---|
| Spatial xếp sai loại vật lên đầu | `pillow on the bed` → wall | Điểm cuối chỉ là điểm Relation |
| Anchor sai loại | "desk" gán cho shelf | Anchor chọn chỉ theo Relation |
| Vật không liên quan lọt vào | `cái ghế gần cái bàn` trả cả tủ, bàn | Bộ lọc tên cho qua khi điểm Caption ≥ 0.35 (vật lạ đã 0.36–0.49) |
| Không bao giờ trả rỗng | `piano` → floor | Điểm chuẩn hoá tương đối, luôn có `score = 1` |
| Vật đúng tên bị vượt | `microwave` → cabinet | Tên trùng khớp không được thưởng |
| Hoà điểm, sai kích thước | 44 kết quả cùng 1.00; `smallest box` → ceiling | `box_gap` = 0 hàng loạt; thể tích hộp bao |
| Parser không ổn định, chậm | `largest box` không ra Relation; ~3 s mỗi lần parse | Prompt không có ví dụ; không cache |
| Phân đoạn vụn | 12 wall, ~16 shelf | Merging chưa biết tên |

## 5. Kế hoạch triển khai

| Giai đoạn | Việc | Nghiệm thu chính |
|---|---|---|
| P0 Đo | Bộ đánh giá: `scripts/eval_queries.py`, `datasets/eval/queries.jsonl` (mục 6) | Chạy lại được bảng mục 4 |
| P1 Lọc và trả rỗng | Parser trả `categories` (danh từ tiếng Anh, có thể nhiều nghĩa như "bàn" → table, desk); khớp nhãn theo tập con từ; áp cho target và Anchor; vật cấu trúc (wall, floor, ceiling) không làm target trừ khi được hỏi; trả rỗng khi không khớp; tuỳ chọn Qwen3-VL xác minh crop | `cái ghế gần cái bàn` chỉ trả ghế; `piano`, `toilet` trả rỗng; nhóm A không mất đáp án |
| P2 Điểm và heatmap | Điểm D theo quyết định 6; Anchor chọn theo Relation × phrase; cắt ứng viên target theo tỉ lệ điểm; thưởng tên trùng khớp | `pillow on the bed` → pillow, Anchor bed; `microwave`, `window` đúng ở đầu |
| P3 Đủ nhóm C | Relation `left_of`, `right_of`, `in_front_of`, `behind`, `inside`; `QueryIn.viewer` (position, forward); frontend gửi camera; phá hoà `nearest_to` bằng khoảng cách tâm; kích thước bằng số voxel | Query C2, C4, C5 của bộ đánh giá đúng ở mức oracle |
| P4 Parser | Ví dụ mẫu Anh–Việt trong prompt; bỏ `unsupported` trùng nguyên câu; LRU cache | `largest box` áp dụng Relation; gửi lại cùng Query nhanh hơn ≥ 2 s |
| P5 Phân đoạn | Bước gộp Instance cùng nhãn nằm sát nhau, sau Captioning | Số shelf giảm, không mất đáp án |

Mục tiêu sau P0–P4 trên bộ đánh giá: A ≥ 24/25, C ≥ 30/35 Top-1, vật vắng mặt trả rỗng 4/4, không kết quả sai loại khi Query nêu loại vật.

## 6. Evaluation

- **Dữ liệu:** ScanNet++ `0d2ee665be` (`D:\repos\dataset3d\Scannetpp`), đúng Scene của đợt chạy thử; 91 Instance ground truth, tên lớp theo `SEMANTIC_CAT_SCANNET_PP` (Open3DIS); chỉ dùng ảnh có pose (540/640).
- **Căn hệ toạ độ:** Umeyama giữa tâm camera SceneTIQ và pose ground truth; RMSE > 0.2 m là "căn chỉnh kém". Instance SceneTIQ gán vào Instance ground truth theo đa số điểm (bán kính 5 cm, ≥ 50%).
- **Bộ 100 Query (phụ lục B):** A 25 (4 vắng mặt), B 20, C 35 (C1 7, C2 6, C3 6, C4 6, C5 5, C6 5), D 20; 21 câu tiếng Việt. Đáp án C và D đã kiểm tra bằng hình học ground truth; đáp án màu phải duyệt lại bằng ảnh. Ba viewer cố định: `door`, `desk`, `bed`.
- **Chỉ số:** Top-1, Acc@0.25/0.5, precision và recall tập, precision loại vật, AP (chất lượng heatmap), tỉ lệ trả rỗng đúng, tỉ lệ áp dụng quan hệ, `unsupported` sai, thời gian p50/p95. Hai mức: end-to-end và oracle hình học (Instance ground truth) để tách lỗi nhận thức khỏi lỗi suy luận.
- **Mỗi lần chạy:** ghi commit, model, hằng số; lưu `results/eval/<ngày>-<commit>/` (run.json, responses.jsonl, per_query.csv, summary.md); so với lần chạy mốc; gán mỗi câu sai một nguyên nhân (căn chỉnh, nhận thức, Caption, Parser, lọc, thuộc tính, quan hệ).
- **Chấp nhận thay đổi khi:** không nhóm nào giảm Top-1 quá 1 câu, tỉ lệ trả rỗng và precision loại vật không giảm, p95 không tăng quá 20%, không "căn chỉnh kém", và đạt nghiệm thu của giai đoạn.

## 7. Trạng thái triển khai (2026-12-08)

| Giai đoạn | Đã làm | Khác với kế hoạch |
|---|---|---|
| P0 | `run_gpu.py` ghi lại parse, kết quả khớp nhãn và embedding của từng phrase; `replay.py` trả lời lại trên CPU bằng code hiện tại; bộ 100 Query nằm ở `datasets/scannetpp/manual_queries.0d2ee665be.json` (có viewer cho C2, C4) | Dùng lại pipeline ScanNet++ (`prepare.py` → `run_gpu.py` → `replay.py` → `score.py`) thay cho `scripts/eval_queries.py` và `datasets/eval/queries.jsonl` |
| P1 | Parser trả `categories`; cổng nhãn theo danh từ chính (`label_fits`) cho target và Anchor; wall, floor, ceiling chỉ vào kết quả khi được hỏi; trả rỗng khi không khớp | Bước xác minh bằng Qwen3-VL so **tên** các Instance trong Scene (chỉ chạy khi không nhãn nào khớp), không so ảnh crop: sau khi dựng Scene không còn lưu ảnh crop |
| P2 | Điểm theo quyết định 6; Anchor chọn theo Relation × phrase; target không nêu loại bị cắt theo điểm phrase; nhãn trùng khít được 1.0, nhãn chỉ trùng danh từ chính được 0.9 | |
| P3 | `left_of`, `right_of`, `in_front_of`, `behind`, `inside`; `QueryIn.viewer`, frontend gửi camera; phá hoà nearest/farthest bằng khoảng cách tâm; kích thước theo số điểm (`point_count`) | Scene dựng trước thay đổi này không có `point_count`, nên vẫn dùng thể tích hộp bao |
| P4 | Ví dụ mẫu Anh–Việt trong prompt; `clean_unsupported`; cache parse và khớp nhãn | |
| P5 | Chưa làm | Theo kế hoạch, chỉ làm khi P0 cho thấy phân đoạn vụn còn làm hỏng kết quả; gộp sai sẽ làm mất các hộp sát nhau (C26) |

Chưa có số đo sau thay đổi: cần một lần chạy `run_gpu.py` trên GPU, rồi chỉnh các hằng số bằng `replay.py`.

## Phụ lục A. Định nghĩa Relation

Ký hiệu: E là đường chéo hộp bao Scene; `falloff(d, s) = exp(−d / (0.1·s))`, bằng 1 khi d ≤ 0; `gap` là khoảng hở giữa hai hộp bao; r, h là vector phải và hướng nhìn ngang của viewer; δ = tâm subject − tâm anchor, `lat = δ·r`, `dep = δ·h`.

| Relation | Định nghĩa |
|---|---|
| `above` / `below` | Subject cao hơn (thấp hơn) anchor; `falloff(khoảng hở hình chiếu mặt sàn, E)`; không cần chạm |
| `on` / `under` | `above` × tỉ lệ chồng lấn mặt sàn × `falloff(|đáy subject − đỉnh anchor|, E)`; có tiếp xúc |
| `near` / `far_from` | `falloff(gap, E)` / `1 − near` |
| `left_of` / `right_of` | 0 nếu `lat` sai dấu; ngược lại `|lat| / (|lat| + |dep|) × falloff(gap, E)` |
| `in_front_of` / `behind` | 0 nếu `dep` sai dấu (trước = gần người xem hơn); ngược lại `|dep| / (|lat| + |dep|) × falloff(gap, E)` |
| `inside` | Thể tích giao hai hộp bao / thể tích subject |
| `between` | `falloff(khoảng cách từ tâm subject tới đoạn nối hai tâm anchor, độ dài đoạn)` |

Viewer (hệ ground truth, `z` hướng lên):

| Viewer | Vị trí | Hướng nhìn | Mô tả |
|---|---|---|---|
| `door` | (6.2, 2.4, 1.6) | (−1, 0, 0) | Ở cửa nhìn vào phòng; bàn làm việc bên phải, bếp bên trái |
| `desk` | (1.2, 3.2, 1.2) | (0, 1, 0) | Ngồi ở ghế nhìn vào bàn làm việc |
| `bed` | (1.5, 3.0, 1.6) | (0, −1, 0) | Giữa phòng nhìn về phía giường |

## Phụ lục B. Bộ 100 Query (ScanNet++ `0d2ee665be`)

Đáp án là id Instance ground truth kèm lớp ScanNet++; ∅ là phải trả rỗng; "bẫy" là Instance dễ bị trả nhầm.

### Nhóm A

| Id | Query | Đáp án (id label) | Ghi chú |
| --- | --- | --- | --- |
| A01 | Find the bed | 42 bed, 43 mattress |  |
| A02 | tìm cái lò vi sóng | 76 microwave | VI |
| A03 | Find the pressure cooker | 67 instant pot | từ đồng nghĩa |
| A04 | Find the kettle | 64 kettle |  |
| A05 | Find the toaster | 70 toaster |  |
| A06 | tìm cái thớt | 19 cutting board | VI |
| A07 | Find the monitor | 26 monitor | bẫy: 49 monitor light |
| A08 | Find the keyboard | 36 keyboard |  |
| A09 | Find the laptop | 44 laptop |  |
| A10 | Find the office chair | 29 office chair | bẫy: 35 chair |
| A11 | tìm cái ghế | 29 office chair, 35 chair | VI; nhiều đáp án |
| A12 | Find the backpacks | 32, 33 backpack |  |
| A13 | Find the pillows | 34, 38, 39 pillow |  |
| A14 | tìm cái tủ đầu giường | 31 nightstand | VI |
| A15 | tìm thùng rác | 45 trash can | VI |
| A16 | Find the bookshelf | 46 book shelf | nhãn hai từ so với một từ; bẫy: 63, 68 shelf |
| A17 | Find the jackets | 8, 24 jacket |  |
| A18 | tìm cái chăn | 40, 41 blanket | VI |
| A19 | Find the towels | 61, 62 towel | bẫy: 55 toilet paper |
| A20 | Find the frying pans | 72, 73 pan |  |
| A21 | Find the windows | 79, 80 window |  |
| A22 | Find the TV | ∅ | vắng mặt; bẫy: 26 monitor |
| A23 | Find the sofa | ∅ | vắng mặt; bẫy: 42 bed |
| A24 | tìm cái bồn cầu | ∅ | VI, vắng mặt; bẫy: 55 toilet paper |
| A25 | Find the bicycle | ∅ | vắng mặt |

### Nhóm B

| Id | Query | Đáp án | Ghi chú |
| --- | --- | --- | --- |
| B01 | the red blanket | 41 blanket | bẫy: 40 |
| B02 | the gray blanket | 40 blanket | bẫy: 41 |
| B03 | the black backpack | 32 backpack | bẫy: 33 |
| B04 | the blue backpack | 33 backpack | bẫy: 32 |
| B05 | the black jacket | 8 jacket | bẫy: 24 |
| B06 | cái áo khoác màu nâu | 24 jacket | VI |
| B07 | the white towel | 62 towel | bẫy: 61 |
| B08 | the gray towel | 61 towel | bẫy: 62 |
| B09 | the white chair | 35 chair | bẫy: 29 office chair |
| B10 | cái ghế màu đen | 29 office chair | VI |
| B11 | the black metal shelf | 63 shelf | chất liệu; bẫy: 68 shelf, 46 book shelf |
| B12 | the white cup | 12 cup | bẫy: 13 |
| B13 | the yellow bottle | 17 bottle | bẫy: 53 |
| B14 | the red book | 65 book | bẫy: 88 |
| B15 | cuốn sách màu xanh lá | 88 book | VI |
| B16 | the black pillow | 38 pillow | bẫy: 34, 39 |
| B17 | the dark blue clothes | 82 clothes | bẫy: 83 |
| B18 | the brown clothes | 83 clothes | bẫy: 82 |
| B19 | the wooden cutting board | 19 cutting board | chất liệu; một Instance cùng loại |
| B20 | cái bàn gỗ | 28 table (bàn làm việc) | VI, chất liệu; một Instance cùng loại |

### Nhóm C

| Id | Nhóm | Viewer | Query | Đáp án | Ghi chú |
| --- | --- | --- | --- | --- | --- |
| C01 | C1 | — | the kitchen cabinet above the kitchen counter | 20 kitchen cabinet | bẫy: 22 bên dưới |
| C02 | C1 | — | cái tủ bếp bên dưới quầy bếp | 22 kitchen cabinet | VI |
| C03 | C1 | — | the microwave above the kitchen counter | 76 microwave |  |
| C04 | C1 | — | the pillows on the bed | 38, 39 pillow | bẫy: 34 trên ghế |
| C05 | C1 | — | the pans below the toaster | 72, 73 pan |  |
| C06 | C1 | — | the laundry hamper on the cabinet | 6 laundry hamper |  |
| C07 | C1 | — | the towels above the kettle | 61, 62 towel |  |
| C08 | C2 | desk | the paper to the right of the keyboard | 50 paper | bẫy: 54 bên trái |
| C09 | C2 | desk | tờ giấy bên trái bàn phím | 54 paper | VI |
| C10 | C2 | desk | the bottle to the left of the monitor | 53 bottle | bẫy: 17 ở bếp |
| C11 | C2 | door | the backpack to the left of the chair | 32 backpack |  |
| C12 | C2 | door | the backpack to the right of the chair | 33 backpack |  |
| C13 | C2 | door | the box to the right of the bag | 3 box | bẫy: 2 bên trái |
| C14 | C3 | — | the box near the door | 1 box |  |
| C15 | C3 | — | the pillow near the window | 34 pillow | 38 cũng gần, điểm thấp hơn |
| C16 | C3 | — | cái cốc gần lò vi sóng | 12, 13 cup | VI; hai cốc gần như bằng nhau |
| C17 | C3 | — | the jacket near the door | 8 jacket | 24 cũng gần, điểm thấp hơn |
| C18 | C3 | — | the shelf far from the bed | 46 book shelf | bẫy: 63 sát giường |
| C19 | C3 | — | the towel near the kettle | 61 towel |  |
| C20 | C4 | door | the box in front of the bag | 1 box |  |
| C21 | C4 | door | the box behind the bag | 2 box |  |
| C22 | C4 | desk | cái ghế phía trước cái bàn làm việc | 29 office chair | VI |
| C23 | C4 | bed | the pillow in front of the bed | 34 pillow |  |
| C24 | C4 | bed | the backpack behind the chair | 32 backpack |  |
| C25 | C4 | door | thùng rác phía sau cái tủ | 45 trash can | VI |
| C26 | C5 | — | the boxes inside the bookshelf | 85, 86, 87, 89, 90 box | bẫy: 77 trên nóc |
| C27 | C5 | — | the book inside the bookshelf | 88 book | bẫy: 65 trên kệ sắt |
| C28 | C5 | — | the box on top of the bookshelf | 77 box |  |
| C29 | C5 | — | quần áo trên nóc cái tủ | 82, 83 clothes | VI |
| C30 | C5 | — | the instant pot on top of the shelf | 67 instant pot |  |
| C31 | C6 | — | the chair between the desk and the bed | 29 office chair | bẫy: 35 |
| C32 | C6 | — | the chair between the bed and the window | 35 chair | bẫy: 29 |
| C33 | C6 | — | cái gối giữa cửa sổ và ba lô | 34 pillow | VI |
| C34 | C6 | — | the cup between the water filter and the kettle | 12 cup | bẫy: 13 |
| C35 | C6 | — | the box between the bookshelf and the cabinet | 85 box |  |

### Nhóm D

| Id | Viewer | Query | Đáp án | Ghi chú |
| --- | --- | --- | --- | --- |
| D01 | — | the red blanket on the bed | 41 blanket | màu + on |
| D02 | — | the gray pillow on the chair | 34 pillow | màu + on |
| D03 | — | the black pillow on the bed near the window | 38 pillow | màu + on + near |
| D04 | — | the black backpack next to the nightstand | 32 backpack | màu + near; không có màu thì 33 hoà |
| D05 | — | the white towel above the kettle | 62 towel | màu + above |
| D06 | — | the black jacket near the door | 8 jacket | màu + near |
| D07 | — | the brown clothes on top of the cabinet | 83 clothes | màu + on |
| D08 | — | the white cup near the microwave | 12 cup | màu + near; không có màu thì 13 hoà |
| D09 | — | the yellow bottle on the kitchen counter | 17 bottle | màu + on |
| D10 | door | the white chair behind the office chair | 35 chair | màu + behind |
| D11 | — | the red book on the shelf near the bed | 65 book | màu + on + near |
| D12 | — | cuốn sách màu xanh lá trong kệ sách | 88 book | VI; màu + inside |
| D13 | — | the black metal shelf near the bed | 63 shelf | màu, chất liệu + near; 68 cũng gần |
| D14 | — | the black pans below the toaster | 72, 73 pan | màu + below |
| D15 | — | the black monitor between the desk lamp and the laptop | 26 monitor | màu + between |
| D16 | — | cái chăn màu xám trên giường | 40 blanket | VI; màu + on |
| D17 | — | the light gray chair near the window | 35 chair | màu + near |
| D18 | door | the brown box in front of the bag near the door | 1 box | màu + in front of + near |
| D19 | — | cái áo khoác nâu phía trên cái túi | 24 jacket | VI; màu + above |
| D20 | — | the gray box next to the trash can | 86 box | màu + near; 85 cũng gần |
