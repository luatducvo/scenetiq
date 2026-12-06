# Kịch bản trình bày bảo vệ Khoá luận Tốt nghiệp — SceneTIQ

- **Đề tài:** Xây dựng hệ thống tương tác nhận thức và suy luận không gian cho cảnh 3D với từ vựng mở (*SceneTIQ*)
- **Slide đi kèm:** [scenetiq-defense.pptx](scenetiq-defense.pptx) (18 slide)
- **Thời lượng mục tiêu:** **10–12 phút** (trọng tâm ~5 phút cho Mục 03 — Phương pháp đề xuất)
- **Nhóm thực hiện:** Hà Khải · Võ Đức Luật · Nguyễn Văn Bảo Minh
- **Giảng viên hướng dẫn:** TS. Đặng Việt Hùng

---

## Phân bổ thời gian tổng quan

| Mục | Slide | Thời lượng dự kiến | Trọng tâm |
|---|---|---:|---|
| Mở đầu & Mục lục | 1–2 | ~0:45 | Giới thiệu nhóm, đề tài, bố cục |
| **01.** Giới thiệu đề tài | 3–4 | ~1:15 | Bài toán, 4 dạng truy vấn, mục tiêu & phạm vi |
| **02.** Cơ sở lý thuyết & Nghiên cứu liên quan | 5–6 | ~1:15 | Khoảng trống hiện tại & phân lớp đóng góp A/B/C |
| **03.** Phương pháp đề xuất ★ | 7–12 | ~4:45 | Kiến trúc 8 Stage, Gravity Align, Embedding, Captioning 4 Aspect, Hybrid Ranking & Spatial Solver |
| **04.** Triển khai hệ thống | 13–14 | ~1:15 | Kiến trúc triển khai GPU Runtime & Viewer 3D |
| **05.** Thực nghiệm & Đánh giá | 15–16 | ~1:15 | 520 tests, đo GeoCalib ±45°, kết quả định tính & phân tích lỗi |
| **06.** Kết luận & Q&A | 17–18 | ~0:45 | Tổng kết, hạn chế, hướng mở rộng & cảm ơn |

---

## Kịch bản chi tiết theo từng slide

### Slide 1 — Trang bìa *(0:25)*
> Kính thưa quý Thầy Cô trong Hội đồng bảo vệ khoá luận tốt nghiệp.
> Em tên là **[Họ tên người trình bày]**, đại diện cho nhóm gồm Hà Khải, Võ Đức Luật và Nguyễn Văn Bảo Minh, dưới sự hướng dẫn của Tiến sĩ Đặng Việt Hùng.
> Hôm nay, nhóm em xin trình bày khoá luận tốt nghiệp với đề tài: **“Xây dựng hệ thống tương tác nhận thức và suy luận không gian cho cảnh 3D với từ vựng mở”** — gọi tắt là **SceneTIQ**.

---

### Slide 2 — Mục lục trình bày *(0:20)*
> Bài trình bày của nhóm gồm 6 phần chính: mở đầu là giới thiệu bài toán và mục tiêu; tiếp theo là cơ sở lý thuyết cùng phân lớp công nghệ; phần trọng tâm nhất là **Mục 03 — Phương pháp đề xuất** với pipeline 8 bước và bộ máy truy vấn; sau đó là triển khai hệ thống, thực nghiệm đánh giá, và cuối cùng là kết luận cùng hướng phát triển.

---

### Slide 3 (`01.1`) — Bối cảnh & Phát biểu bài toán SceneTIQ *(0:45)*
> Trong các ứng dụng thực tế như robot trong nhà, quản lý không gian hay AR/VR, nhu cầu tìm kiếm đồ vật 3D bằng ngôn ngữ tự nhiên ngày càng lớn — ví dụ: *“tìm chiếc đèn gần sofa”* hay *“vật gì đó làm bằng gỗ”*.
> Tuy nhiên, bài toán đặt ra hai thách thức lớn: thứ nhất, người dùng phổ thông chỉ có **ảnh chụp thông thường chưa hiệu chỉnh**, không có cảm biến độ sâu RGB-D hay camera pose; thứ hai, hệ thống phải hiểu **từ vựng mở** và **suy luận quan hệ không gian** thay vì chỉ nhận diện một tập nhãn cố định.
> Như sơ đồ bên phải, SceneTIQ nhận đầu vào là một tập ảnh phòng, dựng thành cảnh 3D tách từng Instance độc lập, và cho phép truy vấn ở cả 4 dạng: gọi tên tự do (*open-vocabulary*), thuộc tính (*attribute*), quan hệ không gian (*spatial relation*) và công dụng (*affordance*).

---

### Slide 4 (`01.2`) — Mục tiêu & Phạm vi nghiên cứu *(0:30)*
> Từ bài toán đó, nhóm đặt ra 4 mục tiêu chính:
> 1. Dựng cảnh 3D theo tỉ lệ mét và tự động căn chỉnh trục trọng lực từ ảnh thường.
> 2. Phân đoạn Instance 3D theo từ vựng mở mà không cần huấn luyện lại theo lớp.
> 3. Xây dựng cơ chế biểu diễn 2 kênh (Ảnh + Caption 4 khía cạnh) kết hợp bộ giải cho 13 quan hệ không gian.
> 4. Hoàn thiện ứng dụng web 3D tương tác trực tiếp trên trình duyệt.
>
> Về phạm vi, hệ thống tập trung vào cảnh trong nhà từ ảnh tĩnh, hỗ trợ truy vấn tự do cả tiếng Việt và tiếng Anh với 13 quan hệ bất biến góc nhìn. Các quan hệ phụ thuộc góc nhìn (*trái/phải, trước/sau*), phủ định hay đếm nằm ngoài phạm vi và được hệ thống tách riêng để báo rõ cho người dùng thay vì đoán sai.

---

### Slide 5 (`02.1`) — Nghiên cứu liên quan & Khoảng trống cần giải quyết *(0:35)*
> Qua khảo sát ba nhánh nghiên cứu liên quan:
> - Ở mảng **dựng hình 3D**, các phương pháp SfM truyền thống như COLMAP chạy chậm, thiếu tỉ lệ mét và hệ trục tuỳ ý.
> - Ở mảng **phân đoạn Instance 3D zero-shot** như OpenMask3D hay MV3DIS, các mô hình thường giả định đã có sẵn mesh chuẩn và pose từ cảm biến RGB-D như ScanNet.
> - Ở mảng **3D Visual Grounding**, việc chỉ so khớp 1 kênh ảnh bằng CLIP dễ nhầm lẫn ngữ nghĩa, trong khi để LLM tự đoán toạ độ 3D lại thiếu chính xác về hình học.
>
> Vì vậy, khoảng trống nhóm muốn giải quyết là xây dựng một quy trình khép kín, gọn nhẹ từ ảnh thường đến cảnh 3D chuẩn trọng lực và truy vấn 2 kênh kết hợp suy luận hình học có kiểm soát schema.

---

### Slide 6 (`02.2`) — Nền tảng công nghệ & Phân lớp đóng góp (A · B · C) *(0:40)*
> Để minh bạch ranh giới đóng góp của nhóm, chúng em phân toàn bộ công nghệ thành 3 nhóm:
> - **Nhóm (A) — Công nghệ dùng nguyên (đóng băng `❄`):** gồm các foundation model như Depth Anything 3, GeoCalib, SAM2, SigLIP2, Qwen3-VL, Qwen3-Embedding, Open3D và xgrammar.
> - **Nhóm (B) — Mã nguồn mở tích hợp và chỉnh sửa:** nhóm viết adapter `InMemoryMV3DIS` nhận mảng numpy trực tiếp thay vì đọc file ScanNet và tối ưu tính khoảng cách; đồng thời **port toàn bộ ScanNet Segmentator từ C++ sang Python/numpy** để không cần biên dịch C++.
> - **Nhóm (C) — Phần tự thiết kế cốt lõi:** gồm thuật toán căn trọng lực 2 tín hiệu, cơ chế Instance Embedding đa góc nhìn, Captioning có cấu trúc theo 4 Aspect, bộ máy Query Engine (Parser + Hybrid Ranking + Spatial Solver) và ứng dụng web 3D hoàn chỉnh.

---

### Slide 7 (`03.1`) — Ý tưởng tiếp cận & Kiến trúc tổng thể ★ *(0:50)*
> Bước sang phần trọng tâm là **Phương pháp đề xuất**. Đây là kiến trúc tổng thể của SceneTIQ, chia thành hai luồng rõ rệt:
> - **Luồng Offline (8 Stage):** từ tập ảnh chưa hiệu chỉnh, Depth Anything 3 và TSDF dựng hình học 3D, Gravity Align chuẩn hoá trục lên, sau đó nhánh Superpoints và SAM2 được MV3DIS gộp thành các Instance 3D không nhãn lớp. Với mỗi Instance, hệ thống trích xuất **hai kênh biểu diễn độc lập**: vector hình ảnh từ SigLIP2 và **Caption JSON có cấu trúc theo 4 Aspect** từ Qwen3-VL.
> - **Luồng Online Query:** khi người dùng nhập câu truy vấn, Query Parser phân tích thành cấu trúc có kiểu, Hybrid Ranking chấm điểm song song hai kênh, và Spatial Solver giải các ràng buộc không gian trên hình học 3D để trả về heatmap cùng các vật mốc (*anchor*).

---

### Slide 8 (`03.2`) — Dựng hình học 3D & Căn chỉnh trọng lực (Stages 1–3) *(0:45)*
> Ở 3 giai đoạn đầu tiên về hình học:
> - **Reconstructing:** DA3 xử lý toàn bộ ảnh trong một lần chạy, xuất đồng thời depth metric, intrinsics và pose; nhóm lọc nhiễu bằng ngưỡng phân vị 30% độ tin cậy và giới hạn độ sâu 12 mét.
> - **Fusing:** Open3D `VoxelBlockGrid` tích hợp TSDF với voxel 2 cm và trích mesh bằng Marching Cubes.
> - **Aligning (tự thiết kế):** vì hệ toạ độ DA3 là tuỳ ý nhưng các quan hệ *trên, dưới, cao nhất* cần biết chính xác đâu là hướng lên, nhóm kết hợp **hai tín hiệu**: dùng GeoCalib trên tối đa 12 góc nhìn để tìm cụm đồng thuận (>50%, sai lệch ≤ 10°), sau đó dùng RANSAC tìm mặt phẳng lớn nhất (thường là sàn) có pháp tuyến khớp cụm đồng thuận để xoay toàn bộ điểm và camera bằng phép xoay Rodrigues. Nếu không đạt đồng thuận, hệ thống giữ nguyên và cảnh báo người dùng.

---

### Slide 9 (`03.3`) — Phân đoạn Instance 3D không nhãn lớp (Stages 4–6) *(0:40)*
> Ở giai đoạn tách Instance 3D:
> - Nhánh trên lấy mesh TSDF, chạy thuật toán Felzenszwalb trên đồ thị pháp tuyến (ScanNet Segmentator bản port Python) để tạo các mảnh bề mặt phẳng gọi là **Superpoints**.
> - Nhánh dưới dùng **SAM2** sinh mask 2D tự động trên lưới 32×32 điểm, lọc bỏ các mask quá nhỏ (< 0.1% diện tích ảnh) và giữ tối đa 255 mask có IoU cao nhất mỗi ảnh.
> - Cuối cùng, **InMemoryMV3DIS** chiếu các điểm 3D vào từng góc nhìn với kiểm tra độ sâu 5%, đo mức độ nhất quán mask giữa các superpoint kề nhau qua nhiều góc nhìn rồi tăng trưởng vùng, tạo ra các Instance 3D mang ID độc lập.

---

### Slide 10 (`03.4`) — Instance Embedding đa góc nhìn (Stage 7) *(0:45)*
> Để mỗi Instance 3D có một vector hình ảnh đại diện chuẩn xác trong không gian SigLIP2, nhóm thiết kế quy trình 3 bước ở Stage 7:
> 1. **Lập kế hoạch View chống che khuất:** chiếu các điểm của vật vào mọi ảnh và kiểm tra độ sâu trong sai số 5%; chỉ giữ **Top-5 góc nhìn** thấy rõ vật nhất (tối thiểu 30 điểm). Vật không có góc nhìn đạt chuẩn sẽ bị loại để tránh nhiễu.
> 2. **Dựng Splat Mask tốc độ cao:** thay vì vẽ từng ô vuông quanh mỗi điểm thưa, nhóm dùng bảng tổng tiền tố 2D (*summed-area table*) để tạo mask phủ kín bề mặt với độ phức tạp tuyến tính $O(P + HW)$.
> 3. **Gộp đa tỉ lệ:** trên ảnh gốc độ phân giải đầy đủ, tạo 2 crop ngữ cảnh (nới 10% và 40%) cùng 1 crop che nền xám chỉ giữ vật, rồi gộp 50%–50% sau chuẩn hoá L2. Cách này giúp vừa nhận diện được vật nhỏ nhờ ngữ cảnh, vừa tránh nhầm sang vật bên cạnh.

---

### Slide 11 (`03.5`) — Captioning có cấu trúc theo 4 Aspect (Stage 8) *(0:50)*
> Song song với kênh ảnh, Stage 8 tạo mô tả ngữ nghĩa có cấu trúc bằng **Qwen3-VL**:
> - Với Top-3 góc nhìn tốt nhất, nhóm dùng kỹ thuật **Visual Prompting**: nới rộng crop 60%, làm tối phần nền ngoài vật xuống còn 35% độ sáng và vẽ khung đỏ ôm sát vật thể để mô hình tập trung đúng đối tượng.
> - Để đảm bảo đầu ra luôn đúng cấu trúc và không bao giờ lỗi parse, nhóm tích hợp **xgrammar** ép *constrained decoding* theo JSON Schema cố định với greedy decoding.
> - Mỗi Caption gồm tên, từ đồng nghĩa và **4 Aspect độc lập**: `identity` (vật là gì), `appearance` (màu sắc, hình dáng), `material` (chất liệu) và `use` (công dụng). Mỗi Aspect được nhúng riêng bằng Qwen3-Embedding. Nhờ vậy, khi người dùng hỏi *“something made of wood”*, hệ thống chỉ so khớp trên đúng khía cạnh `identity` và `material`, tăng độ chính xác rõ rệt.

---

### Slide 12 (`03.6`) — Query Engine: Parser, Hybrid Ranking & Spatial Solver *(0:55)*
> Khi người dùng gõ truy vấn — bằng cả tiếng Việt hoặc tiếng Anh — bộ máy Query Engine xử lý qua 3 bước:
> 1. **Query Parser:** dùng Qwen3-VL kết hợp xgrammar để dịch sang cụm danh từ tiếng Anh và phân rã thành cấu trúc `ParsedQuery` gồm tối đa 4 đối tượng, đối tượng đích, các Aspect liên quan và các ràng buộc. Phần không hỗ trợ được tách vào trường `unsupported`; nếu lỗi parse, hệ thống suy biến an toàn về Plain Query.
> 2. **Hybrid Ranking 2 kênh:** vì điểm cosine của SigLIP2 và Qwen3-Embedding có thang đo khác nhau, nhóm chuẩn hoá **z-score trong phạm vi cảnh** rồi lấy trung bình; đồng thời áp bộ lọc ngữ nghĩa theo tên/từ đồng nghĩa hoặc ngưỡng Caption ≥ 0.35 để loại bỏ các vật chỉ giống hình dáng nhưng sai loại.
> 3. **Spatial Solver:** hỗ trợ **13 quan hệ chia làm 5 nhóm** (phương đứng, khoảng cách, ba ngôi `between`, so sánh `nearest/farthest`, và cực trị `largest/tallest/lowest`). Bộ giải duyệt tích Descartes trên không gian giới hạn (tối đa 4 object, top-5 anchor) bằng hình học bbox 3D đã căn trọng lực, nên vừa nhanh vừa giải thích được vật mốc nào đã thoả mãn.

---

### Slide 13 (`04.1`) — Kiến trúc triển khai, Quản lý GPU & Lưu trữ *(0:40)*
> Về mặt triển khai, hệ thống tách thành hai phía kết nối qua **Cloudflare Named Tunnel** để giữ hostname cố định:
> - **Phía trình duyệt** dùng React 19 và Three.js, thực hiện đọc EXIF, resize và nén ảnh JPEG song song bằng 3 worker trước khi tải lên.
> - **Phía GPU Runtime** chạy FastAPI trên môi trường Jupyter Colab. Để tối ưu VRAM, 3 mô hình phục vụ truy vấn (SigLIP2, Qwen3-VL, Qwen3-Embedding) được giữ thường trú, còn DA3, GeoCalib và SAM2 chỉ nạp theo từng stage rồi giải phóng ngay.
> - Dữ liệu kết hợp **SQLite** cho metadata/tiến độ và tệp nhị phân gọn (`points.ply`, `instance_ids.bin`, `.npy`) cho đám mây điểm và vector. Toàn bộ model đều đi qua `Protocol` nên logic backend được kiểm thử độc lập không cần GPU.

---

### Slide 14 (`04.2`) — Chức năng chính & Quy trình sử dụng trên Viewer 3D *(0:35)*
> Quy trình sử dụng trên giao diện web rất trực quan gồm 3 bước: chọn và upload bộ ảnh phòng → theo dõi tiến độ 8 Stage theo thời gian thực (có thể huỷ an toàn giữa chừng) → khám phá mô hình 3D và gõ truy vấn.
> Trên Viewer 3D, nhóm tô màu từng Instance theo bước **tỉ lệ vàng** (`0.618`) để các vật liền kề luôn tách màu rõ; đồng bộ trục lên `(0, −1, 0)` khớp với Gravity Align; hiển thị kết quả tìm kiếm bằng **heatmap HSL** từ xanh dương đến đỏ theo độ phù hợp, đồng thời thông báo minh bạch nếu câu truy vấn có phần vượt phạm vi hỗ trợ.
> *(Nếu có Demo trực tiếp/Video: có thể chuyển sang màn hình demo nhanh tại đây trong 30–45 giây).*

---

### Slide 15 (`05.1`) — Thiết lập kiểm thử, Tiêu chí & Đo lường GeoCalib *(0:45)*
> Để đảm bảo độ tin cậy của mã nguồn, nhóm xây dựng bộ kiểm thử tự động theo **3 seam**: Seam A kiểm thử toàn bộ HTTP API với bản giả của pipeline, Unit test kiểm thử mọi hàm thuật toán thuần (gravity align, splat mask, parser, ranking, spatial), và Seam B gồm 16 test chạy pipeline thật trên GPU Colab.
> Hiện tại **520/520 bài kiểm thử CPU đều đạt**, kết hợp kiểm tra tĩnh tự động bằng ruff, ty, ESLint và TypeScript build.
> Bên phải là thực nghiệm đo độ chính xác của **GeoCalib** theo góc xoay ảnh: mô hình cho sai số rất nhỏ (≤ 0.7°) trong phạm vi **±45°**, nhưng ngoài ngưỡng ±60° góc ước lượng bị sai lớn mà không có dấu hiệu cảnh báo. Kết quả này củng cố trực tiếp cho thiết kế dùng **đồng thuận đa góc nhìn kết hợp RANSAC mặt sàn** của nhóm.

---

### Slide 16 (`05.2`) — Kết quả định tính đa cảnh & Phân tích trường hợp khó *(0:35)*
> Về kết quả định tính, hệ thống trả về kết quả hợp lý trên nhiều dạng câu hỏi khác nhau từ gọi tên đơn giản (*“a red chair”*), công dụng (*“something to sleep on”*), chất liệu (*“a wooden cabinet”*) đến quan hệ không gian ba ngôi (*“the plant between the sofa and the TV”*).
> Ở khung bên phải là các trường hợp khó và giới hạn hiện tại: với câu hỏi phụ thuộc góc nhìn như *“cánh cửa bên phải khi nhìn vào hai cửa”*, hệ thống tách phần đó vào `unsupported` thay vì đoán sai; ngoài ra việc dùng bounding box căn theo trục có thể làm khoảng cách giữa hai vật đặt chéo nhau bị ước lượng thấp hơn thực tế.

---

### Slide 17 (`06.1`) — Kết luận, Hạn chế & Hướng phát triển *(0:35)*
> Tổng kết lại:
> - **Về kết quả đạt được:** nhóm đã hoàn thiện trọn vẹn pipeline 8 stage từ ảnh thường đến cảnh 3D chuẩn trọng lực, cơ chế biểu diễn 2 kênh + 4 Aspect ép schema, bộ giải 13 quan hệ không gian, web Viewer 3D và 520 kiểm thử tự động.
> - **Về hạn chế:** hiện nhóm chưa hoàn tất benchmark định lượng trên tập dữ liệu gán nhãn ScanNet để hiệu chỉnh các siêu tham số; chưa hỗ trợ quan hệ phụ thuộc góc nhìn, phủ định/đếm; và chưa có bước kiểm tra VRAM trước khi chạy job.
> - **Hướng phát triển:** ưu tiên hàng đầu là đo đạc Precision/Recall và hiệu năng trên ScanNet, mở rộng suy luận không gian phụ thuộc góc nhìn người quan sát, và hoàn thiện cơ chế kiểm soát VRAM cùng lưu trữ bền vững.

---

### Slide 18 — Cảm ơn & Q&A *(0:10)*
> Phần trình bày của nhóm em đến đây là kết thúc. Xin chân thành cảm ơn quý Thầy Cô trong Hội đồng đã lắng nghe. Nhóm em rất mong nhận được các câu hỏi và góp ý của quý Thầy Cô để hoàn thiện đề tài hơn ạ.

---

## Phụ lục: Gợi ý trả lời nhanh các câu hỏi Q&A thường gặp

1. **Vì sao không chỉ dùng SigLIP2 mà phải thêm nhánh Captioning Qwen3-VL + 4 Aspect?**
   - SigLIP2 (giống CLIP) mạnh về ngoại hình tổng thể nhưng dễ nhầm ngữ nghĩa (như vật liệu, công dụng hoặc vật bị cắt một phần). Tách Caption thành 4 Aspect (`identity, appearance, material, use`) giúp câu hỏi về chất liệu hay công dụng so khớp đúng khía cạnh, đồng thời bộ lọc ngữ nghĩa trên tên/từ đồng nghĩa chặn các kết quả chỉ “giống hình dáng” nhưng sai loại vật.
2. **Làm sao đảm bảo LLM (Qwen3-VL) không sinh JSON lỗi làm sập pipeline hoặc query?**
   - Nhóm dùng **xgrammar** (constrained decoding) che toàn bộ token vi phạm JSON Schema ngay ở bước tính logits, kết hợp tính ngân sách token tối đa từ schema và bước kiểm tra ngữ nghĩa hậu xử lý (`ParsedQuery.__post_init__`). Nếu Query vẫn không hợp lệ, hệ thống suy biến an toàn về Plain Query.
3. **Tại sao cần dùng cả GeoCalib lẫn RANSAC mặt sàn trong Gravity Align?**
   - GeoCalib cho tín hiệu ngữ nghĩa biết hướng “lên” (phân biệt sàn với tường/trần) nhưng có nhiễu và chỉ tin cậy trong ±45°. RANSAC mặt phẳng cho pháp tuyến hình học cực kỳ chính xác nhưng không tự biết mặt nào là sàn. Kết hợp hai tín hiệu giúp chọn đúng mặt sàn và căn trục chính xác.
4. **Tại sao chưa có bảng so sánh định lượng Precision/Recall trên ScanNet?**
   - Nhóm đã xây dựng sẵn module đánh giá `scenetiq.evaluation` (Precision, Recall, Top-1 trên 4 nhóm Query + Query phủ định) và 16 test GPU end-to-end, tuy nhiên do giới hạn thời gian và tài nguyên GPU Colab trong đợt khoá luận nên chưa hoàn tất bộ nhãn ground-truth quy mô lớn trên ScanNet. Nhóm trình bày trung thực đây là hạn chế và là ưu tiên số 1 trong hướng phát triển.
