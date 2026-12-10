# Kịch bản thuyết trình bảo vệ NCKH: SceneTIQ

| Phần | Slide | Thời lượng | Câu cần đọng lại |
|---|---|---|---|
| **1. Vấn đề và mục tiêu** | 1–6 | ~3:30 | Chỉ cần ảnh chụp thường để tìm vật trong 3D bằng lời nói tự nhiên. |
| **2. Phương pháp và demo** | 7–12 | ~6:05 | Đóng góp chính là Grounding đa chiều và bộ suy luận Query Engine. |
| **3. Thực nghiệm và kết luận** | 13–18 | ~3:00 | Parser giúp cải thiện rõ rệt; tách vật từ ảnh RGB là điểm nghẽn chính. |

---

## PHẦN 1. VẤN ĐỀ VÀ MỤC TIÊU (~3:30)

### Slide 1. Bìa (0:20)
> Kính thưa quý Thầy Cô trong Hội đồng. Em là Võ Đức Luật, đại diện nhóm cùng bạn Trần Duy Khải trình bày đề tài: **“Xây dựng hệ thống tương tác nhận thức và suy luận không gian cho cảnh 3D với từ vựng mở”**, dưới sự hướng dẫn của thầy Đặng Việt Hùng.

### Slide 2. Mục lục (0:10)
> Bài trình bày của nhóm em gồm 6 phần chính như trên slide. Sau đây, em xin đi vào phần đầu tiên: **Đặt vấn đề và lý do chọn đề tài**.

### Slide 3. Đặt vấn đề (0:50)
*Chỉ vào mục “Phát biểu bài toán” ở đoạn cuối.*

> Thưa quý Thầy Cô, xuất phát từ nhu cầu thực tế trong quản lý tài sản, thiết kế nội thất hay điều hướng robot dịch vụ: sẽ rất thuận tiện nếu người dùng chỉ cần cầm điện thoại chụp vài chục tấm ảnh một căn phòng, rồi hỏi tự nhiên như: **“Cái đèn gần ghế sofa ở đâu?”**, và hệ thống chỉ ra đúng chiếc đèn đó trong không gian 3D.
>
> Tuy nhiên, các hướng tiếp cận hiện nay đang vướng ba hạn chế lớn: **thứ nhất**, đòi hỏi cảm biến đo độ sâu chuyên dụng như LiDAR hay camera RGB-D; **thứ hai**, chỉ nhận diện được các nhãn vật thể cố định đã học sẵn; và **thứ ba**, chưa xử lý tốt các mô tả thuộc tính hay quan hệ không gian giữa các vật.
>
> Chính vì vậy, nhóm em đặt ra bài toán: chỉ sử dụng **ảnh chụp thường** làm đầu vào, hệ thống tự dựng lại cảnh 3D, tách riêng từng vật thể, và cho phép truy vấn trực tiếp bằng ngôn ngữ tự nhiên.

### Slide 4. Mục tiêu và phạm vi (0:35)
> Từ bài toán đó, nhóm em xác định bốn mục tiêu cụ thể: dựng không gian 3D, tách từng vật thể, truy vấn bằng từ vựng mở, và hiển thị trực quan trên trình duyệt web.
>
> Hệ thống hỗ trợ bốn nhóm câu hỏi: tìm theo **tên vật**, theo **thuộc tính** (như màu sắc, kích thước), theo **quan hệ không gian**, và **kết hợp nhiều điều kiện**. Đặc biệt, nếu vật được hỏi không có trong phòng, hệ thống sẽ báo không tìm thấy thay vì đoán bừa.
>
> Về phạm vi, đề tài tập trung vào cảnh tĩnh trong nhà và hoạt động hoàn toàn zero-shot, không huấn luyện lại mô hình.

### Slide 5. Nghiên cứu liên quan (0:55)
*Nói theo từng cột, từ trái qua phải.*

> Để giải quyết bài toán này, nhóm em đã khảo sát các nghiên cứu liên quan ở ba mảng kỹ thuật chính:
> * **Về dựng hình 3D:** Các phương pháp SfM truyền thống chạy chậm và thiếu kích thước thật. Nhóm em dùng **Depth Anything 3 (DA3)** để ước lượng độ sâu chuẩn và tư thế camera, sau đó tự động căn thẳng đứng lại toàn cảnh.
> * **Về tách vật thể 3D:** Thay vì phụ thuộc vào mesh chuẩn hay ảnh độ sâu, nhóm em chỉ dùng ảnh RGB: kết hợp **SAM 2** tách vùng trên từng ảnh rồi gộp lại qua nhiều góc nhìn.
> * **Về tìm vật bằng ngôn ngữ:** Nếu chỉ so khớp ảnh dễ gây nhầm nghĩa, còn để mô hình ngôn ngữ tự đoán tọa độ thì kém chính xác. Nhóm em kết hợp cả hình ảnh lẫn mô tả văn bản, rồi tính toán quan hệ trực tiếp trên hình học 3D.

### Slide 6. Nền tảng và đóng góp (0:30)
*Chỉ tay lần lượt từ cột A sang cột C.*

> Từ phân tích trên có thể thấy, các mô hình hiện nay thường hoạt động rời rạc, mỗi giải pháp chỉ giải quyết tốt một phần nhỏ của bài toán. Vì vậy, hướng tiếp cận của nhóm em là kế thừa sức mạnh từ các nền tảng tốt nhất và tích hợp chúng thành một hệ thống hoàn chỉnh từ ảnh thô đến truy vấn 3D.
>
> Cụ thể trên slide: **Nhóm A** là 6 mô hình nền tảng nhóm kế thừa nguyên bản cho từng tác vụ đơn lẻ. **Nhóm B** là thuật toán MaskClustering nhóm cài đặt lại để kết nối khâu tách ảnh 2D sang đám mây điểm 3D. Và **Nhóm C** là phần đóng góp nhóm tự phát triển thêm — bao gồm căn chỉnh trọng lực, biểu diễn đa chiều, bộ suy luận **Query Engine** và giao diện Web 3D — giúp gắn kết các mảnh ghép rời rạc trên thành một luồng xử lý thống nhất.

---

## PHẦN 2. PHƯƠNG PHÁP VÀ DEMO (~6:05)

### Slide 7. Kiến trúc tổng thể (1:50)
*Slide trọng tâm: chỉ tay theo từng khối, ngắt nhịp rõ ràng giữa các layer.*

> Chuyển sang phần phương pháp đề xuất, đây là kiến trúc tổng thể của hệ thống, gồm ba tầng xử lý chạy một lần cho mỗi cảnh, và một khối truy vấn chạy theo từng câu hỏi:
>
> **Đầu tiên là Tầng 1 – Reconstruction (Dựng cảnh):** Từ tập ảnh RGB, **DA3** ước lượng độ sâu và vị trí camera để dựng thành **đám mây điểm**. Sau đó, **Gravity Align** xoay lại toàn bộ cảnh cho thẳng đứng, giúp xác định đúng phương trên – dưới.
>
> **Tiếp theo là Tầng 2 – Perception (Nhận thức):** **SAM 2** tách các vùng vật thể (mask) trên từng ảnh 2D. Khối **Project points** chiếu điểm 3D lên ảnh, giúp **MaskClustering** gom các mask cùng một vật từ nhiều góc nhìn thành các khối vật thể 3D độc lập, nhưng lúc này chưa có tên.
>
> **Thứ ba là Tầng 3 – Grounding (Biểu diễn ngữ nghĩa):** Từ những góc nhìn rõ nhất của mỗi vật, **SigLIP2** trích xuất đặc trưng hình ảnh, còn **Qwen3-VL** sinh mô tả văn bản theo 4 khía cạnh gồm: tên, ngoại hình, chất liệu và công dụng.
>
> **Cuối cùng là khối Query:** Ví dụ với câu *“the lamp near the sofa”*, **Query Parser** tách ra vật cần tìm là *lamp*, vật mốc là *sofa*, và quan hệ *near*. Hệ thống chấm điểm kết hợp ảnh và mô tả để xếp hạng, rồi đưa qua **Spatial Solver** kiểm tra khoảng cách 3D thực tế và tô sáng kết quả ngay trên màn hình.

**Bảng tra nhanh khi Hội đồng hỏi (không đọc):**

| Khối | Dùng để làm gì | Input | Output |
|---|---|---|---|
| **1. Reconstruction** | **Dựng cảnh 3D** | **Ảnh RGB** | **Đám mây điểm đã căn thẳng đứng + camera** |
| Depth Anything 3 | Ước lượng hình học | Ảnh RGB | Độ sâu + vị trí và thông số camera |
| Point cloud | Đưa pixel vào không gian 3D | Ảnh, độ sâu, camera | Đám mây điểm có màu |
| Gravity Align | Xoay cảnh về phương thẳng đứng | Đám mây điểm, camera, ảnh | Đám mây điểm và camera đã xoay |
| **2. Perception** | **Tách từng vật** | **Ảnh + đám mây điểm + camera** | **Các vật thể 3D chưa có tên** |
| SAM 2 | Tách vùng vật trên ảnh | Ảnh RGB | Mask 2D của từng ảnh |
| Project points | Nối điểm 3D với ảnh 2D | Đám mây điểm, camera | Vị trí mỗi điểm trên từng ảnh |
| MaskClustering | Gộp mask của cùng một vật | Mask 2D + điểm đã chiếu | Vật thể 3D |
| **3. Grounding** | **Mô tả vật để tìm bằng lời** | **Vật thể 3D + ảnh** | **Vector hình ảnh + mô tả bằng chữ** |
| SigLIP2 | Mã hóa hình ảnh | Ảnh cắt của vật | Vector hình ảnh |
| Qwen3-VL | Viết mô tả | Ảnh cắt của vật | JSON mô tả, rồi thành 4 vector (nhờ Qwen3-Embedding) |
| **Query** | **Trả lời câu hỏi** | **Câu hỏi + dữ liệu Grounding** | **Vật cần tìm, tô màu trong 3D** |
| Query Parser | Phân tích câu | Câu hỏi | Vật cần tìm, vật mốc, quan hệ |
| Image + caption scores | So câu hỏi với từng vật | Vật cần tìm, vật mốc + các vector | Hai điểm số cho mỗi vật |
| Combine & rank | Gộp điểm | Hai điểm số | Bảng xếp hạng |
| Spatial solver | Kiểm tra quan hệ | Bảng xếp hạng, quan hệ, vị trí 3D | Vật thỏa quan hệ |

### Slide 8. Reconstruction Layer (0:30)
*Chỉ khung bên phải, từ bước 01 đến 04.*

> Đi vào chi tiết từng tầng, ở **Tầng 1 (Reconstruction)**, vấn đề cần giải quyết là cảnh dựng từ ảnh thường bị nghiêng trục. Nhóm em kết hợp **GeoCalib** để lấy hướng thẳng đứng từ nhiều ảnh đồng thuận, dùng **RANSAC** tìm mặt sàn để tinh chỉnh, rồi áp dụng phép xoay **Rodrigues** đưa cả cảnh lẫn camera về đúng phương trọng lực.

### Slide 9. Perception Layer (0:55)
*Chỉ nhánh dưới, nhánh trên, rồi khung nét đứt MaskClustering. Đi theo chiều mũi tên.*

> Sau khi đã dựng xong đám mây điểm thẳng đứng, hệ thống chuyển sang **Tầng 2 – Perception** để tách riêng từng vật thể. Sơ đồ này gồm hai nhánh xử lý song song và hội tụ tại khung nét đứt **MaskClustering**:
>
> * **Đầu tiên là nhánh dưới – xử lý ảnh 2D:** Từ các ảnh chụp, **SAM 2** khoanh vùng từng vật thể thành các mask. Khối **Quality filter** sẽ lọc bỏ những vùng quá nhỏ và giữ lại các mask có độ tin cậy cao — như hình minh họa ở giữa, mỗi màu là một vùng mask riêng biệt.
> * **Tiếp theo là nhánh trên – hình học 3D:** Dữ liệu độ sâu và camera tạo thành đám mây điểm. Khối **3D-to-2D Projection** chiếu ngược các điểm 3D này lên từng tấm ảnh, giúp xác định mỗi vùng mask 2D đang chứa những điểm 3D nào.
> * **Hai nhánh gặp nhau tại View consensus:** Tại đây, hệ thống đối chiếu qua nhiều góc nhìn để trả lời câu hỏi: hai mask ở hai ảnh khác nhau có thuộc cùng một vật thể không? Nếu đủ số góc nhìn đồng thuận, **Mask Merging** sẽ gộp chúng lại.
>
> Kết quả thu được là hình bên phải: mỗi màu đại diện cho một vật thể 3D độc lập kèm theo độ tin cậy, nhưng lúc này chưa có tên gọi. Việc định danh và mô tả chi tiết cho từng vật sẽ được thực hiện ở tầng tiếp theo.

### Slide 10. Grounding Layer (0:45)
*Chỉ khung trái rồi khung phải.*

> Tại **Tầng 3 (Grounding)** – nơi tập trung đóng góp của nhóm – mỗi vật thể được mã hóa qua hai kênh song song:
> * **Kênh hình ảnh:** Chọn các góc nhìn rõ nhất, cắt ảnh ở nhiều tỉ lệ (cắt sát, cắt rộng lấy ngữ cảnh, và che nền) rồi đưa qua SigLIP2.
> * **Kênh mô tả:** Qwen3-VL viết mô tả theo 4 khía cạnh tách biệt. Nhờ vậy, khi người dùng hỏi *“đồ vật bằng gỗ”*, hệ thống chỉ đối chiếu đúng vào trường *chất liệu*, tránh nhiễu từ các thông tin khác. Ngoài ra, màu sắc và kích thước được tính trực tiếp từ hình học 3D.

### Slide 11. Query Engine (0:45)
*Nói chậm, chỉ lần lượt từng khối.*

> Dữ liệu sau khi biểu diễn sẽ được đưa vào **Query Engine** để xử lý câu hỏi qua 3 bước:
> 1. **Query Parser** phân tích cấu trúc câu, hỗ trợ cả tiếng Việt lẫn tiếng Anh.
> 2. **Hybrid Ranking** giữ lại các vật đúng loại, chuẩn hóa điểm ảnh và điểm mô tả bằng **z-score** rồi cộng lại. Nếu không có vật nào phù hợp, hệ thống trả về rỗng.
> 3. **Spatial Solver** kiểm tra quan hệ hình học. Chẳng hạn đèn A cách sofa 0,2m đạt 0,78 điểm, trong khi đèn B cách 2,5m chỉ đạt 0,04 điểm, hệ thống sẽ chọn đèn A. Hiện bộ giải hỗ trợ **21 loại quan hệ không gian**.

### Slide 12. Demo hệ thống (1:32)
> Để trực quan hóa toàn bộ quy trình trên, em xin mời quý Thầy Cô theo dõi video demo thực tế trên một cảnh phòng ngủ của bộ dữ liệu ScanNet++.

*Phát video từ 0:44 đến hết (72 giây). Thuyết minh theo mốc:*

| Mốc video | Màn hình | Lời nói |
|---|---|---|
| 0:44 | Cảnh 3D, rồi tô màu từng vật | “Đây là không gian 3D đã dựng xong; mỗi màu đại diện cho một vật thể tách được.” |
| 0:58 | *where can I sleep?* | “Thử truy vấn theo công dụng: *where can I sleep?* – hệ thống khoanh đúng chiếc giường.” |
| 1:04 | *something to sit on* | “Tương tự với *something to sit on* – vùng màu càng đỏ thể hiện mức độ phù hợp càng cao.” |
| 1:10 | *the pink striped pillow* | “Truy vấn thuộc tính: *the pink striped pillow* – tìm đúng chiếc gối sọc hồng.” |
| 1:22 – 1:36 | *lamp near monitor / speaker next to monitor* | “Các truy vấn quan hệ không gian như đèn gần màn hình hay loa cạnh màn hình đều được xác định chính xác.” |
| 1:48 | *the tallest shelf* | “Cuối cùng là truy vấn so sánh kích thước: *the tallest shelf* – chọn đúng chiếc kệ cao nhất.” |

---

## PHẦN 3. THỰC NGHIỆM VÀ KẾT LUẬN (~3:00)

### Slide 13. Thiết lập đánh giá (0:30)
*Chỉ vào hàng “Grounding” (Thực thể GT).*

> Tiếp theo, em xin trình bày phần thực nghiệm và đánh giá. Để khoanh vùng chính xác điểm yếu của hệ thống, nhóm em đánh giá độc lập từng tầng. Hai tầng đầu chấm trực tiếp từ **ảnh RGB**. Riêng tầng Grounding được chấm trên **nhãn vật thể chuẩn (GT)** để tách bạch khỏi sai số của bước tách vật. Nhóm thử nghiệm trên 10 cảnh ScanNet++ (gồm 588 câu có đáp án, 50 câu không có đáp án) và 5 cảnh ScanRefer (229 câu).

### Slide 14. Kết quả Reconstruction & Perception (0:30)
*Chỉ thanh màu đỏ, dừng ở dải “Điểm nghẽn”.*

> Về kết quả hai tầng đầu trên 4 cảnh ScanNet++, sai số vị trí camera đạt **5,1 cm**, còn độ chính xác tách vật đạt **AP50 là 19,8%**. Cột màu xám là ISBNet dùng mesh chuẩn và có huấn luyện 3D nên chỉ đưa vào làm mốc tham khảo. Con số này chỉ ra rõ: **tách vật thể từ ảnh RGB chính là điểm nghẽn lớn nhất của toàn hệ thống**.

### Slide 15. Kết quả Grounding (0:45)
*Nói chậm, chỉ biểu đồ trước, bốn ô số sau.*

> Ở tầng Grounding, khi dùng vật thể chuẩn, hệ thống trả lời đúng **50,0%** trên ScanNet++ và **44,5%** trên ScanRefer.
>
> Biểu đồ bên trái cho thấy vai trò rõ rệt của **Query Parser**: khi có Parser, độ chính xác ở nhóm câu hỏi thuộc tính tăng gấp đôi (từ 25,7% lên 50,5%), nhóm không gian tăng từ 22,8% lên 45,9%, và nhóm kết hợp tăng gần gấp ba (từ 15,6% lên 45,6%). Riêng nhóm chỉ hỏi tên vật giảm nhẹ 4,4% do bộ lọc tên đôi khi loại nhầm nhãn đồng nghĩa.
>
> Đổi lại, hệ thống từ chối chính xác **78%** câu hỏi về vật không tồn tại, với thời gian xếp hạng trung bình chỉ **0,37 giây**.

### Slide 16. Hạn chế (0:30)
> Bên cạnh những kết quả đạt được, nhóm em cũng nhìn nhận thẳng thắn các hạn chế hiện tại. Về hệ thống, chất lượng tách vật từ ảnh RGB còn thấp; các quan hệ trái/phải/trước/sau còn phụ thuộc góc nhìn; và chưa hỗ trợ câu hỏi đếm số lượng. Về đánh giá, chưa có bộ dữ liệu tiếng Việt chuẩn để đo lường và hai tầng đầu mới thử nghiệm trên 4 cảnh do giới hạn VRAM.

### Slide 17. Kết luận và hướng phát triển (0:35)
> Tổng kết lại, nhóm em đã xây dựng trọn vẹn hệ thống từ ảnh chụp thường đến truy vấn vật thể 3D bằng cả tiếng Việt và tiếng Anh. Thực nghiệm chứng minh việc phân tích cấu trúc câu hỏi giúp cải thiện vượt trội khả năng suy luận không gian.
>
> Trong thời gian tới, nhóm định hướng nâng cấp tầng Perception để giải quyết điểm nghẽn tách vật, mở rộng đánh giá trên Nr3D, Multi3DRefer và bổ sung tính năng đếm cũng như tìm nhiều mục tiêu cùng lúc.

### Slide 18. Cảm ơn (0:10)
> Em xin chân thành cảm ơn quý Thầy Cô đã lắng nghe. Nhóm em rất mong nhận được những ý kiến đóng góp từ Hội đồng ạ.

---

## BÍ KÍP RÚT GỌN KHI BỊ ÉP GIỜ (CÒN 8–10 PHÚT)
* **Slide 5:** Chỉ nói 1 câu chốt: *“Nhóm em chỉ dùng ảnh RGB thường, kết hợp hình ảnh với mô tả 4 khía cạnh để tìm vật trên hình học 3D.”*
* **Slide 8, 9, 10:** Lướt nhanh qua vì Slide 7 đã bao quát đủ luồng đi.
* **Slide 12 (Demo):** Chỉ phát đoạn từ `1:10` đến `1:36` (ví dụ thuộc tính và quan hệ không gian).
* **Giữ nguyên thời lượng cho:** Slide 7 (Kiến trúc), Slide 11 (Query Engine), Slide 14–15 (Thực nghiệm).

---

## HỎI ĐÁP VỚI HỘI ĐỒNG

### Phương pháp
**1. Nhóm chỉ ghép các mô hình có sẵn, vậy đóng góp là gì?**
> Dạ, đúng là hai tầng đầu chủ yếu kế thừa phương pháp đã công bố. Đóng góp chính của nhóm nằm ở việc tích hợp toàn trình và tự phát triển tầng Grounding cùng Query Engine: mô tả vật theo hai kênh, phân tích cấu trúc câu hỏi, xếp hạng và tính toán quan hệ hình học trong 3D. Bằng chứng là khi bỏ Query Parser, độ chính xác ở nhóm câu hỏi không gian giảm từ 45,9% xuống còn 22,8%.

**2. Vì sao dùng z-score?** *(Mở phụ lục PL3)*
> Dạ, vì điểm số của SigLIP2 và Qwen3-Embedding nằm trên hai thang đo khác nhau nên không thể cộng trực tiếp. Z-score giúp chuẩn hóa để biết một vật nổi bật đến mức nào so với các vật khác trong cùng cảnh. Còn việc từ chối vật không tồn tại là nhờ bước lọc theo tên (Label gate), không phải do z-score.

**3. Các trọng số được chọn thế nào?**
> Dạ, nhóm đặt theo thiết kế ban đầu, chưa khảo sát lưới tham số nên không khẳng định là tối ưu. Hai kênh ảnh và mô tả có trọng số bằng nhau (0,5). Trong Spatial Solver, vật mốc có số mũ 0,5, nhỏ hơn vật cần tìm là 1, để điểm của vật mốc không lấn át kết quả cuối.

**4. Vì sao không fine-tune?**
> Dạ, vì mục tiêu của đề tài là từ vựng mở và chạy ngay trên cảnh mới (zero-shot). Việc fine-tune đòi hỏi dữ liệu gán nhãn 3D lớn, tốn tài nguyên GPU và dễ làm mô hình bị lệch về các nhãn cố định đã học.

**5. Vì sao cần căn trọng lực?** *(Mở phụ lục PL4)*
> Dạ, vì các quan hệ không gian như “trên” và “dưới” chỉ có ý nghĩa chính xác khi biết phương thẳng đứng. Phép xoay Rodrigues được áp dụng đồng thời cho cả đám mây điểm và tư thế camera để hai bên luôn khớp nhau.

### Thực nghiệm
**6. Con số 50% có phải kết quả từ ảnh đến câu trả lời không?**
> Dạ không ạ. Con số này đo trên nhãn vật thể chuẩn (GT) để đánh giá độc lập chất lượng tầng Grounding. Khi chạy đầu-cuối từ ảnh RGB, kết quả còn phụ thuộc vào độ chính xác của bước tách vật, hiện đạt AP50 là 19,8%.

**7. SceneTIQ cao hơn ISBNet, vậy có tốt hơn không?**
> Dạ, nhóm không kết luận như vậy vì điều kiện đầu vào khác nhau: ISBNet dùng mesh chuẩn và có huấn luyện 3D, trong khi SceneTIQ chỉ dùng ảnh RGB thường. Nhóm đưa vào để làm mốc hình dung độ khó của tập dữ liệu ScanNet++.

**8. Vì sao hai tầng đầu chỉ đo trên 4 cảnh?**
> Dạ, do giới hạn bộ nhớ GPU (40 GB VRAM) khi xử lý đồng thời khoảng 80 ảnh độ phân giải cao cho một cảnh, nhóm mới hoàn tất đánh giá từ đầu đến cuối trên 4 cảnh và đã nêu rõ đây là kết quả bước đầu trong phần hạn chế.

**9. 0,37 giây có phải tổng thời gian trả lời không?**
> Dạ không ạ. Đó là thời gian xếp hạng và giải quan hệ không gian sau khi câu hỏi đã được phân tích, chưa bao gồm thời gian chạy LLM ở bước Query Parser.

**10. Vì sao ScanRefer chỉ có 229 câu?**
> Dạ, nhóm lấy mẫu 250 câu trên 5 cảnh; trong đó có 229 câu có đầy đủ dữ liệu vật thể chuẩn tương ứng để chạy đánh giá trên phiên bản hiện tại.

**11. Đã đánh giá tiếng Việt chưa?**
> Dạ chưa có số liệu định lượng ạ. Hệ thống hỗ trợ tiếng Việt bằng cách dịch/trích xuất cụm từ tiếng Anh tương ứng ở bước Query Parser, tuy nhiên các bộ dữ liệu chuẩn như ScanNet++ hay ScanRefer đều dùng tiếng Anh.

### Triển khai
**12. GPU có đủ bộ nhớ không?**
> Dạ, các mô hình suy luận chiếm khoảng 21 GB VRAM. Nếu giữ đồng thời trên GPU lúc dựng cảnh 3D, mức tiêu thụ lên tới 37,3 GB trên card 40 GB. Vì vậy nhóm tạm chuyển các mô hình này sang CPU trong giai đoạn dựng cảnh và tách vật.

**13. Phân công trong nhóm thế nào?**
> Dạ, em phụ trách kiến trúc hệ thống backend, ba tầng xử lý, Query Engine và thực nghiệm đánh giá. Bạn Trần Duy Khải phụ trách phát triển ứng dụng web và trình xem 3D tương tác.
