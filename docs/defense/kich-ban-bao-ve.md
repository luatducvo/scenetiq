# Kịch bản bảo vệ SceneTIQ

Thời lượng: 10 phút (dự kiến 9:50). Slide: `scenetiq-defense.pptx`. Lời nói của từng slide cũng nằm trong Speaker Notes.

## Mục lục slide

| # | Slide | Thời gian |
|---|---|---|
| 1 | Tiêu đề | 0:20 |
| 2 | Nội dung | 0:20 |
| 3 | Bài toán | 1:00 |
| 4 | Đóng góp chính | 0:45 |
| 5 | Kiến trúc tổng thể | 1:15 |
| 6 | Tách Instance | 1:00 |
| 7 | Instance Embedding | 0:50 |
| 8 | Caption theo Aspect | 0:50 |
| 9 | Hybrid Ranking và Spatial Reasoning | 1:15 |
| 10 | Kết quả định tính | 1:00 |
| 11 | Hạn chế và hướng phát triển | 0:40 |
| 12 | Kết luận | 0:25 |
| 13 | Cảm ơn | 0:10 |

## Lời trình bày

### 1. Tiêu đề (0:20)

Kính chào quý thầy cô trong hội đồng. Em là [Họ tên], dưới sự hướng dẫn của [GVHD].

Hôm nay em xin trình bày đồ án SceneTIQ: hệ thống truy vấn đối tượng 3D bằng ngôn ngữ tự nhiên, xây dựng trực tiếp từ những tấm ảnh chụp thông thường.

### 2. Nội dung (0:20)

Bài trình bày gồm năm phần: bài toán và đóng góp; cách dựng cảnh và tách từng đồ vật; cách mô tả mỗi đồ vật; cách trả lời truy vấn; và cuối cùng là kết quả, hạn chế, kết luận.

### 3. Bài toán (1:00)

Đầu vào của hệ thống chỉ là một tập ảnh chụp căn phòng bằng điện thoại: không cần hiệu chỉnh camera, không cần biết vị trí chụp.

Từ đó hệ thống dựng lại cảnh 3D và tách cảnh thành từng đồ vật riêng, mà em gọi là Instance.

Người dùng gõ một câu tự do, tiếng Việt hoặc tiếng Anh, ví dụ “cái đèn gần sofa”, và hệ thống tô sáng đúng đồ vật đó trên mô hình 3D.

Về mặt học thuật, đây là bài toán open-vocabulary 3D instance segmentation kết hợp 3D visual grounding, nhưng xuất phát từ ảnh chưa hiệu chỉnh thay vì từ dữ liệu quét 3D có sẵn.

### 4. Đóng góp chính (0:45)

Hệ thống dùng lại các foundation model có sẵn cho phần nhận thức, còn phần em tự thiết kế gồm bốn đóng góp chính.

Một: Instance Embedding đa góc nhìn, chọn những view nhìn rõ đồ vật nhất để tạo vector hình ảnh.

Hai: Caption có cấu trúc theo bốn Aspect, giúp so khớp đúng khía cạnh người dùng hỏi.

Ba: Hybrid Ranking kết hợp hai kênh hình ảnh và Caption.

Bốn: Spatial Reasoning, chấm điểm 13 loại quan hệ không gian trực tiếp trên hình học 3D.

### 5. Kiến trúc tổng thể (1:15)

Hệ thống chia làm hai giai đoạn.

Giai đoạn dựng cảnh chạy một lần cho mỗi bộ ảnh, trên GPU. Depth Anything 3 ước lượng độ sâu và vị trí camera của mọi ảnh trong một lần chạy; TSDF fusion gộp thành mesh; sau đó cảnh được căn theo trọng lực để biết đâu là phía trên; tiếp theo tách Instance; cuối cùng mỗi Instance được tạo embedding hình ảnh và Caption. Kết quả lưu thành một Scene.

Giai đoạn truy vấn chạy mỗi khi người dùng gõ câu hỏi: Query Parser phân tích câu, Hybrid Ranking chấm điểm các Instance đã lưu, Spatial Solver xử lý quan hệ không gian, và kết quả hiển thị dạng heatmap trên viewer 3D trong trình duyệt.

Vì mọi thứ nặng đã tính sẵn ở giai đoạn đầu, truy vấn chỉ là các phép so sánh vector và hình học, nên trả lời rất nhanh.

### 6. Tách Instance (1:00)

Để tách đồ vật, em không dùng mô hình phân lớp cố định, vì như vậy chỉ tìm được những lớp đã huấn luyện.

Nhánh trên: mesh được chia thành superpoint, là những mảnh bề mặt nhỏ gần như chắc chắn thuộc về một vật.

Nhánh dưới: SAM2 sinh mask cho mọi vật trong từng ảnh mà không cần biết vật đó là gì.

MV3DIS gộp các superpoint lại khi chúng thường xuyên rơi vào cùng một mask qua nhiều góc nhìn. Kết quả là các Instance 3D chỉ có id, chưa có tên. Tên và ý nghĩa sẽ do bước mô tả phía sau đảm nhận, nên hệ thống mở với mọi loại đồ vật.

### 7. Instance Embedding (0:50)

Với mỗi Instance, em chiếu các điểm 3D của nó vào mọi ảnh và kiểm tra độ sâu để loại những ảnh mà vật bị che khuất.

Hệ thống giữ tối đa năm view nhìn thấy vật rõ nhất. Trên mỗi view cắt ba crop: hai crop có ngữ cảnh xung quanh và một crop chỉ có vật.

SigLIP2 mã hoá các crop và gộp lại thành một vector duy nhất cho Instance. Vector này nằm cùng không gian với văn bản, nên so sánh trực tiếp được với câu truy vấn.

### 8. Caption theo Aspect (0:50)

Kênh thứ hai là văn bản. Em đưa ba view tốt nhất cho mô hình thị giác–ngôn ngữ Qwen3-VL, làm tối nền và khoanh khung đỏ để mô hình biết cần mô tả vật nào.

Đầu ra bị ép đúng một JSON Schema bằng constrained decoding, nên luôn hợp lệ: gồm tên, từ đồng nghĩa và bốn Aspect là identity, appearance, material và use.

Mỗi Aspect được Qwen3-Embedding nhúng thành một vector riêng. Nhờ vậy câu hỏi “thứ làm bằng gỗ” sẽ được so với Aspect chất liệu, thay vì so với cả đoạn mô tả.

### 9. Hybrid Ranking và Spatial Reasoning (1:15)

Khi người dùng gõ “cái đèn gần sofa”, Query Parser dùng Qwen3-VL, cũng với constrained decoding, để chuyển câu thành cấu trúc có kiểu: đối tượng cần tìm là đèn, mốc là sofa, quan hệ là near. Định tuyến luôn dựa trên cấu trúc này, không dựa trên từ khoá.

Với mỗi cụm danh từ, Hybrid Ranking tính hai điểm: điểm hình ảnh từ SigLIP2 và điểm Caption từ Aspect khớp nhất. Hai điểm đến từ hai mô hình khác thang đo, nên em chuẩn hoá z-score trong phạm vi cảnh rồi lấy trung bình.

Từ đó có các ứng viên Target và Anchor. Spatial Solver xét mọi tổ hợp, chấm điểm quan hệ trên bounding box 3D đã căn trọng lực, và chọn tổ hợp tốt nhất. Kết quả: cái đèn thật sự ở gần sofa được tô sáng, kèm cả sofa làm mốc.

### 10. Kết quả định tính (1:00)

Đây là một số kết quả trên cảnh thực tế. Màu đỏ là Instance có điểm cao nhất.

Truy vấn theo tên vật, ví dụ “cái ghế”. Truy vấn theo thuộc tính, ví dụ “thứ làm bằng gỗ”, được trả lời nhờ Aspect material. Truy vấn có quan hệ không gian như “cái đèn gần sofa” chọn đúng chiếc đèn cạnh sofa chứ không phải chiếc đèn bất kỳ. Và truy vấn theo công dụng, “chỗ để ngồi”, tìm ra ghế và sofa dù câu hỏi không nêu tên vật nào.

[Nếu có thời gian: chuyển sang demo trực tiếp trên viewer.]

### 11. Hạn chế và hướng phát triển (0:40)

Hệ thống còn một số hạn chế. Các quan hệ phụ thuộc góc nhìn như trái, phải, trước, sau, cũng như phủ định và đếm, chưa được hỗ trợ; khi gặp, hệ thống tách riêng phần đó và báo cho người dùng thay vì trả lời sai.

Các quan hệ theo phương đứng cần cảnh được căn trọng lực thành công. Và đồ án chưa có đánh giá định lượng trên benchmark.

Hướng phát triển: đánh giá trên ScanNet và ScanRefer, bổ sung quan hệ phụ thuộc góc nhìn, và tăng tốc giai đoạn dựng cảnh.

### 12. Kết luận (0:25)

Tóm lại, SceneTIQ dựng cảnh 3D và tách đồ vật chỉ từ ảnh chụp thường; mô tả mỗi đồ vật bằng hai kênh bổ trợ nhau là hình ảnh và Caption theo Aspect; và cho phép truy vấn bằng câu tự do, có hiểu quan hệ không gian.

### 13. Cảm ơn (0:10)

Em xin cảm ơn quý thầy cô đã lắng nghe, và rất mong nhận được câu hỏi cũng như góp ý của hội đồng.

## Câu hỏi dự kiến

**Vì sao không dùng một mô hình 3D phân lớp sẵn (ví dụ Mask3D)?**
Mô hình phân lớp chỉ nhận ra các lớp đã huấn luyện. SceneTIQ tách Instance không phụ thuộc lớp rồi mới gán ý nghĩa bằng SigLIP2 và Caption, nên truy vấn được cả những vật ngoài tập lớp.

**Vì sao cần hai kênh, không dùng mỗi SigLIP2?**
SigLIP2 mạnh về hình dạng nhưng yếu với thuộc tính, chất liệu và công dụng. Caption theo Aspect bù phần đó; kết hợp hai kênh ổn định hơn từng kênh riêng.

**Vì sao chuẩn hoá bằng z-score?**
Cosine của SigLIP2 và Qwen3-Embedding có thang khác nhau. z-score trong phạm vi cảnh đưa hai kênh về cùng thang mà không cần chỉnh trọng số bằng tay.

**Vì sao không trả về top-k cố định?**
Số vật đúng thay đổi theo câu hỏi (một cái đèn, hay mọi chỗ để ngồi). Hệ thống giữ mọi Instance có điểm ít nhất bằng một nửa điểm cao nhất (ADR 0001).

**Làm sao biết hướng lên của cảnh?**
GeoCalib ước lượng trọng lực trên từng ảnh, lấy đồng thuận, rồi tinh chỉnh bằng mặt sàn tìm bằng RANSAC. Nếu các ảnh không đồng thuận, hệ thống không xoay và báo cho người dùng.

**Constrained decoding giúp gì?**
xgrammar che mọi token làm JSON sai schema, nên Caption và kết quả parse luôn đúng định dạng, không cần sửa lỗi hay thử lại.

**Truy vấn mất bao lâu?**
Embedding và Caption đã tính sẵn khi dựng cảnh; truy vấn chỉ gồm một lần parse, nhúng câu hỏi, các phép nhân vector và chấm điểm hình học.
