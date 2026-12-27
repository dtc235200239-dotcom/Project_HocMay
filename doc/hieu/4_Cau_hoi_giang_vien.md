# Câu hỏi giảng viên có thể hỏi Hiếu

Tài liệu của Hiếu: [Công việc](1_Cong_viec.md) · [Lộ trình học](2_Lo_trinh_hoc.md) · [Tóm tắt](3_Tom_tat.md) · [Câu hỏi giảng viên](4_Cau_hoi_giang_vien.md) · [Mục lục chung](../README.md)

Đây là dự đoán, không phải đề thật. Che cột trả lời, tự nói rồi mới xem. Câu mà ai cũng phải trả lời được nằm ở [Câu hỏi chung](../nhom/Cau_hoi_chung.md). Cuối mỗi bài lý thuyết cũng có câu hỏi.

## Về phần của mình

| Câu hỏi | Trả lời |
|---|---|
| Em huấn luyện mô hình nào? | GRU có thêm tốc độ xe: mỗi frame 9 số thay vì 8. Em thử 24 cấu hình, mỗi cấu hình 3 seed, chọn theo AUC trên validation. YOLO và ByteTrack là bản có sẵn, nhóm không huấn luyện lại. |
| Thêm tốc độ xe giúp GRU được bao nhiêu? | Trên test, AUC từ 0,913 lên 0,925. Trên validation tăng 0,023, khoảng 95% từ 0,001 đến 0,043, rất sát ranh giới nên em không nói quá chắc. |
| Vậy xe chậm làm người ta băng qua à? | Không kết luận được. Đây là tương quan: có thể tài xế thấy người nên giảm tốc trước. Muốn nói nguyên nhân phải có thí nghiệm khác. |
| Precision và recall khác nhau thế nào? | Precision: trong những người mô hình báo băng qua, bao nhiêu người băng qua thật. Recall: trong những người băng qua thật, mô hình tìm được bao nhiêu. F1 là trung bình điều hòa của hai số. |
| Hạ ngưỡng thì sao? Lỗi nào nguy hiểm hơn? | Hạ ngưỡng thì recall tăng, precision thường giảm. Với an toàn giao thông, bỏ sót thường nguy hiểm hơn báo nhầm, nên hệ thống thật có thể chọn ngưỡng thấp hơn ngưỡng cho F1 cao nhất. |
| Vì sao không chọn ngưỡng trên test? | Vì ngưỡng sẽ hợp riêng với tập test, điểm cao giả. Nhóm chọn trên validation rồi giữ nguyên khi đo test. |
| CNN hoạt động thế nào? | Các bộ lọc nhỏ trượt trên ảnh. Tầng đầu nhận ra cạnh và góc, tầng sau nhận ra bộ phận và cả vật thể. YOLO dùng mạng này để dự đoán box, lớp và độ tin cậy trong một lần chạy. |
| NMS để làm gì? | Một người thường có nhiều box chồng nhau. NMS giữ box có độ tin cậy cao nhất, xóa các box chồng lên nó quá nhiều (IoU cao), rồi lặp lại. |
| IoU là gì, dùng ở đâu? | Diện tích giao chia diện tích hợp của hai box. ByteTrack dùng để ghép box với track; nhóm dùng để so YOLO với nhãn và phát hiện box nhảy. |
| Vì sao ByteTrack giữ box có độ tin cậy thấp? | Người bị che một phần thường có độ tin cậy thấp. Giữ lại để nối tiếp track cũ, không dùng để tạo ID mới. |
| Box YOLO có làm dự đoán sai đi nhiều không? | Không nhiều: xác suất lệch trung vị 0,022. Vấn đề lớn hơn là người mà YOLO không thấy. |
| Vì sao TTC không cần khoảng cách thật? | Chiều cao trên ảnh tỷ lệ nghịch với khoảng cách. Khi chia, tiêu cự và chiều cao thật triệt tiêu, chỉ còn khoảng cách chia tốc độ, tức là thời gian. |
| Có dùng tốc độ xe không? | GRU trên web thì không. Trên PIE test, thêm tốc độ làm accuracy của LR tăng từ 83,2% lên 88,5%, GRU từ 86,8% lên 88,4%. |
| Có xử lý người đi xe máy không? | Hệ thống nhận ra và bỏ qua họ, không cảnh báo. Trên 15 video, bỏ đúng 264/304 ID đi xe, không bỏ nhầm ai đang qua đường. |
| Chỗ đông người thì sao? | Chưa đo riêng với luật hiện tại. Với luật cũ, cảnh đông đúng 21/31 (68%), cảnh vắng 18/26 (69%), nhưng mẫu chỉ có 3 video đông. |
| Trời mưa hoặc ảnh mờ thì sao? | Kém đi vì YOLO không thấy người. Với ảnh giả lập, tỷ lệ tìm thấy người ở gần giảm từ 87% xuống 86% khi mờ nhẹ, 54% khi mưa to. |
| Mức rủi ro có chính xác không? | Không kiểm chứng được, vì không có nhãn va chạm thật. Đó là luật do nhóm đặt từ xác suất, TTC, vị trí và khoảng cách. |
| TTC sai khi nào? | Khi người bị che, box bị cắt ở mép ảnh, người đổi tư thế, hoặc tốc độ thay đổi. |
| Box của YOLO làm kết quả kém đi bao nhiêu? | Ít: 95% số chuỗi cho cùng kết luận. Vấn đề lớn hơn là 22% số chuỗi không có dự đoán, vì YOLO không thấy người đủ lâu. |

## Theo giáo trình

Số trang trong ngoặc là trang của *Giáo trình Học máy* (TS. Trần Quang Quý chủ biên, NXB Đại học Thái Nguyên, 2026).

| Câu hỏi | Trả lời |
|---|---|
| Vì sao ngưỡng không phải 0,5? (trang 163) | Ngưỡng tùy yêu cầu bài toán. Nhóm chọn ngưỡng cho F1 cao nhất trên validation; GRU trên web dùng khoảng 0,57. |
| YOLO, ByteTrack | Tìm người trong từng ảnh, rồi nối các box của cùng một người. Nhóm dùng bản có sẵn. |
