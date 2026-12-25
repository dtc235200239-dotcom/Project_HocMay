# Câu hỏi vấn đáp cho cả dự án

Che cột trả lời, tự nói trước rồi mới xem. Câu hỏi riêng của từng phần nằm cuối mỗi bài trong [ly_thuyet](ly_thuyet/00_Doc_truoc.md).

## Bài toán và dữ liệu

| Câu hỏi | Trả lời ngắn |
|---|---|
| Hệ thống làm gì? | Từ 16 box liên tiếp (khoảng 0,5 giây) của một người, dự đoán người đó có băng qua sau 1–2 giây nữa không, rồi ước lượng mức rủi ro. |
| Phần nào nhóm tự làm, phần nào có sẵn? | YOLO và ByteTrack có sẵn. Nhóm tự xử lý dữ liệu, huấn luyện và so sánh LR, RF, GRU, viết luật rủi ro, ghép hệ thống và làm web. |
| Vì sao huấn luyện bằng PIE mà demo bằng JAAD? | PIE có đủ nhãn và tốc độ xe từng frame, chỉ cần tải annotation 41 MB. JAAD có clip ngắn, dễ demo và là dữ liệu mô hình chưa từng thấy. |
| Vì sao chia theo set? | Mỗi người có khoảng 6 chuỗi gần giống nhau. Chia ngẫu nhiên thì một người nằm ở cả train và test, điểm cao giả. |
| Dữ liệu lệch lớp thế nào, xử lý ra sao? | Chuỗi "băng qua" chiếm 25% train, 20% validation, 28% test. Nhóm tăng trọng số lớp ít khoảng 3 lần và báo cáo F1, AUC thay vì chỉ accuracy. |
| Vì sao chuỗi kết thúc trước lúc băng qua 1–2 giây? | Để là *dự đoán trước*, không phải nhận ra người đang băng qua. |

## Kết quả

| Câu hỏi | Trả lời ngắn |
|---|---|
| Mô hình nào tốt nhất? | Trên test: chỉ box thì RF (AUC 0,930), có tốc độ thì LR (0,931). Kiểm tra bootstrap trên validation cho thấy chênh lệch chưa đủ rõ để xếp hạng. |
| Vì sao học sâu không thắng? | Có thể do ít người, chuỗi ngắn, và đặc trưng "thay đổi so với frame đầu" đã chứa thông tin chuyển động. Đây là giả thuyết. |
| Vì sao web dùng GRU? | Video tải lên không có tốc độ xe nên phải dùng bản chỉ có box. Validation không cho thấy RF hơn GRU rõ rệt, và nhóm chọn GRU từ kế hoạch ban đầu. |
| Vì sao test cao hơn validation? | Có vẻ tập test dễ hơn. Không phải mô hình tốt lên, vì không chỉnh gì theo test. |
| Nhóm có nhìn tập test trước không? | Có một lần ở giai đoạn chạy thử, khi chưa tinh chỉnh. Sau đó mọi cấu hình và ngưỡng chọn trên validation, test chạy lại một lần rồi chốt. |
| ± trong bảng nghĩa là gì? | Độ lệch chuẩn của 3 seed, chỉ phản ánh ngẫu nhiên khi huấn luyện. Dao động do ít người thì xem bằng bootstrap. |

## Điểm yếu và giới hạn

| Câu hỏi | Trả lời ngắn |
|---|---|
| Mô hình sai nhiều nhất khi nào? | Trên validation: xe gần dừng thì báo nhầm 67%, xe đang chạy thì bỏ sót 49%. Mô hình dựa nhiều vào chuyển động của xe. |
| Mức rủi ro có chính xác không? | Không kiểm chứng được, vì không có nhãn va chạm thật. Đó là luật do nhóm đặt từ xác suất, TTC và vị trí. |
| TTC sai khi nào? | Khi người bị che, box bị cắt ở mép ảnh, người đổi tư thế, hoặc tốc độ thay đổi. |
| Kết quả trên web có bằng số trong bảng không? | Không, thấp hơn. Trên JAAD, AUC của GRU chỉ khoảng 0,68 dù dùng box người gán, vì cảnh quay khác PIE. |
| Box của YOLO làm kết quả kém đi bao nhiêu? | Ít: 95% số chuỗi cho cùng kết luận. Vấn đề lớn hơn là 22% số chuỗi không có dự đoán, vì người bị che hoặc ở xa nên YOLO không thấy đủ lâu. |
| Sao không huấn luyện thêm bằng JAAD? | Đã thử, mỗi cách 5 seed. AUC trên JAAD tăng 0,026 nhưng khoảng 95% từ −0,040 đến +0,098, vẫn chứa 0, nên chưa chắc là tốt hơn. Web giữ mô hình học trên PIE. |
| Dùng được ở Việt Nam không? | Chưa biết. PIE và JAAD quay ở nước ngoài, đường ít xe máy và người đi bộ qua đường khác. Cần dữ liệu trong nước để đánh giá. |
| Có thêm thời gian thì làm gì? | Thêm đặc trưng tư thế và hướng nhìn, bù chuyển động của xe, thêm dữ liệu Việt Nam, thử thêm mô hình như LSTM. |
