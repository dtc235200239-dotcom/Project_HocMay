# Câu hỏi vấn đáp cho cả dự án

Che cột trả lời, tự nói trước rồi mới xem. Câu hỏi riêng của từng phần nằm cuối mỗi bài trong [ly_thuyet](ly_thuyet/00_Doc_truoc.md).

## Bài toán và dữ liệu

| Câu hỏi | Trả lời ngắn |
|---|---|
| Hệ thống làm gì? | Từ 16 box liên tiếp (khoảng 0,5 giây) của một người, dự đoán người đó có băng qua sau 1–2 giây nữa không, rồi ước lượng mức rủi ro. |
| Đầu vào và đầu ra là gì? | Cả hệ thống: vào là video từ xe, ra là video có khung, kèm xác suất, TTC và mức rủi ro của từng người. Riêng GRU: vào là 16 box liên tiếp, mỗi box 8 số; ra là xác suất từ 0 đến 1. |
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
| Dùng được ở Việt Nam không? | Mới ở mức thử nghiệm. Trên 22 video nhóm tự gán nhãn, mức cảnh báo đúng khoảng 85% (67/79 người). Bắt đủ 48/48 người qua đường, còn báo thừa 12/31 người không qua. |
| Đo khoảng cách bằng gì khi chỉ có camera? | Coi người cao 1,65 m, chiều cao box cho biết một mét dài bao nhiêu trên ảnh. Phần lệch sang bên khá tin được, phần phía trước chỉ gần đúng vì mỗi camera có tiêu cự khác nhau. |
| Chỗ đông người thì đúng bao nhiêu? | Trước khi sửa luật, cảnh có trên 6 người và người đi xe đúng 21/31 (68%), không kém cảnh vắng (18/26, 69%). Mẫu nhỏ, chỉ 3 video, chưa đo lại với luật mới. |
| Trời mưa hoặc ảnh mờ thì sao? | Kém đi vì YOLO không thấy người. Với ảnh giả lập, tỷ lệ tìm thấy người ở gần giảm từ 87% xuống 86% khi mờ nhẹ, 54% khi mưa to. |
| Không có tốc độ thì sao biết xe đang dừng? | Đo cảnh nền: chọn các điểm trên nhà, cây, vạch kẻ rồi xem 0,1 giây sau chúng dịch bao nhiêu (optical flow). Nền đứng yên là xe dừng, đúng 91,6% trên clip test của JAAD. |
| Có dùng tốc độ xe không? | GRU trên web thì không, vì video tải lên không có. Trên PIE test, thêm tốc độ làm accuracy của LR tăng từ 83,2% lên 88,5%, GRU từ 86,8% lên 88,4%. TTC chịu ảnh hưởng gián tiếp của tốc độ qua độ to lên của box. |
| Có xử lý người đi xe máy không? | Hệ thống nhận ra và bỏ qua họ, không cảnh báo. Trên 15 video, bỏ đúng 264/304 ID đi xe, không bỏ nhầm ai đang qua đường. |
| Tải một video lên thì biết đúng bao nhiêu %? | Không biết được nếu chưa có người xem và ghi ai thực sự qua đường. Xác suất trên web là khả năng người đó băng qua, không phải độ chính xác. |
| Có thêm thời gian thì làm gì? | Thêm đặc trưng tư thế và hướng nhìn, thêm dữ liệu Việt Nam, thử thêm mô hình như LSTM. |
