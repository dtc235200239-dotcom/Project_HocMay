# Câu hỏi vấn đáp cho cả dự án

Che cột trả lời, tự nói trước rồi mới xem. Câu hỏi riêng của từng người ở [Tóm tắt từng phần](Tom_tat_tung_phan.md) và cuối mỗi bài [lý thuyết](ly_thuyet/00_Doc_truoc.md). Câu hỏi lý thuyết theo giáo trình của giảng viên ở [Câu hỏi theo giáo trình](Cau_hoi_theo_giao_trinh.md).

## Bài toán và dữ liệu

| Câu hỏi | Trả lời ngắn |
|---|---|
| Hệ thống làm gì? | Từ 16 box liên tiếp (khoảng 0,5 giây) của một người, dự đoán người đó có băng qua sau 1–2 giây nữa không, rồi ước lượng mức rủi ro. |
| Đầu vào và đầu ra là gì? | Cả hệ thống: vào là video từ xe, ra là video có khung kèm xác suất, TTC và mức rủi ro của từng người. Riêng GRU: vào là 16 box, mỗi box 8 số; ra là xác suất từ 0 đến 1. |
| Phần nào nhóm tự làm? | YOLO và ByteTrack có sẵn. Nhóm tự xử lý dữ liệu, huấn luyện và so sánh LR, RF, GRU, viết luật rủi ro và bộ lọc, ghép hệ thống và làm web. |
| Vì sao huấn luyện bằng PIE mà demo bằng JAAD? | PIE có đủ nhãn và tốc độ xe từng frame. JAAD có clip ngắn, dễ demo và là dữ liệu mô hình chưa từng thấy. |
| Vì sao chia theo set? | Mỗi người có khoảng 6 chuỗi gần giống nhau. Chia ngẫu nhiên thì một người nằm ở cả train và test, điểm cao giả. |
| Dữ liệu lệch lớp xử lý ra sao? | Chuỗi "băng qua" chiếm 25% train, 20% validation, 28% test. Nhóm tăng trọng số lớp ít khoảng 3 lần và báo cáo F1, AUC thay vì chỉ accuracy. |
| Vì sao chuỗi kết thúc trước lúc băng qua 1–2 giây? | Để là *dự đoán trước*, không phải nhận ra người đang băng qua. |

## Kết quả

| Câu hỏi | Trả lời ngắn |
|---|---|
| Độ chính xác bao nhiêu %? | Trên PIE test, GRU đúng 86,8% số chuỗi, Random Forest 88,1%, còn luôn đoán "không" đã được 71,9%. Trên 22 video Việt Nam, mức cảnh báo đúng khoảng 85% số người; trên 6 video chưa từng dùng thì khoảng 66%. |
| Sao kết quả thấp hơn mức 90–92% của nhóm khác? | Phải xem họ dùng dữ liệu gì, chỉ số gì và chia tập thế nào. Trên PIE, nhóm đạt accuracy 87–89%, AUC 0,90–0,93 khi không tính LR chỉ dùng box (83%, AUC 0,88). Mức này ngang các bài báo 2020–2021 (82–88%). Các bài từ 2022 đạt 89–93%, phần lớn dùng thêm ảnh, tư thế hoặc cảnh xung quanh. Nhóm chia theo set nên không ai có ở cả train và test. |
| So với các bài báo thì sao? | Ngang các phương pháp 2020–2021. Thấp hơn phương pháp mới nhất 4–6 điểm phần trăm về accuracy và 6–10 điểm về F1. Bảng: [Nhận xét kết quả](Nhan_xet_ket_qua.md#so-với-các-bài-báo-trên-pie). |
| Mô hình nào tốt nhất? | Trên test: chỉ box thì RF (AUC 0,930), có tốc độ thì LR (0,931). Chênh lệch chưa đủ rõ để xếp hạng. |
| Vì sao học sâu không thắng? | Có thể do ít người, chuỗi ngắn, và đặc trưng "thay đổi so với frame đầu" đã chứa thông tin chuyển động. Đây là giả thuyết. |
| Vì sao chọn ba mô hình này để so sánh? | Ba mức phức tạp tăng dần: LR là mốc tuyến tính, RF học được quan hệ phi tuyến, GRU đọc được thứ tự các frame. So sánh để biết bài toán có cần học sâu không. |
| Vì sao web dùng GRU mà không dùng RF? | Video tải lên không có tốc độ xe nên phải dùng bản chỉ có box. Trên validation, RF chỉ hơn GRU 0,006 AUC và khoảng 95% chứa 0, chưa đủ để nói RF tốt hơn. Nhóm giữ GRU theo kế hoạch ban đầu vì nó xử lý trực tiếp chuỗi theo thời gian và học tiếp được từ trọng số cũ khi có thêm video. Nếu chỉ xét điểm trên PIE, RF cũng hợp lý không kém. Xem báo cáo mục 3.6. |
| Test cho thấy RF cao hơn, sao không đổi sang RF? | Đổi mô hình sau khi xem test là dùng tập test để chọn, điểm test sẽ không còn khách quan. |
| Vì sao test cao hơn validation? | Có vẻ tập test dễ hơn. Không phải mô hình tốt lên, vì không chỉnh gì theo test. |
| Nhóm có nhìn tập test trước không? | Có một lần ở giai đoạn chạy thử, khi chưa tinh chỉnh. Sau đó mọi cấu hình và ngưỡng chọn trên validation, test chạy lại một lần rồi chốt. |
| Có dùng tốc độ xe không? | GRU trên web thì không. Trên PIE test, thêm tốc độ làm accuracy của LR tăng từ 83,2% lên 88,5%, GRU từ 86,8% lên 88,4%. |

## Dùng thực tế và ở Việt Nam

| Câu hỏi | Trả lời ngắn |
|---|---|
| Dùng được ở Việt Nam không? | Mới ở mức thử nghiệm. Trên 22 video nhóm tự gán nhãn, cảnh báo đủ 48/48 người qua đường, còn báo thừa 12/31 người không qua. Trên 6 video giữ riêng: cảnh báo được 21/25 người qua đường, báo thừa 14/28 người không qua. |
| Vì sao video mới chỉ đúng 66% mà video cũ đúng 85%? | Một số ngưỡng được chọn trên chính video cũ nên số cũ có thể lạc quan. Video mới lại có 4 trong 6 video quay từ xe máy, khác góc quay của PIE. Nhóm giữ riêng 6 video này, không huấn luyện, để biết hệ thống làm được bao nhiêu khi gặp video lạ. |
| Tải một video lên thì biết đúng bao nhiêu %? | Không biết được nếu chưa có người xem và ghi ai thực sự qua đường. Xác suất trên web là khả năng người đó băng qua, không phải độ chính xác. |
| Có xử lý người đi xe máy không? | Hệ thống nhận ra và bỏ qua họ, không cảnh báo. Trên 15 video, bỏ đúng 264/304 ID đi xe, không bỏ nhầm ai đang qua đường. |
| Chỗ đông người thì sao? | Chưa đo riêng với luật hiện tại. Với luật cũ, cảnh đông đúng 21/31 (68%), cảnh vắng 18/26 (69%), nhưng mẫu chỉ có 3 video đông. |
| Trời mưa hoặc ảnh mờ thì sao? | Kém đi vì YOLO không thấy người. Với ảnh giả lập, tỷ lệ tìm thấy người ở gần giảm từ 87% xuống 86% khi mờ nhẹ, 54% khi mưa to. |
| Sao không huấn luyện thêm bằng dữ liệu khác? | Đã thử. Thêm JAAD chưa thấy tốt hơn rõ. Thêm video Việt Nam bớt báo nhầm nhiều nhưng mới có 47 người, nên web giữ mô hình học trên PIE. |

## Điểm yếu và giới hạn

| Câu hỏi | Trả lời ngắn |
|---|---|
| Mô hình sai nhiều nhất khi nào? | Trên validation: xe gần dừng thì báo nhầm 67%, xe đang chạy thì bỏ sót 49%. Mô hình dựa nhiều vào chuyển động của xe. |
| Mức rủi ro có chính xác không? | Không kiểm chứng được, vì không có nhãn va chạm thật. Đó là luật do nhóm đặt từ xác suất, TTC, vị trí và khoảng cách. |
| TTC sai khi nào? | Khi người bị che, box bị cắt ở mép ảnh, người đổi tư thế, hoặc tốc độ thay đổi. |
| Không có tốc độ thì sao biết xe đang dừng? | Chọn các điểm trên nhà, cây, vạch kẻ rồi xem 0,1 giây sau chúng dịch bao nhiêu (optical flow). Nền đứng yên là xe dừng, đúng 91,6% trên clip test của JAAD. |
| Đo khoảng cách bằng gì khi chỉ có camera? | Coi người cao 1,65 m, chiều cao box cho biết một mét dài bao nhiêu trên ảnh. Độ lệch sang bên khá tin được, phần phía trước chỉ gần đúng vì mỗi camera có tiêu cự khác nhau. |
| Kết quả trên web có bằng số trong bảng không? | Không, thấp hơn. Trên JAAD, AUC của GRU chỉ khoảng 0,68 dù dùng box người gán, vì cảnh quay khác PIE. |
| Box của YOLO làm kết quả kém đi bao nhiêu? | Ít: 95% số chuỗi cho cùng kết luận. Vấn đề lớn hơn là 22% số chuỗi không có dự đoán, vì YOLO không thấy người đủ lâu. |
| Có thêm thời gian thì làm gì? | Thêm dữ liệu Việt Nam, thêm đặc trưng tư thế và hướng nhìn, thử thêm mô hình như LSTM. |
