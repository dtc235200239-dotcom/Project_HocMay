# Tóm tắt một trang của từng phần

**Bản nháp soạn sẵn:** mỗi người đọc phần mình, sửa thành lời của mình, và báo Hải chỗ nào không hiểu. Kết quả của LR, RF và GRU lấy từ tập test đã chốt (3.816 chuỗi, 636 người), trừ khi ghi "validation".

## Hải: GRU và khả năng tổng quát hóa

**Đầu vào.** 16 frame liên tiếp (khoảng 0,5 giây) của một người. Mỗi frame có 8 số: tâm x, tâm y, rộng, cao của box và mức thay đổi của bốn số đó so với frame đầu. Bản có tốc độ xe thêm số thứ 9.

**Cách làm.** GRU đọc lần lượt 16 frame, mang theo một trí nhớ, rồi cho ra xác suất băng qua. Thử 24 cấu hình, mỗi cấu hình 3 seed, chọn theo AUC trên validation. Chống overfitting bằng dropout và dừng sớm. Ngưỡng 0,573 chọn trên validation.

**Kết quả.**

| Đầu vào | AUC | F1 |
|---|---|---|
| Box | 0,913 ± 0,007 | 0,773 ± 0,016 |
| Box + tốc độ xe | 0,925 ± 0,001 | 0,798 ± 0,018 |

GRU không vượt mô hình truyền thống, nhưng chênh lệch giữa ba mô hình chưa đủ rõ để xếp hạng.

*Thử bỏ dropout:* ở epoch tốt nhất AUC không đổi (0,866), nhưng nếu học đến epoch 20 thì còn 0,822, có dropout 0,5 thì 0,838. Dừng sớm là cách chống overfitting chính.

*Thử trên dữ liệu mới:* sang JAAD, AUC chỉ còn khoảng 0,68. Học thêm JAAD chưa tốt hơn rõ. Học thêm video Việt Nam thì báo nhầm giảm từ 28/29 xuống 9–11/29 người, nhưng mẫu còn nhỏ nên web vẫn dùng bản học trên PIE.

**Hạn chế.** Mô hình dựa nhiều vào chuyển động của chính chiếc xe: trên validation, xe gần dừng thì báo nhầm 67%, xe đang chạy thì bỏ sót 49%.

**Ba câu hỏi**

1. *Vì sao dùng GRU mà không dùng RNN thường?* RNN dễ mất tín hiệu học khi truyền ngược qua nhiều bước. Cổng của GRU cho trí nhớ đi qua gần như nguyên vẹn khi cần.
2. *Vì sao GRU không thắng?* Có thể do ít người (795 người để train), chuỗi ngắn, và đặc trưng "thay đổi so với frame đầu" đã cho mô hình khác biết chuyển động. Đây là giả thuyết.
3. *± nghĩa là gì?* Độ lệch chuẩn của 3 lần huấn luyện khác seed, không phải sai số do ít người. Sai số do ít người xem bằng bootstrap.

Đọc thêm: [GRU](ly_thuyet/01_GRU.md), [Nhận xét kết quả](Nhan_xet_ket_qua.md).

## Hiếu: đầu vào của GRU và YOLO

**Đầu vào.** Video từ camera hành trình. Đầu ra là video đã vẽ khung và file JSON gồm frame, ID, box, xác suất, TTC, khoảng cách và mức rủi ro.

**Cách làm.**
- *Thí nghiệm đầu vào của GRU:* huấn luyện hai bản, chỉ box (8 số mỗi frame) và box + tốc độ xe (9 số), so trên cùng tập.
- *Tìm và theo dõi người:* YOLO11s và ByteTrack có sẵn, không huấn luyện lại.
- *Làm sạch track:* bỏ track độ tin cậy dưới 0,4, nội suy chỗ mất dấu dưới 1/3 giây, mất lâu hơn thì tách đoạn.
- *Người đi xe máy:* `rider.py` tìm xe máy dưới người rồi bỏ qua họ, chỉ vẽ khung xám.
- *Dự đoán:* lấy 16 thời điểm cách nhau 1/30 giây dù video có fps khác, đưa vào GRU rồi vào luật rủi ro. Lấy trung bình xác suất trong 1/3 giây để bớt nhấp nháy.

**Kết quả.** Thêm tốc độ xe, AUC của GRU trên test tăng từ 0,913 lên 0,925. So box YOLO với nhãn JAAD trên 35 clip chọn đều:

| Chỉ số | Kết quả |
|---|---|
| Box tìm thấy, người có nhãn băng qua | 81% |
| Box tìm thấy, mọi người | 63% |
| Đổi ID | 0,7 lần mỗi người |
| Box YOLO và box người gán cho cùng kết luận | 95% số chuỗi |

**Hạn chế.** Người bị che chỉ tìm thấy 25%, người thấp dưới 60 px chỉ 27%. Có 22% số chuỗi không dự đoán được vì YOLO không thấy người đủ lâu. Hai người đứng sát nhau có thể bị đổi ID.

**Ba câu hỏi**

1. *IoU là gì, dùng ở đâu?* Diện tích giao chia diện tích hợp của hai box. ByteTrack dùng để ghép box với track; nhóm dùng để so YOLO với nhãn và phát hiện box nhảy.
2. *Vì sao ByteTrack giữ box có độ tin cậy thấp?* Người bị che một phần thường có độ tin cậy thấp. Giữ lại để nối tiếp track cũ, không dùng để tạo ID mới.
3. *Box YOLO có làm dự đoán sai đi nhiều không?* Không nhiều: xác suất lệch trung vị 0,022. Vấn đề lớn hơn là người mà YOLO không thấy.

Đọc thêm: [YOLO và ByteTrack](ly_thuyet/06_YOLO_ByteTrack.md).

## Kiên: Random Forest và điểm rủi ro

**Đầu vào.** Random Forest nhận cùng dữ liệu với GRU, trải 16 frame thành 128 cột. Luật rủi ro nhận xác suất của GRU, 16 box và chiều rộng ảnh.

**Cách làm.**
- *Random Forest:* thử 36 cấu hình trên validation. Tốt nhất với box: 300 cây, không giới hạn độ sâu, mỗi lá ít nhất 100 mẫu.
- *TTC:* chiều cao box chia cho tốc độ tăng chiều cao, khớp đường thẳng qua 16 frame cho đỡ nhiễu.
- *Rủi ro:* người đáng chú ý là người sắp băng qua hoặc đang ở giữa ảnh; người ở sát mép ảnh phải đang đi vào giữa. TTC ≤ 3 giây là CAO. Đủ gần kèm dịch ngang, hoặc TTC ≤ 6 giây, là TRUNG BÌNH. Còn lại là THẤP.
- *Bớt báo thừa:* `alert_filter.py` đo cảnh nền để biết xe dừng hay chạy, ước lượng khoảng cách, rồi hạ mức của người đứng yên hoặc ở ngoài đường xe đi.

**Kết quả.**

| Đầu vào | AUC | F1 |
|---|---|---|
| Box | **0,930 ± 0,000** (cao nhất khi chỉ có box) | 0,798 ± 0,002 |
| Box + tốc độ xe | 0,902 ± 0,000 | 0,792 ± 0,001 |

Đặc trưng quan trọng nhất là độ dịch ngang của tâm box, rồi đến thay đổi chiều cao.

| Bộ lọc cảnh báo thừa | Trước | Sau |
|---|---|---|
| JAAD test, báo thừa người không băng qua | 47% | 40% |
| JAAD test, bỏ sót người sắp băng qua | 41% | 47% |
| 22 video Việt Nam, mức cảnh báo đúng | 76% | khoảng 85% |
| 6 video Việt Nam giữ riêng, mức cảnh báo đúng | chưa đo | khoảng 66% |

**Hạn chế.** Không có nhãn va chạm nên không tính được độ chính xác của mức rủi ro. Các ngưỡng do nhóm đặt. TTC sai khi box bị cắt, bị che hoặc người đổi tư thế.

**Ba câu hỏi**

1. *Vì sao nhiều cây tốt hơn một cây?* Mỗi cây học trên mẫu khác nhau và xét đặc trưng khác nhau, nên lỗi ngẫu nhiên bù trừ khi lấy trung bình.
2. *Vì sao TTC không cần khoảng cách thật?* Chiều cao trên ảnh tỷ lệ nghịch với khoảng cách. Khi chia, tiêu cự và chiều cao thật triệt tiêu, chỉ còn khoảng cách chia tốc độ, tức là thời gian.
3. *Vì sao vẫn báo thừa 40%?* Có thể siết ngưỡng để giảm tiếp, nhưng khi thử, bỏ sót người đang ở giữa đường tăng từ 13% lên 33%. Bỏ sót nguy hiểm hơn báo thừa.

Đọc thêm: [Random Forest](ly_thuyet/04_Random_Forest.md), [TTC và rủi ro](ly_thuyet/05_TTC_va_rui_ro.md), [Phân tích ca sai](Phan_tich_loi_va_rui_ro.md).

## Thảo: dữ liệu và Logistic Regression

**Đầu vào.** Nhãn PIE: 1.842 người, chia theo set thành train, validation, test. Người băng qua chiếm 23–29% ở mỗi tập ([hình](../project/results/data_split.png)). Web nhận video tối đa 60 giây.

**Cách làm.**
- *Dữ liệu:* mỗi chuỗi 16 frame kết thúc trước điểm băng qua 1–2 giây, để là dự đoán trước.
- *Logistic Regression:* chuẩn hóa theo train, tăng trọng số lớp ít, chọn C trên validation (0,003 với box, 1 với box + tốc độ).
- *Web:* Streamlit gọi `pipeline.py`, hiện video đã vẽ khung, bảng từng người và biểu đồ xác suất. Báo lỗi khi file hỏng, video quá dài hoặc không có người.

**Kết quả.**

| Đầu vào | AUC | F1 |
|---|---|---|
| Box | 0,877 | 0,738 |
| Box + tốc độ xe | **0,931** (cao nhất bảng) | **0,806** |

Tốc độ xe là đặc trưng có hệ số lớn nhất và mang dấu âm: xe càng nhanh, điểm "băng qua" càng giảm.

**Hạn chế.** Mô hình tuyến tính nên không tự học được quy tắc kết hợp nhiều điều kiện. Video tải lên không có tốc độ xe nên web dùng bản chỉ có box. Web chỉ minh họa, không dùng để điều khiển xe.

**Ba câu hỏi**

1. *Vì sao chia theo set, không chia ngẫu nhiên?* Một người có khoảng 6 chuỗi gần giống nhau. Chia ngẫu nhiên thì người đó nằm ở cả train và test, điểm cao giả.
2. *Hệ số tốc độ xe âm có nghĩa là xe chậm khiến người ta băng qua?* Không. Đó là tương quan. Có thể tài xế thấy người nên giảm tốc trước.
3. *Vì sao mô hình đơn giản nhất lại có AUC cao nhất khi có tốc độ xe?* Có thể vì liên hệ giữa tốc độ và nhãn mạnh và gần tuyến tính. Đây là giả thuyết, và chênh lệch với GRU (0,931 so với 0,925) chưa đủ để kết luận.

Đọc thêm: [Logistic Regression](ly_thuyet/03_Logistic_Regression.md), [Dữ liệu PIE](Thao_24-12_Bao_cao_va_phac_thao_web.md), [Kiểm tra web](Kiem_tra_web_24-12.md).
