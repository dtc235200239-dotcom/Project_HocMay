# Tóm tắt phần của Hiếu

Tài liệu của Hiếu: [Công việc](1_Cong_viec.md) · [Lộ trình học](2_Lo_trinh_hoc.md) · [Tóm tắt](3_Tom_tat.md) · [Câu hỏi giảng viên](4_Cau_hoi_giang_vien.md) · [Mục lục chung](../README.md)

**Bản nháp soạn sẵn:** đọc, sửa thành lời của mình, chỗ nào không hiểu thì báo Hải. Kết quả của LR, RF và GRU lấy từ tập test đã chốt (3.816 chuỗi, 636 người), trừ khi ghi "validation".

## Đầu vào

Video từ camera hành trình. Đầu ra là video đã vẽ khung và file JSON gồm frame, ID, box, xác suất, TTC, khoảng cách và mức rủi ro.

## Cách làm

- *Thí nghiệm đầu vào của GRU:* huấn luyện hai bản, chỉ box (8 số mỗi frame) và box + tốc độ xe (9 số), so trên cùng tập. Bản có tốc độ được tinh chỉnh riêng, ngưỡng chọn theo F1 trên validation.
- *Tìm và theo dõi người:* YOLO11s và ByteTrack có sẵn, không huấn luyện lại.
- *Làm sạch track:* bỏ track độ tin cậy dưới 0,4, nội suy chỗ mất dấu dưới 1/3 giây, mất lâu hơn thì tách đoạn.
- *Người đi xe máy:* `rider.py` tìm xe máy dưới người rồi bỏ qua họ, chỉ vẽ khung xám.
- *Dự đoán:* lấy 16 thời điểm cách nhau 1/30 giây dù video có fps khác, đưa vào GRU rồi vào luật rủi ro. Lấy trung bình xác suất trong 1/3 giây để bớt nhấp nháy.
- *TTC:* chiều cao box chia cho tốc độ tăng chiều cao, khớp đường thẳng qua 16 frame cho đỡ nhiễu.
- *Rủi ro:* người đáng chú ý là người sắp băng qua hoặc đang ở giữa ảnh; người ở sát mép ảnh phải đang đi vào giữa. TTC ≤ 3 giây là CAO. Đủ gần kèm dịch ngang, hoặc TTC ≤ 6 giây, là TRUNG BÌNH. Còn lại là THẤP.

## Kết quả

Thêm tốc độ xe, AUC của GRU trên test tăng từ 0,913 lên 0,925. So box YOLO với nhãn JAAD trên 35 clip chọn đều:

| Chỉ số | Kết quả |
|---|---|
| Box tìm thấy, người có nhãn băng qua | 81% |
| Box tìm thấy, mọi người | 63% |
| Đổi ID | 0,7 lần mỗi người |
| Box YOLO và box người gán cho cùng kết luận | 95% số chuỗi |

## Hạn chế

Người bị che chỉ tìm thấy 25%, người thấp dưới 60 px chỉ 27%. Có 22% số chuỗi không dự đoán được vì YOLO không thấy người đủ lâu. Hai người đứng sát nhau có thể bị đổi ID. Không có nhãn va chạm nên không tính được độ chính xác của mức rủi ro. Các ngưỡng do nhóm đặt. TTC sai khi box bị cắt, bị che hoặc người đổi tư thế.

Đọc thêm: [YOLO và ByteTrack](ly_thuyet/06_YOLO_ByteTrack.md), [TTC và rủi ro](ly_thuyet/05_TTC_va_rui_ro.md).
