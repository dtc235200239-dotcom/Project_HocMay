# Tóm tắt phần của Hải

Tài liệu của Hải: [Công việc](1_Cong_viec.md) · [Lộ trình học](2_Lo_trinh_hoc.md) · [Tóm tắt](3_Tom_tat.md) · [Câu hỏi giảng viên](4_Cau_hoi_giang_vien.md) · [Mục lục chung](../README.md)

**Bản nháp soạn sẵn:** đọc, sửa thành lời của mình, chỗ nào không hiểu thì báo Hải. Kết quả của LR, RF và GRU lấy từ tập test đã chốt (3.816 chuỗi, 636 người), trừ khi ghi "validation".

## Đầu vào

16 frame liên tiếp (khoảng 0,5 giây) của một người. Mỗi frame có 8 số: tâm x, tâm y, rộng, cao của box và mức thay đổi của bốn số đó so với frame đầu. Bản có tốc độ xe thêm số thứ 9.

## Cách làm

GRU đọc lần lượt 16 frame, mang theo một trí nhớ, rồi cho ra xác suất băng qua. Thử 24 cấu hình, mỗi cấu hình 3 seed, chọn theo AUC trên validation. Chống overfitting bằng dropout và dừng sớm. Ngưỡng 0,573 chọn trên validation.

## Kết quả

| Đầu vào | AUC | F1 |
|---|---|---|
| Box | 0,913 ± 0,007 | 0,773 ± 0,016 |
| Box + tốc độ xe | 0,925 ± 0,001 | 0,798 ± 0,018 |

GRU không vượt mô hình truyền thống, nhưng chênh lệch giữa ba mô hình chưa đủ rõ để xếp hạng.

*Thử bỏ dropout:* ở epoch tốt nhất AUC không đổi (0,866), nhưng nếu học đến epoch 20 thì còn 0,822, có dropout 0,5 thì 0,838. Dừng sớm là cách chống overfitting chính.

*Thử trên dữ liệu mới:* sang JAAD, AUC chỉ còn khoảng 0,68. Học thêm JAAD chưa tốt hơn rõ. Học thêm video Việt Nam thì báo nhầm giảm từ 28/29 xuống 9–11/29 người, nhưng mẫu còn nhỏ nên web vẫn dùng bản học trên PIE.

## Hạn chế

Mô hình dựa nhiều vào chuyển động của chính chiếc xe: trên validation, xe gần dừng thì báo nhầm 67%, xe đang chạy thì bỏ sót 49%.

Đọc thêm: [GRU](ly_thuyet/01_GRU.md), [Nhận xét kết quả](../nhom/Nhan_xet_ket_qua.md).
