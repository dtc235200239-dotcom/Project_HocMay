# Tóm tắt phần của Kiên

Tài liệu của Kiên: [Công việc](1_Cong_viec.md) · [Lộ trình học](2_Lo_trinh_hoc.md) · [Tóm tắt](3_Tom_tat.md) · [Câu hỏi giảng viên](4_Cau_hoi_giang_vien.md) · [Mục lục chung](../README.md)

**Bản nháp soạn sẵn:** đọc, sửa thành lời của mình, chỗ nào không hiểu thì báo Hải. Kết quả của LR, RF và GRU lấy từ tập test đã chốt (3.816 chuỗi, 636 người), trừ khi ghi "validation".

## Đầu vào

Random Forest nhận cùng dữ liệu với GRU, trải 16 frame thành 128 cột. Bộ lọc cảnh báo thừa nhận thêm chuyển động của cảnh nền.

## Cách làm

- *Random Forest:* thử 36 cấu hình trên validation. Tốt nhất với box: 300 cây, không giới hạn độ sâu, mỗi lá ít nhất 100 mẫu.
- *Bootstrap:* lấy lại mẫu 222 người của validation 2.000 lần để xem chênh lệch AUC có đáng tin không.
- *Bớt báo thừa:* `alert_filter.py` đo cảnh nền để biết xe dừng hay chạy, ước lượng khoảng cách, rồi hạ mức của người đứng yên hoặc ở ngoài đường xe đi.

## Kết quả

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

## Hạn chế

Bộ lọc giảm báo thừa nhưng tăng bỏ sót. Validation chỉ có 222 người nên chưa đủ để xếp hạng ba mô hình: hiệu AUC giữa RF và GRU là 0,006, khoảng 95% từ −0,013 đến 0,026.

Đọc thêm: [Random Forest](ly_thuyet/04_Random_Forest.md), [Nhận xét kết quả](../nhom/Nhan_xet_ket_qua.md#2-chênh-lệch-có-đáng-tin-không), [Phân tích ca sai](5_Phan_tich_ca_sai.md).
