# Tóm tắt phần của Thảo

Tài liệu của Thảo: [Công việc](1_Cong_viec.md) · [Lộ trình học](2_Lo_trinh_hoc.md) · [Tóm tắt](3_Tom_tat.md) · [Câu hỏi giảng viên](4_Cau_hoi_giang_vien.md) · [Mục lục chung](../README.md)

**Bản nháp soạn sẵn:** đọc, sửa thành lời của mình, chỗ nào không hiểu thì báo Hải. Kết quả của LR, RF và GRU lấy từ tập test đã chốt (3.816 chuỗi, 636 người), trừ khi ghi "validation".

## Đầu vào

Nhãn PIE: 1.842 người, chia theo set thành train, validation, test. Người băng qua chiếm 23–29% ở mỗi tập ([hình](../../project/results/data_split.png)). Web nhận video tối đa 60 giây.

## Cách làm

- *Dữ liệu:* mỗi chuỗi 16 frame kết thúc trước điểm băng qua 1–2 giây, để là dự đoán trước.
- *Logistic Regression:* chuẩn hóa theo train, tăng trọng số lớp ít, chọn C trên validation (0,003 với box, 1 với box + tốc độ).
- *Web:* Streamlit gọi `pipeline.py`, hiện video đã vẽ khung, bảng từng người và biểu đồ xác suất. Báo lỗi khi file hỏng, video quá dài hoặc không có người.

## Kết quả

| Đầu vào | AUC | F1 |
|---|---|---|
| Box | 0,877 | 0,738 |
| Box + tốc độ xe | **0,931** (cao nhất bảng) | **0,806** |

Tốc độ xe là đặc trưng có hệ số lớn nhất và mang dấu âm: xe càng nhanh, điểm "băng qua" càng giảm.

## Hạn chế

Mô hình tuyến tính nên không tự học được quy tắc kết hợp nhiều điều kiện. Video tải lên không có tốc độ xe nên web dùng bản chỉ có box. Web chỉ minh họa, không dùng để điều khiển xe.

Đọc thêm: [Logistic Regression](ly_thuyet/03_Logistic_Regression.md), [Dữ liệu PIE](ly_thuyet/Du_lieu_PIE.md), [Kiểm tra web](6_Kiem_tra_web.md).
