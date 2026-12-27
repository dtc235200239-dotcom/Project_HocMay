# Lộ trình học của Hải

Tài liệu của Hải: [Công việc](1_Cong_viec.md) · [Lộ trình học](2_Lo_trinh_hoc.md) · [Tóm tắt](3_Tom_tat.md) · [Câu hỏi giảng viên](4_Cau_hoi_giang_vien.md) · [Mục lục chung](../README.md)

Khoảng 1,5–2 giờ. Làm phần [Chuẩn bị](../nhom/Lo_trinh_chung.md#chuẩn-bị) trước, rồi theo thứ tự dưới đây. Lệnh chạy trong thư mục `project`, sau khi bật `.venv`.

## Các bước

- **Đọc:** [GRU](ly_thuyet/01_GRU.md), [Nhận xét kết quả](../nhom/Nhan_xet_ket_qua.md), [Chống overfitting](ly_thuyet/07_Chong_overfitting.md)
- **Chạy:** `python src/bootstrap.py`
- **Xem code:** `CrossingGRU` và `train()` trong `train_gru.py`; `best_threshold()` trong `evaluate.py`; `predict.py`

## Tự trả lời

- Hai cổng của GRU làm gì? Vì sao nhớ xa tốt hơn RNN?
- Vì sao accuracy chưa đủ? Ngưỡng 0,573 lấy từ đâu?
- AUC của GRU trên PIE và JAAD khác nhau thế nào? Điều đó nói gì về mô hình?
- Vì sao không nói "RF tốt hơn GRU" dù AUC test cao hơn?
- Phần của ba bạn còn lại hoạt động thế nào?

Trả lời xong thì đối chiếu với [Câu hỏi giảng viên](4_Cau_hoi_giang_vien.md), rồi [tự kiểm tra lần cuối](../nhom/Lo_trinh_chung.md#tự-kiểm-tra-lần-cuối).
