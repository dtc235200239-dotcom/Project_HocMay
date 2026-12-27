# Lộ trình học của Thảo

Tài liệu của Thảo: [Công việc](1_Cong_viec.md) · [Lộ trình học](2_Lo_trinh_hoc.md) · [Tóm tắt](3_Tom_tat.md) · [Câu hỏi giảng viên](4_Cau_hoi_giang_vien.md) · [Mục lục chung](../README.md)

Khoảng 1,5–2 giờ. Làm phần [Chuẩn bị](../nhom/Lo_trinh_chung.md#chuẩn-bị) trước, rồi theo thứ tự dưới đây. Lệnh chạy trong thư mục `project`, sau khi bật `.venv`.

## Các bước

- **Đọc:** [Logistic Regression](ly_thuyet/03_Logistic_Regression.md), [Dữ liệu PIE](ly_thuyet/Du_lieu_PIE.md), [Kiểm tra web](6_Kiem_tra_web.md)
- **Chạy:** `python src/common.py`, `python src/data_charts.py`, `python src/train_lr.py`, `streamlit run app.py`
- **Xem code:** `make_sequences()`, `make_features()` trong `common.py`; `summarise()`, `show_result()` trong `app.py`
- **Thử:** chạy `train_lr.py`, so AUC của `box` (khoảng 0,827) và `box_speed` (khoảng 0,896), giải thích vì sao tốc độ xe giúp nhiều như vậy
- **Thử:** chạy notebook `ro_ri_du_lieu_colab` trên Colab, so điểm khi chia ngẫu nhiên và khi chia theo người

## Tự trả lời

- 8 đặc trưng của mỗi frame là gì? Vì sao cần cả phần thay đổi so với frame đầu?
- Vì sao chia dữ liệu theo set, không chia ngẫu nhiên?
- Nhìn `results/data_split.png`: luôn đoán "không băng qua" thì đúng khoảng bao nhiêu phần trăm? Vì sao như vậy chưa phải mô hình tốt?
- Nhìn `results/data_features.png`: vì sao người băng qua lại có box dịch ngang **ít** hơn?
- Sigmoid làm gì? Hệ số của tốc độ xe âm nghĩa là gì?
- Vì sao phải chuẩn hóa, và chỉ tính trung bình trên train?
- Rò rỉ dữ liệu là gì? Vì sao chia ngẫu nhiên theo chuỗi cho điểm cao giả?

Trả lời xong thì đối chiếu với [Câu hỏi giảng viên](4_Cau_hoi_giang_vien.md), rồi [tự kiểm tra lần cuối](../nhom/Lo_trinh_chung.md#tự-kiểm-tra-lần-cuối).
