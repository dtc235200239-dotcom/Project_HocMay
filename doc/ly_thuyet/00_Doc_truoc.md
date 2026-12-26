# Tài liệu ôn lý thuyết

Đọc theo thứ tự. Mỗi file có ví dụ, phần áp dụng vào dự án, câu hỏi giảng viên có thể hỏi và câu tự kiểm tra kèm đáp án.

| File | Nội dung |
|---|---|
| [01_GRU.md](01_GRU.md) | RNN, GRU, cách huấn luyện |
| [02_Danh_gia_mo_hinh.md](02_Danh_gia_mo_hinh.md) | Chia tập, precision, recall, F1, AUC |
| [03_Logistic_Regression.md](03_Logistic_Regression.md) | Sigmoid, BCE, L2, chuẩn hóa |
| [04_Random_Forest.md](04_Random_Forest.md) | Cây quyết định, Gini, bagging |
| [05_TTC_va_rui_ro.md](05_TTC_va_rui_ro.md) | Công thức TTC, luật rủi ro |
| [06_YOLO_ByteTrack.md](06_YOLO_ByteTrack.md) | Phát hiện và theo dõi người |
| [07_Chong_overfitting.md](07_Chong_overfitting.md) | Các cách chống overfitting theo giáo trình, kết quả thử trên GRU |

Câu hỏi soạn theo giáo trình của giảng viên: [Cau_hoi_theo_giao_trinh.md](../Cau_hoi_theo_giao_trinh.md).

## Ba điều cần nhớ nhất về dự án

1. **Bài toán:** từ 16 box liên tiếp (khoảng 0,5 giây), dự đoán người đi bộ có băng qua sau 1–2 giây nữa hay không.
2. **Kết quả:** không có mô hình nào thắng tuyệt đối. Trên test, chỉ dùng box thì Random Forest tốt nhất (AUC 0,930); có thêm tốc độ xe thì Logistic Regression cao nhất (0,931), GRU sát sau (0,925).
3. **Phát hiện đáng nói nhất:** mô hình dựa nhiều vào chuyển động của *chính chiếc xe*. Khi xe chậm hoặc dừng, nó hay đoán "sẽ băng qua". Chi tiết ở phần cuối của [02_Danh_gia_mo_hinh.md](02_Danh_gia_mo_hinh.md).

Số liệu trong các bài là trên **validation**, trừ bảng test ở mục 8 của [02_Danh_gia_mo_hinh.md](02_Danh_gia_mo_hinh.md). Khi nói về kết quả cuối, dùng bảng test.
