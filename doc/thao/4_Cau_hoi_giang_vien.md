# Câu hỏi giảng viên có thể hỏi Thảo

Tài liệu của Thảo: [Công việc](1_Cong_viec.md) · [Lộ trình học](2_Lo_trinh_hoc.md) · [Tóm tắt](3_Tom_tat.md) · [Câu hỏi giảng viên](4_Cau_hoi_giang_vien.md) · [Mục lục chung](../README.md)

Đây là dự đoán, không phải đề thật. Che cột trả lời, tự nói rồi mới xem. Câu mà ai cũng phải trả lời được nằm ở [Câu hỏi chung](../nhom/Cau_hoi_chung.md). Cuối mỗi bài lý thuyết cũng có câu hỏi.

## Về phần của mình

| Câu hỏi | Trả lời |
|---|---|
| Rò rỉ dữ liệu là gì? Em kiểm tra thế nào? | Là thông tin của tập đánh giá lọt vào lúc học. Em so hai cách chia trên cùng dữ liệu PIE: ngẫu nhiên theo chuỗi và theo người, dùng notebook `ro_ri_du_lieu_colab`. Số khi chạy thử trên máy Hải: Random Forest mỗi lá 1 mẫu có accuracy 0,931 khi chia ngẫu nhiên, 0,880 khi chia theo người. Chạy xong trên Colab thì dùng số của mình. |
| Mọi mô hình đều cao giả như vậy à? | Không. Mô hình càng dễ học thuộc thì càng cao giả nhiều. Random Forest mỗi lá 100 mẫu có accuracy chỉ chênh 0,838 và 0,834, Logistic Regression 0,757 và 0,753. Vì vậy đừng nói mô hình của nhóm sẽ tăng nhiều nếu chia ngẫu nhiên. |
| Vì sao accuracy chưa đủ? | Trên test, luôn đoán "không băng qua" đã đúng 71,9% mà không tìm được ai. Vì vậy phải xem thêm precision, recall, F1 và AUC. |
| Nếu không cân bằng lớp thì sao? | Trên validation, Logistic Regression chỉ dùng box: recall giảm từ 0,785 xuống 0,419, F1 từ 0,554 xuống 0,504. Mô hình bỏ sót nhiều người băng qua hơn. |
| Hệ số tốc độ xe âm có nghĩa là xe chậm khiến người ta băng qua? | Không. Đó là tương quan. Có thể tài xế thấy người nên giảm tốc trước. |
| Vì sao mô hình đơn giản nhất lại có AUC cao nhất khi có tốc độ xe? | Có thể vì liên hệ giữa tốc độ và nhãn mạnh và gần tuyến tính. Đây là giả thuyết, và chênh lệch với GRU (0,931 so với 0,925) chưa đủ để kết luận. |
| Vì sao chia theo set? | Mỗi người có khoảng 6 chuỗi gần giống nhau. Chia ngẫu nhiên thì một người nằm ở cả train và test, điểm cao giả. |
| Dữ liệu lệch lớp xử lý ra sao? | Chuỗi "băng qua" chiếm 25% train, 20% validation, 28% test. Nhóm tăng trọng số lớp ít khoảng 3 lần và báo cáo F1, AUC thay vì chỉ accuracy. |
| Vì sao chuỗi kết thúc trước lúc băng qua 1–2 giây? | Để là *dự đoán trước*, không phải nhận ra người đang băng qua. |

## Theo giáo trình

Số trang trong ngoặc là trang của *Giáo trình Học máy* (TS. Trần Quang Quý chủ biên, NXB Đại học Thái Nguyên, 2026).

| Câu hỏi | Trả lời |
|---|---|
| Em tạo đặc trưng thế nào? | Mỗi frame có 4 số của box (tâm x, tâm y, rộng, cao) và 4 số thay đổi so với frame đầu. 16 frame × 8 số = 128 số. |
| Logistic Regression và Random Forest nhận chuỗi kiểu gì? (trang 45) | Trải 16 frame thành một vector 128 số. Mô hình không biết số nào thuộc frame trước. Bù lại, 4 số "thay đổi" đã chứa sẵn thông tin chuyển động. |
| Em chuẩn hóa bằng cách nào? Vì sao chỉ tính trên train? (trang 55) | Trừ trung bình, chia độ lệch chuẩn. Tính trên cả validation hay test thì thông tin của chúng lọt vào lúc huấn luyện, gọi là rò rỉ dữ liệu. |
| Các đặc trưng của em có đa cộng tuyến không? (trang 85–86) | Có. Mức thay đổi tính trực tiếp từ vị trí: `d_cx = cx − cx của frame đầu`. Vì vậy Logistic Regression cần L2: nghiệm Ridge cộng thêm λI nên ma trận luôn nghịch đảo được và hệ số ổn định hơn. |
| Hàm mất mát từ đâu ra? (trang 157–158) | Từ ước lượng hợp lý cực đại: nhân xác suất đúng của mọi mẫu, lấy log rồi đổi dấu, được cross-entropy (BCE). |
| Gradient của nó? (trang 159) | (a − y)·x, với a là xác suất dự đoán. Đoán càng sai thì bước sửa càng lớn. Nhóm có cân bằng lớp nên nhân thêm trọng số của lớp. |
| Có tên "hồi quy" sao lại dùng để phân loại? (trang 162) | Mô hình tính xác suất, sau đó so với một ngưỡng để ra nhãn. |
| λ và C liên quan thế nào? (trang 86, 169) | Ngược chiều: C nhỏ là λ lớn, tức điều chuẩn mạnh. Chỉ dùng box thì chọn C = 0,003; có tốc độ xe thì C = 1. |
| Điểm yếu của Logistic Regression? (trang 163) | Biên phân chia là siêu phẳng, nên không tự học được quan hệ phi tuyến hay kết hợp nhiều điều kiện. |
