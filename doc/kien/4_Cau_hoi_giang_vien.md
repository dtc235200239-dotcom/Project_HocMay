# Câu hỏi giảng viên có thể hỏi Kiên

Tài liệu của Kiên: [Công việc](1_Cong_viec.md) · [Lộ trình học](2_Lo_trinh_hoc.md) · [Tóm tắt](3_Tom_tat.md) · [Câu hỏi giảng viên](4_Cau_hoi_giang_vien.md) · [Mục lục chung](../README.md)

Đây là dự đoán, không phải đề thật. Che cột trả lời, tự nói rồi mới xem. Câu mà ai cũng phải trả lời được nằm ở [Câu hỏi chung](../nhom/Cau_hoi_chung.md). Cuối mỗi bài lý thuyết cũng có câu hỏi.

## Nên tập kỹ nhất

**Mô hình nào tốt nhất?**

> Trên test, chỉ dùng box thì Random Forest có AUC cao nhất, 0,930. Thêm tốc độ xe thì Logistic Regression cao nhất, 0,931. Nhưng khi kiểm tra bằng bootstrap trên validation, khoảng 95% của mọi chênh lệch giữa hai mô hình đều chứa 0, nên em chưa đủ cơ sở để xếp hạng.

## Về phần của mình

| Câu hỏi | Trả lời |
|---|---|
| Độ quan trọng tính bằng Gini và bằng hoán vị khác nhau ở đâu? | Gini tính từ các lần chia nhánh trên train. Hoán vị xáo trộn một đặc trưng trên validation rồi xem AUC giảm bao nhiêu, nên đo ảnh hưởng thật lên dữ liệu mới. |
| Vì sao bootstrap lấy mẫu theo người, không theo chuỗi? | Các chuỗi của một người gần giống nhau nên không độc lập. Lấy theo chuỗi thì khoảng tin cậy hẹp giả. |
| Khoảng tin cậy chứa 0 nghĩa là gì? | Đổi nhóm người thì chênh lệch có thể đổi dấu, nên chưa đủ cơ sở nói mô hình nào tốt hơn. |
| Vì sao vẫn báo thừa 40%? | Có thể siết ngưỡng để giảm tiếp, nhưng khi thử, bỏ sót người đang ở giữa đường tăng từ 13% lên 33%. Bỏ sót nguy hiểm hơn báo thừa. |
| Mô hình sai nhiều nhất khi nào? | Trên validation: xe gần dừng thì báo nhầm 67%, xe đang chạy thì bỏ sót 49%. Mô hình dựa nhiều vào chuyển động của xe. |
| Không có tốc độ thì sao biết xe đang dừng? | Chọn các điểm trên nhà, cây, vạch kẻ rồi xem 0,1 giây sau chúng dịch bao nhiêu (optical flow). Nền đứng yên là xe dừng, đúng 91,6% trên clip test của JAAD. |
| Đo khoảng cách bằng gì khi chỉ có camera? | Coi người cao 1,65 m, chiều cao box cho biết một mét dài bao nhiêu trên ảnh. Độ lệch sang bên khá tin được, phần phía trước chỉ gần đúng vì mỗi camera có tiêu cự khác nhau. |

## Theo giáo trình

Số trang trong ngoặc là trang của *Giáo trình Học máy* (TS. Trần Quang Quý chủ biên, NXB Đại học Thái Nguyên, 2026).

| Câu hỏi | Trả lời |
|---|---|
| Giải thích đánh đổi thiên lệch và phương sai bằng bài của em (trang 33–36) | Random Forest: lá 1 mẫu có phương sai cao (train 1,000, validation 0,838). Lá 200 mẫu bắt đầu thiên lệch cao (0,898 và 0,862). Lá 100 mẫu là điểm cân bằng (0,928 và 0,872). |
| 128 đặc trưng có nhiều quá không? (trang 46) | Các đặc trưng trùng thông tin nhiều. Nhóm đo độ quan trọng: 4 loại đặc trưng (dịch ngang, thay đổi chiều cao, tâm x, tâm y) gần như quyết định, 4 loại còn lại ảnh hưởng gần 0. |
| Tính Gini và Entropy của tập train (trang 135–138) | Có 25% băng qua, 75% không. Gini = 1 − (0,25² + 0,75²) = **0,375**. Entropy = −(0,25·log₂0,25 + 0,75·log₂0,75) ≈ **0,811**. Sau khi cân bằng lớp thì hai lớp nặng bằng nhau: Gini 0,5, Entropy 1. |
| Em dùng Gini hay Entropy? | Gini, mặc định của scikit-learn, theo kiểu CART. Nhóm chưa thử Entropy. |
| Cây quyết định chống overfitting thế nào? (trang 141–142) | Có hai cách: đặt điều kiện dừng khi xây cây, hoặc xây xong rồi cắt tỉa. Nhóm dùng điều kiện dừng: mỗi lá ít nhất 100 mẫu (chỉ box), hoặc độ sâu tối đa 6 (có tốc độ xe). |
| Vì sao nhiều cây tốt hơn một cây? (trang 251) | Mỗi cây học trên một mẫu bootstrap và mỗi nút chỉ xét một phần đặc trưng, nên các cây sai khác nhau. Lấy trung bình thì phương sai giảm. |
| Random Forest gộp kết quả thế nào? | Giáo trình trình bày bỏ phiếu đa số. Thư viện scikit-learn lấy trung bình xác suất của các cây, nên nhóm có xác suất để tính AUC. |
| Bootstrap trong Random Forest và bootstrap khi so mô hình có giống nhau không? | Cùng ý tưởng lấy mẫu có hoàn lại, khác mục đích. Trong rừng cây: tạo dữ liệu khác nhau cho từng cây. Khi so mô hình: ước lượng khoảng dao động của hiệu AUC, lấy mẫu theo 222 người. |
