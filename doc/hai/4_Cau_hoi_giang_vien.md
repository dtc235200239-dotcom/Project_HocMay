# Câu hỏi giảng viên có thể hỏi Hải

Tài liệu của Hải: [Công việc](1_Cong_viec.md) · [Lộ trình học](2_Lo_trinh_hoc.md) · [Tóm tắt](3_Tom_tat.md) · [Câu hỏi giảng viên](4_Cau_hoi_giang_vien.md) · [Mục lục chung](../README.md)

Đây là dự đoán, không phải đề thật. Che cột trả lời, tự nói rồi mới xem. Câu mà ai cũng phải trả lời được nằm ở [Câu hỏi chung](../nhom/Cau_hoi_chung.md). Cuối mỗi bài lý thuyết cũng có câu hỏi.

## Nên tập kỹ nhất

**Em chống overfitting bằng cách nào? Ngoài dừng sớm còn cách nào khác?**

> Giáo trình nêu ba hướng: đơn giản hóa mô hình, thêm dữ liệu và điều chuẩn. Nhóm em đã thử cả ba trên GRU, cùng với dropout và lựa chọn đặc trưng. Khi cố ý không dừng sớm, L2 mạnh, L1 mạnh và mô hình nhỏ giữ được AUC validation tốt hơn hẳn bản không dùng gì. Tuy vậy chưa cách nào vượt bản có dừng sớm, nên nhóm giữ dừng sớm, kèm L2 và dropout.

**Làm sao em biết mô hình bị overfitting? (trang 32, 34)**

> Em so điểm trên train với validation. GRU đang dùng, nếu học đủ 20 epoch, thì AUC train lên 0,984 còn validation giảm từ 0,866 xuống 0,800. Vì vậy nhóm giữ bản ở epoch tốt nhất. Random Forest còn rõ hơn: mỗi lá 1 mẫu thì AUC train bằng 1 mà validation chỉ 0,838.

**GRU không có trong giáo trình, vì sao em dùng? (trang 230–231)**

> Dữ liệu của em là chuỗi 16 frame có thứ tự. Nếu trải thành một vector thì mất thông tin thứ tự. GRU đọc lần lượt từng frame. So với RNN thường, GRU có cổng cập nhật nên giảm được vanishing gradient, hiện tượng giáo trình nói ở mục 13.8. Kết quả thật là GRU chưa hơn Random Forest, và em ghi đúng như vậy.

## Về phần của mình

| Câu hỏi | Trả lời |
|---|---|
| Vì sao dùng GRU mà không dùng RNN thường? | RNN dễ mất tín hiệu học khi truyền ngược qua nhiều bước. Cổng của GRU cho trí nhớ đi qua gần như nguyên vẹn khi cần. |
| ± nghĩa là gì? | Độ lệch chuẩn của 3 lần huấn luyện khác seed, không phải sai số do ít người. Sai số do ít người xem bằng bootstrap. |
| Vì sao học sâu không thắng? | Có thể do ít người, chuỗi ngắn, và đặc trưng "thay đổi so với frame đầu" đã chứa thông tin chuyển động. Đây là giả thuyết. |
| Vì sao web dùng GRU mà không dùng RF? | Video tải lên không có tốc độ xe nên phải dùng bản chỉ có box. Trên validation, RF chỉ hơn GRU 0,006 AUC và khoảng 95% chứa 0, chưa đủ để nói RF tốt hơn. Nhóm giữ GRU theo kế hoạch ban đầu vì nó xử lý trực tiếp chuỗi theo thời gian và học tiếp được từ trọng số cũ khi có thêm video. Nếu chỉ xét điểm trên PIE, RF cũng hợp lý không kém. Xem báo cáo mục 3.8. |
| Vì sao video mới chỉ đúng 66% mà video cũ đúng 85%? | Một số ngưỡng được chọn trên chính video cũ nên số cũ có thể lạc quan. Video mới lại có 4 trong 6 video quay từ xe máy, khác góc quay của PIE. Nhóm giữ riêng 6 video này, không huấn luyện, để biết hệ thống làm được bao nhiêu khi gặp video lạ. |
| Sao không huấn luyện thêm bằng dữ liệu khác? | Đã thử. Thêm JAAD chưa thấy tốt hơn rõ. Thêm video Việt Nam bớt báo nhầm nhiều nhưng mới có 47 người, nên web giữ mô hình học trên PIE. |
| Kết quả trên web có bằng số trong bảng không? | Không, thấp hơn. Trên JAAD, AUC của GRU chỉ khoảng 0,68 dù dùng box người gán, vì cảnh quay khác PIE. |

## Theo giáo trình

Số trang trong ngoặc là trang của *Giáo trình Học máy* (TS. Trần Quang Quý chủ biên, NXB Đại học Thái Nguyên, 2026).

| Câu hỏi | Trả lời |
|---|---|
| Vì sao mô hình kém đi ở Việt Nam và JAAD? (trang 31) | Dữ liệu huấn luyện không đại diện: PIE chỉ quay ở Toronto. Trên JAAD, AUC của GRU còn 0,672. Đây là khác biệt dữ liệu, không chỉ là overfitting, nên L2 hay dừng sớm không đủ để sửa. |
| Tham số khác siêu tham số thế nào? (trang 28, 32) | Tham số do mô hình tự học, ví dụ trọng số GRU. Siêu tham số đặt trước khi học, ví dụ số nút ẩn, tốc độ học, λ. Nhóm chọn siêu tham số trên validation. |
| Em dùng loại Gradient Descent nào? (trang 72) | Mini-batch, mỗi lần 64 chuỗi, nằm trong khoảng 16–256 mà giáo trình nêu. Thuật toán cập nhật là Adam, tự điều chỉnh bước cho từng tham số. |
| Tốc độ học quá lớn hoặc quá nhỏ thì sao? (trang 33) | Quá lớn: dao động, có thể không hội tụ. Quá nhỏ: học rất chậm. Nhóm thử 0,0005 và 0,002, chọn 0,002 theo validation. |
| Vanishing gradient là gì? (trang 230–231) | Gradient là tích của nhiều đạo hàm. Mỗi bước nhân 0,5 thì qua 10 bước chỉ còn khoảng 0,001; qua 16 frame còn khoảng 0,000015. |
| GRU giảm vanishing gradient thế nào? | `h_t = (1 − z)·n + z·h_(t-1)`. Khi z gần 1, trí nhớ và gradient đi gần như thẳng qua. Giảm chứ không xóa hẳn. |
| Tính số tham số GRU của em | Ba nhóm trọng số (hai cổng và trí nhớ đề xuất), mỗi nhóm 128 × (8 + 128) + 2 × 128 = 17.664, tổng 52.992. Lớp cuối 128 + 1 = 129. Tất cả **53.121**. |
| Em có dùng Batch Normalization, gradient clipping không? (trang 235) | Không. Hai cách đó chủ yếu để gradient ổn định, không phải cách chính chống overfitting. Mạng của nhóm có 1 tầng, chuỗi 16 bước, và nhóm chưa gặp dấu hiệu huấn luyện mất ổn định. |
| Vì sao dùng tanh và sigmoid mà không dùng ReLU? (trang 234) | Cổng cần giá trị từ 0 đến 1 nên dùng sigmoid. Trí nhớ được cập nhật lặp lại nhiều lần nên cần bị chặn, tanh giữ trong khoảng −1 đến 1. Đây là công thức chuẩn của GRU. |
| ROC và AUC | Xác suất mô hình cho một ca băng qua điểm cao hơn một ca không băng qua, chọn ngẫu nhiên mỗi loại một ca. Bằng 0,5 là đoán bừa, bằng 1 là hoàn hảo. |
| Dropout | Khi huấn luyện, tắt ngẫu nhiên một phần số nút; khi dự đoán thì không tắt. |
| Dừng sớm | Giữ bản có điểm validation cao nhất, không lấy bản cuối cùng. |
