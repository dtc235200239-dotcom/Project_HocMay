# Câu hỏi giảng viên có thể hỏi, theo giáo trình

Soạn theo *Giáo trình Học máy* (TS. Trần Quang Quý chủ biên, NXB Đại học Thái Nguyên, 2026). Số trang trong ngoặc là trang của giáo trình, nên mở ra đọc kèm. Đây là dự đoán, không phải đề thật.

Cách học: che cột trả lời, tự nói, rồi mới xem. Câu về cách làm và kết quả chung ở [Câu hỏi vấn đáp](Cau_hoi_van_dap.md).

## Năm câu nên tập kỹ nhất

**1. Em chống overfitting bằng cách nào? Ngoài dừng sớm còn cách nào khác?**

> Giáo trình nêu ba hướng: đơn giản hóa mô hình, thêm dữ liệu và điều chuẩn. Nhóm em đã thử cả ba trên GRU, cùng với dropout và lựa chọn đặc trưng. Khi cố ý không dừng sớm, L2 mạnh, L1 mạnh và mô hình nhỏ giữ được AUC validation tốt hơn hẳn bản không dùng gì. Tuy vậy chưa cách nào vượt bản có dừng sớm, nên nhóm giữ dừng sớm, kèm L2 và dropout.

Số liệu đầy đủ ở [bài Chống overfitting](ly_thuyet/07_Chong_overfitting.md).

**2. Làm sao em biết mô hình bị overfitting?** (trang 32, 34)

> Em so điểm trên train với validation. GRU đang dùng, nếu học đủ 20 epoch, thì AUC train lên 0,984 còn validation giảm từ 0,866 xuống 0,800. Vì vậy nhóm giữ bản ở epoch tốt nhất. Random Forest còn rõ hơn: mỗi lá 1 mẫu thì AUC train bằng 1 mà validation chỉ 0,838.

**3. Tập validation và tập test khác nhau thế nào? Em có dùng test để chỉnh mô hình không?** (trang 14)

> Validation dùng để chọn cấu hình, chọn ngưỡng và chọn lúc dừng. Test chỉ để đánh giá lần cuối. Nhóm em có xem test một lần ở giai đoạn chạy thử, trước khi tinh chỉnh; sau đó mọi lựa chọn đều dựa trên validation, rồi chạy test một lần và chốt. Điều này có ghi trong báo cáo.

Nói thẳng việc đã xem test một lần. Đừng nói "chưa từng xem", vì báo cáo ghi khác.

**4. GRU không có trong giáo trình, vì sao em dùng?** (trang 230–231)

> Dữ liệu của em là chuỗi 16 frame có thứ tự. Nếu trải thành một vector thì mất thông tin thứ tự. GRU đọc lần lượt từng frame. So với RNN thường, GRU có cổng cập nhật nên giảm được vanishing gradient, hiện tượng giáo trình nói ở mục 13.8. Kết quả thật là GRU chưa hơn Random Forest, và em ghi đúng như vậy.

**5. Mô hình nào tốt nhất?**

> Trên test, chỉ dùng box thì Random Forest có AUC cao nhất, 0,930. Thêm tốc độ xe thì Logistic Regression cao nhất, 0,931. Nhưng khi kiểm tra bằng bootstrap trên validation, khoảng 95% của mọi chênh lệch giữa hai mô hình đều chứa 0, nên em chưa đủ cơ sở để xếp hạng.

## Chương 1: khái niệm cơ bản

| Câu hỏi | Trả lời |
|---|---|
| Nêu T, P, E của bài toán (trang 12) | **T:** phân loại người đi bộ có sắp băng qua hay không. **P:** AUC, F1, precision, recall. **E:** 4.770 chuỗi của 795 người trong tập train của PIE. |
| Đây là học có giám sát hay không giám sát? | Có giám sát, phân loại nhị phân: mỗi chuỗi có nhãn 1 (băng qua) hoặc 0. |
| Tham số khác siêu tham số thế nào? (trang 28, 32) | Tham số do mô hình tự học, ví dụ trọng số GRU. Siêu tham số đặt trước khi học, ví dụ số nút ẩn, tốc độ học, λ. Nhóm chọn siêu tham số trên validation. |
| Giải thích đánh đổi thiên lệch và phương sai bằng bài của em (trang 33–36) | Random Forest: lá 1 mẫu có phương sai cao (train 1,000, validation 0,838). Lá 200 mẫu bắt đầu thiên lệch cao (0,898 và 0,862). Lá 100 mẫu là điểm cân bằng (0,928 và 0,872). |
| Vì sao mô hình kém đi ở Việt Nam và JAAD? (trang 31) | Dữ liệu huấn luyện không đại diện: PIE chỉ quay ở Toronto. Trên JAAD, AUC của GRU còn 0,672. Đây là khác biệt dữ liệu, không chỉ là overfitting, nên L2 hay dừng sớm không đủ để sửa. |

## Chương 2: đặc trưng

| Câu hỏi | Trả lời |
|---|---|
| Em tạo đặc trưng thế nào? | Mỗi frame có 4 số của box (tâm x, tâm y, rộng, cao) và 4 số thay đổi so với frame đầu. 16 frame × 8 số = 128 số. |
| Logistic Regression và Random Forest nhận chuỗi kiểu gì? (trang 45) | Trải 16 frame thành một vector 128 số. Mô hình không biết số nào thuộc frame trước. Bù lại, 4 số "thay đổi" đã chứa sẵn thông tin chuyển động. |
| Em chuẩn hóa bằng cách nào? Vì sao chỉ tính trên train? (trang 55) | Trừ trung bình, chia độ lệch chuẩn. Tính trên cả validation hay test thì thông tin của chúng lọt vào lúc huấn luyện, gọi là rò rỉ dữ liệu. |
| 128 đặc trưng có nhiều quá không? (trang 46) | Các đặc trưng trùng thông tin nhiều. Nhóm đo độ quan trọng: 4 loại đặc trưng (dịch ngang, thay đổi chiều cao, tâm x, tâm y) gần như quyết định, 4 loại còn lại ảnh hưởng gần 0. |
| Các đặc trưng của em có đa cộng tuyến không? (trang 85–86) | Có. Mức thay đổi tính trực tiếp từ vị trí: `d_cx = cx − cx của frame đầu`. Vì vậy Logistic Regression cần L2: nghiệm Ridge cộng thêm λI nên ma trận luôn nghịch đảo được và hệ số ổn định hơn. |

## Chương 3 và 13: tối ưu và mạng nơ-ron

| Câu hỏi | Trả lời |
|---|---|
| Em dùng loại Gradient Descent nào? (trang 72) | Mini-batch, mỗi lần 64 chuỗi, nằm trong khoảng 16–256 mà giáo trình nêu. Thuật toán cập nhật là Adam, tự điều chỉnh bước cho từng tham số. |
| Tốc độ học quá lớn hoặc quá nhỏ thì sao? (trang 33) | Quá lớn: dao động, có thể không hội tụ. Quá nhỏ: học rất chậm. Nhóm thử 0,0005 và 0,002, chọn 0,002 theo validation. |
| Vanishing gradient là gì? (trang 230–231) | Gradient là tích của nhiều đạo hàm. Mỗi bước nhân 0,5 thì qua 10 bước chỉ còn khoảng 0,001; qua 16 frame còn khoảng 0,000015. |
| GRU giảm vanishing gradient thế nào? | `h_t = (1 − z)·n + z·h_(t-1)`. Khi z gần 1, trí nhớ và gradient đi gần như thẳng qua. Giảm chứ không xóa hẳn. |
| Tính số tham số GRU của em | Ba nhóm trọng số (hai cổng và trí nhớ đề xuất), mỗi nhóm 128 × (8 + 128) + 2 × 128 = 17.664, tổng 52.992. Lớp cuối 128 + 1 = 129. Tất cả **53.121**. |
| Em có dùng Batch Normalization, gradient clipping không? (trang 235) | Không. Hai cách đó chủ yếu để gradient ổn định, không phải cách chính chống overfitting. Mạng của nhóm có 1 tầng, chuỗi 16 bước, và nhóm chưa gặp dấu hiệu huấn luyện mất ổn định. |
| Vì sao dùng tanh và sigmoid mà không dùng ReLU? (trang 234) | Cổng cần giá trị từ 0 đến 1 nên dùng sigmoid. Trí nhớ được cập nhật lặp lại nhiều lần nên cần bị chặn, tanh giữ trong khoảng −1 đến 1. Đây là công thức chuẩn của GRU. |

## Chương 8 và 14: cây quyết định và Random Forest

| Câu hỏi | Trả lời |
|---|---|
| Tính Gini và Entropy của tập train (trang 135–138) | Có 25% băng qua, 75% không. Gini = 1 − (0,25² + 0,75²) = **0,375**. Entropy = −(0,25·log₂0,25 + 0,75·log₂0,75) ≈ **0,811**. Sau khi cân bằng lớp thì hai lớp nặng bằng nhau: Gini 0,5, Entropy 1. |
| Em dùng Gini hay Entropy? | Gini, mặc định của scikit-learn, theo kiểu CART. Nhóm chưa thử Entropy. |
| Cây quyết định chống overfitting thế nào? (trang 141–142) | Có hai cách: đặt điều kiện dừng khi xây cây, hoặc xây xong rồi cắt tỉa. Nhóm dùng điều kiện dừng: mỗi lá ít nhất 100 mẫu (chỉ box), hoặc độ sâu tối đa 6 (có tốc độ xe). |
| Vì sao nhiều cây tốt hơn một cây? (trang 251) | Mỗi cây học trên một mẫu bootstrap và mỗi nút chỉ xét một phần đặc trưng, nên các cây sai khác nhau. Lấy trung bình thì phương sai giảm. |
| Random Forest gộp kết quả thế nào? | Giáo trình trình bày bỏ phiếu đa số. Thư viện scikit-learn lấy trung bình xác suất của các cây, nên nhóm có xác suất để tính AUC. |
| Bootstrap trong Random Forest và bootstrap khi so mô hình có giống nhau không? | Cùng ý tưởng lấy mẫu có hoàn lại, khác mục đích. Trong rừng cây: tạo dữ liệu khác nhau cho từng cây. Khi so mô hình: ước lượng khoảng dao động của hiệu AUC, lấy mẫu theo 222 người. |

## Chương 9: Logistic Regression

| Câu hỏi | Trả lời |
|---|---|
| Hàm mất mát từ đâu ra? (trang 157–158) | Từ ước lượng hợp lý cực đại: nhân xác suất đúng của mọi mẫu, lấy log rồi đổi dấu, được cross-entropy (BCE). |
| Gradient của nó? (trang 159) | (a − y)·x, với a là xác suất dự đoán. Đoán càng sai thì bước sửa càng lớn. Nhóm có cân bằng lớp nên nhân thêm trọng số của lớp. |
| Có tên "hồi quy" sao lại dùng để phân loại? (trang 162) | Mô hình tính xác suất, sau đó so với một ngưỡng để ra nhãn. |
| Vì sao ngưỡng không phải 0,5? (trang 163) | Ngưỡng tùy yêu cầu bài toán. Nhóm chọn ngưỡng cho F1 cao nhất trên validation; GRU trên web dùng khoảng 0,57. |
| λ và C liên quan thế nào? (trang 86, 169) | Ngược chiều: C nhỏ là λ lớn, tức điều chuẩn mạnh. Chỉ dùng box thì chọn C = 0,003; có tốc độ xe thì C = 1. |
| Điểm yếu của Logistic Regression? (trang 163) | Biên phân chia là siêu phẳng, nên không tự học được quan hệ phi tuyến hay kết hợp nhiều điều kiện. |

## Những phần không có trong giáo trình

Giảng viên dễ hỏi kỹ, vì nhóm tự tìm hiểu thêm:

| Khái niệm | Nói một câu |
|---|---|
| ROC và AUC | Xác suất mô hình cho một ca băng qua điểm cao hơn một ca không băng qua, chọn ngẫu nhiên mỗi loại một ca. Bằng 0,5 là đoán bừa, bằng 1 là hoàn hảo. |
| GRU | RNN có hai cổng để quyết định giữ hay thay trí nhớ. |
| Dropout | Khi huấn luyện, tắt ngẫu nhiên một phần số nút; khi dự đoán thì không tắt. |
| Dừng sớm | Giữ bản có điểm validation cao nhất, không lấy bản cuối cùng. |
| YOLO, ByteTrack | Tìm người trong từng ảnh, rồi nối các box của cùng một người. Nhóm dùng bản có sẵn. |

## Nếu bị hỏi "sao không thử mô hình khác trong giáo trình?"

| Mô hình | Trả lời |
|---|---|
| KNN (chương 5) | Dựa vào khoảng cách, kém tin cậy khi có 128 chiều (trang 46), và phải so với cả tập train mỗi lần dự đoán. Nhóm chưa thử. |
| Naive Bayes (chương 6) | Giả định các đặc trưng độc lập, trong khi vị trí ở các frame liền nhau gần như trùng nhau. Nhóm chưa thử. |
| SVM (chương 10) | Có thể dùng được. Nhóm chọn ba mô hình đại diện: tuyến tính, tổ hợp cây và mạng nơ-ron. Đây là hướng có thể làm thêm. |

## Khi trả lời

- Không biết thì nói "phần này nhóm em chưa thử", đừng đoán số.
- Nói số thì kèm tập dữ liệu: "trên test" hay "trên validation".
- Chênh lệch nhỏ thì nói "chưa đủ cơ sở kết luận", đừng nói "tốt hơn".
