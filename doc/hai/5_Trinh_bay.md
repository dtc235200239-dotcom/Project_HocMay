# Phần trình bày của Hải

Gồm lời nói 5 phút và nội dung slide. Hình nằm trong `project/results/`.

## 1. Nói 5 phút: GRU và đánh giá mô hình

Đọc thành tiếng 2–3 lần, rồi nói lại bằng lời của mình.

**Bài toán (khoảng 45 giây)**

> Mỗi người đi bộ được đưa vào mô hình dưới dạng 16 frame liên tiếp, khoảng nửa giây. Mỗi frame có 8 số: vị trí tâm, chiều rộng, chiều cao của box, và mức thay đổi của bốn số đó so với frame đầu. Mô hình trả về xác suất người đó băng qua trong 1 đến 2 giây tới.

**Vì sao dùng GRU (khoảng 1 phút 30 giây)**

> RNN thường đọc từng frame và mang theo một trí nhớ. Khi huấn luyện, tín hiệu học phải truyền ngược qua 16 bước, mỗi bước lại nhỏ đi, nên các frame đầu gần như không được học. Đó là triệt tiêu gradient.
>
> GRU thêm hai cổng. Cổng cập nhật quyết định giữ bao nhiêu trí nhớ cũ. Cổng đặt lại quyết định dùng bao nhiêu trí nhớ cũ khi tạo trí nhớ mới. Khi cổng cập nhật gần 1, trí nhớ đi gần như nguyên vẹn qua nhiều bước, nên GRU nhớ được xa hơn.

**Chống overfitting (khoảng 1 phút, mở hình `gru_learning_curve.png`)**

> Đường train tăng đều, còn validation cao nhất ở epoch 3 rồi giảm và dao động. Từ đó mô hình bắt đầu thuộc lòng train. Vì vậy nhóm dừng sớm: 8 epoch không tốt hơn thì dừng và lấy lại bản ở epoch 3. Nhóm cũng dùng dropout 0,5, tức là khi huấn luyện tắt ngẫu nhiên một nửa số nút. Khi thử bỏ dropout, bản dừng sớm vẫn đạt AUC như cũ, nên dừng sớm là cách chính, dropout là lớp bảo vệ thêm.
>
> Nhóm cũng thử các cách khác trong giáo trình. Nếu không dừng sớm, mô hình đang dùng tụt từ 0,866 xuống 0,800, còn L2 với λ bằng 0,01 giữ được 0,849. Chưa cách nào vượt dừng sớm, nhưng L2 mạnh giúp mô hình ổn định hơn.

**Đánh giá (khoảng 1 phút)**

> Trên test, 72% chuỗi là không băng qua. Mô hình luôn đoán "không" vẫn đạt accuracy 72% mà không tìm được ai. Vì vậy phải xem thêm precision, recall, F1 và AUC.

**Kết quả (khoảng 45 giây, mở hình `bootstrap_val.png`)**

> GRU chỉ dùng box đạt AUC 0,913 trên test, Random Forest đạt 0,930. Nhưng khi kiểm tra bằng bootstrap trên validation, chênh lệch giữa hai mô hình vẫn nằm trong mức dao động. Nhóm chưa kết luận được mô hình nào tốt hơn.

**Ba câu dễ bị hỏi:** vì sao GRU không thắng, vì sao chọn GRU cho web, test có bị dùng để chỉnh mô hình không. Trả lời trong [câu hỏi của Hải](4_Cau_hoi_giang_vien.md) và [câu hỏi chung](../nhom/Cau_hoi_chung.md).

## 2. Nội dung slide

Chín slide đã dựng sẵn theo mẫu PowerPoint của ICTU: [Slide_Hai.pptx](../slide/Slide_Hai.pptx) (sửa được, có lời nói trong phần ghi chú của từng slide) và [bản PDF](../slide/Slide_Hai.pdf) để xem nhanh. Các bạn khác dùng cùng mẫu để Thảo ghép lại thành một bộ. Máy không có PowerPoint thì mở bằng Google Slides.

**Mở đầu**

| # | Tiêu đề slide | Nội dung trên slide | Hình |
|---|---|---|---|
| 1 | Dự đoán người đi bộ sắp băng qua đường | Tên môn, tên nhóm, bốn thành viên | Một khung hình từ video 0044 |
| 2 | Hệ thống báo trước 1–2 giây | Đầu vào: video camera trước xe. Đầu ra: xác suất băng qua, TTC, mức rủi ro | Sơ đồ: video → YOLO + ByteTrack → 16 box → GRU → mức rủi ro → web |
| 3 | Chia dữ liệu theo set để không rò rỉ | Train 4.770, validation 1.332, test 3.816 chuỗi. Không người nào nằm ở hai tập | Bảng ba tập |

**GRU**

| # | Tiêu đề slide | Nội dung trên slide | Hình |
|---|---|---|---|
| 4 | GRU nhớ xa hơn nhờ hai cổng | 16 frame × 8 số → GRU 128 nút → dropout 0,5 → xác suất | Bốn công thức GRU |
| 5 | Dừng sớm trước khi mô hình học thuộc train | Giữ epoch 3. Thử bỏ dropout: dừng sớm thì vẫn 0,866, học tiếp đến epoch 20 thì còn 0,822. Tinh chỉnh 24 cấu hình, mỗi cấu hình 3 seed | `gru_learning_curve.png` |

**So sánh và kết luận**

| # | Tiêu đề slide | Nội dung trên slide | Hình |
|---|---|---|---|
| 6 | Ba mô hình khá sát nhau trên test | Chỉ box: RF 0,930. Có tốc độ: LR 0,931 | `roc_test.png` hoặc bảng AUC |
| 7 | Dữ liệu chưa đủ để xếp hạng | Bootstrap theo 222 người. Chỉ tốc độ xe giúp LR là rõ rệt | `bootstrap_val.png` |
| 8 | Ra khỏi PIE, GRU kém đi rõ rệt | Học trên PIE: AUC 0,867 trên PIE, chỉ 0,672 trên JAAD. Học tiếp video Việt Nam: báo nhầm từ 28 còn 9 đến 11, trong 29 người | Biểu đồ cột PIE và JAAD |
| 9 | Chạy được, nhưng còn dựa vào chuyển động của xe | Xe gần dừng: báo nhầm 67%. Xe đang chạy: bỏ sót 49%. Hướng tiếp: tư thế người, đưa chuyển động nền vào GRU, thêm video Việt Nam | Không |

Giữa slide 5 và 6 là phần của Thảo (LR, dữ liệu), Kiên (RF, lọc cảnh báo thừa) và Hiếu (YOLO, ByteTrack, ghép hệ thống, rủi ro). Demo web nên đặt ngay trước slide 9.

## 3. Slide chung của nhóm

[Slide_nhom.pptx](../slide/Slide_nhom.pptx) có 12 slide theo yêu cầu của thầy (khoảng 10 đến 12 trang), thêm một trang cảm ơn. Hải trình bày cả bài, khoảng 11–12 phút kể cả chạy thử web. Lời nói nằm trong phần ghi chú; chữ trong ngoặc vuông là việc cần làm, không đọc lên. Ý nghĩa từng trang và câu thầy có thể hỏi: [6_Giai_thich_slide.md](6_Giai_thich_slide.md).

| Slide | Nội dung | Thời gian |
|---|---|---|
| 1 | Dự đoán người đi bộ sắp băng qua đường | 30 giây |
| 2 | Từ video đến mức rủi ro của từng người | 50 giây |
| 3 | Chia dữ liệu theo set để không rò rỉ | 50 giây |
| 4 | Tốc độ xe là tín hiệu mạnh nhất của Logistic Regression | 50 giây |
| 5 | Lá quá nhỏ làm Random Forest học thuộc train | 45 giây |
| 6 | GRU nhớ xa hơn nhờ hai cổng | 60 giây |
| 7 | Dừng sớm trước khi mô hình học thuộc train | 60 giây |
| 8 | Ba mô hình khá sát nhau, chưa đủ để xếp hạng | 70 giây |
| 9 | YOLO yếu với người bị che và người ở xa | 45 giây |
| 10 | Random Forest thứ hai lọc bớt cảnh báo thừa | 70 giây |
| 11 | Demo: đưa video vào, xem mức rủi ro từng người | 100 giây |
| 12 | Chạy được, nhưng còn dựa vào chuyển động của xe | 50 giây |
| 13 | Cảm ơn, link và mã QR mở web | 15 giây |

**Lời nói trang 8** (giống ghi chú trong slide). Trang này dễ bị hỏi "sao không cao nhất mà vẫn chọn GRU", nên nói đủ bốn bước: ai cao nhất, web thiếu gì, chênh bao nhiêu, vì sao GRU.

> Trên slide là AUC của ba mô hình trên tập test, gồm 636 người. Nhóm em dùng AUC vì dữ liệu lệch lớp: luôn đoán "không băng qua" thì accuracy đã là 72%, mà không tìm được ai.
>
> [Chỉ nhóm cột bên trái] Khi chỉ dùng khung bao, Random Forest cao nhất với 0,930.
>
> [Chỉ nhóm cột bên phải] Khi thêm tốc độ xe, Logistic Regression cao nhất với 0,931. GRU đứng thứ hai ở cả hai trường hợp.
>
> Vậy vì sao nhóm em lại chọn GRU? Web không có tốc độ xe nên nhóm em chỉ xét bản dùng khung bao. Trên validation, Random Forest chỉ hơn GRU 0,006.
>
> [Chỉ dòng bootstrap] Kiểm tra bằng bootstrap, cả 6 phép so sánh giữa các mô hình đều có khoảng 95% chứa 0, nên chưa đủ để kết luận mô hình nào tốt hơn.
>
> Vì vậy nhóm em chọn GRU, do nó đọc được thứ tự thời gian và học tiếp được khi có thêm dữ liệu.
>
> Các kết quả này đo trên khung bao do người gán. Trên web, khung bao do YOLO tìm, nên nhóm em phải đo cả YOLO.

Nhớ nói "trên validation" khi đọc số 0,006. Số trên biểu đồ (0,930 và 0,913) đo trên test nên hiệu của chúng khác 0,006.

**Khi thiếu giờ**, bớt theo thứ tự này, đừng nói nhanh hơn:

1. Trang 11: không mở trang "So sánh mô hình", chỉ chạy video và chỉ vào biểu đồ.
2. Trang 6: chỉ giải thích cổng z và đầu vào 16 frame × 8 số.
3. Trang 9: chỉ nói hai nhóm yếu và số 22%.

Không bỏ trang 3, 8 và 12: cách chia dữ liệu, kết quả và hạn chế là phần thầy dễ hỏi nhất.

**Slide phụ lục.** [Slide_phu_luc.pptx](../slide/Slide_phu_luc.pptx) giữ 6 slide đã bớt. Không trình bày, chỉ mở khi thầy hỏi sâu:

| Slide | Nội dung | Người phụ trách |
|---|---|---|
| 1 | Ở ngưỡng 0,5, không cân bằng lớp thì sót 2/3 | Thảo |
| 2 | Random Forest dựa vào chuyển động hơn là vị trí | Kiên |
| 3 | L2 mạnh giúp GRU ít học thuộc train hơn | Hải |
| 4 | Thêm tốc độ xe giúp GRU bớt báo nhầm | Hiếu |
| 5 | Dữ liệu chưa đủ để xếp hạng ba mô hình | Kiên |
| 6 | Ra khỏi PIE, GRU kém đi rõ rệt | Hải |
