# Phần trình bày của Hải

Gồm hai phần: lời nói 5 phút tối 24/12 và nội dung slide cho buổi báo cáo. Hình nằm trong `project/results/`.

## 1. Nói 5 phút tối nay: GRU và đánh giá mô hình

Đọc thành tiếng 2–3 lần, rồi nói lại bằng lời của mình.

**Bài toán (khoảng 45 giây)**

> Mỗi người đi bộ được đưa vào mô hình dưới dạng 16 frame liên tiếp, khoảng nửa giây. Mỗi frame có 8 số: vị trí tâm, chiều rộng, chiều cao của box, và mức thay đổi của bốn số đó so với frame đầu. Mô hình trả về xác suất người đó băng qua trong 1 đến 2 giây tới.

**Vì sao dùng GRU (khoảng 1 phút 30 giây)**

> RNN thường đọc từng frame và mang theo một trí nhớ. Khi huấn luyện, tín hiệu học phải truyền ngược qua 16 bước, mỗi bước lại nhỏ đi, nên các frame đầu gần như không được học. Đó là triệt tiêu gradient.
>
> GRU thêm hai cổng. Cổng cập nhật quyết định giữ bao nhiêu trí nhớ cũ. Cổng đặt lại quyết định dùng bao nhiêu trí nhớ cũ khi tạo trí nhớ mới. Khi cổng cập nhật gần 1, trí nhớ đi gần như nguyên vẹn qua nhiều bước, nên GRU nhớ được xa hơn.

**Chống overfitting (khoảng 1 phút, mở hình `gru_learning_curve.png`)**

> Đường train tăng đều, còn validation cao nhất ở epoch 3 rồi giảm và dao động. Từ đó mô hình bắt đầu thuộc lòng train. Vì vậy nhóm dừng sớm: 8 epoch không tốt hơn thì dừng và lấy lại bản ở epoch 3. Nhóm cũng dùng dropout 0,5, tức là khi huấn luyện tắt ngẫu nhiên một nửa số nút.

**Đánh giá (khoảng 1 phút)**

> Trên test, 72% chuỗi là không băng qua. Mô hình luôn đoán "không" vẫn đạt accuracy 72% mà không tìm được ai. Vì vậy phải xem thêm precision, recall, F1 và AUC.

**Kết quả (khoảng 45 giây, mở hình `bootstrap_val.png`)**

> GRU chỉ dùng box đạt AUC 0,913 trên test, Random Forest đạt 0,930. Nhưng khi kiểm tra bằng bootstrap trên validation, chênh lệch giữa hai mô hình vẫn nằm trong mức dao động. Nhóm chưa kết luận được mô hình nào tốt hơn.

**Ba câu dễ bị hỏi:** vì sao GRU không thắng, vì sao chọn GRU cho web, test có bị dùng để chỉnh mô hình không. Trả lời trong [Cau_hoi_van_dap.md](Cau_hoi_van_dap.md).

## 2. Nội dung slide

Tám slide đã dựng sẵn: [Slide_Hai.pptx](slide/Slide_Hai.pptx) (sửa được, có lời nói trong phần ghi chú của từng slide) và [bản PDF](slide/Slide_Hai.pdf) để xem nhanh. Thảo ghép với slide các bạn khác và thống nhất thiết kế. Máy không có PowerPoint thì mở bằng Google Slides.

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
| 5 | Dừng sớm vì mô hình bắt đầu thuộc lòng train | Thử 24 cấu hình, mỗi cấu hình 3 seed. Giữ epoch 3 | `gru_learning_curve.png` |

**So sánh và kết luận**

| # | Tiêu đề slide | Nội dung trên slide | Hình |
|---|---|---|---|
| 6 | Ba mô hình khá sát nhau trên test | Chỉ box: RF 0,930. Có tốc độ: LR 0,931 | `roc_test.png` hoặc bảng AUC |
| 7 | Dữ liệu chưa đủ để xếp hạng | Bootstrap theo 222 người. Chỉ tốc độ xe giúp LR là rõ rệt | `bootstrap_val.png` |
| 8 | Hệ thống chạy được, nhưng còn dựa vào chuyển động của xe | Xe gần dừng: báo nhầm 67%. Xe đang chạy: bỏ sót 49%. Hướng tiếp: tư thế người, bù chuyển động xe, dữ liệu Việt Nam | Không |

Giữa slide 5 và 6 là phần của Thảo (LR, dữ liệu), Kiên (RF, rủi ro) và Hiếu (YOLO, ByteTrack, ghép hệ thống). Demo web nên đặt ngay trước slide 8.
