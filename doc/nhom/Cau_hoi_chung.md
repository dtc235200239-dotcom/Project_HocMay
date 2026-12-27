# Câu hỏi chung: ai cũng phải trả lời được

Che cột trả lời, tự nói trước rồi mới xem. Câu hỏi riêng: [Hải](../hai/4_Cau_hoi_giang_vien.md) · [Hiếu](../hieu/4_Cau_hoi_giang_vien.md) · [Kiên](../kien/4_Cau_hoi_giang_vien.md) · [Thảo](../thao/4_Cau_hoi_giang_vien.md)

## Nên tập kỹ nhất

**Tập validation và tập test khác nhau thế nào? Em có dùng test để chỉnh mô hình không? (trang 14)**

> Validation dùng để chọn cấu hình, chọn ngưỡng và chọn lúc dừng. Test chỉ để đánh giá lần cuối. Nhóm em có xem test một lần ở giai đoạn chạy thử, trước khi tinh chỉnh; sau đó mọi lựa chọn đều dựa trên validation, rồi chạy test một lần và chốt. Điều này có ghi trong báo cáo.

Nói thẳng việc đã xem test một lần. Đừng nói "chưa từng xem", vì báo cáo ghi khác.

## Bài toán và dữ liệu

| Câu hỏi | Trả lời |
|---|---|
| Hệ thống làm gì? | Từ 16 box liên tiếp (khoảng 0,5 giây) của một người, dự đoán người đó có băng qua sau 1–2 giây nữa không, rồi ước lượng mức rủi ro. |
| Đầu vào và đầu ra là gì? | Cả hệ thống: vào là video từ xe, ra là video có khung kèm xác suất, TTC và mức rủi ro của từng người. Riêng GRU: vào là 16 box, mỗi box 8 số; ra là xác suất từ 0 đến 1. |
| Phần nào nhóm tự làm? | YOLO và ByteTrack có sẵn. Nhóm tự xử lý dữ liệu, huấn luyện và so sánh LR, RF, GRU, viết luật rủi ro và bộ lọc, ghép hệ thống và làm web. |
| Vì sao huấn luyện bằng PIE mà demo bằng JAAD? | PIE có đủ nhãn và tốc độ xe từng frame. JAAD có clip ngắn, dễ demo và là dữ liệu mô hình chưa từng thấy. |

## Kết quả

| Câu hỏi | Trả lời |
|---|---|
| Độ chính xác bao nhiêu %? | Trên PIE test, GRU đúng 86,8% số chuỗi, Random Forest 88,1%, còn luôn đoán "không" đã được 71,9%. Trên 22 video Việt Nam, mức cảnh báo đúng khoảng 85% số người; trên 6 video chưa từng dùng thì khoảng 66%. |
| Sao kết quả thấp hơn mức 90–92% của nhóm khác? | Phải xem họ dùng dữ liệu gì, chỉ số gì và chia tập thế nào. Trên PIE, nhóm đạt accuracy 87–89%, AUC 0,90–0,93 khi không tính LR chỉ dùng box (83%, AUC 0,88). Mức này ngang các bài báo 2020–2021 (82–88%). Các bài từ 2022 đạt 89–93%, phần lớn dùng thêm ảnh, tư thế hoặc cảnh xung quanh. Nhóm chia theo set nên không ai có ở cả train và test. |
| So với các bài báo thì sao? | Ngang các phương pháp 2020–2021. Thấp hơn phương pháp mới nhất 4–6 điểm phần trăm về accuracy và 6–10 điểm về F1. Bảng: [Nhận xét kết quả](Nhan_xet_ket_qua.md#so-với-các-bài-báo-trên-pie). |
| Mô hình nào tốt nhất? | Trên test: chỉ box thì RF (AUC 0,930), có tốc độ thì LR (0,931). Chênh lệch chưa đủ rõ để xếp hạng. |
| Vì sao chọn ba mô hình này để so sánh? | Ba mức phức tạp tăng dần: LR là mốc tuyến tính, RF học được quan hệ phi tuyến, GRU đọc được thứ tự các frame. So sánh để biết bài toán có cần học sâu không. |
| Test cho thấy RF cao hơn, sao không đổi sang RF? | Đổi mô hình sau khi xem test là dùng tập test để chọn, điểm test sẽ không còn khách quan. |
| Vì sao test cao hơn validation? | Có vẻ tập test dễ hơn. Không phải mô hình tốt lên, vì không chỉnh gì theo test. |
| Nhóm có nhìn tập test trước không? | Có một lần ở giai đoạn chạy thử, khi chưa tinh chỉnh. Sau đó mọi cấu hình và ngưỡng chọn trên validation, test chạy lại một lần rồi chốt. |

## Dùng thực tế và ở Việt Nam

| Câu hỏi | Trả lời |
|---|---|
| Dùng được ở Việt Nam không? | Mới ở mức thử nghiệm. Trên 22 video nhóm tự gán nhãn, cảnh báo đủ 48/48 người qua đường, còn báo thừa 12/31 người không qua. Trên 6 video giữ riêng: cảnh báo được 21/25 người qua đường, báo thừa 14/28 người không qua. |
| Tải một video lên thì biết đúng bao nhiêu %? | Không biết được nếu chưa có người xem và ghi ai thực sự qua đường. Xác suất trên web là khả năng người đó băng qua, không phải độ chính xác. |

## Điểm yếu và giới hạn

| Câu hỏi | Trả lời |
|---|---|
| Có thêm thời gian thì làm gì? | Thêm dữ liệu Việt Nam, thêm đặc trưng tư thế và hướng nhìn, thử thêm mô hình như LSTM. |

## Theo giáo trình

Số trang là trang của *Giáo trình Học máy* (TS. Trần Quang Quý chủ biên, NXB Đại học Thái Nguyên, 2026).

| Câu hỏi | Trả lời |
|---|---|
| Nêu T, P, E của bài toán (trang 12) | **T:** phân loại người đi bộ có sắp băng qua hay không. **P:** AUC, F1, precision, recall. **E:** 4.770 chuỗi của 795 người trong tập train của PIE. |
| Đây là học có giám sát hay không giám sát? | Có giám sát, phân loại nhị phân: mỗi chuỗi có nhãn 1 (băng qua) hoặc 0. |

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
