# Giải thích từng trang slide

Dành cho người trình bày cả bộ [Slide_nhom.pptx](../slide/Slide_nhom.pptx) (12 trang nội dung và trang cảm ơn). Lời nói mẫu nằm trong phần ghi chú của từng slide. File này giải thích vì sao có các con số đó và thầy có thể hỏi gì.

## Mạch của cả bài

Chỉ cần nhớ bốn câu, quên lời thì quay về đây:

1. **Bài toán:** từ video trước xe, đoán người đi bộ có sắp băng qua không (trang 1–3).
2. **Ba mô hình:** Logistic Regression, Random Forest, GRU, và cách chống overfitting (trang 4–7).
3. **Kết quả:** ba mô hình sát nhau, chưa đủ cơ sở xếp hạng (trang 8).
4. **Đưa vào hệ thống thật:** YOLO, bộ lọc, web, và những chỗ còn yếu (trang 9–12).

## Năm khái niệm cần nắm trước

| Khái niệm | Hiểu đơn giản |
|---|---|
| **Chuỗi** | 16 frame liên tiếp của một người, khoảng nửa giây. Đây là một mẫu dữ liệu |
| **Precision** | Trong những lần báo "sẽ qua", bao nhiêu phần đúng. Thấp nghĩa là hay báo nhầm |
| **Recall** | Trong những người thật sự qua, tìm được bao nhiêu phần. Thấp nghĩa là hay bỏ sót |
| **AUC** | Lấy bừa một người qua và một người không qua, xác suất mô hình cho người qua điểm cao hơn. 0,5 là đoán bừa, 1 là hoàn hảo. Không phụ thuộc ngưỡng |
| **Overfitting** | Mô hình thuộc lòng dữ liệu train nên điểm train cao, gặp người mới thì kém |

Ba tập dữ liệu: **train** để học, **validation** để chọn tham số, **test** để báo cáo kết quả cuối.

---

## Trang 1. Bìa

Giới thiệu nhóm, đề tài và một câu về mục tiêu. "Báo trước 1–2 giây" nghĩa là mô hình nhìn nửa giây vừa qua rồi đoán người đó có băng qua trong 1 đến 2 giây tới hay không.

## Trang 2. Từ video đến mức rủi ro

**Ý chính:** mô hình học máy chỉ là một bước trong hệ thống sáu bước.

- **YOLO** tìm người trong từng ảnh và vẽ khung bao, gọi là box.
- **ByteTrack** nối các box của cùng một người qua các ảnh, gán cho mỗi người một ID.
- **16 box** liên tiếp của một người là đầu vào của mô hình. Mỗi box thành 8 số: tâm x, tâm y, rộng, cao, và mức thay đổi của bốn số đó so với frame đầu.
- **GRU** trả về xác suất băng qua.
- **Luật rủi ro** kết hợp xác suất với TTC (thời gian đến va chạm) và vị trí để ra THẤP, TRUNG BÌNH hoặc CAO. Sau đó một bộ lọc bỏ bớt báo thừa (trang 10).
- **Web** hiển thị kết quả.

Ô xám là phần có sẵn, ô xanh là phần nhóm làm. Nói rõ điều này, đừng để thầy hiểu là nhóm tự huấn luyện YOLO.

**Thầy có thể hỏi: TTC tính thế nào khi không biết khoảng cách?** Xe càng lại gần thì box càng cao. Lấy chiều cao box chia cho tốc độ tăng chiều cao thì ra số giây còn lại, không cần biết khoảng cách.

## Trang 3. Chia dữ liệu

**Ý chính:** không người nào nằm ở hai tập, nên điểm số là điểm với người mới.

- Bộ dữ liệu PIE quay ở Toronto, chia thành các set. Nhóm chia nguyên cả set: 01, 02, 04 để train, 05 và 06 để validation, 03 để test.
- Mỗi người có 6 chuỗi gần giống nhau. Nếu trộn ngẫu nhiên, một người có thể có chuỗi ở cả train và test. Mô hình chỉ cần "nhớ mặt" là đúng. Đó là **rò rỉ dữ liệu**.
- Nhóm đo thử: cùng một Random Forest lá 1 mẫu, chia ngẫu nhiên cho accuracy 0,931, chia theo người chỉ còn 0,880. Khoảng 5 điểm phần trăm là điểm giả. Phép đo này làm trên train và validation, không dùng test.
- Cột "Băng qua" chỉ 20–28%: dữ liệu lệch lớp.

**Thầy có thể hỏi**
- *Vì sao không dùng accuracy?* Trên test, 72% chuỗi là không băng qua. Mô hình luôn đoán "không" đã đạt 72% mà không tìm được ai.
- *Nhóm có xem test trước không?* Trả lời thật: có xem một lần ở giai đoạn chạy thử, trước khi tinh chỉnh. Mọi tham số và ngưỡng đều chọn trên validation, sau khi chốt mới chạy test lại để báo cáo.

## Trang 4. Logistic Regression

**Ý chính:** mô hình đơn giản nhất, nhìn hệ số là biết nó dựa vào đâu. Tốc độ xe mạnh nhất.

- Cách tính: nhân từng đặc trưng với một hệ số, cộng lại, rồi dùng hàm sigmoid đổi thành xác suất từ 0 đến 1.
- Đặc trưng đã được chuẩn hóa về cùng thang đo nên so được độ lớn hệ số với nhau.
- **Dấu âm** nghĩa là đặc trưng càng lớn thì xác suất băng qua càng giảm. Tốc độ xe −2,24: xe càng nhanh, người càng ít băng qua.
- Mỗi thanh là tổng hệ số của 16 frame.
- Số liệu khớp với điều đó: khi có người băng qua, tốc độ xe ở frame cuối có trung vị 2 km/h; không băng qua là 16 km/h.
- Thêm tốc độ xe, AUC trên test tăng từ 0,877 lên 0,931.

**Thầy có thể hỏi: vậy xe chậm làm người ta băng qua à?** Không kết luận được. Đây là tương quan. Có thể ngược lại: tài xế thấy người sắp qua nên đã giảm tốc.

## Trang 5. Random Forest và overfitting

**Ý chính:** lá quá nhỏ thì cây học thuộc; lá 100 mẫu là vừa.

- Random Forest là nhiều cây quyết định, mỗi cây học trên một mẫu dữ liệu khác nhau, rồi lấy trung bình.
- Trục ngang là số mẫu tối thiểu trong mỗi lá. Lá càng nhỏ, cây càng chi tiết.
- **Lá 1 mẫu:** train 1,000 nhưng validation 0,838. Khoảng cách lớn này là overfitting.
- **Lá 100 mẫu:** train giảm còn 0,928 nhưng validation cao nhất, 0,872.
- **Lá 200 mẫu:** cả hai cùng giảm, mô hình quá đơn giản, tức là bắt đầu underfitting.

**Thầy có thể hỏi: vì sao lá phải tới 100 mẫu?** Mỗi người có 6 chuỗi gần giống nhau. Lá nhỏ có thể chỉ chứa một người, nên cây học người đó thay vì học quy luật chung.

## Trang 6. GRU

**Ý chính:** GRU đọc chuỗi theo thời gian và có hai cổng để nhớ lâu hơn RNN thường.

- RNN đọc từng frame và cập nhật một "trí nhớ" h. Khi học, tín hiệu sửa sai truyền ngược qua 16 bước và nhỏ dần, nên frame đầu gần như không được học. Đó là **triệt tiêu gradient**.
- **Cổng cập nhật z:** giữ bao nhiêu trí nhớ cũ. Công thức cuối: h mới = (1 − z) × đề xuất mới + z × trí nhớ cũ. Khi z gần 1, trí nhớ cũ đi qua gần như nguyên vẹn.
- **Cổng đặt lại r:** dùng bao nhiêu trí nhớ cũ khi tạo đề xuất mới.
- σ là sigmoid, cho giá trị từ 0 đến 1 nên đóng vai trò như van. ⊙ là nhân từng phần tử.
- Sơ đồ bên phải: 16 frame × 8 số → GRU 128 nút ẩn → dropout 0,5 → xác suất.

Không cần đọc cả bốn công thức. Chỉ vào công thức cuối và giải thích z là đủ.

**Thầy có thể hỏi**
- *Một số sách viết z và 1 − z ngược lại?* Đúng, đó là quy ước khác nhau. Slide theo quy ước của PyTorch, là thư viện nhóm dùng.
- *Vì sao không dùng LSTM?* GRU ít tham số hơn, trong khi train chỉ có 795 người. Nhóm chưa chạy LSTM nên không nói loại nào tốt hơn.

## Trang 7. Chống overfitting cho GRU

**Ý chính:** dừng sớm là cách chính, L2 và dropout là phần hỗ trợ.

- Đường train tăng đều, còn validation cao nhất ở epoch 3 (0,867) rồi giảm và dao động. Từ đó mô hình bắt đầu học thuộc.
- **Dừng sớm:** 8 epoch liền không tốt hơn thì dừng. Vì vậy biểu đồ kết thúc ở epoch 11 (3 + 8), và nhóm lấy lại bản ở epoch 3.
- **Bỏ dropout:** nếu có dừng sớm thì AUC gần như không đổi (0,866). Nếu học đến epoch 20 thì tụt còn 0,822.
- **L2 0,01:** phạt trọng số lớn để mô hình đơn giản hơn. Học đủ 20 epoch vẫn giữ 0,849, trong khi bản trên web tụt còn 0,800.

**Thầy có thể hỏi**
- *L2 tốt vậy sao không dùng?* Khi có dừng sớm, L2 0,01 đạt 0,863, không hơn bản hiện tại. Lợi ích là ổn định hơn. Test đã chốt nên nhóm không đổi mô hình; nếu huấn luyện lại sẽ kết hợp dừng sớm với L2.
- *Validation nhảy lên ở epoch 11 thì sao?* Lên 0,858, vẫn thấp hơn 0,867 của epoch 3. Validation chỉ có 222 người nên đường này dao động mạnh.

## Trang 8. So sánh ba mô hình

**Ý chính:** đây là trang quan trọng nhất. Điểm khá sát nhau và dữ liệu chưa đủ để xếp hạng.

| AUC trên test | Logistic Regression | Random Forest | GRU |
|---|---|---|---|
| Chỉ dùng box | 0,877 | **0,930** | 0,913 |
| Box + tốc độ xe | **0,931** | 0,902 | 0,925 |

- Trục dọc bắt đầu từ 0,5, nên chênh lệch nhìn lớn hơn thực tế. Nên nói ra điều này.
- **Bootstrap** trả lời câu "chênh lệch này là thật hay do may": lấy ngẫu nhiên có hoàn lại 222 người của validation, tính lại hiệu AUC, lặp 2.000 lần. Khoảng 95% **chứa 0** nghĩa là có thể hai mô hình bằng nhau.
- Có 6 phép so sánh: 3 cặp mô hình × 2 kiểu đầu vào. Cả 6 khoảng đều chứa 0.
- AUC trên biểu đồ tính trên test, còn bootstrap tính trên validation. Đừng nói lẫn.

**Thầy có thể hỏi**
- *Random Forest cao hơn, sao web dùng GRU?* Video tải lên không có tốc độ xe nên phải chọn bản chỉ dùng box. Trên validation, Random Forest chỉ hơn GRU 0,006 và khoảng 95% chứa 0. GRU xử lý trực tiếp chuỗi theo thời gian và học tiếp được khi có thêm video. Nếu chỉ xét điểm trên PIE thì chọn Random Forest cũng hợp lý.
- *Vì sao học sâu không thắng?* Train chỉ có 795 người và mỗi frame chỉ có 8 số. GRU không có nhiều thông tin để tận dụng.
- *Vì sao nhóm khác đạt 90–92%?* Hỏi lại đó là chỉ số gì và chia dữ liệu thế nào. Accuracy của nhóm trên test từ 83% đến 89%, và chia ngẫu nhiên có thể làm điểm tăng giả như ở trang 3.

## Trang 9. Đánh giá YOLO

**Ý chính:** YOLO không thấy người thì mô hình phía sau không có gì để dự đoán.

- Nhóm dùng YOLO11s có sẵn, đo trên 35 clip JAAD có box do người gán.
- "Tìm thấy" nghĩa là box YOLO và box người gán chồng lên nhau với **IoU từ 0,5**. IoU là phần giao chia cho phần hợp của hai box.
- Hai thanh đỏ là điểm yếu: người bị che chỉ tìm thấy 25%, người thấp dưới 60 pixel (ở xa) chỉ 27%.
- **95%:** khi có đủ box, thay box người gán bằng box YOLO thì kết luận hầu như không đổi. Tức là box của YOLO đủ chính xác.
- **22%:** số chuỗi không có dự đoán vì YOLO không thấy người đủ 16 frame. Vậy vấn đề là **bỏ sót người**, không phải vẽ box lệch.

**Thầy có thể hỏi: sao không huấn luyện lại YOLO?** Trọng tâm của nhóm là mô hình dự đoán ý định. YOLO dùng như công cụ có sẵn, và nhóm đã đo giới hạn của nó.

## Trang 10. Bộ lọc cảnh báo thừa

**Ý chính:** dùng thêm một Random Forest để bớt báo thừa, đổi lại bỏ sót nhiều hơn.

- Luật ban đầu báo thừa nhiều. Khi xe đang chạy, người đứng yên cũng trông như đang di chuyển trong ảnh.
- Bộ lọc nhìn **cảnh nền chuyển động** để biết xe chạy hay dừng, rồi trừ phần đó ra. Nhờ vậy AUC của bộ lọc tăng từ 0,74 lên 0,82.
- Trên JAAD: báo thừa giảm từ 47% xuống 40%, nhưng bỏ sót tăng từ 41% lên 47%. Đây là đánh đổi, phải nói cả hai.
- Trên 22 video Việt Nam cũ: 48/48 người qua đường vẫn được cảnh báo, báo thừa giảm từ 17 xuống 12 trong 31 người.
- **85% và 66%:** 22 video cũ đã dùng khi xây dựng hệ thống nên 85% là con số lạc quan. 6 video mới chưa từng dùng chỉ đúng 66% (35/53 người). **Khi thầy hỏi độ chính xác ở Việt Nam, trả lời 66%.**

**Thầy có thể hỏi**
- *Bỏ sót nguy hiểm hơn báo thừa, sao lại chấp nhận?* Báo thừa quá nhiều thì tài xế sẽ bỏ qua mọi cảnh báo. Đây là lựa chọn của nhóm; nếu dùng thật cần ưu tiên giảm bỏ sót.
- *Vì sao 6 video mới thấp hơn?* Lỗi chủ yếu là báo thừa với người đứng ở lề. Bốn trong sáu video quay từ xe máy, khác góc quay ô tô của PIE, nên góc quay có thể là một nguyên nhân. Mẫu nhỏ và nhãn chưa kiểm tra chéo.

## Trang 11. Demo

Mở web, ở thanh bên chọn **Sử dụng video mẫu**, clip 0044. Chỉ theo thứ tự:

1. Các ô đếm số người theo mức nguy cơ.
2. Khung quanh người trong video và màu của khung.
3. Bảng chi tiết: xác suất, TTC, khoảng cách.
4. Biểu đồ xác suất và TTC. Đường nét đứt là ngưỡng: 0,57 cho xác suất, 3 giây và 6 giây cho TTC.

**Đoạn cuối clip dễ bị hỏi.** Mức chuyển sang CAO khi TTC xuống dưới 3 giây trong lúc xác suất còn trên ngưỡng. Vài frame cuối, xác suất tụt còn 0,42, dưới ngưỡng 0,57, mà web vẫn hiện CAO. Có hai lý do:

- Xác suất tụt khi người đã đi sang mép trái ảnh. GRU chỉ học các chuỗi trước lúc băng qua, nên hay cho xác suất thấp khi người đã đi gần xong.
- Mức hiển thị là trung vị của các mức trong khoảng 1/3 giây gần nhất, để màu khung không nhấp nháy. Vì vậy mức đổi chậm hơn xác suất một chút.

Web lỗi thì mở `Video_demo_du_phong.mp4` (74 giây).

**Thầy có thể hỏi: ngưỡng 0,57 ở đâu ra?** Chọn trên validation, là mức cho F1 tốt nhất. Dự đoán "sẽ qua" khi xác suất từ 0,57 trở lên.

## Trang 12. Hạn chế và hướng phát triển

**Ý chính:** nói thẳng điểm yếu, rồi nối mỗi điểm yếu với một hướng khắc phục.

- **67%:** khi xe gần dừng (dưới 5 km/h), trong số chuỗi không băng qua có 67% bị báo nhầm. Box đứng yên thì mô hình tưởng người sắp qua.
- **49%:** khi xe đang chạy, trong số chuỗi băng qua có 49% bị bỏ sót. Đây là lỗi nguy hiểm nhất.
- Cả hai có chung một lý do: mô hình dựa vào chuyển động của xe hơn là hành vi của người.
- **0,672:** AUC khi đem sang bộ dữ liệu JAAD, so với 0,867 trên PIE. Mô hình chưa dùng được ở mọi nơi.

| Điểm yếu | Hướng khắc phục |
|---|---|
| Không biết người đang nhìn hay quay đi đâu | Thêm tư thế và hướng nhìn |
| Lẫn chuyển động của xe với của người | Đưa chuyển động nền vào GRU |
| Kém khi sang nơi khác | Thêm video Việt Nam (mới có 28 video, 132 người) |

## Trang 13. Cảm ơn

Cảm ơn, mời thầy và các bạn đặt câu hỏi. Người xem quét mã QR hoặc mở [link web](https://canh-bao-nguoi-di-bo.ashypond-893aeb1e.eastasia.azurecontainerapps.io) để dùng thử.

Web tự tắt khi không có ai dùng, nên lần mở đầu phải chờ. Mở thử link vài phút trước khi trình bày.

---

## Những con số nên thuộc

| Con số | Là gì |
|---|---|
| 795 / 222 / 636 | Số người ở train / validation / test |
| 0,930 và 0,931 | AUC test cao nhất: Random Forest chỉ box, Logistic Regression có tốc độ |
| 0,913 | AUC test của GRU đang dùng trên web |
| 0,867 → 0,672 | AUC của GRU trên PIE và khi sang JAAD |
| 66% | Mức cảnh báo đúng trên 6 video Việt Nam mới |
| 67% và 49% | Báo nhầm khi xe gần dừng, bỏ sót khi xe đang chạy |

## Bốn điều không nên nói

- "Mô hình của nhóm tốt nhất" hoặc "Random Forest tốt hơn GRU". Bootstrap chưa cho phép kết luận.
- "Độ chính xác ở Việt Nam là 85%". Đó là trên video đã dùng khi xây dựng hệ thống.
- "Hệ thống dự đoán được va chạm". Mức rủi ro là ước lượng theo luật, không có dữ liệu va chạm để kiểm chứng.
- "Nhóm tự huấn luyện YOLO". Nhóm dùng bản có sẵn.

Câu hỏi khó hơn: [câu hỏi của Hải](4_Cau_hoi_giang_vien.md), [câu hỏi chung](../nhom/Cau_hoi_chung.md). Cần biểu đồ để trả lời thì mở [slide phụ lục](../slide/Slide_phu_luc.pptx).
