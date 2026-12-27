# Chống overfitting: ngoài dừng sớm còn cách nào?

Số trang trong bài là trang của *Giáo trình Học máy* (TS. Trần Quang Quý chủ biên, NXB Đại học Thái Nguyên, 2026).

## 1. Tóm tắt

- Nhóm thử các cách của giáo trình trên GRU. **L2 với λ = 0,01 là phương án hợp nhất** nếu không muốn dựa hẳn vào dừng sớm.
- Chưa cách nào cho AUC cao hơn bản có dừng sớm. Vì vậy nên nói "L2 giúp mô hình ổn định hơn", không nói "L2 tốt hơn dừng sớm".
- Mô hình trên web giữ nguyên, vì kết quả test đã chốt từ 24/12.

## 2. Overfitting là gì, nhận ra bằng cách nào

Mô hình học quá sát tập train, gồm cả nhiễu, nên điểm train cao mà điểm trên dữ liệu mới giảm (trang 32). Theo cách nói thiên lệch và phương sai, đó là **phương sai cao** (trang 34).

GRU trên web, nếu cứ học đủ 20 epoch: AUC train lên 0,984, còn validation tụt từ 0,866 xuống 0,800. Hai đường tách nhau là dấu hiệu overfitting.

## 3. "Dừng sớm" không phải là dừng chương trình

Sau mỗi epoch, nhóm đo AUC trên validation và nhớ lại bản tốt nhất. Sau 8 epoch liền không tốt hơn thì kết thúc huấn luyện và **lấy lại bản tốt nhất đó**.

Giáo trình không có mục riêng về dừng sớm, nhưng có hai ý tương tự ở cây quyết định:

- Điều kiện dừng: ngừng chia cây trước khi cây quá sâu (trang 141).
- Cắt tỉa: chỉ giữ thay đổi không làm giảm độ chính xác trên tập kiểm định (trang 142).

**Điểm yếu của dừng sớm:**

- Phụ thuộc vào tập validation, mà validation chỉ có 222 người.
- Chọn epoch cao nhất trên chính validation nên điểm hơi lạc quan.
- Không sửa nguyên nhân: mô hình vẫn đủ sức học thuộc train, chỉ là được dừng kịp lúc.

## 4. Các cách theo giáo trình

| Cách | Trang | Ý tưởng | Nhóm áp dụng ở đâu |
|---|---|---|---|
| Đơn giản hóa mô hình | 32 | Ít tham số thì khó học thuộc | Thử GRU 16 nút ẩn |
| Thêm dữ liệu | 32 | Nhiều ví dụ thì nhiễu bớt ảnh hưởng | Thử lật trái phải; đã thử thêm JAAD |
| Điều chuẩn L2 (Ridge, weight decay) | 86, 168 | Phạt tổng bình phương trọng số | Logistic Regression; GRU có sẵn λ = 0,0001 |
| Điều chuẩn L1 (Lasso) | 86–87 | Phạt tổng trị tuyệt đối, có thể đưa trọng số về 0 | Thử trên GRU |
| Lựa chọn đặc trưng | 46, 58 | Bỏ đặc trưng ít quan trọng | Thử giữ 4 trong 8 đặc trưng |
| Điều kiện dừng, cắt tỉa cây | 141–142 | Không cho cây quá sâu | Random Forest: mỗi lá ít nhất 100 mẫu |
| Kết hợp nhiều mô hình | 36, 251 | Lấy trung bình để giảm phương sai | Random Forest; thử gộp 3 GRU |

**Dropout** không có trong giáo trình: khi huấn luyện, tắt ngẫu nhiên một phần số nút.

**Batch Normalization và gradient clipping** (trang 235) dùng để quá trình học ổn định, không phải cách chính chống overfitting. Đừng xếp chúng vào danh sách này.

### L2 hoạt động thế nào

```text
Mất mát mới = BCE + λ × (tổng bình phương các trọng số)
```

Muốn trọng số lớn, mô hình phải "trả giá". Trọng số chỉ lớn khi nó thật sự giúp giảm BCE, nên mô hình khó uốn theo từng điểm nhiễu.

λ quyết định mức phạt. Chạy thử 1 seed, đủ 20 epoch:

| λ | AUC train | AUC validation | Nhận xét |
|---|---|---|---|
| 0 | 0,961 | 0,839 | Chênh nhiều: quá khớp |
| 0,0001 | 0,960 | 0,837 | Gần như không có tác dụng |
| 0,001 | 0,952 | 0,836 | Vẫn yếu |
| **0,01** | 0,929 | **0,847** | Chênh ít hơn, validation cao nhất |
| 0,1 | 0,805 | 0,829 | Train cũng thấp: bắt đầu dưới khớp |
| 1 | 0,500 | 0,500 | Trọng số bị ép gần 0, mô hình đoán bừa |

Bảng này trả lời câu hỏi ôn tập trang 89: λ rất nhỏ thì như không điều chuẩn, λ rất lớn thì dưới khớp.

## 5. Kết quả thử trên GRU

Chỉ dùng box, 3 seed, đủ 20 epoch và **cố ý không dừng sớm**. Đo trên train và validation, không dùng test.

- **Epoch tốt nhất:** bản mà dừng sớm sẽ giữ.
- **Epoch 20:** điểm khi không có dừng sớm. Đây là cột cho biết cách đó tự chống overfitting được đến đâu.

| Cách | Validation, epoch tốt nhất | Train, epoch 20 | Validation, epoch 20 | Chênh |
|---|---|---|---|---|
| Không dùng cách nào | 0,867 ± 0,007 | 0,966 | 0,823 ± 0,012 | 0,143 |
| Bản trên web (128 nút, dropout 0,5, L2 0,0001) | 0,866 ± 0,001 | 0,984 | 0,800 ± 0,017 | 0,184 |
| Cấu hình ban đầu (64 nút, dropout 0,3, L2 0,0001) | 0,867 ± 0,008 | 0,960 | 0,837 ± 0,004 | 0,122 |
| Dropout 0,5 | 0,866 ± 0,007 | 0,958 | 0,838 ± 0,002 | 0,120 |
| L2 0,001 | 0,863 ± 0,006 | 0,955 | 0,830 ± 0,007 | 0,125 |
| **L2 0,01** | 0,863 ± 0,008 | 0,928 | **0,849 ± 0,003** | 0,080 |
| L1 0,0001 | 0,860 ± 0,004 | 0,951 | 0,834 ± 0,001 | 0,118 |
| **L1 0,001** | 0,858 ± 0,003 | 0,917 | **0,853 ± 0,003** | 0,063 |
| Mô hình nhỏ: 16 nút | 0,860 ± 0,002 | 0,937 | 0,847 ± 0,004 | 0,090 |
| Chỉ giữ 4 đặc trưng | 0,854 ± 0,007 | 0,942 | 0,840 ± 0,011 | 0,102 |
| Lật trái phải | 0,861 ± 0,001 | 0,942 | 0,828 ± 0,005 | 0,114 |
| 16 nút + lật + L2 0,001 | 0,856 ± 0,007 | 0,920 | 0,851 ± 0,009 | 0,068 |

![AUC train và validation của bốn cách](../../../project/results/gru_overfit.png)

Bảng trên chạy trên máy. Chạy lại trên Colab (27/12), chín cách không dùng dropout cho cùng số; ba cách có dropout lệch nhẹ vì GPU tắt ngẫu nhiên các nút khác đi. Ở epoch 20, bản trên web đạt 0,801, cấu hình ban đầu 0,830, dropout 0,5 đạt 0,836.

**Đọc kết quả**

1. **L1 0,001, L2 0,01 và mô hình nhỏ có tác dụng rõ nhất.** Không dừng sớm mà vẫn giữ được 0,847–0,853, trong khi không dùng gì chỉ còn 0,823.
2. **Mô hình lớn mà điều chuẩn yếu thì overfitting nặng nhất.** Bản trên web tụt xuống 0,800 nếu học đủ 20 epoch. Nó đạt 0,866 là nhờ dừng sớm.
3. **Dừng sớm vẫn cho điểm cao nhất** (0,866–0,867). Các cách khác chỉ tiến gần lại, và một phần chênh lệch là do dừng sớm được chọn epoch đẹp nhất trên validation.
4. **Lật trái phải gần như không giúp.** Bản đối xứng không thêm người mới, chỉ thêm biến thể của 795 người cũ.
5. **Kết hợp nhiều cách không hơn dùng một cách đủ mạnh.**
6. **Gộp 3 seed** giúp thêm chút ít, nhiều nhất là 0,014.

## 6. Phương án đề xuất

**Dừng sớm + L2 mạnh hơn (λ = 0,01).** Lý do chọn L2:

- Có trong giáo trình, giải thích được bằng công thức.
- Đường validation gần như nằm ngang, nên chọn lệch vài epoch cũng không mất nhiều điểm.
- Chỉ đổi một tham số, và Logistic Regression của nhóm cũng dùng L2.

L1 cho điểm nhỉnh hơn (0,853 so với 0,849) nhưng chênh chỉ cỡ dao động giữa các seed. L1 hợp hơn khi muốn loại bớt đặc trưng (trang 87).

**Vì sao chưa thay mô hình trên web?** Kết quả test đã chốt. Thử thêm nhiều cách rồi quay lại chọn theo test là dùng test để chỉnh mô hình, trái với nguyên tắc ở trang 14. Nếu làm tiếp, cần chọn cấu hình mới trên validation rồi đánh giá trên một tập chưa dùng.

## 7. Câu giảng viên có thể hỏi

| Câu hỏi | Ý chính |
|---|---|
| Ngoài dừng sớm em còn cách nào? | L2, L1, giảm số nút, thêm dữ liệu, lựa chọn đặc trưng, dropout. Đã thử hết; L2 0,01 hợp nhất. |
| Dừng sớm có nhược điểm gì? | Phụ thuộc tập validation nhỏ, điểm hơi lạc quan, không giảm độ phức tạp của mô hình. |
| Bản trên web có bị overfitting không? | Nếu học đủ 20 epoch thì có, rất rõ (0,984 và 0,800). Bản được giữ là bản ở epoch tốt nhất, trước khi tụt. |
| Vì sao tinh chỉnh lại chọn mô hình 128 nút dễ overfitting? | Vì 24 cấu hình được so khi có dừng sớm, lúc đó 128 nút đạt 0,866, ngang các cấu hình khác. So không có dừng sớm thì mô hình nhỏ ổn định hơn. |
| Ridge khác Lasso thế nào? | Ridge phạt bình phương, làm trọng số nhỏ đều. Lasso phạt trị tuyệt đối, có thể đưa trọng số về đúng 0 nên chọn được đặc trưng. |
| λ chọn thế nào? | Thử vài mức, chọn theo validation. Không chọn theo train, vì train luôn thích λ = 0. |
| Weight decay và L2 có giống nhau không? | Với SGD thì tương đương. Với Adam thì không hẳn, vì Adam chia bước theo từng tham số. Nhóm dùng `weight_decay` của `torch.optim.Adam`, tức là cộng λ·w vào gradient. |
| Sao không thêm dữ liệu? | Đã thử thêm JAAD: AUC trên JAAD tăng nhưng chưa đủ chắc chắn. Lật trái phải thì gần như không giúp. Cần thêm **người mới**, không phải biến thể của người cũ. |
| Hết overfitting thì mô hình dùng tốt ở Việt Nam chưa? | Chưa. Đó là vấn đề dữ liệu không đại diện (trang 31), phải có thêm dữ liệu Việt Nam. |

## 8. Tự kiểm tra

1. Train 0,98 và validation 0,80 là quá khớp hay dưới khớp? Train 0,50 và validation 0,50 thì sao?
2. Tăng λ thì thiên lệch và phương sai thay đổi thế nào?
3. Vì sao không được chọn λ bằng tập test?

<details><summary>Đáp án</summary>

1. Trường hợp đầu là quá khớp. Trường hợp sau là dưới khớp: mô hình không học được gì.
2. Phương sai giảm, thiên lệch tăng. Cần tìm điểm cân bằng.
3. Vì khi đó test đã tham gia chọn mô hình, điểm test không còn là ước lượng khách quan cho dữ liệu mới.

</details>

Chạy lại: mở notebook [chong_overfitting_colab](https://colab.research.google.com/github/dtc235200239-dotcom/Project_HocMay/blob/main/project/notebooks/chong_overfitting_colab.ipynb), hoặc `python src/gru_overfit.py` (khoảng 6 phút).
