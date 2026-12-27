# GRU

## 1. Vì sao cần mô hình đọc chuỗi

Mỗi người đi bộ là 16 frame liên tiếp, mỗi frame có 8 số: tâm x, tâm y, rộng, cao, và mức thay đổi của 4 số đó so với frame đầu. Một frame chỉ cho biết người đó đang ở đâu; cả chuỗi mới cho biết vị trí thay đổi thế nào.

Logistic Regression và Random Forest trải chuỗi thành 128 số và không biết số nào đến trước. GRU đọc lần lượt từng frame theo đúng thứ tự.

## 2. RNN và điểm yếu

RNN giữ một "trí nhớ" `h`, cập nhật sau mỗi frame:

```text
h_t = tanh(W·x_t + U·h_(t-1))
```

Khi huấn luyện, gradient truyền ngược từ frame 16 về frame 1 phải nhân qua từng bước. Nếu mỗi bước nhân với 0,5 thì sau 16 bước chỉ còn khoảng 0,000015. Các frame đầu gần như không ảnh hưởng đến việc học. Đó là **triệt tiêu gradient** (vanishing gradient).

## 3. GRU thêm hai cổng

Cổng là các số từ 0 đến 1 do mô hình tự học. `σ` là hàm sigmoid, `⊙` là nhân từng phần tử.

```text
r   = σ(W_r·x_t + U_r·h_(t-1))         cổng đặt lại (reset)
z   = σ(W_z·x_t + U_z·h_(t-1))         cổng cập nhật (update)
n   = tanh(W·x_t + r ⊙ (U·h_(t-1)))    trí nhớ mới đề xuất
h_t = (1 − z) ⊙ n + z ⊙ h_(t-1)        trí nhớ sau frame này
```

- **Cổng đặt lại `r`:** khi tạo đề xuất mới, dùng bao nhiêu trí nhớ cũ.
- **Cổng cập nhật `z`:** giữ bao nhiêu trí nhớ cũ. Gần 1 là giữ, gần 0 là thay mới.

**Ví dụ.** Trí nhớ cũ là 0,8, đề xuất mới là −0,5.

- `z = 0,9`: 0,1 × (−0,5) + 0,9 × 0,8 = **0,67**, gần như giữ nguyên.
- `z = 0,1`: 0,9 × (−0,5) + 0,1 × 0,8 = **−0,37**, gần như thay mới.

**Vì sao nhớ xa hơn?** Khi `z` gần 1, `h_t` gần bằng `h_(t-1)`, nên thông tin và gradient đi gần như thẳng qua nhiều bước. GRU giảm triệt tiêu gradient chứ không xóa hẳn.

> Một số tài liệu đổi vai trò của `z` và `1 − z`. Nhóm dùng quy ước của PyTorch trong toàn báo cáo.

## 4. GRU của nhóm

```text
16 frame × 8 số → GRU (128 nút ẩn, 1 tầng) → h_16 → dropout 0,5 → lớp tuyến tính → sigmoid → xác suất
```

Mô hình có khoảng 53.000 tham số. Bản dùng thêm tốc độ xe nhận 9 số mỗi frame và chỉ cần 32 nút ẩn. Code: lớp `CrossingGRU` trong `project/src/train_gru.py`.

## 5. Huấn luyện

1. **Hàm mất mát BCE:** đoán càng sai mà càng tự tin thì phạt càng nặng.
2. **Trọng số lớp:** 25% chuỗi train là "băng qua", nên lỗi trên lớp này được nhân khoảng 3 lần.
3. **Lan truyền ngược theo thời gian:** tính gradient ngược từ frame 16 về frame 1, rồi cập nhật trọng số bằng Adam.
4. **Dropout 0,5:** khi huấn luyện, tắt ngẫu nhiên một nửa số nút của `h_16` để mô hình không phụ thuộc vào vài nút. Khi dự đoán thì không tắt.
5. **Dừng sớm:** AUC validation không tăng sau 8 epoch thì dừng và lấy bản tốt nhất.

## 6. Kết quả tinh chỉnh

Nhóm thử 24 cấu hình, mỗi cấu hình 3 seed. Với đầu vào box, AUC validation tốt nhất là 0,866, trong khi cấu hình ban đầu đã đạt 0,867. Tinh chỉnh không giúp thêm, nên giới hạn nhiều khả năng nằm ở dữ liệu đầu vào hơn là ở tham số.

**Thử bỏ dropout** (cấu hình ban đầu, chỉ dùng box, 3 seed, cố ý không dừng sớm):

| Dropout | AUC validation ở epoch tốt nhất | AUC train ở epoch 20 | AUC validation ở epoch 20 |
|---|---|---|---|
| 0 | 0,866 ± 0,007 | 0,965 | 0,822 ± 0,011 |
| 0,3 | 0,867 ± 0,008 | 0,960 | 0,837 ± 0,004 |
| 0,5 | 0,866 ± 0,007 | 0,958 | 0,838 ± 0,003 |

![AUC train và validation khi không có dropout và khi dropout 0,5](../../../project/results/gru_dropout.png)

- **Overfitting thường bắt đầu sau khoảng epoch 3–5, tùy seed** (có seed đến epoch 9 hoặc 15 mới đạt điểm cao nhất): AUC train tiếp tục tăng, còn validation giảm dần.
- **Ở epoch tốt nhất, bỏ dropout không làm kém đi**, vì lúc đó mô hình chưa kịp học thuộc. Dừng sớm giữ lại đúng bản này.
- **Học tiếp đến epoch 20 thì bản không dropout có xu hướng giảm nhiều hơn.** Chạy lại trên Colab cũng vậy: 0,822 / 0,830 / 0,836 cho dropout 0 / 0,3 / 0,5, nhưng mức chênh chỉ nhỉnh hơn dao động giữa các seed (0,011). Vậy dừng sớm là cách chống overfitting chính, dropout là lớp bảo vệ thêm.

Bảng trên chạy trên máy; bản chạy trên Colab nằm trong `train_colab` mục 6. Chạy lại bằng `python src/gru_dropout.py`.

Các cách khác ngoài dừng sớm và dropout (L2, L1, mô hình nhỏ...) ở [bài Chống overfitting](07_Chong_overfitting.md).

## 7. Câu giảng viên có thể hỏi

| Câu hỏi | Ý chính |
|---|---|
| Sao không dùng LSTM? | GRU ít cổng và ít tham số hơn, chuỗi chỉ 16 bước. Nhóm chưa thử LSTM nên không nói GRU tốt hơn. |
| GRU có hơn Random Forest không? | Không. Trên test, chỉ dùng box: AUC 0,913 so với 0,930 của Random Forest. Có tốc độ xe thì GRU cao hơn: 0,925 so với 0,902. |
| Vì sao GRU không thắng khi chỉ dùng box? | Có thể do ít dữ liệu (795 người để train), chuỗi ngắn, và 4 số "thay đổi so với frame đầu" đã cho các mô hình khác biết sẵn chuyển động. |
| Dropout có thực sự cần không? | Khi đã dừng sớm thì gần như không khác (0,866 so với 0,867). Dropout chỉ giúp rõ khi học quá lâu. |
| Hạn chế lớn nhất? | Chỉ học đoạn trước lúc băng qua, nên xác suất tụt khi người đã ở giữa đường. |

## 8. Tự kiểm tra

1. RNN thường khó học từ các frame đầu vì sao?
2. Nếu `z = 1` ở mọi bước thì GRU cho ra kết quả gì?
3. Dropout có hoạt động lúc chạy demo web không?

<details><summary>Đáp án</summary>

1. Gradient phải nhân qua nhiều bước, mỗi bước thường nhỏ hơn 1, nên về đến frame đầu gần như bằng 0.
2. `h_t = h_(t-1)` ở mọi bước, nên trí nhớ giữ nguyên giá trị ban đầu (bằng 0). Mô hình bỏ qua toàn bộ đầu vào và ai cũng nhận cùng một xác suất.
3. Không. `model.eval()` tắt dropout, nên cùng đầu vào luôn cho cùng kết quả.

</details>
