# Random Forest

## 1. Cây quyết định và chỉ số Gini

Cây quyết định là chuỗi câu hỏi có/không, ví dụ "thay đổi tâm x có nhỏ hơn 0,01 không?". Ở mỗi nút, cây thử nhiều câu hỏi và chọn câu làm hai nhánh **thuần** nhất.

Độ lẫn lộn đo bằng Gini, với `p_k` là tỷ lệ lớp k trong nút:

```text
Gini = 1 − Σ (p_k)²
```

| Nút chứa | Gini |
|---|---|
| 100% một lớp | 0 (thuần) |
| 90% / 10% | 1 − (0,81 + 0,01) = 0,18 |
| 50% / 50% | 1 − (0,25 + 0,25) = 0,5 (lẫn nhất với 2 lớp) |

**Ví dụ:** nút có 50/50 (Gini 0,5) tách thành hai nhánh bằng nhau, mỗi nhánh 90/10 (Gini 0,18). Mức giảm Gini là 0,5 − 0,18 = 0,32.

Một cây để mọc tự do sẽ thuộc lòng train, tức là overfitting.

## 2. Vì sao nhiều cây tốt hơn một cây

Random Forest tạo các cây **khác nhau** bằng hai cách ngẫu nhiên:

1. **Bagging:** mỗi cây học trên một mẫu lấy ngẫu nhiên có hoàn lại từ train.
2. **Chọn đặc trưng ngẫu nhiên:** mỗi nút chỉ xét một phần đặc trưng (khoảng √128 ≈ 11 trong 128).

Dự đoán cuối là trung bình của mọi cây. Lỗi ngẫu nhiên của từng cây bù trừ nhau. Nếu các cây giống hệt nhau thì lấy trung bình không có ích, nên mới cần sự ngẫu nhiên.

## 3. Các tham số nhóm đã tinh chỉnh

| Tham số | Ý nghĩa | Kết quả với đầu vào box |
|---|---|---|
| Số cây | Nhiều hơn thì ổn định hơn | Từ 100 lên 500 cây, AUC đổi nhiều nhất khoảng 0,005; ở cấu hình tốt nhất chỉ khoảng 0,001 |
| Độ sâu tối đa | Cây nông thì đơn giản hơn | Không giới hạn |
| Số mẫu tối thiểu mỗi lá | Lá lớn thì cây đơn giản hơn | **100**, ảnh hưởng mạnh nhất |

Cấu hình tốt nhất sau tinh chỉnh trên validation:

| Đầu vào | Cấu hình | Accuracy | AUC | F1 |
|---|---|---:|---:|---:|
| Box | 300 cây, không giới hạn độ sâu, tối thiểu 100 mẫu lá | 0,852 | 0,872 | 0,664 |
| Box + tốc độ | 500 cây, độ sâu 6, tối thiểu 1 mẫu lá | 0,870 | 0,877 | 0,689 |

Overfitting nhìn thấy trực tiếp (500 cây, không giới hạn độ sâu):

| Mẫu mỗi lá | AUC train | AUC validation |
|---|---|---|
| 1 | 1,000 | 0,838 |
| 20 | 0,981 | 0,855 |
| 100 | 0,928 | **0,872** |
| 200 | 0,898 | 0,862 (bắt đầu quá đơn giản, underfitting) |

## 4. Độ quan trọng của đặc trưng

- **Gini:** cộng mức giảm Gini do đặc trưng đó tạo ra ở mọi nút của mọi cây. Tính nhanh nhưng dựa trên train.
- **Hoán vị:** xáo trộn một đặc trưng trên validation rồi xem AUC giảm bao nhiêu. Giảm nhiều là quan trọng.

Kết quả hoán vị:

| Đầu vào | Quan trọng nhất |
|---|---|
| box | Thay đổi tâm x (0,130), thay đổi chiều cao (0,087) |
| box + tốc độ | Tốc độ xe (0,181), thay đổi tâm x (0,032) |

**Cẩn thận khi giải thích "thay đổi tâm x".** Nó *không* có nghĩa là mô hình thấy người đi ngang. Người băng qua thường có box dịch ngang **ít** (trung vị trên validation: 12 px, so với 62 px ở nhóm không băng qua; trên train: 19 px so với 65 px), vì xe đang chậm hoặc dừng. Đặc trưng này chủ yếu phản ánh chuyển động của xe. Khi thêm tốc độ xe, nó mất phần lớn vai trò, khớp với cách giải thích đó.

**Đặc trưng gần 0 chưa chắc vô dụng:** các đặc trưng liên quan nhau, xáo trộn một cái thì mô hình vẫn dùng được cái khác.

## 5. Câu giảng viên có thể hỏi

| Câu hỏi | Ý chính |
|---|---|
| RF có hiểu thứ tự thời gian không? | Không trực tiếp. Nó xem 128 cột ngang hàng nhau, nhưng các cột "thay đổi so với frame đầu" đã chứa thông tin chuyển động. |
| Có cần chuẩn hóa không? | Không, vì cây chỉ so sánh từng đặc trưng với một ngưỡng. |
| Vì sao lá phải lớn đến 100? | Mỗi người có khoảng 6 chuỗi gần giống nhau, lá nhỏ dễ thuộc lòng từng người. Đây là cách giải thích hợp lý, nhóm chưa thử nghiệm riêng. |

## 6. Tự kiểm tra

1. Tính Gini của nút có 70% / 30%.
2. Thêm cây có làm Random Forest overfitting nặng hơn không?
3. Hai cách tính độ quan trọng khác nhau ở điểm nào?

<details><summary>Đáp án</summary>

1. 1 − (0,49 + 0,09) = 0,42.
2. Gần như không. Thêm cây chủ yếu làm kết quả ổn định hơn. Độ phức tạp của từng cây (độ sâu, cỡ lá) mới gây overfitting.
3. Gini tính từ các lần chia nhánh trên train; hoán vị đo ảnh hưởng thật lên điểm số trên validation.

</details>
