# Logistic Regression

## 1. Từ điểm số đến xác suất

Mô hình cộng các đặc trưng theo trọng số, rồi dùng hàm sigmoid ép kết quả về khoảng 0 đến 1:

```text
điểm = w·x + b
p    = σ(điểm) = 1 / (1 + e^(−điểm))
```

| Điểm | −2 | 0 | 2 |
|---|---|---|---|
| Xác suất | 0,12 | 0,50 | 0,88 |

- **Hệ số dương:** đặc trưng tăng thì xác suất băng qua tăng.
- **Hệ số âm:** đặc trưng tăng thì xác suất giảm.

Đây là mô hình **tuyến tính**: ranh giới giữa hai lớp là một mặt phẳng. Nó không tự học được quy tắc kiểu "nếu A *và* B thì...".

## 2. Hàm mất mát BCE

```text
L = −[y·log(p) + (1 − y)·log(1 − p)]
```

Với người thực sự băng qua (`y = 1`): đoán 0,9 thì mất mát 0,105; đoán 0,1 thì 2,303. Sai mà tự tin bị phạt nặng hơn nhiều.

**Gradient descent:** tính hướng làm mất mát tăng nhanh nhất rồi bước ngược lại, lặp đến khi không giảm nữa. Với Logistic Regression, hàm mất mát là hàm lồi nên không bị kẹt ở cực tiểu địa phương. (scikit-learn dùng thuật toán L-BFGS, cùng ý tưởng nhưng hội tụ nhanh hơn.)

## 3. Điều chuẩn L2 và hệ số C

L2 cộng thêm vào mất mát một khoản phạt tỷ lệ với tổng bình phương hệ số, buộc các hệ số nhỏ lại và giảm overfitting. Trong scikit-learn, **C ngược chiều với độ mạnh**: C nhỏ là điều chuẩn mạnh.

| Đầu vào | C tốt nhất | AUC validation: C = 1 → tốt nhất |
|---|---|---|
| box | 0,003 | 0,827 → 0,835 |
| box + tốc độ | 1 | 0,896 (không đổi) |

Các frame liền nhau gần như trùng nhau, nên với đầu vào box, điều chuẩn mạnh giúp mô hình không bám vào khác biệt ngẫu nhiên giữa các frame.

## 4. Vì sao phải chuẩn hóa

Chuẩn hóa: trừ trung bình, chia độ lệch chuẩn, để mọi đặc trưng cùng thang đo. Tốc độ xe có thể là 40, còn tâm x chỉ từ 0 đến 1. Không chuẩn hóa thì L2 phạt các đặc trưng không công bằng, việc tối ưu chậm, và không thể so sánh hệ số với nhau.

Trung bình và độ lệch chuẩn chỉ tính **trên train**. Tính trên cả test là rò rỉ dữ liệu.

## 5. Vì sao phải cân bằng lớp

Chỉ 25% chuỗi train là "băng qua". Không xử lý thì mô hình thiên về đoán "không". `class_weight="balanced"` tăng trọng số cho lớp ít hơn (khoảng 3 lần so với lớp kia).

Cái giá phải trả: xác suất bị đẩy cao lên, nên không đọc 0,8 là "đúng 80% khả năng băng qua ngoài đời".

## 6. Hệ số của nhóm nói gì

Tổng hệ số qua 16 frame, đầu vào box + tốc độ:

| Đặc trưng | Tổng hệ số | Ý nghĩa |
|---|---|---|
| Tốc độ xe | −2,24 | Xe càng nhanh, càng ít khả năng "băng qua" |
| Chiều cao box | −1,06 | Box cao hơn thì điểm giảm, khi các đặc trưng khác giữ nguyên |
| Thay đổi chiều cao | −0,91 | Box lớn nhanh (xe đang lao tới) thì điểm giảm |

Đừng diễn giải hệ số của từng frame riêng lẻ: các frame gần trùng nhau nên từng hệ số không ổn định.

**Vì sao mô hình đơn giản nhất lại có AUC cao nhất khi có tốc độ xe (test: 0,931)?** Một cách giải thích: liên hệ giữa tốc độ xe và nhãn đủ mạnh và gần tuyến tính, nên mô hình phức tạp không có nhiều lợi thế mà còn dễ overfitting. Đây là giả thuyết, nhóm chưa kiểm chứng riêng.

## 7. Tự kiểm tra

1. Điểm số bằng 0 thì xác suất bằng bao nhiêu?
2. Tăng C thì mô hình dễ hay khó overfitting hơn?
3. Hệ số của tốc độ xe âm. Có kết luận được "xe chạy chậm khiến người ta băng qua" không?

<details><summary>Đáp án</summary>

1. 0,5.
2. Dễ hơn, vì C lớn là điều chuẩn yếu.
3. Không. Đó chỉ là tương quan. Có thể ngược lại: tài xế thấy người sắp qua nên giảm tốc.

</details>
