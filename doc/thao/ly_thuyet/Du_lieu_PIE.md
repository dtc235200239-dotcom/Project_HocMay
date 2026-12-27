# Dữ liệu PIE và Logistic Regression: ghi chú của Thảo

Bổ sung cho bài [Logistic Regression](03_Logistic_Regression.md). Các kết quả ở đây đo trên **validation**, là bản chạy ngày 24/12 trước khi tinh chỉnh. Kết quả cuối xem [Nhận xét kết quả](../../nhom/Nhan_xet_ket_qua.md).

## 1. Ba file XML của PIE

[common.py](../../../project/src/common.py) ghép ba file của mỗi video:

| Thư mục trong `project/data/PIE/` | Nội dung | Nối bằng |
|---|---|---|
| `annotations/` | Box của từng người ở từng frame | `id` người và `frame` |
| `annotations_attributes/` | `crossing` (có băng qua không) và `crossing_point` (frame mốc) | `id` người |
| `annotations_vehicle/` | `OBD_speed`: tốc độ xe ở từng frame, km/h | `frame` |

**Ví dụ (`set01/video_0001`):** người `1_1_1` ở frame 1013 có box `[916.82, 793.32, 929.18, 847.11]`, `crossing="0"` và `crossing_point="1133"`.

**Nhãn:** `crossing = 1` là băng qua (1). `crossing = 0` là không băng qua (0). `crossing = -1`, tức là băng qua nhưng không liên quan đến xe, cũng tính là 0.

**Cắt chuỗi:** mỗi chuỗi 16 frame, kết thúc trước frame mốc 30–60 frame (1–2 giây). Hai chuỗi liền nhau của một người cách 6 frame nên mỗi người có khoảng 6 chuỗi. Người xuất hiện quá ngắn thì không có chuỗi nào.

## 2. Thống kê dữ liệu

| Tập | Set | Số người | Người băng qua | Người có chuỗi | Số chuỗi | Chuỗi nhãn 1 |
|---|---|---:|---:|---:|---:|---:|
| Train | 01, 02, 04 | 880 | 257 (29,2%) | 795 | 4.770 | 25,0% |
| Validation | 05, 06 | 243 | 55 (22,6%) | 222 | 1.332 | 20,3% |
| Test | 03 | 719 | 207 (28,8%) | 636 | 3.816 | 28,1% |
| **Tổng** | | **1.842** | **519 (28,2%)** | **1.653** | **9.918** | |

- **Đừng nhầm hai tỷ lệ:** 29% / 23% / 29% là tỷ lệ **người**, 25% / 20% / 28% là tỷ lệ **chuỗi**. Báo cáo phải ghi rõ tên cột.
- Có 11 chuỗi (0,11%) bị nhảy số frame.

## 3. Đặc trưng

| Tên | Ý nghĩa |
|---|---|
| `cx`, `cy` | Tâm box, chia cho chiều rộng và chiều cao ảnh |
| `w`, `h` | Chiều rộng và chiều cao box, chia cho kích thước ảnh |
| `d_cx`, `d_cy`, `d_w`, `d_h` | Mức thay đổi so với frame đầu của chuỗi |
| `speed` | Tốc độ xe, chỉ dùng ở bản "box + tốc độ" vì video tải lên web không có |

Logistic Regression không nhận chuỗi nên 16 frame được trải thành 16 × 8 = **128 số**, hoặc 16 × 9 = **144 số** khi có tốc độ xe.

## 4. Đọc kết quả bản đầu (C = 1, ngưỡng 0,5)

| Đầu vào | Accuracy | AUC | F1 | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Box | 0,742 | 0,826 | 0,553 | 0,427 | 0,785 |
| Box + tốc độ | 0,872 | 0,896 | 0,709 | 0,656 | 0,770 |

- **Chỉ dùng box:** cứ 10 lần báo "sắp băng qua" thì khoảng 4 lần đúng, nhưng tìm được 78,5% chuỗi băng qua. Cân bằng lớp làm mô hình nghiêng về phía không bỏ sót.
- **Thêm tốc độ xe:** báo nhầm giảm mạnh, còn tỷ lệ tìm được gần như giữ nguyên.
- Số trên máy khác có thể lệch khoảng 0,001.

## 5. Tính trọng số lớp bằng tay

Công thức của `class_weight="balanced"`: `w = N / (2 × N_lớp)`. Tập train có 4.770 chuỗi, khoảng 1.193 chuỗi nhãn 1 và 3.577 chuỗi nhãn 0:

- Lớp băng qua: 4.770 / (2 × 1.193) ≈ **2,00**
- Lớp không băng qua: 4.770 / (2 × 3.577) ≈ **0,67**

Vậy sai một chuỗi băng qua bị phạt nặng gấp khoảng 3 lần.

## 6. File JSON mà web đọc

```json
{"fps": 29.97, "width": 1920, "height": 1080, "n_frames": 210,
 "records": [{"frame": 26, "id": 2, "box": [1266.8, 624.1, 1293.4, 688.8],
              "prob": 0.991, "ttc": 4.79, "risk": "TRUNG BÌNH"}]}
```

- Đây là các trường chính. Bản hiện tại có thêm lúc xe dừng và khoảng cách ước lượng.
- Đổi frame ra giây: `frame / fps`.
- Dòng đầu tiên thường không phải frame 0, vì phải đủ 16 frame mới dự đoán được.
- `ttc` là `null` khi người không tiến lại gần; web hiện dấu gạch.

## Tài liệu tham khảo

Rasouli, A., Kotseruba, I., Kunic, T., & Tsotsos, J. K. (2019). *PIE: A Large-Scale Dataset and Models for Pedestrian Intention Estimation and Trajectory Prediction.* ICCV 2019.
