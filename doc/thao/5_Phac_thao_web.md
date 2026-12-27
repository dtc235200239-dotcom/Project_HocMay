# Phác thảo web demo

Bản vẽ ban đầu ngày 24/12, giữ lại để đưa vào phần thiết kế của báo cáo. Web hiện tại đã chuyển ô tải video sang thanh bên và thêm cột khoảng cách. Số trong hình chỉ để minh họa.

```text
+------------------------------------------------------------------+
| Dự đoán ý định băng qua đường của người đi bộ                    |
| (!) Kết quả chỉ là ước lượng, không dùng để điều khiển xe.       |
+------------------------------------------------------------------+
| 1. Tải video lên  [ Chọn file .mp4 ]               [ Xử lý ]     |
|    Tiến trình  [##############----------]  58%                   |
+----------------------------------+-------------------------------+
| 2. Video kết quả                 | 3. Bảng từng người            |
|    khung xanh lá: THẤP           |  ID | Xác suất | TTC  | Mức   |
|    khung vàng cam: TRUNG BÌNH    |  2  | 0,99     | 1,9  | CAO   |
|    khung đỏ: CAO                 |  5  | 0,41     | -    | THẤP  |
|    khung xám: chưa đủ 16 frame   |                               |
+----------------------------------+-------------------------------+
| 4. Xác suất băng qua theo thời gian   Chọn người: [ ID 2 v ]     |
|    1 |      ____----____                                         |
|    0 |_____/            \______   - - ngưỡng 0,573               |
|       0 giây                 7 giây                              |
+------------------------------------------------------------------+
```

Bảng và biểu đồ lấy từ file JSON mà `run_pipeline()` trả về. Người không tiến lại gần có `ttc` bằng `null` thì hiện "-", không hiện 0.
