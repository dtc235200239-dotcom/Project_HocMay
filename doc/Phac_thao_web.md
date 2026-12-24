# Phác thảo web demo (một trang, Streamlit)

```text
+------------------------------------------------------------------+
| Dự đoán ý định băng qua đường của người đi bộ                    |
| (!) Kết quả chỉ là ước lượng, không dùng để điều khiển xe.       |
+------------------------------------------------------------------+
| 1. Tải video lên  [ Chọn file .mp4 ]                             |
|    Quay ngang, 5-15 giây, camera gắn trước xe      [ Xử lý ]     |
|    Tiến trình  [##############----------]  58%                   |
+----------------------------------+-------------------------------+
| 2. Video kết quả                 | 3. Bảng từng người            |
|                                  |  ID | p cao nhất | TTC nhỏ    |
|    khung xanh lá: THẤP           |     |            | nhất | mức |
|    khung vàng cam: TRUNG BÌNH    |  2  | 0,99 | 1,9 s | CAO      |
|    khung đỏ: CAO                 |  5  | 0,41 | -     | THẤP     |
|    khung xám: chưa đủ 16 frame   |                               |
+----------------------------------+-------------------------------+
| 4. Xác suất băng qua theo thời gian   Chọn người: [ ID 2 v ]     |
|    1 |      ____----____                                         |
|    0 |_____/            \______   - - ngưỡng 0,573               |
|       0 giây                 7 giây                              |
+------------------------------------------------------------------+
```

(Số trong hình chỉ để minh họa.)

| Phần | Lấy dữ liệu từ | Thành phần Streamlit |
|---|---|---|
| Tải video | File người dùng chọn | `st.file_uploader` |
| Tiến trình | `run_pipeline(..., progress=...)` | `st.progress` |
| Video kết quả | File `.mp4` mà `run_pipeline()` trả về | `st.video` |
| Bảng từng người | `records` trong JSON, gộp theo `id` | `st.dataframe` |
| Biểu đồ | `frame / fps` và `prob` trong JSON | `st.line_chart` |

## Trường hợp cần xử lý

- Sai định dạng hoặc file hỏng: báo lỗi dễ hiểu, `run_pipeline()` ném `ValueError`.
- Không có người nào đủ 16 frame: `records` rỗng, hiện "Không tìm thấy người đi bộ".
- `ttc` bằng `null`: hiện "-", không hiện 0.
- Video dài hơn 15 giây: báo trước là xử lý lâu.
