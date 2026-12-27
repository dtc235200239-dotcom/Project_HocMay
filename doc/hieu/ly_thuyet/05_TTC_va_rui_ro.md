# TTC và điểm rủi ro

## 1. Công thức

TTC (time to collision) là thời gian ước lượng đến khi va chạm nếu mọi thứ giữ nguyên:

```text
TTC ≈ h / (Δh / Δt)
```

`h` là chiều cao box, `Δh/Δt` là tốc độ tăng chiều cao. Chỉ tính khi `Δh > 0`, tức là box đang to lên.

**Vì sao không cần biết khoảng cách thật?** Vật ở khoảng cách `Z` có chiều cao trên ảnh `h = f·H / Z` (`f` là tiêu cự, `H` là chiều cao thật). Nếu lại gần với tốc độ `v` không đổi thì `Δh/Δt = h·v / Z`. Lấy `h` chia cho nó được `Z / v`, đúng bằng thời gian đến khi chạm. `f` và `H` tự triệt tiêu.

**Ví dụ (người 3_3_326):** cao 335 px, tăng khoảng 63 px mỗi giây, nên TTC ≈ 335 / 63 ≈ 5,3 giây.

Trong code, nhóm khớp một đường thẳng qua cả 16 chiều cao thay vì chỉ lấy frame đầu và cuối, để ít nhiễu hơn.

## 2. Khi nào TTC sai

- Xe hoặc người đổi tốc độ, vì công thức giả định tốc độ không đổi.
- Box bị cắt ở mép ảnh hoặc bị che, nên chiều cao đo được không đúng.
- Người cúi xuống hoặc đổi tư thế.
- Box của YOLO rung vài pixel, nhất là khi người ở xa.
- Người ở lề đường: TTC ngắn không có nghĩa là sẽ va chạm, vì xe có thể đi ngang qua bên cạnh.

Ý cuối là lý do phải kết hợp TTC với xác suất băng qua và vị trí.

## 3. Luật rủi ro của nhóm

Người **đáng chú ý** là người thuộc một trong hai nhóm:

- **Sắp băng qua:** xác suất từ 0,573 và không đứng ở sát mép ảnh. Người có tâm box trong 15% ngoài cùng bên trái hoặc phải chỉ được tính khi **đang đi vào phía giữa** (tâm box dịch vào ít nhất 5% chiều cao box trong 16 frame).
- **Ở giữa đường xe đi:** tâm box trong khoảng 30–70% chiều rộng ảnh.

| Mức | Điều kiện |
|---|---|
| CAO | Đáng chú ý và TTC ≤ 3 giây |
| TRUNG BÌNH | Đáng chú ý và (đủ gần kèm đang dịch ngang, hoặc TTC ≤ 6 giây) |
| THẤP | Còn lại |

"Đủ gần" là box cao từ 7% chiều rộng ảnh, khoảng 134 px với ảnh 1920 px. "Đang dịch ngang" là tâm box dịch ít nhất 10% chiều cao box trong 16 frame.

**Trước khi tính mức,** hệ thống bỏ qua người đi xe máy (`rider.py`) và ID chỉ dự đoán được 1 frame.

**Sau khi tính mức,** `alert_filter.py` xem lại từng cảnh báo để bớt báo thừa. Nó đo cảnh nền để biết xe dừng hay chạy và người có đi thật không, rồi chỉ hạ mức, không nâng mức:

- Mô hình lọc cho rằng gần như chắc chắn không băng qua: về THẤP.
- Xe dừng và người đứng yên: về THẤP.
- Người lệch hơn 7 m sang bên mà không đi vào: về THẤP.
- Người đứng yên ở hai bên hoặc ở rất xa: tối đa TRUNG BÌNH.

**Vì sao có hai điều kiện dịch ngang và mép ảnh?** Người đứng yên ở lề hay bị báo thừa, vì GRU cho họ xác suất cao. Số liệu và cái giá phải trả ở [Phân tích ca sai và luật rủi ro](../../kien/5_Phan_tich_ca_sai.md).

**Vì sao xét cả vị trí?** GRU chỉ học đoạn trước lúc băng qua, nên khi người đã ở giữa đường, xác suất thường tụt. Trên nhãn JAAD, luật chưa xét vị trí báo THẤP cho 32% trường hợp đang băng qua ở giữa đường; thêm vị trí và độ gần thì còn 13%.

## 4. Điều bắt buộc phải nói khi trình bày

- Các ngưỡng của luật (3 giây, 6 giây, 30–70%, 7%, 7 m...) do nhóm đặt, không phải học từ dữ liệu.
- Không có nhãn va chạm thật nên **không thể** tính độ chính xác của điểm rủi ro.
- Kết quả chỉ là ước lượng, không dùng để điều khiển xe.

## 5. Tự kiểm tra

1. Box cao 200 px, tăng 50 px mỗi giây. TTC bằng bao nhiêu? Người này đứng ở lề, xác suất 0,2 thì mức rủi ro là gì?
2. Box nhỏ dần thì TTC bằng bao nhiêu?

<details><summary>Đáp án</summary>

1. 200 / 50 = 4 giây. Ở lề và xác suất dưới 0,573 nên không đáng chú ý: mức THẤP.
2. Không có TTC, vì người và xe đang xa nhau ra. Trong JSON giá trị là `null`.

</details>
