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

Người **đáng chú ý** là người sắp băng qua (xác suất từ 0,573) *hoặc* có tâm box ở giữa ảnh (30–70% chiều rộng).

| Mức | Điều kiện |
|---|---|
| CAO | Đáng chú ý và TTC ≤ 3 giây |
| TRUNG BÌNH | Đáng chú ý và (đủ gần* hoặc TTC ≤ 6 giây) |
| THẤP | Còn lại |

"Đủ gần" là box cao từ 7% chiều rộng ảnh, khoảng 134 px với ảnh 1920 px.

\* Người chỉ ở giữa ảnh mà xác suất dưới 0,573 thì "đủ gần" phải kèm **đang dịch ngang**: trong 16 frame, tâm box dịch ít nhất 10% chiều cao box. Nhờ vậy người đứng yên giữa ảnh ít bị cảnh báo thừa: tỷ lệ TRUNG BÌNH của người không băng qua giảm từ 51% xuống 48%, còn tỷ lệ bỏ sót gần như không đổi. Bảng so sánh các cách khác ở [Phân tích ca sai và luật rủi ro](../Phan_tich_loi_va_rui_ro.md).

**Vì sao xét cả vị trí?** GRU chỉ học đoạn trước lúc băng qua, nên khi người đã ở giữa đường, xác suất thường tụt. Trên nhãn JAAD, luật cũ báo THẤP cho 32% trường hợp đang băng qua ở giữa đường; thêm điều kiện vị trí và độ gần thì còn 13%.

## 4. Điều bắt buộc phải nói khi trình bày

- Các ngưỡng 3 giây, 6 giây, 30–70%, 7% và 10% do nhóm đặt, không phải học từ dữ liệu.
- Không có nhãn va chạm thật nên **không thể** tính độ chính xác của điểm rủi ro.
- Kết quả chỉ là ước lượng, không dùng để điều khiển xe.

## 5. Tự kiểm tra

1. Box cao 200 px, tăng 50 px mỗi giây. TTC bằng bao nhiêu? Người này đứng ở lề, xác suất 0,2 thì mức rủi ro là gì?
2. Box nhỏ dần thì TTC bằng bao nhiêu?

<details><summary>Đáp án</summary>

1. 200 / 50 = 4 giây. Ở lề và xác suất dưới 0,573 nên không đáng chú ý: mức THẤP.
2. Không có TTC, vì người và xe đang xa nhau ra. Trong JSON giá trị là `null`.

</details>
