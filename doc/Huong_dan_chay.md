# Dự đoán ý định băng qua đường của người đi bộ

Mô tả dự án và phân công: `Phan_cong_nhiem_vu_Hoc_may.docx`. Muốn học phần của mình, xem [Lộ trình tự học](Lo_trinh_tu_hoc.md).

## Cài đặt (chạy trong thư mục `project`, dùng Git Bash)

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## Giải nén annotation PIE

Ba file nén (41 MB) có sẵn trong repo, chỉ cần giải nén một lần:

```bash
cd data/PIE
for f in *.zip; do unzip -qo $f; done
cd ../..
```

## Chạy

```bash
python src/common.py      # đọc PIE, tạo chuỗi, in thống kê (chạy trước tiên)
python src/train_lr.py    # Logistic Regression
python src/train_rf.py    # Random Forest
python src/train_gru.py   # GRU
```

Các script hiện chỉ in kết quả trên validation và lưu vào `results/`.
Tập test để dành cho lần báo cáo cuối.

## Tải video JAAD (khoảng 3,1 GB)

Không bắt buộc: repo đã có sẵn 6 clip `0044, 0071, 0112, 0140, 0206, 0331` trong `data/JAAD/JAAD_clips/`. Cả 346 clip có trong [Release `du-lieu`](https://github.com/dtc235200239-dotcom/Project_HocMay/releases/tag/du-lieu), hoặc tải từ trang gốc:

```bash
mkdir -p data/JAAD && cd data/JAAD
curl -L -C - -O https://data.nvision2.eecs.yorku.ca/JAAD_dataset/data/JAAD_clips.zip
unzip -qn JAAD_clips.zip
cd ../..
```

## YOLO + ByteTrack

```bash
python src/tracking.py data/JAAD/JAAD_clips/video_0206.mp4
```

Có thể truyền nhiều video cùng lúc. Kết quả trong `results/tracking/`:

- `<tên>.csv`: `frame, id, x1, y1, x2, y2, conf` (pixel, frame đếm từ 0).
- `<tên>.mp4`: video đã vẽ khung và ID, không đẩy lên Git.

## Tinh chỉnh GRU và dự đoán

```bash
python src/tune_gru.py --input box box_speed   # 24 cấu hình cho mỗi loại đầu vào, khoảng 15 phút
python src/save_gru.py    # huấn luyện cấu hình tốt nhất, lưu models/gru_box.pt
```

```python
from predict import predict, get_threshold
prob = predict(boxes, width, height)  # 16 box x1, y1, x2, y2 (pixel), video 30 fps
```

```python
from risk import risk
ttc, level = risk(prob, boxes, width, fps)  # ttc (giây) hoặc None; THẤP / TRUNG BÌNH / CAO
```

Mức rủi ro là ước lượng theo luật trong `src/risk.py`, không có nhãn va chạm thật để kiểm chứng.

## Chạy toàn hệ thống

```bash
python src/pipeline.py data/JAAD/JAAD_clips/video_0044.mp4
```

Kết quả trong `results/pipeline/`:

- `<tên>.mp4`: video đã vẽ khung, H.264. Màu xanh lá là THẤP, vàng cam là TRUNG BÌNH, đỏ là CAO, xám là chưa đủ 16 frame.
- `<tên>.json`: `fps, width, height, n_frames, records`; mỗi record gồm `frame, id, box, prob, ttc, risk`. `ttc` bằng `null` khi người không tiến lại gần.

Gọi từ web:

```python
from pipeline import run_pipeline
video_path, json_path = run_pipeline("video.mp4", progress=lambda x: print(f"{x:.0%}"))
```

## Tinh chỉnh Random Forest

```bash
python src/tune_rf.py     # thử 36 cấu hình cho mỗi loại đầu vào, mất vài phút
```

## Độ quan trọng của đặc trưng

```bash
python src/feature_importance.py   # cần chạy tune_rf.py trước
```

Biểu đồ và bảng số nằm trong `results/rf_importance_box.*` và `results/rf_importance_box_speed.*`.

## So sánh ba mô hình

```bash
python src/compare.py     # bảng chỉ số, ROC, ma trận nhầm lẫn trên validation
```

Kết quả: `results/compare_val.csv`, `results/roc_val.png`, `results/confusion_val.png`.

Tập test **đã chạy và chốt ngày 24/12**: `results/compare_test.csv`, `results/roc_test.png`, `results/confusion_test.png`. Không chỉnh mô hình hay ngưỡng theo kết quả này nữa.

## Kiểm tra chênh lệch AUC bằng bootstrap

```bash
python src/bootstrap.py   # khoảng 1 phút, chỉ dùng validation
```

Kết quả: `results/bootstrap_val.csv`. Cách đọc: [Nhan_xet_ket_qua.md](Nhan_xet_ket_qua.md).

## Hình cho báo cáo và slide

```bash
python src/figures.py     # đường học của GRU và biểu đồ chênh lệch AUC
```

Kết quả: `results/gru_learning_curve.png`, `results/bootstrap_val.png`.

## Biểu đồ dữ liệu

```bash
python src/data_charts.py   # vài giây, không huấn luyện gì
```

- `results/data_split.png`: số người băng qua và không băng qua ở mỗi tập.
- `results/data_features.png`: tốc độ xe và độ dịch ngang của box theo nhãn, chỉ tính trên train.

## Đo luật rủi ro

```bash
python src/eval_risk.py   # chạy sau mỗi lần sửa risk.py
```

In tỷ lệ THẤP, TRUNG BÌNH, CAO của người đang băng qua, sắp băng qua và không băng qua trong JAAD. Dữ liệu `data/jaad_windows.npz` có sẵn trong repo.

## Kiểm tra trên JAAD

Cần bộ JAAD đầy đủ (clip và annotation), không có sẵn trong repo.

```bash
python src/eval_jaad.py           # GRU học trên PIE, đo trên JAAD (khoảng 20 giây)
python src/train_pie_jaad.py      # so GRU học PIE, JAAD, PIE + JAAD (khoảng 2 phút)
python src/eval_yolo.py --build   # chạy YOLO trên 35 clip rồi so với nhãn (khoảng 5 phút, cần GPU)
python src/eval_yolo.py           # chỉ tính lại chỉ số
```

Kết quả: `results/yolo_vs_jaad.csv` và số in ra màn hình. Cách đọc: [YOLO và ByteTrack](ly_thuyet/06_YOLO_ByteTrack.md), [Nhận xét kết quả](Nhan_xet_ket_qua.md).

## Huấn luyện tiếp bằng video Việt Nam

Video và file nhãn gốc không có trong repo. Repo chỉ có các chuỗi số đã cắt kèm nhóm của từng chuỗi (`data/vn_sequences.npz`), đủ để chạy `finetune_vn.py`.

```bash
python src/vn_data.py             # theo dõi video mới trong data/VN/video_hai, in số chuỗi có được
python src/finetune_vn.py         # học tiếp GRU, đo bằng cách bỏ từng video (khoảng 5 phút)
python src/finetune_vn.py --quick # 1 seed, khoảng 1–2 phút
python src/vn_data.py --export    # ghi lại data/vn_sequences.npz sau khi thêm nhãn
python src/finetune_vn.py --save  # đo rồi lưu models/gru_box_vn.pt; web vẫn dùng gru_box.pt
```

Cách thêm video và các cột nhãn ghi ở đầu file `src/vn_data.py`. Kết quả: [Nhận xét kết quả](Nhan_xet_ket_qua.md).

## Tinh chỉnh Logistic Regression và phân tích lỗi

```bash
python src/tune_lr.py          # chọn C, lưu hệ số vào results/lr_coef_*.csv
python src/error_analysis.py   # lỗi của GRU trên validation: error_groups.csv, error_cases.csv
```

## Web demo

```bash
streamlit run app.py
```

Trình duyệt mở tại `http://localhost:8501`. Trang có hai chế độ:

- **Tải video lên:** quay ngang, nên dài 5–15 giây, tối đa 60 giây. Trên GTX 1050 Ti, clip 7 giây mất khoảng 20 giây; máy không có GPU sẽ lâu hơn nhiều.
- **Xem clip mẫu:** phát kết quả đã xử lý sẵn, dùng làm phương án dự phòng khi trình bày. Video kết quả có sẵn trong repo, không cần tạo lại.

## Chạy web bằng Docker

Không cần cài Python hay thư viện, chỉ cần Docker Desktop đang mở. Trong thư mục `project`:

```bash
docker compose up -d --build   # lần đầu mất khoảng 7 phút để tải thư viện, sau đó vài giây
docker compose logs web        # xem nhật ký nếu có lỗi
docker compose down            # tắt web
```

Mở <http://localhost:8502>. Image khoảng 3,4 GB, chỉ có web và mô hình, không có dữ liệu huấn luyện.

Bản Docker chạy bằng CPU nên chậm hơn máy có GPU: với 2 CPU, clip 7 giây mất khoảng 90 giây. Vì vậy `compose.yaml` giới hạn video tải lên 15 giây (`MAX_SECONDS`), và mỗi lúc chỉ xử lý một video. Clip mẫu vẫn mở ngay vì đã xử lý sẵn.

## Chạy trên Google Colab

Mỗi phần của dự án có một notebook riêng, mở được ngay từ GitHub:

| Notebook | Nội dung | GPU |
| :-- | :-- | :-- |
| [he_thong_colab](https://colab.research.google.com/github/dtc235200239-dotcom/Project_HocMay/blob/main/project/notebooks/he_thong_colab.ipynb) | Cả hệ thống, từng bước: YOLO, ByteTrack, 8 đặc trưng, GRU, TTC, chuyển động nền, mức rủi ro. Không huấn luyện | T4 |
| [train_colab](https://colab.research.google.com/github/dtc235200239-dotcom/Project_HocMay/blob/main/project/notebooks/train_colab.ipynb) | Huấn luyện và so sánh Logistic Regression, Random Forest, GRU trên PIE | T4 |
| [tinh_chinh_colab](https://colab.research.google.com/github/dtc235200239-dotcom/Project_HocMay/blob/main/project/notebooks/tinh_chinh_colab.ipynb) | Thử lại mọi cấu hình của ba mô hình. Chạy lâu, không bắt buộc | T4 |
| [alert_filter_colab](https://colab.research.google.com/github/dtc235200239-dotcom/Project_HocMay/blob/main/project/notebooks/alert_filter_colab.ipynb) | Huấn luyện bộ lọc bớt cảnh báo thừa | Không cần |
| [gru_pie_jaad_colab](https://colab.research.google.com/github/dtc235200239-dotcom/Project_HocMay/blob/main/project/notebooks/gru_pie_jaad_colab.ipynb) | Thử nghiệm huấn luyện GRU trên PIE + JAAD | Không cần |
| [video_viet_nam_colab](https://colab.research.google.com/github/dtc235200239-dotcom/Project_HocMay/blob/main/project/notebooks/video_viet_nam_colab.ipynb) | Thêm một video mới từng bước (tách người, gán nhãn, cắt chuỗi), rồi cho GRU học tiếp bằng video Việt Nam và người đứng bên đường ở Canada | T4 |

1. Nếu bảng ghi T4: chọn **Runtime → Change runtime type → T4 GPU**.
2. Chọn **Runtime → Run all**. Notebook tự lấy code từ nhánh `main`.
3. Muốn giữ kết quả để trình bày: **File → Save a copy in Drive**. Colab xóa các file tạo ra khi ngắt kết nối, nên hãy chạy ô cuối (nếu có) để tải về.

`train_colab` đặt `TRAIN_DEVICE=cuda` để GRU chạy bằng GPU. Không có biến này thì code dùng CPU và cho đúng kết quả đã chốt; GPU cho kết quả lệch nhẹ.
