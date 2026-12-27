# Hướng dẫn chạy

Dự án dự đoán người đi bộ có sắp băng qua trước xe không và ước lượng mức rủi ro. Việc của từng người: [Phân công công việc](Phan_cong_cong_viec.md). Muốn học phần của mình, xem [Lộ trình tự học](Lo_trinh_chung.md).

| Muốn | Xem mục |
|---|---|
| Chỉ mở web | [Cài đặt](#cài-đặt) rồi [Web demo](#web-demo), hoặc [Docker](#chạy-web-bằng-docker) |
| Xem từng bước kèm kết quả, không cài gì | [Google Colab](#chạy-trên-google-colab) |
| Chạy từng script | [Các lệnh](#các-lệnh) |

## Cài đặt

Windows 10/11, **Python 3.11**, trống khoảng 8 GB. GPU không bắt buộc, nhưng không có thì xử lý video chậm hơn nhiều. Mọi lệnh chạy bằng **Git Bash** trong thư mục `project`.

```bash
py -3.11 -m venv .venv
source .venv/Scripts/activate      # chạy lại mỗi khi mở terminal mới

# Chọn một dòng: máy có card NVIDIA, hoặc máy không có
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```

Giải nén nhãn PIE (có sẵn trong repo, làm một lần, chỉ cần khi huấn luyện hoặc phân tích lỗi):

```bash
cd data/PIE
for f in *.zip; do unzip -qo $f; done
cd ../..
python src/common.py               # đúng thì số chuỗi là 4770 / 1332 / 3816
```

## Web demo

```bash
streamlit run app.py
```

Mở `http://localhost:8501`.

- **Tải video lên:** quay ngang, nên dài 5–15 giây, tối đa 60 giây. Trên GTX 1050 Ti, clip 7 giây mất khoảng 45 giây.
- **Sử dụng video mẫu:** kết quả đã xử lý sẵn, mở được ngay. Dùng làm phương án dự phòng khi trình bày.

## Chạy web bằng Docker

Không cần cài Python, chỉ cần Docker Desktop đang mở.

```bash
docker compose up -d --build   # lần đầu khoảng 7 phút, sau đó vài giây
docker compose logs web        # xem nhật ký nếu có lỗi
docker compose down            # tắt web
```

Mở <http://localhost:8502>. Image khoảng 3,4 GB, chạy bằng CPU: clip 7 giây mất khoảng 90 giây. Vì vậy `compose.yaml` giới hạn video 15 giây (`MAX_SECONDS`) và mỗi lúc chỉ xử lý một video.

## Chạy trên Google Colab

| Notebook | Nội dung | GPU |
| :-- | :-- | :-- |
| [he_thong_colab](https://colab.research.google.com/github/dtc235200239-dotcom/Project_HocMay/blob/main/project/notebooks/he_thong_colab.ipynb) | Cả hệ thống từng bước, từ YOLO đến mức rủi ro. Không huấn luyện | T4 |
| [train_colab](https://colab.research.google.com/github/dtc235200239-dotcom/Project_HocMay/blob/main/project/notebooks/train_colab.ipynb) | Huấn luyện và so sánh LR, RF, GRU trên PIE | T4 |
| [tinh_chinh_colab](https://colab.research.google.com/github/dtc235200239-dotcom/Project_HocMay/blob/main/project/notebooks/tinh_chinh_colab.ipynb) | Thử lại mọi cấu hình. Chạy lâu, không bắt buộc | T4 |
| [alert_filter_colab](https://colab.research.google.com/github/dtc235200239-dotcom/Project_HocMay/blob/main/project/notebooks/alert_filter_colab.ipynb) | Huấn luyện bộ lọc bớt cảnh báo thừa | Không cần |
| [video_viet_nam_colab](https://colab.research.google.com/github/dtc235200239-dotcom/Project_HocMay/blob/main/project/notebooks/video_viet_nam_colab.ipynb) | Thêm một video mới, rồi cho GRU học tiếp bằng video Việt Nam và người đứng bên đường ở Canada | T4 |
| [gru_pie_jaad_colab](https://colab.research.google.com/github/dtc235200239-dotcom/Project_HocMay/blob/main/project/notebooks/gru_pie_jaad_colab.ipynb) | Thử huấn luyện GRU trên PIE + JAAD | Không cần |
| [chong_overfitting_colab](https://colab.research.google.com/github/dtc235200239-dotcom/Project_HocMay/blob/main/project/notebooks/chong_overfitting_colab.ipynb) | So sánh các cách chống overfitting cho GRU theo giáo trình | T4 |
| [ro_ri_du_lieu_colab](https://colab.research.google.com/github/dtc235200239-dotcom/Project_HocMay/blob/main/project/notebooks/ro_ri_du_lieu_colab.ipynb) | So chia dữ liệu ngẫu nhiên với chia theo người, xem điểm tăng giả bao nhiêu | Không cần |

1. Bảng ghi T4 thì chọn **Runtime → Change runtime type → T4 GPU**.
2. Chọn **Runtime → Run all**. Notebook tự lấy code từ nhánh `main`.
3. Muốn giữ kết quả: **File → Save a copy in Drive**. Colab xóa file tạo ra khi ngắt kết nối, nên chạy ô cuối (nếu có) để tải về.

GRU chạy bằng GPU cho kết quả lệch nhẹ so với bảng đã chốt, vì bảng đó chạy bằng CPU.

## Các lệnh

> **Không chạy `compare.py --split test`.** Kết quả test đã chốt ngày 24/12, không chỉnh mô hình hay ngưỡng theo nó nữa.

**Chạy hệ thống trên một video**

```bash
python src/pipeline.py data/JAAD/JAAD_clips/video_0044.mp4   # cả hệ thống
python src/tracking.py data/JAAD/JAAD_clips/video_0206.mp4   # chỉ YOLO + ByteTrack
```

`results/pipeline/` nhận video đã vẽ khung và file JSON. Mỗi dòng trong `records` có `frame, id, box, prob, ttc, risk` cùng khoảng cách ước lượng; `ttc` là `null` khi người không tiến lại gần.

**Huấn luyện và đánh giá.** Các lệnh chỉ dùng train và validation. Nên huấn luyện trên Colab.

| Lệnh | Làm gì |
|---|---|
| `train_lr.py`, `train_rf.py`, `train_gru.py` | Huấn luyện từng mô hình |
| `tune_lr.py`, `tune_rf.py`, `tune_gru.py` | Thử các cấu hình |
| `gru_dropout.py` | Thử bỏ dropout của GRU để thấy overfitting |
| `save_gru.py` | Lưu GRU tốt nhất vào `models/gru_box.pt`. **Ghi đè mô hình web đang dùng** |
| `compare.py` | Bảng chỉ số, ROC, ma trận nhầm lẫn trên validation |
| `bootstrap.py` | Kiểm tra chênh lệch AUC có đáng tin không, khoảng 1 phút |
| `feature_importance.py` | Độ quan trọng của đặc trưng, chạy sau `tune_rf.py` |
| `error_analysis.py` | Các ca GRU đoán sai |
| `gru_overfit.py` | So 12 cách chống overfitting cho GRU, khoảng 6 phút |
| `data_charts.py`, `figures.py` | Hình cho báo cáo và slide |
| `report_charts.py` | Biểu đồ và bảng phụ của báo cáo, lưu ở `results/report/`. Chỉ dùng train và validation của PIE; hình bộ lọc đọc điểm đã lưu trên clip test của JAAD |

**Đo trên JAAD.** Cần thêm nhãn JAAD, tải một lần:

```bash
git clone --depth 1 -b JAAD_2.0 https://github.com/ykotseruba/JAAD.git data/JAAD/repo
```

| Lệnh | Làm gì |
|---|---|
| `eval_risk.py` | Tỷ lệ THẤP, TRUNG BÌNH, CAO trước và sau bộ lọc. Chạy sau mỗi lần sửa `risk.py` |
| `alert_filter.py` | Huấn luyện bộ lọc cảnh báo thừa |
| `eval_jaad.py` | GRU học trên PIE, đo trên JAAD |
| `train_pie_jaad.py` | So GRU học PIE, JAAD, PIE + JAAD |
| `eval_yolo.py` | So box YOLO với nhãn. Thêm `--build` để chạy lại YOLO (cần đủ clip và GPU) |

Repo có sẵn 6 clip: `0044, 0071, 0112, 0140, 0206, 0331`. Đủ 346 clip (3 GB) ở [Release `du-lieu`](https://github.com/dtc235200239-dotcom/Project_HocMay/releases/tag/du-lieu), giải nén vào `data/JAAD/JAAD_clips/`.

**Video Việt Nam.** Video và nhãn gốc không có trong repo; `data/vn_sequences.npz` chỉ chứa các chuỗi số đã cắt.

| Lệnh | Làm gì |
|---|---|
| `vn_data.py` | Theo dõi người trong video mới ở `data/VN/video_hai`. Cách thêm video và nhãn ghi ở đầu file |
| `vn_data.py --export` | Ghi lại `data/vn_sequences.npz` sau khi thêm nhãn |
| `finetune_vn.py` | GRU học tiếp, đo bằng cách bỏ từng video. Thêm `--quick` để chạy nhanh |
| `finetune_vn.py --save` | Đo rồi lưu `models/gru_box_vn.pt`. Web vẫn dùng `gru_box.pt` |
| `compare_vn.py` | So học tiếp bằng dữ liệu Việt Nam, Canada và cả hai |

Cách đọc các con số: [Nhận xét kết quả](Nhan_xet_ket_qua.md), [Phân tích ca sai](../kien/5_Phan_tich_ca_sai.md), [YOLO và ByteTrack](../hieu/ly_thuyet/06_YOLO_ByteTrack.md).
