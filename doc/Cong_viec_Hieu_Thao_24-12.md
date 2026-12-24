# Phân công công việc nhóm: hoàn thành trong tối 24/12/2026

Dành cho cả bốn thành viên: Hải, Hiếu, Kiên, Thảo. Bắt đầu từ 16:35, xong trong hôm nay.

> **Cập nhật tối 24/12:** Hải đã làm xong phần code còn lại của Hiếu (`pipeline.py`), Kiên (`risk.py`) và Thảo (`app.py`, `.streamlit/`). Các mục đã xong được đánh dấu `[x]` ở dưới. Trước khi sửa tiếp các file này, hãy cập nhật từ `main` để khỏi làm trùng. Việc còn lại của mỗi người: chạy thử trên máy mình và nắm được phần **Phải giải thích được**.
> Kiên xem thêm [Phân tích ca sai và luật rủi ro](Phan_tich_loi_va_rui_ro.md).

## Tóm tắt: bốn người làm song song

| Người | Nhánh | Việc chính hôm nay | File được sửa |
|---|---|---|---|
| **Hải** | `main` | Kiểm tra số liệu, chuẩn bị máy demo, ghép code | Code chung, GRU |
| **Hiếu** | `hieu` | Sửa nhãn đè nhau, TTC và mức không khớp | `src/pipeline.py`, `src/tracking.py` |
| **Kiên** | `kien` | Giảm cảnh báo TRUNG BÌNH, phân tích ca sai | `src/risk.py`, code Random Forest |
| **Thảo** | `thao` | Làm lại giao diện web | `app.py`, `.streamlit/` |

Mỗi người sửa file khác nhau nên **không ai phải chờ ai**.

### Lịch hôm nay

| Giờ | Hải | Hiếu, Kiên, Thảo |
|---|---|---|
| 16:35 – 17:30 | Mời Hiếu và Kiên vào repo, merge nhánh `thao` hiện có | Cài đặt, giải nén PIE, tạo nhánh, chạy thử web |
| 17:30 – 21:00 | Đối chiếu số liệu, thử web trên máy trình bày | Làm các việc **bắt buộc** ở mục 5 |
| **21:00** | | **Push nhánh và mở pull request, kể cả khi chưa xong hết** |
| 21:00 – 22:00 | Ghép `kien` → `hieu` → `thao` vào `main`, chạy lại các clip mẫu | Sửa góp ý trên pull request của mình |
| 22:00 – 23:00 | Thử toàn hệ thống trên `main` | Lấy `main` mới về, thử web, sửa lỗi phần mình |
| 23:00 – 23:30 | Chốt code | Mỗi người giải thích phần mình trong 5 phút |

Trễ giờ thì bỏ các việc ghi "nếu còn thời gian". Đến 21:00 việc nào chưa chạy ổn thì không đưa vào pull request, `main` giữ bản cũ đang chạy được.

**Làm theo thứ tự:** cài đặt (mục 2) → giải nén dữ liệu (mục 3) → đọc quy tắc Git (mục 4) → làm phần của mình (mục 5).

## 1. Dự án đang ở đâu

Hệ thống đã chạy trọn vẹn: tải video lên web, nhận lại video có khung, xác suất băng qua và mức rủi ro. Từ giờ nhóm **cải thiện, kiểm tra và hiểu phần của mình**, không viết lại từ đầu.

| Đã xong | Còn lại |
|---|---|
| Ba mô hình LR, RF, GRU đã tinh chỉnh | Làm đẹp giao diện web |
| Kết quả trên tập test, **chốt ngày 24/12** | Nhãn trên video đè lên nhau khi đông người |
| YOLO + ByteTrack, TTC, mức rủi ro, `pipeline.py` | Cảnh báo TRUNG BÌNH quá nhiều |
| Web bản đầu (`app.py`) | Video demo dự phòng, slide, báo cáo |

## 2. Cấu hình và cài đặt

### Cấu hình máy

| | Yêu cầu |
|---|---|
| Hệ điều hành | Windows 10/11, dùng **Git Bash** cho mọi lệnh bên dưới |
| Python | **3.11** (bản 64-bit) |
| GPU | Không bắt buộc. Không có GPU thì xử lý video chậm hơn nhiều |
| Ổ đĩa trống | Khoảng 8 GB; thêm 7 GB nếu tải toàn bộ video JAAD |

Cần huấn luyện mô hình thì dùng Google Colab, xem [Huong_dan_chay.md](Huong_dan_chay.md).

### Cài đặt

**Bước 1.** Cài [Git](https://git-scm.com/downloads) và [Python 3.11](https://www.python.org/downloads/release/python-3119/). Khi cài Python, chọn "Add python.exe to PATH".

**Bước 2.** Lấy code. Ai đã clone rồi thì bỏ qua bước này.

```bash
git clone https://github.com/dtc235200239-dotcom/Project_HocMay.git
cd Project_HocMay
```

**Bước 3.** Tạo môi trường Python trong thư mục `project`:

```bash
cd project
py -3.11 -m venv .venv
source .venv/Scripts/activate
```

Đầu dòng lệnh hiện `(.venv)` là đúng. **Mỗi lần mở terminal mới phải chạy lại lệnh `source`.**

**Bước 4.** Cài PyTorch, chọn **một** trong hai:

```bash
# Máy có card NVIDIA
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118

# Máy không có card NVIDIA
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
```

**Bước 5.** Cài các thư viện còn lại, đúng phiên bản trên máy Hải:

```bash
pip install numpy==2.4.6 scikit-learn==1.9.1 matplotlib==3.11.2 joblib==1.6.0 \
  ultralytics==8.4.254 lap==0.5.14 opencv-python==5.1.0.95 \
  imageio-ffmpeg==0.8.2 streamlit==1.69.0
```

**Bước 6.** Kiểm tra:

```bash
python -c "import torch, sklearn, cv2, ultralytics, streamlit; print('OK, GPU:', torch.cuda.is_available())"
```

### Cấu hình mô hình đã chốt

Các cấu hình này được chọn trên validation. Không cần chạy lại, nhưng ai cũng nên biết.

| Mô hình | Chỉ dùng box | Box + tốc độ xe |
|---|---|---|
| Logistic Regression | C = 0,003 | C = 1 |
| Random Forest | 300 cây, không giới hạn độ sâu, tối thiểu 100 mẫu mỗi lá | 500 cây, sâu 6, tối thiểu 1 mẫu mỗi lá |
| GRU | 128 nút ẩn, 1 tầng, dropout 0,5, learning rate 0,002 | 32 nút ẩn, 1 tầng, dropout 0,5, learning rate 0,002 |

Web dùng GRU chỉ dùng box (`models/gru_box.pt`, đã có sẵn trong repo), ngưỡng 0,573. Trọng số YOLO tự tải ở lần chạy đầu.

## 3. Dữ liệu và video

**Mọi thứ cần cho hôm nay đã có sẵn trên GitHub**, clone hoặc gộp `main` là có. Chỉ cần giải nén PIE một lần, chạy từ thư mục `project`:

```bash
cd data/PIE
for f in *.zip; do unzip -qo $f; done
cd ../..
python src/common.py
```

Đúng thì cột "Chuỗi" là **4770 / 1332 / 3816** cho train / val / test. Thư mục sẽ như sau:

```text
project/
├── data/
│   ├── PIE/                     3 file .zip có sẵn, giải nén ra 3 thư mục annotations
│   ├── JAAD/JAAD_clips/         6 clip gốc, có sẵn
│   └── pie_sequences.npz        chuỗi 16 frame, có sẵn
└── results/pipeline/            7 video kết quả đã vẽ khung và file JSON, có sẵn
```

| Dữ liệu | Dung lượng | Ở đâu |
|---|---|---|
| Annotation PIE | 41 MB | Trong repo |
| 6 clip JAAD: `0044, 0071, 0112, 0140, 0206, 0331` | 51 MB | Trong repo |
| 7 video kết quả | 40 MB | Trong repo |
| Đủ 346 clip JAAD và video theo dõi | 3 GB | [Release `du-lieu`](https://github.com/dtc235200239-dotcom/Project_HocMay/releases/tag/du-lieu), không bắt buộc |

**Ai clone từ trước** thì lấy về bằng cách gộp `main` vào nhánh của mình (mục 4). Git báo `untracked working tree files would be overwritten` nghĩa là máy đã có sẵn file đó: chuyển file ra chỗ khác rồi gộp lại.

**Mở web:** chạy `streamlit run app.py`, trang mở tại `http://localhost:8501`. Chế độ "Xem clip mẫu" dùng được ngay, không cần GPU.

**Muốn đủ 346 clip:** tải các file `JAAD_clips_*.zip` trong Release, giải nén vào `project/data/JAAD/JAAD_clips/`. Các phần độc lập nhau, tải phần nào dùng được phần đó.

## 4. Đẩy code lên Git mà không ghi đè nhau

**Ba quy tắc**

1. Hiếu, Kiên, Thảo chỉ push lên **nhánh của mình** (`hieu`, `kien`, `thao`). Chỉ Hải push lên `main`.
2. Mỗi người chỉ sửa **file mình phụ trách**. Cần sửa file của người khác thì nhắn người đó.
3. **Không dùng `git push --force`** và **không dùng `git add .`**. Hai lệnh này dễ xóa code của bạn khác hoặc đẩy nhầm dữ liệu nặng.

### Ai được sửa file nào

| Người | Nhánh | File phụ trách |
|---|---|---|
| Hải | `main` | `src/common.py`, `evaluate.py`, `train_gru.py`, `tune_gru.py`, `save_gru.py`, `predict.py`, `compare.py`; `models/`; `notebooks/`; `results/pipeline/`; `requirements.txt`; file phân công này và `Huong_dan_chay.md` |
| Hiếu | `hieu` | `src/tracking.py`, `src/pipeline.py`; `results/tracking/` |
| Kiên | `kien` | `src/risk.py`, `train_rf.py`, `tune_rf.py`, `feature_importance.py`, `error_analysis.py`; `results/` của RF và phân tích lỗi |
| Thảo | `thao` | `app.py`, `.streamlit/`; `src/train_lr.py`, `tune_lr.py`; `results/` của LR; `doc/Phac_thao_web.md` và file `doc/Thao_*` |

### Lần đầu: tạo nhánh (Hiếu, Kiên)

Hiếu và Kiên cần Hải mời vào repo trước (mục 5, phần của Hải). Các lệnh Git chạy từ thư mục gốc `Project_HocMay`.

```bash
git config user.name "Tên của bạn"
git config user.email "email GitHub của bạn"
git switch main
git pull
git switch -c hieu          # Kiên thay hieu bằng kien, ở cả dòng dưới
git push -u origin hieu
```

**Thảo** đã có nhánh, nên chỉ cần lấy code mới nhất về:

```bash
git switch thao
git fetch origin
git merge --no-edit origin/main
git push
```

### Hằng ngày: Hiếu, Kiên, Thảo

Ví dụ dùng nhánh `hieu`. Kiên thay bằng `kien`, Thảo thay bằng `thao`.

**Trước khi làm:** lấy code mới từ `main` về nhánh của mình.

```bash
git switch hieu
git fetch origin
git merge --no-edit origin/main
```

**Sau khi làm xong:** chỉ thêm đúng file mình đã sửa.

```bash
git status                              # xem đã đổi những file nào
git add project/src/pipeline.py         # ghi rõ tên từng file
git commit -m "Sửa nhãn đè nhau trên video"
git fetch origin
git merge --no-edit origin/main
git push
```

`git status` hiện cả file không phải của mình? Chạy script có thể ghi lại file trong `results/`. Trả file đó về bản cũ trước khi commit (**thay đổi trong file đó sẽ mất**):

```bash
git restore project/results/pie_stats.csv
```

### Hằng ngày: Hải trên main

```bash
git switch main
git pull                                # luôn chạy trước khi sửa và trước khi push
git add <tên file đã sửa>
git commit -m "Nội dung đã làm"
git push
```

Chạy `pipeline.py` sẽ ghi đè video và JSON mẫu trong `results/pipeline/`. Xem xong thì trả về bản chung trước khi commit hoặc gộp `main`:

```bash
git restore project/results/pipeline
```

### Đưa code vào main

1. Mở repo trên GitHub, chọn **Pull requests → New pull request**, từ nhánh của mình vào `main`.
2. Xem tab **Files changed**: chỉ được có file mình phụ trách.
3. Nhắn Hải kiểm tra. **Chỉ Hải bấm Merge.**
4. Sau khi merge, Hải báo nhóm để mọi người chạy lại phần "Trước khi làm".

### Khi gặp lỗi

| Tình huống | Cách xử lý |
|---|---|
| `CONFLICT` khi merge | Chạy `git merge --abort` để quay lại, rồi nhắn người phụ trách file đó |
| `rejected` khi push | Chạy `git pull --no-rebase`, rồi push lại. Không dùng `--force` |
| Lỡ sửa trên `main`, chưa commit | `git switch hieu`, các thay đổi sẽ đi theo sang nhánh của mình. Git từ chối thì nhắn Hải |
| Lỡ `git add` file nặng, chưa commit | `git restore --staged <tên file>` |
| `LF will be replaced by CRLF` | Bỏ qua, không phải lỗi |

GitHub từ chối mọi file trên 100 MB. Dữ liệu và video cần dùng đã có sẵn, không đẩy thêm.

## 5. Nhiệm vụ từng người

**Cả bốn phần dưới đây làm cùng lúc**, theo lịch ở đầu file.

### Hải: nhánh `main`

**Làm ngay để các bạn bắt đầu được**

- [ ] Mời Hiếu và Kiên vào repo: GitHub → **Settings → Collaborators → Add people**.
- [ ] Merge phần Thảo đã làm xong trên nhánh `thao` (thống kê PIE, kết quả LR, phác thảo web).

**Trong lúc các bạn làm**

- [ ] Đối chiếu số liệu trong `doc/ly_thuyet/` với `results/compare_val.csv` và `results/compare_test.csv`.
- [ ] Nếu còn thời gian: viết nhận xét ngắn GRU so với Random Forest, và chỉ dùng box so với box + tốc độ.
- [ ] Chạy web trên máy sẽ dùng để trình bày, ghi lại lỗi và gửi cho người phụ trách.

**Phải giải thích được:** hai cổng của GRU, dropout, vì sao accuracy chưa đủ. Tài liệu: [GRU](ly_thuyet/01_GRU.md), [đánh giá mô hình](ly_thuyet/02_Danh_gia_mo_hinh.md).

### Hiếu: nhánh `hieu`

**Bắt buộc**

- [ ] Cài đặt, chạy `python src/pipeline.py data/JAAD/JAAD_clips/video_0112.mp4` và mở video trong `results/pipeline/`. 6 clip có sẵn trong repo là đủ, không cần tải cả bộ JAAD.
- [x] Sửa nhãn đè nhau khi đông người: hàm `draw()` trong `src/pipeline.py`. Thử trên clip 0112 và 0331.

**Nếu còn thời gian**

- [x] Sửa trường hợp mức rủi ro và TTC trên cùng một khung không khớp nhau. Nguyên nhân: mức được làm mượt qua vài frame, còn TTC thì không (hàm `analyse_segment()`).

**Không cần chờ Kiên:** dùng `risk.py` hiện có. Không commit file trong `results/pipeline/`, Hải sẽ tạo lại sau khi ghép.

**Xong khi:** nhãn đọc được trên clip 0112 và 0331; JSON vẫn đủ các trường `frame, id, box, prob, ttc, risk`.

**Phải giải thích được:** YOLO trả về box thế nào, IoU, vì sao ByteTrack giữ cả box có độ tin cậy thấp. Tài liệu: [YOLO và ByteTrack](ly_thuyet/06_YOLO_ByteTrack.md).

### Kiên: nhánh `kien`

**Bắt buộc**

- [ ] Cài đặt, giải nén PIE, chạy `python src/train_rf.py`.
- [x] Giảm cảnh báo TRUNG BÌNH trong `src/risk.py`. Hiện mức này chiếm 83% số dự đoán ở clip 0044, 58% ở clip 0140 và 56% ở clip 0071.
- [x] Sau mỗi lần chỉnh, chạy `python src/eval_risk.py` (khoảng 15 giây, không cần GPU) và so với luật hiện tại:

  | Luật | Đang băng qua giữa đường bị báo THẤP | Sắp băng qua bị báo THẤP | Không băng qua bị báo TRUNG BÌNH |
  |---|---|---|---|
  | **Hiện tại** | 13% | 25% | 51% |
  | `NEAR_HEIGHT` = 0,09 | 18% | 31% | 46% |
  | `NEAR_HEIGHT` = 0,12 | 24% | 35% | 40% |
  | `TTC_MEDIUM` = 4,5 | 18% | 31% | 47% |
  | Vùng giữa 0,35–0,65 | 20% | 27% | 49% |

  Hai cột đầu là **bỏ sót**, cột cuối là **báo thừa**, đều nên thấp. Hải đã thử bốn cách trên: báo thừa giảm bao nhiêu thì bỏ sót tăng gần bấy nhiêu. Vì vậy nên thử **thêm điều kiện mới**, ví dụ chỉ báo TRUNG BÌNH cho người ở giữa ảnh khi box đang to lên hoặc đang dịch ngang.

**Nếu còn thời gian**

- [x] Xem 20 ca sai trong `results/error_cases.csv` và bảng `results/error_groups.csv`, chia theo nguyên nhân, viết nhận xét ngắn.
- [x] Xem biểu đồ `results/rf_importance_box.png`, giải thích đặc trưng nào quan trọng và vì sao.

**Không cần chờ Hiếu:** dùng `pipeline.py` hiện có để thử `risk.py`. Không commit file trong `results/pipeline/`.

**Xong khi:** có bảng so sánh ít nhất 2 cách sửa mới và chọn một cách, nêu lý do. **Giữ luật hiện tại cũng là kết quả hợp lệ** nếu cách nào cũng làm tăng bỏ sót, vì bỏ sót nguy hiểm hơn báo thừa. Cách gọi `risk(prob, boxes, width, fps)` giữ nguyên.

**Phải giải thích được:** vì sao nhiều cây tốt hơn một cây, độ quan trọng của đặc trưng, khi nào TTC từ box bị sai. Tài liệu: [Random Forest](ly_thuyet/04_Random_Forest.md), [TTC và rủi ro](ly_thuyet/05_TTC_va_rui_ro.md).

### Thảo: nhánh `thao`

Thảo đã xong thống kê PIE, chạy LR và phác thảo web. `app.py` bản đầu đã có trên `main` và đã nối với mô hình thật, nên Thảo **toàn quyền thiết kế lại giao diện** từ bản đó.

**Bắt buộc**

- [ ] Gộp `main` vào nhánh `thao` (mục 4), chạy web, ghi lại những chỗ chưa đẹp hoặc khó dùng.
- [x] Chọn màu, font và chủ đề trong `project/.streamlit/config.toml`.
- [x] Sắp xếp lại bố cục: phần giới thiệu ngắn, khu tải video, khu kết quả.
- [x] Thêm hàng số liệu tổng quan: số người phát hiện, số người ở mức CAO, xác suất cao nhất, TTC nhỏ nhất.
- [x] Hiện mức rủi ro bằng màu **kèm chữ**, cùng màu với khung trên video: xanh lá THẤP, vàng cam TRUNG BÌNH, đỏ CAO.
- [x] Làm bảng từng người và biểu đồ xác suất dễ đọc hơn, thêm hướng dẫn cách đọc.
- [x] Sau khi ghép xong (khoảng 22:00): chụp màn hình web để dùng cho báo cáo và slide.

**Nếu còn thời gian**

- [x] Thử các trường hợp: file hỏng, video quá 60 giây, video quay dọc, video không có người.
- [x] Phóng to 125–150%: chữ vẫn rõ, không bị cắt.
- [ ] Trong `doc/Thao_24-12_Bao_cao_va_phac_thao_web.md`: đổi các link `file:///c:/Users/...` thành link tương đối, và đẩy file `phac_thao_web_thao.html` lên GitHub.

**Không cần chờ Hiếu và Kiên:** dùng JSON có sẵn trong `results/pipeline/`, định dạng không đổi.

**Xong khi:** người chưa biết dự án tự tải được video và hiểu kết quả. Cả hai chế độ "Tải video lên" và "Xem clip mẫu" đều chạy. Dòng "Kết quả chỉ là ước lượng, không dùng để điều khiển xe" vẫn còn.

**Phải giải thích được:** sigmoid, ý nghĩa hệ số dương và âm, vì sao phải chuẩn hóa và cân bằng lớp. Tài liệu: [Logistic Regression](ly_thuyet/03_Logistic_Regression.md).

### Sau hôm nay: báo cáo và slide (25/12 – 28/12)

Báo cáo LaTeX **chỉ bắt đầu khi Hải báo dự án đã hoàn thiện**, sớm nhất là 25/12.

| Người | Báo cáo | Slide và demo (28/12) |
|---|---|---|
| Hải | Giới thiệu, bài toán, GRU, so sánh mô hình, kết luận; ghép toàn bộ | Slide mở đầu, GRU, so sánh, kết luận; nộp PDF |
| Hiếu | Nghiên cứu liên quan, YOLO, ByteTrack, kiến trúc hệ thống, hạn chế | Slide phần mình; kiểm tra demo trên máy trình bày |
| Kiên | Random Forest, TTC, mức rủi ro, phân tích lỗi | Slide phần mình; đối chiếu số liệu báo cáo, slide và code |
| Thảo | Dữ liệu, đặc trưng, Logistic Regression, giao diện web | Thống nhất thiết kế slide; quay video demo dự phòng |

Ngày 28/12 cả nhóm tập trình bày ít nhất 2 lần.

## 6. Quy tắc chung

- **Không chạy `--split test`** và không chỉnh mô hình hay ngưỡng theo kết quả test. Mọi lựa chọn dùng validation hoặc clip demo.
- Không đổi cách gọi `predict()`, `risk()`, `run_pipeline()` và các trường trong JSON. Cần đổi thì báo cả nhóm trước.
- Hôm nay ít thời gian: kẹt quá **20 phút** thì nhắn nhóm, kèm ảnh chụp lỗi.
