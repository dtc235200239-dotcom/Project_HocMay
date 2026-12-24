# Dự đoán ý định băng qua đường của người đi bộ

Mô tả dự án và phân công: `Phan_cong_nhiem_vu_Hoc_may.docx`.

## Cài đặt (chạy trong thư mục `project`, dùng Git Bash)

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## Tải annotation PIE (khoảng 41 MB, không cần video)

```bash
mkdir -p data/PIE && cd data/PIE
for f in annotations annotations_attributes annotations_vehicle; do
  curl -LO https://raw.githubusercontent.com/aras62/PIE/master/annotations/$f.zip
  unzip -q $f.zip
done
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
