# Nguồn video

Các clip trong thư mục này lấy từ bộ dữ liệu **JAAD** (Joint Attention in Autonomous Driving), giữ nguyên bản, không chỉnh sửa.

- Trang gốc: <https://github.com/ykotseruba/JAAD>
- Giấy phép video: [Creative Commons Attribution 4.0 International](http://creativecommons.org/licenses/by/4.0/)
- Trích dẫn: Rasouli, Kotseruba, Tsotsos (2017), "Are They Going to Cross? A Benchmark Dataset and Baseline for Pedestrian Crosswalk Behavior", ICCV Workshops.

Video trong `project/results/pipeline/` do nhóm tạo ra từ các clip JAAD (vẽ thêm khung, ID, xác suất và mức rủi ro).

`project/data/jaad_windows.npz` là các chuỗi 16 box do nhóm trích từ annotation JAAD (giấy phép MIT, Copyright (c) 2018 ykotseruba) bằng `src/eval_risk.py`.

`project/data/jaad_motion.npz` là chuyển động nền nhóm đo từ các clip JAAD bằng `src/alert_filter.py --build`, cùng thứ tự với file trên.
