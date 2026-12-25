# Nguồn dữ liệu

Ba file `.zip` trong thư mục này là annotation của bộ dữ liệu **PIE** (Pedestrian Intention Estimation), giữ nguyên bản. `../pie_sequences.npz` là chuỗi 16 frame do nhóm tạo ra từ các annotation này bằng `src/common.py`.

- Trang gốc: <https://github.com/aras62/PIE>
- Trích dẫn: Rasouli, Kotseruba, Kunic, Tsotsos (2019), "PIE: A Large-Scale Dataset and Models for Pedestrian Intention Estimation and Trajectory Prediction", ICCV.

## Giấy phép

MIT License

Copyright (c) 2019 Amir Rasouli, Iuliia Kotseruba

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

`project/data/pie_standing.npz` là các chuỗi 16 box của người đứng yên, không băng qua, trích từ annotation PIE bằng `src/compare_vn.py --build`.
