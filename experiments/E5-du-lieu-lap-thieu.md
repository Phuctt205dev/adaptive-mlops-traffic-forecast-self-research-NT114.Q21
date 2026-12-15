# E5 — Dữ liệu thật bị lặp giờ, thiếu giờ: hệ thống xử lý được không?

> **Cập nhật:** 13/12/2026 · **Trạng thái:** bước 5.1–5.5 xong; quy tắc U1–S2 **đã lên production** (PR #41, run 142; PR #42, run 144) và đã kiểm bằng hai vùng dữ liệu thật (mục "Kết quả trên production").
> **Kết luận ngắn (bước 5.1):** dữ liệu thật dự án đang có đều thiếu giờ: Glasgow khoảng 4%, I-94 khoảng 23–30%, có đoạn thiếu liền gần 10 tháng. Bản I-94 gốc còn 5.161 dòng lặp giờ, nhưng các dòng lặp luôn cùng lượng xe nên gộp lại không mất thông tin. Hai bộ synthetic (Hà Nội, Hồ Chí Minh) không thiếu, không lặp giờ nào; đó là lý do hệ thống chưa từng phải xử lý dữ liệu "bẩn".

## 1. Vì sao cần thực nghiệm này

GVHD yêu cầu *"xử lý dữ liệu, nội suy, điền khuyết"*. Hệ thống hiện chỉ dùng dữ liệu synthetic đầy đủ từng giờ. Dữ liệu đo ngoài đường thì có giờ lặp và giờ thiếu. Upload hiện từ chối file có giờ lặp (`backend/app/services/datasets.py`), còn LSTM/GRU lỗi với I-94 ở bước tạo feature (`src/time_series_features.py:37`). Repo đã có module chuẩn hóa theo giờ `src/time_series_preprocess.py` (gộp giờ lặp, chèn giờ thiếu, điền ước lượng, gắn cờ giờ không có số thật). Module này đang được dùng cho LSTM/GRU và dự báo, nhưng nhánh cây chưa dùng. Thực nghiệm này đo dữ liệu và đo module trước khi sửa hệ thống (Khối 1).

## 2. Dữ liệu

| Dataset | Loại | Khoảng thời gian | Số dòng | Ghi chú |
| --- | --- | --- | --- | --- |
| Glasgow GD0801, GD1351, GD1501 | Thật | 10/2019 – 09/2023 | 33.643–33.644 | `data/real/glasgow/` (E0 phần B) |
| I-94 Minneapolis, bản dự án | Thật | 10/2012 – 09/2018 | 40.575 | `data/real/i94-minneapolis/` |
| I-94 gốc tải về | Thật | 10/2012 – 05/2017 | 33.750 | `data/raw/` |
| Hà Nội | Synthetic | 01/2026 – 12/2030 | 43.824 | `data/synthetic/` |
| Hồ Chí Minh | Synthetic | 01/2015 – 12/2030 | 140.256 | `data/synthetic/` |

## 3. Cách làm

1. **Bước 5.1:** với mỗi file, đếm dòng lặp giờ, số giờ lặp có lượng xe khác nhau, số giờ thiếu từ đầu đến cuối file, các đoạn thiếu và độ dài của chúng. Script [scripts/e5_profile_datasets.py](scripts/e5_profile_datasets.py) → `outputs/e5/dataset_profile.csv`, `outputs/e5/gaps.csv`.
2. **Bước 5.2:** gọi đúng các hàm hệ thống đang chạy cho từng bộ: kiểm tra upload `validate_training_csv`; phần dữ liệu của `run_pipeline` (nhánh cây); `prepare_hourly_time_series` → `create_time_series_features` (nhánh LSTM/GRU). Khoảng train = toàn bộ dataset (giá trị form tự điền). Hà Nội làm đối chứng. Script [scripts/e5_system_paths.py](scripts/e5_system_paths.py) → `outputs/e5/system_paths.json`; traceback đầy đủ bằng [scripts/e5_prepare_cache.py](scripts/e5_prepare_cache.py) (lưu cache dữ liệu đã chuẩn hóa, chỉ trên máy).
3. **Bước 5.3:** trên Glasgow GD0801 và I-94 bản dự án, chọn ngẫu nhiên các đoạn có số thật dài 1 giờ, 6 giờ, 1 ngày, 7 ngày (5 seed; 200/80/40/20 đoạn mỗi seed), giấu cả đoạn rồi điền bằng 5 cách: module (`_estimate_target`, ±35 ngày cả trước và sau), chuỗi feature model thật sự dùng (`build_causal_target_series`, chỉ nhìn quá khứ, tính bằng số thực), cùng giờ tuần trước, nối thẳng, lặp giờ trước. Chỉ số WAPE (E1). Script [scripts/e5_imputation_backtest.py](scripts/e5_imputation_backtest.py) → `outputs/e5/imputation_backtest.csv`, `imputation_backtest_causal.csv`, `imputation_examples.csv`.
4. **Bước 5.4:** bấm giờ từng chặng con của `prepare_hourly_time_series` dưới cProfile (một lượt mỗi bộ: tìm chỗ nghẽn; số giây có profiler chỉ dùng để xem tỉ lệ), thời gian thật lấy từ bước 5.2. Script [scripts/e5_profile_preparation.py](scripts/e5_profile_preparation.py) → `outputs/e5/preparation_timing.csv`, `preparation_hotspots.csv`.
5. Bước 5.5: xem notebook.

Notebook từng bước: [notebooks/E5-du-lieu-lap-thieu.ipynb](notebooks/E5-du-lieu-lap-thieu.ipynb) (dựng bằng [scripts/build_e5_notebook.py](scripts/build_e5_notebook.py)).

## 4. Kết quả

**Bảng 1. Lặp và thiếu giờ (bước 5.1)**

| Bộ dữ liệu | Loại | Dòng lặp | Giờ lặp có lượng xe khác nhau | Giờ thiếu | Đoạn thiếu | Đoạn dài nhất |
| --- | --- | --- | --- | --- | --- | --- |
| Glasgow (cả 3 điểm) | Thật | 0 | 0 | 1.420–1.421 (4,0–4,1%) | 26 | 832 giờ (≈ 35 ngày) |
| I-94 bản dự án | Thật | 0 | 0 | 11.976 (22,8%) | 2.588 | 7.386 giờ (≈ 308 ngày) |
| I-94 gốc | Thật | 5.161 (ở 3.638 giờ) | 0 | 11.938 (29,5%) | 2.564 | 7.386 giờ |
| Hà Nội, Hồ Chí Minh | Synthetic | 0 | 0 | 0 | 0 | — |

**Bảng 2. Số giờ thiếu theo độ dài đoạn thiếu**

| Bộ dữ liệu | 1–6 giờ | 7–24 giờ | 1–7 ngày | Trên 7 ngày |
| --- | --- | --- | --- | --- |
| Glasgow GD0801 | 28 (2%) | 128 (9%) | 99 (7%) | 1.165 (82%, 2 đoạn) |
| I-94 bản dự án | 3.048 (25,5%) | 742 (6,2%) | 558 (4,7%) | 7.628 (63,7%, 2 đoạn) |

Đọc thế nào: phần lớn giờ thiếu nằm trong rất ít đoạn dài. I-94 còn có khoảng 2.500 đoạn thiếu ngắn rải khắp các năm.

**Bảng 3. Qua mã hệ thống hiện tại (bước 5.2)**

| Bộ dữ liệu | Upload | Nhánh cây | LSTM/GRU: chuẩn hóa | LSTM/GRU: tạo feature |
| --- | --- | --- | --- | --- |
| Hà Nội (đối chứng) | Đạt | Đạt | 6,7 s | Đạt |
| Glasgow (3 điểm) | Đạt | Đạt | 35–37 s, điền ≈ 1.420 giờ | Đạt |
| I-94 bản dự án | Đạt | Đạt (40.575 dòng) | 299 s, điền 11.976 giờ | **Hỏng** `TypeError` ở `src/time_series_features.py:37` |
| I-94 gốc | **Hỏng** `dataset_timestamp_duplicate` | (nếu được nhận) giữ 5.161 giờ lặp | 319 s | **Hỏng** như trên |

Đọc thế nào: dòng 37 điền giờ thiếu bằng trung vị 168 giờ trước vào cột số nguyên `Int64`; trung vị lẻ `.5` làm pandas báo lỗi. I-94 có 1.179 giờ phải dùng trung vị, 286 giờ lẻ. Glasgow không giờ nào phải dùng (qua được nhờ may). Nhánh cây không chuẩn hóa nên không hỏng nhưng giữ giờ lặp và học trên bản dữ liệu khác LSTM/GRU.

**Bảng 4. Sai số điền đoạn giấu, WAPE % (trung bình ± độ lệch 5 lần chọn; bước 5.3)**

| Bộ dữ liệu | Đoạn | Module | Chuỗi feature | Tuần trước | Nối thẳng | Giờ trước |
| --- | --- | --- | --- | --- | --- | --- |
| Glasgow GD0801 (≈ 155 xe/giờ) | 1 giờ | 16,3 ± 1,6 | 20,6 ± 0,8 | 20,7 ± 0,9 | **15,6 ± 1,2** | 21,0 ± 1,3 |
| | 6 giờ | **17,5 ± 2,0** | 21,8 ± 1,7 | 21,8 ± 1,7 | 26,2 ± 2,3 | 33,8 ± 2,6 |
| | 1 ngày | **16,0 ± 2,3** | 19,0 ± 2,7 | 19,0 ± 2,8 | 36,2 ± 1,0 | 39,3 ± 1,5 |
| | 7 ngày | **20,1 ± 3,2** | 25,1 ± 3,4 | 25,0 ± 3,4 | 41,6 ± 4,6 | 47,2 ± 5,6 |
| I-94 bản dự án (≈ 3.291 xe/giờ) | 1 giờ | 8,0 ± 0,5 | 10,9 ± 0,8 | 10,2 ± 0,9 | **7,7 ± 0,7** | 16,7 ± 1,3 |
| | 6 giờ | **7,3 ± 0,7** | 9,3 ± 1,7 | 8,8 ± 1,2 | 27,2 ± 3,0 | 44,1 ± 5,4 |
| | 1 ngày | **8,7 ± 0,8** | 11,6 ± 1,7 | 11,4 ± 1,3 | 65,7 ± 1,1 | 64,9 ± 0,6 |
| | 7 ngày | **7,3 ± 0,8** | 9,3 ± 0,9 | 9,0 ± 0,8 | 67,0 ± 2,0 | 67,4 ± 2,7 |

Đọc thế nào: từ 6 giờ trở lên module thắng ở cả 5 lần chọn trên cả hai bộ; đoạn 1 giờ nối thẳng nhỉnh hơn (Glasgow thắng 4/5 lần, I-94 3/5 lần). Model không học trên số của module (module nhìn cả tương lai); feature dùng chuỗi chỉ nhìn quá khứ, kém module 2–5 điểm %, và đáp án chỉ lấy giờ thật. Không giờ nào không điền được. Hình [figures/E5-2-sai-so-dien-theo-do-dai.png](figures/E5-2-sai-so-dien-theo-do-dai.png); ví dụ một đoạn 24 giờ [figures/E5-3-vi-du-doan-24-gio.png](figures/E5-3-vi-du-doan-24-gio.png). Ngoại lệ: đoạn 6 giờ sáng 23/11/2012 (ngày sau Lễ Tạ ơn) module đoán cao gấp đôi vì không xét ngày lễ.

**Bảng 5. Chuẩn hóa chậm ở đâu (bước 5.4)**

| Bộ dữ liệu | Giờ điền | Thời gian thật (bước 5.2) | % ở "điền giờ thiếu" | % ở báo cáo tự chấm |
| --- | --- | --- | --- | --- |
| Hà Nội | 0 | 6,7 s | 16% | 84% (≈ 8 s cố định, 500 giờ thử) |
| Glasgow GD0801 | 1.420 | 35 s | 91% | 9% |
| I-94 bản dự án | 11.976 | 299 s | 99% | 1% |

Đọc thế nào: mỗi giờ thiếu tốn khoảng 22 ms (20–26 ms) trên máy dev; thời gian tăng gần như thẳng theo số giờ thiếu (hình [figures/E5-4-thoi-gian-theo-gio-thieu.png](figures/E5-4-thoi-gian-theo-gio-thieu.png)). Trong bước điền của I-94: cột thời tiết dạng số ≈ 76%, loại thời tiết ≈ 11%, lượng xe ≈ 10%. Hàm tìm "cùng giờ, cùng thứ" bị gọi ≈ 191.000 lần cho 11.976 giờ thiếu vì mỗi cột tự tìm lại. Phần dự báo (`predictions.py` `_hourly_context_cached`) cũng chuẩn hóa cả bộ dữ liệu, lưu trong bộ nhớ từng pod API, nên với dữ liệu như I-94, lần dự báo đầu tiên trên mỗi pod sau khởi động/phát hành phải chờ vài phút (chưa đo trên pod).

**Hình 1.** [figures/E5-1-gio-thieu-tren-dong-thoi-gian.png](figures/E5-1-gio-thieu-tren-dong-thoi-gian.png): xám là có dữ liệu, cam là thiếu. I-94 có khối thiếu 08/2014 → 06/2015 và một vùng ghi chập chờn 09/2015 → 05/2016 (khoảng 1.570 đoạn thiếu rất ngắn). Ba điểm Glasgow thiếu cùng thời điểm.

## 5. Kết luận và đề xuất

**Quy tắc đã duyệt (bước 5.5, 13/12):** U1 kiểm tra trước, lưu sau; gộp giờ lặp lúc lưu và lưu bản đã gộp, giữ file gốc. U2 từ chối khi < 90 ngày giờ thật. U3 báo cáo khi kiểm tra, cảnh báo thiếu > 20% hoặc đoạn > 7 ngày. T1 khoảng train ≥ 60 ngày giờ thật; T2 chừa ≥ 30 ngày sau ngày kết thúc train; T3 form chặn trước, API chặn dự phòng, retrain tự động giữ nguyên. P1 sửa dòng 37; P2 nhánh cây dùng dữ liệu chuẩn hóa; P3 tăng tốc bước điền, kết quả giống hệt. S1 đo chuẩn hóa trên pod thật, chưa Activate model dữ liệu thật cho tới khi đo xong; S2 kiểm drift với dữ liệu quá khứ. Không làm lúc này: ngày lễ, đồng hồ mô phỏng. Bản đầu Q1–Q9 bị thay vì mâu thuẫn ngưỡng và thiếu điều kiện dữ liệu sau train (CD gọi trang dự báo của mọi vùng active). Vùng cho dữ liệu thật: tạo mới "Glasgow". Đối chiếu hệ thống thật: lượt HN `eaa337f6` (12/12 21:31, khoảng 01/03–01/07/2026) hoàn tất 5 model trong 3,7 phút.

Sau bước 5.1: giờ lặp xử lý bằng gộp là an toàn với dữ liệu hiện có. Giờ thiếu cần xử lý theo độ dài đoạn thiếu, và giờ điền không được dùng làm đáp án khi train/đánh giá.

Sau bước 5.4: chậm nằm ở bước điền (mỗi cột tự tìm lại giờ lân cận); sửa bằng tìm một lần cho mỗi giờ thiếu dùng chung mọi cột (kết quả phải giống hệt) và chuẩn hóa một lần lúc upload rồi lưu lại cho train và dự báo dùng chung.

Sau bước 5.3: cách điền của module đáng tin (tốt nhất từ 6 giờ trở lên, WAPE 7–20%), không cần thay thuật toán; nên báo cho admin tỉ lệ giờ điền vì ngày lễ/bất thường điền sai nhiều.

Sau bước 5.2, bốn chỗ cần sửa: (1) upload từ chối giờ lặp; (2) lỗi trung vị lẻ ở `time_series_features.py:37`; (3) nhánh cây không chuẩn hóa dữ liệu; (4) chuẩn hóa chậm với dữ liệu thiếu nhiều (I-94 ≈ 5 phút).

**Kết quả áp dụng (13/12, nhánh `feat/k1-real-data-quality`, trước khi phát hành):**

| Quy tắc | Đã làm | Kiểm chứng |
| --- | --- | --- |
| U1–U3 | "Check file" quét, không lưu gì; "Save dataset" kiểm lại, gộp giờ lặp, lưu bản gộp, file gốc ở `original/` | 7 file thật/tạo sinh; I-94 gốc gộp 5.161 dòng (kiểm 2,4 s), các file khác < 0,3 s; HN/HCM lưu nguyên từng byte |
| T1–T3 | Form chặn trước kèm lý do; API trả 422; retrain tự động không đổi | Khoảng 2017–2020 của sự cố HN 12/12 bị chặn với lý do rõ |
| P1 | Chỉ chuỗi cần trung vị mới thành số thực | LSTM I-94 chạy hết đường (trước hỏng `TypeError`) |
| P2 | **Không sửa** pipeline cây: model cây không dùng lag nên giờ thiếu không hại; giờ lặp đã được U1 gộp lúc lưu | Glasgow, I-94 train LightGBM đạt; synthetic giữ nguyên |
| P3 | Tìm giờ lân cận một lần cho mỗi giờ thiếu, dùng chung cho mọi cột | Giống hệt bản cũ trên pandas 3.0.2 (máy) và 2.3.3 (production); trên máy I-94 299 → 38,7 s, Glasgow ~35 → 4,8 s |
| S1 | Đo trên pod nháp (1 CPU): Glasgow 12 s, I-94 **101–106 s** (> 90 s) → lưu sẵn dữ liệu đã chuẩn hóa lúc lưu dataset; phục vụ đọc bản lưu, khác mã/khác file thì tự tính | Test bản lưu = bản tính; chưa Activate model dữ liệu thật trước khi phát hành |
| S2 | Không cần sửa: drift đã bỏ qua vùng có dữ liệu quá khứ với lý do rõ | Test vùng 2019–2020 → `SKIPPED` |

**Kết quả trên production (13/12, sau PR #41 và #42):** người dùng tạo vùng, lưu dataset thật, train trên Kaggle CPU (5 model) và Activate model được chọn. Số liệu đọc từ DB và MinIO (chỉ đọc).

| Vùng | Dataset | Khoảng train | Lượt train | Thời gian train | Model chọn (MAE kiểm định chéo ± độ lệch / MAE test) |
| --- | --- | --- | --- | --- | --- |
| Glasgow | GD0801, 33.644 giờ, 10/2019–09/2023, thiếu khoảng 4% | 01/10/2019–10/01/2020 | `07f38ab7` | 4 phút 10 giây | RandomForest 40,07 ± 4,78 / 37,81 |
| Minneapolis | I-94 bản dự án, 40.575 giờ, 10/2012–09/2018, thiếu khoảng 23% | 01/01/2013–01/01/2015 | `05de7084` | 6 phút 30 giây | RandomForest 274,96 ± 42,64 / 213,28 |

| Model | Glasgow: MAE kiểm định chéo / test | Minneapolis: MAE kiểm định chéo / test |
| --- | --- | --- |
| RandomForest (chọn) | 40,07 ± 4,78 / 37,81 | 274,96 ± 42,64 / 213,28 |
| XGBoost | 40,86 ± 5,79 / – | 291,80 ± 34,60 / – |
| LightGBM | 44,16 ± 6,80 / – | 286,06 ± 30,89 / – |
| LSTM | 44,71 ± 5,85 / 32,85 | 767,80 ± 397,04 / 298,78 |
| GRU | 42,61 ± 4,62 / 29,58 | 580,50 ± 198,92 / 289,88 |

"–": hệ thống chỉ chạy test cuối cho model cây được chọn và cho LSTM/GRU.

- **Cả 5 model chạy hết đường trên hai bộ dữ liệu thiếu giờ.** Trước K1, LSTM/GRU hỏng với I-94 (`TypeError`, P1), và upload từ chối I-94 gốc vì lặp giờ (U1).
- **Model được chọn theo MAE kiểm định chéo**, không theo MAE test. Ở Glasgow, GRU có MAE test thấp hơn RandomForest (29,58 so với 37,81) nhưng MAE kiểm định chéo cao hơn, nên không được chọn.
- **Ở Minneapolis, LSTM/GRU dao động rất lớn giữa các lần kiểm định chéo** (độ lệch 397 và 199). Khoảng train kết thúc 01/01/2015, nên chứa phần đầu khối thiếu 08/2014–06/2015 (khoảng 5 tháng của khoảng train). Đây là giả thuyết, chưa kiểm: các fold rơi vào đoạn thiếu dài có ít giờ thật để đánh giá. Quy tắc T1 chỉ đếm tổng số giờ thật (≥ 60 ngày) nên khoảng này vẫn hợp lệ.
- **Lưu I-94 mất 102,4 s để tính dữ liệu đã chuẩn hóa (S1).** Lúc đó việc tính nằm trong request lưu, nên trang admin đứng ở 100% và F5 không thấy gì. PR #42 chuyển việc này sang chạy nền: lưu trả lời ngay, danh sách dataset hiện "đang chuẩn bị". Glasgow tính 13,1 s.
- **Sau CD:** trang dự báo Glasgow trả lời 0,5–0,6 s. RandomForest đang dùng là loại `legacy_sklearn`, không đọc dữ liệu chuẩn hóa theo giờ. Bản lưu sẵn chỉ dùng cho LSTM/GRU và cây có lag; với Glasgow, đọc bản lưu sẵn mất 0,3 s (35.064 giờ).

## 6. Giới hạn

- Chỉ đo các file dự án đang giữ; dữ liệu người dùng upload sau này có thể có kiểu lỗi khác (ví dụ lặp giờ với lượng xe khác nhau, dấu thời gian lệch múi giờ).
- Ba điểm Glasgow thiếu cùng thời điểm, nên thực chất chỉ là một mẫu về kiểu thiếu.
- Bước 5.3 chỉ giấu các đoạn mà hai đầu có số thật và cách đầu/cuối dữ liệu hơn 42 ngày; đoạn thiếu thật ở sát đầu dữ liệu (như Glasgow 16/10/2019) khó điền hơn.
- Kết quả production chỉ có một lượt train cho mỗi vùng; độ dao động lớn của LSTM/GRU ở Minneapolis chưa được tách nguyên nhân.
- Module điền cả thời tiết (nhìn ±35 ngày) và các cột thời tiết này được dùng làm feature; chưa đo ảnh hưởng.
