# E8 — Hệ thống có dùng được cho một bài toán dự báo khác không? (thuê xe đạp theo giờ)

> **Cập nhật:** 21/12/2026 · **Trạng thái:** đã chạy, đã kiểm (chạy trên production thật, số liệu đo lại bằng mã của hệ thống); người dùng tạm chấp nhận (21/12).
> **Kết luận ngắn:** Thêm bài toán **dự báo số lượt thuê xe đạp mỗi giờ ở Washington D.C.** (UCI Bike Sharing, 2011–2012) mà **không sửa dòng nào trong mã huấn luyện, chọn model, SHAP, Drift hay CI/CD**. Phần phải thêm là một hồ sơ bài toán (khoảng 50 dòng) và một script dựng dữ liệu. Phần phải sửa là chữ trên giao diện (12 tệp đọc tên bài toán từ API thay vì ghi cứng "traffic"). Trên production, lượt train đầu (Kaggle CPU, 4 phút 40 giây) chọn **GRU**. Trên tháng 12/2012, khoảng thời gian model chưa từng thấy, GRU sai trung bình **37,9 lượt/giờ** (WAPE 22,7%), tốt hơn cách đoán "giờ này tuần trước" **42%**. Chạy bài toán thứ hai cũng làm lộ **3 lỗi** mà bài toán giao thông không gặp: thiếu `pyarrow` trong image, dự báo âm, và tên cột có dấu cách với LightGBM. Cả 3 đã sửa và phát hành (PR #55).

## 1. Vì sao cần thực nghiệm này

Đề cương hứa một hệ thống MLOps dự báo theo giờ, không chỉ một mô hình cho lưu lượng xe. PR #53 (21/12) gom mọi thông tin riêng của một bài toán vào một **hồ sơ bài toán** (`ProblemProfile` trong `src/problem_profiles.py`): cột mục tiêu, cột đầu vào, kiểu dữ liệu, khoảng giá trị hợp lệ, đơn vị, nhãn hiển thị. Phần lõi của hệ thống chỉ đọc hồ sơ.

Thực nghiệm này kiểm chứng điều đó bằng một bài toán thật thứ hai, chạy hết vòng đời trên production: tạo vùng → tải dữ liệu → train → Activate → dashboard, Model Quality, tầm quan trọng đặc trưng.

**Tiêu chí:**
1. Mã huấn luyện và vận hành dùng lại nguyên, chỉ thêm hồ sơ.
2. Bài toán giao thông không đổi: so cũ/mới 4 vùng giao thông thì 0 khác biệt.
3. Model thắng phải tốt hơn cách đoán "giờ này tuần trước" trên dữ liệu chưa thấy.

## 2. Dữ liệu

| Mục | Giá trị |
| --- | --- |
| Nguồn | UCI Bike Sharing Dataset (Capital Bikeshare, Washington D.C.), tệp `hour.csv`; giấy phép CC BY 4.0 |
| Khoảng | 01/01/2011 → 31/12/2012, theo giờ, múi giờ America/New_York |
| Sau khi dựng | 17.379 dòng, sha256 `808e33aea4ad…` (`data/real/bike-sharing-dc/BikeRentals_Washington_DC_2011_2012.csv`) |
| Mục tiêu | `rentals`: tổng lượt thuê trong giờ, trung bình 189, cao nhất 977 |
| Đầu vào | nhiệt độ, nhiệt độ cảm nhận, độ ẩm, tốc độ gió, ngày lễ, `weather_situation` (4 loại: Clear, Mist, Light rain or snow, Heavy rain or snow) |

Script `data/real/build_bike_dataset.py` (fetch / build / check) tải tệp zip gốc, kiểm sha256 và dựng lại CSV đúng từng byte.

Nhiệt độ trong tệp gốc đã chuẩn hóa về 0–1. Readme ghi "chia 41", nhưng trang UCI ghi công thức theo giờ (t − t_min)/(t_max − t_min) với t_min = −8, t_max = 39. Script dùng công thức theo giờ. Lý do: với cách "×41", Washington không có giờ nào dưới 0,82 °C, không hợp với mùa đông ở đây. Công thức theo giờ cho −7,1…39 °C, trung bình tháng 1 là 3,2 °C và tháng 7 là 27,5 °C.

## 3. Dùng lại, phải sửa, phải thêm

| Phần của hệ thống | Bài toán thuê xe | Ghi chú |
| --- | --- | --- |
| Kiểm và lưu dataset, chuẩn hóa giờ (lấp giờ thiếu, giờ lặp) | **Dùng lại nguyên** | Đọc kiểu cột và khoảng hợp lệ từ hồ sơ |
| Đặc trưng (lịch, sin/cos giờ, lịch sử mục tiêu `rentals_history_*`, one-hot) | **Dùng lại nguyên** | Tiền tố lịch sử lấy từ hồ sơ |
| Train 5 model (RF, XGBoost, LightGBM, LSTM, GRU), CV, chọn model, Kaggle CPU | **Dùng lại nguyên** | Lượt train ghi `problem_profile` vào cấu hình |
| SHAP, bộ chọn đặc trưng, Drift (PSI trên cột mục tiêu), Model Quality | **Dùng lại nguyên** | Drift gửi `rentals_psi` thay cho `traffic_volume_psi` |
| API dự báo, dashboard, bộ nhớ đệm model, CI/CD, DB, kho file | **Dùng lại nguyên** | Không đổi schema DB, không thêm kho |
| Hồ sơ `BIKE_RENTALS` | **Phải thêm** | Khoảng 50 dòng trong `src/problem_profiles.py` |
| Script dựng dữ liệu, CSV, test 14 ca trên dữ liệu thật | **Phải thêm** | `data/real/build_bike_dataset.py`, `tests/test_bike_rentals_profile.py` |
| API vùng trả thêm trường `problem` | **Phải sửa** (chỉ thêm trường) | Giao diện cũ bỏ qua trường mới, giao diện mới gặp API cũ thì dùng chữ giao thông |
| Chữ trên giao diện (12 tệp) | **Phải sửa** | `frontend/src/problemText.js` đọc `problem`; thiếu trường thì giữ chữ giao thông từng ký tự |
| Mức Light / Moderate / Busy / Heavy | **Phải sửa** | Ngưỡng cố định 1800/3600/5200 xe → `levels` trong hồ sơ (thuê xe 50/150/320) |
| Trang Drift | **Phải sửa** | Chỉ nhận `traffic_volume_psi` → nhận mọi `<cột>_psi` |

Mã huấn luyện (`src/`) chỉ đổi đúng một tệp: tệp hồ sơ.

**Tiêu chí 2:** chạy cùng một script đọc trên pod nháp với mã cũ và mã mới cho 4 vùng giao thông (dự báo, dashboard, Model Quality 168 giờ, tầm quan trọng đặc trưng). Kết quả: 0 khác biệt, ngoài trường mới và mốc giờ. So từng số trên lưới thử: 9/9 khớp.

## 4. Kết quả trên production

### 4.1 Lượt train đầu

Lượt `af3890e9` (21/12, 19:38 → 19:43, Kaggle CPU, 5 model) huấn luyện trên khoảng 01/01/2011 → 01/12/2012. Tháng 12/2012 được để riêng làm dữ liệu phục vụ.

| Model | CV MAE (lượt/giờ) | Test MAE |
| --- | --- | --- |
| **GRU (thắng)** | **57,52 ± 16,59** | **43,82** |
| LSTM | 60,58 ± 14,02 | 44,83 |
| RandomForest | 61,16 ± 22,53 | 91,60 |
| LightGBM | 61,59 | — |
| XGBoost | 62,02 | — |

Trên phần test (2.434 giờ), cách đoán "giờ này tuần trước" sai 67,14, nên GRU tốt hơn 34,7%. Theo tầm quan trọng đặc trưng (SHAP) của GRU, model dựa nhiều nhất vào **giờ trong ngày** (34%) và **số lượt thuê các giờ trước** (30,8%).

### 4.2 Tháng 12/2012: dữ liệu model chưa thấy

Số liệu đo bằng chính chức năng Model Quality của hệ thống (chế độ replay, 3 cửa sổ: 336 + 336 + 72 giờ) trên bản production `5d6ea93`. Mã chạy trong pod API, mọi lệnh ghi bị chặn và không lệnh nào bị gọi. Dữ liệu ở `outputs/e8/replay_dec2012.json`.

| | Giá trị |
| --- | --- |
| Số giờ có dự báo và thực tế | 742 (2 giờ của cửa sổ thứ hai không có số liệu) |
| GRU: MAE / WAPE | **37,85 lượt/giờ / 22,7%** (lượt thuê thực tế trung bình 166,7) |
| "Giờ này tuần trước": MAE (740 cặp) | 65,47 |
| GRU so với cách đoán tuần trước | **tốt hơn 42,1%** |
| Số ngày GRU sai ít hơn | 21/31 ngày |
| Giờ bị chặn về 0 (model ra số âm) | 15 giờ, lúc đêm; thực tế trung bình 5,9 lượt |

![Tuần 03–09/12/2012](figures/E8-1-tuan-03-09-12-2012.png)

*Cách đọc hình 1:* đường đen là thực tế, đường xanh là GRU, đường cam nét đứt là "giờ này tuần trước". Ngày thường có hai đỉnh (giờ đi làm sáng và chiều), cuối tuần có một đỉnh buổi trưa. GRU bám theo đỉnh và đáy. Cách đoán tuần trước sai lớn khi tuần trước khác thường, ví dụ ngày 04/12 và chiều Chủ nhật 09/12.

![Sai số từng ngày tháng 12/2012](figures/E8-2-sai-so-tung-ngay-12-2012.png)

*Cách đọc hình 2:* mỗi điểm là sai số trung bình của một ngày. Những ngày bình thường, hai cách sai gần như nhau, và GRU thua 10 ngày với chênh lệch nhỏ. Cách đoán tuần trước hỏng nặng quanh lễ (21–27/12: sai tới 200 lượt/giờ) vì tuần trước lễ đông người, còn tuần lễ thì vắng. GRU nhìn số lượt các giờ vừa qua nên điều chỉnh theo. Tuy vậy, sai số của GRU trong tuần lễ vẫn cao so với số lượt thực tế (22–26/12: MAE 48,6 khi thực tế trung bình 50,1).

### 4.3 Ba lỗi bài toán thứ hai làm lộ ra

| Lỗi | Vì sao bài toán giao thông không gặp | Sửa (PR #55, phát hành 21/12 20:44) |
| --- | --- | --- |
| Image api/tree/neural thiếu `pyarrow`, nên bản chuẩn hóa sẵn của dataset mới bị `failed` và mỗi pod phải chuẩn hóa lại từ CSV | 4 vùng giao thông có bản chuẩn hóa dạng cũ, tạo trước khi chuyển sang Parquet (17/12); dataset thuê xe là dataset đầu tiên lưu sau đó | Thêm `pyarrow` vào 3 tệp thư viện của role. Thêm test: mọi thư viện mà mã của một role import phải có trong tệp thư viện của role đó. Dataset Washington tự chuyển `ready` ở lần dự báo đầu sau phát hành |
| Dự báo âm (dashboard hiện −7, −10 lượt lúc đêm) | Lưu lượng xe ít khi gần 0, còn lượt thuê lúc 3–4 giờ sáng chỉ vài lượt | Mọi chỗ API đổi đầu ra model thành dự báo đều giữ dự báo trong khoảng hợp lệ mà hồ sơ khai báo (≥ 0). Sau phát hành dashboard có 0 số âm |
| LightGBM đổi tên `weather_situation_Heavy rain or snow` thành `…Heavy_rain_or_snow`: báo cáo SHAP LightGBM `failed`; khi phục vụ, cột mưa bị điền 0 | Tên loại thời tiết giao thông không có dấu cách | Khi phục vụ và khi tính SHAP, hệ thống nhận ra tên mà LightGBM đã đổi. Test huấn luyện LightGBM trên mã hóa thuê xe thật và kiểm dự báo lúc phục vụ bằng đúng lúc train |

Lỗi thứ ba không ảnh hưởng dự báo đã phục vụ, vì model đang dùng là GRU. Báo cáo SHAP LightGBM của lượt đầu vẫn ở trạng thái `failed`; lượt train sau sẽ có báo cáo đầy đủ.

## 5. Kết luận

- **Tiêu chí 1 đạt.** Bài toán mới chỉ cần hồ sơ, dữ liệu và chữ trên giao diện. Pipeline huấn luyện, chọn model, giải thích, theo dõi Drift và triển khai dùng lại nguyên.
- **Tiêu chí 2 đạt.** 4 vùng giao thông không đổi: 0 khác biệt khi so cũ/mới.
- **Tiêu chí 3 đạt.** Trên tháng 12/2012 model chưa thấy, GRU tốt hơn cách đoán tuần trước 42% (37,9 so với 65,5 lượt/giờ).
  **Ghi chú 25/12:** con số này có được khi GRU **được biết số lượt thật của giờ ngay trước**. Lúc cần dự báo cho ngày mai thì chưa ai có số đó. Đo lại trên 10–12/2012 ([E11](E11-lstm-gru-du-bao-ca-ngay.md) mục 4.2): GRU loại này sai 16,6% khi biết giờ trước, nhưng 26,2% khi phải tự đoán cả ngày; cách đoán tuần trước sai 32,1%. GRU loại mới, dự báo cả ngày từ 00:00, sai 20,1%.
- **Bài học:** một bài toán thứ hai là phép thử tốt cho các giả định ngầm, như "mục tiêu không gần 0" hay "tên loại không có dấu cách". Ba lỗi trên chỉ lộ ra khi chạy bài toán mới trên hệ thống thật.
- **Giới hạn:**
  - Chỉ một lượt train và một tháng phục vụ.
  - Model Quality ở chế độ "gần đây" luôn hiện 0/168 giờ với dataset lịch sử, vì cửa sổ tính theo đồng hồ thật. Điều này đúng với mọi vùng dùng dữ liệu cũ, kể cả Glasgow và Minneapolis.
  - Tuần lễ vẫn khó dự báo, kể cả với GRU.

## 6. Chạy lại

```bash
# Dựng lại CSV từ tệp zip gốc và kiểm
python data/real/build_bike_dataset.py check
# Test bài toán thuê xe (dữ liệu thật) và các lỗi của PR #55
python -m unittest tests.test_bike_rentals_profile tests.test_forecast_bounds tests.test_lightgbm_names tests.test_role_requirements
# Hình và số tháng 12/2012 (đọc outputs/e8/replay_dec2012.json + CSV)
python experiments/scripts/e8_figures.py
```

Số replay tháng 12/2012 lấy từ `backend.app.services.model_quality.get_model_quality(mode="reference", window="replay", start_at=…, hours=336)`, chạy trong pod API production với mọi lệnh ghi bị chặn. Lần đo: 21/12/2026 20:47, bản `5d6ea93`.

## 7. Nguồn tham khảo

- Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894. Giấy phép CC BY 4.0; công thức nhiệt độ theo giờ lấy từ trang dataset https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset.
- Fanaee-T, H., & Gama, J. (2013). Event labeling combining ensemble detectors and background knowledge. *Progress in Artificial Intelligence*, pp. 1–15. Springer Berlin Heidelberg. doi:10.1007/s13748-013-0040-3. Mục "License" trong `Readme.txt` của tệp dữ liệu yêu cầu trích dẫn bài này.
