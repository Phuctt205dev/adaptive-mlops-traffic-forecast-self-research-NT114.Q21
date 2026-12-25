# E6 — XAI: model dựa vào thông tin nào, và tự bỏ bớt thông tin khi retrain có đáng không?

> **Cập nhật:** 16/12/2026 · **Trạng thái:** đã chạy, đã kiểm (3 seed, 2 bộ dữ liệu thật); chờ người dùng xác nhận.
> **Kết luận ngắn:** SHAP xếp hạng thông tin đúng (che thông tin xếp đầu làm model kém 36%, che thông tin xếp cuối gần như không đổi) và giúp tìm ra lỗi của model: RandomForest hệ thống dùng nhiệt độ thay cho giờ, và vì không được biết số xe quá khứ nên thua cách "chép cùng giờ tuần trước" (sai 44 so với 20 xe/giờ trên Glasgow); cho nó biết số xe tuần trước thì sai số giảm gần một nửa. Bộ chọn SHAP tự động của hệ thống quyết định đúng cả 18/18 lần (nhận khi bỏ được, từ chối khi bỏ sẽ kém 12–15%), nhưng với model cây lợi ích nhỏ (model không nhẹ hơn, dự báo không nhanh hơn) còn mỗi lượt retrain lâu hơn 2–3 lần. Điểm yếu tìm được: SHAP lấy trung bình trên mọi giờ nên thông tin "hiếm mà mạnh" như ngày lễ bị chấm thấp; trên I-94 nó chiếm 76% phần sai số mà bản đề xuất làm mất.

## 1. Vì sao cần thực nghiệm này

Đề cương hứa phần giải thích model (XAI). Hệ thống đã có ba thứ: báo cáo SHAP cho cả 5 model, trang **Feature Importance**, và **bộ chọn SHAP** tự bỏ bớt thông tin ít quan trọng khi retrain ([SHAP_RETRAIN_SELECTION.md](../docs/guides/SHAP_RETRAIN_SELECTION.md), [FEATURE_IMPORTANCE.md](../docs/guides/FEATURE_IMPORTANCE.md)). Chưa có số đo nào cho thấy giải thích đó đúng, có ích, và việc tự bỏ bớt có đáng không.

Thực nghiệm làm theo cách "đoán trước rồi kiểm": mỗi bước một câu hỏi, người làm đoán trước, chạy, đọc một hình. Câu đoán được ghi lại cạnh kết quả.

**Từ ngữ dùng trong file này.** *Thông tin* (feature): những gì model nhìn để đoán số xe (giờ, thứ, thời tiết…); hệ thống gom thành **nhóm** (ví dụ giờ = `hour`, `hour_sin`, `hour_cos`); model cây có 15 nhóm, LSTM/GRU có 17. *SHAP*: chia con số dự báo thành "mức trung bình + phần mỗi thông tin cộng/trừ". *Bộ chọn*: giữ các nhóm đứng đầu cộng lại đủ 95% tổng điểm SHAP, train lại bản rút gọn, chỉ nhận nếu sai số kiểm chéo tăng không quá 2%.

## 2. Dữ liệu

| Dataset | Loại | Khoảng train | Phần chấm (Final Test, model chưa thấy) | Ghi chú |
| --- | --- | --- | --- | --- |
| Glasgow GD1351_R | Thật | 10/2019 – 02/2023 (28.597 giờ) | 15/02 – 30/09/2023 (5.046 giờ) | Đường nội thành, ≈ 100–450 xe/giờ |
| I-94 Minneapolis (bản dự án) | Thật | 10/2012 – 2017 (34.489 giờ) | 6.086 giờ cuối, 119 giờ ngày lễ | Cao tốc, đến ≈ 7.000 xe/giờ; ngày lễ đánh dấu cả 24 giờ |
| Các lượt retrain trên production | Thật (Glasgow) và synthetic (Hà Nội) | — | — | Đọc DB chỉ đọc 16/12 (bước 0) |

Khoảng train và tỉ lệ chia (15% cuối làm Final Test, 3 lần kiểm chéo theo thời gian) giống cấu hình web và [E1](E1-chi-so-danh-gia.md).

## 3. Cách làm

Mọi bước chạy offline trên máy Windows, dùng đúng mã của hệ thống: chuẩn bị dữ liệu `src.preprocess`, train `src.train` (qua `src.pipeline`), retrain có bộ chọn `src.pipeline.run_pipeline` với `feature_selection={"enabled": True, "mode": "refresh"}` (đúng thứ retrain do Drift gửi). Không đụng DB, kho file hay cụm. Model là **nhánh cây của hệ thống**: chỉ nhận lịch (giờ, thứ, tháng, ngày lễ, cuối tuần) và thời tiết, **không** nhận số xe quá khứ. Sai số chấm trên Final Test bằng MAE (số xe sai trung bình mỗi giờ). Bước 3–4b lặp 3 seed (42, 7, 2026).

| Bước | Câu hỏi | Script | Kết quả |
| --- | --- | --- | --- |
| 0 | Hệ thống thật đã quyết định gì? | đọc DB chỉ đọc (`training_runs.configuration_json`) | bảng ở 4.0 |
| 1 | Trang Feature Importance nói gì? | trang web (ảnh người dùng chụp) | 4.1 |
| 2 | Vì sao model đoán ra con số này cho một giờ? | [e6_step2_one_hour.py](scripts/e6_step2_one_hour.py) | `outputs/e6/step2_one_hour.json` |
| 3 | Che một thông tin rồi train lại thì kém đi bao nhiêu? | [e6_step3_hide_inputs.py](scripts/e6_step3_hide_inputs.py) | `step3_hide_inputs.json` |
| 3b | Vì sao "chép cùng giờ tuần trước" thắng? | [e6_step3b_last_week.py](scripts/e6_step3b_last_week.py) | `step3b_last_week.json` |
| 3c | Cho model biết số xe tuần trước thì sao? | [e6_step3c_add_last_week.py](scripts/e6_step3c_add_last_week.py) | `step3c_add_last_week.json` |
| 4 | Bộ chọn tự động của hệ thống có đáng không? | [e6_step4_system_selector.py](scripts/e6_step4_system_selector.py) | `step4_system_selector.json` |
| 4b | I-94: bộ chọn đã bỏ nhầm thông tin gì? | [e6_step4b_what_was_lost.py](scripts/e6_step4b_what_was_lost.py) | `step4b_what_was_lost.json` |

Bước 4 đo cho từng model: quyết định của bộ chọn, MAE bản đủ và bản đề xuất trên Final Test, thời gian train model cuối, RAM tăng thêm khi train (lấy mẫu RSS mỗi 10 ms), thời gian dự báo cả Final Test, dung lượng model (pickle), và thời gian cả lượt retrain có/không bộ chọn. Thời gian là một máy, một lần mỗi seed; dùng để so tương đối.

## 4. Kết quả

### 4.0 Bước 0 — hệ thống thật đã quyết định gì (đọc DB 16/12)

| Lượt retrain | Model cây (15 nhóm) | LSTM/GRU (17 nhóm) |
| --- | --- | --- |
| Hà Nội 07/11 (synthetic) | cả 3 **giữ đủ** (bản rút gọn kém 3–5% trên kiểm chéo) | **rút gọn** còn 10–11 nhóm, sai số bằng hoặc tốt hơn |
| Hà Nội 12/11 | chỉ LightGBM rút gọn (7 nhóm) | giữ đủ |
| Glasgow 15/12 (thật) | cả 3 **rút gọn** còn 11 nhóm (RF 32,0 → 31,7) | rút gọn còn 12–13 nhóm (GRU 35,4 → 33,3) |

Một lượt 17/11 dùng lại profile cũ (`reuse`) bị lỗi; các lượt từ 19/11 không bật bộ chọn (train đầu). Bộ chọn trên production vừa nhận vừa từ chối, nhưng các số này là sai số kiểm chéo, chưa có Final Test hay chi phí — bước 4 đo bù.

### 4.1 Bước 1 — trang Feature Importance (Glasgow, lượt train đang dùng)

Trung bình 5 model: Time of day 25,4%, Day of week 10,5%, Temperature 9,4%, Past traffic volume 8,4%. RandomForest (đang phục vụ): Time of day 37,4%, Temperature 15,4%, Day of week 13,3%. LSTM: Past traffic volume 19,0%, Time of day 17,7%.

**Đọc thế nào:** % là phần trung bình mà thông tin đó làm con số dự báo thay đổi — không phải độ đúng, không cho biết tăng hay giảm. Mỗi model xếp khác nhau vì nhìn khác nhau: RF chỉ thấy thời điểm cần đoán; LSTM đọc chuỗi 72 giờ trước nên dựa vào số xe quá khứ. *Người dùng đoán:* các model đều coi Time of day → Dew point là quan trọng — đúng ý chính.

### 4.2 Bước 2 — vì sao RF đoán ra con số này

![Hai giờ được giải thích](figures/e6_step2_one_hour.png)

**Đọc thế nào:** bắt đầu từ mức trung bình 219 xe, mỗi thanh cộng (xanh) hoặc trừ (cam), cộng hết ra con số model đoán. Thứ Hai 12/06/2023 8 giờ: giờ +18, thứ +7 → đoán 235 (thật 274). Chủ nhật 3 giờ: giờ −78, thứ −14 → đoán 149 (thật 104). Thanh **Temperature +12 lúc 3 giờ sáng** là model dùng sai: đêm 15°C ấm hơn thường lệ nên model "tưởng" giống ban ngày và cộng thêm xe. *Người dùng đoán:* số xe quá khứ đẩy/kéo mạnh nhất — RF không có thông tin này; mạnh nhất là giờ trong ngày.

### 4.3 Bước 3 — che một thông tin rồi train lại

![Che thông tin](figures/e6_step3_hide_inputs.png)

| Che | MAE (xe, 3 seed) | So với đủ |
| --- | --- | --- |
| Không che | 43,5 | — |
| Snowfall + Visibility (xếp cuối) | 43,6 | +0,1% |
| Temperature | 43,6 | +0,3% |
| Temperature + Dew point | 44,0 | +1,2% |
| Day of week | 49,4 | +13,4% |
| Time of day (xếp đầu) | 59,1 | +35,7% |

**Đọc thế nào:** thứ hạng SHAP đúng ở hai đầu. Nhưng Temperature được chấm 15,4% mà che chỉ kém 0,3%: giờ trong ngày và điểm sương mang cùng thông tin nên **bù** cho nhau. SHAP cao chưa chắc là không bỏ được; SHAP thấp thì bỏ được. Vì vậy bộ chọn phải train lại và đo, không tin SHAP một mình. Các seed lệch nhau < 0,2 xe. *Người dùng đoán:* che Time of day kém nhất — **đúng**; che Temperature thì tốt lên — chưa đúng (gần như không đổi).

### 4.4 Bước 3b–3c — vì sao "chép cùng giờ tuần trước" thắng, và cách sửa

![Một tuần, ba đường](figures/e6_step3b_last_week.png)

Cách chép cùng giờ tuần trước sai 19,9 xe/giờ trên Final Test, RF hệ thống sai 43,5. Hình trái (tuần 12–18/06/2023): đường chép bám sát số thật (sai 14), RF hụt nhiều đoạn (sai 39). Hình phải: RF học từ dữ liệu có năm 2021 vắng (194 xe/giờ) nên mốc trung bình 219 thấp hơn năm 2023 (248); RF đoán thấp khoảng 33 xe/giờ. RF không được xem số xe gần đây nên không biết mức xe đã đổi. Đây là nguyên nhân câu 1.1 của K2 không đạt ([E4](E4-san-sang-chiu-loi-chiu-tai.md) mục 4.5).

Cách chép yếu quanh ngày lễ (cả dữ liệu Glasgow): ngày thường sai 34, tuần này là lễ 51, tuần trước là lễ 49; ví dụ 8 giờ 09/01/2023 thật 415, chép 02/01 (nghỉ bù) ra 128.

![Thêm số xe tuần trước](figures/e6_step3c_add_last_week.png)

| Cách (4.808 giờ có tuần trước, 3 seed) | Mọi giờ | Tuần thường | Tuần có lễ (197 giờ) |
| --- | --- | --- | --- |
| Chép cùng giờ tuần trước | **19,9** | **19,6** | 27,2 |
| RF hệ thống | 44,0 | 44,2 | 39,1 |
| RF + số xe tuần trước (thêm 2 thông tin: số xe 168 giờ trước, tuần trước có phải lễ) | 23,3 | 23,2 | 26,0 |
| RF đoán **phần chênh** so với tuần trước | 23,4 | 23,4 | **24,4** |

**Đọc thế nào:** ý tưởng "lấy mốc tuần trước rồi cộng trừ" (người dùng đề xuất ở bước 3b) giảm sai số gần một nửa và thắng cách chép ở tuần có lễ, nhưng vẫn thua cách chép ở tuần thường. Hình SHAP bên phải giải thích: "Traffic last week" +34 xe, rồi các thông tin thời tiết cộng trừ lung tung (Dew point −6, Temperature +6, Air pollution −6) — trên tuyến này chênh lệch giữa các tuần chủ yếu là ngẫu nhiên, model học phải trùng hợp từ thời tiết. Time of day chỉ còn −2 (bước 2: +18) vì số xe cùng giờ tuần trước đã chứa thông tin giờ. Bước này **không sửa hệ thống**; nó là bằng chứng cho đề xuất ở mục 5.

### 4.5 Bước 4 — bộ chọn SHAP tự động của hệ thống

![Bộ chọn của hệ thống](figures/e6_step4_system_selector.png)

| | Glasgow | I-94 |
| --- | --- | --- |
| Đề xuất bỏ (3 seed như nhau) | 5–6 nhóm thời tiết: mây, mưa, tuyết, tầm nhìn, loại thời tiết, điểm sương/độ ẩm | 9–10 nhóm: thêm **Holiday**, gió, ô nhiễm |
| Sai số kiểm chéo bản rút gọn | +0,0% đến +1,8% → **nhận** (9/9) | +4,6% đến +8,0% → **từ chối** (9/9) |
| MAE Final Test nếu dùng bản đề xuất | RF +0,3%, XGBoost +1,0%, LightGBM −0,2% | RF +14,7%, XGBoost +12,5%, LightGBM +13,5% |
| Cả lượt retrain (trung bình) | tắt 28 s → bật **84 s** | tắt 69 s → bật **137 s** |
| Train model cuối | RF 15,1 → 10,7 s; XGBoost/LightGBM < 1 s, không đổi | RF 19,5 → 8,3 s; XGBoost/LightGBM < 1,2 s |
| Dung lượng model | RF 239 MiB → 240 MiB; XGBoost 1,3 MiB; LightGBM 0,8 MiB — không đổi | RF 297 → 298 MiB; không đổi |
| Dự báo cả Final Test | 10–150 ms, không đổi rõ | không đổi rõ |
| RAM tăng thêm khi train | RF ≈ 245–250 MiB cả hai bản; XGBoost 16 → 4 MiB | RF ≈ 300–315 MiB; XGBoost 20 → 4 MiB |

**Đọc thế nào:** bộ chọn quyết định đúng cả 18 lần (2 dataset × 3 model × 3 seed): bản nó nhận không làm Final Test kém quá 1,7%, bản nó từ chối thì sẽ kém 11,9–15,3%. Nhưng với model cây, bỏ bớt thông tin **không làm model nhẹ hơn hay dự báo nhanh hơn** (cây vẫn mọc sâu như cũ), chỉ RF train cuối nhanh hơn ≈ 30–55%, trong khi cả lượt retrain lâu hơn 2–3 lần vì mỗi lần kiểm chéo phải tính SHAP và train thêm bản rút gọn. Lượt I-94 seed 2026 nhanh bất thường (32 s) vì model thắng là LightGBM; hệ thống chỉ fit cuối và tính SHAP cho model thắng. *Người dùng đoán:* bộ chọn nhận — đúng ở Glasgow, sai ở I-94; train nhanh hơn — chỉ đúng ở bước fit cuối của RF, cả lượt retrain thì lâu hơn.

### 4.6 Bước 4b — I-94: bỏ nhầm thông tin gì?

![Thông tin bị bỏ nhầm](figures/e6_step4b_what_was_lost.png)

Trả lại từng nhóm bị bỏ vào bản đề xuất (9 lần): **Holiday lấy lại 76%** phần sai số bị mất (65–85%), gió 18%, điểm sương 14%, các nhóm khác ≈ 0 hoặc âm (nhiễu). Sai số giờ ngày lễ: bản đủ 453, bản đề xuất **921** xe/giờ; ngày thường 216 → 237. Bản đề xuất có trả lại Holiday: ngày lễ 309 (tốt hơn cả bản đủ), mọi giờ 227,5 (vẫn kém bản đủ ≈ 3%).

**Đọc thế nào:** SHAP là trung bình trên mọi giờ; ngày lễ chỉ khoảng 2–3% số giờ nên Holiday bị chấm thấp và rơi vào phần đuôi, dù mỗi ngày lễ thiếu nó model sai gấp đôi. Bộ chọn không mắc lỗi này nhờ bước train lại và đo với ngưỡng 2%. *Người dùng đoán:* trả lại Holiday thì mất gần hết phần kém — đúng phần lớn (76%).

## 5. Kết luận và đề xuất

1. **Giải thích của hệ thống đáng tin và có ích.** Thứ hạng SHAP khớp với việc che thông tin (bước 3). SHAP còn bắt được lỗi suy luận (nhiệt độ thay cho giờ, bước 2) và chỉ ra nguyên nhân model Glasgow thua cách chép tuần trước (không có số xe quá khứ, bước 3b).
2. **Bộ chọn tự động an toàn nhưng ít lợi cho model cây.** 18/18 quyết định đúng; không làm model nhẹ hơn hay dự báo nhanh hơn; retrain lâu hơn 2–3 lần. Với LSTM/GRU, production cho thấy bộ chọn có lúc giảm sai số (GRU Glasgow 35,4 → 33,3) — chưa đo chi phí offline vì chạy CPU mất nhiều giờ (hạn chế).
3. **Điểm yếu của SHAP trung bình:** thông tin hiếm mà mạnh (ngày lễ) bị chấm thấp (bước 4b).

Đề xuất cải tiến hệ thống. **X2 và X3 đã phát hành 16/12** (PR #44, CD run 149): retrain cây giữ đủ thông tin, Holiday luôn được giữ; thử offline seed 42, một lượt retrain Glasgow 83,9 → 28,8 s, I-94 159,4 → 83,2 s, model thắng và MAE Final Test không đổi. **X1 để sau** (người dùng xem lại).

| # | Đề xuất | Bằng chứng | Ảnh hưởng dự kiến |
| --- | --- | --- | --- |
| X1 | Cho model cây thông tin "số xe cùng giờ tuần trước" (+ tuần trước có phải lễ), hoặc đoán phần chênh so với tuần trước | 4.4: MAE 44 → 23 trên Glasgow | Sửa gốc câu 1.1 K2; cần đổi cả train và chuỗi dự báo. **Đã làm 24/12**, xem [E10](E10-dau-vao-nhom-cay.md) |
| X2 | Bộ chọn luôn giữ Holiday, hoặc không xếp hạng thông tin hiếm chỉ bằng điểm trung bình | 4.6: Holiday chiếm 76% phần mất | Đề xuất rút gọn I-94 bớt sai; hiện bước 2% vẫn chặn được |
| X3 | Tắt bước rút gọn cho model cây (giữ SHAP để giải thích) | 4.5: lợi nhỏ, retrain ×2–3 | Retrain cây nhanh hơn; giữ cho LSTM/GRU. **Đo lại 25/12** với LSTM, GRU mới (16 đầu vào): bộ chọn bỏ 2–3 đầu vào, final test không lượt nào tệ hơn quá 0,7%, xem [E11](E11-lstm-gru-du-bao-ca-ngay.md) mục 4.5 |

Hạn chế: một máy Windows (sklearn 1.8.0, pandas 3.0.2 khác bản khóa image 1.9.0/2.3.3); thời gian một lần mỗi seed; một cảm biến Glasgow (GD1351_R); LSTM/GRU chỉ có số production (kiểm chéo), không có Final Test offline (đã có ở [E11](E11-lstm-gru-du-bao-ca-ngay.md) mục 4.5, với LSTM/GRU loại mới); bước 3c chỉ RF trên Glasgow.

## 6. Chạy lại

Từ gốc repo, `.venv` (Python 3.11.9; scikit-learn 1.8.0, XGBoost 3.2.0, LightGBM 4.7.0, SHAP 0.50.0, pandas 3.0.2, NumPy 2.4.4):

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -X utf8 experiments/scripts/e6_step2_one_hour.py          # ≈ 30 s
& $py -B -X utf8 experiments/scripts/e6_step3_hide_inputs.py        # ≈ 5 phút
& $py -B -X utf8 experiments/scripts/e6_step3b_last_week.py         # ≈ 30 s
& $py -B -X utf8 experiments/scripts/e6_step3c_add_last_week.py     # ≈ 2 phút
& $py -B -X utf8 experiments/scripts/e6_step4_system_selector.py <thư mục tạm ngoài repo>   # ≈ 20 phút
& $py -B -X utf8 experiments/scripts/e6_step4b_what_was_lost.py     # ≈ 10 phút, sau bước 4
```

Vẽ lại hình không train lại: `e6_step3_hide_inputs.py --draw`, `e6_step4_system_selector.py --draw`. Bước 4 lưu sau mỗi dataset/seed; chạy lại cùng lệnh sẽ tiếp tục từ chỗ dừng (xóa `outputs/e6/step4_system_selector.json` để chạy từ đầu).
