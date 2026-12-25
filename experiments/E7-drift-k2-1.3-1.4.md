# E7 — Vì sao Drift còn trượt K2 câu 1.3 và 1.4, và sửa được đến đâu?

> **Cập nhật:** 16/12/2026 · **Trạng thái:** đã chạy, đã kiểm (bước 4 chạy lại toàn bộ replay, khớp đúng ước tính bước 3); chờ người dùng xác nhận.
> **Kết luận ngắn:** Câu 1.3 chỉ trượt ở I‑94 khi số xe **giảm 10%**. Nguyên nhân: nhóm giờ đông xe nhất của I‑94 rất hẹp, nên giảm 10% là nhóm đó trống hẳn, và riêng một nhóm trống đã đẩy PSI lên khoảng 1,15, vượt ngưỡng 1,0. Câu 1.4 trượt vì hai lý do: có tuần không đủ giờ dữ liệu để kiểm, và ở Glasgow, khi số xe giảm 30% đúng mùa vắng thì PSI không vượt ngưỡng. Đã thử 5 cách quyết định Drift, quét ngưỡng, và đổi độ dài cửa sổ kiểm. **Không cách nào đạt cùng lúc cả 1.3 lẫn 1.4**: sửa câu này thì câu kia tụt. Cải tiến dùng được là hạ số giờ tối thiểu mỗi cửa sổ từ **151 xuống 126** (75% của 7 × 24). Nhờ đó I‑94 đạt 1.4 (giảm 30%: 86% → 90%; giảm 50%: 86% → 92%), giảm dần đạt 100%, số ngày bình thường bị bỏ qua giảm khoảng một nửa, và báo nhầm không tăng. Bảng chấm K2 vẫn ở 20/23, vì Glasgow còn thiếu 1 model ở câu 1.4 (88%, cần 90%).

## 1. Vì sao cần thực nghiệm này

Sau vòng 1 của E4, K2 đạt 20/23 câu; ba câu còn trượt là 1.1, 1.3 và 1.4 ([E4](E4-san-sang-chiu-loi-chiu-tai.md), mục chấm lại). Câu 1.1 cần đổi model (để sau, xem X1 ở [E6](E6-xai-chon-dac-trung.md); đã đổi ngày 24–25/12 cho cả năm mô hình, xem [E10](E10-dau-vao-nhom-cay.md) và [E11](E11-lstm-gru-du-bao-ca-ngay.md)). Câu 1.3 và 1.4 hỏi về cách hệ thống phát hiện Drift:

- **1.3** — số xe đổi nhẹ ±10%: không nên báo. Yêu cầu: báo ở ≤ 10% số lần kiểm.
- **1.4** — số xe giảm đột ngột 30% hoặc 50%: phải báo nhanh. Yêu cầu: ≥ 90% số model được báo trong 7 ngày.

E4 giữ nguyên ngưỡng PSI 1,0 theo E3. Thực nghiệm này kiểm xem có cách nào đạt cả hai câu mà không làm hỏng các câu đang đạt (1.2, 1.5, 1.6, 1.7) hay không.

**Từ ngữ dùng trong file này.**
- *Lần kiểm*: mỗi ngày, hệ thống so 7 ngày gần nhất (*current*) với 30 ngày trước `train_end` (*reference*).
- *PSI*: chia các giờ của reference thành 10 nhóm theo số xe, mỗi nhóm 10% số giờ. Các giờ của current được xếp vào cùng các mốc đó. Nhóm nào lệch xa 10% thì làm PSI tăng. PSI > 1,0 thì báo Drift.
- *Bỏ qua*: cửa sổ có ít giờ dữ liệu hơn mức tối thiểu (`drift_min_window_rows`) thì không kiểm.

## 2. Dữ liệu

| Dataset | Loại | Số model (mốc `train_end`) | Ghi chú |
| --- | --- | --- | --- |
| Glasgow GD0801 | Thật + mô phỏng drift | 17 | Dữ liệu gần đủ giờ |
| I‑94 Minneapolis | Thật + mô phỏng drift | 51 | Đầu năm 2016 chỉ có 400–500 giờ dữ liệu mỗi tháng |
| Glasgow GD0801 / GD1351_R / GD1501_A | Thật (COVID 2020) | 3 cảm biến | Câu 1.6 |

Các kịch bản (giống E4) chỉ đổi dữ liệu từ ngày đổi C = `train_end` + 14 ngày; reference giữ nguyên dữ liệu thật: bình thường, ±10%, giảm đột ngột 30% và 50%, giảm dần 30% trong 8 tuần, mất dữ liệu 3/7/14 ngày. Mỗi model được kiểm mỗi ngày từ `train_end` + 7 đến + 84 ngày.

## 3. Cách làm

Mọi bước chạy offline trên máy Windows, phát lại đúng luật của hệ thống (`scripts/k2b3_drift_replay.py` gọi `src.feature_drift.calculate_traffic_drift`). Không đụng DB, kho file hay cụm. Cách chấm giống E4: lấy các lần kiểm từ ngày C trở đi và không tính lần bị bỏ qua.

| Bước | Câu hỏi | Script | Kết quả |
| --- | --- | --- | --- |
| 1 | Vì sao 1.3 và 1.4 trượt? | [e7_step1_why_fail.py](scripts/e7_step1_why_fail.py) | `outputs/e7/step1_why_fail.json`, hình bước 1 |
| 2 | Đổi cách quyết định Drift (5 phương án) thì sao? | [e7_step2_options.py](scripts/e7_step2_options.py) | `step2_options.json` |
| 2b | Có ngưỡng nào đạt cả hai câu không? | [e7_step2b_threshold_sweep.py](scripts/e7_step2b_threshold_sweep.py) | `step2b_sweep.json`, hình bước 2b |
| 3 | Đổi độ dài cửa sổ và số giờ tối thiểu thì sao? | [e7_step3_window_hours.py](scripts/e7_step3_window_hours.py) | `step3_window_hours.json` |
| 4 | Chạy lại toàn bộ với 126 giờ (cả reference lẫn current, như hệ thống) | `k2b3_drift_replay.py 126` + [e7_step4_min_hours.py](scripts/e7_step4_min_hours.py) | `step4_min_hours.json`, hình bước 4 |

## 4. Kết quả

### 4.1 Bước 1 — vì sao trượt

![Vì sao trượt](figures/e7_step1_why_fail.png)

**Câu 1.3.** Chỉ trượt ở I‑94 khi **giảm** 10%: báo 21,5% số lần kiểm (Glasgow 1,0%; tăng 10% thì cả hai gần 0%). Người dùng hỏi: *"Là sao mà tăng 10% thì không thấy thanh vàng mà giảm 10% thì cái thanh nó dài vậy?"*. Câu hỏi này dẫn đến nguyên nhân:

- Nhóm đông xe nhất (nhóm 10) của I‑94 **rất hẹp**: bắt đầu từ 84% số xe của giờ đông nhất (Glasgow từ 71%).
- Giảm 10% làm giờ đông nhất rơi xuống dưới mốc này, nên **nhóm 10 trống**. Một nhóm trống tự nó cộng khoảng 1,15 vào PSI, tức đã vượt ngưỡng.
- Nhóm đông nhất trống ở 23% số lần kiểm của I‑94, chỉ 0,7% ở Glasgow. 99% số lần báo khi giảm 10% rơi đúng vào lúc nhóm này trống.
- Ví dụ: model I‑94 có `train_end` 20/05/2016. Mốc của nhóm 10 là 6.050 xe, giờ đông nhất là 7.260 xe. PSI lúc bình thường là 0,2, khi tăng 10% là 0,08, khi giảm 10% là 1,41.

Tăng 10% không gây chuyện này, vì các giờ đông lên vẫn nằm trong nhóm 10 (nhóm cuối không có trần).

**Câu 1.4.** Các model bị sót khi giảm đột ngột 30%:
- Glasgow có 3/17 model mà PSI lớn nhất chỉ đạt 0,35–0,53. Lần giảm rơi vào mùa vắng, nên tuần sau khi giảm vẫn giống tháng tham chiếu.
- I‑94 có 6/51 model không có tuần nào đủ 151 giờ (đầu năm 2016 dữ liệu thưa), và 1 model có PSI dưới ngưỡng.

### 4.2 Bước 2 — đổi cách quyết định Drift

| Phương án | Cách làm | Kết quả |
| --- | --- | --- |
| A | Như hệ thống: PSI > 1,0 | Đúng số E4 (8/11 ô đạt) |
| B | Mỗi model có ngưỡng riêng = p95 PSI các tuần trong năm trước `train_end`, không dưới 1,0 | **Y hệt A**: ngưỡng tính ra luôn là 1,0 |
| C | Phải vượt ngưỡng **2 ngày liền** | 1.4 sụp: Glasgow −30% còn 18%, I‑94 còn 10%. Lý do: hệ thống thường báo đúng vào ngày thứ 7 sau khi đổi, ngày thứ 8 đã ngoài cửa sổ chấm |
| D | B + 2 ngày liền | Giống C |
| E | PSI "không nhóm trống": cộng thêm 1 giờ vào mỗi nhóm trước khi tính | Sửa được 1.3 (I‑94 −10% còn 0,5%), nhưng ở ngưỡng 1,0 thì Glasgow −30% còn 12%, I‑94 63%, giảm dần 29% / 73% |

Phương án E ra từ phát hiện nhóm trống ở bước 1 (ý của người dùng): nếu nhóm trống là thủ phạm thì làm cho không nhóm nào trống hẳn.

**Bước 2b — quét ngưỡng.** Với A và E, thử ngưỡng từ 0,3 đến 2,0.

![Quét ngưỡng](figures/e7_step2b_threshold_sweep.png)

**Không ngưỡng nào đạt cả hai câu.**
- A cần ngưỡng ≥ 1,45 để 1.3 đạt. Khi đó Glasgow −30% chỉ còn 71%.
- E cần ngưỡng ≤ 0,55 để không bỏ sót nhiều. Khi đó Glasgow −30% cũng chỉ 71%.

Hai câu kéo ngưỡng về hai phía ngược nhau.

### 4.3 Bước 3 — đổi cửa sổ và số giờ tối thiểu

Thử cửa sổ current 3, 4, 5, 7 ngày × số giờ tối thiểu 90% hoặc 75% × phương án A hoặc E × lưới ngưỡng (16 tổ hợp, mỗi tổ hợp tìm ngưỡng tốt nhất).

- **Không tổ hợp nào đạt 11/11; tốt nhất là 10/11.** Mọi tổ hợp 10/11 đều trượt hoặc 1.3 ở I‑94, hoặc 1.4 ở Glasgow. Ví dụ:
  - cửa sổ 3 ngày, 75%, A@1,6: chỉ trượt 1.3 I‑94 (17,9%);
  - cửa sổ 3 ngày, 75%, E@0,625: chỉ trượt Glasgow −30% (82%).
- Cửa sổ ngắn bắt nhanh hơn nhưng báo nhầm nhiều hơn (I‑94 bình thường tới 5%), và phải đổi ngưỡng mà E3 đã chọn. Vì thế không đề xuất.
- **Cải tiến dùng được:** giữ cửa sổ 7 ngày, giữ A và ngưỡng 1,0, chỉ hạ số giờ tối thiểu xuống 75% (126 giờ). Ở bước 3 mới hạ cho current; bước 4 chạy lại với cả hai cửa sổ.

### 4.4 Bước 4 — chạy lại toàn bộ với 126 giờ

Chạy lại `k2b3_drift_replay.py 126` (47.991 lần kiểm). Mức tối thiểu áp cho cả reference lẫn current, đúng như hệ thống. Kết quả khớp đúng ước tính ở bước 3.

![151 và 126 giờ](figures/e7_step4_min_hours.png)

| Câu | Chỉ số | 151 giờ (đang chạy) | 126 giờ (đề xuất) | Yêu cầu |
| --- | --- | --- | --- | --- |
| 1.2 | Bình thường: % lần kiểm báo (Glasgow / I‑94) | 0% / 1,8% | 0% / 1,8% | ≤ 5% |
| 1.3 | Giảm 10%: % báo (Glasgow / I‑94) | 1,0% / 21,5% ❌ | 1,1% / **20,7%** ❌ | ≤ 10% |
| 1.4 | Giảm đột ngột 30%: model được báo trong 7 ngày (Glasgow) | 14/17 = 82% ❌ | **15/17 = 88%** ❌ | ≥ 90% |
| 1.4 | Giảm đột ngột 30% / 50% (I‑94) | 86% / 86% ❌ | **90% / 92%** ✅ | ≥ 90% |
| 1.5 | Giảm dần 30% trong 63 ngày (Glasgow / I‑94) | 100% / 96% | 100% / **100%** | ≥ 90% |
| 1.6 | COVID: số cảm biến Glasgow báo trước 30/03/2020 | 3/3 | 3/3 | 3/3 |
| 1.7 | Mất dữ liệu: báo hơn lúc bình thường (điểm %) | 0 / 0,6 | 0 / 0,6 | ≤ 5 |
| — | Ngày bình thường bị bỏ qua vì thiếu giờ (Glasgow / I‑94) | 8,3% / 9,6% | **4,7% / 5,8%** | — |
| | **Số ô đạt** | **8/11** | **9/11** | |

Model còn sót khi giảm 30% với 126 giờ:
- **Glasgow 2/17**: đều do mùa vắng (PSI lớn nhất 0,35 và 0,40). Thêm giờ dữ liệu không giúp được.
- **I‑94 5/51**: 4 model đầu năm 2016 vẫn không có tuần nào đủ 126 giờ; 1 model PSI chỉ 0,52.

**Ảnh hưởng tới bảng chấm K2:** câu 1.4 tính chung cả hai dataset, nên vẫn ❌ (Glasgow 88%). Tổng vẫn **20/23**, nhưng câu 1.4 nay chỉ thiếu **1 model** Glasgow.

## 5. Kết luận và đề xuất

1. **Câu 1.3 và câu 1.4 đòi hai việc ngược nhau** với cùng một chỉ số PSI số xe. Nâng ngưỡng hoặc làm PSI "mềm" đi thì bớt báo khi giảm 10%, nhưng cũng bỏ sót lần giảm 30% rơi vào mùa vắng. Đã thử 5 phương án, 2 kiểu PSI, 16 tổ hợp cửa sổ/số giờ và cả lưới ngưỡng; không có tổ hợp nào đạt hết.
2. **Giữ ngưỡng 1,0 (theo E3).** Bỏ sót một lần giảm mạnh nghĩa là model dự báo sai nhiều tuần. Còn báo thừa khi giảm 10% chỉ tạo một model ứng viên: không tự Activate, và từ vòng 1 của E4, Activate có so sánh trước. Theo đáp án E3, chỉ 2/26 lần báo đầu khi giảm 10% ở I‑94 là đáng retrain ([q13_truth.json](outputs/k2b3/q13_truth.json)).
3. **Đã áp dụng (nhánh `feat/e7-drift-min-hours`, chưa phát hành):** `drift_min_window_rows` 151 → 126. Tài liệu [DRIFT_AUTO_RETRAIN.md](../docs/guides/DRIFT_AUTO_RETRAIN.md) và test [test_drift_missing_hours.py](../tests/test_drift_missing_hours.py) đã sửa theo; E3 có ghi chú là E3 chạy với 151 giờ.

Hướng để sau (người dùng: "Lưu lại để xem xét sau"): **phát hiện Drift bằng sai số của model** (MAE tăng) thay vì chỉ so phân bố số xe. Hướng này khớp tiêu chí "độ chính xác giảm" của retrain đa tiêu chí trong đề cương, và không bị chuyện mùa vắng che. Muốn thử nhanh thì dùng model thay thế là trung bình cùng giờ, cùng thứ.

Hạn chế:
- Chỉ có một cảm biến Glasgow (GD0801) cho các kịch bản mô phỏng.
- Kịch bản drift là nhân số xe sau ngày C với một hệ số, đơn giản hơn drift thật.
- Ngưỡng đạt của K2 do người viết câu hỏi đặt, không phải chuẩn chung.

## 6. Chạy lại

Từ gốc repo, `.venv` (Python 3.11.9, pandas 3.0.2, NumPy 2.4.4, matplotlib):

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -X utf8 experiments/scripts/e7_step1_why_fail.py            # vài giây, đọc drift_replay_checks_151.csv
& $py -B -X utf8 experiments/scripts/e7_step2_options.py             # vài phút; --score-only để chấm lại từ cache
& $py -B -X utf8 experiments/scripts/e7_step2b_threshold_sweep.py    # sau bước 2
& $py -B -X utf8 experiments/scripts/e7_step3_window_hours.py        # vài phút
& $py -B -X utf8 experiments/scripts/k2b3_drift_replay.py 126        # ≈ 3 phút
& $py -B -X utf8 experiments/scripts/e7_step4_min_hours.py           # cần drift_replay_checks_151.csv và _126.csv
```

`k2b3_drift_replay.py` không có tham số thì đọc số giờ tối thiểu từ cấu hình hệ thống (nay là 126).

## 7. Nguồn tham khảo

Không dùng tài liệu tham khảo ngoài. Cách tính PSI là mã của hệ thống (`src/feature_drift.py`); ngưỡng 1,0 lấy từ [E3](E3-drift-retrain.md).
