# Auto retrain theo vùng

Admin bật/tắt **Auto retrain** tại tab Drift cho vùng đang chọn. Lựa chọn
được lưu ngay trên server; không cần bấm Check now để lưu. Đổi vùng, chuyển
tab hoặc tải lại trang sẽ đọc lại lựa chọn của đúng vùng đó.

Vùng chưa từng lưu lựa chọn mặc định **tắt**, kể cả vùng đã tồn tại trước
bản cập nhật. Checkbox cũ chỉ nằm trong bộ nhớ giao diện, không có cấu hình
bền vững để chuyển đổi; admin cần bật lại những vùng muốn tự động retrain.

- Lịch Airflow vẫn kiểm tra drift ở các vùng đủ điều kiện. Chỉ vùng đã bật
  mới được tự động tạo lượt retrain khi phát hiện drift.
- Tham số `auto_retrain=true` của lịch/request không tự bật một vùng; `false`
  vẫn có thể ngăn retrain cho riêng lần kiểm tra. Công tắc toàn hệ thống,
  kiểm tra training đang chạy và thời gian chờ giữa các lượt vẫn được giữ.
- Retrain thủ công là thao tác riêng; tắt Auto retrain không cấm admin tự train,
  và không hủy lượt train đã được đưa vào hàng chờ hoặc đang chạy.
- Trong lúc tải/lưu lựa chọn, checkbox và Check now tạm khóa. Lưu lỗi sẽ có
  thông báo và giao diện đọc lại trạng thái server để tránh giữ tick chưa được xác nhận.

## Ba mức: Bình thường, Cảnh báo, Retrain (theo thực nghiệm E9)

Mỗi lần kiểm được xếp vào một mức, theo ba tiêu chí:

| Tiêu chí | Đo bằng | Cài đặt |
| --- | --- | --- |
| Thay đổi lớn cỡ nào | PSI của cột mục tiêu | cảnh báo khi > `drift_traffic_psi_threshold = 1.0`; retrain ngay khi > `drift_traffic_retrain_psi_threshold = 1.5` |
| Kéo dài bao lâu | Số ngày kiểm liên tiếp trên ngưỡng cảnh báo, cùng một model | `drift_warning_checks = 3` (0 = tắt) |
| Model đoán kém đi bao nhiêu | MAE 7 ngày gần nhất so với 7 ngày đầu sau mốc train | `drift_error_growth_threshold = 0.5` (tăng quá 50%) |

- **Bình thường** (`normal`): PSI ≤ 1,0. Không làm gì.
- **Cảnh báo** (`warning`): 1,0 < PSI ≤ 1,5. Chỉ ghi và hiện lên tab Drift. Admin vẫn bấm Retrain now được.
- **Retrain** (`retrain`): PSI > 1,5; hoặc đang cảnh báo đủ 3 ngày liên tiếp; hoặc đang cảnh báo mà sai số tăng quá 50%.

Cách đếm:

- Một ngày tính một lần, dù bấm Check now nhiều lần; lấy lần kiểm mới nhất của ngày đó. Ngày bị bỏ qua (thiếu giờ) không cộng cũng không xóa số đếm. Đổi model active thì đếm lại từ đầu.
- Sai số chỉ được đo khi đang ở mức Cảnh báo, và khi model đã có ít nhất 14 ngày dữ liệu sau mốc train, mỗi tuần đủ 80% số giờ. Không đo được (thiếu giờ, dịch vụ dự báo đang bận) thì tiêu chí này im lặng, lần kiểm vẫn xong.

Mức lưu trong JSON của `drift_checks`: `summary.drift_level`, `summary.drift_level_reason` (`large_change`, `repeated_warning`, `error_growth`), `summary.warning_checks`, `summary.error_growth`. Không đổi schema: Cảnh báo dùng trạng thái `drift_detected` có sẵn. Lần kiểm lưu trước bản này không có mức và hiện như cũ. Luật nằm ở `backend/app/services/drift_levels.py`.

Số đo ở [E9](../../experiments/E9-tai-huan-luyen-ba-muc.md): sai số cả năm ngang cách cũ (retrain ngay khi PSI > 1,0), báo nhầm ít hơn ở nhóm dò; đổi lại, thay đổi có PSI trong khoảng 1,0–1,5 được retrain chậm hơn khoảng 2 ngày. Kiểm lại với đầu vào mới của nhóm cây ([E10](../../experiments/E10-dau-vao-nhom-cay.md), mục 4.6): kết luận và bốn ngưỡng không đổi.

## Khi nào hệ thống tự retrain (theo thực nghiệm E3)

Mỗi ngày lúc 00:00 (DAG `traffic_region_drift_monitoring`), backend kiểm lần lượt **mọi vùng** đang bật và có
model active (`drift_max_regions_per_run = 0`). Trước 26/12/2026 giá trị này là 1, nên mỗi ngày chỉ một vùng được
kiểm: có 6 vùng thì mỗi vùng 6 ngày mới tới lượt. Với mỗi vùng, backend so **7 ngày
gần nhất** với **30 ngày ngay trước `train_end_date`** của model active, như cũ.
Từ bản này, **drift được quyết định bằng chính số xe**:

| Tín hiệu | Dùng để | Ngưỡng |
| --- | --- | --- |
| PSI của `traffic_volume` (hàm `calculate_traffic_drift` trong `src/feature_drift.py`) | **Cảnh báo và retrain** | cảnh báo 1,0; retrain 1,5 (ba mức ở trên) |
| PSI/JS của 13 cột thời tiết, ngày lễ | Chỉ **hiển thị tham khảo** | như cũ (0,2 / 0,15, ≥ 2 cột) |
| Tuổi dữ liệu của model active (ngày kiểm − `train_end_date`) | **Retrain định kỳ** | `drift_scheduled_retrain_days = 56` (0 = tắt) |

Lý do và số đo ở [E3](../../experiments/E3-drift-retrain.md): tín hiệu thời tiết
báo ≈ 98% kể cả khi chắc chắn không có drift (điểm J = 0); PSI số xe > 1,0 báo
nhầm 5%, phát hiện giảm đột ngột 30% sau 5 ngày; với model hiện tại sai số giảm
đều theo số lần retrain nên cần thêm retrain định kỳ. [E14](../../experiments/E14-lich-train-du-phong.md)
(26/12/2026) nới lịch từ 28 thành **56 ngày**: số lần train lại giảm gần một nửa, sai số chỉ tăng khoảng 1%.

Quy tắc tự retrain (chỉ khi vùng bật **Auto retrain** và công tắc toàn hệ thống bật):

1. **Mức Retrain** → retrain, lý do `traffic_drift`. Bỏ qua (`candidate_pending`)
   nếu trong 28 ngày qua (`drift_pending_candidate_days`, không phụ thuộc lịch) đã có lượt retrain tự động **từ chính model active này**
   — model mới của lượt đó đang chờ Activate, retrain lại chỉ lặp cùng việc.
   Admin bấm Check now kèm force vẫn retrain được.
2. Chưa tới mức Retrain, **dữ liệu của model active đã cũ ≥ 56 ngày** và 56 ngày qua chưa
   có lượt retrain tự động nào (không tính lượt lỗi/hủy) → retrain, lý do `scheduled`.
3. Các chặn cũ giữ nguyên: đang có training chạy (`training_already_running`),
   thời gian chờ 72 giờ (`cooldown_active`).

Một lần kiểm cần ít nhất **126 giờ có dữ liệu** (75% của 7 × 24) trong mỗi khung
(`drift_min_window_rows`). Trước 15/12/2026 là đủ 168 giờ, nên thiếu 1 giờ là bỏ
qua cả tuần (K2 câu 1.4, E3 mục 4.5); từ 15/12 là 151 giờ (90%); từ 16/12 là 126 giờ
(thực nghiệm E7: bắt thêm được các lần giảm đột ngột mà không báo nhầm thêm).
Lần bị bỏ qua ghi rõ số giờ có và số giờ cần.

Lượt retrain vẫn có `trigger_source = feature_drift` (các dịch vụ khác nhận ra lượt
retrain theo trường này) và thêm `trigger_reason` = `traffic_drift` hoặc `scheduled`.
Model mới vẫn là **candidate**, admin xem và Activate như trước (`drift_auto_promote`
vẫn tắt). Bấm Activate, trang chấm model mới và model đang chạy trên cùng một tuần
sau mốc train của cả hai (`GET /admin/model-versions/{id}/comparison`); model mới kém
hơn hoặc không so được thì hỏi lại trước khi đổi. Không đổi schema DB: PSI số xe, tuổi dữ liệu và lý do nằm trong JSON
của `drift_checks` (`summary.traffic_psi`, `summary.weather_drift_detected`,
`summary.model_data_age_days`, `retrain_reason`, `traffic`).

Tab Drift: ba ô tiêu chí **Traffic change (PSI)**, **Warning days**, **Model error growth**, ô thời tiết ghi
"(reference)", trạng thái **Scheduled retrain** nền xanh dương (không phải cảnh
báo), lý do retrain/bỏ qua bằng lời, lịch sử có cột Traffic PSI và lý do. Lần
kiểm lưu trước bản này vẫn hiển thị như cũ.

## API và lưu trữ

Chỉ admin được GET/PATCH `/api/v1/admin/regions/{region_id}/drift-settings`.
PATCH nhận `{"auto_retrain": true}` hoặc `false`; response trả `region_id`
và `auto_retrain`. Không nhận null, chuỗi boolean hoặc field thừa.

Thiết lập dùng bảng AuditLog hiện có, action `region_drift_settings_updated`,
entity_type `region`, entity_id là UUID vùng. Lần đổi giá trị ghi before/after
và admin thực hiện; đọc bản mới nhất, mặc định false khi chưa có bản ghi.
Khóa hàng Region để tuần tự hóa cập nhật giữa các API, giữ thứ tự sự kiện
khi đồng hồ replica lệch nhẹ. Không cache theo process/localStorage, không
thêm schema hay yêu cầu migration runtime cho bản cập nhật này.

## Kiểm chứng

`tests/test_drift_settings.py` kiểm lưu/đọc qua session khác, cách ly vùng,
quyền admin, đầu vào và chặn dispatch ngoài lựa chọn. Training được giả lập.
`tests/test_drift_levels.py` kiểm ba mức: từng nhánh của luật, đếm ngày, đo sai số, chuỗi ngày kiểm lưu vào DB tạm.
`experiments/scripts/e9_step7_check_levels.py` so `_check_region` với luật của thực nghiệm trên dữ liệu thật.
`tests/test_drift_traffic_decision.py` kiểm PSI số xe, quyết định retrain theo số xe và theo lịch, `candidate_pending`,
lượt lỗi/hủy không chặn lịch, công tắc vùng và `trigger_reason`. `frontend/tests/driftText.test.js` kiểm chữ hiển thị;
`frontend/tests/check_drift_ui.py` kiểm tab Drift với API giả (lý do retrain, lần kiểm cũ, 1440/390/320 px).
`scripts/drift/check_auto_retrain_ui.py` kiểm bản frontend build với API giả:
đổi vùng, tải lại trang, phản hồi chậm và lỗi lưu; không thay cấu hình hay train thật.
