# Nhóm mô hình cây: dự báo cả ngày từ 00:00

Áp dụng cho RandomForest, XGBoost, LightGBM huấn luyện từ 24/12/2026
(`model_family = tree_day_ahead`). Lý do đổi và số đo: [E10](../../experiments/E10-dau-vao-nhom-cay.md).

## Mô hình nhìn gì

Mỗi ngày được dự báo một lần, lúc **00:00** của ngày đó. Mỗi dòng là một giờ, gồm:

| Nhóm | Cột (ví dụ với `traffic_volume`, `temperature`) |
| --- | --- |
| Lịch của giờ cần đoán | `hour`, `day`, `month`, `is_weekend`, `is_holiday` |
| Cùng giờ của những ngày trước | `traffic_volume_lag_24h`, `_48h`, `_72h`, `_168h`, `_336h`; `traffic_volume_same_hour_mean_7d` |
| Trước 00:00 | `traffic_volume_1h_before_day`, `_2h_`, `_3h_`; `traffic_volume_mean_24h_before_day`, `_mean_168h_before_day` |
| Thời tiết đã đo | `temperature_last_before_day`, `temperature_mean_24h_before_day` (và 9 cột thời tiết còn lại) |

Không cột nào được đo trong chính ngày cần dự báo, kể cả thời tiết. Tên cột theo hồ sơ bài toán, nên
thuê xe có `rentals_lag_24h`, `feels_like_temperature_last_before_day`…

**Một chỗ tính duy nhất:** `src/day_ahead_features.py`. Huấn luyện (`src/pipeline.py`), dự báo
(`backend/app/services/predictions.py`) và Model Quality (`backend/app/services/model_quality.py`) đều gọi nó.
Muốn thêm hoặc bớt đầu vào thì chỉ sửa hàm `_rows` ở đó, rồi train lại.

Giờ thiếu được điền chỉ từ những giờ trước nó. Giờ không có số thật thì không dùng để học. Cần **14 ngày**
dữ liệu trước ngày đầu tiên được dự báo; nếu cửa sổ train bắt đầu đúng đầu dataset thì 14 ngày đầu chỉ dùng
làm lịch sử.

## Dự báo trên web

| Ngày cần dự báo | Dự báo từ | Số xe đã qua lấy ở đâu |
| --- | --- | --- |
| Hôm nay | 00:00 hôm nay | Số thật |
| Trong 6 ngày tới | 00:00 hôm nay | Số thật, và số dự báo của những ngày ở giữa |
| Ngày thứ 8 trở đi | 00:00 hôm nay | Như ngày cùng thứ trong tuần đầu; chỉ có lịch là của chính ngày đó |
| Ngày đã qua | 00:00 của ngày đó | Số thật |

- Thời tiết của những ngày sau giữ ở giá trị cuối cùng đã đo.
- Nếu dataset không bao trùm hôm nay (dữ liệu thật đã kết thúc) thì mọi ngày được dự báo từ 00:00 của chính nó.
- Dataset tổng hợp có thể chứa sẵn những giờ chưa tới. Dự báo **không đọc** những giờ đó, trừ cờ ngày lễ.
- Trang Prediction cho chọn tối đa **30 ngày** kể từ hôm nay (`MAX_DAYS_AHEAD`); xa hơn trả 422
  `prediction_too_far_ahead`. API `prediction-window` có thêm `forecast_end_at` là giờ cuối cùng chọn được.
- Kết quả lưu kèm `forecast_origin`, `days_ahead` và toàn bộ đầu vào đã dùng.
- Ngày 5–7 là chỗ yếu nhất khi giao thông đang đổi nhanh (E10 mục 4.3).

## Chấm điểm

Mô hình được chấm trên một ngày thì không học giờ nào từ 00:00 của ngày đó trở đi, ở cả ba fold và final test.
Bản cuối cùng vẫn học 100% cửa sổ ([E9](../../experiments/E9-tai-huan-luyen-ba-muc.md)).

## Khi phát hành và khi quay lại bản cũ

- Mô hình cây **cũ** đang Active vẫn chạy y như trước. Muốn dùng đầu vào mới thì **train lại vùng rồi Activate**.
- **Quay lại bản hệ thống trước 24/12/2026:** bản đó không biết loại mô hình này và sẽ điền 0 vào các cột nó
  không có, tức là dự báo sai mà không báo lỗi. Hãy Activate lại một mô hình cũ của vùng **trước khi** quay lại.
- Worker Docker Compose (`retrain_job.py`) vẫn huấn luyện loại cũ, vì nó tự chấm bằng dữ liệu kiểu cũ.

## Đọc con số trên trang Models cho đúng

- **Vùng dữ liệu tự tạo (TP.HCM, Hà Nội) sẽ hiện MAE cao hơn trước.** Bộ sinh dữ liệu bốc từng ngày độc lập, nên
  hôm qua không nói lên điều gì về hôm nay; mô hình chỉ nhìn lịch là đủ. Dữ liệu thật thì ngược lại (E10 mục 4.7).
  Không dùng con số của vùng tự tạo để kết luận mô hình tốt hay kém.
- **LSTM, GRU vẫn dự báo từng giờ** và được biết số xe của giờ ngay trước, nên MAE của chúng thấp hơn một phần vì
  bài toán dễ hơn. Khi train cả năm loại, hệ thống chọn theo MAE nên có thể nghiêng về LSTM, GRU.

## Giới hạn

- Chưa dùng bản tin dự báo thời tiết.
- Cây không đoán được mức cao hơn mọi mức đã học. Với cửa sổ train ngắn mà nhu cầu đang tăng nhanh, dự báo sẽ thấp.
- Train nhóm cây tốn thời gian CPU gấp 1,3–2,9 lần trước.
