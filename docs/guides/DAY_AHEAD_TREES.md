# Nhóm mô hình cây: dự báo cả ngày từ 00:00

Áp dụng cho RandomForest, XGBoost, LightGBM huấn luyện từ 24/12/2026
(`model_family = tree_day_ahead`). Lý do đổi và số đo: [E10](../../experiments/E10-dau-vao-nhom-cay.md).

## Mô hình nhìn gì

Mỗi ngày được dự báo một lần, lúc **00:00** của ngày đó. Mỗi dòng là một giờ, gồm 16 đầu vào:

| Nhóm | Cột (ví dụ với `traffic_volume`) |
| --- | --- |
| Lịch của giờ cần đoán (5) | `hour`, `day`, `month`, `is_weekend`, `is_holiday` |
| Cùng giờ của những ngày trước (6) | `traffic_volume_lag_24h`, `_48h`, `_72h`, `_168h`, `_336h`; `traffic_volume_same_hour_mean_7d` |
| Trước 00:00 (5) | `traffic_volume_1h_before_day`, `_2h_`, `_3h_`; `traffic_volume_mean_24h_before_day`, `_mean_168h_before_day` |

Không cột nào được đo trong chính ngày cần dự báo. Tên cột theo hồ sơ bài toán, nên thuê xe có `rentals_lag_24h`…

**Không có thời tiết.** Thời tiết của ngày mai thì không ai có. Thời tiết của hôm qua thì đã đo thử: thêm vào không
giảm sai số (E10 mục 4.1). Các cột thời tiết của dataset vẫn cần cho LSTM, GRU.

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

- Dashboard và Prediction theo cùng một luật chọn mốc (`_day_ahead_origin` trong `predictions.py`), nên cùng một giờ
  thì hai trang hiện cùng một số. Kiểm thử so thẳng hai trang với nhau, và với Model Quality khi dữ liệu đã kết thúc.
- **Dữ liệu đã kết thúc** (dữ liệu thật từ quá khứ): ngày nào cũng là ngày đã qua, nên được dự báo từ 00:00 của chính
  nó. Dashboard hiện tuần đầu tiên sau khi train.
- **Dataset tổng hợp có thể chứa sẵn những giờ chưa tới.** Dự báo **không đọc** những giờ đó, trừ cờ ngày lễ. Nếu
  cửa sổ train kết thúc sau hôm nay thì ngày đầu tiên sau khi train đóng vai "hôm nay".
- Trang Prediction cho chọn tối đa **30 ngày** kể từ hôm nay (`MAX_DAYS_AHEAD`), không quá cuối dataset; xa hơn
  trả 422 `prediction_too_far_ahead`. API `prediction-window` có thêm `forecast_end_at` là giờ cuối cùng chọn được.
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
  hôm qua không nói lên điều gì về hôm nay; mô hình chỉ nhìn lịch là đủ. Đo thử: cao hơn khoảng 10%. Dữ liệu thật thì
  ngược lại (E10 mục 4.7).
  Không dùng con số của vùng tự tạo để kết luận mô hình tốt hay kém.
- **LSTM, GRU vẫn dự báo từng giờ** và được biết số xe của giờ ngay trước, nên MAE của chúng thấp hơn một phần vì
  bài toán dễ hơn. Khi train cả năm loại, hệ thống chọn theo MAE nên có thể nghiêng về LSTM, GRU.

## Giới hạn

- Chưa dùng bản tin dự báo thời tiết. Nếu có, đó là đầu vào đáng thử nhất.
- **Cửa sổ train quá ngắn thì cây có thể kém cách lặp lại tuần trước.** Thử trên thuê xe: học 3–4 tháng thì kém, từ 5 tháng
  thì bắt đầu hơn (E10 mục 6). Nên train với ít nhất nửa năm, tốt nhất là 24 tháng.
- **Nhu cầu tăng vượt xa những gì đã học thì cây đoán thấp** (thuê xe, E10 mục 4.5). Retrain đều đặn làm giảm chuyện này.
- Thời gian train nhóm cây gần như trước: 0,8–1,7 lần thời gian CPU (E10 mục 4.5 và 4.7).
