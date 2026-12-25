# Dự báo cả ngày từ 00:00

Áp dụng cho cả năm mô hình huấn luyện trên web từ 24/12/2026:

| Mô hình | `model_family` | Lý do đổi và số đo |
| --- | --- | --- |
| RandomForest, XGBoost, LightGBM | `tree_day_ahead` | [E10](../../experiments/E10-dau-vao-nhom-cay.md) |
| LSTM, GRU | `neural_day_ahead` | [E12](../../experiments/E12-lstm-gru-du-bao-ca-ngay.md) |

Năm mô hình làm **cùng một bài**: lúc 00:00, dự báo 24 giờ của ngày đó, từ cùng 16 đầu vào, và được chấm trên cùng
các giờ. Vì vậy MAE trên trang Models so được với nhau, và việc hệ thống chọn mô hình theo MAE là công bằng.

## Mô hình nhìn gì

Mỗi ngày được dự báo một lần, lúc **00:00** của ngày đó. Mỗi dòng là một giờ, gồm 16 đầu vào:

| Nhóm | Cột (ví dụ với `traffic_volume`) |
| --- | --- |
| Lịch của giờ cần đoán (5) | `hour`, `day`, `month`, `is_weekend`, `is_holiday` |
| Cùng giờ của những ngày trước (6) | `traffic_volume_lag_24h`, `_48h`, `_72h`, `_168h`, `_336h`; `traffic_volume_same_hour_mean_7d` |
| Trước 00:00 (5) | `traffic_volume_1h_before_day`, `_2h_`, `_3h_`; `traffic_volume_mean_24h_before_day`, `_mean_168h_before_day` |

Không cột nào được đo trong chính ngày cần dự báo. Tên cột theo hồ sơ bài toán, nên thuê xe có `rentals_lag_24h`…

**Không có thời tiết.** Thời tiết của ngày mai thì không ai có. Thời tiết của hôm qua thì đã đo thử: thêm vào không
giảm sai số (E10 mục 4.1). Các cột thời tiết của dataset vẫn cần có khi tải lên, vì mô hình cũ, trang Drift và phần
kiểm tra dữ liệu còn dùng.

**Một chỗ tính duy nhất:** `src/day_ahead_features.py`. Huấn luyện, dự báo (`backend/app/services/predictions.py`) và
Model Quality (`backend/app/services/model_quality.py`) đều gọi nó. Muốn thêm hoặc bớt đầu vào thì chỉ sửa hàm `_rows`
ở đó, rồi train lại.

Giờ thiếu được điền chỉ từ những giờ trước nó. Giờ không có số thật thì không dùng để học. Cần **14 ngày**
dữ liệu trước ngày đầu tiên được dự báo; nếu cửa sổ train bắt đầu đúng đầu dataset thì 14 ngày đầu chỉ dùng
làm lịch sử.

### LSTM, GRU đọc 16 đầu vào đó thế nào

Một ngày là một chuỗi 24 bước, mỗi bước là một giờ. Mạng đọc cả ngày rồi trả về 24 số.

- Giờ và thứ thành các công tắc 0/1, tháng thành sin và cos.
- Số xe được chia cho **số xe trung bình 7 ngày gần nhất**, rồi dự báo được nhân lại với số đó. Mạng chỉ học hình dạng
  của một ngày, nên đường đông gấp đôi thì dự báo tăng gấp đôi. Vì vậy cột `traffic_volume_mean_168h_before_day` luôn
  phải có, kể cả khi bộ chọn đầu vào bỏ bớt cột khác.
- Số nào nằm ngoài khoảng đã gặp lúc học thì lấy số gần nhất trong khoảng đó. Trong ba tháng đầu của đợt phong tỏa
  2020, đổi seed làm sai số của LSTM dao động từ 12,6% đến 15,5%. Thiết kế trước đó không có luật này và còn đọc cả
  mức 7 ngày làm đầu vào thì dao động từ 14,7% đến 25,6% (E12 mục 4.1).
- Các phép đổi này nằm ở `src/day_ahead_networks.py`, dùng chung cho huấn luyện, dự báo và SHAP. Tệp
  `*_preprocessors.pkl` đi kèm mô hình chỉ chứa số thuần, không chứa lớp nào của dự án.
- Huấn luyện ở `src/day_ahead_network_training.py`, hình dạng mạng ở `src/models/recurrent.py` (`build_day_network`).

**Hai ô cài đặt trên form train:** *Epochs* (mặc định 40) và *Batch size (days)* (mặc định 32). Tốc độ học giảm dần về 0
theo số epoch, nên mạng luôn học đủ số epoch đã chọn, không dừng sớm. Tăng số epoch không làm mạng tốt hơn: 80 epoch
cho kết quả kém 40 epoch, và cửa sổ càng ngắn thì càng rõ (E12 mục 4.1).

## Dự báo trên web

| Ngày cần dự báo | Dự báo từ | Số xe đã qua lấy ở đâu |
| --- | --- | --- |
| Hôm nay | 00:00 hôm nay | Số thật |
| Trong 6 ngày tới | 00:00 hôm nay | Số thật, và số dự báo của những ngày ở giữa |
| Ngày thứ 8 trở đi | 00:00 hôm nay | Như ngày cùng thứ trong tuần đầu; chỉ có lịch là của chính ngày đó |
| Ngày đã qua | 00:00 của ngày đó | Số thật |

- Dashboard và Prediction theo cùng một luật chọn mốc (`_day_ahead_origin` trong `predictions.py`), nên cùng một giờ
  thì hai trang hiện cùng một số. Kiểm thử so thẳng hai trang với nhau, và với Model Quality khi dữ liệu đã kết thúc,
  cho cả cây, LSTM và GRU.
- **Dữ liệu đã kết thúc** (dữ liệu thật từ quá khứ): ngày nào cũng là ngày đã qua, nên được dự báo từ 00:00 của chính
  nó. Dashboard hiện tuần đầu tiên sau khi train.
- **Dataset tổng hợp có thể chứa sẵn những giờ chưa tới.** Dự báo **không đọc** những giờ đó, trừ cờ ngày lễ. Nếu
  cửa sổ train kết thúc sau hôm nay thì ngày đầu tiên sau khi train đóng vai "hôm nay".
- Trang Prediction cho chọn tối đa **30 ngày** kể từ hôm nay (`MAX_DAYS_AHEAD`), không quá cuối dataset; xa hơn
  trả 422 `prediction_too_far_ahead`. API `prediction-window` có thêm `forecast_end_at` là giờ cuối cùng chọn được.
- Kết quả lưu kèm `forecast_origin`, `days_ahead` và những đầu vào mô hình đã đọc.
- **Ngày 5–7 là chỗ yếu nhất khi giao thông đang đổi nhanh**, vì sai lệch của ngày trước cộng dồn sang ngày sau. Trong
  năm COVID ở cảm biến GD1351_R, dự báo cho ngày thứ 7 còn kém cách lặp lại tuần trước: LSTM sai 26,7%, GRU 22,5%,
  LightGBM 21,8%, lặp lại tuần trước 20,5% (E10 và E12 mục 4.3). Lúc đó chỉ nên tin dự báo cho hôm nay và ngày mai.

## Chấm điểm

Mô hình được chấm trên một ngày thì không học giờ nào từ 00:00 của ngày đó trở đi, ở cả ba fold và final test.
Luật chia nằm ở `src/training_splits.py`, năm mô hình dùng chung.

Bản đem phục vụ: cây và LSTM học lại **100%** cửa sổ sau khi chấm xong ([E9](../../experiments/E9-tai-huan-luyen-ba-muc.md)).
GRU thì **dùng luôn bản đã được chấm**, tức là học 85% đầu: học thêm 15% cuối chỉ tốt hơn ở 5/8 lần thử, chưa đủ 6 lần như
luật đã đặt ra (E12 mục 4.6). Muốn đổi thì sửa `SERVED_NETWORK_LEARNS_THE_WHOLE_WINDOW` trong
`src/day_ahead_network_training.py`.

## Khi phát hành và khi quay lại bản cũ

- Mô hình **cũ** đang Active, cả cây lẫn LSTM, GRU, vẫn chạy y như trước. Muốn dùng loại mới thì **train lại vùng rồi
  Activate**.
- **Quay lại một bản hệ thống cũ hơn: hãy Activate lại một mô hình cũ của vùng trước khi quay lại.** Bản cũ không biết
  loại mới. Với cây, nó điền 0 vào các cột nó không có, tức là dự báo sai mà không báo lỗi. Với LSTM, GRU, nó không mở
  được tệp mô hình nên pod API không khởi động được.
- Worker Docker Compose (`retrain_job.py`) vẫn huấn luyện cây loại cũ, vì nó tự chấm bằng dữ liệu kiểu cũ.
- Cài đặt cũ của LSTM, GRU (`recurrent_epochs`, `recurrent_batch_size`, `recurrent_sequence_length`) bị bỏ qua, vì một
  epoch của mạng cũ và mạng mới là hai việc khác nhau.

## Đọc con số trên trang Models cho đúng

- **Vùng dữ liệu tự tạo (TP.HCM, Hà Nội) sẽ hiện MAE cao hơn trước.** Bộ sinh dữ liệu bốc từng ngày độc lập, nên
  hôm qua không nói lên điều gì về hôm nay; mô hình chỉ nhìn lịch là đủ. Đo thử: cao hơn khoảng 10%. Dữ liệu thật thì
  ngược lại (E10 mục 4.7).
  Không dùng con số của vùng tự tạo để kết luận mô hình tốt hay kém.
- **Đừng so MAE của LSTM, GRU mới với LSTM, GRU cũ.** Mạng cũ được biết số xe thật của giờ ngay trước nên MAE thấp hơn
  nhiều, nhưng lúc cần dự báo cho ngày mai thì chưa ai có con số đó. Khi so hai loại trước lúc Activate, trang Models
  hiện ghi chú này.

## Giới hạn

- **Đoạn dài toàn số 0** (đường đóng, cảm biến hỏng ghi số 0): LSTM, GRU bỏ qua mấy ngày đầu sau khi có xe trở lại, vì
  so với mức 7 ngày trước đó thì những ngày này trông đông gấp nhiều lần (`ordinary_days` trong
  `src/day_ahead_networks.py`, E12 mục 4.1 câu 8). Sai số vẫn tăng nhẹ nếu cửa sổ train ngắn. Nếu biết chắc là cảm
  biến hỏng thì nên xóa hẳn những giờ đó khỏi dataset thay vì để số 0.
- Chưa dùng bản tin dự báo thời tiết. Nếu có, đó là đầu vào đáng thử nhất.
- **Cửa sổ train quá ngắn thì mô hình có thể kém cách lặp lại tuần trước.** Thử trên thuê xe với cây: học 3–4 tháng thì
  kém, từ 5 tháng thì bắt đầu hơn (E10 mục 6). Nên train với ít nhất nửa năm, tốt nhất là 24 tháng.
- **Nhu cầu tăng vượt xa những gì đã học thì cây đoán thấp** (thuê xe, E10 mục 4.5). Retrain đều đặn làm giảm chuyện này.
- Thời gian train nhóm cây gần như trước: 0,8–1,7 lần thời gian CPU (E10 mục 4.5 và 4.7).
