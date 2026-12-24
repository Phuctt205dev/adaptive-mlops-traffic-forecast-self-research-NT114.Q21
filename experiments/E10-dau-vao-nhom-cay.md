# E10 — Nhóm mô hình cây nên nhìn vào thông tin gì để dự báo cả ngày?

> **Cập nhật:** 24/12/2026 · **Trạng thái:** thiết kế (mục 1–3) viết và commit **trước khi chấm**; bước 1 (chọn bộ đầu vào) đã chạy trên nhóm dò.
> **Kết luận ngắn:** *(điền sau khi chạy)*

Mục 1–3 được chốt **trước khi chạy bước 2–5**. Sau khi chạy, nếu phải đổi điều gì ở đây thì ghi thêm ở mục 3.9, không sửa âm thầm.

## 1. Vì sao cần thực nghiệm này

Ba mô hình cây của hệ thống (RandomForest, XGBoost, LightGBM) đang nhìn hai loại thông tin: **lịch** (giờ, thứ, tháng, ngày lễ) và **thời tiết thật của đúng giờ cần đoán**. Có hai chỗ chưa hợp lý:

1. **Không ai có thời tiết thật của ngày mai.** Dự báo trên web lấy sẵn thời tiết đó từ tệp dữ liệu, nên sai số đo được đẹp hơn khi dùng thật.
2. **Không nhìn số xe đã đi qua.** Khi thói quen đi lại thay đổi, mô hình vẫn đoán theo nếp cũ. [E1](E1-chi-so-danh-gia.md), [E6](E6-xai-chon-dac-trung.md) đã ghi nhận nhóm cây thua cả cách chép lại giờ này tuần trước.

Ví dụ thật, cảm biến GD1351_R, 17:00 ngày 06/04/2020 (hai tuần sau phong tỏa): thực tế **172** xe, tuần trước 159 xe, mô hình cây hiện tại đoán **443** xe.

**Cách sửa:** mỗi ngày được dự báo một lần vào **00:00**, và mô hình chỉ được nhìn những gì đã biết ở thời điểm đó.

**Từ ngữ dùng trong file này**

| Từ | Nghĩa |
| --- | --- |
| *Cây cũ* | Đầu vào cũ: lịch + thời tiết thật của giờ cần đoán (`legacy_sklearn`) |
| *Cây mới* | Đầu vào mới: chỉ những gì biết lúc 00:00 (`tree_day_ahead`) |
| *Cùng giờ tuần trước* | Mốc ngây thơ: lấy đúng số xe của giờ này tuần trước, không cần mô hình |
| *WAPE* | Tổng số xe đoán lệch chia tổng số xe thật, tính bằng % |
| *Ngày thứ k* | Dự báo cho ngày cách hiện tại k ngày; ngày thứ 1 là chính ngày hôm nay, dự báo lúc 00:00 |

### Bốn câu hỏi

| | Câu hỏi | Trả lời ở bước |
| --- | --- | --- |
| 1 | Giữ những đầu vào nào? | 1 (nhóm dò) |
| 2 | Cây mới có tốt hơn cây cũ và hơn cách chép tuần trước không? | 2 (nhóm chấm), 4 (qua đúng hàm huấn luyện của hệ thống) |
| 3 | Dự báo xa nhiều ngày thì sai thêm bao nhiêu, nên cho dự báo xa tới đâu? | 3 |
| 4 | Kết luận của [E9](E9-tai-huan-luyen-ba-muc.md) về lúc nào nên retrain có còn đúng không? | 5 |

## 2. Dữ liệu

Tất cả là **dữ liệu thật** (xem [E0](E0-dataset.md) và [E8](E8-bai-toan-thue-xe.md)), không dùng dữ liệu tự tạo.

| Dataset | Khoảng thời gian | Dùng ở |
| --- | --- | --- |
| Glasgow GD1501_A | 10/2019 → 09/2023 | Nhóm dò |
| I‑94 Minneapolis | 10/2012 → 09/2018 | Nhóm dò (07/2016 → 06/2017), nhóm chấm (07/2017 → 06/2018) |
| Thuê xe đạp Washington D.C. | 01/2011 → 12/2012 | Nhóm dò (04 → 09/2012), nhóm chấm (10 → 12/2012) |
| Glasgow GD1351_R, GD0801 | 10/2019 → 09/2023 | Nhóm chấm |

Mỗi cảm biến Glasgow có hai tình huống dài một năm: **COVID** (03/2020 → 02/2021, thói quen đi lại đổi đột ngột) và **ổn định** (10/2022 → 09/2023).

## 3. Cách làm

### 3.1 Đầu vào mới

Mỗi dòng là một giờ của ngày cần dự báo. Mô hình nhìn 36 số (thuê xe: 24, vì ít cột thời tiết hơn):

| Nhóm | Gồm | Vì sao |
| --- | --- | --- |
| Lịch (5) | Giờ, thứ, tháng, cuối tuần, ngày lễ | Biết trước cho mọi ngày |
| Số xe đã qua (11) | Cùng giờ của 1, 2, 3, 7, 14 ngày trước; trung bình cùng giờ 7 ngày; ba giờ cuối trước 00:00; trung bình 24 giờ và 7 ngày trước đó | Cho biết nếp đi lại gần đây |
| Thời tiết đã đo (20) | Giá trị cuối cùng trước 00:00 và trung bình 24 giờ trước đó của 10 cột thời tiết | Thay cho thời tiết tương lai không ai có |

- **Một chỗ tính duy nhất:** [src/day_ahead_features.py](../src/day_ahead_features.py). Huấn luyện, dự báo trên web và Model Quality cùng gọi nó, nên mô hình luôn gặp đúng loại đầu vào đã học.
- **Giờ thiếu** được điền chỉ từ những giờ trước nó (luật của [E5](E5-du-lieu-lap-thieu.md)). Giờ không có số xe thật thì không dùng để học và không chấm điểm.
- **Dự báo nhiều ngày:** đoán ngày 1, rồi dùng chính số đoán đó làm "số xe đã qua" cho ngày 2, và cứ thế. Thời tiết giữ ở giá trị cuối cùng đã biết. *(Từ ngày thứ 8 đã đổi trước khi chấm, xem 3.9.)*
- **Chấm công bằng:** mô hình được chấm trên một ngày thì không được học bất kỳ giờ nào từ 00:00 của ngày đó trở đi.

### 3.2 Bước 1 — chọn bộ đầu vào (chỉ trên nhóm dò)

So bộ đầy đủ với ba bộ gọn hơn: bỏ thời tiết, bỏ mốc 14 ngày, bỏ cả hai. Bốn tình huống của nhóm dò × ba thuật toán = 12 ô.

**Luật chọn:** tính mức chênh WAPE so với bộ đầy đủ ở từng ô rồi lấy trung bình 12 ô; bộ thấp nhất thắng. Chênh dưới 1% coi là hòa, khi đó chọn bộ ít cột hơn.

LightGBM học lại mỗi 28 ngày. XGBoost và RandomForest chậm hơn nên thưa hơn (91 và 182 ngày; thuê xe 28 và 61). Bốn bộ trong cùng một ô luôn dùng chung lịch.

### 3.3 Bước 2 — chấm một lần trên nhóm chấm

Sáu tình huống × ba thuật toán = 18 ô. Ba cách trên **cùng các giờ**: cùng giờ tuần trước, cây cũ, cây mới. Mô hình học lại mỗi 28 ngày (RandomForest 91 ngày), cửa sổ 24 tháng, seed 42, tham số đúng như hệ thống.

Cây cũ vẫn được cho biết **thời tiết thật** của giờ cần đoán, như trên web hiện nay. Nghĩa là phép so này đang **ưu ái cây cũ**.

Mỗi mức chênh kèm khoảng tin cậy 95%: rút ngẫu nhiên cả tuần (có lặp lại) 2.000 lần, vì các giờ trong cùng tuần sai giống nhau.

### 3.4 Bước 3 — dự báo xa 1 đến 30 ngày

Cứ ba ngày lấy một mốc 00:00, từ đó dự báo liền 30 ngày bằng đúng hàm của hệ thống, rồi tính WAPE theo từng ngày thứ k. Mốc so sánh: lặp lại tuần cuối cùng đã biết. LightGBM.

Con số 30 là giới hạn dự định cho trang Prediction (nút "Next month").

### 3.5 Bước 4 — qua đúng hàm huấn luyện của hệ thống

Gọi `run_pipeline` như khi bấm Train trên web (ba cây, 3 fold, 15% cuối để chấm) với đầu vào cũ và mới, trên ba vùng: GD1351_R, I‑94, thuê xe. Ghi MAE trang Models sẽ hiện, thời gian huấn luyện, kích thước mô hình.

### 3.6 Bước 5 — kiểm lại E9

Chạy lại sáu cách cập nhật của E9 trên năm tình huống của E9, bằng đúng bộ mô phỏng của E9. Bốn ngưỡng ba mức (1,0 / 1,5 / 3 lần kiểm / 50%) giữ nguyên, **không dò lại**.

### 3.7 Tiêu chí thành công

| # | Tiêu chí | Đạt khi |
| --- | --- | --- |
| 1 | Cây mới tốt hơn cùng giờ tuần trước (bước 2) | 18/18 ô |
| 2 | Cây mới tốt hơn cây cũ (bước 2) | 18/18 ô |
| 3 | Dự báo ngày thứ 7 không kém cách lặp lại tuần trước (bước 3) | ≥ 5/6 tình huống |
| 4 | MAE final test của cây được chọn thấp hơn trước (bước 4) | 3/3 vùng |

**Kết luận viết sẵn cho từng kết quả:**

| Kết quả | Kết luận | Việc làm tiếp |
| --- | --- | --- |
| Đạt cả 4 | Đầu vào mới tốt hơn | Đưa lên hệ thống làm đầu vào mặc định của nhóm cây |
| Trượt 1 ở một vài ô | Có nơi cách chép tuần trước vẫn tốt hơn | Vẫn đưa lên nếu 2 đạt, vì không nơi nào kém đi; ghi rõ ô nào |
| Trượt 2 | Có nơi đầu vào mới làm kém đi | Không đổi mặc định cho tới khi rõ nguyên nhân |
| Trượt 3 | Dự báo xa kém tin cậy | Rút ngắn giới hạn số ngày trên trang Prediction |
| Trượt 4 | Lợi ích không thấy được trên trang Models | Xem lại cách chia trước khi đưa lên |

**Dự đoán trước khi chạy:** XGBoost và RandomForest cho WAPE trong khoảng ±1 điểm so với LightGBM; sai số ngày thứ 7 cao hơn ngày thứ 1 khoảng 1,2–1,5 lần; thời gian huấn luyện tăng không quá 2 lần (36 cột thay vì khoảng 24).

### 3.8 Giới hạn biết trước

- **Đã thử nhanh trước khi viết thiết kế này.** Một bộ đầu vào gần giống bộ đầy đủ đã được thử với LightGBM trên cả tám tình huống giao thông ở mục 2 và 3, nên kết quả LightGBM của nhóm chấm không còn hoàn toàn bất ngờ. XGBoost, RandomForest, phần thuê xe 10–12/2012, bước 3 và bước 4 thì chưa từng chạy.
- Chỉ sửa nhóm cây. LSTM, GRU vẫn dự báo từng giờ và được biết số xe của giờ ngay trước, nên MAE của hai nhóm **chưa so được với nhau**.
- Chưa dùng bản tin dự báo thời tiết. Nếu có, nó thay được phần "thời tiết đã đo".
- Ba cảm biến Glasgow ở cùng thành phố và cùng thời gian, nên nhóm dò và nhóm chấm không độc lập hoàn toàn.

### 3.9 Thay đổi so với thiết kế này

**24/12/2026, trước khi chấm bước 3: đổi cách dự báo từ ngày thứ 8.** Thiết kế ở mục 3.1 cho dự báo nối tiếp đủ 30 ngày. Thử trên **nhóm dò** thì sai số phình dần, vì dự báo cứ dựa trên dự báo. Cách mới chỉ nối tiếp 7 ngày; từ ngày thứ 8, mô hình nhìn lại đúng những ngày mà ngày cùng thứ trong tuần đầu đã nhìn, riêng lịch (tháng, ngày lễ) là của chính ngày đó.

| WAPE gộp ngày 8–30, LightGBM, nhóm dò | Lặp lại tuần trước | Nối tiếp đủ 30 ngày | **Nối tiếp 7 ngày, rồi nhìn lại tuần đầu** |
| --- | --- | --- | --- |
| GD1501_A COVID | 25,5% | 29,9% | **26,2%** |
| I‑94 07/2016 | 11,2% | 10,7% | **9,4%** |
| Thuê xe 04–09/2012 | 22,0% | 26,2% | **22,3%** |

Cách mới thấp hơn cách cũ 12–15% ở cả ba nơi. Bước 2 đã chạy trước khi đổi nhưng chỉ chấm ngày thứ 1, nên không bị ảnh hưởng.

**Đã thử thêm, chưa dùng: mô hình học thẳng việc đoán trước 1–7 ngày**, thay vì nối tiếp. Số đo và lý do ở mục 4.4.

**24/12/2026, sau bước 2: thêm bước 6 trên dữ liệu tự tạo.** Mục 2 chỉ dùng dữ liệu thật, nhưng hai vùng demo (TP.HCM, Hà Nội) chạy bằng dữ liệu tự tạo và trang Models sẽ hiện con số của chúng. Bước này chỉ để giải thích con số đó, không dùng để chọn gì.
