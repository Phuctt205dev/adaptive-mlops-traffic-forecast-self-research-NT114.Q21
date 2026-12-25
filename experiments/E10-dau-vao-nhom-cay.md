# E10 — Nhóm mô hình cây nên nhìn vào thông tin gì để dự báo cả ngày?

> **Cập nhật:** 24/12/2026 · **Trạng thái:** đã chạy, đã kiểm. Thiết kế (mục 1–3) viết và commit **trước khi chấm**; mọi thay đổi sau đó ghi ở mục 3.9.
> **Kết luận ngắn:**
> - Nhóm cây nên nhìn **lịch và số xe đã đi qua**, tính đến 00:00 của ngày cần dự báo: 16 đầu vào, không còn thời tiết.
> - Trên dữ liệu thật, cách này tốt hơn cây cũ ở **18/18 ô** (sai ít hơn 14–51%) và tốt hơn cách chép tuần trước ở **18/18 ô** (8–31%). Cây cũ thua cách chép tuần trước ở 15/18 ô.
> - Đạt **3/4 tiêu chí** đặt trước. Tiêu chí trượt: MAE final test thấp hơn trước ở 2/3 vùng, không phải 3/3 (I‑94 cao hơn 2%, trong mức ngẫu nhiên).
> - Trên dữ liệu **tự tạo** thì ngược lại, kém đi khoảng 10%, vì ở đó các ngày không liên quan với nhau (mục 4.7).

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

Mỗi dòng là một giờ của ngày cần dự báo. Mô hình nhìn 36 số (thuê xe: 24, vì ít cột thời tiết hơn): *(Sau bước 1 còn 16, bỏ phần thời tiết: xem 3.9 và 4.1.)*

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
- Chỉ sửa nhóm cây. LSTM, GRU vẫn dự báo từng giờ và được biết số xe của giờ ngay trước, nên MAE của hai nhóm **chưa so được với nhau** (đã sửa ở [E12](E12-lstm-gru-du-bao-ca-ngay.md)).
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

Bảng trên là số lúc quyết định, với bộ 36 cột. Chạy lại với bộ 16 cột cuối cùng ([step1b_far_days.csv](outputs/e10/step1b_far_days.csv)) thì cách mới vẫn thấp hơn ở cả ba nơi: 26,1% so với 30,0%; 9,1% so với 9,2%; 23,1% so với 25,6%.

**Đã thử thêm, chưa dùng: mô hình học thẳng việc đoán trước 1–7 ngày**, thay vì nối tiếp. Số đo và lý do ở mục 4.4.

**24/12/2026, sau lượt chấm đầu tiên: đổi từ 36 cột còn 16 cột, vì lượt chọn đầu tiên có lỗi.**

- **Lỗi gì?** Lượt dò đầu tiên chạy bằng script nháp. Khi bỏ thời tiết, script đó bỏ nhầm luôn cột "số xe trung bình 24 giờ trước 00:00" (tên cột có cùng đuôi với các cột thời tiết). Bộ bỏ thời tiết vì vậy trông kém hơn thật, và bộ đầy đủ được chọn.
- **Phát hiện thế nào?** Chạy lại bước 1 bằng script trong repo thì số của bộ này không khớp lần dò.
- **Sửa thế nào?** Áp đúng luật ở mục 3.2 lên số đo đúng. Luật chọn bộ 16 cột (mục 4.1), nên hệ thống đổi sang bộ này và **các bước 1b–6 được chạy lại từ đầu**. Mọi con số ở mục 4 là của lượt chạy lại.
- **Hệ quả:** nhóm chấm đã được nhìn hai lần. Lần hai không dùng để chọn gì, nhưng có một tiêu chí đổi kết quả, nên ghi lại cả hai lần:

| Tiêu chí | Lần đầu (36 cột) | Lần hai (16 cột, bản đang dùng) |
| --- | --- | --- |
| 1. Hơn cùng giờ tuần trước | 18/18 | 18/18 |
| 2. Hơn cây cũ | 18/18 | 18/18 |
| 3. Ngày thứ 7 không kém tuần trước | **4/6, trượt** | **5/6, đạt** |
| 4. Final test thấp hơn trước | 2/3, trượt | 2/3, trượt |

**24/12/2026, sau bước 4: thêm bước 4b.** Hàm huấn luyện của hệ thống chỉ chấm cây được chọn. Bước 4b chấm cả ba cây trên cùng final test, kèm khoảng tin cậy, để biết chênh lệch đến từ đầu vào, từ cây được chọn hay từ ngẫu nhiên. Bước này chỉ để giải thích, không chọn gì.

**24/12/2026, sau bước 2: thêm bước 6 trên dữ liệu tự tạo.** Mục 2 chỉ dùng dữ liệu thật, nhưng hai vùng demo (TP.HCM, Hà Nội) chạy bằng dữ liệu tự tạo và trang Models sẽ hiện con số của chúng. Bước này chỉ để giải thích con số đó, không dùng để chọn gì.

## 4. Kết quả

### 4.1 Bước 1 — bộ đầu vào nào?

WAPE trên nhóm dò ([step1_inputs.csv](outputs/e10/step1_inputs.csv)):

| Tình huống | Thuật toán | Tuần trước | Cây cũ | Đầy đủ (36) | Bỏ thời tiết (16) | Bỏ mốc 14 ngày (35) | Bỏ cả hai (15) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GD1501_A COVID | LightGBM | 17,3% | 26,2% | 15,4% | 15,3% | 15,4% | 15,2% |
| GD1501_A COVID | XGBoost | 17,3% | 32,3% | 15,2% | 15,1% | 15,9% | 15,8% |
| GD1501_A COVID | RandomForest | 17,3% | 33,7% | 16,1% | 15,9% | 16,3% | 16,1% |
| GD1501_A ổn định | LightGBM | 20,4% | 18,9% | 15,2% | 15,1% | 15,0% | 14,9% |
| GD1501_A ổn định | XGBoost | 20,4% | 20,1% | 15,6% | 15,1% | 15,5% | 15,2% |
| GD1501_A ổn định | RandomForest | 20,4% | 19,6% | 15,9% | 15,6% | 15,8% | 15,5% |
| I‑94 07/2016 | LightGBM | 10,3% | 8,9% | 8,2% | 8,1% | 8,1% | 8,0% |
| I‑94 07/2016 | XGBoost | 10,3% | 9,3% | 8,3% | 8,0% | 8,4% | 7,8% |
| I‑94 07/2016 | RandomForest | 10,3% | 9,3% | 8,1% | 8,0% | 8,3% | 8,1% |
| Thuê xe 04–09/2012 | LightGBM | 21,3% | 30,8% | 19,3% | 20,5% | 20,2% | 20,9% |
| Thuê xe 04–09/2012 | XGBoost | 21,3% | 30,8% | 19,4% | 20,2% | 21,0% | 20,9% |
| Thuê xe 04–09/2012 | RandomForest | 21,3% | 32,9% | 19,5% | 19,7% | 21,3% | 21,7% |
| **Trung bình 12 ô, so với bộ đầy đủ** | | | | – | **−0,1%** | **+2,2%** | **+1,3%** |

- **Luật chọn bộ bỏ thời tiết, còn 16 cột.** Bộ này có sai số trung bình thấp nhất, lại ít hơn bộ đầy đủ 20 cột. Bỏ thêm mốc 14 ngày thì kém nó 1,4%, vượt mức hòa 1%, nên mốc 14 ngày được giữ lại.
- **Hai loại bài toán phản ứng khác nhau.** Khi bỏ thời tiết, giao thông tốt lên một chút (trung bình −1,5%), còn thuê xe kém đi (+3,8%).
- **Vì sao thời tiết hôm qua ít giúp?** Cách hiểu hợp lý (chưa đo riêng): khi đã biết số xe của hôm qua thì ảnh hưởng của thời tiết hôm qua đã nằm sẵn trong đó. Thứ còn thiếu là thời tiết của chính ngày cần đoán, tức là *bản tin dự báo*, mà dữ liệu hiện chưa có.

**Kiểm lại lựa chọn trên nhóm chấm.** Thêm lại thời tiết rồi chấm đúng như bước 2 ([step2b_inputs.csv](outputs/e10/step2b_inputs.csv)). Phép này chạy sau khi chấm, chỉ để kiểm lựa chọn chứ không để chọn:

| Tình huống | LightGBM: có → bỏ thời tiết | XGBoost: có → bỏ thời tiết | RandomForest: có → bỏ thời tiết |
| --- | --- | --- | --- |
| GD1351_R COVID | 16,7% → 17,0% | 17,1% → 17,1% | 17,7% → 17,5% |
| GD1351_R ổn định | 9,4% → 9,0% | 9,4% → 8,9% | 9,5% → 9,2% |
| GD0801 COVID | 18,4% → 18,6% | 18,4% → 18,6% | 19,9% → 18,7% |
| GD0801 ổn định | 20,7% → 20,7% | 21,1% → 21,1% | 21,4% → 21,4% |
| I‑94 07/2017 | 7,3% → 7,2% | 7,3% → 7,2% | 7,4% → 7,3% |
| Thuê xe 10–12/2012 | 24,4% → 23,9% | 25,0% → 24,5% | 24,8% → 24,3% |

Bộ 16 cột sai ít hơn trung bình 1,5% và thấp hơn ở 11/18 ô, kể cả thuê xe (−2,0%). Hai tiêu chí 1 và 2 đạt 18/18 với cả hai bộ, nên kết luận chính không phụ thuộc lựa chọn này.

### 4.2 Bước 2 — chấm trên nhóm chấm

![Nhóm chấm](figures/E10-2-nhom-cham.png)

WAPE, thấp là tốt ([step2_score.csv](outputs/e10/step2_score.csv) có đủ MAE và khoảng tin cậy):

| Tình huống | Cùng giờ tuần trước | LightGBM: cũ → mới | XGBoost: cũ → mới | RandomForest: cũ → mới |
| --- | --- | --- | --- | --- |
| GD1351_R COVID | 20,7% | 27,2% → **17,0%** | 27,3% → **17,1%** | 31,7% → **17,5%** |
| GD1351_R ổn định | 11,3% | 17,2% → **9,0%** | 17,3% → **8,9%** | 18,6% → **9,2%** |
| GD0801 COVID | 20,3% | 25,5% → **18,6%** | 26,2% → **18,6%** | 32,3% → **18,7%** |
| GD0801 ổn định | 23,9% | 28,1% → **20,7%** | 28,2% → **21,1%** | 30,2% → **21,4%** |
| I‑94 07/2017 | 10,4% | 8,4% → **7,2%** | 8,4% → **7,2%** | 8,6% → **7,3%** |
| Thuê xe 10–12/2012 | 32,1% | 38,6% → **23,9%** | 39,1% → **24,5%** | 37,1% → **24,3%** |

- **Tiêu chí 1 đạt 18/18:** cây mới sai ít hơn cách chép tuần trước 8–31%. Có 17/18 ô mà cả khoảng tin cậy 95% nằm dưới 0. Ở ô còn lại (GD0801 COVID, LightGBM) khoảng tin cậy vừa chạm 0.
- **Tiêu chí 2 đạt 18/18:** cây mới sai ít hơn cây cũ 14–51%, dù cây cũ được biết trước thời tiết thật. Khoảng tin cậy nằm dưới 0 ở cả 18 ô.
- **Cây cũ thua cả cách chép tuần trước ở 15/18 ô.** Đây chính là điều [E1](E1-chi-so-danh-gia.md) và [E6](E6-xai-chon-dac-trung.md) đã cảnh báo.

**Ví dụ một tuần.** Hai mô hình dưới đây chỉ học đến hết 29/02/2020, tức là chưa thấy ngày phong tỏa nào:

![Tuần 06/04/2020](figures/E10-1-tuan-06-04-2020.png)

Cây cũ vẫn đoán theo nếp trước dịch (17:00 thứ hai: đoán 443, thực tế 172). Cây mới đoán 190, vì nó nhìn thấy số xe của những ngày vừa qua. Riêng tuần này cách chép tuần trước còn đúng hơn (WAPE 9,1%, so với 19,0% của cây mới và 90,3% của cây cũ).

### 4.3 Bước 3 — dự báo xa

![Dự báo xa](figures/E10-3-du-bao-xa.png)

WAPE (%) theo thứ tự *cùng giờ tuần trước / cây cũ / cây mới* ([step3_horizon.csv](outputs/e10/step3_horizon.csv)). Trục dọc của mỗi ô trong hình khác nhau.

| Tình huống | Ngày 1 | Ngày 2–7 | Riêng ngày 7 | Ngày 8–14 | Ngày 15–30 |
| --- | --- | --- | --- | --- | --- |
| GD1351_R COVID | 20,2 / 26,6 / **16,7** | 20,4 / 27,0 / **20,2** | 20,5 / 28,1 / **21,8** | 24,2 / 28,9 / **23,4** | 28,4 / 31,6 / **27,8** |
| GD1351_R ổn định | 11,8 / 17,6 / **9,1** | 11,7 / 17,8 / **10,4** | 11,6 / 18,3 / **10,5** | 12,3 / 18,4 / **11,0** | 13,5 / 18,8 / **11,9** |
| GD0801 COVID | 20,7 / 25,2 / **18,2** | 20,6 / 26,1 / **20,0** | 21,0 / 26,2 / **20,1** | 23,4 / 27,6 / **21,7** | 25,7 / 30,5 / **23,8** |
| GD0801 ổn định | 23,5 / 27,6 / **20,5** | 23,5 / 28,6 / **21,2** | 23,2 / 27,7 / **20,9** | 25,8 / 29,4 / **22,8** | 27,0 / 29,7 / **24,4** |
| I‑94 07/2017 | 10,6 / 8,5 / **7,0** | 10,6 / 8,6 / **8,6** | 10,2 / 8,3 / **8,1** | 10,7 / 8,7 / **8,8** | 11,0 / 8,5 / **8,8** |
| Thuê xe 10–12/2012 | 32,2 / 36,3 / **25,8** | 30,3 / 37,6 / **24,4** | 32,6 / 38,6 / **26,7** | 30,3 / 38,4 / **23,1** | 35,2 / 39,2 / **29,0** |

- **Tiêu chí 3 đạt 5/6** (cần 5/6). Ô không đạt là GD1351_R năm COVID: ngày thứ 7 kém cách lặp lại tuần trước 6% (21,8% so với 20,5%). Ngày sau dựa trên dự báo của ngày trước, nên khi giao thông đang đổi nhanh thì cuối tuần đầu (ngày 5–7) là chỗ yếu nhất.
- **Không phải "càng xa càng kém tuần trước".** Gộp ngày 2–7, ngày 8–14 hay ngày 15–30 thì cây mới đều không kém cách lặp lại tuần trước ở cả 6/6 tình huống. Vì vậy giới hạn 30 ngày của trang Prediction được giữ nguyên (`MAX_DAYS_AHEAD`).
- **So với cây cũ:** trong tuần đầu, cây mới tốt hơn hoặc ngang ở cả 6/6 tình huống. Từ ngày thứ 8 là 5/6: riêng ở I‑94 cây cũ nhỉnh hơn 1–4%, nhưng ở đó nó được biết trước thời tiết thật của cả 30 ngày tới, điều không ai có.

### 4.4 Nối tiếp hay học thẳng việc đoán xa? (nhóm dò)

Thay vì nối tiếp, có thể cho mô hình học thẳng việc đoán trước 1–7 ngày: mỗi ngày trong dữ liệu được học hai lần, một lần như "hôm nay" và một lần như "k ngày nữa". WAPE gộp ngày 1–7, LightGBM ([step1b_direct.csv](outputs/e10/step1b_direct.csv)):

| Nhóm dò | Lặp lại tuần trước | **Nối tiếp (đang dùng)** | Học thẳng, gấp 2 dữ liệu | Học thẳng, gấp 7 dữ liệu |
| --- | --- | --- | --- | --- |
| GD1501_A COVID | 17,3% | **18,3%** | 16,9% | 17,3% |
| I‑94 07/2016 | 10,2% | **8,6%** | 8,5% | 8,2% |
| Thuê xe 04–09/2012 | 21,8% | **21,9%** | 21,4% | 21,1% |

Học thẳng tốt hơn ở cả ba nơi, 1–7%. Hệ thống **chưa dùng** vì đổi lấy mức đó phải học gấp 2–7 lần dữ liệu, mà RandomForest vốn đã nặng và lâu nhất. Đây là hướng nên làm khi cần dự báo cả tuần chính xác hơn.

### 4.5 Bước 4 — qua đúng hàm huấn luyện của hệ thống

Đây là con số trang Models sẽ hiện, vì chạy đúng hàm huấn luyện của hệ thống ([step4_system.csv](outputs/e10/step4_system.csv)). Mỗi vùng train cả ba cây; bảng ghi cây được chọn.

| Vùng | Cây được chọn: cũ → mới | MAE kiểm tra chéo | MAE final test | Cùng giờ tuần trước | Thời gian CPU | Kích thước mô hình |
| --- | --- | --- | --- | --- | --- | --- |
| GD1351_R | RandomForest → RandomForest | 45,7 → **28,7** (−37%) | 38,8 → **23,0** (−41%) | 25,2 | 99 → 129 giây | 143 → 138 MB |
| I‑94 | RandomForest → LightGBM | 339,3 → **286,1** (−16%) | 193,5 → **197,7** (+2%) | 250,7 | 92 → 122 giây | 134 → 0,8 MB |
| Thuê xe | RandomForest → XGBoost | 56,5 → **48,3** (−14%) | 98,7 → **62,7** (−36%) | 56,3 | 92 → 104 giây | 124 → 1,3 MB |

- **MAE kiểm tra chéo, thứ hệ thống dùng để chọn mô hình, giảm ở cả ba vùng** (14–37%).
- **Tiêu chí 4 trượt: 2/3.** Final test của I‑94 cao hơn trước 2%.
- **So với cách chép tuần trước ở final test:** cây mới hơn ở GD1351_R và I‑94, nhưng **kém 11% ở thuê xe**. Trước đây cây cũ chỉ hơn ở I‑94.

**Kiểm tra lại, như kết luận viết sẵn yêu cầu.** Cách chia đúng: không mô hình nào học ngày nó được chấm. Hàm huấn luyện chỉ chấm cây được chọn, nên bước 4b chấm cả ba cây trên đúng các giờ đó ([step4b_final_test.csv](outputs/e10/step4b_final_test.csv)). MAE, in đậm là cây hệ thống chọn (cây cũ ở bảng này học tới 00:00 của ngày chấm đầu tiên, nên lệch bảng trên tối đa 0,2):

| Vùng | Cùng giờ tuần trước | Cây cũ được chọn | LightGBM mới | XGBoost mới | RandomForest mới |
| --- | --- | --- | --- | --- | --- |
| GD1351_R | 25,2 | 38,9 | 23,8 | 24,0 | **23,0** |
| I‑94 | 250,7 | 193,3 | **197,7** | 190,6 | 189,6 |
| Thuê xe | 56,3 | 98,6 | 55,8 | **62,7** | 53,2 |

- **I‑94: chênh 2% nằm trong mức ngẫu nhiên.** Khoảng tin cậy 95% là −7% đến +10%, và hai cây không được chọn còn thấp hơn cây cũ 1–2%. Đây là một quý (25/03–30/06/2017) mà mọi cây gần như bằng nhau. Trên cả năm liền sau (bước 2), cây mới hơn cây cũ 14–16%.
- **Thuê xe: kém vì cây được chọn, không phải vì đầu vào.** Ba cây gần như bằng nhau ở kiểm tra chéo (MAE 48,3; 48,6; 48,8), nên XGBoost được chọn với khoảng cách rất nhỏ. Nhưng trong final test, số lượt thuê cao hơn phần đã học 69% (170 → 288 lượt mỗi giờ). XGBoost theo không kịp: tổng số lượt đoán được thấp hơn thật 11%, hai cây kia chỉ thấp hơn 5%. Thêm lại thời tiết cũng không đổi (XGBoost 63,1).

Bản đưa lên hệ thống còn học thêm cả phần final test ([E9](E9-tai-huan-luyen-ba-muc.md)), nên không bị thiếu quý gần nhất như lúc chấm. Vì vậy vẫn đưa lên.

### 4.6 Bước 5 — kết luận của E9 còn đúng không?

Cùng bộ mô phỏng, cùng bốn ngưỡng của E9, chỉ thay đầu vào. WAPE cả năm, LightGBM (số lần retrain), [step5_policies.csv](outputs/e10/step5_policies.csv):

| Cách xử lý | Glasgow COVID | Glasgow ổn định | I‑94 07/2016 | I‑94 01/2017 | I‑94 07/2017 |
| --- | --- | --- | --- | --- | --- |
| Không cập nhật | 20,1% (0) | 10,0% (0) | 8,2% (0) | 6,7% (0) | 7,1% (0) |
| Theo lịch 28 ngày | 17,0% (13) | 9,0% (13) | 8,1% (13) | 6,6% (13) | 7,2% (13) |
| Cập nhật ngay | 17,0% (14) | 10,0% (0) | 8,2% (0) | 6,7% (0) | 7,1% (0) |
| Lịch + PSI > 1,0 | 16,4% (19) | 9,0% (14) | 8,1% (13) | 6,6% (13) | 7,2% (13) |
| **Ba mức (đang chạy)** | **16,6% (18)** | **9,0% (14)** | **8,1% (13)** | **6,6% (13)** | **7,2% (13)** |
| *Đối chứng: lịch cùng số lần* | *16,5% (18)* | *8,9% (14)* | *8,1% (13)* | *6,6% (13)* | *7,1% (13)* |
| *Ba mức với cây cũ (E9)* | *26,3% (18)* | *17,6% (14)* | *8,8% (13)* | *8,0% (13)* | *8,4% (13)* |

- **Kết luận của E9 giữ nguyên:** ba mức ngang cách lịch + PSI và ngang lịch cùng số lần; bốn ngưỡng không phải dò lại.
- **Đổi đầu vào lợi hơn đổi luật retrain.** Ở cả năm tình huống, cây mới *không cập nhật lần nào* vẫn tốt hơn cây cũ với bất kỳ luật nào của E9. Ví dụ Glasgow COVID: 20,1% so với 26,2% là mức thấp nhất của cây cũ.
- **Retrain vẫn cần ở nơi có biến cố** (Glasgow COVID: 20,1% → 16,6%). Ở I‑94 nó gần như không còn tác dụng, vì mô hình đã tự nhìn thấy số xe mới nhất.

### 4.7 Bước 6 — vì sao vùng dữ liệu tự tạo lại kém đi?

Hai vùng demo chạy như bước 4 ([step6_system.csv](outputs/e10/step6_system.csv)):

| Vùng | Cây được chọn: cũ → mới | MAE kiểm tra chéo | MAE final test | Cùng giờ tuần trước | Thời gian CPU | Kích thước mô hình |
| --- | --- | --- | --- | --- | --- | --- |
| HCM (tự tạo) | RandomForest → RandomForest | 341,6 → **361,6** (+6%) | 306,9 → **338,8** (+10%) | 389,8 | 205 → 338 giây | 151 → 151 MB |
| Hà Nội (tự tạo) | RandomForest → RandomForest | 366,9 → **405,4** (+11%) | 358,9 → **397,5** (+11%) | 501,4 | 210 → 168 giây | 151 → 148 MB |

Cây mới vẫn hơn cách chép tuần trước 13–21%, nhưng **kém cây cũ 10–11%** ở final test, ngược hẳn với dữ liệu thật. Có hai phép đo để tìm lý do.

**1. Hôm qua có nói gì về hôm nay không?** Lấy số xe từng ngày chia cho mức bình thường của ngày đó (trung bình cùng tháng, cùng thứ, cùng giờ), rồi xem mức lệch của hôm nay có liên quan với hôm qua không ([step6_memory.csv](outputs/e10/step6_memory.csv)):

| Dữ liệu | Loại | Tương quan với hôm qua | Tương quan với cùng thứ tuần trước |
| --- | --- | --- | --- |
| HCM (tự tạo) | Tự tạo | −0,02 | −0,06 |
| Hà Nội (tự tạo) | Tự tạo | −0,03 | −0,12 |
| GD1351_R | Thật | **0,75** | 0,36 |
| GD0801 | Thật | **0,48** | 0,30 |
| GD1501_A | Thật | **0,76** | 0,24 |
| I‑94 | Thật | **0,52** | 0,07 |
| Thuê xe | Thật | **0,78** | 0,55 |

**2. Đầu vào nào giúp ở đó?** Final test, LightGBM, MAE ([step6_inputs.csv](outputs/e10/step6_inputs.csv)):

| Vùng | Cùng giờ tuần trước | Chỉ lịch | Lịch + thời tiết thật của giờ đó (cây cũ) | Lịch + số xe đã qua (cây mới) |
| --- | --- | --- | --- | --- |
| HCM (tự tạo) | 390 | 321 | 301 | 358 |
| Hà Nội (tự tạo) | 501 | 376 | 375 | 417 |

- **Lý do:** dữ liệu TP.HCM được tạo bằng cách bốc ngẫu nhiên từng ngày trong các ngày cùng tháng, cùng thứ của một bộ dữ liệu gốc; Hà Nội dựng lại từ bộ đó. Hôm qua vì vậy không nói lên điều gì về hôm nay, và số xe đã qua chỉ là nhiễu: chỉ nhìn lịch đã tốt hơn nhìn cả hai.
- **Giao thông thật thì ngược lại:** hôm qua đông hơn thường lệ thì hôm nay cũng hay đông hơn (tương quan 0,48–0,78).
- **Cách đọc:** con số của vùng tự tạo **không** dùng để kết luận mô hình tốt hay kém. Khi demo, nên dùng một vùng dữ liệu thật.

## 5. Kết luận và đề xuất

**Trả lời câu hỏi ở tiêu đề:** nhóm cây nên nhìn **lịch và số xe đã đi qua**, tất cả tính đến 00:00 của ngày cần dự báo. Không cần thời tiết của hôm qua.

| Câu hỏi | Trả lời |
| --- | --- |
| 1. Giữ đầu vào nào? | 16 cột: 5 cột lịch và 11 cột số xe đã qua |
| 2. Có tốt hơn không? | Có, ở 18/18 ô: sai ít hơn cây cũ 14–51% và ít hơn cách chép tuần trước 8–31% |
| 3. Dự báo xa tới đâu? | Tính gộp thì tới 30 ngày vẫn không kém cách lặp lại tuần trước. Yếu nhất là ngày 5–7 khi giao thông đang đổi nhanh |
| 4. E9 còn đúng không? | Đúng. Ba mức vẫn ngang cách cũ, không cần dò lại ngưỡng. Đổi đầu vào giúp nhiều hơn đổi luật retrain |

**Bảng tiêu chí** (chốt trước ở mục 3.7):

| # | Tiêu chí | Kết quả |
| --- | --- | --- |
| 1 | Tốt hơn cùng giờ tuần trước ở 18/18 ô | ✅ 18/18 |
| 2 | Tốt hơn cây cũ ở 18/18 ô | ✅ 18/18 |
| 3 | Ngày thứ 7 không kém lặp lại tuần trước ở ≥ 5/6 tình huống | ✅ 5/6 |
| 4 | MAE final test của cây được chọn thấp hơn trước ở 3/3 vùng | ❌ 2/3 (I‑94: +2%, trong mức ngẫu nhiên, xem 4.5) |

**Vì sao vẫn đưa lên dù trượt tiêu chí 4:** hai tiêu chí chính (1, 2) đạt trọn vẹn trên cả năm dữ liệu, còn tiêu chí 4 trượt trong mức ngẫu nhiên, ở một quý mà mọi cây gần như bằng nhau.

**Áp dụng cho hệ thống:**

| # | Việc | Trạng thái |
| --- | --- | --- |
| 1 | Đầu vào mới là mặc định khi train nhóm cây; Dashboard, Prediction và Model Quality dùng cùng cách tính | Làm trong cùng PR với file này ([hướng dẫn](../docs/guides/DAY_AHEAD_FORECASTS.md)) |
| 2 | Train lại từng vùng rồi Activate thì mới có đầu vào mới; mô hình cũ vẫn chạy như trước | Người dùng làm trên web |
| 3 | Cho LSTM, GRU cũng dự báo cả ngày từ 00:00, để năm mô hình cùng làm một bài toán | Xong ở [E12](E12-lstm-gru-du-bao-ca-ngay.md) |

**So với dự đoán ở mục 3.7:** XGBoost và RandomForest đúng (chênh LightGBM tối đa 0,5 và 0,7 điểm). Sai số ngày thứ 7 chỉ gấp 1,02–1,31 lần ngày thứ 1, tốt hơn dự đoán ở 5/6 tình huống. Thời gian huấn luyện đúng: gấp 0,8–1,7 lần trước (tính bằng thời gian CPU, năm vùng ở mục 4.5 và 4.7).

## 6. Giới hạn

Ngoài các giới hạn biết trước ở mục 3.8:

- **Nhóm chấm đã được nhìn hai lần** (mục 3.9). Hai tiêu chí chính đạt 18/18 ở cả hai lần, nhưng tiêu chí 3 chỉ đạt ở lần hai và vừa đúng mức yêu cầu. Nên coi phần dự báo ngày 5–7 là chỗ còn yếu, không phải đã xong.
- **Cửa sổ train quá ngắn thì cây có thể kém cách chép tuần trước.** Thử nhanh trên thuê xe (RandomForest, chấm hai tuần ngay sau khi train): học 3 và 4 tháng thì kém (MAE 37,7 so với 33,6; 40,0 so với 36,6), từ 5 tháng thì bắt đầu hơn (37,6 so với 39,3), học 10 tháng thì hơn rõ (25,9 so với 36,8).
- **Cây không đoán được mức cao hơn nhiều so với những gì đã học**, như final test của thuê xe ở mục 4.5. Retrain đều đặn làm giảm chuyện này.
- **Ngay sau một biến cố, cách chép tuần trước có thể đúng hơn** trong vài tuần, như tuần 06/04/2020 ở mục 4.2.
- **Chưa thử hết các đầu vào có thể có.** Thử nhanh "trung bình cùng giờ, cùng thứ của 4 tuần gần nhất" trên nhóm dò (chỉ LightGBM) giảm thêm 1–3% ở cả bốn tình huống, đổi lại cần 28 ngày lịch sử thay vì 14. Đây là hướng cải thiện tiếp theo.
- Bước 3 chỉ dùng LightGBM; phần thuê xe chỉ có 21 mốc dự báo.
- Khoảng tin cậy lấy mẫu theo tuần, chưa train lại với nhiều seed.

Các phép "thử nhanh" chạy bằng script nháp, không lưu trong repo và không dùng để chọn gì.

## 7. Cách chạy lại

Từ gốc repo, Python 3.11 với `requirements/ci.txt` (pandas 2.3.3, scikit-learn 1.9.0, LightGBM 4.6.0, XGBoost 3.2.0), seed 42. Thời gian đo trên máy 8 nhân, mỗi script 2 tiến trình × 2 luồng, chạy cùng lúc với việc khác:

```bash
python -B experiments/scripts/e10_step1_inputs.py       # chọn đầu vào, nhóm dò, khoảng một giờ
python -B experiments/scripts/e10_step1b_far_days.py    # cách dự báo xa, nhóm dò, ≈ 5 phút
python -B experiments/scripts/e10_step2_score.py        # chấm 18 ô, ≈ 20 phút
python -B experiments/scripts/e10_step2b_inputs.py      # kiểm lại lựa chọn đầu vào, ≈ 20 phút, sau bước 2
python -B experiments/scripts/e10_step3_horizon.py      # 1–30 ngày, ≈ 3 phút
python -B experiments/scripts/e10_step4_system.py       # qua run_pipeline, ≈ 6 phút
python -B experiments/scripts/e10_step4b_final_test.py  # chấm cả ba cây trên final test, ≈ 2 phút, sau bước 4
python -B experiments/scripts/e10_step5_policies.py     # kiểm lại E9, ≈ 5 phút
python -B experiments/scripts/e10_step6_synthetic.py    # dữ liệu tự tạo, ≈ 11 phút
python -B experiments/scripts/e10_report.py             # ba hình, từ số đã lưu
```

Không script nào chạm vào database, kho file hay cụm. Kết quả ở `outputs/e10/`.

## 8. Nguồn tham khảo

| Tài liệu | Tác giả/tổ chức | Dùng cho |
| --- | --- | --- |
| [E1](E1-chi-so-danh-gia.md), [E6](E6-xai-chon-dac-trung.md) | Dự án | Nhóm cây thua cách chép tuần trước; thêm số xe quá khứ thì giảm gần nửa sai số |
| [E5](E5-du-lieu-lap-thieu.md) | Dự án | Điền giờ thiếu chỉ từ quá khứ |
| [E9](E9-tai-huan-luyen-ba-muc.md) | Dự án | Bộ mô phỏng và bốn ngưỡng ở bước 5; học cả cửa sổ sau khi chấm |
| `src/day_ahead_features.py`, `src/pipeline.py` | Dự án | Cách tính đầu vào, cách huấn luyện |
