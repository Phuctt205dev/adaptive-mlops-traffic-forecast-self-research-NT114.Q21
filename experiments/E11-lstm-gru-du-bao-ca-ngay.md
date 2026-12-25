# E11 — LSTM, GRU dự báo cả ngày từ 00:00 thì tốt đến đâu?

> **Cập nhật:** 25/12/2026 · **Trạng thái:** thiết kế (mục 1–3) và phần dò (mục 4.1) đã xong, **chưa chấm**.

Mục 1–3 được chốt **trước khi chạy bước 2–6**. Sau khi chạy, nếu phải đổi điều gì ở đây thì ghi thêm ở mục 3.10, không sửa âm thầm.

## 1. Vì sao cần thực nghiệm này

Sau [E10](E10-dau-vao-nhom-cay.md), ba mô hình cây dự báo **cả ngày một lần, lúc 00:00**. LSTM và GRU thì vẫn đoán **từng giờ một**, và mỗi lần đoán được biết số xe thật của giờ ngay trước. Có hai chỗ chưa hợp lý:

1. **Hai nhóm làm hai bài khác nhau nhưng bị so bằng cùng một con số.** Biết 16:00 có bao nhiêu xe thì đoán 17:00 dễ hơn nhiều so với đoán từ lúc nửa đêm. Hệ thống chọn mô hình theo MAE, nên nghiêng về LSTM, GRU dù chúng chưa chắc tốt hơn.
2. **Lúc 00:00 chưa ai có số xe của ban ngày.** Trên web, để đoán 17:00 ngày mai, LSTM và GRU lấy số xe thật của 16:00 ngày mai có sẵn trong tệp dữ liệu. Dùng thật thì số đó chưa tồn tại.

Đo thử trên bốn tình huống của nhóm dò (WAPE, thấp là tốt). Ở hai cột cuối, số bên trái là lúc mạng cũ được biết giờ ngay trước, tức là cách trang Models đang chấm. Số bên phải là lúc nó phải tự đoán cả ngày từ 00:00, tức là bài mà cây đang làm:

| Tình huống | Cùng giờ tuần trước | LightGBM | LSTM cũ | GRU cũ |
| --- | --- | --- | --- | --- |
| GD1501_A COVID | 17,3% | 15,3% | 32,2% → 44,0% | 32,6% → 45,3% |
| GD1501_A ổn định | 20,4% | 15,1% | 16,1% → 21,3% | 15,8% → 21,4% |
| I‑94 07/2016 | 10,3% | 8,1% | 10,9% → 13,5% | 11,7% → 15,9% |
| Thuê xe 04–09/2012 | 21,3% | 20,5% | 15,3% → 20,0% | 15,4% → 24,3% |

- **So như hiện nay thì dễ chọn nhầm.** Ở thuê xe, hai mạng trông tốt hơn hẳn LightGBM (khoảng 15% so với 20,5%), và trên production hệ thống đã chọn GRU ([E8](E8-bai-toan-thue-xe.md)). Nhưng khi phải dự báo cho ngày mai thì GRU loại đó sai 24,3%, kém cả cách chép tuần trước.
- **Mạng cũ học chưa tốt.** Dù được biết giờ ngay trước, nó vẫn kém LightGBM ở ba trong bốn nơi. Vậy không chỉ cần đổi bài toán, mà còn phải xem lại mạng nên đọc gì và học thế nào.

![Một tuần, ba cách](figures/E11-1-hai-bai-toan.png)

*Cách đọc hình:* một tuần bình thường của nhóm dò (tuần có sai số gần với cả năm nhất, không chọn bằng mắt), mô hình GRU. Hình trên và hình giữa là **cùng một mạng cũ**: được biết giờ ngay trước thì sai 16,2%, tự đoán cả ngày thì sai 20,7% và đường dự báo trễ hơn thực tế. Hình dưới là mạng mới, làm đúng bài khó đó, sai 14,1%.

**Cách sửa:** LSTM, GRU cũng dự báo cả 24 giờ một lần lúc 00:00, chỉ nhìn những gì đã biết ở thời điểm đó, giống hệt nhóm cây. Khi đó năm mô hình cùng làm một bài và MAE so được với nhau.

**Từ ngữ dùng trong file này**

| Từ | Nghĩa |
| --- | --- |
| *Mạng cũ* | LSTM, GRU trước E11: đọc 72 giờ liền trước để đoán một giờ (`neural_sequence`) |
| *Mạng mới* | LSTM, GRU của E11: lúc 00:00 đoán cả 24 giờ của ngày (`neural_day_ahead`) |
| *Cây* | RandomForest, XGBoost, LightGBM với đầu vào của E10 (`tree_day_ahead`) |
| *Cùng giờ tuần trước* | Mốc ngây thơ: lấy đúng số xe của giờ này tuần trước, không cần mô hình |
| *WAPE* | Tổng số xe đoán lệch chia tổng số xe thật, tính bằng % |
| *Seed* | Số khởi tạo ngẫu nhiên. Mạng train lại với seed khác thì ra kết quả hơi khác, nên phải thử nhiều seed |
| *Epoch* | Một lượt đọc hết dữ liệu học |

### Năm câu hỏi

| | Câu hỏi | Trả lời ở bước |
| --- | --- | --- |
| 1 | Mạng nên đọc gì và học thế nào? | 1 (nhóm dò) |
| 2 | Khi cùng dự báo cả ngày, mạng mới so với cùng giờ tuần trước, mạng cũ và cây ra sao? | 2 (nhóm chấm) |
| 3 | Dự báo xa nhiều ngày thì sai thêm bao nhiêu? | 3 |
| 4 | Trang Models sẽ hiện gì, train lâu hơn hay nhanh hơn? Bộ chọn đầu vào khi retrain còn dùng được không? | 4, 5 (qua đúng hàm huấn luyện của hệ thống) |
| 5 | Bản đem phục vụ có còn nên học 100% dữ liệu như [E9](E9-tai-huan-luyen-ba-muc.md) kết luận không? | 6 |

## 2. Dữ liệu

Giống hệt E10, để so được với số của nhóm cây. Tất cả là **dữ liệu thật** (xem [E0](E0-dataset.md) và [E8](E8-bai-toan-thue-xe.md)); riêng hai vùng demo tự tạo ở bước 4 chỉ để giải thích con số trên web.

| Dataset | Khoảng thời gian | Dùng ở |
| --- | --- | --- |
| Glasgow GD1501_A | 10/2019 → 09/2023 | Nhóm dò |
| I‑94 Minneapolis | 10/2012 → 09/2018 | Nhóm dò (07/2016 → 06/2017), nhóm chấm (07/2017 → 06/2018) |
| Thuê xe đạp Washington D.C. | 01/2011 → 12/2012 | Nhóm dò (04 → 09/2012), nhóm chấm (10 → 12/2012) |
| Glasgow GD1351_R, GD0801 | 10/2019 → 09/2023 | Nhóm chấm |

Mỗi cảm biến Glasgow có hai tình huống dài một năm: **COVID** (03/2020 → 02/2021, thói quen đi lại đổi đột ngột) và **ổn định** (10/2022 → 09/2023).

**Nhóm dò** dùng để chọn thiết kế, xem bao nhiêu lần cũng được. **Nhóm chấm** chỉ dùng để chấm thiết kế đã chốt.

## 3. Cách làm

### 3.1 Thiết kế mới

Một ngày là một chuỗi 24 bước, mỗi bước là một giờ của ngày cần dự báo. Mạng đọc từ 0:00 đến 23:00 rồi trả về 24 số cùng lúc.

Ở mỗi bước, mạng đọc **đúng 16 đầu vào của nhóm cây** (E10 mục 3.1), lấy từ cùng một chỗ tính. Khác biệt chỉ là cách đưa số vào, vì mạng không tự hiểu con số như cây:

| Phần | Đưa vào mạng thế nào | Vì sao |
| --- | --- | --- |
| Giờ, thứ | Mỗi giờ (24) và mỗi thứ (7) là một công tắc 0/1 | 23 không "lớn hơn" 0, chúng nằm cạnh nhau. Cây tự cắt khoảng được, mạng thì không |
| Tháng | sin và cos | Tháng 12 nằm cạnh tháng 1 |
| Cuối tuần, ngày lễ | 0/1 | |
| Số xe đã qua (11) | Chia cho **số xe trung bình 7 ngày gần nhất** (gọi là *mức*) rồi chuẩn hóa. Dự báo của mạng được nhân lại với mức đó | Mạng chỉ phải học *hình dạng* của một ngày. Đường đông gấp đôi thì dự báo tăng gấp đôi, dù trước đây chưa từng đông như vậy |
| Mọi số ở trên | Số nào nằm ngoài khoảng nhỏ nhất–lớn nhất của những ngày đã học thì lấy số gần nhất trong khoảng đó | Gặp số quá lạ thì mạng trả lời hú họa. Cây vốn đã làm vậy |

- **Mạng:** một lớp LSTM hoặc GRU 48 ô nhớ, một lớp 24, dropout 0,2, mỗi giờ một số ra. Cỡ này giống mạng cũ.
- **Học:** 40 epoch, mỗi lượt cập nhật đọc 32 ngày, tốc độ học giảm dần từ 0,003 về 0. Nhờ vậy mạng tự ổn định, không phải giữ lại ngày nào để quyết định lúc dừng.
- **Chấm công bằng:** cùng giờ được học, cùng ba fold, cùng final test, cùng cách điền giờ thiếu với nhóm cây. Mạng được chấm trên một ngày thì không học giờ nào từ 00:00 của ngày đó trở đi.
- **Dự báo nhiều ngày:** đúng luật của E10. Nối tiếp 7 ngày đầu, từ ngày thứ 8 nhìn lại những ngày mà ngày cùng thứ trong tuần đầu đã nhìn.
- **Mã:** [src/day_ahead_networks.py](../src/day_ahead_networks.py) (đưa số vào, đọc số ra; huấn luyện và web dùng chung) và [src/day_ahead_network_training.py](../src/day_ahead_network_training.py) (huấn luyện, chấm, lưu).

### 3.2 Bước 1 — chọn thiết kế (chỉ trên nhóm dò)

Bước này **đã chạy trước khi viết file này**, vì phải có một thiết kế chạy được thì mới viết được mã hệ thống. Mọi lượt thử đều được kể lại ở mục 4.1, kể cả lượt kém.

**Luật chọn:** ở mỗi tình huống, tính mức chênh WAPE so với LightGBM của E10; lấy trung bình bốn tình huống; thấp nhất thắng. Chênh nhau dưới 1 điểm coi là hòa, khi đó chọn cách đơn giản hơn. Thiết kế dẫn đầu được chạy lại với ba seed.

LSTM và GRU dùng chung một thiết kế. Mạng học lại mỗi 91 ngày (thuê xe 61), cửa sổ 24 tháng.

Các lượt thử train hàng chục mạng cùng lúc bằng mã riêng cho nhanh. Vì vậy thiết kế được chọn phải **train lại bằng đúng mã của hệ thống** trên nhóm dò, và chỉ được chấm khi hai bên cho số tương đương. Phép kiểm này đã phát hiện một điểm yếu và làm thiết kế đổi thêm một lần, trước khi chấm (mục 4.1).

### 3.3 Bước 2 — chấm một lần trên nhóm chấm

Sáu tình huống × hai mạng = 12 ô. Bốn cách dự báo, chấm trên **đúng các giờ của E10**:

| Cách | Chi tiết |
| --- | --- |
| Cùng giờ tuần trước | Như E10 |
| Cây | Số đã lưu của E10 bước 2, không chạy lại |
| Mạng cũ | Train như hệ thống từng train (72 giờ, 3 epoch, seed 42). Muốn đoán cả ngày thì phải nối tiếp: đoán 0:00, coi số đoán đó là thật để đoán 1:00, và cứ thế. Nó vẫn được cho biết **thời tiết thật** của từng giờ, nên phép so này đang **ưu ái mạng cũ** |
| Mạng mới | Ba seed (42, 1, 2). Sai số là trung bình của ba seed |

Mô hình học lại mỗi 28 ngày, cửa sổ 24 tháng. Mỗi mức chênh kèm khoảng tin cậy 95%: rút ngẫu nhiên cả tuần (có lặp lại) 2.000 lần, như E10.

Ghi thêm sai số của mạng cũ khi **được biết số xe thật của giờ ngay trước**. Đó là con số trang Models đang hiện; đặt cạnh nhau để thấy nó không so được với các cột khác.

### 3.4 Bước 3 — dự báo xa 1 đến 30 ngày

Như bước 3 của E10: cứ ba ngày lấy một mốc 00:00, dự báo liền 30 ngày bằng đúng hàm của hệ thống, cùng các mốc và các giờ. So với lặp lại tuần cuối cùng đã biết và với LightGBM của E10. Mạng seed 42.

### 3.5 Bước 4 — qua đúng hàm huấn luyện của hệ thống

Train như khi bấm Train trên web (3 fold, 15% cuối để chấm) với mạng cũ và mạng mới, trên ba vùng của E10 bước 4. Ghi MAE trang Models sẽ hiện, thời gian CPU, kích thước mô hình. Hai vùng demo tự tạo (TP.HCM, Hà Nội) chạy thêm với mạng mới, chỉ để giải thích con số trên web.

### 3.6 Bước 5 — bộ chọn đầu vào khi retrain

Khi retrain, hệ thống dùng SHAP để thử bỏ bớt đầu vào của LSTM, GRU và chỉ bỏ nếu MAE kiểm tra chéo không tăng quá 2% ([E6](E6-xai-chon-dac-trung.md)). Chạy lại ba vùng của bước 4 với bộ chọn được bật, xem nó bỏ gì, có làm hỏng final test không và tốn thêm bao lâu.

### 3.7 Bước 6 — bản phục vụ học 85% hay 100% dữ liệu?

Mạng được chấm chỉ học 85% đầu của cửa sổ, vì 15% cuối dùng để chấm. Bản đem phục vụ thì học lại đủ 100%, theo kết luận của E9 cho mạng cũ. Kiểm lại với mạng mới ở đúng tám thời điểm retrain của E9 bước 6 (bốn tình huống, Glasgow GD1351_R và I‑94): so MAE của 28 ngày sau đó, ba seed.

**Luật giữ như E9, xét riêng từng loại mạng:** học 100% nếu bản 100% tốt hơn ở ≥ 6/8 thời điểm và MAE trung bình không tệ hơn. Không đạt thì loại đó chỉ học 85%.

### 3.8 Tiêu chí thành công

| # | Tiêu chí | Đạt khi |
| --- | --- | --- |
| 1 | Mạng mới tốt hơn cùng giờ tuần trước (bước 2) | 12/12 ô |
| 2 | Mạng mới tốt hơn mạng cũ khi cùng dự báo cả ngày (bước 2) | 12/12 ô |
| 3 | Mạng mới không kém LightGBM quá 5%, tính trung bình sáu tình huống (bước 2) | Cả LSTM và GRU |
| 4 | Dự báo ngày thứ 7 không kém cách lặp lại tuần trước (bước 3) | ≥ 10/12 ô |
| 5 | Thời gian CPU để train không nhiều hơn mạng cũ (bước 4) | 6/6 lượt train |

**Kết luận viết sẵn cho từng kết quả:**

| Kết quả | Kết luận | Việc làm tiếp |
| --- | --- | --- |
| Đạt cả 5 | Năm mô hình so được với nhau, và LSTM, GRU đủ tốt để cạnh tranh với cây | Đưa lên hệ thống làm cách train mặc định của LSTM, GRU |
| Trượt 1 ở một vài ô | Có nơi cách chép tuần trước vẫn tốt hơn mạng | Vẫn đưa lên nếu 2 đạt; ghi rõ ô nào |
| Trượt 2 | Có nơi mạng cũ tự nối tiếp lại tốt hơn | Tìm nguyên nhân trước khi đưa lên |
| Trượt 3 | Mạng kém cây rõ rệt | Vẫn đưa lên để so công bằng, vì hệ thống tự chọn theo MAE; ghi rõ là nên dùng cây |
| Trượt 4 | Mạng dự báo xa kém tin cậy | Ghi vào hướng dẫn; cân nhắc giới hạn số ngày riêng cho mạng |
| Trượt 5 | Đổi lấy sự công bằng bằng thời gian train | Giảm epoch rồi đo lại, hoặc ghi rõ chi phí |

**Dự đoán trước khi chấm:** GRU chênh LightGBM trong khoảng −9% đến 0%, LSTM −8% đến +2%. Mạng cũ khi phải tự đoán cả ngày thua cả cùng giờ tuần trước ở ít nhất 8/12 ô. Chênh lệch giữa ba seed dưới 1 điểm WAPE, lớn nhất ở năm COVID, nơi mạng gặp nhiều ngày lạ nhất.

### 3.9 Giới hạn biết trước

- **Nhóm chấm không còn mới với dự án.** E10 đã chấm nhóm cây trên đúng các giờ này. LSTM, GRU kiểu mới thì chưa từng chạy trên đó.
- **Nhóm dò được dùng rất nhiều lần** (46 cách khác nhau), nên con số của nhóm dò có thể đẹp hơn thật. Chỉ con số của nhóm chấm mới dùng để kết luận.
- LSTM và GRU dùng chung một thiết kế, phần lớn được chọn bằng GRU. LSTM có thể còn tốt hơn nếu chỉnh riêng.
- Chưa dùng bản tin dự báo thời tiết, giống nhóm cây.
- Ba cảm biến Glasgow ở cùng thành phố và cùng thời gian, nên nhóm dò và nhóm chấm không độc lập hoàn toàn.

### 3.10 Thay đổi so với thiết kế này

Chưa có.

## 4. Kết quả

### 4.1 Bước 1 — mạng nên đọc gì và học thế nào?

Con số dưới đây là **mức chênh WAPE so với LightGBM của E10**, trung bình bốn tình huống của nhóm dò; âm là tốt hơn LightGBM. Đủ 46 cách đã thử, từng tình huống và từng seed, ở [step1_designs.csv](outputs/e11/step1_designs.csv). Các câu hỏi được thử lần lượt từ trên xuống, câu sau giữ lựa chọn của câu trước.

| Câu hỏi nhỏ | Các cách đã thử | So LightGBM |
| --- | --- | --- |
| **1. Đọc theo kiểu nào?** (GRU, lịch sin/cos) | **24 giờ của ngày cần đoán, mỗi giờ 16 đầu vào** | **0,0%** |
| | Như trên, đọc thêm một lượt ngược từ 23:00 về 0:00 | +4,2% |
| | Mỗi giờ một chuỗi riêng: cùng giờ đó của 14 ngày trước | +10,3% |
| | Đọc 168 giờ liền trước rồi mới đoán 24 giờ (gần với mạng cũ nhất) | +29,8% |
| **2. Học bao nhiêu epoch?** (GRU, lịch sin/cos) | 20 → **40** → 80 | +5,5% → **0,0%** → +2,0% |
| | Tốc độ học cố định, 15 → 30 → 60 → 100 | +13,1% → +4,6% → −0,2% → +3,2% |
| **3. Đưa giờ và thứ vào thế nào?** (GRU) | Để nguyên số, như cây | +2,8% |
| | sin và cos | 0,0% |
| | **Mỗi giờ, mỗi thứ một công tắc 0/1** (3 seed) | **−2,7%** |
| **4. Có chia số xe cho mức 7 ngày không?** (3 seed) | GRU: không chia → **chia** | −2,7% → **−4,3%** |
| | LSTM: không chia → **chia** | +3,7% → **+0,2%** |
| | GRU, thay vì chia: đoán phần chênh so với trung bình cùng giờ 7 ngày (1 seed) | +1,3% |
| **5. Có cần đủ số xe cùng giờ của 14 ngày không?** (GRU, 3 seed) | **16 đầu vào của cây** → cả 14 ngày | **−4,3%** → −4,5% |
| **6. Đã chia rồi thì có cho mạng đọc thêm chính mức đó không?** (3 seed) | GRU: đọc → **không đọc** | −4,3% → **−7,6%** |
| | LSTM: đọc → **không đọc** | +0,2% → **−6,1%** |
| **7. Có giữ số lạ trong khoảng đã học không?** (không đọc mức, 3 seed) | GRU: không giữ → giữ số xe → **giữ mọi đầu vào** | −7,6% → −7,7% → **−7,9%** |
| | LSTM: không giữ → giữ số xe → **giữ mọi đầu vào** | −6,1% → −6,1% → **−6,5%** |

- **Kiểu gần với mạng cũ nhất lại kém nhất.** Đọc 168 giờ liên tục buộc mạng tự nhớ lại chuyện của tuần trước, trong khi 16 đầu vào đưa thẳng những số đó tới đúng giờ cần dùng.
- **Đủ 14 ngày hay 16 đầu vào là hòa** (chênh 0,2 điểm). Chọn 16 đầu vào vì giống hệt nhóm cây.
- **40 epoch cho mọi độ dài cửa sổ.** Đã thử cho cửa sổ ngắn học nhiều epoch hơn để bù số lần cập nhật, nhưng càng học càng kém: cửa sổ 5 tháng học 40 → 80 → 180 epoch thì chênh +18% → +24% → +32%; cửa sổ 10 tháng học 40 → 95 epoch thì +5% → +10% (GRU với thiết kế ở câu 3, mốc so vẫn là LightGBM học 24 tháng).
- **Cửa sổ ngắn vẫn nên tránh.** Với thiết kế cuối, GRU học 24 → 10 → 5 tháng thì chênh −7,9% → −3,0% → +6,9%.

**Câu 6 và 7 đến từ phép kiểm bằng mã của hệ thống.** Thiết kế sau câu 5 đã được viết vào hệ thống rồi train lại trên nhóm dò. Ở năm COVID, hai bên không khớp: WAPE của GRU là 15,0% với seed 1 và 2 nhưng 17,3% với seed 42, trong khi bản thử chỉ từ 14,6% đến 15,0%. LSTM cũng vậy. Lần theo thì ra ba tháng đầu của đợt phong tỏa. Lúc đó mạng mới có 104 ngày dữ liệu để học, và 58% số ngày có mức xe **thấp hơn mọi tuần nó từng học**. Gặp số quá lạ, mỗi seed trả lời một kiểu. WAPE của ba tháng đó, trung bình 12 seed (thấp nhất – cao nhất), chạy bằng mã hệ thống ([step1b_seeds.csv](outputs/e11/step1b_seeds.csv)):

| Cách | LSTM | GRU |
| --- | --- | --- |
| Đọc mức, không giữ (thiết kế sau câu 5) | 17,4% (14,7 – 25,6) | 16,9% (13,5 – 25,8) |
| Đọc mức, giữ mọi đầu vào | 14,1% (13,0 – 18,1) | 13,5% (12,3 – 16,3) |
| Không đọc mức, không giữ | 14,6% (13,4 – 17,2) | 13,6% (12,4 – 15,8) |
| **Không đọc mức, giữ mọi đầu vào** | **13,5% (12,6 – 15,5)** | **12,7% (11,9 – 14,0)** |

Để so: trong ba tháng này, cùng giờ tuần trước sai 14,7% và LightGBM học đến hết tháng 2 sai 14,8%.

Bỏ đầu vào "mức" còn giúp ở nơi không có biến cố. Lượt thuê xe từ tháng 4 đến tháng 9 năm 2012 cao hơn cùng kỳ năm trước khoảng 55%. Mạng đọc mức thì kéo dự báo về mức quen thuộc, nên tổng số lượt đoán được thấp hơn thật 8–10%; không đọc mức thì chỉ còn thấp hơn 1–2% (đo với seed 42).

Theo luật ở mục 3.2 thì "không giữ" và "giữ mọi đầu vào" là hòa (chênh dưới 1 điểm). Vẫn chọn **giữ mọi đầu vào** vì nó thu hẹp hẳn khoảng cách giữa các seed trong bảng trên, đúng điểm yếu mà phép kiểm vừa tìm ra.

**Kiểm lại thiết kế cuối bằng mã của hệ thống** ([step1_system.csv](outputs/e11/step1_system.csv)). WAPE, trung bình ba seed; trong ngoặc là số của lượt thử:

| Tình huống | Cùng giờ tuần trước | LightGBM (E10) | LSTM | GRU |
| --- | --- | --- | --- | --- |
| GD1501_A COVID | 17,3% | 15,3% | 14,5% (14,2) | 14,0% (14,0) |
| GD1501_A ổn định | 20,4% | 15,1% | 14,8% (14,6) | 14,5% (14,6) |
| I‑94 07/2016 | 10,3% | 8,1% | 7,9% (8,0) | 7,8% (7,9) |
| Thuê xe 04–09/2012 | 21,3% | 20,5% | 18,1% (17,9) | 17,2% (17,1) |
| **So LightGBM, trung bình bốn tình huống** | | | **−5,6%** (−6,5%) | **−8,2%** (−7,9%) |

Lần này hai bên khớp: lệch nhau tối đa 0,3 điểm WAPE, và ba seed ở mỗi nơi chênh nhau không quá 0,5 điểm. Thiết kế được chốt từ đây.
