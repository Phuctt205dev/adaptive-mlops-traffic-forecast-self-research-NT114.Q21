# E12 — LSTM, GRU dự báo cả ngày từ 00:00 thì tốt đến đâu?

> **Cập nhật:** 25/12/2026 · **Trạng thái:** đã chạy, đã kiểm. Đạt 4/5 tiêu chí.
> **Kết luận ngắn:** Trước đây LSTM, GRU được biết số xe thật của giờ ngay trước, nên sai số của chúng không so được với cây. Nay chúng dự báo **cả ngày một lần, lúc 00:00**, từ đúng những thông tin của cây. Trên dữ liệu thật, mạng mới hơn cách chép tuần trước và hơn mạng cũ ở **12/12 ô**. So với LightGBM, **GRU sai ít hơn 5,4%, LSTM ngang** (−1,9%). Train tốn ít hơn một nửa CPU.
> **Chỗ còn yếu:** khi giao thông đổi đột ngột (năm COVID), dự báo cho ngày thứ 5–7 có thể kém cách chép tuần trước, nhất là với LSTM.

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

![Một tuần, ba cách](figures/E12-1-hai-bai-toan.png)

*Cách đọc hình:* một tuần bình thường của nhóm dò (tuần có sai số gần với cả năm nhất, không chọn bằng mắt), mô hình GRU. Hình trên và hình giữa là **cùng một mạng cũ**: được biết giờ ngay trước thì sai 16,2%, tự đoán cả ngày thì sai 20,7% và đường dự báo trễ hơn thực tế. Hình dưới là mạng mới, làm đúng bài khó đó, sai 14,1%.

**Cách sửa:** LSTM, GRU cũng dự báo cả 24 giờ một lần lúc 00:00, chỉ nhìn những gì đã biết ở thời điểm đó, giống hệt nhóm cây. Khi đó năm mô hình cùng làm một bài và MAE so được với nhau.

**Từ ngữ dùng trong file này**

| Từ | Nghĩa |
| --- | --- |
| *Mạng cũ* | LSTM, GRU trước E12: đọc 72 giờ liền trước để đoán một giờ (`neural_sequence`) |
| *Mạng mới* | LSTM, GRU của E12: lúc 00:00 đoán cả 24 giờ của ngày (`neural_day_ahead`) |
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

Bốn thay đổi. Ba điều đầu có **trước khi tính điểm lần nào** trên nhóm chấm:

1. **Sửa một lỗi mà lượt soát mã độc lập tìm ra: đoạn dài toàn số 0 làm hỏng mạng.** Đường đóng một tuần, hoặc cảm biến hỏng ghi số 0, thì mức 7 ngày gần bằng 0. Chia cho mức đó, mấy ngày đầu sau khi mở lại trông đông gấp nhiều lần bình thường, và kéo giãn thang số đến mức mọi ngày khác trông như nhau. Nay những ngày đó không dùng để học. Cách sửa được chọn và đo trên nhóm dò (mục 4.1, câu 8). Để dựng lại lỗi, lượt soát đã chấm thử GRU trên I‑94 từ 15/06 đến 31/07/2017, trong đó tháng 7 thuộc nhóm chấm; không điều gì trong thiết kế được chọn theo các số đó. **Không cửa sổ học nào của nhóm chấm có ngày như vậy**, nên mọi mạng được chấm giống hệt trước và sau khi sửa. Trên nhóm dò chỉ I‑94 có hai ngày bị bỏ (11 và 12/06/2015, ngay sau đoạn mất dữ liệu 308 ngày); số của nó ở bảng cuối câu 7 mục 4.1 đã được tính lại, nhích lên chưa đến 0,1 điểm.
2. Tệp dự báo mà `e12_fits.py` ghi có một cột thời gian mang sai tên. Đã sửa tên cột, con số không đổi.
3. Máy tính khởi động lại giữa chừng và mất 179 trong 592 lượt train đã xong. Toàn bộ được chạy lại bằng cùng mã, cùng seed.
4. **Đổi số thực nghiệm từ E11 thành E12** sau khi chấm, vì trong lúc đó một thực nghiệm khác đã lên hệ thống với số E11 ([thử vận hành đợt 2](E11-thu-van-hanh-dot-2.md)). Các commit trước đó của thực nghiệm này vì vậy ghi "e11". Nội dung, tiêu chí và số liệu không đổi.

## 4. Kết quả

### 4.1 Bước 1 — mạng nên đọc gì và học thế nào?

Con số dưới đây là **mức chênh WAPE so với LightGBM của E10**, trung bình bốn tình huống của nhóm dò; âm là tốt hơn LightGBM. Đủ 46 cách đã thử, từng tình huống và từng seed, ở [step1_designs.csv](outputs/e12/step1_designs.csv). Các câu hỏi được thử lần lượt từ trên xuống, câu sau giữ lựa chọn của câu trước.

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

**Câu 6 và 7 đến từ phép kiểm bằng mã của hệ thống.** Thiết kế sau câu 5 đã được viết vào hệ thống rồi train lại trên nhóm dò. Ở năm COVID, hai bên không khớp: WAPE của GRU là 15,0% với seed 1 và 2 nhưng 17,3% với seed 42, trong khi bản thử chỉ từ 14,6% đến 15,0%. LSTM cũng vậy. Lần theo thì ra ba tháng đầu của đợt phong tỏa. Lúc đó mạng mới có 104 ngày dữ liệu để học, và 58% số ngày có mức xe **thấp hơn mọi tuần nó từng học**. Gặp số quá lạ, mỗi seed trả lời một kiểu. WAPE của ba tháng đó, trung bình 12 seed (thấp nhất – cao nhất), chạy bằng mã hệ thống ([step1b_seeds.csv](outputs/e12/step1b_seeds.csv)):

| Cách | LSTM | GRU |
| --- | --- | --- |
| Đọc mức, không giữ (thiết kế sau câu 5) | 17,4% (14,7 – 25,6) | 16,9% (13,5 – 25,8) |
| Đọc mức, giữ mọi đầu vào | 14,1% (13,0 – 18,1) | 13,5% (12,3 – 16,3) |
| Không đọc mức, không giữ | 14,6% (13,4 – 17,2) | 13,6% (12,4 – 15,8) |
| **Không đọc mức, giữ mọi đầu vào** | **13,5% (12,6 – 15,5)** | **12,7% (11,9 – 14,0)** |

Để so: trong ba tháng này, cùng giờ tuần trước sai 14,7% và LightGBM học đến hết tháng 2 sai 14,8%.

Bỏ đầu vào "mức" còn giúp ở nơi không có biến cố. Lượt thuê xe từ tháng 4 đến tháng 9 năm 2012 cao hơn cùng kỳ năm trước khoảng 55%. Mạng đọc mức thì kéo dự báo về mức quen thuộc, nên tổng số lượt đoán được thấp hơn thật 8–10%; không đọc mức thì chỉ còn thấp hơn 1–2% (đo với seed 42).

Theo luật ở mục 3.2 thì "không giữ" và "giữ mọi đầu vào" là hòa (chênh dưới 1 điểm). Vẫn chọn **giữ mọi đầu vào** vì nó thu hẹp hẳn khoảng cách giữa các seed trong bảng trên, đúng điểm yếu mà phép kiểm vừa tìm ra.

**Kiểm lại thiết kế cuối bằng mã của hệ thống** ([step1_system.csv](outputs/e12/step1_system.csv)). WAPE, trung bình ba seed; trong ngoặc là số của lượt thử:

| Tình huống | Cùng giờ tuần trước | LightGBM (E10) | LSTM | GRU |
| --- | --- | --- | --- | --- |
| GD1501_A COVID | 17,3% | 15,3% | 14,5% (14,2) | 14,0% (14,0) |
| GD1501_A ổn định | 20,4% | 15,1% | 14,8% (14,6) | 14,5% (14,6) |
| I‑94 07/2016 | 10,3% | 8,1% | 8,0% (8,0) | 7,8% (7,9) |
| Thuê xe 04–09/2012 | 21,3% | 20,5% | 18,1% (17,9) | 17,2% (17,1) |
| **So LightGBM, trung bình bốn tình huống** | | | **−5,4%** (−6,5%) | **−8,0%** (−7,9%) |

Lần này hai bên khớp: lệch nhau tối đa 0,3 điểm WAPE, và ba seed ở mỗi nơi chênh nhau không quá 0,5 điểm. Thiết kế được chốt từ đây.

**Câu 8 — đoạn dài toàn số 0 thì học thế nào?** Câu này đến sau, từ lượt soát mã độc lập (mục 3.10). Đường đóng hai tuần, hoặc cảm biến hỏng ghi số 0, thì mức 7 ngày gần bằng 0. Mấy ngày đầu có xe trở lại vì thế trông đông gấp 7–20 lần mức đó, và kéo giãn thang số của mọi ngày khác. Thử trên nhóm dò: đổi 14 ngày trong dữ liệu học thành số 0, rồi chấm 91 ngày, bắt đầu gần ba tháng sau khi hết đoạn đó. WAPE trung bình hai seed ([step1c_closure.csv](outputs/e12/step1c_closure.csv)):

| Cửa sổ học | Dữ liệu | Mạng | Không đóng đường | Đóng, học hết mọi ngày (trước khi sửa) | **Bỏ mấy ngày đầu có xe trở lại** | Bỏ thêm cả ngày đang đóng |
| --- | --- | --- | --- | --- | --- | --- |
| 6 tháng | I‑94 | LSTM | 10,8% | 15,2% | 11,8% | 11,5% |
| | | GRU | 10,7% | 14,4% | 11,9% | 11,4% |
| | GD1501_A | LSTM | 17,0% | 22,1% | 17,6% | 18,2% |
| | | GRU | 17,5% | 22,4% | 18,8% | 19,9% |
| | **Trung bình** | | **14,0%** | **18,5%** | **15,0%** | **15,3%** |
| 24 tháng | **Trung bình** | | **11,7%** | **11,8%** | **11,6%** | **11,5%** |

- Học 6 tháng thì lỗi này làm sai số tăng từ 14,0% lên 18,5%; bỏ mấy ngày đầu có xe trở lại thì còn 15,0%. Học 24 tháng thì gần như không ảnh hưởng.
- Bỏ thêm cả những ngày đang đóng không tốt hơn rõ, nên chọn cách đơn giản hơn.
- **Ngày nào bị bỏ:** ngày có số xe trung bình gấp hơn 3 lần mức 7 ngày trước đó, **và** gấp hơn 3 lần tỉ lệ thường thấy của đúng thứ đó. Nhờ vế sau, con đường chỉ đông vào Chủ nhật không bị mất các ngày Chủ nhật.

### 4.2 Bước 2 — chấm trên dữ liệu mới

WAPE, mọi cách đều dự báo cả ngày lúc 00:00 ([step2_score.csv](outputs/e12/step2_score.csv)). Ở hai cột cuối, bên trái mũi tên là mạng cũ, bên phải là mạng mới:

| Tình huống | Cùng giờ tuần trước | LightGBM | XGBoost | RandomForest | LSTM: cũ → mới | GRU: cũ → mới |
| --- | --- | --- | --- | --- | --- | --- |
| GD1351_R COVID | 20,7% | 17,0% | 17,1% | 17,5% | 25,2% → **16,4%** | 26,5% → **15,8%** |
| GD1351_R ổn định | 11,3% | 9,0% | 8,9% | 9,2% | 13,7% → **9,1%** | 14,1% → **8,9%** |
| GD0801 COVID | 20,3% | 18,6% | 18,6% | 18,7% | 24,9% → **18,0%** | 24,3% → **17,5%** |
| GD0801 ổn định | 23,9% | 20,7% | 21,1% | 21,4% | 24,5% → **21,1%** | 24,9% → **20,2%** |
| I‑94 07/2017 | 10,4% | 7,2% | 7,2% | 7,3% | 10,3% → **7,1%** | 11,2% → **7,1%** |
| Thuê xe 10–12/2012 | 32,1% | 23,9% | 24,5% | 24,3% | 23,6% → **22,3%** | 26,2% → **20,1%** |

![So trên nhóm chấm](figures/E12-2-nhom-cham.png)

*Cách đọc hình:* mỗi hàng là một tình huống, càng sang trái càng tốt. Điểm nào bị che là vì gần trùng với điểm nằm trên nó.

Mức chênh của mạng mới, trong ngoặc là khoảng tin cậy 95%:

| Tình huống | LSTM so tuần trước | LSTM so LightGBM | GRU so tuần trước | GRU so LightGBM |
| --- | --- | --- | --- | --- |
| GD1351_R COVID | −20,4% (−27 đến −14) | −3,0% (−6 đến 0) | −23,4% (−29 đến −18) | −6,7% (−10 đến −4) |
| GD1351_R ổn định | −19,8% (−27 đến −11) | +1,3% (−2 đến +4) | −21,2% (−28 đến −13) | −0,5% (−3 đến +2) |
| GD0801 COVID | −11,5% (−17 đến −5) | −3,5% (−8 đến 0) | −13,7% (−20 đến −7) | −5,9% (−10 đến −2) |
| GD0801 ổn định | −11,8% (−16 đến −7) | +1,8% (−3 đến +7) | −15,5% (−19 đến −11) | −2,4% (−7 đến +2) |
| I‑94 07/2017 | −31,5% (−38 đến −25) | −0,8% (−4 đến +3) | −31,7% (−38 đến −25) | −1,0% (−5 đến +3) |
| Thuê xe 10–12/2012 | −30,7% (−42 đến −17) | −7,0% (−17 đến +3) | −37,4% (−47 đến −26) | −16,0% (−23 đến −9) |
| **Trung bình** | **−21,0%** | **−1,9%** | **−23,8%** | **−5,4%** |

- **Hơn cùng giờ tuần trước ở 12/12 ô** (tiêu chí 1 đạt), và cả 12 khoảng tin cậy đều nằm hẳn dưới 0.
- **Hơn mạng cũ ở 12/12 ô** (tiêu chí 2 đạt): LSTM giảm sai số trung bình 24,4%, GRU giảm 30,6%. Chỉ LSTM ở thuê xe là chưa chắc: giảm 5,6%, khoảng tin cậy từ −18% đến +8%.
- **Không kém LightGBM** (tiêu chí 3 đạt). GRU tốt hơn ở cả sáu tình huống và chắc chắn tốt hơn ở ba nơi: hai năm COVID và thuê xe. LSTM thì **ngang** LightGBM: mọi khoảng tin cậy đều chứa số 0.
- **GRU không kém LSTM ở tình huống nào**, dù nhẹ hơn. Ở I‑94 hai mạng bằng nhau.
- **Ba seed gần như giống nhau**: chênh không quá 0,5 điểm ở 11/12 ô. Riêng LSTM ở thuê xe chênh 1,1 điểm, có lẽ vì ở đó ít dữ liệu học nhất (khoảng 21–24 tháng).

**Vì sao MAE của mạng cũ không so được với cây.** Vẫn hai mạng cũ đó, trên đúng các giờ này; bên trái là lúc được biết số xe thật của giờ ngay trước (cách hệ thống từng chấm), bên phải là lúc tự đoán cả ngày:

| Tình huống | Cùng giờ tuần trước | LSTM cũ | GRU cũ | LSTM mới | GRU mới |
| --- | --- | --- | --- | --- | --- |
| GD1351_R COVID | 20,7% | 20,7% → 25,2% | 20,6% → 26,5% | 16,4% | 15,8% |
| GD1351_R ổn định | 11,3% | 12,0% → 13,7% | 12,2% → 14,1% | 9,1% | 8,9% |
| GD0801 COVID | 20,3% | 20,1% → 24,9% | 18,9% → 24,3% | 18,0% | 17,5% |
| GD0801 ổn định | 23,9% | 20,2% → 24,5% | 20,4% → 24,9% | 21,1% | 20,2% |
| I‑94 07/2017 | 10,4% | 7,9% → 10,3% | 7,8% → 11,2% | 7,1% | 7,1% |
| Thuê xe 10–12/2012 | 32,1% | 17,3% → 23,6% | 16,6% → 26,2% | 22,3% | 20,1% |

- Khi phải tự đoán cả ngày, mạng cũ **thua cả cách chép tuần trước ở 9/12 ô**.
- Ở thuê xe, GRU cũ từng hiện 16,6%, trông tốt hơn hẳn LightGBM (23,9%). Làm đúng bài dự báo cho ngày mai thì nó sai 26,2%, tức là kém hơn. Đây là chỗ hệ thống có thể chọn nhầm mô hình.
- Ở 9/12 ô, mạng mới còn tốt hơn cả mạng cũ **đang được biết trước giờ liền kề**, dù bài của mạng mới khó hơn.

### 4.3 Bước 3 — dự báo xa đến 30 ngày

WAPE theo thứ tự **lặp lại tuần trước / LightGBM / LSTM / GRU** ([step3_horizon.csv](outputs/e12/step3_horizon.csv)):

| Tình huống | Ngày 1 | Ngày 2–7 | Riêng ngày 7 | Ngày 8–14 | Ngày 15–30 |
| --- | --- | --- | --- | --- | --- |
| GD1351_R COVID | 20,2 / 16,7 / 16,0 / 16,0 | 20,4 / 20,2 / 22,1 / 20,1 | 20,5 / 21,8 / **26,7** / **22,5** | 24,2 / 23,4 / 24,4 / 23,0 | 28,4 / 27,8 / 27,6 / 26,4 |
| GD1351_R ổn định | 11,8 / 9,1 / 9,3 / 9,1 | 11,7 / 10,4 / 10,9 / 10,6 | 11,6 / 10,5 / 11,3 / 10,9 | 12,3 / 11,0 / 11,7 / 11,4 | 13,5 / 11,9 / 12,7 / 12,3 |
| GD0801 COVID | 20,7 / 18,2 / 17,9 / 17,4 | 20,6 / 20,0 / 20,7 / 19,6 | 21,0 / 20,1 / **21,8** / 20,4 | 23,4 / 21,7 / 22,3 / 21,1 | 25,7 / 23,8 / 24,3 / 23,5 |
| GD0801 ổn định | 23,5 / 20,5 / 20,8 / 20,0 | 23,5 / 21,2 / 21,1 / 20,8 | 23,2 / 20,9 / 20,9 / 20,7 | 25,8 / 22,8 / 23,2 / 22,8 | 27,0 / 24,4 / 24,1 / 23,7 |
| I‑94 07/2017 | 10,6 / 7,0 / 6,9 / 7,1 | 10,6 / 8,6 / 8,6 / 8,4 | 10,2 / 8,1 / 8,2 / 8,1 | 10,7 / 8,8 / 8,8 / 8,8 | 11,0 / 8,8 / 9,0 / 9,0 |
| Thuê xe 10–12/2012 | 32,2 / 25,8 / 26,6 / 21,1 | 30,3 / 24,4 / 26,5 / 21,8 | 32,6 / 26,7 / 27,3 / 25,0 | 30,3 / 23,1 / 28,1 / 23,0 | 35,2 / 29,0 / 30,1 / 26,4 |

![Dự báo xa](figures/E12-3-du-bao-xa.png)

- **Tiêu chí 4 trượt: ngày thứ 7 không kém lặp lại tuần trước ở 9/12 ô, cần 10.** Ba ô trượt (in đậm) đều ở năm COVID: LSTM kém 30% ở GD1351_R và 4% ở GD0801, GRU kém 10% ở GD1351_R.
- **Vì sao trượt.** Trong bảy ngày đầu, ngày sau được đoán từ ngày trước cũng là số đoán, nên sai lệch cộng dồn. Tháng 4/2020, số xe vừa giảm mạnh rồi đứng lại, nhưng cả hai mạng đoán tiếp tục giảm: dự báo cho ngày thứ 7 ở GD1351_R thấp hơn thật 44–45%. GRU chỉ kém ở mấy tháng đầu đó; tính từ tháng 6/2020 thì nó lại hơn lặp lại tuần trước (18,0% so với 18,4%). LSTM còn lặp lại lỗi này vào tháng 2/2021 (thấp hơn thật 50%).
- LightGBM cũng yếu ở đúng chỗ này (21,8% so với 20,5%), xem [E10](E10-dau-vao-nhom-cay.md) mục 4.3. Đây là điểm yếu của cách dự báo nối tiếp, nhưng ở LSTM thì nặng hơn.
- **Ngoài những lúc đổi đột ngột thì mạng dự báo xa được**: bốn tình huống còn lại đều hơn lặp lại tuần trước ở mọi khoảng ngày, kể cả ngày 15–30. GRU ngang hoặc hơn LightGBM ở thuê xe, I‑94 và GD0801, và kém hơn một chút ở GD1351_R ổn định.

### 4.4 Bước 4 — qua đúng hàm huấn luyện của hệ thống

Đây là con số trang Models sẽ hiện ([step4_system.csv](outputs/e12/step4_system.csv)). **MAE của mạng cũ và mạng mới không so được với nhau**: mạng cũ được biết số xe thật của giờ ngay trước.

| Vùng | Mạng | MAE kiểm tra chéo: cũ → mới | MAE final test: cũ → mới | CPU để train: cũ → mới | Kích thước: cũ → mới |
| --- | --- | --- | --- | --- | --- |
| GD1351_R | LSTM | 40,0 → **31,6** | 31,3 → **24,7** | 229 → 88 giây (0,39 lần) | 0,21 → 0,25 MB |
| | GRU | 37,2 → **29,0** | 32,0 → **23,5** | 304 → 100 giây (0,33 lần) | 0,17 → 0,20 MB |
| I‑94 | LSTM | 649,4 → **285,0** | 288,8 → **200,1** | 251 → 101 giây (0,40 lần) | 0,22 → 0,25 MB |
| | GRU | 538,4 → **281,6** | 273,4 → **206,0** | 291 → 102 giây (0,35 lần) | 0,18 → 0,20 MB |
| Thuê xe | LSTM | 63,7 → **45,9** | 48,4 → **49,1** | 203 → 84 giây (0,41 lần) | 0,19 → 0,25 MB |
| | GRU | 59,7 → **42,2** | 48,9 → **46,4** | 246 → 99 giây (0,40 lần) | 0,16 → 0,20 MB |

- **Dù làm bài khó hơn, mạng mới vẫn có MAE kiểm tra chéo thấp hơn mạng cũ ở cả 6 lượt** (thấp hơn 21–56%). Final test thấp hơn ở 5/6 lượt; riêng LSTM ở thuê xe cao hơn 1,5%.
- **Tiêu chí 5 đạt: 6/6 lượt train tốn ít CPU hơn**, chỉ bằng 0,33–0,41 lần mạng cũ, dù học 40 epoch thay vì 3. GRU còn được đo khi vẫn học lại 100% ở cuối; nay bỏ bước đó (mục 4.6) nên còn nhanh hơn một chút. Nay mỗi ngày là một chuỗi 24 bước, thay vì 24 chuỗi, mỗi chuỗi 72 bước.
- **Mạng cũ không train được với đúng cửa sổ của I‑94 (từ 01/07/2015).** Nó cần số thật của đúng giờ đó 10 ngày trước, mà giờ này bị thiếu, nên báo lỗi. Ở bảng trên nó bắt đầu muộn hơn một ngày (02/07/2015). Mạng mới không cần giờ đó.

**So với cây được chọn ở E10, trên cùng fold và cùng final test:**

| Vùng | MAE kiểm tra chéo: cây / LSTM / GRU | Hệ thống sẽ chọn | MAE final test: tuần trước / cây / LSTM / GRU |
| --- | --- | --- | --- |
| GD1351_R | **28,7** / 31,6 / 29,0 | RandomForest | 25,2 / 23,0 / 24,7 / 23,5 |
| I‑94 | 286,1 / 285,0 / **281,6** | GRU | 250,7 / 197,7 / 200,1 / 206,0 |
| Thuê xe | 48,3 / 45,9 / **42,2** | GRU | 56,3 / 62,7 / 49,1 / 46,4 |
| TP.HCM (tự tạo) | **361,6** / 367,7 / 366,1 | RandomForest | 389,8 / 338,8 / 341,4 / 333,8 |
| Hà Nội (tự tạo) | **405,4** / 407,6 / 408,1 | RandomForest | 501,4 / 397,5 / 396,1 / 394,1 |

- **Giờ việc chọn mô hình là công bằng**, và không nhóm nào luôn thắng: cây được chọn ở ba vùng, GRU ở hai vùng.
- **Mọi mạng mới đều hơn cùng giờ tuần trước ở final test**, kể cả ở thuê xe, nơi cây được chọn kém 11%. Ở đó số lượt thuê tăng 69% so với phần đã học: cây không đoán được mức cao hơn nhiều so với những gì đã học, còn mạng nhân dự báo với mức 7 ngày nên theo kịp.
- Ở I‑94, GRU được chọn vì kiểm tra chéo thấp hơn 1,6%, nhưng final test lại cao hơn LightGBM 4%. Khi các mô hình ngang nhau như vậy thì chọn mô hình nào cũng được.

### 4.5 Bước 5 — bộ chọn đầu vào khi retrain

Bật bộ chọn SHAP như khi retrain trên web:

| Vùng | Mạng | Đầu vào giữ lại | MAE kiểm tra chéo: đủ → rút gọn | MAE final test: đủ → rút gọn | CPU để train | Bỏ đầu vào nào |
| --- | --- | --- | --- | --- | --- | --- |
| GD1351_R | LSTM | 14/16 | 31,6 → 32,0 (+1,2%) | 24,7 → 24,9 (+0,7%) | 88 → 167 giây | `lag_72h`, `2h_before_day` |
| | GRU | 13/16 | 29,0 → 28,3 (−2,2%) | 23,5 → 23,3 (−0,6%) | 100 → 201 giây | `lag_72h`, `2h_before_day`, `month` |
| I‑94 | LSTM | 13/16 | 285,0 → 275,0 (−3,5%) | 200,1 → 190,2 (−5,0%) | 101 → 178 giây | `lag_72h`, `1h_`, `2h_before_day` |
| | GRU | 13/16 | 281,6 → 278,1 (−1,2%) | 206,0 → 203,6 (−1,2%) | 102 → 196 giây | `lag_72h`, `2h_`, `3h_before_day` |
| Thuê xe | LSTM | 14/16 | 45,9 → 46,0 (+0,4%) | 49,1 → 47,3 (−3,5%) | 84 → 155 giây | `lag_72h`, `lag_48h` |
| | GRU | 14/16 | 42,2 → 42,1 (−0,2%) | 46,4 → 45,7 (−1,5%) | 99 → 176 giây | `lag_72h`, `lag_48h` |

- **An toàn:** cả sáu lượt đều bỏ bớt 2–3 đầu vào, kiểm tra chéo tăng nhiều nhất 1,2% (luật cho phép 2%) và final test không lượt nào tệ hơn quá 0,7%. Năm trong sáu lượt còn tốt lên một chút.
- **Bỏ cái gì:** cả sáu lượt đều bỏ số xe cùng giờ ba ngày trước (`lag_72h`), rồi đến số xe 2 giờ trước 00:00 hoặc hai ngày trước. Những thông tin này gần như có sẵn trong các đầu vào còn lại.
- **Cái giá:** train tốn CPU gấp 1,8–2,0 lần. Vẫn ít hơn mạng cũ khi không bật bộ chọn. Giữ bộ chọn cho LSTM, GRU như [E6](E6-xai-chon-dac-trung.md) đề xuất.

### 4.6 Bước 6 — bản phục vụ học 85% hay 100% dữ liệu?

MAE của 28 ngày sau mỗi thời điểm retrain, trung bình ba seed ([step6_share.csv](outputs/e12/step6_share.csv)):

| Dữ liệu | Ngày retrain | LSTM: 85% → 100% | GRU: 85% → 100% |
| --- | --- | --- | --- |
| GD1351_R | 06/04/2020 (sau phong tỏa) | 21,9 → 21,6 (−1,5%) | 18,6 → 20,5 (+10,1%) |
| GD1351_R | 01/06/2020 | 55,7 → 54,1 (−2,8%) | 55,8 → 54,9 (−1,7%) |
| GD1351_R | 07/09/2020 | 31,4 → 26,2 (−16,5%) | 28,4 → 24,8 (−12,7%) |
| GD1351_R | 05/12/2022 | 39,1 → 37,6 (−3,7%) | 36,1 → 36,2 (+0,4%) |
| GD1351_R | 03/04/2023 | 21,8 → 20,7 (−5,3%) | 21,3 → 20,1 (−5,7%) |
| I‑94 | 03/10/2016 | 255,1 → 236,1 (−7,5%) | 254,0 → 250,1 (−1,5%) |
| I‑94 | 06/03/2017 | 220,1 → 225,0 (+2,2%) | 206,5 → 207,8 (+0,6%) |
| I‑94 | 02/10/2017 | 216,7 → 209,8 (−3,2%) | 221,7 → 213,4 (−3,7%) |
| **Trung bình** | | **−4,8%**, tốt hơn 7/8 | **−1,8%**, tốt hơn 5/8 |

- **LSTM học 100%** (7/8 thời điểm, luật đòi ≥ 6). **GRU chỉ học 85%** (5/8, chưa đủ), tức là bản đem phục vụ chính là bản đã được chấm. Đã sửa mã theo luật này.
- **Với GRU, hai cách gần như ngang nhau.** Trung bình thì 100% vẫn nhỉnh hơn 1,8%, và hai trong ba lần kém chỉ kém 0,4–0,6%. Tám thời điểm là quá ít để chắc chắn, nên ở đây làm theo luật đã chốt chứ không nới luật sau khi thấy kết quả.
- **Lợi ích nhỏ hơn hẳn mạng cũ** (E9: −25,9% và −22,9%). Mạng cũ học thẳng số xe nên thiếu dữ liệu mới nhất là đoán sai mức. Mạng mới chia cho mức 7 ngày, nên tự theo được mức mới dù chưa học đoạn đó: sau phong tỏa, bản 85% của GRU chỉ sai 18,6 xe mỗi giờ, trong khi mạng cũ sai 86,4.

## 5. Kết luận

**Cho LSTM, GRU dự báo cả ngày từ 00:00 là đáng làm.** Năm mô hình giờ làm cùng một bài nên MAE so được với nhau, và hai mạng đủ tốt để cạnh tranh với cây: GRU sai ít hơn LightGBM 5,4%, LSTM ngang LightGBM.

| # | Tiêu chí (chốt trước khi chấm) | Kết quả |
| --- | --- | --- |
| 1 | Tốt hơn cùng giờ tuần trước ở 12/12 ô | ✅ 12/12 (LSTM −21,0%, GRU −23,8%) |
| 2 | Tốt hơn mạng cũ khi cùng dự báo cả ngày ở 12/12 ô | ✅ 12/12 (LSTM −24,4%, GRU −30,6%) |
| 3 | Không kém LightGBM quá 5%, tính trung bình | ✅ LSTM −1,9%, GRU −5,4% |
| 4 | Ngày thứ 7 không kém lặp lại tuần trước ở ≥ 10/12 ô | ❌ 9/12 (cả ba ô trượt ở năm COVID) |
| 5 | CPU để train không nhiều hơn mạng cũ ở 6/6 lượt | ✅ 6/6 (chỉ bằng 0,33–0,41 lần) |

**Vì sao vẫn đưa lên dù trượt tiêu chí 4:** kết luận viết sẵn cho trường hợp này là ghi vào hướng dẫn và cân nhắc giới hạn số ngày. Đã ghi hướng dẫn. **Không đặt giới hạn số ngày riêng**, vì lỗi đến từ lúc giao thông đổi đột ngột chứ không từ số ngày: ở ngày 15–30, mạng hơn lặp lại tuần trước ở 12/12 ô, và cây cũng yếu ở đúng chỗ này.

**Trả lời năm câu hỏi:**

| | Câu hỏi | Trả lời |
| --- | --- | --- |
| 1 | Mạng nên đọc gì và học thế nào? | 24 giờ của ngày cần đoán, 16 đầu vào của cây, số xe chia cho mức 7 ngày, 40 epoch |
| 2 | So với các cách khác? | Hơn tuần trước và mạng cũ ở mọi ô; GRU nhỉnh hơn LightGBM, LSTM ngang LightGBM |
| 3 | Dự báo xa thì sao? | Dùng được đến 30 ngày lúc bình thường; ngày 5–7 kém tin cậy khi giao thông đổi đột ngột, nhất là LSTM |
| 4 | Trang Models hiện gì, có lâu hơn không? | MAE so được với cây; train nhanh gấp 2,5–3 lần mạng cũ; bộ chọn đầu vào vẫn dùng được |
| 5 | Bản phục vụ học bao nhiêu? | LSTM 100%, GRU 85% |

**Áp dụng cho hệ thống:**

| # | Việc | Trạng thái |
| --- | --- | --- |
| 1 | LSTM, GRU dự báo cả ngày là mặc định khi train; Dashboard, Prediction và Model Quality dùng cùng cách tính | Làm trong cùng PR với file này ([hướng dẫn](../docs/guides/DAY_AHEAD_FORECASTS.md)) |
| 2 | Bỏ những ngày đầu sau một đoạn toàn số 0 khỏi dữ liệu học của LSTM, GRU | Như trên |
| 3 | GRU phục vụ bằng chính bản đã được chấm, không học lại 100% | Như trên |
| 4 | Train lại từng vùng rồi Activate thì mới có mạng mới; mạng cũ vẫn chạy như trước | Người dùng làm trên web |
| 5 | Cho cây cũng học tỉ lệ so với mức 7 ngày (mục 6) | Hướng tiếp theo, cần một thực nghiệm riêng |

**So với dự đoán ở mục 3.8:** ba trong bốn điều đúng: GRU −5,4% (đoán −9 đến 0%), LSTM −1,9% (đoán −8 đến +2%), mạng cũ thua cùng giờ tuần trước ở 9/12 ô (đoán ≥ 8). Điều sai: ba seed chênh nhau nhiều nhất ở **thuê xe** (LSTM 1,1 điểm), không phải ở năm COVID, và vượt mức 1 điểm đã đoán.

## 6. Giới hạn

Ngoài các giới hạn biết trước ở mục 3.9:

- **Chưa tách được phần nào là nhờ mạng, phần nào là nhờ cách đưa số vào.** Cây học thẳng số xe, mạng thì học hình dạng của một ngày (chia cho mức 7 ngày). Thử nhanh trên nhóm dò: cho LightGBM cũng học tỉ lệ so với mức đó thì sai số giảm trung bình 4,9% (thuê xe −13%, GD1501_A COVID −9%, ổn định −0,6%, I‑94 tăng 3%). Trên cùng nhóm dò, LSTM và GRU hơn LightGBM hiện tại 5,4% và 8,0%. Vậy có lẽ phần lớn lợi thế của mạng đến từ cách đưa số, không phải từ bản thân mạng.
- **Dữ liệu tăng nhanh hoặc đổi đột ngột** mới chỉ có hai trường hợp thật: đợt phong tỏa 2020 ở Glasgow và lượt thuê xe tăng năm 2012. Đoạn đóng đường ở mục 4.1 câu 8 là giả lập.
- **Kết luận 85% hay 100% của GRU dựa trên tám thời điểm**, sát ngưỡng (5 so với 6) và trung bình hai cách gần bằng nhau. Nếu sau này có thêm dữ liệu thì nên đo lại.
- Mạng cũ chỉ được chấm với một seed (42), như hệ thống từng train.
- Khoảng tin cậy lấy mẫu theo tuần. Nó cho biết kết quả phụ thuộc vào tuần nào, không cho biết chênh lệch khi đổi seed (ghi riêng ở mục 4.2).
- Bước 3 chỉ dùng seed 42; phần thuê xe chỉ có 21 mốc dự báo.
- Mạng cũ trên I‑94 học ít hơn mạng mới một chút: ở ba cửa sổ bắt đầu ngay trong đoạn mất dữ liệu dài 308 ngày, nó bỏ 1–23 giờ đầu vì cần đủ lịch sử liền trước.

## 7. Cách chạy lại

Từ gốc repo, Python 3.11 với `requirements/ci.txt` (TensorFlow 2.21.0, Keras 3.14.1, numpy 2.4.6, scikit-learn 1.9.0, SHAP 0.50.0), chỉ dùng CPU, seed 42, 1 và 2. Thời gian đo trên máy 8 luồng, chạy cùng lúc với việc khác:

```bash
python -B experiments/scripts/e12_step1_designs.py            # 46 cách, nhóm dò (chạy thành nhiều đợt, không đo tổng thời gian)
python -B experiments/scripts/e12_step1b_seeds.py             # 12 seed ở ba tháng đầu phong tỏa, ≈ 13 phút
python -B experiments/scripts/e12_step1c_closure.py           # câu 8: đoạn toàn số 0, 64 lần train, ≈ 12 phút, 2 tiến trình
python -B experiments/scripts/e12_fits.py --group probe       # train mạng cho nhóm dò bằng mã hệ thống
python -B experiments/scripts/e12_step2_score.py --group probe   # kiểm lại thiết kế cuối (mục 4.1), vài giây
python -B experiments/scripts/e12_fits.py                     # 592 lần train cho nhóm chấm, ≈ 5 giờ, 3–4 tiến trình, máy đang bận
python -B experiments/scripts/e12_step2_score.py              # bảng bước 2, vài giây, sau e12_fits.py
python -B experiments/scripts/e12_step3_horizon.py            # bảng bước 3, vài giây, sau e12_fits.py
python -B experiments/scripts/e12_step4_system.py             # bước 4 và 5, 22 lượt train, ≈ 25 phút, 3 tiến trình
python -B experiments/scripts/e12_step6_share.py              # bước 6, 96 lần train, ≈ 19 phút, 2 tiến trình
python -B experiments/scripts/e12_report.py                   # ba hình, từ số đã lưu
```

`e12_fits.py` dừng rồi chạy lại thì làm tiếp phần còn thiếu. Dự báo của từng mạng (`outputs/e12/fits/`) không đưa vào Git vì nặng; các bảng tính từ đó thì có. Không script nào chạm vào database, kho file hay cụm.

## 8. Nguồn tham khảo

| Tài liệu | Tác giả/tổ chức | Dùng cho |
| --- | --- | --- |
| [E10](E10-dau-vao-nhom-cay.md) | Dự án | Dữ liệu, các giờ được chấm, 16 đầu vào, luật dự báo xa, số của nhóm cây |
| [E9](E9-tai-huan-luyen-ba-muc.md) | Dự án | Luật và tám thời điểm của bước 6 |
| [E6](E6-xai-chon-dac-trung.md) | Dự án | Bộ chọn đầu vào ở bước 5 |
| [E8](E8-bai-toan-thue-xe.md) | Dự án | Bài toán thuê xe, nơi hệ thống từng chọn GRU |
| `src/day_ahead_networks.py`, `src/day_ahead_network_training.py` | Dự án | Cách đưa số vào mạng, cách huấn luyện |
