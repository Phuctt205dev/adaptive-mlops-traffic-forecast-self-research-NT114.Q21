# E14 — Lịch train lại dự phòng nên cách nhau bao lâu?

> **Cập nhật:** 26/12/2026 · **Trạng thái:** đã chạy, đã kiểm.
> **Kết luận ngắn:** nới lịch dự phòng từ 28 lên **56 ngày**. Số lần train lại giảm 42% trên nhóm chấm và 49% trên dữ liệu mới; sai số chỉ tăng 1,2% và 0,7%. Thưa tới 168 ngày thì quá tay: sai số tăng 2,7%.
> **Ba mức có ích lúc nào:** ngay sau biến cố. Trong 11 tuần sau phong tỏa, lịch cố định 56 ngày sai nhiều hơn 9,1% so với cách cũ (ba mức + 28 ngày), còn ba mức + 56 ngày chỉ 1,1%. Tính cả năm thì ba mức **không** sai ít hơn một lịch cố định có cùng số lần train.

Mục 1–3 được chốt **trước khi chạy**. Sau khi chạy, nếu phải đổi điều gì ở đây thì ghi thêm ở mục 3.9, không sửa âm thầm.

## 1. Vì sao cần thực nghiệm này

Hệ thống train lại theo **ba mức** ([E9](E9-tai-huan-luyen-ba-muc.md)): bình thường, cảnh báo, train lại. Bên dưới ba mức còn một **lịch dự phòng**: cứ dữ liệu của mô hình đang dùng cũ 28 ngày mà chưa có lần train lại nào thì train lại, dù không có gì thay đổi.

Lịch này đang làm gần hết việc. Ở năm không có biến cố, 12–13 trong 13–14 lần train lại là do lịch gọi ([E10](E10-dau-vao-nhom-cay.md), mục 4.6). Vì vậy ba mức **chưa tiết kiệm được lần train nào** so với một lịch cố định: 18, 14 và 13 lần, trong khi lịch cố định 28 ngày cũng là 13 lần.

Con số 28 ngày có từ [E3](E3-drift-retrain.md), lúc nhóm cây chỉ nhìn lịch và thời tiết, nên phải học lại thường xuyên mới biết mức xe hiện tại. Từ [E10](E10-dau-vao-nhom-cay.md), mô hình tự thấy số xe của 7 và 14 ngày trước. Nó có thể cũ đi chậm hơn, và 28 ngày có thể dày hơn mức cần. Chưa ai đo lại.

Đề cương yêu cầu chọn cấu hình "dựa vào sai số dự báo, **số lần huấn luyện lại** và **thời gian huấn luyện**". Mỗi lần train lại tốn một lượt Kaggle, và tốn công một người xem rồi bấm Activate.

**Từ ngữ dùng trong file này**

| Từ | Nghĩa |
| --- | --- |
| *Lịch N ngày* | Lịch dự phòng gọi train lại khi dữ liệu của mô hình đang dùng đã cũ N ngày. Lần train lại nào, do drift hay do lịch, cũng bắt đầu đếm lại từ đầu |
| *WAPE* | Tổng số xe đoán lệch chia tổng số xe thật, tính bằng %. Thấp là tốt |
| *Thay đổi* | WAPE cao hơn hay thấp hơn bao nhiêu phần trăm **so với WAPE của cách đang chạy** (ba mức + lịch 28 ngày). Ví dụ từ 10,0% lên 10,2% là +2% |
| *Lịch đều cùng số lần* | Mốc đối chứng: train lại đều đặn, đúng bằng số lần mà cách đang xét đã dùng |

### Ba câu hỏi

| | Câu hỏi |
| --- | --- |
| Q1 | Lịch dự phòng thưa tới đâu thì sai số vẫn gần như không đổi? |
| Q2 | Với lịch đó, ba mức có hơn một lịch cố định không: ít lần train hơn mà không kém, và chọn lúc train có đúng hơn không? |
| Q3 | Kết luận có đúng cho cả năm loại mô hình của hệ thống không? |

## 2. Các mức đem so

| Lịch dự phòng | Tối đa mỗi năm | Ghi chú |
| --- | --- | --- |
| **28 ngày** (đang dùng) | 13 lần | Mốc so sánh |
| 42 ngày | 8 lần | |
| 56 ngày | 6 lần | |
| 84 ngày | 4 lần | Khoảng mỗi quý |
| 112 ngày | 3 lần | |
| 168 ngày | 2 lần | Khoảng nửa năm |
| Không có lịch | 0 lần | Chỉ ba mức gọi train lại |

Mức nào cũng chạy cùng **ba mức của E9, giữ nguyên bốn ngưỡng** (cảnh báo 1,0; rất lớn 1,5; 3 lần kiểm; sai số tăng 50%). Mọi thứ khác như hệ thống: đầu vào của E10, cửa sổ 24 tháng, nhóm cây học 100% cửa sổ, nghỉ 72 giờ giữa hai lần train, seed 42.

Để trả lời Q2, mỗi mức còn chạy thêm hai cách **không có ba mức**: chỉ lịch N ngày, và lịch đều cùng số lần.

## 3. Cách làm

### 3.1 Dữ liệu

Phát lại từng ngày trên dữ liệu thật, bằng đúng bộ mô phỏng của E9 và E10. Mỗi tình huống dài một năm.

| Nhóm | Dùng để | Tình huống |
| --- | --- | --- |
| **Nhóm dò** | Chọn một mức lịch | GD1501_A: COVID (03/2020 → 02/2021), hồi phục (03/2021 → 02/2022), ổn định (10/2022 → 09/2023) · I‑94 07/2016 → 06/2017 |
| **Nhóm chấm** | Chấm **một lần** | GD1351_R và GD0801: COVID, hồi phục, ổn định · I‑94 07/2017 → 06/2018 |

Cách chia giống [E13](E13-chon-du-lieu-retrain.md), chỉ bỏ thuê xe: hai tình huống thuê xe dài 3 và 6 tháng, không đủ để so các lịch từ 84 ngày trở lên.

### 3.2 Bốn lượt lệch nhau

Lịch rơi trúng ngày nào là chuyện may rủi. Ví dụ, một lần train ngay trước phong tỏa thì phí, ngay sau thì rất lợi. Lịch càng thưa, may rủi càng lớn.

Vì vậy mỗi mức chạy **bốn lượt**. Lần train theo lịch đầu tiên rơi vào ngày thứ N/4, N/2, 3N/4 và N; các lần sau cách nhau N ngày. Kết quả của một mức là **trung bình bốn lượt**. Lượt cuối chính là cách tính của E9 và E10.

### 3.3 Chỉ số

| Chỉ số | Cách tính |
| --- | --- |
| Sai số | WAPE của mọi giờ trong tình huống, kèm mức *thay đổi* |
| Sai số sau biến cố | Như trên, chỉ tính 22/03 → 06/06/2020 (11 tuần sau phong tỏa ở Glasgow), cùng khoảng với E9 |
| Số lần train lại | Tổng trong tình huống, tách do drift và do lịch |
| Thời gian huấn luyện | Tổng số giây train của mô phỏng. Chỉ ghi lại |
| Khoảng tin cậy 95% | Rút ngẫu nhiên cả tuần (có lặp lại) 2.000 lần, như E13 |

### 3.4 Các bước

1. **Kiểm máy mô phỏng.** Chạy lại các ô đã có ở E10 (lượt thứ tư, LightGBM). WAPE và số lần train phải trùng `outputs/e10/step5_policies.csv`. Sai thì dừng để sửa.
2. **Dò** trên nhóm dò với LightGBM và XGBoost, đủ bảy mức. Chọn một mức theo luật ở 3.5. RandomForest train chậm gấp 10–20 lần nên chỉ dùng ở bước chấm.
3. **Chấm một lần** trên nhóm chấm với ba loại cây, so mức được chọn với 28 ngày. LightGBM và XGBoost chạy đủ bảy mức để vẽ đường đánh đổi; các mức không được chọn không dùng để đổi lựa chọn.
4. **LSTM, GRU** trên nhóm chấm: chỉ mức được chọn và 28 ngày, một lượt (lượt thứ tư), một seed, vì mỗi lần train mất khoảng một phút. Mỗi mạng học đúng phần dữ liệu như bản được phục vụ: LSTM 100% cửa sổ, GRU 85% ([E12](E12-lstm-gru-du-bao-ca-ngay.md), mục 4.6).
5. Vẽ hình, viết mục 4–6. Đạt thì sửa mã trong cùng PR.

### 3.5 Luật chọn (chỉ trên nhóm dò)

Một mức **qua** khi đạt cả hai, tính trung bình hai loại cây:

- trung bình bốn tình huống tăng **không quá 2%**;
- không tình huống nào tăng **quá 5%**.

Chọn mức **thưa nhất** sao cho nó và **mọi mức dày hơn nó** đều qua. Điều kiện sau để không chọn nhầm một mức qua nhờ may mắn. Không mức nào qua thì giữ 28 ngày.

**Vì sao là 2% và 5%:** ở E10 và E13, chênh 1–2% không tách được khỏi ngẫu nhiên. Còn E3 coi một lần train lại là *đáng* khi sai số giảm từ 15%; 5% là một phần ba mức đó.

### 3.6 Tiêu chí (trên nhóm chấm, trung bình ba loại cây)

| # | Tiêu chí | Đạt khi |
| --- | --- | --- |
| 1 | Sai số gần như không đổi | Trung bình 7 tình huống tăng ≤ 2% |
| 2 | Không làm hại nơi nào | Không tình huống nào tăng quá 5% |
| 3 | Không chậm hơn sau biến cố | 11 tuần sau phong tỏa: cả GD1351_R và GD0801 tăng ≤ 5% |
| 4 | Bớt được đáng kể | Tổng số lần train lại của 7 tình huống giảm ≥ 1/3 |
| 5 | Đúng cả với LSTM, GRU | Trung bình 7 tình huống của **mỗi** mạng tăng ≤ 5% |

Tiêu chí 5 nới hơn vì mỗi mạng chỉ chạy một lượt, một seed.

**Q2** không dùng để quyết định đổi lịch, chỉ để biết được phép viết gì trong khóa luận:

- *Ít hơn mà không kém:* so với lịch cố định 28 ngày (không có ba mức), số lần train giảm ≥ 1/3 và sai số trung bình tăng ≤ 2%.
- *Chọn đúng lúc:* so với lịch đều cùng số lần, trung bình hai tình huống COVID. Thấp hơn từ 2% là **có ích**; chênh dưới 2% là **ngang**; cao hơn từ 2% là **kém**.

### 3.7 Kết luận viết sẵn

| Kết quả | Kết luận | Việc làm tiếp |
| --- | --- | --- |
| Đạt cả 5 tiêu chí | 28 ngày dày hơn mức cần | Đổi `drift_scheduled_retrain_days` sang mức được chọn |
| Trượt 1, 2, 3 hoặc 5 | Lịch thưa hơn làm sai số tăng rõ | Giữ 28 ngày; ghi bảng đánh đổi để người quản trị tự cân nhắc |
| Chỉ trượt 4 | Đổi cũng không bớt được bao nhiêu | Giữ 28 ngày |
| Q2: ít hơn mà không kém | Ba mức cho sai số như lịch 28 ngày với ít lần train hơn | Được viết trong khóa luận, kèm số |
| Q2: *chọn đúng lúc* là ngang hoặc kém | Cái lợi đến từ **số lần** train, không từ việc chọn đúng lúc | Ghi thẳng như vậy |

### 3.8 Dự đoán (ghi trước khi chạy) và giới hạn biết trước

**Dự đoán:**

1. I‑94 gần như không đổi ở mọi mức, kể cả không có lịch.
2. Glasgow ổn định và hồi phục là nơi quyết định: sai số tăng dần theo độ thưa, khoảng 1–2% ở 56 ngày và 3–5% ở 84 ngày.
3. COVID ít bị ảnh hưởng, vì ở đó ba mức tự gọi train lại.
4. Mức được chọn là 56 hoặc 84 ngày.
5. Với lịch thưa hơn, ba mức hơn lịch đều cùng số lần ở năm COVID.

**Giới hạn biết trước:**

- Hai đầu của dải (28 ngày và không có lịch) đã được nhìn ở E10 với GD1351_R và I‑94: không có lịch thì Glasgow ổn định tăng 12%, I‑94 07/2017 giảm 1%. Các mức ở giữa chưa ai chạy với đầu vào mới. Ngưỡng 2% và 5% được đặt sau khi biết hai đầu này.
- Mô phỏng coi mô hình mới được dùng ngay. Trên hệ thống thật, mô hình mới chờ người quản trị bấm Activate.
- Mỗi lượt mô phỏng dùng một loại mô hình suốt cả năm. Hệ thống thật train cả năm loại rồi chọn một.
- Hai trạm Glasgow cùng thành phố, cùng thời gian, nên 7 tình huống không độc lập hoàn toàn.

### 3.9 Thay đổi so với thiết kế

**26/12, sau bước dò và trước khi chấm: không đổi gì.** Luật ở 3.5 chọn **168 ngày**, và mức này nằm sát giới hạn: trung bình tăng 1,7% (giới hạn 2%), nơi tăng nhiều nhất 4,0% (giới hạn 5%). Vì vậy nó dễ trượt ở nhóm chấm. Đây là điểm yếu của luật "chọn mức thưa nhất còn qua", chưa lường trước khi viết. Nếu 168 ngày trượt thì kết luận chính thức vẫn là giữ 28 ngày như mục 3.7; các mức ở giữa chỉ được ghi vào bảng đánh đổi, không được đem ra thay.

### 3.10 Đợt 2: kiểm lại mức 56 ngày trên dữ liệu mới

*Viết 26/12, sau khi hai loại cây của đợt 1 chấm xong và **trước khi chạy đợt 2**.*

**Vì sao có đợt 2.** Với LightGBM và XGBoost, 168 ngày làm sai số tăng 2,7%, quá giới hạn 2%. RandomForest đang chấm; nó phải tăng dưới 0,5% thì 168 ngày mới đạt. Trượt thì kết luận của đợt 1 là giữ 28 ngày (mục 3.7), và không đổi.

Nhưng bảng của nhóm chấm còn cho thấy một điều: 56 ngày nằm gọn trong giới hạn, và bớt được hơn 40% số lần train. Điều này chỉ biết được **sau khi đã nhìn nhóm chấm**, nên nhóm chấm không còn là bằng chứng độc lập cho mức 56. Muốn dùng nó thì phải kiểm lại trên dữ liệu khác.

- **Chỉ kiểm một mức:** 56 ngày. Mức 84 ngày đã vượt 2% ở nhóm chấm.
- **Không có đợt 3.** Trượt thì giữ 28 ngày và dừng ở đây.
- Đợt 2 chạy trong lúc chờ RandomForest của đợt 1. Kết quả chỉ được dùng nếu 168 ngày trượt.

**Dữ liệu mới**, chưa thực nghiệm nào dùng để chọn lịch train hay chọn đầu vào cho mô hình:

| Tình huống | Khoảng | Ghi chú |
| --- | --- | --- |
| GD1351_R, GD0801, GD1501_A | 03/2022 → 09/2022 | 7 tháng nằm giữa hai giai đoạn đã dùng; cửa sổ học 24 tháng chứa thời phong tỏa |
| I‑94 | 10/2013 → 07/2014 | 10 tháng; trước đó chỉ có 12 tháng để học |
| I‑94 | 07/2015 → 06/2016 | Một năm, thiếu khoảng 1/5 số giờ. Nửa đầu 2016 từng dùng để chỉnh ngưỡng ba mức (E9) |

**Chạy:** ba loại cây trên 5 tình huống mới, bốn lượt lệch nhau như mục 3.2, gồm ba mức + 28 ngày, ba mức + 56 ngày, chỉ lịch 28 ngày, và lịch đều cùng số lần với 56 ngày. Trên nhóm chấm, chạy nốt những phần chưa từng chạy với 56 ngày: RandomForest, LSTM, GRU.

**Đạt khi có đủ năm tiêu chí của mục 3.6**, chặt hơn ở chỗ **cả hai nhóm đều phải qua**:

| # | Tiêu chí | Đạt khi |
| --- | --- | --- |
| 1 | Sai số gần như không đổi | Trung bình tăng ≤ 2% ở nhóm mới, và ở nhóm chấm |
| 2 | Không làm hại nơi nào | Không tình huống nào của hai nhóm tăng quá 5% |
| 3 | Không chậm hơn sau biến cố | 11 tuần sau phong tỏa: cả GD1351_R và GD0801 tăng ≤ 5% (dữ liệu mới không có biến cố nào) |
| 4 | Bớt được đáng kể | Số lần train lại giảm ≥ 1/3 ở mỗi nhóm |
| 5 | Đúng cả với LSTM, GRU | Trung bình 7 tình huống của nhóm chấm, mỗi mạng tăng ≤ 5% |

Đạt thì đổi `drift_scheduled_retrain_days` từ 28 sang 56.

**Dự đoán:** nhóm mới tăng 1–1,5%, giống nhóm chấm. Dễ trượt nhất là I‑94 07/2015 vì thiếu nhiều giờ.

### 3.11 Kiểm thêm hai vùng dữ liệu tự tạo

*Viết 26/12, sau khi đợt 2 đạt và **trước khi chạy** phép kiểm này.*

**Vì sao.** Việc kiểm hằng ngày của hệ thống lấy mốc là hôm nay. Vùng nào dữ liệu đã dừng từ trước thì bị bỏ qua: Glasgow, I‑94 và thuê xe đều dừng trong khoảng 2012–2023. Vì vậy trên hệ thống hiện nay, lịch mới chỉ tác động tới hai vùng dữ liệu tự tạo là TP.HCM và Hà Nội, mà E14 chưa chạy hai vùng này.

- **Chạy:** TP.HCM cả năm 2026, Hà Nội cả năm 2027 (dữ liệu Hà Nội bắt đầu từ 01/2026, cần 12 tháng để học). Ba loại cây, bốn lượt lệch nhau, ba mức + 28 ngày và ba mức + 56 ngày.
- **Không dùng để chọn:** kết luận của đợt 2 giữ nguyên. Nhưng nếu một trong hai vùng tăng quá 5% thì chưa đưa lịch mới lên hệ thống.
- **Dự đoán:** chênh dưới 1%, vì trong dữ liệu tự tạo các ngày độc lập với nhau ([E10](E10-dau-vao-nhom-cay.md), mục 4.7), nên mô hình mới không biết thêm điều gì.

## 4. Kết quả

### 4.1 Bước 1 — kiểm máy mô phỏng: đạt

Cả 20 ô so sánh (5 tình huống × 4 cách của E10) cho đúng số cũ: WAPE lệch dưới 0,001 điểm, số lần train lại trùng hết ([step1_check.csv](outputs/e14/step1_check.csv)). E14 tính PSI bằng cách nhanh hơn E9 và ra đúng số của E9 ở 1.000/1.000 lần thử.

### 4.2 Bước 2 — dò: luật chọn 168 ngày

Sai số thay đổi bao nhiêu phần trăm so với cách đang chạy, số dương là kém hơn (LightGBM và XGBoost, [step2_probe.csv](outputs/e14/step2_probe.csv)):

| Lịch dự phòng | Số lần train mỗi năm | GD1501_A COVID | GD1501_A hồi phục | GD1501_A ổn định | I‑94 07/2016 | Trung bình |
| --- | --- | --- | --- | --- | --- | --- |
| 28 ngày (mốc) | 15,1 | — | — | — | — | — |
| 42 ngày | 10,7 | −0,6 | +0,4 | 0 | +0,3 | **0** |
| 56 ngày | 8,7 | +0,4 | +0,8 | −0,2 | −0,2 | **+0,2** |
| 84 ngày | 7,0 | +0,1 | +1,4 | +0,2 | +0,2 | **+0,5** |
| 112 ngày | 6,0 | +1,5 | +2,8 | +0,2 | +0,4 | **+1,2** |
| 168 ngày | 4,9 | +2,7 | +4,0 | 0 | +0,3 | **+1,7** |
| Không có lịch | 2,5 | +6,1 | +10,4 | +0,5 | +1,6 | **+4,6** |

Mọi mức có lịch đều qua, nên luật chọn mức thưa nhất: **168 ngày**.

### 4.3 Bước 3 và 4 — chấm một lần: 168 ngày trượt

| # | Tiêu chí | Kết quả của 168 ngày |  |
| --- | --- | --- | --- |
| 1 | Trung bình 7 tình huống tăng ≤ 2% | Tăng 2,7% (khoảng tin cậy 95%: 2,4 đến 3,1) | **Không đạt** |
| 2 | Không nơi nào tăng quá 5% | Nhiều nhất 5,04% (GD0801 COVID) | **Không đạt** |
| 3 | 11 tuần sau phong tỏa: cả hai trạm tăng ≤ 5% | GD1351_R −0,4% · GD0801 +4,0% | Đạt |
| 4 | Số lần train lại giảm ≥ 1/3 | 101,2 → 36,2 lần, giảm 64% | Đạt |
| 5 | LSTM, GRU: mỗi mạng tăng ≤ 5% | LSTM +4,5% · GRU +1,1% | Đạt |

Theo mục 3.7, kết luận của đợt 1 là **giữ 28 ngày** ([step3_verdict.json](outputs/e14/step3_verdict.json)).

**Bảng đánh đổi** của cả bảy mức trên nhóm chấm (LightGBM và XGBoost, [step3_scores.csv](outputs/e14/step3_scores.csv)):

| Lịch dự phòng | Số lần train mỗi năm | GD1351_R COVID | GD1351_R hồi phục | GD1351_R ổn định | GD0801 COVID | GD0801 hồi phục | GD0801 ổn định | I‑94 07/2017 | Trung bình | Khoảng tin cậy 95% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 28 ngày (mốc) | 14,5 | — | — | — | — | — | — | — | — | — |
| 42 ngày | 10,8 | +1,7 | +0,9 | +0,6 | +0,7 | +1,0 | +0,7 | −0,1 | **+0,8** | 0,5 đến 1,1 |
| 56 ngày | 8,4 | +2,2 | +1,4 | +1,1 | +2,0 | +0,6 | +1,5 | +0,3 | **+1,3** | 1,0 đến 1,6 |
| 84 ngày | 6,5 | +3,6 | +2,2 | +1,9 | +2,9 | +2,4 | +1,9 | −0,4 | **+2,1** | 1,7 đến 2,5 |
| 112 ngày | 6,1 | +1,6 | +2,8 | +2,6 | +5,0 | +3,1 | +2,4 | +0,1 | **+2,5** | 2,1 đến 3,0 |
| 168 ngày | 5,2 | +1,6 | +3,5 | +3,4 | +4,8 | +2,9 | +3,1 | −0,1 | **+2,7** | 2,3 đến 3,2 |
| Không có lịch | 3,9 | +1,6 | +5,6 | +10,5 | +5,3 | +2,8 | +3,8 | −0,3 | **+4,2** | 3,6 đến 4,9 |

- Lịch càng thưa thì sai càng nhiều, nhưng tăng chậm. Ở mức 56 ngày, nơi tăng nhiều nhất là 2,2%.
- Từ 84 ngày trở đi, sai số trung bình vượt 2%. Số lần train cũng bớt chậm dần, vì ba mức vẫn tự gọi train lại.
- Nhóm dò cho kết quả đẹp hơn nhóm chấm (1,7% so với 2,7%). Ở trạm GD1501_A năm ổn định, lịch thưa hay dày gần như không khác; ở hai trạm của nhóm chấm thì có khác.

### 4.4 Đợt 2 — kiểm lại 56 ngày: đạt cả năm tiêu chí

Trung bình ba loại cây, trong ngoặc là khoảng tin cậy 95% ([step6_verdict.json](outputs/e14/step6_verdict.json)):

| # | Tiêu chí | Dữ liệu mới (5 tình huống) | Nhóm chấm (7 tình huống) |  |
| --- | --- | --- | --- | --- |
| 1 | Trung bình tăng ≤ 2% | +0,7% (0,5 đến 0,9) | +1,2% (0,9 đến 1,4) | Đạt |
| 2 | Không nơi nào tăng quá 5% | Nhiều nhất +1,3% (I‑94 10/2013) | Nhiều nhất +2,0% (GD0801 COVID) | Đạt |
| 3 | 11 tuần sau phong tỏa: cả hai trạm tăng ≤ 5% | Không có biến cố | GD1351_R −0,3% · GD0801 +2,6% | Đạt |
| 4 | Số lần train lại giảm ≥ 1/3 | 46,5 → 23,8 lần, giảm 49% | 101,2 → 58,8 lần, giảm 42% | Đạt |
| 5 | LSTM, GRU: mỗi mạng tăng ≤ 5% | Không chạy | LSTM +1,4% · GRU +0,6% | Đạt |

Từng tình huống mới ([step6_scores.csv](outputs/e14/step6_scores.csv)):

| Tình huống mới | WAPE lịch 28 ngày | WAPE lịch 56 ngày | Thay đổi (%) | Số lần train lại |
| --- | --- | --- | --- | --- |
| GD1351_R 03/2022 | 10,3% | 10,4% | +0,9 | 7,5 → 3,8 |
| GD0801 03/2022 | 19,6% | 19,8% | +0,9 | 7,8 → 4,0 |
| GD1501_A 03/2022 | 15,5% | 15,5% | 0 | 7,5 → 4,2 |
| I‑94 10/2013 | 9,2% | 9,3% | +1,3 | 10,8 → 5,2 |
| I‑94 07/2015 | 8,2% | 8,2% | +0,2 | 13,0 → 6,5 |

Dữ liệu mới chưa từng dùng để chọn lịch, và kết quả ở đó còn tốt hơn nhóm chấm. Theo luật viết sẵn ở mục 3.10: **đổi lịch dự phòng từ 28 sang 56 ngày**.

### 4.5 Ba mức có hơn một lịch cố định không? (câu hỏi Q2)

![Số lần train và sai số](figures/E14-1-danh-doi.png)

*Cách đọc hình:* mỗi chấm là một lịch. Càng xuống dưới thì sai càng ít, càng sang trái thì càng ít lần train lại. Hình trái, hai đường gần chồng lên nhau: tính cả năm, sai số do **số lần train** quyết định, không do cách chọn ngày. Hình phải, đường xanh nằm dưới hẳn: ngay sau biến cố, train đúng lúc mới quan trọng.

Thay đổi so với ba mức + lịch 28 ngày, trên nhóm chấm (LightGBM và XGBoost, hai loại có chạy đủ các cách):

| Cách quyết định | Số lần train mỗi năm | Sai số cả năm (%) | Riêng 11 tuần sau phong tỏa (%) |
| --- | --- | --- | --- |
| Ba mức + lịch 28 ngày (trước đây) | 14,5 | 0 | 0 |
| **Ba mức + lịch 56 ngày (mới)** | 8,4 | +1,3 | +1,1 |
| Lịch đều, cùng số lần với dòng trên | 8,4 | +1,3 | +4,3 |
| Chỉ lịch 28 ngày | 13,0 | +0,2 | +4,4 |
| Chỉ lịch 42 ngày | 8,5 | +1,1 | +6,9 |
| Chỉ lịch 56 ngày | 6,5 | +1,9 | +9,1 |

Chấm theo hai luật viết sẵn ở mục 3.6 (ba loại cây):

| Luật | Kết quả của ba mức + 56 ngày | |
| --- | --- | --- |
| *Ít hơn mà không kém* lịch cố định 28 ngày: số lần train giảm ≥ 1/3, sai số tăng ≤ 2% | Nhóm chấm: 91 → 59 lần (giảm 35%), sai số tăng 0,9%. Nhóm mới: giảm 49%, sai số tăng 0,6% | **Đúng** |
| *Chọn đúng lúc*: so với lịch đều cùng số lần, hai năm COVID thấp hơn ≥ 2% | +0,2% | **Ngang** |

**Viết được trong khóa luận:** với lịch dự phòng 56 ngày, cơ chế ba mức dùng ít lần train hơn lịch cố định 28 ngày từ một phần ba đến một nửa, sai số cả năm tăng dưới 1%. Bớt được là nhờ lịch thưa hơn. Vai trò của ba mức là giữ cho lịch thưa vẫn an toàn khi có biến cố.

**Không viết được:** "ba mức chọn đúng lúc nên sai ít hơn lịch cố định". Tính cả năm thì không đúng.

![Ngày train lại](figures/E14-2-ngay-train.png)

*Cách đọc hình:* mỗi chấm là một lần train lại. Năm có phong tỏa, ba mức gọi train dồn dập từ ngày 24/03/2020, còn lịch cố định vẫn đều đều. Năm ổn định gần như chỉ còn lịch gọi, nên nới lịch bớt được hơn một nửa.

### 4.6 Hiểu kết quả thế nào

**Mô hình cũ đi chậm.** Bảng dưới so một mô hình cũ với mô hình vừa train, trên cùng bốn tuần dữ liệu (sai thêm bao nhiêu phần trăm; LightGBM, XGBoost):

| Mô hình cũ hơn bao nhiêu tuần | 4 | 8 | 12 | 16 | 24 |
| --- | --- | --- | --- | --- | --- |
| Glasgow, năm phong tỏa | +6,2 | +9,9 | +11,9 | +15,0 | +18,0 |
| Glasgow, năm hồi phục | +3,2 | +5,9 | +6,8 | +7,7 | +7,8 |
| Glasgow, năm ổn định | +2,7 | +3,6 | +4,6 | +6,0 | +5,0 |
| I‑94 | −0,8 | −1,1 | −0,9 | −1,1 | −0,5 |

- Lúc ổn định, để mô hình cũ thêm vài tuần chỉ sai thêm vài phần trăm. Vì vậy train dày hơn 56 ngày không thêm được bao nhiêu.
- Năm phong tỏa, mô hình cũ đi nhanh gấp đôi. Vì vậy vẫn cần ba mức để gọi train sớm.
- **Vì sao tính cả năm ba mức không hơn lịch đều cùng số lần:** ba mức dồn nhiều lần train vào vài tuần đầu, nên phần còn lại của năm dùng mô hình cũ hơn. Với lịch 56 ngày, trung bình hai trạm, ba mức sai ít hơn 2,9% trong 11 tuần sau phong tỏa, nhưng sai nhiều hơn 1,0% ở bốn tháng kế tiếp và 2,6% ở năm tháng cuối.

**So với dự đoán** (mục 3.8 và 3.10):

- Đúng: I‑94 gần như không đổi; Glasgow ổn định và hồi phục tăng 1–2% ở 56 ngày.
- Sai: năm COVID cũng tăng sai số, bằng hoặc hơn các năm khác; 84 ngày chỉ tăng khoảng 2%, không phải 3–5%; ba mức không hơn lịch đều ở cả năm COVID, chỉ hơn trong 11 tuần đầu.
- Dữ liệu mới tăng ít hơn dự đoán (dưới 1%). Nơi lo nhất là I‑94 07/2015 lại gần như không đổi.

### 4.7 Kiểm thêm — hai vùng dữ liệu tự tạo: sai số không đổi

Trung bình ba loại cây ([step7_synthetic.csv](outputs/e14/step7_synthetic.csv), [step7_verdict.json](outputs/e14/step7_verdict.json)):

| Vùng | Sai số thay đổi (%) | Số lần train lại trong năm |
| --- | --- | --- |
| TP.HCM 2026 | −0,07 | 13 → 6,5 |
| Hà Nội 2027 | 0,00 | 13 → 6,5 |

Đúng như dự đoán ở mục 3.11 (khoảng tin cậy 95%: −0,3 đến 0,2). Ba mức không gọi train lại lần nào, vì dữ liệu tự tạo không có biến động thật. Ở hai vùng đang được kiểm hằng ngày trên hệ thống, lịch mới bớt một nửa số lần train mà không mất gì về độ chính xác.

## 5. Đề xuất

| # | Đề xuất | Trạng thái |
| --- | --- | --- |
| 1 | Đổi `drift_scheduled_retrain_days` từ 28 sang 56 | Làm trong cùng PR |
| 2 | Tách thời gian chờ Activate thành cài đặt riêng, giữ 28 ngày (`drift_pending_candidate_days`) | Làm trong cùng PR. Trước đây hai việc dùng chung một số: nới lịch mà không tách thì sau một biến cố, hệ thống sẽ ngừng gọi train lại tới 56 ngày nếu mô hình mới chưa được bật |
| 3 | Vùng ít biến động như I‑94 có thể dùng lịch thưa hơn nữa | Để sau. Mới thấy ở một nơi, và cần cách nhận ra vùng nào như vậy |

**Lợi ích thực tế:** mỗi vùng bớt khoảng 6 lượt train một năm (14,5 → 8,4), tức là bớt 6 lần dùng Kaggle và 6 lần người quản trị phải xem rồi bấm Activate.

## 6. Giới hạn

- Chỉ có **một** biến cố thật (phong tỏa 2020) ở hai trạm cùng thành phố. Phần "ngay sau biến cố" dựa trên đó.
- Mức 56 ngày được chú ý sau khi nhìn nhóm chấm, nên số của nhóm chấm có thể hơi đẹp. Bằng chứng độc lập là 5 tình huống mới.
- Ba trạm Glasgow của nhóm mới vẫn là các trạm cũ, chỉ khác thời gian.
- LSTM, GRU chỉ chạy một lượt, một seed, và không chạy trên nhóm mới.
- Mô phỏng coi mô hình mới được dùng ngay. Trên hệ thống thật, bấm Activate trễ bao nhiêu thì mô hình đang dùng cũ thêm bấy nhiêu.
- Trên hệ thống hiện nay, lịch này chỉ tác động tới TP.HCM và Hà Nội (mục 3.11). Kết quả trên dữ liệu thật đến từ phát lại, không đo trên hệ thống đang chạy.
- Chưa thử với thuê xe Washington, vì dữ liệu quá ngắn.

## 7. Chạy lại

Từ thư mục gốc của repo, `python experiments/scripts/` rồi:

1. `e14_step1_check.py` → `e14_step2_probe.py` (9 phút)
2. `e14_step3_score.py run LightGBM`, `run XGBoost`, `run RandomForest` (7, 13 và 98 phút) → `e14_step4_networks.py` (84 phút) → `e14_step3_score.py verdict`
3. `e14_step6_confirm.py trees` với từng loại cây (4, 6 và 69 phút), `networks` (12 phút), rồi `verdict`
4. `e14_step7_synthetic.py` (16 phút)
5. `e14_tables.py` in các bảng từ mục 4.2 đến 4.6; `e14_figure.py` vẽ hai hình

Thời gian đo trên máy 8 luồng (i5‑10210U), có lúc nhiều bước chạy cùng nhau. Python 3.11, LightGBM 4.6.0, XGBoost 3.2.0, scikit-learn 1.9.0; seed 42.
