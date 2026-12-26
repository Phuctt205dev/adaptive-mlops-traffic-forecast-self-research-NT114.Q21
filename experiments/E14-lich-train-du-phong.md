# E14 — Lịch train lại dự phòng nên cách nhau bao lâu?

> **Cập nhật:** 26/12/2026 · **Trạng thái:** thiết kế (mục 1–3) viết xong **trước khi chạy**; chưa có kết quả.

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
