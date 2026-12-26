# E9 — Tái huấn luyện theo ba mức có tốt hơn cách đang chạy không?

> **Cập nhật:** 24/12/2026 · **Trạng thái:** thiết kế (mục 1–3) đã được người dùng duyệt 24/12, **trước khi chạy** (commit `0a7667c`); bốn con số được người dùng duyệt trước khi chấm (`4872df8`); đã chạy, đã kiểm; đã lên hệ thống 24/12 (PR #56).
> **Kết luận ngắn:** Cơ chế ba mức (Bình thường → Cảnh báo → Retrain) dùng đủ ba tiêu chí của đề cương và cho sai số **ngang** cách đang chạy, đạt 3/4 tiêu chí đặt ra. Nó trượt tiêu chí bắt kịp khi số xe giảm 30%: 14/17 model, cần 16. Cải thiện lớn nhất lại đến từ chỗ khác: hệ thống đang bỏ 15% dữ liệu mới nhất khi huấn luyện bản cuối. Cho học hết thì sai số giảm ở cả 5 tình huống, năm COVID giảm 19,5% MAE.
> **Kiểm lại 24/12 với đầu vào mới của nhóm cây ([E10](E10-dau-vao-nhom-cay.md), mục 4.6):** ba mức vẫn ngang cách cũ và bốn ngưỡng giữ nguyên. Sai số trong bảng dưới đây là của đầu vào cũ.

Mục 1–3 được chốt **trước khi chạy**. Sau khi chạy, nếu phải đổi điều gì ở đây thì ghi thêm ở mục 3.9, không sửa âm thầm.

## 1. Vì sao cần thực nghiệm này

Đề cương hứa cơ chế "chỉ huấn luyện lại khi **mức độ**, **thời gian kéo dài** của drift và **mức suy giảm độ chính xác** đạt ngưỡng nhất định". Phần demo hứa: khi thay đổi mới xảy ra, hệ thống **chỉ cảnh báo**; đến khi thay đổi đủ lớn hoặc kéo dài đủ lâu mới huấn luyện lại.

Hệ thống hiện mới xét **một** trong ba tiêu chí: mức độ. Nó retrain khi PSI số xe > 1,0, hoặc khi dữ liệu của model đã cũ 28 ngày. Chưa có bước chỉ cảnh báo.

**Từ ngữ dùng trong file này**

| Từ | Nghĩa |
| --- | --- |
| *Lần kiểm* | Mỗi ngày lúc 00:00, hệ thống so số xe 7 ngày gần nhất với 30 ngày trước mốc train |
| *Mốc train* | Ngày kết thúc dữ liệu mà model đã học (`train_end`) |
| *PSI* | Số đo mức khác nhau giữa hai khoảng thời gian; càng lớn càng khác |
| *MAE* | Trung bình mỗi giờ đoán lệch bao nhiêu xe |
| *WAPE* | Tổng số xe đoán lệch chia tổng số xe thật, tính bằng % |
| *Báo nhầm* | Ra lệnh retrain khi không cần |
| *M0* | Model ban đầu của một tình huống |

### Bốn câu hỏi

| | Câu hỏi | Trả lời ở bước |
| --- | --- | --- |
| Q1 | Với cấu hình đang chạy (tối thiểu 126 giờ dữ liệu mỗi cửa sổ), kết quả của [E3](E3-drift-retrain.md) còn đúng không? | 1 |
| Q2 | Sau khi chọn được model, nên huấn luyện bản cuối trên 85% hay 100% cửa sổ dữ liệu? | 2 |
| Q3 | Thêm "kéo dài" và "sai số tăng" có bắt được thêm lần cần retrain không, và báo nhầm tăng bao nhiêu? | 3 |
| Q4 | So với không cập nhật, theo lịch, cập nhật ngay và cách đang chạy, ba mức tốt hay kém hơn? | 4 |

## 2. Dữ liệu

| Dataset | Loại | Khoảng thời gian | Dùng cho |
| --- | --- | --- | --- |
| I‑94 Minneapolis | thật; thật + mô phỏng drift | 10/2012–09/2018 | Dò và chấm, tách nhau theo thời gian tại 01/07/2017 |
| Glasgow GD1501_A | thật + mô phỏng drift | 10/2019–09/2023 | **Chỉ dò** |
| Glasgow GD0801 | thật + mô phỏng drift | 10/2019–09/2023 | **Chỉ chấm** |
| Glasgow GD1351_R | thật (có phong tỏa COVID 23/03/2020) | 10/2019–09/2023 | **Chỉ chấm** |

"Mô phỏng drift" là lấy số xe thật rồi nhân với một hệ số từ một ngày biết trước. Vì biết chắc ngày thay đổi nên đo được hệ thống phản ứng nhanh hay chậm.

## 3. Cách làm

### 3.1 Cơ chế ba mức

| Mức | Khi nào | Hệ thống làm gì |
| --- | --- | --- |
| **Bình thường** | PSI ≤ ngưỡng cảnh báo | Không làm gì |
| **Cảnh báo** | Ngưỡng cảnh báo < PSI ≤ ngưỡng rất lớn | Ghi lại và hiện lên, chưa retrain |
| **Retrain** | Một trong ba: (1) PSI > ngưỡng **rất lớn**; (2) đang cảnh báo và đã **kéo dài N lần kiểm**; (3) đang cảnh báo và **sai số tăng quá X%** | Tạo model ứng viên |

Lịch 28 ngày vẫn giữ làm lớp dự phòng. Khoảng nghỉ 72 giờ giữa hai lần retrain cũng giữ nguyên.

**Hai tiêu chí mới được đo như sau:**

- **Kéo dài:** đếm các lần kiểm liên tiếp có PSI trên ngưỡng cảnh báo, của cùng một model. Lần kiểm bị bỏ qua vì thiếu giờ thì không tính và cũng không làm mất số đã đếm. N tối đa là 10, vì hệ thống chỉ giữ 10 lần kiểm gần nhất của mỗi vùng.
- **Sai số tăng:** so MAE của 7 ngày gần nhất với MAE của **7 ngày đầu tiên sau mốc train**, cùng một model. Chọn mốc cố định vì nếu so với tuần liền trước thì chỉ một tuần sau khi thay đổi, cả hai tuần đều đã xấu và mức tăng biến mất. Mỗi tuần phải có ít nhất 80% số giờ (đúng luật `quality_decision` của hệ thống); thiếu thì tiêu chí này im lặng. Vì vậy nó chỉ dùng được từ ngày thứ 14 sau mốc train.

### 3.2 Bốn con số phải dò

| Con số | Các giá trị thử | Vì sao thử khoảng này |
| --- | --- | --- |
| Ngưỡng cảnh báo (PSI) | 0,2 · 0,3 · 0,5 · 0,7 · 1,0 | 0,2 là ngưỡng PSI hệ thống đang dùng cho thời tiết; 1,0 là ngưỡng retrain hiện tại |
| Ngưỡng rất lớn (PSI) | 1,0 · 1,5 · 2,0 | 1,0 là hiện tại. Mức cao hơn để thay đổi nhẹ không bị retrain ngay |
| N (lần kiểm) | 3 · 5 · 7 · 10 | Tối đa 10 (mục 3.1) |
| X (% MAE tăng) | 15 · 30 · 50 · 100 | 15% là ngưỡng hệ thống đang dùng ở `quality_decision` |

Ngưỡng cảnh báo phải thấp hơn ngưỡng rất lớn, nên có 14 cặp ngưỡng PSI, tổng cộng 14 × 4 × 4 = **224 bộ**.

### 3.3 Hai nhóm tình huống

Bốn con số **chỉ được chọn trên nhóm dò**. Nhóm chấm chạy **một lần**, sau khi bốn con số đã chốt. Lý do: E3 dò và chấm trên cùng dữ liệu nên số có thể đẹp hơn thực tế.

| | Nhóm dò | Nhóm chấm |
| --- | --- | --- |
| **Tình huống thật** | I‑94, M0 đến 07/2016, chạy tới 06/2017 | I‑94, M0 đến 07/2017, chạy một năm |
| | I‑94, M0 đến 01/2017, chạy tới 06/2017 | Glasgow GD1351_R năm COVID, M0 đến 03/2020, chạy một năm |
| | | Glasgow GD1351_R ổn định, M0 đến 10/2022, chạy một năm |
| **Mô phỏng drift** | I‑94: 33 model, mốc train 15/01/2016 → 07/04/2017, cách nhau 14 ngày | Glasgow GD0801: 17 model, mốc train 01/11/2022 → 13/06/2023, cách nhau 14 ngày |
| | Glasgow GD1501_A: 17 model, cùng các mốc train với GD0801 | |

Trong lúc dò, mọi dữ liệu I‑94 từ 01/07/2017 trở đi không được dùng, vì đó là khoảng của nhóm chấm. Tình huống I‑94 01/2017 trong E3 chạy đủ một năm; con số cả năm của nó chỉ tính ở bước 4 để đủ bảng 5 tình huống.

### 3.4 Các kiểu thay đổi mô phỏng

Thay đổi bắt đầu 14 ngày sau mốc train. Mỗi model được kiểm mỗi ngày, từ ngày 7 đến ngày 84. Như E7, model được giữ nguyên trong suốt các lần kiểm này, để biết từng luật báo khi nào.

| Kiểu | Số xe | Hệ thống nên làm |
| --- | --- | --- |
| Bình thường | Giữ nguyên | Không retrain |
| Đổi nhẹ | Tăng 10%, giảm 10% | Không retrain (cảnh báo thì được) |
| Đổi ngắn | Giảm 30% trong 3 ngày rồi trở lại | Không retrain (cảnh báo thì được) |
| Đổi vừa | Giảm 20% | Cảnh báo, rồi retrain nếu kéo dài |
| Đổi mạnh | Giảm 30%, giảm 50% | Retrain nhanh |
| Đổi dần | Giảm dần tới 30% trong 8 tuần | Retrain khi đã đủ lớn |

*Đổi ngắn* là kiểu mới so với E7. Nó kiểm đúng lý do tồn tại của tiêu chí "kéo dài": sự kiện vài ngày rồi hết thì không cần model mới.

**Kiểm "giảm 20% có đáng retrain không" trước khi dò.** Dùng đáp án của E3: retrain là đáng nếu MAE 28 ngày sau đó giảm ≥ 15% so với giữ model cũ. Tính trên nhóm dò, tại ngày thứ 14 sau thay đổi. Nếu dưới một nửa số model đáng retrain thì mức giảm 20% chỉ được ghi lại, không dùng để chọn ngưỡng.

### 3.5 Năm cách đem so (bước 4)

| Cách | Retrain khi | Đề cương gọi là |
| --- | --- | --- |
| Không cập nhật | Không bao giờ | Không cập nhật mô hình |
| Theo lịch | Mỗi 28 ngày | Cập nhật theo lịch cố định |
| Cập nhật ngay | PSI vượt ngưỡng cảnh báo, không chờ, không có lịch | Cập nhật ngay khi phát hiện thay đổi |
| Đang chạy | PSI > 1,0 hoặc đủ 28 ngày | — (mốc so sánh) |
| **Ba mức** | Bảng 3.1 + lịch 28 ngày | Cách thích nghi đề xuất |

**Một mốc đối chứng thêm:** *lịch cùng số lần*, tức retrain đều đặn với **đúng số lần** mà ba mức đã dùng. E3 cho thấy cứ retrain nhiều hơn là sai số giảm, kể cả khi không có drift. Nếu ba mức chỉ bằng mốc này thì phần lợi đến từ số lần retrain, không phải từ việc chọn đúng lúc.

Mỗi cách được mô phỏng từng ngày: kiểm → retrain nếu đủ điều kiện → dùng model mới cho những ngày sau. Model là LightGBM của hệ thống, cửa sổ 24 tháng, seed 42.

### 3.6 Chỉ số

| Chỉ số | Cách tính |
| --- | --- |
| Báo nhầm | Số lần kiểm ra lệnh Retrain ÷ số lần kiểm được, tính từ ngày thay đổi. Mức Cảnh báo **không** tính là báo nhầm, chỉ ghi riêng |
| Bắt kịp | % số model được lệnh Retrain trong 7 ngày kể từ ngày thay đổi (giảm 20%: 14 ngày; đổi dần: 63 ngày) |
| Độ trễ | Số ngày từ lúc thay đổi đến lệnh Retrain đầu tiên (trung vị) |
| Sai số cả năm | WAPE và MAE của mọi giờ trong khoảng mô phỏng |
| Chi phí | Số lần retrain và tổng giây huấn luyện (tài nguyên đã dùng, theo đề cương) |

Retrain do lịch 28 ngày không tính vào báo nhầm và bắt kịp, vì nó không nói gì về khả năng phát hiện.

### 3.7 Luật chọn bốn con số (chỉ trên nhóm dò)

1. **Loại** bộ báo nhầm quá mức. Bộ được giữ phải đạt cả hai điều kiện, trên từng dataset:
   - bình thường: ≤ 5%;
   - tăng 10%, giảm 10% và đổi ngắn: ≤ 10%; chỗ nào cách đang chạy đã vượt 10% thì không được cao hơn cách đang chạy.
2. Trong các bộ còn lại, **chọn bộ bắt kịp nhiều nhất**: trung bình của giảm 20%, 30%, 50% trên hai dataset.
3. **Hòa** (chênh dưới 1 điểm %) thì chọn bộ **retrain ít hơn** trên hai tình huống thật của nhóm dò. Vẫn hòa thì chọn bộ báo nhầm ít hơn.
4. **Không bộ nào qua điều kiện 1:** giữ ngưỡng rất lớn 1,0 như hiện tại và chọn bộ báo nhầm thấp nhất.

Ngoại lệ ở điều kiện 1 là cần thiết. Theo [E7](E7-drift-k2-1.3-1.4.md), khi I‑94 giảm 10%, cách đang chạy đã báo 20,7%. Thử nhanh trên số đã lưu của I‑94 trước khi viết thiết kế này (51 model, có cả năm 2017), 11 bộ có tiêu chí "kéo dài" đều báo từ 19% trở lên, vì mức giảm 10% đó cũng kéo dài.

Để biết từng tiêu chí đóng góp bao nhiêu, chạy theo thứ tự: chỉ mức độ → thêm "kéo dài" (**3a**) → thêm "sai số tăng" (**3b**).

### 3.8 Tiêu chí thành công (trên nhóm chấm)

| # | Tiêu chí | Đạt khi |
| --- | --- | --- |
| 1 | Báo nhầm lúc bình thường | ≤ 5% |
| 2 | Báo nhầm khi đổi ±10% | ≤ 10%; chỗ cách đang chạy đã vượt 10% thì không cao hơn nó |
| 3 | Bắt kịp giảm 30% và giảm 50% trong 7 ngày | ≥ 90% số model (GD0801: ít nhất 16/17). Cách đang chạy: 15/17 với giảm 30% (E7) |
| 4 | WAPE cả năm | Ở cả 3 tình huống thật: không cao hơn cách đang chạy quá 0,1 điểm % |

Số lần retrain chỉ ghi lại, không dùng để chấm đạt hay trượt.

**Kết luận viết sẵn cho từng kết quả:**

| Kết quả | Kết luận | Việc làm tiếp |
| --- | --- | --- |
| Đạt cả 4 | Ba mức tốt hơn cách đang chạy | Đưa lên hệ thống với bốn con số đã chọn |
| Trượt tiêu chí 1 hoặc 2 | Ba mức retrain thừa | Đưa lên với bộ ngưỡng thận trọng (luật 3.7 điểm 4), ghi rõ số đo |
| Trượt tiêu chí 3 | Thêm hai tiêu chí vẫn không bắt được ca mùa vắng | Vẫn đưa lên nếu 1, 2, 4 đạt, vì đề cương cần đủ ba tiêu chí; ghi là hạn chế |
| Trượt tiêu chí 4 | Ba mức làm dự báo kém đi | Chỉ thêm mức Cảnh báo để hiển thị, luật retrain giữ như cũ |
| Ba mức chỉ bằng "lịch cùng số lần" | Lợi ích đến từ số lần retrain | Ghi thẳng trong kết luận |

### 3.9 Các bước chạy

| Bước | Việc | Người dùng |
| --- | --- | --- |
| 1 | **Mốc ở 126 giờ.** Chạy lại E3, cập nhật bảng và hình. Đối chiếu 10 ngày kiểm với đúng hàm `_check_region` của hệ thống: PSI phải khớp 6 chữ số | Xem |
| 2 | **85% hay 100%.** Hệ thống hiện chỉ huấn luyện bản cuối trên 85% đầu cửa sổ, bỏ khoảng 3,6 tháng mới nhất. Ở mỗi thứ Hai của 5 tình huống E3, huấn luyện cả hai kiểu rồi so MAE 28 ngày sau. **Chọn 100%** nếu MAE trung bình thấp hơn ở ≥ 4/5 tình huống và không tình huống nào tệ hơn quá 2%. Các bước sau dùng kiểu được chọn | Xem |
| 3 | **Dò ngưỡng.** Kiểm "giảm 20% có đáng retrain không", rồi 3a, 3b trên nhóm dò | **Duyệt bốn con số** |
| 4 | **Chấm một lần** trên nhóm chấm, so 5 cách và mốc đối chứng, vẽ sai số theo thời gian | Xem |
| 5 | Viết mục 4–6, hình; gửi kết quả cho phần viết khóa luận | **Xác nhận** |

**Dự đoán trước khi chạy:**

1. 126 giờ gần như không đổi kết quả E3 so với 151 giờ (chênh ≤ 0,5 điểm % WAPE).
2. 100% tốt hơn 85%, rõ nhất ở năm COVID.
3. "Sai số tăng" bắt được ca mùa vắng tốt hơn "kéo dài", vì model đoán sai ngay cả khi PSI còn thấp.
4. Ở nơi ổn định, ba mức gần bằng cách đang chạy; khác biệt chủ yếu ở năm COVID.

**Thay đổi so với thiết kế này** (ghi trước khi chạy bước 4):

- Bước 4 thêm một dòng tham khảo "hệ thống trước khi cải tiến": luật đang chạy và model cuối học 85%. Dòng này cho biết hai cải tiến cộng lại được bao nhiêu; không dùng để chấm đạt hay trượt.
- Ngưỡng cảnh báo được chọn là 1,0, nên "cập nhật ngay" ở bước 4 trùng với chính sách "B > 1,0" của E3.
- **Bước 6 (thêm ngày 24/12, ghi trước khi chạy): học 85% hay 100% với LSTM, GRU.** Tám thời điểm retrain cố định, trải trên 4 tình huống. Mỗi thời điểm huấn luyện hai bản với cấu hình mặc định của hệ thống (chuỗi 72 giờ, 3 epoch, batch 32), rồi so MAE 28 ngày sau. **Áp dụng 100% cho một loại model** nếu bản 100% tốt hơn ở ≥ 6/8 thời điểm và MAE trung bình không tệ hơn; không đạt thì loại đó giữ 85%.

- **Bước 7 (thêm ngày 24/12, sau khi viết mã cho hệ thống):** chạy hàm `_check_region` thật từng ngày trên 6 tình huống và so mức, lý do, số ngày liên tiếp, mức tăng sai số với luật ba mức của thực nghiệm. Phải khớp mọi ngày.

### 3.10 Giới hạn biết trước

- Mô phỏng dùng LightGBM như E3. LSTM, GRU dùng số xe các giờ trước nên có thể phản ứng khác.
- Mô phỏng coi model mới được dùng ngay. Trên hệ thống thật, model mới chờ người quản trị kích hoạt.
- Ba cảm biến Glasgow ở cùng thành phố và cùng thời gian, nên nhóm dò và nhóm chấm không độc lập hoàn toàn.
- Số của GD0801 với cách đang chạy đã được xem ở E7.
- Bước 1 và 2 chạy trên cả 5 tình huống, gồm 3 tình huống của nhóm chấm. Hai bước này không chọn ngưỡng nào của ba mức.
- Drift mô phỏng chỉ là nhân số xe với một hệ số, đơn giản hơn thay đổi thật.

## 4. Kết quả

### 4.1 Bước 1 — mốc ở 126 giờ

**Đối chiếu với hệ thống:** 10/10 ngày kiểm khớp hàm `_check_region` thật, PSI trùng đủ 6 chữ số. Trong đó có 2 ngày thiếu giờ, cả hai bên đều bỏ qua ([step1_check_system.csv](outputs/e9/step1_check_system.csv)).

**Chạy lại E3:** kết luận của E3 không đổi (bảng đầy đủ ở [E3 mục 4.6](E3-drift-retrain.md)). Cách đang chạy (lịch 28 ngày + PSI > 1,0):

| Tình huống | WAPE ở 151 giờ (số lần retrain) | WAPE ở 126 giờ (số lần retrain) |
| --- | --- | --- |
| Glasgow COVID | 26,5% (17) | 26,3% (19) |
| Glasgow ổn định | 17,1% (13) | 17,6% (14) |
| I‑94 07/2016 | 8,8% (13) | 8,8% (13) |
| I‑94 01/2017 | 8,0% (13) | 8,0% (13) |
| I‑94 07/2017 | 8,4% (13) | 8,4% (13) |

Glasgow ổn định kém đi 0,5 điểm vì một lần retrain thừa: tuần nghỉ Tết 2023 khác tuần thường nên PSI lên 1,53. Dự đoán 1 (chênh ≤ 0,5 điểm) đúng, nhưng sát mép.

### 4.2 Bước 2 — học 85% hay 100%?

![Học 100% so với 85%](figures/E9-2-final-fit.png)

So trên 237 thời điểm retrain. Mỗi thời điểm huấn luyện hai bản, rồi đo MAE của 28 ngày sau đó.

| Tình huống | MAE khi học 85% (đang chạy) | MAE khi học 100% | Thay đổi | Số lần "đáng retrain": 85% → 100% |
| --- | --- | --- | --- | --- |
| Glasgow COVID | 75,4 | 60,7 | **−19,5%** | 9 → 34 trên 48 |
| Glasgow ổn định | 45,9 | 43,3 | −5,7% | 13 → 9 trên 47 |
| I‑94 07/2016 | 290,8 | 275,4 | −5,3% | 3 → 5 trên 47 |
| I‑94 01/2017 | 281,8 | 264,0 | −6,3% | 0 → 0 trên 48 |
| I‑94 07/2017 | 299,7 | 281,1 | −6,2% | 0 → 0 trên 47 |

- **Chọn 100%**, theo luật đã chốt: tốt hơn ở 5/5 tình huống (cần ≥ 4), không tình huống nào tệ hơn. Dự đoán 2 đúng.
- **Lợi ích retrain ghi trong E3 cao hơn hệ thống thật.** E3 huấn luyện trên 100%, còn hệ thống chỉ học 85%. Trong năm COVID, số thời điểm đáng retrain chỉ còn 9/48 thay vì 34/48: model mới bỏ đúng phần dữ liệu sau khi giao thông thay đổi.
- "Đáng retrain" so model mới với model cũ **cùng kiểu huấn luyện**, nên cột cuối có thể giảm khi học 100% (Glasgow ổn định) dù sai số vẫn thấp hơn: model cũ cũng đã tốt lên.
- Các bước 3, 4 huấn luyện trên 100% cửa sổ.

### 4.3 Bước 3 — dò bốn con số (nhóm dò)

**Giảm 20% có đáng retrain không?** Phần lớn là không: chỉ 12/50 model (24%) được lợi từ 15% trở lên, gồm I‑94 11/33 và Glasgow GD1501_A 1/17. Theo luật 3.4, mức giảm 20% **không** dùng để chọn ngưỡng, chỉ ghi lại.

**Kết quả dò:**

![Dò ngưỡng](figures/E9-3-tuning.png)

Mỗi chấm là một bộ bốn con số. Góc trên bên trái là tốt nhất. Trong 224 bộ có 61 bộ qua giới hạn báo nhầm, 5 bộ hòa nhau ở mức bắt kịp cao nhất. Cả 5 bộ retrain bằng nhau (19 lần trên hai tình huống thật), nên luật chọn bộ báo nhầm ít nhất:

| Con số | Được chọn | Nghĩa là |
| --- | --- | --- |
| Ngưỡng cảnh báo | **PSI 1,0** | Bằng ngưỡng Drift đang dùng |
| Ngưỡng rất lớn | **PSI 1,5** | Vượt mức này thì retrain ngay |
| N | **3 lần kiểm** | Đang cảnh báo mà kéo dài 3 lần kiểm thì retrain |
| X | **50%** | Đang cảnh báo mà MAE tăng quá 50% thì retrain |

**Mỗi tiêu chí đóng góp gì** (bộ tốt nhất của từng nhóm):

| Cách quyết định | Bộ tốt nhất (cảnh báo / rất lớn / N / X) | Bắt kịp giảm 30%, 50% | Báo nhầm trung bình |
| --- | --- | --- | --- |
| Đang chạy | 1,0 / 1,0 / – / – | 93,2% | 5,9% |
| Chỉ mức độ | 1,0 / 1,0 / – / – | 93,2% | 5,9% |
| Mức độ + kéo dài (3a) | 0,7 / 1,0 / 7 / – | 93,2% | 5,9% |
| Mức độ + sai số tăng | 1,0 / 1,5 / – / 50% | 91,7% | 3,5% |
| **Cả ba (3b)** | **1,0 / 1,5 / 3 / 50%** | **93,2%** | **5,1%** |

**So với cách đang chạy, theo từng dataset:**

| | GD1501_A: đang chạy → ba mức | I‑94: đang chạy → ba mức |
| --- | --- | --- |
| Báo nhầm, bình thường | 1,3% → 0,6% | 2,2% → 2,2% |
| Báo nhầm, giảm 10% | 17,6% → **13,1%** | 21,8% → 21,5% |
| Báo nhầm, tăng 10% | 0,3% → 0,1% | 0,5% → 0,3% |
| Báo nhầm, đổi ngắn | 1,3% → 0,7% | 2,1% → 2,1% |
| Bắt kịp, giảm 30% | 100% → 100% | 84,8% → 84,8% |
| Bắt kịp, giảm 50% | 100% → 100% | 87,9% → 87,9% |
| Độ trễ, giảm 50% | 5 → 7 ngày | 6 → 6 ngày |
| Bắt kịp, đổi dần (63 ngày) | 100% → 100% | 100% → 97,0% |

**Đọc thế nào:**

- **Hai tiêu chí mới không bắt thêm được lần nào, mà giúp bớt báo nhầm.** Chúng cho phép nâng mức "retrain ngay" từ 1,0 lên 1,5; thay đổi ở khoảng giữa phải kéo dài hoặc làm model đoán sai rõ rệt mới được retrain. Phần giảm chủ yếu ở Glasgow; I‑94 gần như không đổi.
- **Đổi lại:** Glasgow giảm 50% bị báo chậm hơn 2 ngày (vẫn trong hạn 7 ngày); I‑94 sót 1 model khi đổi dần.
- **Hạ ngưỡng cảnh báo không giúp gì.** Không bộ nào trong 224 bộ vượt 93,2%. Với ngưỡng cảnh báo 0,2–0,3, mọi bộ đều bị loại vì báo nhầm.
- **I‑94 không lên quá 84,8% vì thiếu dữ liệu:** 5/33 model bị sót khi giảm 30%, trong đó 4 model đầu năm 2016 không có tuần nào đủ 126 giờ.
- **Mức Cảnh báo ít khi hiện ra trước khi thay đổi mạnh.** Khi giảm 30%, PSI nhảy qua luôn 1,5 nên chỉ 12% model Glasgow và 0% model I‑94 có bước cảnh báo trước. Bước này thấy rõ khi giảm dần (Glasgow 88%) hoặc giảm 10% (Glasgow 82%). Phần demo nên dùng tình huống giảm dần.

**Dự đoán trước khi chấm (viết trước bước 4):** tiêu chí thành công số 3 nhiều khả năng **trượt** ở GD0801 khi giảm 30%. E7 đã cho thấy 2/17 model ở đó có PSI cao nhất chỉ 0,35 và 0,40, dưới ngưỡng cảnh báo 1,0, nên ba mức cũng không thấy. Không sửa ngưỡng theo điều này, vì GD0801 thuộc nhóm chấm. Dự đoán 3 ở mục 3.9 ("sai số tăng" bắt được ca mùa vắng) vì vậy nhiều khả năng sai: tiêu chí này chỉ được xét khi đã ở mức Cảnh báo.

### 4.4 Bước 4 — chấm một lần trên nhóm chấm

**Bảng đạt/trượt** (tiêu chí chốt ở mục 3.8):

| # | Tiêu chí | Ba mức | Cách đang chạy | Kết quả |
| --- | --- | --- | --- | --- |
| 1 | Báo nhầm lúc bình thường ≤ 5% | 0% | 0% | ✅ |
| 2 | Báo nhầm khi tăng 10% / giảm 10%: ≤ 10% | 0,1% / 1,0% | 0,1% / 1,1% | ✅ |
| 3 | Bắt kịp giảm 30% trong 7 ngày ≥ 90% | **82% (14/17)** | 88% (15/17) | ❌ |
| 3 | Bắt kịp giảm 50% trong 7 ngày ≥ 90% | 100% | 100% | ✅ |
| 4 | WAPE cả năm không cao hơn quá 0,1 điểm | −0,01 / 0,00 / 0,00 điểm | mốc | ✅ |

**Ba mức trượt tiêu chí 3, và kém cách đang chạy 1 model.** Trong 3 model bị sót khi giảm 30%:

- 2 model rơi vào mùa vắng: PSI cao nhất trong 7 ngày đầu chỉ 0,35 và 0,40. Cách đang chạy cũng sót hai model này.
- 1 model (mốc train 10/01/2023) là cái giá của ba mức: ngày thứ 7 PSI đạt 1,37. Cách đang chạy retrain ngay; ba mức vào Cảnh báo, chờ đủ 3 lần kiểm và retrain ở ngày thứ 9.

**Sai số cả năm, WAPE (số lần retrain):**

| Cách xử lý | Glasgow COVID | Glasgow ổn định | I‑94 07/2016 | I‑94 01/2017 | I‑94 07/2017 |
| --- | --- | --- | --- | --- | --- |
| Không cập nhật | 34,4% (0) | 18,9% (0) | 9,3% (0) | 8,3% (0) | 8,6% (0) |
| Theo lịch 28 ngày | 27,2% (13) | 17,2% (13) | 8,9% (13) | 8,0% (13) | 8,4% (13) |
| Cập nhật ngay | 27,1% (14) | 18,9% (0) | 9,3% (0) | 8,3% (0) | 8,6% (0) |
| Đang chạy (lịch + PSI > 1,0) | 26,3% (19) | 17,6% (14) | 8,8% (13) | 8,0% (13) | 8,4% (13) |
| **Ba mức** | **26,3% (18)** | **17,6% (14)** | **8,8% (13)** | **8,0% (13)** | **8,4% (13)** |
| *Đối chứng: lịch cùng số lần* | *26,2% (18)* | *17,1% (14)* | *8,8% (13)* | *8,0% (13)* | *8,3% (13)* |
| *Trước cải tiến (luật đang chạy, học 85%)* | *34,0% (19)* | *18,4% (14)* | *9,3% (13)* | *8,5% (13)* | *8,9% (13)* |

I‑94 07/2016 và 01/2017 thuộc nhóm dò, để đủ bảng 5 tình huống. Các hàng trừ hàng cuối đều học 100% cửa sổ.

![Sai số theo thời gian](figures/E9-4-error-over-time.png)

**Đọc thế nào:**

- **Ba mức ngang cách đang chạy** về sai số ở cả 5 tình huống; năm COVID ít hơn 1 lần retrain.
- **Xét cả năm, ba mức không hơn lịch cùng số lần.** Retrain đều đặn với cùng số lần cho sai số bằng hoặc thấp hơn một chút ở mọi tình huống. Lưu ý mốc này biết trước cả năm sẽ có bao nhiêu lần retrain, điều hệ thống thật không biết.
- **Phát hiện drift có ích ở đúng những tuần sau biến cố.** Bảng dưới là phân tích thêm **sau khi** xem kết quả, nên chỉ để giải thích, không dùng để chấm:

| WAPE, Glasgow COVID | 22/03–06/06/2020 | Phần còn lại của năm |
| --- | --- | --- |
| Không cập nhật | 54,5% | 31,2% |
| Theo lịch 28 ngày | 42,1% | 24,6% |
| Lịch cùng số lần | 40,6% | 23,6% |
| Đang chạy | 36,3% | 24,7% |
| **Ba mức** | **35,6%** | 24,8% |

- **Tài nguyên:** một lần huấn luyện LightGBM mất khoảng 0,2 giây trên máy thử (5 lần đo mỗi dataset, [step5_fit_seconds.json](outputs/e9/step5_fit_seconds.json)), nên chi phí tỉ lệ thẳng với số lần retrain. Trên hệ thống, mỗi lần retrain là một lượt Kaggle huấn luyện đủ 5 loại model, tốn hơn nhiều.

**Ví dụ ba mức hoạt động** (một model của GD0801, số xe giảm dần):

![Ví dụ ba mức](figures/E9-5-three-levels-example.png)

PSI nhảy từ 0,46 lên 1,46 trong một ngày. Lý do: số giờ thuộc nhóm đông xe nhất giảm từ 1 xuống 0, mà một nhóm trống tự nó đã đẩy PSI lên khoảng 1 (cơ chế đã gặp ở E7). Vì vậy vùng Cảnh báo thường chỉ kéo dài vài ngày.

### 4.5 Hai cải tiến cộng lại

![Trước và sau](figures/E9-6-before-after.png)

So với hệ thống trước cải tiến, WAPE giảm ở cả 5 tình huống: năm COVID 34,0% → 26,3%, các tình huống khác giảm 0,4–0,8 điểm. **Gần như toàn bộ phần này đến từ việc học 100% dữ liệu**, không phải từ ba mức. Trước cải tiến, năm COVID retrain 19 lần mà sai số vẫn gần bằng không cập nhật (34,0% so với 34,4%), vì model mới không được học đoạn sau phong tỏa.

### 4.6 Bước 6 — LSTM và GRU: học 85% hay 100%?

MAE của 28 ngày sau mỗi thời điểm retrain ([step6_summary.csv](outputs/e9/step6_summary.csv)):

| Dữ liệu | Ngày retrain | LSTM: 85% → 100% | GRU: 85% → 100% |
| --- | --- | --- | --- |
| Glasgow GD1351_R | 06/04/2020 (sau phong tỏa) | 90,2 → 35,7 (−60%) | 86,4 → 33,6 (−61%) |
| Glasgow GD1351_R | 01/06/2020 | 95,8 → 55,7 (−42%) | 88,9 → 52,6 (−41%) |
| Glasgow GD1351_R | 07/09/2020 | 42,8 → 32,9 (−23%) | 42,8 → 34,9 (−19%) |
| Glasgow GD1351_R | 05/12/2022 | 39,1 → 38,8 (−0,6%) | 39,0 → 38,8 (−0,3%) |
| Glasgow GD1351_R | 03/04/2023 | 31,9 → 28,2 (−12%) | 29,3 → 28,1 (−4%) |
| I‑94 | 03/10/2016 | 430,2 → 285,1 (−34%) | 360,4 → 302,9 (−16%) |
| I‑94 | 06/03/2017 | 306,2 → 284,1 (−7%) | 390,1 → 310,9 (−20%) |
| I‑94 | 02/10/2017 | 364,2 → 260,8 (−28%) | 341,8 → 266,9 (−22%) |
| **Trung bình** | | **−25,9%**, tốt hơn 8/8 | **−22,9%**, tốt hơn 8/8 |

**Cả hai loại chuyển sang học 100%** (cần tốt hơn ở ≥ 6/8). Kết quả cùng chiều với LightGBM ở bước 2. Chỉ có 8 thời điểm và mỗi bản huấn luyện một lần với một seed, nên con số phần trăm chỉ là ước lượng; hai thời điểm −0,3% và −0,6% coi như ngang nhau.

**Ghi chú 25/12:** từ [E12](E12-lstm-gru-du-bao-ca-ngay.md), LSTM và GRU dự báo cả ngày và học theo cách khác. Đo lại ở đúng tám thời điểm này (E12 mục 4.6, ba seed): LSTM vẫn học 100% (tốt hơn 7/8); GRU chỉ tốt hơn 5/8, không đạt luật ở trên, nên bản phục vụ của GRU mới chỉ học 85%.

### 4.7 Bước 7 — mã của hệ thống có quyết định giống thực nghiệm không?

**Khớp 376/376 ngày** ([step7_check_levels.csv](outputs/e9/step7_check_levels.csv)). Mỗi ngày chạy hàm `_check_region` thật, lần kiểm được lưu vào cơ sở dữ liệu tạm. Mức, lý do và số ngày liên tiếp đều trùng; mức tăng sai số so được ở 68 ngày, lệch dưới 0,0001.

Lượt chạy đầu lộ ra một lỗi hiển thị: số ngày liên tiếp dừng ở 11, vì hệ thống chỉ giữ 10 lần kiểm gần nhất mỗi vùng. Quyết định không sai (chỉ cần đếm tới 3) nhưng con số trên màn hình sai, nên đã sửa trước khi ghi kết quả này.

## 5. Kết luận và đề xuất

**Trả lời câu hỏi ở tiêu đề: ba mức ngang cách đang chạy, không tốt hơn rõ rệt.** Cải tiến có tác dụng thật là cho model học hết dữ liệu mới nhất.

| | Câu trả lời |
| --- | --- |
| Q1 | Ở 126 giờ, kết luận của E3 giữ nguyên |
| Q2 | Học 100% cửa sổ tốt hơn 85% ở 5/5 tình huống với LightGBM (năm COVID giảm 19,5% MAE) và 8/8 thời điểm với LSTM, GRU |
| Q3 | "Kéo dài" và "sai số tăng" không bắt thêm lần nào. Chúng giúp bớt báo nhầm ở nhóm dò (5,9% → 5,1%), đổi lại phản ứng chậm hơn khoảng 2 ngày khi PSI ở vùng 1,0–1,5 |
| Q4 | Sai số cả năm bằng cách đang chạy. Tốt hơn không cập nhật ở mọi nơi; tốt hơn lịch 28 ngày chủ yếu trong những tuần ngay sau biến cố |

**Đề xuất cho hệ thống**, theo kết luận viết sẵn ở mục 3.8 (trượt tiêu chí 3, đạt 1, 2, 4):

| # | Đề xuất | Lý do |
| --- | --- | --- |
| 1 | **Huấn luyện bản cuối trên 100% cửa sổ**, sau khi đã chấm điểm trên 15% cuối | Cải thiện lớn nhất và đều nhất, ở cả model cây, LSTM và GRU |
| 2 | **Đưa ba mức lên với 1,0 / 1,5 / 3 lần kiểm / 50%** | Đủ ba tiêu chí của đề cương, có bước chỉ cảnh báo, sai số không tệ hơn. Ghi rõ hạn chế: bắt giảm 30% trong 7 ngày là 82%, cách cũ 88% |
| 3 | **Giữ lịch 28 ngày** ([E14](E14-lich-train-du-phong.md), 26/12/2026, nới thành 56 ngày) | Ở nơi ổn định, phần lớn lợi ích đến từ việc retrain đều đặn |

**So với dự đoán ở mục 3.9:** dự đoán 1, 2, 4 đúng. Dự đoán 3 **sai**: "sai số tăng" không bắt được ca mùa vắng, vì nó chỉ được xét khi PSI đã vượt ngưỡng cảnh báo.

## 6. Giới hạn

Ngoài các giới hạn biết trước ở mục 3.10:

- Nhóm chấm mô phỏng chỉ có 17 model của một cảm biến; một model là 6 điểm %. Chênh lệch 82% và 88% là đúng một model.
- LSTM và GRU mới đo ở 8 thời điểm, một seed, 3 epoch (E12 mục 4.6 đo lại với ba seed); RandomForest và XGBoost chưa đo riêng (dùng chung đường huấn luyện với LightGBM).
- Khi học 100%, điểm test lưu cùng model là của bản học 85%, không phải của bản đem dùng.
- "Đáng retrain" tính ở ngày thứ 14 sau thay đổi, khi cửa sổ 24 tháng mới có 2 tuần dữ liệu mới. Chưa thử cho dữ liệu mới trọng số cao hơn.

## 7. Cách chạy lại

Từ gốc repo, `.venv` (Python 3.11.9, pandas 3.0.2, numpy 2.4.4, LightGBM 4.7.0), seed 42, máy i7‑10750H:

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -X utf8 experiments/scripts/build_e3_notebook.py experiments/notebooks/E3-drift-retrain.ipynb   # bước 1, ≈ 8 phút
& $py -B -X utf8 experiments/scripts/e9_step1_check_system.py    # vài giây
& $py -B -X utf8 experiments/scripts/e9_step2_final_fit.py       # ≈ 2 phút
& $py -B -X utf8 experiments/scripts/e9_step2_figure.py
& $py -B -X utf8 experiments/scripts/e9_step3_tune.py            # ≈ 2 phút, 6 tiến trình; --reuse để chấm lại từ số đã lưu
& $py -B -X utf8 experiments/scripts/e9_step3_figure.py
& $py -B -X utf8 experiments/scripts/e9_step4_score.py           # ≈ 2 phút; --dry chỉ thử script trên nhóm dò
& $py -B -X utf8 experiments/scripts/e9_step5_report.py          # bảng và hình từ số đã lưu
& $py -B -X utf8 experiments/scripts/e9_step6_neural.py          # LSTM/GRU, ≈ 3 phút, 4 tiến trình; lượt đã xong thì bỏ qua
& $py -B -X utf8 experiments/scripts/e9_step7_check_levels.py    # đối chiếu mã hệ thống, ≈ 1 phút
```

Thứ tự chốt nằm trong Git: thiết kế `0a7667c` → bước 1, 2 `15f1c31` → bốn con số `4872df8` → script chấm `2b3f5a7` → kết quả chấm `1b02de4` → luật bước 6 `746e509` → kết quả bước 6, 7.

## 8. Nguồn tham khảo

| Tài liệu | Tác giả/tổ chức | Dùng cho |
| --- | --- | --- |
| Đề cương chi tiết khóa luận | Dự án | Ba tiêu chí, bốn cách đem so, nội dung demo |
| [E3](E3-drift-retrain.md), [E7](E7-drift-k2-1.3-1.4.md) | Dự án | Khung mô phỏng, đáp án "đáng retrain", số của cách đang chạy |
| `backend/app/services/drift_monitoring.py`, `backend/app/services/retrain_selection.py`, `src/pipeline.py` | Dự án | Luật đang chạy, cách đo MAE tăng, chỗ bỏ 15% dữ liệu |
