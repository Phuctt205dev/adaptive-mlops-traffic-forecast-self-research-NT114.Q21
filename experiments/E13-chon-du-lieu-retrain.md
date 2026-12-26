# E13 — Khi huấn luyện lại, nên học dữ liệu nào?

> **Cập nhật:** 26/12/2026 · **Trạng thái:** đã chạy, đã kiểm.
> **Kết luận ngắn:** giữ cách đang dùng, **học 24 tháng gần nhất**. Không cách nào trong năm cách khác tốt hơn rõ. Học ngắn thì kém đi: 12 tháng sai nhiều hơn 1,7%, 6 tháng 6,2%. Cho dữ liệu mới trọng số cao hơn gần như không đổi gì.
> **Chỗ đáng xem tiếp:** nơi có nhiều năm dữ liệu ổn định (I‑94), học toàn bộ lịch sử sai ít hơn 6,8%.

Mục 1–3 được chốt **trước khi chạy**. Sau khi chạy, nếu phải đổi điều gì ở đây thì ghi thêm ở mục 3.6, không sửa âm thầm.

## 1. Vì sao cần thực nghiệm này

Đề cương (mục Phương pháp và tuần 9) ghi: *"thử nghiệm cách chọn dữ liệu retrain kết hợp dữ liệu mới với dữ liệu lịch sử"*. Hệ thống đang học **24 tháng gần nhất**, giờ nào cũng quan trọng như nhau. [E3](E3-drift-retrain.md), [E9](E9-tai-huan-luyen-ba-muc.md) và [E10](E10-dau-vao-nhom-cay.md) đều dùng sẵn con số này, chưa so với cách khác.

Hai điều kéo về hai phía:

- **Học dài** thì có nhiều ví dụ, đủ các mùa trong năm. Nhưng sau một biến cố, phần lớn dữ liệu là chuyện cũ.
- **Học ngắn** thì sát hiện tại. Nhưng ít ví dụ, có thể thiếu mùa, và dễ học theo chuyện nhất thời.

**Câu hỏi:** có cách chọn nào tốt hơn rõ so với "24 tháng gần nhất" không?

## 2. Các cách đem so

| Cách | Học dữ liệu nào | Vì sao thử |
| --- | --- | --- |
| **24 tháng** (đang dùng) | 24 tháng gần nhất, trọng số như nhau | Mốc so sánh |
| 12 tháng | 12 tháng gần nhất | Vừa đủ một vòng các mùa |
| 6 tháng | 6 tháng gần nhất | Gần như chỉ dữ liệu mới. Ngắn hơn 5 tháng thì cây có thể kém cách chép tuần trước (E10 mục 6) |
| Toàn bộ lịch sử | Mọi dữ liệu có đến lúc đó | Đầu bên kia: không bỏ gì |
| 24 tháng, ưu tiên mới (180 ngày) | 24 tháng, dữ liệu cũ đi 180 ngày thì trọng số còn một nửa | Kết hợp mới và cũ: giữ đủ mùa, nhưng nghe theo dữ liệu mới hơn |
| 24 tháng, ưu tiên mới (90 ngày) | Như trên, 90 ngày còn một nửa | Nghiêng về dữ liệu mới mạnh hơn |

Mọi thứ khác giữ nguyên như hệ thống: đầu vào của E10, tham số mô hình, học 100% cửa sổ, seed 42.

## 3. Cách làm

### 3.1 Dữ liệu

Phát lại từng ngày trên dữ liệu thật. Mỗi cách được huấn luyện lại vào **cùng những ngày như nhau** (28 ngày một lần, RandomForest 91 ngày như E10), nên chênh lệch chỉ đến từ dữ liệu được học.

| Nhóm | Dùng để | Tình huống |
| --- | --- | --- |
| **Nhóm dò** | Chọn một cách để thách đấu | GD1501_A: COVID, hồi phục, ổn định · I‑94 07/2016 · Thuê xe 04–09/2012 |
| **Nhóm chấm** | Chấm một lần | GD1351_R và GD0801: COVID, hồi phục, ổn định · I‑94 07/2017 · Thuê xe 10–12/2012 |

*Hồi phục* là 03/2021 → 02/2022: giao thông tăng trở lại sau phong tỏa, lúc cửa sổ 24 tháng chứa toàn dữ liệu của thời kỳ bất thường. E9 và E10 chưa dùng khoảng này. Các tình huống khác của nhóm chấm đã được nhìn ở E9, E10 và E12, nhưng cho câu hỏi khác.

### 3.2 Các bước

1. **Dò:** chạy sáu cách trên nhóm dò với LightGBM. Cách nào có mức giảm WAPE trung bình lớn nhất so với 24 tháng thì được chọn để thách đấu. Chỉ chọn **một**.
2. **Chấm một lần:** so cách đó với 24 tháng trên nhóm chấm, đủ ba loại cây (8 tình huống × 3 = 24 ô). Bốn cách còn lại cũng được chạy để có bảng đầy đủ, nhưng không dùng để đổi lựa chọn.

### 3.3 Tiêu chí: chỉ đổi hệ thống khi đạt cả ba

WAPE là tổng số xe đoán lệch chia tổng số xe thật, thấp là tốt. *Thay đổi* là phần trăm so với WAPE của cách 24 tháng, trung bình ba loại cây.

| # | Tiêu chí | Đạt khi | Vì sao |
| --- | --- | --- | --- |
| 1 | Tốt hơn rõ | Trung bình 8 tình huống giảm ≥ 3% | Ở E10, mức chênh 1–2% nằm trong phần ngẫu nhiên |
| 2 | Tốt hơn ở nhiều nơi | Thấp hơn ở ≥ 6/8 tình huống | Không dựa vào một vùng |
| 3 | Không làm hại nơi nào | Không tình huống nào tăng quá 2% | Cùng luật với E9 bước 2 |

### 3.4 Kết luận viết sẵn

| Kết quả | Kết luận | Việc làm tiếp |
| --- | --- | --- |
| Đạt cả ba | Cách mới tốt hơn rõ | Thử thêm với LSTM, GRU, rồi mới sửa mã |
| Trượt bất kỳ tiêu chí nào | Chưa đủ căn cứ để đổi | Giữ 24 tháng; ghi bảng số làm căn cứ cho lựa chọn đó |

### 3.5 Dự đoán (ghi trước khi chạy) và giới hạn biết trước

- Dự đoán: ưu tiên dữ liệu mới có lợi ở COVID và hồi phục, gần như không đổi ở nơi ổn định. 6 tháng kém ở nơi ổn định vì thiếu mùa. Mô hình đã nhìn số xe của 7 và 14 ngày trước (E10), nên phần lợi có thể nhỏ.
- Glasgow bắt đầu từ 10/2019, nên đầu năm COVID mọi cách "24 tháng", "12 tháng" và "toàn bộ" học **cùng một dữ liệu**; khác biệt chỉ xuất hiện dần về sau.
- Chỉ thử với cây. Ngày huấn luyện lại là lịch cố định, không theo ba mức.

### 3.6 Thay đổi so với thiết kế

**26/12, sau bước dò và trước khi chấm.** Cách được chọn là *toàn bộ lịch sử*. Ở ba tình huống của nhóm chấm (COVID của GD1351_R, COVID của GD0801, thuê xe), dữ liệu có chưa tới 24 tháng nên cách này học **đúng cùng dữ liệu** với 24 tháng. Hệ quả: tiêu chí 2 (≥ 6/8) không thể đạt, và mức trung bình ở tiêu chí 1 bị ba số 0 kéo xuống. Đây là điểm yếu của thiết kế, chưa lường trước.

Tiêu chí **không đổi**: kết luận chính thức vẫn theo mục 3.3 và 3.4. Bảng kết quả ghi thêm mức thay đổi riêng ở năm tình huống có khác biệt, để người đọc tự thấy cách này có đáng thử tiếp không.

## 4. Kết quả

### 4.1 Bước 1 — dò (LightGBM)

WAPE cả kỳ, thấp là tốt ([step1_probe.csv](outputs/e13/step1_probe.csv)):

| Tình huống | 24 tháng | 12 tháng | 6 tháng | Toàn bộ | Ưu tiên mới 180 ngày | Ưu tiên mới 90 ngày |
| --- | --- | --- | --- | --- | --- | --- |
| GD1501_A COVID | 15,3% | 15,3% | 16,0% | 15,3% | 15,3% | 15,4% |
| GD1501_A hồi phục | 15,1% | 15,6% | 16,6% | 15,1% | 14,9% | 15,4% |
| GD1501_A ổn định | 15,1% | 15,7% | 17,2% | 14,8% | 15,3% | 15,7% |
| I‑94 07/2016 | 8,1% | 8,2% | 9,3% | 7,7% | 8,1% | 8,4% |
| Thuê xe 04–09/2012 | 20,5% | 20,2% | 20,2% | 20,5% | 20,1% | 20,4% |
| **Thay đổi trung bình** | — | +1,5% | +8,1% | **−1,5%** | −0,4% | +1,7% |

Cách được chọn để thách đấu: **toàn bộ lịch sử**.

### 4.2 Bước 2 — chấm một lần (trung bình ba loại cây)

Sai số thay đổi bao nhiêu phần trăm so với 24 tháng, số âm là tốt hơn ([step2_scores.csv](outputs/e13/step2_scores.csv)):

| Tình huống | WAPE 24 tháng | 12 tháng | 6 tháng | **Toàn bộ** | Ưu tiên mới 180 ngày | Ưu tiên mới 90 ngày |
| --- | --- | --- | --- | --- | --- | --- |
| GD1351_R COVID | 17,2% | +0,3 | +2,8 | 0 | +0,4 | +0,5 |
| GD1351_R hồi phục | 14,5% | +1,4 | +4,8 | +0,2 | −0,5 | +0,6 |
| GD1351_R ổn định | 9,0% | +1,6 | +7,8 | **+2,4** | 0,0 | +1,3 |
| GD0801 COVID | 18,7% | −0,3 | +0,1 | 0 | −0,1 | +0,5 |
| GD0801 hồi phục | 20,3% | +0,9 | +4,8 | −0,3 | −0,2 | +0,8 |
| GD0801 ổn định | 21,1% | +2,2 | +2,0 | 0,0 | −0,7 | −0,8 |
| I‑94 07/2017 | 7,2% | +5,7 | +15,2 | **−6,8** | +1,0 | +3,1 |
| Thuê xe 10–12/2012 | 24,3% | +1,6 | +12,0 | 0 | −0,4 | +1,1 |
| **Trung bình** | | **+1,7** | **+6,2** | **−0,6** | **≈ 0** | **+0,9** |
| Khoảng tin cậy 95% | | 1,2 đến 2,1 | 5,2 đến 7,3 | −0,8 đến −0,3 | −0,4 đến 0,3 | 0,4 đến 1,3 |

![So các cách chọn dữ liệu](figures/E13-1-chon-du-lieu.png)

*Cách đọc hình:* vạch đen là cách đang dùng. Chấm xanh nằm bên trái là tốt hơn, bên phải là kém hơn. Muốn đổi hệ thống thì chấm xanh phải qua vạch đứt bên trái; không cách nào tới đó.

### 4.3 Chấm theo tiêu chí

| # | Tiêu chí | Kết quả của "toàn bộ lịch sử" | |
| --- | --- | --- | --- |
| 1 | Trung bình giảm ≥ 3% | Giảm 0,6% (riêng năm tình huống có khác biệt: 0,9%) | Không đạt |
| 2 | Thấp hơn ở ≥ 6/8 tình huống | 3/8 (biết trước là không thể đạt, xem 3.6) | Không đạt |
| 3 | Không nơi nào tăng quá 2% | GD1351_R ổn định tăng 2,4% | Không đạt |

Theo mục 3.4: **giữ 24 tháng, không sửa mã.**

### 4.4 Hiểu kết quả thế nào

- **Vì sao học ngắn thì kém:** mất ví dụ của các mùa. Càng ngắn càng kém, rõ nhất ở I‑94 và thuê xe.
- **Vì sao ưu tiên dữ liệu mới không giúp gì, kể cả năm COVID:** mô hình đã được cho xem số xe của 7 và 14 ngày trước (E10), nên nó biết mức hiện tại mà không cần quên chuyện cũ. Đây là cách giải thích hợp lý nhất, chưa kiểm riêng.
- **Vì sao "toàn bộ" lúc tốt lúc kém:** ở I‑94, các năm cũ giống hiện tại nên học thêm là có lợi. Ở Glasgow, phần thêm vào là thời phong tỏa 2020, nên GD1351_R kém đi 2,4%.
- **24 tháng là mức giữa an toàn:** đủ hai vòng mùa, và tự bỏ dần thời kỳ bất thường.

So với dự đoán ở 3.5: đúng là 6 tháng kém ở nơi ổn định. Sai ở chỗ ưu tiên dữ liệu mới không giúp được năm COVID.

## 5. Đề xuất

| # | Đề xuất | Trạng thái |
| --- | --- | --- |
| 1 | Giữ `drift_retrain_window_months = 24` | Không phải sửa gì |
| 2 | Vùng có trên ba năm dữ liệu ổn định thì có thể thử học dài hơn | Để sau. Mới thấy ở một dataset (I‑94) |

## 6. Giới hạn

- Chỉ thử với ba loại cây, một seed; chưa thử LSTM, GRU.
- Glasgow bắt đầu từ 10/2019, nên trong năm COVID các cách gần như học cùng dữ liệu; thực nghiệm này nói được ít về lúc biến cố vừa xảy ra.
- Ngày huấn luyện lại là lịch cố định, không theo ba mức của E9.
- Hai trạm Glasgow cùng thành phố, cùng thời gian, nên 8 tình huống không độc lập hoàn toàn.

## 7. Chạy lại

Từ thư mục gốc của repo, `python experiments/scripts/` rồi: `e13_step1_probe.py` (36 giây) → `e13_step2_score.py run LightGBM`, `run XGBoost`, `run RandomForest` (1, 4 và 11 phút trên máy 12 luồng) → `e13_step2_score.py verdict` → `e13_figure.py`. Số của cách 24 tháng trùng với E10 (GD1351_R COVID, LightGBM: MAE 37,48).
