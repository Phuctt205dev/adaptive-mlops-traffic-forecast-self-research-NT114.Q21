# Thực nghiệm đánh giá hệ thống

> **Cập nhật:** 25/12/2026 (múi giờ Asia/Saigon). Thư mục nằm ở gốc repo (`experiments/`), có trong Git để người khác chạy lại được; không đóng vào image (`.dockerignore`). Nhật ký làm việc vẫn ở `My-worklog/` (chỉ để ghi nhật ký).
> **Thư mục này trả lời:** hệ thống dự báo tốt cỡ nào, khi nào nên retrain, và chạy nhanh/ổn cỡ nào, bằng **con số đo được**.
> **Đọc cùng:** handoff [2026-11-25-system-evaluation.md](../My-worklog/hand-offs/2026-11-25-system-evaluation.md) (nhật ký hành động chi tiết) · [project_context.md](../My-worklog/project_context.md) (hiện trạng hệ thống).

**Tóm tắt cho GVHD (16/12):** [K-tom-tat-k1-k3.md](K-tom-tat-k1-k3.md), gồm kết quả ba yêu cầu K1–K3 và hai câu xin ý kiến.

Mỗi file là **một câu hỏi**. Người chưa biết dự án chỉ cần đọc phần "Kết luận ngắn" ở đầu mỗi file; người viết báo cáo lấy bảng và hình ở phần "Kết quả".

## Lộ trình theo giai đoạn

Làm lần lượt từng giai đoạn; mỗi giai đoạn xong có một kết quả xem được và được người dùng xác nhận rồi mới sang giai đoạn sau.

| Giai đoạn | Câu hỏi | Trạng thái | File |
| --- | --- | --- | --- |
| 1 | Dữ liệu dự án đang dùng ra sao? Dọn thư mục `data/` | **Hoàn thành** (người dùng xác nhận 26/11) | [E0-dataset.md](E0-dataset.md) (phần A) |
| 2 | Có bộ dữ liệu thật nào gần với dự án? | **Hoàn thành** (người dùng: "cũng ổn rồi", 26/11) | [E0-dataset.md](E0-dataset.md) (phần B) |
| 3 | Chỉ số nào đánh giá khả năng dự đoán tốt nhất? | **Hoàn thành** (người dùng xác nhận 26/11): chọn model = MAE; hiển thị = WAPE + MAE + so với cách đoán tuần trước; theo dõi = họ MAE/WAPE (kiểm ở E3). Kết quả train offline ở `outputs/e1/`, hình ở `figures/` | Báo cáo [E1-chi-so-danh-gia.md](E1-chi-so-danh-gia.md); notebook [notebooks/E1-chi-so-danh-gia.ipynb](notebooks/E1-chi-so-danh-gia.ipynb) |
| 4 | Tab Model Quality nên hiển thị sai số thế nào? | **Đã phát hành** (26/11, PR #33, kiểm sau CD đạt): tab hiện WAPE + MAE + so với cùng giờ tuần trước, nhãn Low traffic; chờ người dùng xác nhận | [E2-model-quality.md](E2-model-quality.md); script [scripts/e2_backend_replay.py](scripts/e2_backend_replay.py) |
| 5 | Khi nào nên retrain? Tín hiệu drift nào tốt nhất? | **Đã chạy, đã kiểm** (27/11): cách phát hiện hiện tại luôn báo (J = 0); tín hiệu tốt nhất là PSI trên số xe (> 1,0: báo nhầm 5%); nên retrain định kỳ + PSI số xe khi có biến cố; chờ người dùng xác nhận | Báo cáo [E3-drift-retrain.md](E3-drift-retrain.md); notebook [notebooks/E3-drift-retrain.ipynb](notebooks/E3-drift-retrain.ipynb) (dựng bằng `scripts/build_e3_notebook.py`) |
| 6 | Hệ thống sẵn sàng, chịu lỗi, chịu tải đến đâu? (GVHD: "đánh giá tính sẵn sàng của hệ thống, khả năng chịu lỗi, chịu tải") | **Đã chạy, đã kiểm** (16/12): kiểm thử K2 23 câu trên cụm thật qua Tailscale, theo ISO/IEC 25010 + SRE + k6; vòng 0 đạt 15/20, sau PR #43 vòng 1 đạt **20/23**: 100% thời gian có pod API sẵn sàng (7 ngày), mất 1 pod tự lành 31–51 s lỗi 0,2%, 60 người p95 ≤ 1,3 s, vùng thật ≥ 300 người, phát hành lúc có người xem 0 lỗi và tự quay lại bản cũ khi hỏng. Còn trượt 1.1 (model Glasgow kém cách đoán tuần trước, xem E6) và 1.3, 1.4 (Drift, xem E7). Điểm yếu: DB/kho file 1 bản ở node-02; V12, V13 giao AI hạ tầng; chờ người dùng xác nhận | [E4-san-sang-chiu-loi-chiu-tai.md](E4-san-sang-chiu-loi-chiu-tai.md); notebook [notebooks/E4-san-sang-chiu-loi-chiu-tai.ipynb](notebooks/E4-san-sang-chiu-loi-chiu-tai.ipynb) |
| 8 | Dữ liệu thật lặp giờ, thiếu giờ: hệ thống xử lý được không? (GVHD: "xử lý dữ liệu, nội suy, điền khuyết"; Khối 1, 12/12) | **Đã áp dụng lên production** (PR #41, #42; 13/12): Glasgow và Minneapolis train đủ 5 model, RandomForest đang dùng (xem mục "Kết quả trên production"). Quá trình: 5.1 đã chạy — Glasgow thiếu ≈ 4%, I-94 thiếu 23–30% (đoạn dài nhất ≈ 308 ngày), I-94 gốc 5.161 dòng lặp nhưng không giờ nào lượng xe khác nhau; synthetic không thiếu/lặp. 5.2 đã chạy — upload từ chối giờ lặp; LSTM/GRU hỏng với I-94 (`time_series_features.py:37`); nhánh cây không chuẩn hóa; chuẩn hóa I-94 ≈ 5 phút. 5.3 đã chạy — giấu đoạn thật rồi điền lại: module tốt nhất từ 6 giờ trở lên (WAPE Glasgow 16–20%, I-94 7–9%), đoạn 1 giờ nối thẳng nhỉnh hơn; model chỉ dùng chuỗi nhìn quá khứ. 5.4 đã chạy — 91–99% thời gian chuẩn hóa là bước điền (≈ 22 ms/giờ thiếu), chủ yếu điền cột thời tiết vì mỗi cột tự tìm lại giờ lân cận; dự báo cũng chuẩn hóa lại cả bộ dữ liệu trên từng pod. 5.5 quy tắc U1–S2 người dùng duyệt 13/12; chuyển sang áp dụng | [E5-du-lieu-lap-thieu.md](E5-du-lieu-lap-thieu.md); notebook [notebooks/E5-du-lieu-lap-thieu.ipynb](notebooks/E5-du-lieu-lap-thieu.ipynb) (dựng bằng `scripts/build_e5_notebook.py`) |
| 9 | Model dựa vào thông tin nào? Hệ thống tự bỏ bớt thông tin khi retrain (bộ chọn SHAP) có đáng không? (XAI, đề cương 9b) | **Đã chạy, đã kiểm** (16/12, 3 seed, Glasgow + I-94 thật): SHAP xếp hạng đúng (che thông tin đầu +36%, cuối +0,1%) và chỉ ra lỗi model (nhiệt độ thay cho giờ; RF không có số xe quá khứ nên thua cách chép tuần trước 44 so với 20 xe/giờ; thêm số xe tuần trước → 23). Bộ chọn đúng 18/18 lần (Glasgow nhận, I-94 từ chối vì sẽ kém 12–15%), nhưng model cây không nhẹ/nhanh hơn, retrain ×2–3; SHAP trung bình chấm thấp Holiday (76% phần mất ở I-94). X2, X3 đã phát hành (PR #44, 16/12: retrain cây nhanh 2–3 lần, MAE không đổi); X1 để sau; chờ người dùng xác nhận | [E6-xai-chon-dac-trung.md](E6-xai-chon-dac-trung.md); script `scripts/e6_*.py` |
| 10 | Vì sao Drift còn trượt K2 câu 1.3 (đổi nhẹ ±10% vẫn báo) và 1.4 (giảm đột ngột báo chậm), sửa được đến đâu? | **Đã chạy, đã kiểm** (16/12, replay 47.991 lần kiểm, Glasgow + I-94 thật có mô phỏng drift): 1.3 trượt vì nhóm đông xe nhất của I-94 hẹp, giảm 10% là nhóm trống (PSI +1,15); 1.4 trượt vì tuần thiếu giờ và mùa vắng che lần giảm ở Glasgow. 5 phương án + quét ngưỡng + 16 tổ hợp cửa sổ/số giờ: không cách nào đạt cả hai câu. Áp dụng số giờ tối thiểu 151 → 126: I-94 đạt 1.4 (90%/92%), Glasgow 82% → 88%, báo nhầm không đổi; K2 vẫn 20/23. Nhánh `feat/e7-drift-min-hours`, chưa phát hành; chờ người dùng xác nhận | [E7-drift-k2-1.3-1.4.md](E7-drift-k2-1.3-1.4.md); script `scripts/e7_*.py` |
| 11 | Hệ thống có dùng được cho một bài toán dự báo khác không? (thuê xe đạp theo giờ, Washington D.C.; đề cương: hệ thống không chỉ cho lưu lượng xe) | **Đã chạy, đã kiểm** (21/12, production thật): chỉ thêm hồ sơ bài toán + script dữ liệu, sửa chữ giao diện; mã huấn luyện/chọn model/SHAP/Drift/CI/CD dùng lại nguyên; 4 vùng giao thông 0 khác biệt. GRU thắng (CV MAE 57,5); tháng 12/2012 chưa thấy: MAE 37,9 lượt/giờ, WAPE 22,7%, tốt hơn "giờ này tuần trước" 42%. Lộ 3 lỗi (thiếu `pyarrow`, dự báo âm, tên cột có dấu cách với LightGBM), đã sửa và phát hành (PR #55); người dùng tạm chấp nhận (21/12) | [E8-bai-toan-thue-xe.md](E8-bai-toan-thue-xe.md); script [scripts/e8_figures.py](scripts/e8_figures.py) |
| 12 | Tái huấn luyện theo ba mức (Bình thường → Cảnh báo → Retrain) có tốt hơn cách đang chạy không? (đề cương: đủ ba tiêu chí mức độ, thời gian kéo dài, độ chính xác giảm; so bốn cách xử lý) | **Đã chạy, đã kiểm** (24/12): thiết kế và bốn ngưỡng (cảnh báo 1,0 / rất lớn 1,5 / 3 lần kiểm / 50%) chốt trước khi chấm. Ba mức ngang cách đang chạy về sai số cả năm, đạt 3/4 tiêu chí (trượt: bắt giảm 30% trong 7 ngày 14/17). Cải thiện lớn nhất: model cuối học 100% cửa sổ thay vì 85%, tốt hơn ở 5/5 tình huống, COVID −19,5% MAE; LSTM, GRU cũng tốt hơn ở 8/8 thời điểm. Mã hệ thống khớp thực nghiệm 376/376 ngày; đã phát hành 24/12 (PR #56) | [E9-tai-huan-luyen-ba-muc.md](E9-tai-huan-luyen-ba-muc.md) |
| 13 | Nhóm mô hình cây nên nhìn vào thông tin gì để dự báo cả ngày? (E1 đề xuất 5, E6 mục X1) | **Đã chạy, đã kiểm** (24/12): thiết kế commit trước khi chấm. Cây mới chỉ nhìn những gì biết lúc 00:00 của ngày cần dự báo (16 cột: lịch và số xe đã qua), không còn nhìn thời tiết tương lai. Trên dữ liệu thật, 18/18 ô tốt hơn cây cũ (sai ít hơn 14–51%) và 18/18 ô hơn cách chép tuần trước (8–31%). Đạt 3/4 tiêu chí: trượt "MAE final test thấp hơn ở 3/3 vùng" (2/3, I‑94 +2% trong mức ngẫu nhiên). Dữ liệu tự tạo thì kém đi khoảng 10% vì các ngày độc lập với nhau. Kết luận E9 không đổi. LSTM, GRU: xem dòng 15 | [E10-dau-vao-nhom-cay.md](E10-dau-vao-nhom-cay.md); script `scripts/e10_*.py` |
| 14 | Hệ thống hiện nay chịu đông người xem, hỏng hóc và phát hành ra sao? (làm lại K2 của E4 trên bản mới, tiêu chí khóa trước, lặp nhiều lần) | **Đang làm** (từ 25/12): phép 1, 60 người cùng xem, đạt 5/5 lần (0/6.744 yêu cầu lỗi; phút tệ nhất 0,37–0,41 s so với ngưỡng 3 s); phép 2, tắt một bản API, đạt (0/727 lỗi; bản mới sẵn sàng 39–60 s, sát ngưỡng 60 s); phép 3, phát hành khi có người xem, cả ba lần không đạt (0 yêu cầu lỗi; lần 1 có một phút 3,46 s; lần 2 phát hành thất bại; lần 3 phát hành thành công nhưng có phút 10,62 s, vì CI/CD chạy kiểm tra bên trong một bản đang phục vụ). Đã sửa (PR #66) rồi đếm lại từ đầu: lần 1 đạt (0/1.248 lỗi, phút tệ nhất 1,46 s); còn 2 lần phát hành mới và phép 4–7 | [E11-thu-van-hanh-dot-2.md](E11-thu-van-hanh-dot-2.md) |
| 15 | LSTM, GRU dự báo cả ngày từ 00:00 thì tốt đến đâu? (E10 đề xuất 3) | **Đã chạy, đã kiểm** (25/12): thiết kế commit trước khi chấm. Trước đây hai mạng được biết số xe của giờ ngay trước nên MAE không so được với cây. Nay cả năm mô hình làm cùng một bài. Trên dữ liệu thật, mạng mới hơn cách chép tuần trước 12/12 ô và hơn mạng cũ 12/12 ô; so với LightGBM, GRU sai ít hơn 5,4%, LSTM ngang (−1,9%); train tốn ít hơn một nửa CPU. Đạt 4/5 tiêu chí: trượt "ngày thứ 7 không kém lặp lại tuần trước ở 10/12 ô" (9/12, cả ba ô ở năm COVID). Bản phục vụ: LSTM học 100%, GRU 85% | [E12-lstm-gru-du-bao-ca-ngay.md](E12-lstm-gru-du-bao-ca-ngay.md); script `scripts/e12_*.py` |
| 16 | Khi huấn luyện lại, nên học dữ liệu nào? (đề cương: thử cách chọn dữ liệu retrain kết hợp mới với lịch sử) | **Đã chạy, đã kiểm** (26/12): sáu cách, 8 tình huống thật, 3 loại cây, tiêu chí khóa trước. Giữ 24 tháng gần nhất: 12 tháng sai nhiều hơn 1,7%, 6 tháng 6,2%; ưu tiên dữ liệu mới gần như không đổi; toàn bộ lịch sử chỉ giảm 0,6% và làm một nơi kém đi 2,4% | [E13-chon-du-lieu-retrain.md](E13-chon-du-lieu-retrain.md); script `scripts/e13_*.py` |
| 7 | Tổng hợp cho báo cáo | Chưa làm | `00-tong-hop.md` |
| 17 | Lịch train lại dự phòng nên cách nhau bao lâu? (đề cương: chọn cấu hình dựa vào sai số, số lần huấn luyện lại và thời gian huấn luyện) | **Đã chạy, đã kiểm** (26/12): thiết kế và tiêu chí commit trước khi chấm. Đợt 1, luật chọn 168 ngày: trượt, sai số tăng 2,7%. Đợt 2, kiểm lại 56 ngày trên dữ liệu chưa dùng để chọn lịch: đạt 5/5 tiêu chí, số lần train lại giảm 42–49%, sai số tăng 0,7–1,2%. **Đổi lịch dự phòng từ 28 sang 56 ngày.** Tính cả năm, ba mức ngang một lịch cố định có cùng số lần train; chỉ sai ít hơn rõ trong 11 tuần sau phong tỏa | [E14-lich-train-du-phong.md](E14-lich-train-du-phong.md); script `scripts/e14_*.py` |

**Cách học theo notebook:** mở tệp `.ipynb` trong `notebooks/` bằng VS Code (đã cài tiện ích Jupyter), chọn kernel `.venv`, chạy từng ô bằng Shift + Enter. Mỗi phần có: *Đang làm gì* → *Đoán trước* → ô code → *Đọc kết quả*. Khung tư duy chung ở [PHUONG-PHAP.md](PHUONG-PHAP.md). Notebook được tạo lại bằng `scripts/build_e1_notebook.py`.

Trạng thái dùng bốn mức chung của nhật ký: **đã viết** (có script/kế hoạch) → **đã chạy** (có số) → **đã kiểm** (chạy lại cho cùng kết quả, đã soát lỗi) → **người dùng xác nhận**.

## Quy ước để số liệu dùng được trong báo cáo

1. **Ghi rõ loại dữ liệu** ở mọi bảng: *synthetic* (do dự án tạo), *thật* (bộ dữ liệu công khai) hay *mô phỏng drift* (dữ liệu thật hoặc synthetic đã được cố ý thay đổi). Kết quả trên synthetic không phải kết luận về giao thông thật.
2. **Một lần đo không phải kết luận.** Số đo thời gian/tài nguyên cần ≥ 5 lần cùng điều kiện, ghi *trung bình ± độ lệch chuẩn* và *min–max*. Chỉ số sai số ghi rõ dataset, khoảng thời gian, cách chia train/test.
3. **So với một mốc.** Mỗi chỉ số model đặt cạnh ít nhất một cách dự đoán ngây thơ (ví dụ "lấy đúng giờ đó tuần trước") để biết model có thật sự hơn không.
4. **Giữ điều kiện giống hệ thống thật:** cùng cách chia theo thời gian, cùng feature, cùng tham số model như pipeline đang chạy; khác ở đâu thì ghi ra.
5. **Có thể chạy lại:** ghi đường dẫn script, phiên bản thư viện, seed. Script thực nghiệm đặt cạnh file md (thư mục `scripts/` trong thư mục này); dữ liệu tải về đặt ngoài thư mục mã.
6. **Nguồn tham khảo** chỉ ghi tài liệu đã mở đọc (theo `ai_rule.md` mục 9.3), có cột "dùng cho".
7. Ngày ghi dd/mm, giờ Asia/Saigon.

## Mẫu một file thực nghiệm

```markdown
# E? — <Câu hỏi bằng lời thường>

> **Cập nhật:** dd/mm/2026 · **Trạng thái:** đã viết / đã chạy / đã kiểm / người dùng xác nhận
> **Kết luận ngắn:** 2–3 câu, người ngoài đọc là hiểu.

## 1. Vì sao cần thực nghiệm này
Bối cảnh trong dự án, ghi chú của GVHD liên quan.

## 2. Dữ liệu
| Dataset | Loại (thật/synthetic/mô phỏng) | Khoảng thời gian | Số dòng | Ghi chú |

## 3. Cách làm
Các bước đánh số; chỉ số dùng và ý nghĩa bằng lời thường; điều kiện giữ giống hệ thống.

## 4. Kết quả
Bảng số (đơn vị rõ ràng), hình (đặt trong `figures/`), mỗi bảng/hình một câu "đọc thế nào".

## 5. Kết luận và đề xuất
Trả lời thẳng câu hỏi ở tiêu đề; đề xuất thay đổi cho hệ thống (nếu có).

## 6. Giới hạn
Điều chưa đo, giả định, khác biệt với hệ thống thật.

## 7. Cách chạy lại
Lệnh, script, phiên bản thư viện, seed.

## 8. Nguồn tham khảo
| Tài liệu và liên kết | Tác giả/tổ chức | Dùng cho |
```

## Từ điển nhanh các chỉ số (lời thường)

Ví dụ chung: giờ đó thực tế có **5.000 xe**, model đoán **4.800 xe** → lệch **200 xe**.

| Chỉ số | Nói đơn giản | Điểm mạnh | Điểm yếu |
| --- | --- | --- | --- |
| **MAE** | Trung bình mỗi giờ đoán lệch bao nhiêu xe. | Dễ hiểu, cùng đơn vị xe/giờ. | Không cho biết lệch thế là nhiều hay ít (lệch 200 xe lúc cao điểm khác hẳn lúc 3 giờ sáng). |
| **RMSE** | Giống MAE nhưng phạt nặng những giờ đoán lệch rất xa. | Lộ ra các lần đoán hụt lớn (ví dụ hụt giờ cao điểm). | Khó giải thích hơn MAE; một vài giờ bất thường kéo số lên mạnh. |
| **MAPE** | Trung bình mỗi giờ lệch bao nhiêu **phần trăm**. | Có phần trăm, dễ so giữa các vùng. | Giờ rất ít xe (gần 0) làm phần trăm "nổ" (lệch 50 xe khi thực tế 10 xe = 500%). |
| **WAPE** | Tổng số xe đoán lệch chia tổng số xe thực tế, ra phần trăm. | Có phần trăm mà không bị "nổ" như MAPE; đọc là "sai khoảng x% lưu lượng". | Giờ đông xe chiếm trọng số lớn hơn giờ vắng. |
| **R²** | Model giải thích được bao nhiêu phần dao động của lưu lượng. | Một con số 0–1 quen thuộc. | Dễ cao "ảo" vì giao thông có nhịp ngày–đêm rất đều: đoán theo nhịp đó đã được R² cao. |
| **MASE / skill** | So model với cách đoán ngây thơ (ví dụ lấy đúng giờ đó tuần trước). Dưới 1 nghĩa là model tốt hơn cách ngây thơ. | Trả lời câu "model có đáng dùng không". | Phải chọn cách đoán ngây thơ phù hợp và ghi rõ. |

Các chỉ số phát hiện drift (PSI, JS, KS, CUSUM, Page-Hinkley) sẽ được giải thích trong `E3-drift-retrain.md`. Định nghĩa chính thức và nguồn sẽ bổ sung khi làm E1/E3 (chưa tra cứu tài liệu ngoài ở thời điểm tạo file này).
