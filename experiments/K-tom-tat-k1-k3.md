# Tóm tắt kết quả ba yêu cầu của thầy (K1–K3) và ba câu xin ý kiến

> **Ngày:** 16/12/2026 · **Đề tài:** hệ thống MLOps dự báo lưu lượng giao thông · Ba yêu cầu thầy giao ngày 12/12. Số liệu chi tiết nằm trong các file thực nghiệm được dẫn ở từng dòng.

## 1. Kết quả từng yêu cầu

| | Thầy yêu cầu | Nhóm đã làm | Kết quả | Trạng thái |
| --- | --- | --- | --- | --- |
| **K1** | Xử lý dữ liệu: nội suy, điền khuyết | Kiểm tra dataset trước khi lưu (liệt kê mọi lý do không hợp lệ), gộp giờ bị lặp, điền giờ thiếu, chặn khoảng train không đủ dữ liệu, chuẩn bị dữ liệu lớn chạy nền | Hai bộ dữ liệu thật **thiếu giờ** chạy được trên hệ thống thật: Glasgow (thiếu ≈ 4%) và I‑94 Minneapolis (thiếu 23–30%, có đoạn thiếu liền gần 10 tháng). Cả 5 model train xong; trước đó LSTM/GRU hỏng và upload từ chối I‑94. Điền đoạn thiếu từ 6 giờ trở lên: sai 16–20% (Glasgow), 7–9% (I‑94) | **Xong**, đã lên production (PR #41, #42). [E5](E5-du-lieu-lap-thieu.md) |
| **K3** | VPN để kiểm tải (ngrok bị giới hạn) | Dùng Tailscale (một VPN) gọi thẳng vào cụm, không qua ngrok; không cần frontend riêng | Mọi lần kiểm tải ở K2 đi đường này, không tốn hạn mức ngrok | **Xong**, gộp làm bước đầu của K2 |
| **K2** | Kịch bản sẵn sàng, chịu tải; tham khảo benchmark cơ bản | 23 câu kiểm thử có/không, viết tiêu chí **trước** khi đo, theo ISO/IEC 25010, SRE (Google) và các kiểu kiểm tải của k6. Đo trên cụm thật, sửa hệ thống, rồi đo lại | Vòng 0: 15/20 đạt. Sau bản sửa: **20/23 đạt** (bảng 2) | **Xong phần đo**, còn 3 câu trượt (mục 3). [E4](E4-san-sang-chiu-loi-chiu-tai.md) |

## 2. K2 — các số chính

| Tính chất | Kết quả đo |
| --- | --- |
| Sẵn sàng | 100% thời gian có pod API sẵn sàng trong 7 ngày; phát hành bản mới lúc có 30 người xem: 0 lỗi |
| Chịu lỗi | Tắt 1 pod lúc có người xem (6 lần): tự lành sau 31–51 s, lỗi 0,2%. Phát hành hỏng: tự quay lại bản cũ trong ≈ 6 phút, 0 lỗi. File dữ liệu xấu: 6/6 bị chặn với lý do rõ |
| Chịu tải | 60 người xem cùng lúc: trang dự báo ≈ 0,2 s, trang tổng quan ≤ 1,3 s (p95), 100% thành công. Tăng vọt 30 → 120 người: 0 lỗi. Một vùng chịu ≥ 300 người; xem cả 4 vùng chịu 75 người. Chạy 60 phút không chậm dần |
| Dự báo đúng | Model mới chỉ được dùng khi tốt hơn (có so sánh và hỏi lại trước khi thay); quay lại model cũ có hiệu lực ngay; COVID ở Glasgow được phát hiện 24–28/03/2020 |

Kiểm thử đã giúp sửa 5 điểm trên hệ thống: kiểm Drift khi thiếu một ít giờ dữ liệu; so model mới với model đang chạy trước khi thay; gắn nhãn model kém cách đoán "giờ này tuần trước"; hiện lý do lỗi train; trang web tự gửi lại khi mất kết nối.

## 3. Ba câu còn trượt

| Câu | Nội dung | Vì sao | Hướng xử lý |
| --- | --- | --- | --- |
| 1.1 | Model Glasgow kém cách đoán "giờ này tuần trước" (sai hơn 36%) | Model cây chỉ nhìn lịch và thời tiết, không được biết số xe quá khứ ([E6](E6-xai-chon-dac-trung.md)) | Cho model biết số xe tuần trước thì sai số giảm gần một nửa (thử offline); cần đổi cả train và dự báo nên để sau |
| 1.3 | Số xe giảm nhẹ 10% vẫn báo Drift (I‑94: 21%, cần ≤ 10%) | Cách đo PSI rất nhạy với nhóm giờ đông xe nhất của I‑94 ([E7](E7-drift-k2-1.3-1.4.md)) | Đã thử 5 cách quyết Drift, quét ngưỡng, 16 cách đặt cửa sổ: sửa 1.3 thì 1.4 tụt. Giữ ngưỡng cũ vì báo thừa chỉ tạo model ứng viên, không tự thay model |
| 1.4 | Số xe giảm mạnh 30% phải được phát hiện trong 7 ngày ở ≥ 90% trường hợp | Có tuần thiếu giờ dữ liệu; giảm rơi vào mùa vắng thì khó thấy | Sau cải tiến (E7): I‑94 đạt (90–92%), Glasgow 88%, **còn thiếu 1 model** |

## 4. Ba câu xin ý kiến thầy

Ba câu này quyết định phần việc lớn còn lại trước hạn 17/01/2027.

**Câu 1 — Framework và bài toán thứ hai.** Đề cương hứa biến hệ thống thành khung dùng chung, rồi chạy thêm bài toán thứ hai (dự báo nhu cầu thuê xe). Hiện chưa làm: mã còn gắn chặt với cột "số xe" ở khoảng 20 tệp. Thầy muốn nhóm ưu tiên cách nào?
- (a) Làm đủ: tách phần chung, cấu hình hóa, rồi chạy bài toán thuê xe trên hệ thống thật.
- (b) Làm gọn: chỉ cho cột cần dự báo đọc từ cấu hình, chạy bài toán thuê xe offline, và ghi rõ phần nào dùng lại được, phần nào phải sửa.

**Câu 2 — "Tái huấn luyện đa tiêu chí".** Đề cương ghi ba tiêu chí: mức độ thay đổi, thời gian kéo dài, mức giảm độ chính xác. Hiện hệ thống retrain khi số xe thay đổi mạnh (PSI) hoặc định kỳ 4 tuần, và chỉ thay model khi model mới tốt hơn. Thực nghiệm E7 đã thử tiêu chí "kéo dài" (phải thay đổi 2 ngày liền): cách này làm hệ thống phát hiện chậm hẳn (chỉ còn 10–18% lần giảm mạnh được báo kịp), nên bị loại. Nhóm định thêm tiêu chí **"độ chính xác giảm"**: retrain khi sai số của model trên các tuần gần nhất tăng rõ so với lúc train. Như vậy có đủ ý "đa tiêu chí" của thầy không? Hay thầy cần cả ba tiêu chí cùng lúc?

**Câu 3 — "Benchmark cơ bản".** Nhóm đã hiểu "benchmark" theo hai nghĩa:
- (i) Kiểm tải theo các kiểu chuẩn của k6 (lúc vắng, tải thường, tăng vọt, tìm mức tối đa, chạy lâu) và tiêu chí theo ISO/IEC 25010 và SRE.
- (ii) So model với một cách đoán đơn giản ("giờ này tuần trước").

Như vậy đã đúng ý thầy chưa? Hay thầy muốn so với một hệ thống hoặc bộ benchmark công khai cụ thể?
