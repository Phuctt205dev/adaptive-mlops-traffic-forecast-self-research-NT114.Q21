# E11 — Thử vận hành đợt 2: đông người xem, hỏng hóc, phát hành

> **Trạng thái:** đang làm. Mục 1–2 viết ngày 25/12/2026, **trước khi đo**. Không sửa tiêu chí sau khi có số.
> **Đợt 1:** [E4](E4-san-sang-chiu-loi-chiu-tai.md) (13–16/12). Sau đợt 1, hệ thống đã đổi: cơ chế ba mức, cách tính mới của model cây, quy trình phát hành mới và khóa mới. Vì vậy phải đo lại, không dùng số cũ.

## 1. Luật chung

1. Phép thử đã có ở đợt 1 giữ nguyên tiêu chí cũ. Tiêu chí mới phải ghi lý do trước khi đo.
2. Mỗi phép thử lặp lại nhiều lần. **Chỉ đạt khi mọi lần đều đạt.** Báo cáo ghi đủ từng lần, gồm lần tệ nhất.
3. Chỉ bỏ một lần đo khi chính máy đo bị hỏng (ví dụ laptop mất mạng), và phải ghi lý do.
4. Không đạt thì ghi không đạt. Nếu sửa rồi đo lại thì ghi cả số trước và sau.
5. Số lần lặp ít (3–5), nên chỉ nêu khoảng tốt nhất đến tệ nhất, không kết luận "luôn luôn".

**Giới hạn:** người xem là giả lập, chạy từ một laptop, đi vào cụm qua Tailscale chứ không qua đường công khai (ngrok).

## 2. Tiêu chí từng phép thử

### Phép thử 1 — 60 người cùng xem

- **Cách đo:** giống đợt 1. Mỗi người mở một trang dự báo mỗi phút, chọn ngẫu nhiên Glasgow hoặc Minneapolis; 2 phút tăng dần, **10 phút đủ 60 người**, 30 giây giảm dần. Một lượt mở trang gồm hai yêu cầu nối tiếp: khoảng ngày dự báo được, rồi dữ liệu dự báo.
- **Số lần:** 5. Nếu phải chia hai buổi thì ghi rõ lần nào thuộc buổi nào.
- **Một lần đạt khi có đủ:**

| Tiêu chí | Ngưỡng | Nguồn |
| --- | --- | --- |
| Yêu cầu thành công | ≥ 99% cả lần đo | Đợt 1, câu 3.2 |
| Thời gian mở cả trang | 95% lượt ≤ 3 s, xét **riêng từng phút** trong 10 phút đủ tải | Đợt 1 là ≤ 3 s cho yêu cầu dữ liệu dự báo, tính chung cả lần. Đợt này chặt hơn: tính cả hai yêu cầu và từng phút |
| Yêu cầu khoảng ngày dự báo | 95% ≤ 1 s cả lần đo | Đợt 1, câu 3.2 |
| Không phải dừng khẩn cấp | Không chạm ngưỡng an toàn của máy đo | Đợt 1 |

- **Luôn ghi kèm:** lượt chậm nhất, số yêu cầu lỗi, số lượt máy đo không mở được (tính là lỗi).
- **Số đợt 1 chấm lại bằng cùng cách** (15/12, 1 lần): 1.348 yêu cầu, 0 lỗi; phút tệ nhất 1,55 s; lượt chậm nhất 2,21 s; khoảng ngày 0,21 s → đạt.

### Phép thử 2 — Tắt một bản sao API khi có người xem (NHÁP, chưa khóa, chưa đo)

- **Cách đo:** giống đợt 1 (câu 5.1). 30 người xem liên tục; tắt lần lượt một trong hai bản API, xen kẽ "nhẹ nhàng" (được báo trước) và "đột ngột" (giống mất điện). Chờ bản mới sẵn sàng rồi thêm 90 giây mới tắt tiếp.
- **Số lần tắt:** 6 (3 nhẹ nhàng, 3 đột ngột), bằng đợt 1 để so được; kế hoạch ghi 5.

| Tiêu chí | Ngưỡng | Nguồn |
| --- | --- | --- |
| Yêu cầu lỗi trong 2 phút sau khi tắt, **gộp cả 6 lần** | ≤ 1% | Đợt 1, câu 5.1. Đợt 1 tính trên cả buổi đo; đợt này chỉ tính 2 phút sau sự cố, khắt khe hơn |
| Bản mới sẵn sàng | ≤ 60 s ở **từng lần** | Đợt 1, câu 5.1 |

- **Vì sao gộp phần lỗi:** 2 phút với 30 người chỉ có khoảng 120 yêu cầu, nên một lần tắt chỉ cần 2 lỗi đã vượt 1%. Gộp 6 lần có khoảng 720 yêu cầu thì tỉ lệ mới có nghĩa. Bảng kết quả vẫn ghi số lỗi của từng lần.
- **Số đợt 1 tính theo cách này:** 2/723 yêu cầu lỗi (0,28%); bản mới sẵn sàng sau 31–50,6 s; có một yêu cầu treo 90 s.

### Phép thử 3 — Phát hành bản mới khi có 30 người xem

- **Vì sao phải đo lại:** ở đợt 1, lần duy nhất có người xem mà đi tới bước đổi bản lại là lần bị quay về bản cũ. Lần phát hành thành công thì không có người xem.
- **Cách đo:** phát hành thật qua quy trình CI/CD. 30 người xem giả lập có mặt **từ trước khi hệ thống bắt đầu thay bản tới ít nhất 2 phút sau khi phát hành xong**, chọn ngẫu nhiên trong mọi vùng đang có (5 vùng).
- **Số lần:** 3 lần phát hành.
- **Một lần đạt khi có đủ:**

| Tiêu chí | Ngưỡng | Nguồn |
| --- | --- | --- |
| Phát hành thành công | CI/CD báo xong và bản mới đang phục vụ. Bị quay về bản cũ thì lần đó **không đạt**, dù người xem không thấy lỗi | Mới: để không lặp lại nhầm lẫn của đợt 1 |
| Yêu cầu lỗi | 0 trong suốt lần phát hành | Đợt 1, câu 5.2 |
| Thời gian mở cả trang | 95% lượt ≤ 3 s, xét riêng từng phút | Đợt 1 dùng 3 s; lần đó có một phút lên 3,37 s, theo cách chấm này là không đạt |

- **Luôn ghi kèm:** phút tệ nhất và nó rơi vào bước nào, lượt chậm nhất, thời gian từ lúc bắt đầu tới lúc bản mới phục vụ.
- **Giới hạn:** nội dung mỗi lần phát hành khác nhau (sửa ít hay nhiều phần), nên ghi rõ từng lần đã thay những gì.

### Phép thử 4–7

Chưa khóa. Bảng dự kiến nằm trong kế hoạch; tiêu chí, lý do của các ngưỡng mới (5 s, 10 phút) và cách đo phải viết vào đây trước khi đo từng phép.

## 3. Kết quả

### 3.0 Lỗi tìm ra khi chuẩn bị (25/12, trước phép 2)

- **Lỗi:** mỗi bản API tự báo "chưa sẵn sàng" khi kho file (MinIO) hoặc MLflow không trả lời. Hai bản dùng chung hai dịch vụ đó nên sẽ bị rút khỏi phục vụ **cùng lúc**, tức là web ngừng, dù trang dự báo không cần chúng (dữ liệu và model đã ở trong bộ nhớ).
- **Bằng chứng:** đọc mã (`lifecycle.py`, `health.py`) và bài kiểm tra tự động `ServingReadyTests` (trước khi sửa trả 503). **Chưa** tắt MinIO trên hệ thống thật để đo lúc còn lỗi, vì sẽ làm web ngừng.
- **Sửa:** chỉ hỏi model đã nạp và cơ sở dữ liệu. Trang kiểm tra đầy đủ `/health/ready` vẫn báo MinIO, MLflow.
- **Ảnh hưởng tới số đã đo:** phép 1 đo trước khi sửa; thay đổi này không đụng tới cách tính hay tốc độ mở trang.

### 3.1 Phép thử 1 — 60 người cùng xem: **ĐẠT, 5/5 lần** (25/12, 00:04–01:10, cùng một buổi)

| Lần | Giờ | Yêu cầu lỗi | 95% lượt mở trang, phút tệ nhất | Lượt chậm nhất | Khoảng ngày, 95% | CPU node cao nhất | Kết quả |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 00:04–00:16 | 0 / 1.348 | 0,38 s | 1,22 s | 0,17 s | 25% | Đạt |
| 2 | 00:17–00:30 | 0 / 1.350 | 0,41 s | 0,65 s | 0,15 s | 24% | Đạt |
| 3 | 00:31–00:43 | 0 / 1.348 | 0,37 s | 1,28 s | 0,15 s | 24% | Đạt |
| 4 | 00:44–00:57 | 0 / 1.350 | 0,41 s | 1,20 s | 0,17 s | 24% | Đạt |
| 5 | 00:58–01:10 | 0 / 1.348 | 0,41 s | 1,24 s | 0,18 s | 24% | Đạt |
| **Ngưỡng** | | ≥ 99% thành công | **≤ 3 s** | chỉ ghi lại | ≤ 1 s | | |

- **Gộp 5 lần:** 6.744 yêu cầu (3.372 lượt mở trang), 0 lỗi, không lượt nào máy đo không mở được. Luôn có 2 bản API sẵn sàng. Không bỏ lần đo nào.
- **So với đợt 1** (15/12, 1 lần, chấm cùng cách): phút tệ nhất 1,55 s → 0,37–0,41 s; lượt chậm nhất 2,21 s → 0,65–1,28 s. Số yêu cầu dữ liệu dự báo mất từ 0,3 s trở lên: 89/674 → 4/674 (đếm ở lần 1).
- **Vì sao nhanh hơn, và không được nói quá:** giữa hai đợt, API được thêm phần giữ kết quả dự báo 30 giây để dùng lại (PR #47) và giữ sẵn model của mọi vùng trong bộ nhớ (PR #50); model của hai vùng cũng đổi sang cách tính mới. Không đo riêng nên không biết mỗi thay đổi góp bao nhiêu.
- **Giới hạn riêng của phép này:** 60 người chỉ xem hai vùng, nên nhiều lượt nhận kết quả đã có sẵn chứ không tính lại từ đầu. Số này nói về lúc nhiều người xem cùng vài vùng, không nói về lúc mỗi người xem một vùng khác nhau.
- **Phiên bản hệ thống:** master `26abd8a`, sau khi đổi khóa (25/12 00:00). Số liệu gốc: `cluster-performance-check/runs/20261225-*-stress` (không vào Git).
