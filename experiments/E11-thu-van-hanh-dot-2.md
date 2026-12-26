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

### Phép thử 2 — Tắt một bản sao API khi có người xem (khóa 25/12 16:24, trước khi đo)

- **Cách đo:** giống đợt 1 (câu 5.1). 30 người xem liên tục; tắt lần lượt một trong hai bản API, xen kẽ "nhẹ nhàng" (được báo trước) và "đột ngột" (giống mất điện). Chờ bản mới sẵn sàng rồi thêm 90 giây mới tắt tiếp.
- **Số lần tắt:** 6 (3 nhẹ nhàng, 3 đột ngột), bằng đợt 1 để so được; kế hoạch ghi 5.

| Tiêu chí | Ngưỡng | Nguồn |
| --- | --- | --- |
| Yêu cầu lỗi trong 2 phút sau khi tắt, **gộp cả 6 lần** | ≤ 1% | Đợt 1, câu 5.1. Đợt 1 tính trên cả buổi đo; đợt này chỉ tính 2 phút sau sự cố, khắt khe hơn |
| Bản mới sẵn sàng | ≤ 60 s ở **từng lần** | Đợt 1, câu 5.1 |

- **Vì sao gộp phần lỗi:** 2 phút với 30 người chỉ có khoảng 120 yêu cầu, nên một lần tắt chỉ cần 2 lỗi đã vượt 1%. Gộp 6 lần có khoảng 720 yêu cầu thì tỉ lệ mới có nghĩa. Bảng kết quả vẫn ghi số lỗi của từng lần.
- **Cách đếm một yêu cầu:** tính vào một lần tắt nếu nó đang chạy dở lúc tắt hoặc bắt đầu trong 2 phút sau đó, kể cả khi nó bị treo rồi mới lỗi sau 2 phút.
- **Số đợt 1 tính theo cách này:** 2/727 yêu cầu lỗi (0,28%); bản mới sẵn sàng sau 31–50,6 s; có một yêu cầu treo 90 s.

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

### Phép thử 4 — Ngắt mạng một bản sao API (khóa 26/12 15:14, trước khi đo)

- **Khác phép 2 ở đâu:** bản API vẫn chạy nhưng không ai liên lạc được với nó. Kubernetes phải tự nhận ra rồi ngừng gửi người xem tới đó.
- **Cách đo:** 30 người xem liên tục. Cắt mọi kết nối vào và ra của một bản API trong 2 phút rồi nối lại; chờ bản đó sẵn sàng rồi thêm 90 giây mới cắt tiếp, đổi bản mỗi lần. Phải cắt được cả kết nối đang mở, không chỉ kết nối mới. Cách cắt cụ thể được thử trên pod nháp và ghi vào đây trước khi đo.
- **Số lần cắt:** 5.

| Tiêu chí | Ngưỡng | Nguồn |
| --- | --- | --- |
| Yêu cầu lỗi trong 2 phút sau khi cắt, gộp cả 5 lần | ≤ 1% | Giữ như phép 2. Cách đếm và lý do gộp giống phép 2 |
| Hệ thống ngừng gửi người xem tới bản bị cắt | ≤ 60 s ở từng lần | Giữ mức 60 s của phép 2: đây là lúc người xem hết bị ảnh hưởng |
| Bản bị cắt sẵn sàng lại sau khi nối mạng | ≤ 60 s ở từng lần | Như trên |

- **Đoán trước:** tiêu chí lỗi có nguy cơ không đạt. Kubernetes hỏi thăm mỗi 5 giây và chỉ rút một bản sau 3 lần hỏng, nên trong khoảng 15–30 giây đầu một nửa yêu cầu vẫn tới bản bị cắt.
- **Cách cắt đã thử trên pod nháp (26/12, 14:54–14:58, chưa phải lần đo):** gắn một container phụ vào mạng của bản API, bỏ mọi gói tin vào và ra (`iptables`), hết giờ thì tự nối lại nên laptop rớt mạng cũng không làm bản đó kẹt. Cắt được cả kết nối đang mở lẫn kết nối mới; pod nháp bị rút sau 18–22 giây.
- **Điều mới biết từ lần thử:** cắt khoảng 60 giây thì Kubernetes tưởng bản đó hỏng và **khởi động lại nó**. Với API thật, bản đó phải nạp lại model sau khi có mạng, nên tiêu chí thứ ba (sẵn sàng lại ≤ 60 giây) cũng có nguy cơ không đạt. Ngưỡng vẫn giữ nguyên như đề xuất ngày 25/12, không nới ra sau khi biết điều này.
- **Cách đếm, ghi trước khi đo:** "ngừng gửi" là lúc Kubernetes bỏ bản đó khỏi danh sách nhận người xem; "sẵn sàng lại" là lúc bản đó được đưa trở lại danh sách. Đồng hồ laptop lệch vài giây so với máy chủ, nên độ lệch được đo và trừ đi ở từng lần cắt.
- **Mức tự dừng của công cụ đo:** bình thường công cụ dừng khi lỗi vượt 5%. Ở phép này lỗi đã được đoán trước nên mức dừng nâng lên 50%, nếu không sẽ không đủ 5 lần cắt. Đây là chốt an toàn, không phải tiêu chí; tiêu chí vẫn là ≤ 1%.
- Mã đo: `results/ops-round2-20261224/thu_4_ngat_mang.py`; mã thử cách cắt: `pod-nhap/thu_cat_mang.py` cùng thư mục.

### Phép thử 5 — Người xem dùng mạng chậm, chập chờn (khóa 26/12 15:14, trước khi đo)

- **Cách đo:** 30 người xem ở mọi vùng, đi qua một chương trình trung gian trên laptop để làm chậm mạng. Không đụng vào hệ thống. Mỗi lần 6 phút:
  - **Phút 1–3, mạng chậm:** thêm 150 ms cho mỗi lượt đi và về, mỗi người tải xuống tối đa 1,6 Mbps, tải lên 750 Kbps. Đây là hồ sơ "Slow 4G" của [Lighthouse](https://github.com/GoogleChrome/lighthouse/blob/main/docs/throttling.md), tương ứng khoảng 25% kết nối 4G chậm nhất.
  - **Phút 4–6, thêm chập chờn:** vẫn chậm như trên, và mỗi phút mất mạng hẳn 5 giây. Con số 5 giây do nhóm tự chọn, không có nguồn.
- **Số lần:** 5.

| Tiêu chí (từng lần) | Ngưỡng | Nguồn |
| --- | --- | --- |
| Yêu cầu thành công, cả 6 phút | ≥ 99% | Cùng mức với phép 1 |
| 95% lượt mở cả trang, từng phút ở phút 1–3 | ≤ 5 s | Mới: 3 s của phép 1, cộng 2 s cho phần mạng chậm |
| Thời gian mở trang ở phút 4–6 | Chỉ ghi, không chấm | Mất mạng 5 giây thì lượt mở trang lúc đó chắc chắn lâu hơn 5 giây, dù hệ thống tốt tới đâu |

- **Cách đếm, ghi trước khi đo:** công cụ mất 1 phút để tăng dần lên 30 người xem, nên 6 phút chấm điểm bắt đầu sau phút đó. Một lượt xem được tính vào phút nó bắt đầu, để lượt bị treo tới sau phút 6 không bị bỏ sót. Trong mỗi phút 4–6, mạng mất ở giây 30–35.
- **Giới hạn:** làm chậm ở mức kết nối, không ở mức gói tin; chưa giả lập gói tin bị mất.
- Mã đo: `results/ops-round2-20261224/thu_5_mang_cham.py`.

### Phép thử 6 — Tắt máy node-03 (đề xuất 25/12, chờ duyệt, chưa đo)

- **Vì sao chọn máy này:** nó chạy Airflow và một bản API. Bản API còn lại, cơ sở dữ liệu và kho tệp ở máy khác, nên web phải tiếp tục chạy.
- **Cách đo:** 30 người xem liên tục. Tắt máy ảo từ OpenStack, giữ tắt 5 phút, bật lại, chờ mọi thứ sẵn sàng rồi thêm 2 phút.
- **Số lần:** 3.

| Tiêu chí | Ngưỡng | Nguồn |
| --- | --- | --- |
| Yêu cầu lỗi trong 2 phút sau khi tắt, gộp cả 3 lần | ≤ 1% | Giữ như phép 2 |
| Web vẫn xem được trong lúc máy tắt, sau 2 phút đầu | 0 yêu cầu lỗi | Mới: khi hệ thống đã biết máy tắt thì không còn lý do để lỗi |
| Mọi thứ sẵn sàng lại sau khi bật máy | ≤ 10 phút ở từng lần | Mới, giải thích ở phép 7 |

- **Đoán trước:** tiêu chí đầu có nguy cơ không đạt nếu máy tắt đột ngột, vì Kubernetes cần một lúc mới coi một máy là đã mất.

### Phép thử 7 — Tắt máy node-01 và node-02 (đề xuất 25/12, chờ duyệt, chưa đo)

- **Biết trước:** node-01 là đường vào duy nhất, node-02 giữ cơ sở dữ liệu và kho tệp duy nhất. Tắt máy nào thì web cũng ngừng. Phép này đo xem hệ thống có **tự** hồi phục không.
- **Điều kiện bắt buộc trước khi đo:** sao lưu cơ sở dữ liệu và kho tệp ra ngoài cụm; đã thử khôi phục được; người dùng đồng ý lại ngay trước khi tắt.
- **Cách đo:** tắt máy ảo từ OpenStack 5 phút rồi bật lại, không sửa gì bằng tay.
- **Số lần:** mỗi máy 1 lần. Quá ít để kết luận chung, chỉ cho biết lần đó diễn ra thế nào.

| Tiêu chí | Ngưỡng | Nguồn |
| --- | --- | --- |
| (a) Web không gián đoạn | 0 yêu cầu lỗi | Biết trước là **không đạt**, vẫn ghi vào bảng |
| (b) Tự chạy lại sau khi bật máy | ≤ 10 phút | Mới: riêng bản API được phép khởi động tối đa 5 phút (60 lần hỏi × 5 giây trong cấu hình), cộng khoảng 5 phút cho máy ảo, Kubernetes và cơ sở dữ liệu |
| (b) Không mất dữ liệu | Số dòng của mọi bảng và danh sách tệp trước và sau giống nhau | Mới |

## 3. Kết quả

### 3.0 Lỗi tìm ra khi chuẩn bị (25/12, trước phép 2)

- **Lỗi:** mỗi bản API tự báo "chưa sẵn sàng" khi kho file (MinIO) hoặc MLflow không trả lời. Hai bản dùng chung hai dịch vụ đó nên sẽ bị rút khỏi phục vụ **cùng lúc**, tức là web ngừng, dù trang dự báo không cần chúng (dữ liệu và model đã ở trong bộ nhớ).
- **Bằng chứng:** đọc mã (`lifecycle.py`, `health.py`) và bài kiểm tra tự động `ServingReadyTests` (trước khi sửa trả 503). **Chưa** tắt MinIO trên hệ thống thật để đo lúc còn lỗi, vì sẽ làm web ngừng.
- **Sửa:** chỉ hỏi model đã nạp và cơ sở dữ liệu. Trang kiểm tra đầy đủ `/health/ready` vẫn báo MinIO, MLflow.
- **Ảnh hưởng tới số đã đo:** phép 1 đo trước khi sửa; thay đổi này không đụng tới cách tính hay tốc độ mở trang.

**Kiểm chứng bản sửa bằng việc thật (25/12, 16:14–16:23).** Đổi khóa MinIO, phải khởi động lại MinIO (khoảng 40 giây), API, MLflow, phần train và Airflow khi có 30 người xem: 0/538 yêu cầu lỗi, phút tệ nhất 2,07 s. Trước bản sửa, MinIO dừng là cả hai bản API bị rút khỏi phục vụ. Đây không phải một phép thử có tiêu chí khóa trước, chỉ ghi lại.

- **Lỗi thao tác trong lúc đó:** bật `APP_ENV=production` cùng lúc làm bản API mới không khởi động được, vì bước chuẩn bị `restore-cache` không được cấp khóa `AWS_*` và tưởng còn khóa mặc định. Trong 4 phút 22 giây chỉ có một bản API phục vụ. Đã tắt riêng chế độ này; cần sửa cấu hình rồi mới bật lại.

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

### 3.2 Phép thử 3 — Phát hành khi có 30 người xem: lần 1 **KHÔNG ĐẠT** (25/12, 15:41–16:03)

Phát hành PR #63 (run 192, thay cả API và hai phần train), 30 người xem ở cả 5 vùng.

| Tiêu chí | Kết quả | Ngưỡng | |
| --- | --- | --- | --- |
| Phát hành thành công | Bản mới phục vụ từ 15:53:38, CI/CD xong 16:01, không quay về bản cũ | Thành công | Đạt |
| Yêu cầu lỗi | 0 / 1.351 | 0 | Đạt |
| 95% lượt mở trang, phút tệ nhất | **3,46 s** (phút 15:58) | ≤ 3 s | **Không đạt** |

- **22 trong 23 phút đạt**; phút tệ thứ hai là 2,32 s, ngay sau khi chuyển người xem (15:54). Lượt chậm nhất 3,47 s. Luôn có ít nhất 2 bản API sẵn sàng.
- **Mốc thời gian:** gộp 15:40:53 → bắt đầu đưa lên 15:49 → bản mới sẵn sàng 15:51:48 → chuyển người xem 15:53:38 → tắt xong bản cũ 15:58:39 → xong 16:01. Từ lúc gộp tới lúc bản mới phục vụ: 12 phút 45 giây.
- **Vì sao phút 15:58 chậm:** ba yêu cầu mất 2,7–3,1 s. Hai trong số đó trùng lúc CI/CD kiểm tra lần cuối và bắt chính bản API đang phục vụ tính báo cáo Model Quality (mất 2,8 s ở một vùng). Yêu cầu còn lại (15:58:28, Hồ Chí Minh) xảy ra trước đó, chưa rõ nguyên nhân.
- **Lưu ý khi đọc:** mỗi phút chỉ có 30 lượt, nên hai lượt chậm là đủ làm phút đó vượt ngưỡng. Ngưỡng đã khóa trước khi đo nên giữ nguyên kết quả không đạt.
- **So với đợt 1** (15/12, chấm cùng cách): đợt 1 có phút 3,80 s và 3,12 s, rồi bị quay về bản cũ.
- **Đã sửa (25/12, chưa đo lại):** lần kiểm cuối của CI/CD chỉ kiểm dự báo của mọi vùng, không tính Model Quality nữa. Bản phát hành vẫn được kiểm đầy đủ hai lần: trước khi chuyển người xem sang và ngay sau khi chuyển.
- **Đo lại thế nào (viết trước khi đo):** cần **3 lần phát hành mới** sau khi sửa, cùng tiêu chí, cả ba đều phải đạt. Lần 1 giữ làm số "trước khi sửa". Lần phát hành bản sửa này là lần thứ nhất trong ba lần đó.
- Số liệu gốc: `cluster-performance-check/runs/20261225-153923-release`.

### 3.3 Phép thử 2 — Tắt một bản API khi có 30 người xem: **ĐẠT** (25/12, 16:27–16:44, 6 lần tắt)

| Tiêu chí | Kết quả | Ngưỡng | |
| --- | --- | --- | --- |
| Yêu cầu lỗi trong 2 phút sau khi tắt, gộp 6 lần | 0 / 727 (0%) | ≤ 1% | Đạt |
| Bản mới sẵn sàng, lần chậm nhất | **59,6 s** | ≤ 60 s từng lần | Đạt, sát ngưỡng |

| Lần | Kiểu tắt | Lúc | Sẵn sàng sau | Lỗi / yêu cầu | Yêu cầu chậm nhất |
| --- | --- | --- | --- | --- | --- |
| 1 | Báo trước | 16:29:07 | 57,9 s | 0 / 121 | 0,58 s |
| 2 | Đột ngột | 16:31:37 | 42,3 s | 0 / 121 | 0,47 s |
| 3 | Báo trước | 16:33:52 | 58,9 s | 0 / 121 | 1,11 s |
| 4 | Đột ngột | 16:36:26 | 39,3 s | 0 / 121 | 0,93 s |
| 5 | Báo trước | 16:38:37 | 59,6 s | 0 / 121 | 0,43 s |
| 6 | Đột ngột | 16:41:08 | 41,7 s | 0 / 122 | 0,73 s |

- Cả buổi đo: 0/976 yêu cầu lỗi.
- **So với đợt 1** (cùng cách chấm): lỗi 2/727 → 0/727, không còn yêu cầu treo 90 s. Nhưng **bản mới sẵn sàng chậm hơn**: báo trước 46–51 s → 58–60 s, đột ngột 31–36 s → 39–42 s. Chưa đo riêng nguyên nhân.
- **Đối chiếu với giờ do Kubernetes ghi:** lần 5 là 58 s, lần 6 là 41 s. Công cụ đo lệch 1–2 giây, nên các lần báo trước chỉ cách ngưỡng khoảng 1–2 giây; không nên coi là còn dư.
- **Thời gian đi đâu (lần 5, 58 s):** 17 s chờ bản cũ tắt hẳn (mỗi máy chỉ chứa một bản API), 20 s chuẩn bị (trong đó 14 s tải file từ kho), 21 s khởi động và nạp model.
- **Lưu ý khi đọc:** người xem chỉ mở 2 vùng (Glasgow, Minneapolis) như đợt 1. Đây là tắt một bản sao, chưa phải tắt cả máy chủ.
- **Cách tắt:** `results/ops-round2-20261224/tat_ban_sao.py` tự gửi lệnh tắt khi công cụ đo báo tới lượt; đợt 1 dán lệnh tay. Số liệu gốc: `cluster-performance-check/runs/20261225-162704-podkill`.

### 3.4 Phép thử 3 — lần 2, tức lần thứ nhất sau khi sửa: **KHÔNG ĐẠT** (25/12, 17:01–17:15)

Phát hành PR #64 (run 194), 30 người xem ở cả 5 vùng.

| Tiêu chí | Kết quả | Ngưỡng | |
| --- | --- | --- | --- |
| Phát hành thành công | **Thất bại** ở bước kiểm tra ngay sau khi chuyển người xem; phải quay về bản cũ | Thành công | **Không đạt** |
| Yêu cầu lỗi | 0 / 823 (đo tới 17:14:53) | 0 | Đạt trong phần đo được |
| 95% lượt mở trang, phút tệ nhất | **5,75 s** (phút 17:05); phút 17:14 là 4,92 s | ≤ 3 s | **Không đạt** |

- **Vì sao phát hành thất bại:** ngay sau khi chuyển người xem, CI/CD bắt bản đang phục vụ tính Model Quality. Bản đó đang bận trả lời người xem nên từ chối (mã 503), và CI/CD coi là bản hỏng. PR #64 chỉ làm nhẹ lần kiểm **cuối**, chưa đụng lần kiểm này.
- **Vì sao phút 17:14 chậm:** một lượt chờ máy chủ trả lời tới 5,5 s, đúng lúc bản đó tính Model Quality mất 3,6 s (17:14:06–17:14:10). Đây là lần thứ hai thấy cùng một hiện tượng (lần 1: phút 15:58), nên nguyên nhân đã khá chắc.
- **Vì sao phút 17:05 chậm:** do mạng từ laptop đo tới cụm: riêng việc kết nối đã mất tới 4,55 s, trong khi máy chủ trả lời lâu nhất 1,43 s, và lúc đó chưa bắt đầu thay bản nào. Vẫn giữ số này trong bảng; dù bỏ nó đi thì lần này vẫn không đạt.
- **Tự quay về bản cũ cũng không trọn vẹn:** CI/CD bắt đầu quay về lúc 17:14:17 rồi dừng ở bước đầu. Người dùng chạy tiếp bằng đúng công cụ khôi phục của dự án, 17:22–17:27. Trong lúc chờ, người xem vẫn dùng bản mới và web vẫn trả lời; nhưng việc train bị khóa khoảng 17 phút. Khả năng cao là mạng laptop tới cụm chập chờn, vì công cụ đo cũng mất kết nối đúng lúc đó; CI/CD không ghi lại lý do nên chưa chứng minh được.
- **Phần đo bị thiếu:** công cụ đo tự dừng lúc 17:14:53 vì mất kết nối. Đã bật lại 17:15:55–17:16:29, sau khi phát hành đã thất bại, nên không dùng để chấm.
- **Đã sửa (25/12, chưa đo lại):** kiểm nặng chỉ chạy trên bản mới khi chưa có người xem; mọi lần kiểm trên bản đang phục vụ đều nhẹ. Tự quay về thì chờ và thử lại khi đứt kết nối ngắn, và ghi lý do nếu dừng dở. Vì cách sửa đổi tiếp nên **đếm lại từ đầu: cần 3 lần phát hành mới**, cùng tiêu chí.
- Số liệu gốc: `cluster-performance-check/runs/20261225-165927-release`; tách mạng và máy chủ: `results/ops-round2-20261224/tach_mang.py`.

### 3.5 Phép thử 3 — lần 3, tức lần thứ nhất sau bản sửa thứ hai: **KHÔNG ĐẠT** (25/12, 17:44–18:07)

Phát hành PR #65 (run 196, thay cả API và hai phần train, mang theo PR #64), 30 người xem ở cả 5 vùng.

| Tiêu chí | Kết quả | Ngưỡng | |
| --- | --- | --- | --- |
| Phát hành thành công | Bản mới phục vụ từ 17:57:31, CI/CD xong 18:05:32, không quay về bản cũ | Thành công | Đạt |
| Yêu cầu lỗi | 0 / 1.412 | 0 | Đạt |
| 95% lượt mở trang, phút tệ nhất | **10,62 s** (phút 18:03) | ≤ 3 s | **Không đạt** |

- **21 trong 24 phút đạt.** Ba phút vượt ngưỡng: 17:58 (6,21 s), 18:02 (6,35 s), 18:03 (10,62 s). Lượt chậm nhất 10,91 s. Đây là phút tệ nhất trong cả ba lần đo của phép 3.
- **Bản sửa thứ hai có tác dụng với lỗi nó nhắm tới:** kiểm nặng chỉ chạy trên bản mới khi chưa có người xem, và phát hành không còn thất bại. Nhưng nó **không** làm hết chậm.
- **Mốc thời gian:** gộp 17:43:36 → người dùng duyệt 17:50 → bản mới sẵn sàng 17:54:43 → chuyển người xem 17:57:31 → tắt xong bản cũ 18:01 → xong 18:05:32. Luôn có ít nhất 2 bản API sẵn sàng.
- **Vì sao chậm (kết luận đầu tiên, sau đó thấy chưa đủ, xem bên dưới):** trong lúc phát hành, CI/CD theo dõi web bằng cách cứ khoảng 27 giây lại khởi động một chương trình kiểm tra **ngay bên trong một bản API đang phục vụ**, và luôn chọn cùng một bản. Mỗi bản chỉ được dùng một lõi CPU, nên chương trình đó giành CPU với người xem.
  - Từ lúc chuyển người xem, cả 14 yêu cầu mà máy chủ xử lý trên 3 giây đều nằm ở đúng bản bị chọn; bản còn lại không có yêu cầu nào.
  - Bản bị chọn dùng 0,2–0,5 lõi và bị kìm CPU ở 12–46% số chu kỳ trong các phút 17:58–18:04; bản kia khoảng 0,1 lõi và 1–8%. Khi hết kiểm tra, số bị kìm của cả hai về gần 0.
  - Từ 18:06 tới 18:12, không còn kiểm tra: lượt chậm nhất 2,35 s.
  - Vùng Washington bị nặng nhất vì dùng model GRU, tính lâu hơn model cây.
- **Đọc lại hai lần trước:** cách theo dõi này đã có từ trước, nên nó có thể cũng góp phần làm chậm ở lần 1 (mục 3.2) và lần 2 (mục 3.4). Hai mục đó mới chỉ nêu việc tính Model Quality; như vậy là chưa đủ.
- **Tìm thêm tối 25/12, sửa lại phần "vì sao chậm" ở trên:** chương trình theo dõi không phải nguyên nhân duy nhất. Ba thứ khác cộng vào:
  - **Hạ tầng cloud nghẽn.** Trong 17:53–18:05, cả ba máy chủ ảo bị mất 48–57% lượng CPU chúng xin dùng (CPU steal), so với 23–26% ở lần 1 và 30–34% ở lần 2; đây gần mức cao nhất trong 6 ngày. Lần đo này vẫn được tính, vì công cụ đo không hỏng và người dùng thật cũng sẽ gặp như vậy.
  - **Model GRU của vùng Washington chạy lãng phí.** Lúc 18:03 hai người cùng mở Washington, và mọi yêu cầu khác tới bản đó phải chờ chúng xong.
  - **Một trong hai bản mới chưa được làm nóng.** CI/CD kiểm qua địa chỉ chung nên chỉ một bản trả lời; bản kia mất 5,1 giây cho lượt Washington đầu tiên, ngay sau khi chuyển người xem.
- **Đã sửa (25/12, đo trên pod nháp ở mục 3.6, đo khi phát hành thật ở mục 3.7):** chạy chương trình theo dõi ở pod riêng; biên dịch sẵn model GRU; làm nóng cả hai bản mới. Vì cách sửa đổi tiếp nên **đếm lại từ đầu: cần 3 lần phát hành mới**, cùng tiêu chí.
- Số liệu gốc: `cluster-performance-check/runs/20261225-174211-release`; điểm và CPU: `results/ops-round2-20261224/thu-3-lan-3.json`, `thu-3-lan-3-cpu.json`.

### 3.6 Thử bản sửa trên pod nháp (25/12, 20:12–20:47) — không dùng để chấm phép 3

**Cách đo:** một bản sao của API, cùng image và cấu hình, không nhận người xem thật. Người xem giả lập chạy trong cụm. "Diễn lại 18:03" là hai người cùng mở Washington, rồi ba người mở ba vùng khác, khi kết quả lưu tạm 30 giây đã hết hạn.

**Vì sao phải bóp CPU:** tối đo, ba máy chủ mất trung bình 29–45% CPU xin dùng; lúc 17:57–18:05 là 62–76% (cùng cách tính, từng phút). Với một lõi CPU, diễn lại 18:03 bằng mã đang chạy chỉ chậm nhất 1,18 s, tức là không tái hiện được lỗi. Nên đo thêm khi pod chỉ được nửa lõi. Đây là cách làm gần đúng: giới hạn CPU không giống hẳn cloud nghẽn.

**Diễn lại 18:03, nửa lõi CPU, lượt mở chậm nhất (hai lượt đo mỗi ô):**

| Model GRU | Kiểm tra trong bản đang phục vụ | Kiểm tra ở pod riêng |
| --- | --- | --- |
| Mã đang chạy | **17,58 s** và 11,83 s | 6,70 s và 7,05 s |
| Biên dịch sẵn | 2,98 s và 2,43 s | **1,86 s và 1,38 s** |

**30 lượt mở mỗi phút, một lõi CPU, 95% lượt mở trang (hai lượt đo mỗi ô):**

| Model GRU | Không kiểm tra | Kiểm tra trong bản đang phục vụ | Kiểm tra ở pod riêng |
| --- | --- | --- | --- |
| Mã đang chạy | 4,06 s (bản còn nguội) và 0,77 s | 1,20 s và 1,10 s | 0,76 s và 0,92 s |
| Biên dịch sẵn | 0,72 s và 0,72 s | 1,71 s và 1,11 s | 0,86 s và 0,69 s |

- **Cả hai phần sửa đều cần.** Chỉ chuyển chỗ kiểm tra thì vẫn gần 7 s; chỉ sửa model thì sát ngưỡng 3 s. Phần sửa model giúp nhiều hơn khi máy chủ nghẽn.
- Kiểm tra ở pod riêng giảm CPU mà bản API phải dùng từ 28–30 s xuống 9–12 s trong 75 giây đo.
- Số dự báo của model GRU trước và sau khi biên dịch giống hệt nhau (chênh lệch 0,0).
- Pod guard thật kèm container `checks`: kiểm tra được 5 vùng, 0 lỗi; Job tự kết thúc 2,2 s sau guard.
- **Giới hạn:** ít lượt đo; mỗi lượt nửa lõi chỉ có 5 lượt mở phải tính thật, 5 lượt kia lấy kết quả lưu tạm. Chưa đo tác dụng của việc làm nóng cả hai bản khi phát hành thật. Nếu cloud nghẽn nặng hơn nữa thì vẫn có thể vượt 3 s.
- **Lượt bị bỏ:** một lượt lúc 20:33 (mã biên dịch sẵn, kiểm tra ở pod riêng), vì laptop mất kết nối tới cụm; đã đo lại.
- Số liệu gốc: `results/ops-round2-20261224/pod-nhap/` (`so-sanh-*.json`, `chuoi-do.log`, `chuoi-do-2.log`, `guard-that.log`).

### 3.7 Phép thử 3 — lần 1 sau khi đếm lại: **ĐẠT** (25/12, 21:01–21:22)

Phát hành PR #66 (run 198, thay cả API và hai phần train, CD ở chế độ Auto), 30 người xem ở cả 5 vùng.

| Tiêu chí | Kết quả | Ngưỡng | |
| --- | --- | --- | --- |
| Phát hành thành công | Bản mới phục vụ từ 21:14:15, thay bản xong 21:19:03, không quay về bản cũ | Thành công | Đạt |
| Yêu cầu lỗi | 0 / 1.248 | 0 | Đạt |
| 95% lượt mở trang, phút tệ nhất | 1,46 s (phút 21:10, bản mới chưa nhận người xem) | ≤ 3 s | Đạt |

- **21 trong 21 phút đạt.** Lượt chậm nhất 1,55 s. Từ lúc chuyển người xem, phút tệ nhất là 1,39 s (phút 21:19).
- **Mốc thời gian:** gộp 21:01:12 → bắt đầu thay bản 21:08 → hai bản mới sẵn sàng 21:11:51 → chuyển người xem 21:14:15 → tắt hết bản cũ 21:16:57 → xong 21:19:03 → người xem dừng 21:22:20. Luôn có ít nhất 2 bản API sẵn sàng.
- **Bản sửa chạy đúng khi phát hành thật:** chương trình kiểm tra nằm ở container `checks`; cả hai bản mới được kiểm đầy đủ trước khi nhận người xem (`api-preview-1`, `api-preview-2`, mỗi bản 22 yêu cầu, 0 lỗi); 21 lần theo dõi, 0 lỗi. Hai bản đang phục vụ bị kìm CPU trung bình 2–3% số chu kỳ, so với 12–46% ở bản bị chọn trong lần trước.
- **Điều kiện lần này nhẹ hơn lần trước, phải nói rõ khi so sánh:** CPU steal tính trên 12 phút là 25–39%, so với 49–57% ở lần có phút 10,62 s. Mức này tương đương hoặc cao hơn hai lần không đạt đầu tiên (23–26% và 30–34%). Chưa có lần phát hành nào bằng bản sửa trong lúc cloud nghẽn nặng.
- **Chưa kết luận phép 3:** còn **2 lần phát hành mới**, cả ba đều phải đạt.
- Số liệu gốc: `cluster-performance-check/runs/20261225-210010-release`; điểm: `results/ops-round2-20261224/thu-3-lan-4-diem.txt`; biên nhận: `results/git-publish/20261225-separate-checker/receipt/`.

### 3.8 Bật `APP_ENV=production`, và số đo bị chậm vì mạng của máy đo (26/12, 14:31–14:45) — không phải phép thử

Bật chế độ `production` (API từ chối khởi động nếu còn khóa mặc định), thay lần lượt hai bản API tại chỗ, 30 người xem ở cả 5 vùng.

- **Kết quả:** 0/358 yêu cầu lỗi; mỗi bản sẵn sàng lại sau khoảng 1 phút; luôn có ít nhất một bản phục vụ (14:33:38 → 14:36:05). Đây là đổi cấu hình, không phải phát hành, nên **không tính vào phép 3**.
- **Phút tệ nhất là 3,15 s (14:32), xảy ra trước khi lệnh chạy.** Trong lúc thay bản, phút tệ nhất là 2,50 s.
- **Đo lại 4 phút sau đó, không ai chạy lệnh gì (14:40:30–14:44:29):** 0/225 yêu cầu lỗi, phút tệ nhất 2,28 s, lượt chậm nhất 3,11 s. Vậy chậm không phải do chế độ mới.

**Vì sao chậm hơn các lần trước:** hôm nay laptop chạy người xem giả lập dùng một mạng Wi-Fi công cộng đông người. Tách thời gian của từng yêu cầu ra thì thấy rõ:

| 95% nhanh hơn mức này | Phép 1 (25/12, 00:04) | Phép 3 (25/12, 21:01) | Bật `production` (26/12, 14:31) | Đo lại (26/12, 14:40) |
| --- | --- | --- | --- | --- |
| Mở kết nối (chỉ phụ thuộc đường mạng) | 0,016 s | 0,016 s | 0,58 s | 1,08 s |
| Tải nội dung trang chính về | 0,017 s | 0,019 s | 0,30 s | 0,53 s |
| Phút tệ nhất của cả lượt mở trang | 0,38 s | 1,46 s | 3,15 s | 2,28 s |

- **Mạng của máy đo là nguyên nhân chính.** Mở kết nối chậm gấp vài chục lần, trong khi ở phút 14:32 hai bản API gần như rảnh (0,03–0,12 lõi).
- **Cloud cũng nghẽn hơn** (CPU bị lấy lại ở node-01 / 02 / 03 là 31% / 13% / 13%, so với 8% / 5% / 4% lúc đo phép 1). Phần này góp bao nhiêu thì chưa tách được.
- **Việc rút ra:** không chấm phép thử nào khi máy đo dùng mạng công cộng. Trước mỗi phép đo, kiểm thời gian mở kết nối; 95% phải dưới 0,05 s thì mới đo. Hai lượt hôm nay không dùng để chấm phép nào.
- **Giới hạn của phép 1:** năm lần đo đều vào nửa đêm, lúc cloud rảnh; khi ghi vào quyển phải nêu giờ đo.
- Phần trăm CPU trong bảng là trung bình của `node_cpu_seconds_total{mode="steal"}` trên mỗi máy, tính khác với số ở mục 3.5 và 3.7 nên không so trực tiếp được. Số liệu gốc: `cluster-performance-check/runs/20261226-143118-release` và `20261226-144010-release`.
