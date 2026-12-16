# E4 — Hệ thống sẵn sàng, chịu lỗi và chịu tải đến đâu?

> **Cập nhật:** 16/12/2026 · **Trạng thái:** 6.1–6.6 xong: kiểm thử K2 vòng 0 (13–15/12) và vòng 1 (15–16/12) đã chạy trên cụm thật, kết luận ở mục 5; chờ người dùng xác nhận · **Notebook:** [notebooks/E4-san-sang-chiu-loi-chiu-tai.ipynb](notebooks/E4-san-sang-chiu-loi-chiu-tai.ipynb) (dựng bằng `scripts/build_e4_notebook.py`, phần 6.1–6.3)
> **Kết luận ngắn:** phần web và dự báo **sẵn sàng, chịu lỗi và chịu tải đủ cho mục đích của đề tài**. Hệ thống đạt 20/23 câu kiểm thử: 100% thời gian có pod API sẵn sàng trong 7 ngày; mất 1 pod lúc có người xem thì tự lành sau 31–51 s, lỗi 0,2%; 60 người xem p95 ≤ 1,3 s; vùng thật chịu ≥ 300 người; chạy 60 phút không chậm dần; phát hành lúc có 30 người xem không lỗi, phát hành hỏng thì tự quay lại bản cũ. Ba câu còn trượt đều thuộc phần dự báo: 1.1 (model Glasgow kém cách đoán "giờ này tuần trước") và 1.3, 1.4 (cách quyết Drift, xem [E7](E7-drift-k2-1.3-1.4.md)). Điểm yếu còn lại về hạ tầng: DB và kho file chỉ có một bản ở node-02, RAM node sát mức, CD hiểu nhầm 503 "đang bận" là hỏng (V12, V13).

## 1. Vì sao cần thực nghiệm này

GVHD yêu cầu "đánh giá tính sẵn sàng của hệ thống, khả năng chịu lỗi, chịu tải". Ba tính chất được đo như sau:

| Tính chất | Nghĩa bằng lời thường | Chỉ số |
| --- | --- | --- |
| Sẵn sàng (availability) | Người dùng mở web thì dịch vụ có trả lời không | % thời gian hoạt động (uptime); thời gian gián đoạn khi phát hành; tỉ lệ request lỗi |
| Chịu lỗi (fault tolerance) | Một phần hỏng thì cả hệ thống có sập không | Số request mất và thời gian tự phục hồi khi mất một pod; thời gian rollback khi phát hành lỗi |
| Chịu tải (load capacity) | Chịu được bao nhiêu người dùng cùng lúc | Số request/giây tối đa trước khi chậm hoặc lỗi; độ trễ p95 theo mức tải |

Các bước: 6.1 khảo sát (file này, mục 3) → 6.2 đọc lại lịch sử phát hành → 6.3 thêm số đo vào hệ thống (Prometheus/Grafana) → 6.4 kiểm tải → 6.5 kiểm chịu lỗi → 6.6 báo cáo.

## 2. Dữ liệu

Cụm RKE2 thật đang chạy (3 node), đọc ngày 27/11/2026 lúc ~14:00, chỉ đọc (`kubectl get/top/logs`, đọc mã nguồn, API GitHub GET, một request `GET /health/live` thử đường vào). Không đổi gì trên cụm.

## 3. Bước 6.1 — Khảo sát: hệ thống đang được bảo vệ thế nào

### 3.1 Đường đi của một request

```text
Trình duyệt → GitHub Pages (giao diện tĩnh)
           → ngrok miễn phí (HTTPS, *.ngrok-free.app)
           → Nginx trên node-01 (:8080, ngoài Kubernetes)
           → NodePort 30080 (Service traffic-api)
           → 1 trong 2 pod API (api-next, node-02 và node-03)
                ├→ PostgreSQL (1 bản, node-02)
                └→ MinIO (1 bản, node-02) · MLflow (1 bản, node-02)
```

### 3.2 Những gì đã có để chịu lỗi (đọc từ cấu hình thật)

| Cơ chế | Cấu hình thật | Ý nghĩa |
| --- | --- | --- |
| 2 pod API ở 2 node khác nhau | `podAntiAffinity` **bắt buộc** theo `hostname`, chỉ được chạy trên node-02/03 | Hỏng một node thì pod ở node kia vẫn phục vụ |
| Giữ tối thiểu 1 pod | PodDisruptionBudget `api-availability`: `minAvailable 1` | Bảo trì/drain node không được tắt cả hai pod cùng lúc |
| Cập nhật không giảm số pod | `maxUnavailable 0`, `maxSurge 1`, `minReadySeconds 20`; phát hành blue/green (`api` ↔ `api-next`) | Bản mới phải sẵn sàng trước khi bản cũ bị gỡ |
| Kiểm tra sức khỏe | readiness `/health/serving-ready` mỗi 5 s (3 lần lỗi → rút khỏi Service, ≈15 s); liveness `/health/live` mỗi 20 s; startup cho tối đa 300 s | Pod chưa sẵn sàng (đang tải model) không nhận request; pod treo bị khởi động lại |
| Xả request trước khi tắt | `preStop` chạy `backend.app.services.lifecycle`, `terminationGracePeriodSeconds 900` | Request đang chạy được làm xong trước khi pod tắt |
| Chặn quá tải có chủ đích | Dự báo (POST): 120 lần/phút cho mỗi người dùng + IP, đếm trong bộ nhớ từng pod → 429. Đăng nhập: 20/phút. Model Quality: mỗi pod chỉ tính 1 báo cáo một lúc, lượt khác nhận 503 `quality_busy` (từ chối thay vì xếp hàng vô hạn), giữ 4 báo cáo gần nhất | Một người gọi dồn không làm nghẽn cả pod |
| Rollback khi phát hành lỗi | CD Verify lỗi → rollback tự động; Auto bị chặn tới khi phục hồi (xem `docs/guides/CD_MODES.md`) | Đã xảy ra thật: run 122 lỗi ngày 27/11, hệ thống vẫn chạy bản cũ, không downtime |

Tài nguyên lúc khảo sát (gần như không có người dùng): mỗi pod API dùng ≈0,69 GiB RAM / giới hạn 3 GiB, CPU 7m / giới hạn 1 core. Node: CPU 5–11%, RAM node-01 51%, node-02 33%, node-03 50%.

Mỗi pod API chạy **1 tiến trình** Uvicorn (`workers=1`) và **tắt access log**, nên hiện không có bản ghi từng request để tính lưu lượng hay tỉ lệ lỗi.

### 3.3 Bản đồ điểm hỏng đơn lẻ

| Nếu hỏng… | Ảnh hưởng tới người dùng | Tự phục hồi? |
| --- | --- | --- |
| 1 pod API | Không thấy (pod còn lại phục vụ) | Có — Kubernetes tạo lại pod |
| node-03 | Mất 1 pod API (pod còn lại phục vụ); **Airflow dừng** → drift hằng ngày và điều phối train dừng | API: có; Airflow: chỉ khi node trở lại |
| node-02 | **PostgreSQL, MinIO, MLflow dừng** (1 bản, dữ liệu nằm trên ổ của node-02) → đăng nhập, dự báo, train đều lỗi dù 1 pod API còn chạy | Không — chờ node-02 trở lại |
| node-01 | **Mất đường vào** (Nginx + ngrok ở đây); mất control plane (không lên lịch pod mới); mất Prometheus/Grafana | Không |
| Hạ tầng cloud của trường (cả 3 node) | Mất toàn bộ dịch vụ — **đã xảy ra 08/11** | Một phần: sau khi node được reboot, dịch vụ tự lên lại trong ≈ 3 phút |
| ngrok (dịch vụ ngoài hoặc hết hạn mức) | Web không gọi được API | Không — chờ ngrok hoặc sang tháng mới |
| GitHub Pages | Không mở được giao diện (API vẫn chạy) | Phụ thuộc GitHub |
| Máy Windows / Tailscale / runner | Không phát hành được bản mới; **dịch vụ đang chạy không ảnh hưởng** | — |

### 3.4 Hạn mức ngrok — một giới hạn sẵn sàng thật

Gói ngrok miễn phí: **20.000 HTTP request mỗi tháng**, tối đa **4.000 request/phút**, 1 GB truyền dữ liệu/tháng ([ngrok — Free Plan Limits](https://ngrok.com/docs/pricing-limits/free-plan-limits)). Vượt hạn mức tháng thì web mất kết nối API tới chu kỳ sau.

Giao diện tự gọi API định kỳ ở vài chỗ (`frontend/src`): theo dõi training mỗi **2 s** khi tab đang mở (`TrainingMonitor.jsx`), trạng thái lượt train mỗi 4 s (`main.jsx`), Model Quality thử lại sau 30 s. Ước tính: mở tab theo dõi training 1 giờ ≈ 1.800 request ≈ **9% hạn mức tháng**.

Đánh giá: **hiện vẫn dùng được** — ngrok là đường vào từ 08/10 (≈7 tuần), nhật ký không ghi lần nào hết hạn mức; vài người dùng bình thường nằm trong ≈650 request/ngày. Rủi ro khi theo dõi nhiều lượt train dài, khi nhiều người cùng mở web (ngày bảo vệ), và giới hạn 1 GB/tháng với các phản hồi lớn (Model Quality, dự báo; đo kích thước ở 6.4). Đề xuất: giữ ngrok; ở 6.3 giảm tần suất gọi của tab theo dõi training và chỉ gọi khi có lượt train đang chạy; cho Grafana hiện mức request trong tháng so với 20.000 (nếu tách được request từ web với request nội bộ); xem lại mức dùng vài ngày trước bảo vệ. Phương án thay thế lâu dài (chưa làm, người dùng quyết): Cloudflare Tunnel có tên (cần tên miền), Tailscale Funnel (giới hạn băng thông không công bố), ngrok trả phí; Cloudflare Quick Tunnel không hợp (đổi địa chỉ mỗi lần chạy, không cam kết uptime).

Hệ quả cho các bước sau: **kiểm tải không được đi qua ngrok**. Máy phát triển gọi thẳng được vào cụm qua Tailscale: `GET /health/live` tới Nginx node-01 (:8080) → 200 trong 0,036 s, tới NodePort 30080 → 200 trong 0,056 s.

### 3.5 Giám sát hiện có

- Prometheus giữ dữ liệu **7 ngày** (`retention=7d`), nhận mọi ServiceMonitor có nhãn `release=traffic-monitoring` ở mọi namespace → thêm số đo cho API chỉ cần một ServiceMonitor, không cài thêm thành phần.
- Đang thu: node (node-exporter), pod (kubelet, kube-state-metrics), apiserver, CoreDNS, Grafana, Prometheus. **Chưa có**: số đo request của API (độ trễ, lỗi), đầu dò gọi health từ ngoài (blackbox), Alertmanager.
- Prometheus, Grafana nằm trên node-01 → hỏng node-01 thì mất cả giám sát.
- Vì giữ 7 ngày, số uptime/độ trễ cho báo cáo phải được **xuất ra file** trước khi hết hạn.

### 3.6 Dữ liệu lịch sử phát hành (cho 6.2)

GitHub còn giữ **86** báo cáo `delivery-metrics` (10/11–27/11; lúc khảo sát chỉ đọc 3 trang đầu nên đếm nhầm 38); bản cũ hơn đã hết hạn. Đã tải về ở 6.2. Nhiều pod nền (PostgreSQL, MinIO, Prometheus) có lần khởi động lại cách đây ≈19 ngày (≈08/11) → 6.2 đối chiếu nhật ký xem đó có phải một lần gián đoạn.

### 3.7 Đoán trước (để kiểm ở 6.4–6.5)

| Tình huống | Đoán | Lý do |
| --- | --- | --- |
| Xóa 1 pod API có kế hoạch, trong lúc gọi liên tục | 0–1 request lỗi; pod mới sẵn sàng sau 1–3 phút | preStop xả request, pod bị rút khỏi Service ngay khi bắt đầu tắt |
| Pod treo đột ngột (không kịp xả) | Request tới pod đó lỗi/chậm tối đa ≈15 s | readiness lỗi 3 lần × 5 s mới bị rút |
| Phát hành blue/green trong lúc có tải | 0 request lỗi | Service chỉ chuyển khi bản mới đã warm/preview |
| Tải đọc trang dự báo (GET) tăng dần | Bắt đầu chậm ở khoảng 10–30 request/giây cho cả 2 pod | Mỗi pod 1 tiến trình, giới hạn 1 core |
| Một người gọi dự báo (POST) dồn dập | Nhận 429 sau 120 lần/phút mỗi pod — **chặn có chủ đích**, không phải sập | Rate limit trong `predictions.py` |

### 3.8 Ràng buộc an toàn cho 6.4–6.5 (chờ người dùng duyệt)

- Gọi thẳng qua Tailscale, **không qua ngrok**; giờ vắng; tải tăng dần; **dừng ngay** khi lỗi > 1%, p95 > 2 s hoặc CPU node > 80%.
- Chỉ gọi API đọc (GET trang dự báo, cửa sổ dự báo) và health; không gọi train, Activate, xóa. Mọi API trừ health đều cần đăng nhập → cần một **tài khoản thử** do người dùng tạo; token đọc từ biến môi trường, không in ra, không ghi vào Git.
- Xóa pod (6.5) là thay đổi trên cụm → người dùng thực hiện, AI đo. Không thử tắt PostgreSQL/node-02 (đã biết sẽ gián đoạn; ghi là giới hạn ở 3.3).

### 3.9 Kế hoạch 6.4–6.6 theo khung chuẩn (Khối 2 của GVHD, 13/12)

**Yêu cầu.** Note của GVHD có dòng *"xây dựng kịch bản, cải thiện hệ thống"* và *"cài đặt vpn kiểm tải hệ thống"*. Kịch bản chỉ là công cụ: kết quả cần nộp là **hệ thống được cải thiện, chứng minh bằng số đo trước/sau**. Đường vào kiểm tải là Tailscale (một VPN), không qua ngrok.

**Khảo sát lại ngày 13/12 (chỉ đọc).** Mọi số liệu dưới đây đọc từ mã, cụm và Prometheus; số Prometheus là của 7 ngày gần nhất (hết hạn sau 7 ngày).

| Mục | Hiện trạng | Hệ quả cho kế hoạch |
| --- | --- | --- |
| Đường vào | Máy Windows → Tailscale → `mlops-node-01:30080` (NodePort): `/health/live` 0,045 s; `/regions` 0,03–0,07 s. Qua ngrok: 0,26 s | Kiểm tải đi đường này; không tốn hạn mức ngrok |
| API được kiểm | `GET /regions`, `GET /regions/{id}/prediction-window`, `GET /regions/{id}/forecast-dashboard`, `/health/live`: **chỉ đọc**, nhưng hai API dự báo cần đăng nhập. `POST /regions/{id}/predictions` ghi DB (bảng dự báo) và giới hạn 120 lần/phút → **không đưa vào tải** | Cần tài khoản thử (người dùng tạo); đăng nhập 1 lần rồi dùng chung token, vì đăng nhập giới hạn 20 lần/phút |
| Trang dự báo | Mỗi request **tính lại toàn bộ** 24 giờ + 7 ngày (`get_forecast_dashboard`), không lưu kết quả; mỗi pod chỉ tính **1 lượt một lúc** (`serialized`); `PredictionGate`: 1 đang chạy + 8 chờ (≤ 60 s), quá mức trả 503 | Sức chịu tải ≈ 2 pod ÷ thời gian một lượt tính |
| Tài nguyên | 2 pod API (node-02, node-03), mỗi pod `workers=1`, giới hạn **1 CPU / 3 GiB**; node ≈ 4 CPU / 8 GiB; lúc nghỉ: pod 1,4–1,7 GiB, node RAM 46–59% | Tải nặng nhất vẫn chỉ chiếm 1/4 CPU mỗi node; RAM node-03 tối đa ≈ 75% nếu pod lên 3 GiB |
| Chịu lỗi có sẵn | PDB `minAvailable 1`; readiness `/health/serving-ready` 5 s; rolling `maxUnavailable 0`; CD blue/green (`api` ↔ `api-next`, 13/12 bản chạy là `api`) | Không cần thêm PDB; đo xem các cơ chế này giữ được người dùng tới đâu |
| Lưu lượng thật (7 ngày) | Web: **1.765 request**, cao nhất **0,47 request/s** (5 phút); `forecast-dashboard` 74 lần, p95 **2,37 s**; `prediction-window` 347 lần, p95 0,52 s | Lưu lượng hiện gần như chỉ của nhóm; tải mục tiêu phải đặt theo một tình huống cụ thể (dưới) |
| Giám sát | Grafana System Overview đã có: request, p95, % lỗi, request theo nguồn, tài nguyên node. Tải qua Tailscale mang nhãn nguồn `cluster`, tách được với người dùng (`web`) | Đủ bốn tín hiệu vàng, không cần thêm dashboard để bắt đầu |
| Công cụ | k6 **chưa có** trên máy | Bước 6.4a: tải bản chính thức (chờ duyệt) |

**Khung đánh giá.** Bảy tiêu chí lấy từ hai đặc tính của ISO/IEC 25010 (Performance efficiency, Reliability); chỉ số theo SRE (SLI/SLO, bốn tín hiệu vàng: độ trễ, lưu lượng, lỗi, độ đầy) và phương pháp USE cho tài nguyên; kịch bản tải theo sáu kiểu của k6; kịch bản sự cố theo Principles of Chaos và Microsoft Well-Architected (RE:08).

| # | Tiêu chí (ISO/IEC 25010) | Câu hỏi | Chỉ số (SLI) | Đo bằng |
| --- | --- | --- | --- | --- |
| 1 | Time behaviour | Xem dự báo có nhanh không? | p50/p95/p99 độ trễ từng API; lần gọi đầu tách riêng | Smoke, Average-load |
| 2 | Resource utilization | Tốn bao nhiêu? | CPU, RAM pod API và node (USE) | Mọi kịch bản tải |
| 3 | Capacity | Tối đa bao nhiêu lượt xem/giây mà còn đạt ngưỡng? | Lượt xem/giây lớn nhất đạt SLO | Breakpoint |
| 4 | Faultlessness | Lúc bình thường có lỗi không? | % request lỗi (5xx, 503 busy, timeout) | Average-load, Stress, Soak |
| 5 | Availability | Cần là dùng được? | % request thành công | Mọi lần chạy, Spike |
| 6 | Fault tolerance | Có sự cố, người dùng có bị lỗi? | % lỗi trong lúc sự cố | S1, S2 |
| 7 | Recoverability | Bao lâu thì bình thường lại? | Thời gian từ lúc gây sự cố tới khi SLI về mức nền | S1, S2 |

**Mô hình tải.** Một *lượt xem* = người dùng mở trang một vùng: `prediction-window` + `forecast-dashboard`; vùng chọn đều trong 4 vùng đang active; `/regions` mỗi phiên một lần. Tải đặt theo **số lượt xem mỗi giây** (k6 *arrival-rate*): khi hệ thống chậm, tải không tự giảm nên độ trễ đo được không bị đẹp giả.

**Tình huống mục tiêu: buổi bảo vệ.** Lưu lượng thật quá nhỏ để làm mốc, nên lấy tình huống E4 đã nêu là rủi ro thật (mục 3.4): khoảng **30 người** (hội đồng, lớp) cùng mở web trong buổi bảo vệ, mỗi người xem một vùng khoảng mỗi phút.

| Kịch bản (k6) | Hình dạng tải (đề xuất, chốt sau Smoke) | Thời lượng | Lặp |
| --- | --- | --- | --- |
| Smoke | 1 lượt xem mỗi 5 s | 3 phút | 1 |
| Average-load | 0,5 lượt xem/s (30 người × 1 lượt/phút) | 10 phút | **5** (quy ước số đo thời gian) |
| Stress | 1 lượt xem/s (gấp đôi) | 10 phút | 1 |
| Spike | 0,5 → 2 lượt xem/s trong 1 phút (30 người cùng mở) → 0,5 | 5 phút | 1 |
| Breakpoint | Tăng dần từ 0,2 lượt xem/s. Giai đoạn 1: tới lần **đầu vượt SLO** → ghi Capacity. Giai đoạn 2: tăng tiếp tới **ngưỡng an toàn** để xem hệ thống suy giảm ra sao | Tới khi dừng | 1 |
| Soak | 0,5 lượt xem/s | ≥ 1 giờ (2 giờ nếu RAM có xu hướng tăng) | 1 |

**Kịch bản sự cố** (đo trạng thái bình thường → gây sự cố thật → so sánh; luôn chạy cùng Average-load):

| Mã | Sự cố | Thực hiện | Lặp |
| --- | --- | --- | --- |
| S1a | Tắt 1 pod API nhẹ nhàng (như khi pod bị dời sang node khác) | Người dùng chạy lệnh, AI đo | 3 |
| S1b | Tắt 1 pod API đột ngột (như crash) | Người dùng chạy lệnh, AI đo | 3 |
| S2 | Phát hành bản mới khi đang có tải | Dùng **lần phát hành thật** ở vòng cải tiến 1 (đúng cơ chế blue/green của CD) | 1 mỗi lần phát hành |

S1 lặp 3 lần thay vì 5 vì mỗi lần là một thay đổi trên production. Không thử tắt PostgreSQL hoặc node-02 (đã biết sẽ gián đoạn, mục 3.3).

**Ngưỡng đạt (SLO).** Chưa đặt; chốt sau Smoke bằng số nền và lý do ghi rõ, người dùng duyệt (theo SRE: mục tiêu đo bằng percentile, không dùng trung bình).

**Ngưỡng an toàn (tự dừng, đặt rộng hơn SLO):** k6 dừng khi % lỗi > 5% trong 1 phút hoặc p95 > 15 s; AI dừng tay khi một pod API mất Ready, CPU hoặc RAM của node > 85%, hoặc có người dùng thật đang dùng (nguồn `web` tăng). Không chạy khi CD hoặc train đang chạy.

**Đoán trước** (thay dòng "10–30 request/giây" ở mục 3.7, vì khi đó chưa biết trang dự báo tính lần lượt): một lượt tính dashboard mất 0,5–2,4 s tùy vùng (HCM chậm nhất), mỗi pod tính 1 lượt một lúc → cả hệ thống chịu khoảng **1–2 lượt xem/s**; vượt mức đó, request xếp hàng tới 60 s rồi nhận 503 busy. Nếu đúng, tình huống buổi bảo vệ (0,5–2 lượt xem/s) nằm sát giới hạn.

**Quy trình: đo gốc rồi cải tiến theo vòng.**

| Vòng | Nội dung | Phát hành |
| --- | --- | --- |
| 0 (đo gốc) | Mọi kịch bản trên, không sửa gì → bảng 7 tiêu chí, xếp hạng điểm nghẽn | 0 |
| 1 | Một PR gộp các sửa nhắm **tiêu chí khác nhau** (sửa cùng một chỉ số thì có công tắc cấu hình để đo riêng); thử nhanh trên pod nháp; phát hành (đo S2); chạy lại đúng kịch bản cũ | 1 |
| 2 (nếu cần) | Tiêu chí còn chưa đạt hoặc điểm nghẽn mới lộ ra | 1 |

Mỗi cải tiến có đủ: bằng chứng (SLI nào không đạt) → nguyên nhân (USE, Grafana) → các phương án và vì sao chọn → bảng trước/sau. Dừng khi mọi tiêu chí đạt, hoặc phần còn lại không đáng làm (ghi lý do).

**Ứng viên cải tiến (giả thuyết, số đo quyết định):** lưu kết quả dự báo theo vùng + model + giờ (mỗi giờ tính một lần thay vì mỗi request: tiêu chí 1–3); tách phần tính nặng khỏi luồng phục vụ hoặc tăng pod/worker (3); làm nóng model trước khi pod nhận request (7); bộ kịch bản k6 lưu trong repo để kiểm nhanh sau mỗi lần phát hành.

**Các bước.**

| Bước | Việc | Duyệt |
| --- | --- | --- |
| 6.4a | Tải k6 bản chính thức; người dùng tạo tài khoản thử vai trò người dùng (token đọc từ biến môi trường, không ghi vào Git); viết kịch bản k6 trong `experiments/scripts/` | **Kế hoạch này**, tài khoản thử |
| 6.4b | Smoke → số nền → đề xuất SLO | **SLO** |
| 6.4c | Average-load ×5, Stress, Spike, Breakpoint, Soak (giờ vắng) | Giờ chạy |
| 6.5 | S1a, S1b | **Từng lần** |
| 6.6a | Báo cáo vòng 0, đề xuất cải tiến | **Cải tiến** |
| 6.6b | Vòng 1 (2): PR, pod nháp, phát hành + S2, đo lại, bảng trước/sau | **Gộp PR** |
| 6.6c | Kết luận mục 5; mục nghiên cứu hướng frontend trên hệ thống (so sánh, không triển khai) | — |

Kết quả k6 (tóm tắt JSON) lưu ở `outputs/e4/`, hình ở `figures/`; số Prometheus của mỗi lần chạy được xuất ra file ngay (Prometheus chỉ giữ 7 ngày).

**Bảng điều khiển kiểm tải (để người dùng và người khác cùng bấm, cùng xem).** Nằm ở thư mục `cluster-performance-check/` ở gốc dự án, **không đưa lên Git** (chỉ giữ trên máy phát triển, gồm cả k6, tài khoản thử và kết quả các lần chạy; cách dùng trong `README.md` của thư mục đó). Bấm đúp `start.cmd` rồi mở http://127.0.0.1:8765 (chỉ mở trên máy này, không ra ngoài mạng). Số liệu dùng cho khóa luận được chép vào tài liệu này.

Trang viết cho người không chuyên IT: tải tính bằng **số người cùng xem** (một người mở dự báo một vùng mỗi phút, nên số lượt xem mỗi phút = số người; 0,5 lượt xem/giây = 30 người).

| Phần trên trang | Làm gì |
|---|---|
| Câu hỏi chính | "Hệ thống chịu được bao nhiêu người?": số người cao nhất đã thử mà vẫn đạt mục tiêu, giới hạn (số người bắt đầu không đạt, hoặc chạm ngưỡng an toàn), thước số người có mốc web thật đông nhất (≈ 14 người) và buổi bảo vệ (≈ 30 người) |
| Hệ thống lúc này | Một dòng Sẵn sàng / Có cảnh báo / Chưa thử được; mở ra xem từng mục: k6, tài khoản thử, Tailscale, không đang phát hành, 2 pod sẵn sàng, không đang huấn luyện, Prometheus, người dùng web thật, node > 70% |
| Thế nào là "ổn" | Ba mục tiêu (SLO, `core.SLO`): dashboard ≤ 3 s và cửa sổ dự báo ≤ 0,5 s với 95% lượt, ≥ 99% lượt thành công; ghi rõ đang là đề xuất hay đã duyệt |
| Các bài thử | Sáu thẻ theo thứ tự, mỗi thẻ là một câu hỏi bằng lời thường (Smoke → "Cách đo có chạy đúng không?", Breakpoint → "Tối đa bao nhiêu người…?"), số người, thời lượng, mức rủi ro, kết quả lần gần nhất; thẻ nên làm tiếp được đánh dấu |
| Đang chạy | Dòng trạng thái (đang ổn / đang vượt mục tiêu / đang dừng), số người đang giả lập, nút **Dừng ngay**, 4 ô so với mục tiêu, 6 biểu đồ có câu "đọc thế nào" và đường gạch mục tiêu/ngưỡng; chi tiết kỹ thuật và nhật ký k6 thu gọn |
| Tự dừng | Lỗi > 5% trong 1 phút, CPU node > 85% hai lần liền, RAM node > 85%, pod API mất sẵn sàng, hoặc không đọc được Prometheus quá 30 giây. Chỉ dừng vì an toàn mới tính là chạm giới hạn; người dùng bấm dừng thì không |
| Kết quả các lần thử | Mỗi lần một thư mục `cluster-performance-check/runs/<mã>/`: `report.html` (kết luận Đạt/Không đạt lên đầu, rồi máy chủ, biểu đồ, chi tiết kỹ thuật; tự chứa, gửi thẳng cho GVHD), `k6-report.html`, `summary.json`, `series.json`, `meta.json`. File thô `k6.csv`, `k6.log` không đưa vào Git |

Cách tính giới hạn (`core.analyze`): bài thường đạt cả ba mục tiêu trên toàn lượt thì số người cao nhất của bài là "đã thử ổn", không đạt thì là "giới hạn". Bài Breakpoint lấy thời điểm đầu tiên mục tiêu bị vượt **liên tục 15 giây** (một request chậm lẻ không tính), lùi 15 giây vì số đo là cửa sổ trượt 30 giây, rồi đổi ra số người đang giả lập lúc đó.

Mật khẩu tài khoản thử chỉ được đọc từ `cluster-performance-check/test-account.env` và chuyển cho k6 qua biến môi trường; không có trong trang, báo cáo hay log (có kiểm thử trong `cluster-performance-check/tests/`). Đã chạy thử toàn bộ đường đi bằng một k6 giả (không gửi tải) ngày 13/12: tiến độ, tự lưu và báo cáo đều đúng. Smoke thật đầu tiên: run `20261213-163752-smoke` (12 người × 3 phút, 70/70 request đạt, dashboard p95 1,79 s).

**Cập nhật 14–15/12:** kế hoạch này được viết lại thành 23 câu có/không (K2); kết quả vòng 0 ở mục 4.4.

## 4. Kết quả

### 4.1 Bước 6.2 — Lịch sử thật: phát hành, rollback, 7 ngày sẵn sàng

**Dữ liệu:** 86 báo cáo `delivery-metrics` của CI/CD (10/11–27/11, phần GitHub còn giữ) → [`outputs/e4/delivery_runs.csv`](outputs/e4/delivery_runs.csv) bằng [`scripts/e4_delivery_table.py`](scripts/e4_delivery_table.py) (bản gốc tải chỉ đọc vào `results/e4/delivery/`, Git bỏ qua). Prometheus 7 ngày (20/11–27/11, kube-state-metrics: pod/node Ready, mẫu 10–30 s) → [`outputs/e4/availability_7d.json`](outputs/e4/availability_7d.json), [`outputs/e4/api_ready_timeline.csv`](outputs/e4/api_ready_timeline.csv) bằng [`scripts/e4_prometheus_availability.py`](scripts/e4_prometheus_availability.py).

| Chỉ số | Kết quả | Ghi chú |
| --- | --- | --- |
| Số lần triển khai thật lên cụm | 23 (21 thành công, 2 tự rollback) | Thêm 5 lượt "không có gì đổi" không đụng cụm; 58 lượt PR/kiểm thử |
| Tỉ lệ phát hành lỗi | 2/23 ≈ **9%** | Cả hai ngày 19/11; các lần dừng **trước** khi đụng cụm (19/11 lệnh pod quá thời gian, 27/11 thiếu đĩa) không gây gián đoạn |
| Đẩy mã → bản mới chạy thật | trung vị **17,8 phút**; trung bình 24,5 ± 20,3; 14,2–106,1 | Lệch phải: 106 phút (đổi runtime 10/11) và 38 phút (27/11, gồm chờ dọn đĩa) |
| Phần triển khai trên cụm | **9,7 ± 1,8 phút** (6,8–13,7) | Ổn định |
| Pha chuyển người dùng (`promote`) | **19 ± 7 giây** (10–31) | Trước đó ≈ 4 phút dựng bản mới song song; sau đó ≈ 3,9 phút bản cũ xả request rồi tắt |
| Lỗi → rollback xong | **7,7** và **5,8 phút** | Tự động; nhật ký ghi "rollback an toàn" |
| Pod API Ready (7 ngày, 10.080 phút) | **≥ 2 suốt 100%**, min = 2 (kiểm lại ở mẫu 15 s) | 9 lần triển khai trong cửa sổ: số pod lên 3–4 (≈ 35 phút) vì bản mới dựng trước khi tắt bản cũ |
| PostgreSQL, MinIO, MLflow, Airflow, 3 node | **100%** Ready, 0 lần pod khởi động lại | Tuần ít sự cố |
| Lần mất toàn bộ gần nhất | **Sự cố 08/11**: cloud của trường gặp sự cố, các node lỗi, người dùng reboot cả 3 node (12:32–12:34) | Sau reboot, Kubernetes **tự** đưa dịch vụ lên lại: PostgreSQL/MinIO chạy ≈ 3 phút sau node đầu tiên (12:35:30), không thao tác pod bằng tay. Thời lượng gián đoạn **không đo được** (chưa có đầu dò ngoài). Từ đó cụm chạy liên tục ≈ 19 ngày |

![Các pha của một lần triển khai](figures/E4-1-deploy-phases.png)

*Đọc hình:* chỉ thanh cam (≈ 19 s) là lúc người dùng được chuyển sang bản mới; các pha khác chạy song song hoặc sau khi đã chuyển.

![Pod API sẵn sàng trong 7 ngày](figures/E4-2-api-ready-7d.png)

*Đọc hình:* đường nằm ở 2 pod suốt 7 ngày, chỉ vọt lên 3–4 lúc triển khai; không lần nào chạm đường 1 pod.

**Giới hạn của 6.2:** "pod Ready" là có pod sẵn sàng nhận việc, **chưa phải** tỉ lệ request thành công; khoảng hở ngắn hơn chu kỳ ghi (10–30 s) có thể không thấy; 7 ngày là toàn bộ dữ liệu Prometheus giữ; hai lần rollback nằm ngoài 7 ngày nên không đối chiếu được số pod Ready.

### 4.2 Bước 6.3 — Áp dụng: để hệ thống tự đo (nhánh `feat/e4-availability-metrics`, chưa phát hành)

Bước 6.2 cho thấy hai lỗ hổng đo lường: chỉ biết "pod sẵn sàng" chứ không biết request có thành công và nhanh không; lần sự cố 08/11 không đo được thời lượng. Thay đổi:

| Phần | Thay đổi | Vì sao |
| --- | --- | --- |
| Backend | `backend/app/core/metrics.py` + middleware: đếm request, đo thời gian trả lời (histogram 25 ms–30 s), request đang xử lý; nhãn = mẫu route, mã trạng thái, phương thức, nguồn (`web`/`proxy`/`cluster`/`probe`), không lưu IP. Phản hồi "busy" của `PredictionGate` (trả trước router) vẫn mang đúng tên route | Có số độ trễ p50/p95 và tỉ lệ lỗi trên lưu lượng thật |
| Cổng riêng | Pod API phục vụ số đo ở cổng **9464**; đường public chỉ tới cổng 8000 nên `/metrics` không lộ ra ngoài; không đổi manifest pod (PodMonitor dùng `portNumber`) | An toàn, không đụng đường phát hành |
| Prometheus | [`deployment/observability/api-podmonitor.yaml`](../deployment/observability/api-podmonitor.yaml) (mỗi 15 s, cả hai slot blue/green) — người dùng áp dụng một lần sau phát hành | Prometheus thu số đo |
| Grafana | System Overview thêm hàng **Website service**: sẵn sàng 7 ngày, thời gian trả lời 95%, % request lỗi, request từ website trong 24 h so với hạn mức ngrok/ngày; mục thu gọn **Request details** (biểu đồ). Cập nhật Grafana thật sau khi người dùng xem bản xem trước | Trực quan cho người không chuyên |
| Giao diện | Tab theo dõi training gọi API mỗi **5 s khi có lượt train** (trước: 2 s), **20 s khi không có**, và làm mới ngay khi bấm Train/Retrain | 1 giờ theo dõi: 720 request thay vì 1.800 (−60%) |
| Thư viện | `prometheus-client==0.26.0` (ngày phát hành 24/07/2026) | Thư viện chuẩn của Prometheus |

Không đổi: số pod, PDB, anti-affinity, blue/green, rate limit, `PredictionGate`, mô hình, dữ liệu. Không có migration.

Phát hiện khi đọc mã (dùng cho 6.4): mỗi pod chỉ chạy **1 lượt dự báo tại một thời điểm** (khóa `serialized`), `PredictionGate` cho tối đa 1 đang chạy + 8 chờ (chờ tối đa 60 s), quá mức trả **503 busy** ngay — cơ chế tự bảo vệ khi quá tải. Khả năng chịu tải của trang dự báo vì vậy bị giới hạn bởi thời gian một lượt dự báo × 2 pod.

### 4.3 Sự cố thật khi phát hành 6.3 (27/11) — chịu lỗi được kiểm chứng ngoài ý muốn

Bản 6.3 (PR #35, `3ec28f2`) thêm một thư viện nên phải dựng lại mọi image. Diễn biến (giờ VN):

| Giờ | Sự kiện |
| --- | --- |
| 14:59–15:12 | CI đạt (dựng lại 4 image) |
| 15:14 | Dựng API bản mới: node-03 kéo image (0,52 GiB nén) ≈ 2 phút; **node-02 kéo > 10 phút** |
| 15:25 | Rollout quá hạn 600 s → engine **tự rollback**: thu bản mới, giữ bản cũ |
| 15:25–15:41 | Pod mới trên node-02 chờ hết thời gian tắt 900 s (preStop lỗi) → lease guard 2400 s hết trước khi engine ghi xong → CD **chặn**, `recovery_required` |
| 15:55–16:16 | Kiểm chỉ đọc: tài nguyên duy nhất đã patch (slot `api`) **trùng 100% spec trước phát hành**; phát hiện engine đã **tạm dừng 2 DAG** (training, drift) và chưa bật lại → người dùng bật lại; công cụ mới `scripts/cicd/recover_lease_lost.py` chứng minh trạng thái rồi nhả chốt CD |
| 16:10 | Người dùng kéo trước image tree (node-02), neural (node-03) |
| 16:18–16:31 | Chạy lại (Manual): CI ≈ 3 phút, pod API mới sẵn sàng sau ≈ 4 phút, **đạt** |

**Người dùng không bị gián đoạn lúc nào**: Service luôn trỏ về 2 pod bản cũ, health 200 suốt sự cố. Thời gian từ lỗi đầu tiên tới bản mới chạy: ≈ 66 phút, phần lớn là chờ (lease, kiểm chứng, thao tác người).

Bài học cho hệ thống: (1) mạng node-02 chậm là giới hạn hạ tầng — bản đổi thư viện nên kéo trước image; (2) khi rollback bị ngắt, DAG có thể bị bỏ ở trạng thái tạm dừng — phải kiểm DAG sau mọi sự cố CD; (3) chuỗi "rollout timeout 600 s + grace 900 s" có thể vượt lease 2400 s — đề xuất xem lại (chưa đổi). Hướng dẫn phục hồi: `docs/guides/CD_MODES.md`, mục "Lease hết hạn giữa lúc rollback".

Sau phát hành, kiểm sau CD phát hiện nhãn route bị sai (FastAPI giữ router lồng nhau nên `route.path` chỉ là phần tương đối, có route ra `""` → "unmatched"); đã sửa bằng mẫu route đầy đủ từ OpenAPI của app (test tái hiện đúng lỗi) — chờ phát hành.

### 4.4 Kết quả vòng 0: kiểm thử K2 (23 câu có/không, 13–15/12)

Từ ghi chú của GVHD ("xây dựng kịch bản, cải thiện hệ thống"), kế hoạch 3.9 được viết lại thành **23 câu có/không** theo 7 tính chất (đúng, nhanh, chịu tải, sẵn sàng, chịu lỗi, quan sát được, bảo trì được), gom 4 khối. Mỗi câu có tiêu chí ghi **trước** khi đo; đo trên cụm thật (Tailscale, vùng Glasgow + Minneapolis) hoặc phát lại dữ liệu quá khứ. Tiêu chí và cách chấm nằm trong bảng điều khiển (`cluster-performance-check/app/plan.py`); kết quả từng lần ở `cluster-performance-check/runs/<mã>/`; phần phát lại ở `scripts/k2b3_*.py` và `outputs/k2b3/`.

| Câu | Tính chất | Câu hỏi (rút gọn) | Tiêu chí | Kết quả vòng 0 | |
| --- | --- | --- | --- | --- | --- |
| 2.1 | Nhanh | Lúc vắng, trang có nhanh? | Dự báo ≤ 1 s, tổng quan ≤ 3 s (p95) | 0,23 s / 1,35 s, 100% (6 người) | ✅ |
| 3.1 | Chịu tải | 30 người (buổi bảo vệ) | Như 2.1, ≥ 99% thành công | Trung vị 3 lần: 0,2 s / 1,1 s, 100% | ✅ |
| 3.2 | Chịu tải | 60 người | Như 3.1 | 0,21 s / 1,26 s, 100% của 1.348 lượt; CPU node 27% | ✅ |
| 3.3 | Chịu tải | Tăng vọt 30 → 120 người | Không sập; quá tải chỉ báo "đang bận" | 0 lỗi, 0 "đang bận", 2/2 pod sẵn sàng | ✅ |
| 3.4 | Chịu tải | Tối đa bao nhiêu người? | ≥ 60 | Vùng thật: ≥ 300 (11/11 bậc). Cả 4 vùng: 75 (V7: 844 lần nạp model, RAM pod 2,84/3 GiB) | ✅ |
| 3.5 | Chịu tải | 60 phút liên tục | Cuối ≤ 1,5 × đầu; RAM tăng ≤ 0,3 GiB | 3.644 lượt, 100%; p95 1,15 → 1,11 s; RAM 2,38 → 2,25 GiB | ✅ |
| 4.1 | Sẵn sàng | Web mở được ≥ 99,5% thời gian? | Số đã ghi ≥ 7 ngày | 100%, 7,0 ngày, 0 phút mất | ✅ |
| 5.1 | Chịu lỗi | Tắt 1 pod lúc có người xem | Lỗi ≤ 1%, tự lành ≤ 60 s | 6 lần: pod mới sẵn sàng sau 31–51 s; lỗi 2/1.014 lượt = 0,2% (một lỗi kết nối kéo dài 21 s, một lượt chờ 90 s: V8) | ✅ |
| 6.1 | Quan sát được | Máy chủ hỏng, Grafana thấy ngay? | Thấy ngay | Có (Platform readiness, Prediction API, Services), trễ ≈ 10 s | ✅ |
| 5.3 | Chịu lỗi | Tải lên dữ liệu xấu | Bị chặn, lý do rõ | 6/6 file bị chặn đúng lý do | ✅ |
| 1.1 | Đúng | Model thắng cách đoán "giờ này tuần trước"? | Sai ít hơn rõ ràng | Glasgow: **kém 36%** trên phần test, 72% trên 28 ngày sau train; Minneapolis tốt hơn 39% | ❌ |
| 1.2 | Đúng | Dao động bình thường: để yên? | Báo ≤ 5% | 0% / 1,7% | ✅ |
| 1.3 | Đúng | Đổi nhẹ ±10%: chưa train lại? | Báo ≤ 10% | I‑94 −10%: báo 23,4%; theo đáp án E3 chỉ 2/26 lần báo đầu là retrain đáng làm | ❌ |
| 1.4 | Đúng | Đổi mạnh đột ngột: phát hiện nhanh? | ≥ 90% mốc trong 7 ngày | −30%: 76,5% / 56,9%; −50%: 88,2% / 60,8% (thiếu 1 giờ là bỏ qua cả tuần: V10) | ❌ |
| 1.5 | Đúng | Đổi từ từ: vẫn phát hiện? | ≥ 90% trước C + 63 ngày | 100% / 94,1% | ✅ |
| 1.6 | Đúng | COVID ở Glasgow | Báo trước 30/03/2020 | 3/3 cảm biến báo 24–28/03, 0 lần báo trước phong tỏa | ✅ |
| 1.7 | Đúng | Mất dữ liệu nhiều ngày: không báo nhầm? | ≤ mức bình thường + 5 điểm | Không báo nhầm | ✅ |
| 1.8 | Đúng | Model mới chỉ dùng khi tốt hơn? | Có so sánh trước khi thay | Activate đổi ngay, không so sánh | ❌ |
| 1.9 | Đúng | Model mới tệ: quay lại nhanh? | Quay lại được, nhanh | Activate lại v1 có hiệu lực ở lượt xem kế tiếp (pod nạp lại model khi có yêu cầu) | ✅ |
| 6.2 | Quan sát được | Train hỏng: admin thấy lý do? | Lý do rõ | Training Monitor trống sau Dismiss; câu báo chung chung (V11) | ❌ |
| 2.2, 5.2, 7.1 | Nhanh / chịu lỗi / bảo trì | Lần mở đầu sau phát hành; phát hành lúc có người xem; thời gian sửa → lên hệ thống | — | Đo ở lần phát hành bản sửa (khối 4) | — |

**Tổng: 20/23 câu đã đo, 15 đạt, 5 không đạt** (1.1, 1.3, 1.4, 1.8, 6.2).

**Bản sửa (PR #43, phát hành 16/12 09:00, run 147)** nhắm 5 câu không đạt cùng V8, V10, V11; kiểm lại bằng đúng cách đo trên ở mục 4.5:

| Câu / vấn đề | Sửa | Đã kiểm trước phát hành |
| --- | --- | --- |
| 1.4, V10 | Kiểm Drift khi có ≥ 90% số giờ (151/168) thay vì đủ 168; câu Skipped nói có bao nhiêu giờ, cần bao nhiêu | Phát lại: bị bỏ qua 20,7% → 8,3% (Glasgow), 42,6% → 9,6% (I‑94); −30% phát hiện trong 7 ngày 82,4% / 86,3%; báo nhầm không đổi. E3 chấm lại: ngưỡng 1,0 vẫn đúng (E3 mục 4.5) |
| 1.3 | Không sửa (giữ ngưỡng E3). Lần báo thừa chỉ tạo model ứng viên, và Activate giờ có so sánh | `outputs/k2b3/q13_truth.json` |
| 1.8 | Activate chấm model mới và model đang chạy trên cùng 1 tuần sau mốc train của cả hai; kém hơn hoặc không so được thì hỏi lại | Test backend + trình duyệt |
| 1.1 | Lúc lưu model, chấm cách đoán "tuần trước" trên đúng phần test; bảng Models gắn nhãn "Worse than last week". Model chưa đổi (cây có số xe giờ trước cần GVHD duyệt) | Glasgow v1: 37,81 so với 27,73 (kém 36%), khớp số đo 1.1 |
| 6.2, V11 | Training Monitor có lịch sử 10 lượt gần nhất (giữ sau Dismiss), mỗi lỗi có "Why / What to do" từ dữ liệu lỗi đã lưu | Đúng với các lượt hỏng thật của Hà Nội, Hồ Chí Minh |
| V8 | Trang bỏ cuộc sau 30 s và gửi lại 1 lần với yêu cầu chỉ đọc khi lỗi mạng | Test với fetch giả |

### 4.5 Kết quả vòng 1: phát hành bản sửa và đo lại (15–16/12)

**Khối 4: đo trong lượt phát hành PR #43.** Gộp 15/12 23:23:55 (master `3c94a6e`). Máy đo k6 trên laptop qua Tailscale, 30 người giả lập (0,5 lượt xem/s) cả 4 vùng; kết quả ở `cluster-performance-check/runs/<mã>/`.

| Lần | Lúc | Có tải | CD làm tới đâu | Kết quả cho người xem |
| --- | --- | --- | --- | --- |
| 1 | 15/12 23:30–23:32 | Có, từ trước khi gộp (`20261215-232023-release`) | Dừng ở bước kiểm RAM: node-03 còn 2.693 MiB < ≈ 3.344 MiB slot mới cần (pod API phình 1,14 → 2,36 GiB sau 13 phút có tải). Không đổi gì trên cụm | 769 s, 0 lỗi |
| 2 | 15/12 23:47 – 16/12 00:05 (Manual) | Có, bắt đầu sau bước kiểm RAM (`20261215-235102-release`) | Dựng slot mới → chuyển người xem sang (23:52:58) → Verify đạt → tắt slot cũ → Verify cuối gặp `model-quality` trả 503 "đang bận" → **tự quay lại bản cũ** (rollback 23:58:43 → 00:04:53) | 897 s, 0 lỗi k6, 0 lỗi 5xx, luôn ≥ 2 pod sẵn sàng; p95 tổng quan đỉnh 3,37 s ≈ 1 phút lúc sang pod mới, nền 1,4–2,0 s; cửa sổ dự báo đỉnh 0,97 s |
| 3 | 16/12 08:40–09:01 (Manual) | Không | Đạt toàn bộ; Pages phát hành 09:00:51; 2 pod mới 10/10 file backend khớp master, log 0 lỗi | Smoke sau phát hành (`20261216-090036-smoke`, 12 người, 4 vùng): 0/70 lỗi |

Trước lần 2, hai pod API được khởi động lại lần lượt (người dùng duyệt, luôn còn 1 pod phục vụ) để lấy lại RAM.

| Câu | Tiêu chí | Kết quả | |
| --- | --- | --- | --- |
| 2.2 | Lần mở đầu sau phát hành không chậm hẳn | Lần mở đầu mỗi vùng trên pod mới (lần 3): tổng quan 0,74–2,00 s, cửa sổ dự báo 0,16–0,27 s; Smoke trên bản cũ (13/12): p95 tổng quan 1,78 s, cửa sổ 0,16 s. Khi phát hành lúc có 30 người xem (lần 2): p95 tổng quan lên 3,37 s trong ≈ 1 phút | ✅ |
| 5.2 | Phát hành lúc có người xem: không lỗi | Lần 2: 0 lỗi suốt lúc đổi slot, tắt slot cũ và quay lại bản cũ | ✅ |
| 7.1 | Có số đo thời gian; quay lại được | Lên hệ thống ≈ 21 phút (run bắt đầu 08:40:10 → bản mới phục vụ 09:00:13, Pages 09:00:51; gồm ≈ 1 phút chờ duyệt; bước deploy 14 phút 44 s). Quay lại: CD tự quay lại bản cũ thật ở lần 2, ≈ 6 phút, 0 lỗi. Tính từ lúc gộp thì 9,5 giờ vì 2 lần CD tự chặn và 1 đêm nghỉ | ✅ |

**Đo lại 5 câu không đạt (cùng cách đo vòng 0, trên mã production `3c94a6e`).** Phát lại Drift chạy lại với cấu hình đọc từ pod production (151 giờ, ngưỡng 1,0, cửa sổ 7 ngày, tham chiếu 30 ngày); cách tính kiểm lại bằng tệp 168 giờ, ra đúng các số vòng 0.

| Câu | Tiêu chí | Vòng 0 | Vòng 1 | |
| --- | --- | --- | --- | --- |
| 1.1 | Model thắng cách đoán "giờ này tuần trước" | Glasgow kém 36% (test), 72% (28 ngày sau train) | Không đổi (model không đổi). Hệ thống nay ghi và gắn nhãn "Worse than last week" khi đăng ký model mới; các model đã có trước 16/12 chưa có dấu này | ❌ |
| 1.3 | Đổi nhẹ ±10%: báo ≤ 10% | I‑94 −10%: 23,4% | 21,5% (Glasgow 1,0%). Báo thừa chỉ tạo model ứng viên; Activate nay so sánh trước (1.8) | ❌ |
| 1.4 | Giảm mạnh: ≥ 90% phát hiện trong 7 ngày | −30%: 76,5% / 56,9%; −50%: 88,2% / 60,8% | −30%: 82,4% / 86,3%; −50%: 100% / 86,3% (Glasgow / I‑94). Lần kiểm bị bỏ qua 20,7% → 8,3% và 42,6% → 9,6% | ❌ |
| 1.8 | Có so sánh trước khi thay | Activate đổi ngay | Người dùng bấm Activate `model_v2` Glasgow: hộp hỏi lại "model_v2 is worse than the serving model", 78,2 so với 76,5 trên 168 giờ chung (kém 2,1%), kém cách đoán tuần trước 184%; nút mặc định "Keep current model"; model đang dùng không đổi | ✅ |
| 6.2 | Lý do rõ | Training Monitor trống sau Dismiss; câu báo chung chung | Bảng "Recent training runs" (Hà Nội, Hồ Chí Minh) có Why / What to do cho mọi lượt hỏng/dừng, khớp nguyên nhân đã chẩn đoán (khoảng train ngoài dữ liệu; Kaggle mất kết nối lúc dọn). Còn 1 câu mơ hồ ("execution validation during execution") và tên tệp/dòng mã hơi kỹ thuật | ✅ |

**Tổng sau vòng 1: 23/23 câu đã đo, 20 đạt, 3 không đạt** (1.1, 1.3, 1.4). Vòng 0: 15/20 đạt.

**Phát hiện mới trong lượt phát hành (sửa ở PR sau):**
- **V12**: bước kiểm RAM của CD so RAM trống thật của node; pod API phình theo lượng xem nên sau một lúc đông người, CD từ chối phát hành. Ngay cả lúc vắng, node-03 chỉ dư ≈ 200–800 MiB.
- **V13**: bước Verify của CD coi mọi 503 là hỏng, trong khi `model-quality` cố ý trả 503 "đang bận" khi bộ dự báo đang phục vụ → lúc có người xem, bản mới đúng vẫn bị quay lại.
- Ba câu còn ❌ cần đổi model hoặc đổi cách quyết Drift, không phải sửa nhỏ: 1.1 (cây có số xe giờ trước, để sau), 1.3 và 1.4 (giữ ngưỡng PSI 1,0 theo E3; 1.4 tốt lên rõ nhờ V10).
- **Sau vòng 1 (16/12):** thực nghiệm [E7](E7-drift-k2-1.3-1.4.md) thử 5 cách quyết Drift, quét ngưỡng và 16 tổ hợp cửa sổ/số giờ: không cách nào đạt cả 1.3 lẫn 1.4. Hạ số giờ tối thiểu 151 → 126 làm I‑94 đạt 1.4 (−30%: 90%, −50%: 92%), Glasgow −30% lên 88% (còn thiếu 1 model), báo nhầm không đổi. Đã áp dụng trên nhánh, chưa phát hành; bảng trên giữ số đo trên production (151 giờ).

## 5. Kết luận và đề xuất

**Trả lời câu hỏi của E4** (số đo ở mục 4.4–4.5, đo trên cụm thật qua Tailscale, vùng Glasgow + Minneapolis):

| Tính chất | Trả lời | Bằng chứng chính |
| --- | --- | --- |
| Sẵn sàng | **Có.** Web và API dự báo luôn có pod phục vụ, kể cả lúc phát hành | 7 ngày: 100% số phút có pod API sẵn sàng (4.1); phát hành lúc có 30 người xem: 0 lỗi (5.2); lần mở đầu sau phát hành 0,74–2,00 s (2.2) |
| Chịu lỗi | **Có, với phần web và dự báo.** Mất 1 pod thì pod còn lại phục vụ tiếp; phát hành hỏng thì CD tự quay lại bản cũ | Tắt pod 6 lần: tự lành 31–51 s, lỗi 2/1.014 lượt = 0,2% (5.1); CD tự quay lại bản cũ ≈ 6 phút, 0 lỗi (7.1); file dữ liệu xấu bị chặn 6/6 (5.3); Grafana thấy hỏng sau ≈ 10 s (6.1) |
| Chịu tải | **Đủ cho buổi bảo vệ và lượng xem hiện tại** (thật: cao nhất 0,47 request/s) | 30 và 60 người: p95 dự báo ≈ 0,2 s, tổng quan 1,1–1,3 s, 100% thành công (3.1, 3.2); tăng vọt 30 → 120: 0 lỗi (3.3); vùng thật ≥ 300 người, cả 4 vùng 75 người (3.4); 60 phút không chậm dần, RAM không tăng (3.5) |
| Phần dự báo (đúng) | **Một phần.** 6/9 câu đạt | Đạt: 1.2, 1.5, 1.6, 1.7, 1.8, 1.9. Trượt: 1.1, 1.3, 1.4 (dưới) |

**Tổng: 20/23 câu đạt** (vòng 0: 15/20). Năm câu trượt ở vòng 0 có hai câu (1.8, 6.2) được sửa và đạt ở vòng 1 nhờ PR #43; câu 1.4 tốt lên rõ (I‑94 −30%: 56,9% → 86,3%).

**Ba câu còn trượt và lý do:**
1. **1.1 — model Glasgow kém cách đoán "giờ này tuần trước"** (kém 36% trên phần test). Nguyên nhân tìm ở [E6](E6-xai-chon-dac-trung.md): model cây không được biết số xe quá khứ. Cho biết số xe tuần trước thì sai số giảm gần một nửa (44 → 23 xe/giờ), nhưng phải đổi cả train và chuỗi dự báo (X1), để sau. Hệ thống đã gắn nhãn "Worse than last week" để admin thấy.
2. **1.3 và 1.4 — cách quyết Drift.** [E7](E7-drift-k2-1.3-1.4.md): với cùng chỉ số PSI số xe, hai câu kéo ngưỡng về hai phía ngược nhau; không phương án nào đạt cả hai. Giữ ngưỡng 1,0 (E3) vì bỏ sót lần giảm mạnh tệ hơn báo thừa: báo thừa chỉ tạo model ứng viên và Activate đã có so sánh (1.8). Cải tiến số giờ tối thiểu 126 giờ (E7) đưa câu 1.4 tới chỗ chỉ thiếu 1 model Glasgow.

**Đã áp dụng vào hệ thống nhờ E4:** đo request trong API và Prometheus/Grafana (6.3, PR #35, #36); Drift cho thiếu giờ, Activate so sánh trước khi thay, nhãn "Worse than last week", lịch sử và lý do lỗi ở Training Monitor, web gửi lại 1 lần khi lỗi mạng (PR #43); Grafana dễ đọc cho người ngoài (PR #44); số giờ tối thiểu 126 (nhánh `feat/e7-drift-min-hours`, chưa phát hành).

**Đề xuất còn lại:**

| # | Việc | Vì sao | Ai làm |
| --- | --- | --- | --- |
| V12 | Bước kiểm RAM của CD tính theo RAM đặt trước của pod, không theo RAM trống tức thời | Sau một lúc đông người, CD từ chối phát hành (4.5, lần 1) | AI hạ tầng |
| V13 | Verify của CD coi 503 "đang bận" của `model-quality` là bình thường | Bản mới đúng vẫn bị quay lại khi có người xem (4.5, lần 2) | AI hạ tầng |
| V5, V6 | Grafana đủ RAM; cảnh báo gửi tới một nơi nhận (email) | Grafana từng hết RAM; cảnh báo hiện không tới ai | AI hạ tầng |
| V7 | Giảm số lần nạp model khi xem cả 4 vùng | Cả 4 vùng chỉ chịu 75 người (3.4) | AI hạ tầng |
| — | DB và kho file có bản thứ hai | Hiện chỉ một bản ở node-02 (3.3) | Ngoài phạm vi khóa luận; ghi là giới hạn |
| — | Phát hiện Drift bằng sai số của model (MAE tăng) | Không bị mùa vắng che như PSI; khớp tiêu chí "độ chính xác giảm" của đề cương | Để sau (E7 mục 5) |

## 6. Giới hạn

- Bước 6.2: xem giới hạn ở cuối mục 4.1.
- Khảo sát là một ảnh chụp lúc ~14:00 27/11, gần như không có người dùng; tài nguyên lúc có tải đã đo ở mục 4.4 (khối 1).
- Kiểm thử K2 dùng người giả lập (k6) từ một laptop qua Tailscale; lượng người xem thật vẫn rất thấp, nên các mức 30/60/300 người là tình huống giả định (buổi bảo vệ), không phải tải đã gặp.
- Câu 1.3–1.7 chấm bằng phát lại offline đúng hàm Drift trên dữ liệu quá khứ có mô phỏng thay đổi, vì dữ liệu thật của các vùng đã kết thúc (2018, 2023).
- Không có access log nên chưa biết lưu lượng người dùng thật; số request đã dùng của ngrok trong tháng chỉ xem được trên trang tài khoản ngrok của người dùng.

## Nguồn tham khảo

| Nguồn | Dùng cho |
| --- | --- |
| [ISO/IEC 25010 product quality model](https://iso25000.com/index.php/en/iso-25000-standards/iso-25010) (trang giới thiệu, cấu trúc bản 2023) | Bảy tiêu chí 6.4–6.6: Performance efficiency (time behaviour, resource utilization, capacity), Reliability (faultlessness, availability, fault tolerance, recoverability) |
| [Google SRE Book — Monitoring Distributed Systems](https://sre.google/sre-book/monitoring-distributed-systems/) | Bốn tín hiệu vàng; đo độ trễ bằng percentile/histogram |
| [Google SRE Book — Service Level Objectives](https://sre.google/sre-book/service-level-objectives/) | SLI/SLO; availability = tỉ lệ request hợp lệ thành công |
| [Grafana k6 — Load test types](https://grafana.com/docs/k6/latest/testing-guides/test-types/) | Sáu kiểu kịch bản tải và thứ tự chạy |
| [Principles of Chaos Engineering](https://principlesofchaos.org/) | Các bước thí nghiệm sự cố, giới hạn phạm vi ảnh hưởng |
| [Microsoft Well-Architected — Reliability testing strategy](https://learn.microsoft.com/en-us/azure/well-architected/reliability/testing-strategy) | Tải cùng lúc với tiêm lỗi; đo tổng thời gian hồi phục; SLO làm tiêu chí đạt |
| [Brendan Gregg — The USE Method](https://www.brendangregg.com/usemethod.html) | Đo utilization, saturation, errors cho từng tài nguyên |
| [ngrok — Free Plan Limits](https://ngrok.com/docs/pricing-limits/free-plan-limits) | Hạn mức 20.000 request/tháng, 4.000/phút, 1 GB/tháng |
| [Tailscale Funnel](https://tailscale.com/docs/features/tailscale-funnel) | Phương án thay ngrok: có cho mọi gói, giới hạn băng thông không cấu hình được |
| [Cloudflare — Quick Tunnels](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/do-more-with-tunnels/trycloudflare/) | Quick Tunnel chỉ để thử (đổi địa chỉ, không cam kết uptime, 200 request đồng thời) |
