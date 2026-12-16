# Dashboard dành cho admin

Hai dashboard chính giữ nguyên UID và đường dẫn:

- **System Overview** (`traffic-system-overview`): bốn khu, mỗi khu trả lời một
  câu hỏi (mọi thứ có chạy không, máy có bận không, web có chạy tốt không, ai
  đang dùng), cộng hai khu chi tiết thu gọn (request chậm nhất, cảnh báo).
- **Nodes** (`traffic-rke2-nodes`): ba cột cho ba node, thanh Processing/Memory/
  Storage và dung lượng còn dùng được. Lịch sử mặc định thu gọn.

Tự làm mới mỗi **15 s** (khớp nhịp thu số đo request; số node/pod đến mỗi 30 s),
chọn được 10 s–5 phút trên thanh công cụ.

Nhãn tiếng Anh, chữ ngắn, trạng thái bằng cả chữ và màu. Mỗi ô một số hoặc
một chữ, tên ô 1–3 từ, không đường xu hướng trong ô số (16/12: người dùng chê
"chữ lằng ngoằng, nhiều chỉ số xen lẫn"). Định nghĩa 1–2 câu nằm trong
tooltip (i), không đặt đoạn hướng dẫn dài trên màn hình. Chi tiết cảnh báo/lịch
sử mở khi cần. Dữ liệu thiếu hoặc quá180s hiện Unknown, không mặc định là0%.

Thiết kế tham khảo [Grafana dashboard best practices](https://grafana.com/docs/grafana/latest/visualizations/dashboards/build-dashboards/best-practices/)
về cấu trúc và xem từ tổng quan tới chi tiết, cùng [NN/g — Aesthetic and Minimalist Design](https://www.nngroup.com/articles/aesthetic-minimalist-design/)
về giảm thông tin cạnh tranh với nội dung cần chú ý. Dùng thanh tài nguyên
cho so sánh các node, giữ màu trạng thái nhất quán, tránh biểu đồ trang trí.

## Ý nghĩa trạng thái

Ready là Kubernetes readiness, không phải xác nhận mọi HTTP request, kết quả
train hoặc độ chính xác model. Tám thành phần gồm Prediction API, hai training
controller, PostgreSQL, MinIO, MLflow và hai thành phần Airflow.

API/tree/neural gom tên deployment cũ và các slot blue/green vào một thành
phần. Slot có Desired0 không được coi là ứng dụng sẵn sàng. Một slot đang
phục vụ đủ replica có thể giữ trạng thái Ready trong khi slot staging khởi
động; dashboard này không nghiệm thu quá trình CD. Tên/policy ở
`scripts/observability/dashboards.py` cần cập nhật khi kiến trúc thay đổi.

Processing là CPU non-idle trung bình5phút. Memory là1-MemAvailable/MemTotal;
Storage là1-avail/size của filesystem gốc `/`. Ngưỡng dự án: chú ý80%, đỏ95%
CPU hoặc90% RAM/đĩa. Đây là mức xem xét ban đầu, không phải SLO hay kết luận
dịch vụ hỏng. Dung lượng Available không phải ngân sách đã dành cho pod mới.

Ô **Alerts** hiển thị warning/critical đang firing từ Prometheus; bỏ heartbeat
và informational. Riêng `PrometheusNotConnectedToAlertmanagers` (dự án cố ý
không gắn Alertmanager, không gửi email) không tô cam ô Alerts vì không phải
sự cố; bảng **Details · alerts** vẫn liệt kê nó với nhãn "Alerts are not
e-mailed (by design)". Không xóa alert rule, không giấu cảnh báo khỏi bảng. Chỉ dùng các
metric thực đang có; số liệu độ trễ/lỗi request có từ khi API tự ghi số đo
(khu Is the website working well?).

## Cách đọc nhanh (System Overview, từ 16/12)

Đọc từ trên xuống. Xanh: ổn. Cam: nên xem. Đỏ: có vấn đề. Xám (Unknown): thiếu số đo.
**Request** là mỗi lần trình duyệt hỏi hệ thống một việc; mở một trang gửi vài request.

| Khu | Ô | Nghĩa là gì | Màu |
| --- | --- | --- | --- |
| Is everything running? | Overall | Cả 3 máy và 8 thành phần đều chạy | Xanh Ready, cam Needs attention |
| | Machines · Parts | Số máy sẵn sàng /3 · số thành phần đang chạy /8 | Xanh khi đủ, đỏ khi thiếu |
| | Alerts | Cảnh báo của Prometheus (trừ cảnh báo "không gửi email") | Xanh None, cam Warning, đỏ Critical |
| | 8 ô nhỏ | API, Tree/Deep training, Database, Data files (MinIO), Models (MLflow), Airflow, Scheduler | Xanh Ready, đỏ Not ready |
| Are the machines busy? | Processor · Memory · Disk | Thanh ngang Machine 1/2/3, máy bận nhất ở trên; bấm để mở dashboard Nodes | Cam từ 80%, đỏ từ 95% CPU / 90% RAM, đĩa |
| Is the website working well? | Up · 7 days | % thời gian 7 ngày có ít nhất 1 pod API sẵn sàng (readiness) | Xanh ≥ 99,5%, cam ≥ 99% |
| | Dashboard page · Prediction page | Thời gian **thường gặp** để mở trang (trung vị, 15 phút; một nửa số lượt nhanh hơn) | Cam từ 1 s, đỏ từ 2,5 s |
| | Successful · 1 h | % request không bị lỗi phía hệ thống (5xx, gồm "busy") trong 1 giờ; lỗi phía người dùng (4xx) không tính | Xanh ≥ 99%, cam ≥ 95%, đỏ thấp hơn |
| | Page load time | Hai ô trên theo thời gian; vạch đứt 1 s và 2,5 s; đứt đoạn là không có lượt mở | Xanh dương / xanh ngọc |
| How much is it used? | Requests | Cột mỗi 5 phút, chồng theo nguồn: Website (qua ngrok), System jobs (Airflow, train), Load tests (k6 qua Tailscale) | Xanh dương, xanh ngọc, tím |
| | Requests · 24 h | Tổng request 24 giờ từ mọi nguồn | Không màu |
| | ngrok quota · 24 h | Request của web công khai trong 24 giờ so với ≈ 667/ngày (gói miễn phí 20.000/tháng); hết quota tháng thì web công khai không gọi được hệ thống | Xanh, cam khi vượt mức trung bình ngày |
| Details · slowest requests | (thu gọn) | 6 loại request chậm nhất trong 1 giờ, theo mức 95% — để tìm chỗ cần tăng tốc | Như ô thời gian |
| Details · alerts | (thu gọn) | Bảng cảnh báo đang bật | — |

Ô thời gian dùng **trung vị** thay vì 95%: khi ít lượt mở (vài lượt trong 15
phút), mức 95% gần như là lượt chậm nhất và nhảy cam vì một lần mở chậm (16/12:
3 lượt Dashboard, 6 lượt Prediction cho 2,3 s cả hai). Mức 95% giữ trong khu
chi tiết. Mọi thời gian là **ước lượng theo nấc** histogram (0,5 / 1 / 2,5 / 5 s):
giá trị giữa 1 và 2,5 s chỉ gần đúng và có thể cao hơn k6 (thực nghiệm
[E4](../../experiments/E4-san-sang-chiu-loi-chiu-tai.md) dùng số của k6).
Không có lượt mở thì ô hiện **No visits** (không phải 0). Màu xanh lá/cam/đỏ chỉ
dùng cho trạng thái; màu nguồn request và trang lấy theo bảng màu phân loại đã
kiểm cho người mù màu.

Số đo request do backend tự ghi (`backend/app/core/metrics.py`): số request,
thời gian trả lời (histogram) và request đang xử lý, gắn nhãn theo mẫu route
(không theo đường dẫn thật), mã trạng thái, phương thức và nguồn:
`web` (website qua ngrok), `proxy` (qua Nginx từ mạng riêng, ví dụ kiểm tải),
`cluster` (Airflow, worker), `probe` (health check của kubelet). Không lưu IP.
Pod API phục vụ số đo ở **cổng riêng 9464**; đường public (ngrok → Nginx →
NodePort 30080) chỉ tới cổng 8000 nên `/metrics` không lộ ra ngoài. Đặt
`TRAFFIC_METRICS_PORT=0` để tắt. Prometheus lấy số đo qua PodMonitor
[`api-podmonitor.yaml`](../../deployment/observability/api-podmonitor.yaml)
(mỗi 15 s, chọn cả hai slot blue/green theo `traffic.mlops/role=api`). Operator
chỉ giữ pod **có khai báo** cổng được chọn, mà pod API chỉ khai báo 8000, nên
PodMonitor chọn cổng 8000 rồi đổi địa chỉ thu sang `IP-pod:9464` (relabel). PodMonitor
không đi qua CI/CD; **người dùng áp dụng một lần sau khi bản có cổng 9464 đã
chạy** (áp dụng trước sẽ làm cảnh báo TargetDown bật):

```powershell
kubectl apply -f deployment/observability/api-podmonitor.yaml
kubectl -n traffic-mlops get podmonitor traffic-api-requests
```

Prometheus chỉ giữ 7 ngày; số liệu cần cho báo cáo phải xuất ra file trước khi
hết hạn (`experiments/scripts/e4_prometheus_availability.py`).

## Nguồn và cập nhật

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -X utf8 scripts/observability/dashboards.py
& $py -B -X utf8 -m unittest tests.test_grafana_admin tests.test_grafana_catalog -q
```

JSON import ở `deployment/observability/dashboards/`. Chỉ hai dashboard chính
được cập nhật bằng API Grafana, với backup và optimistic version check:

```powershell
$review = 'results/grafana-review-new-session'
& $py -B -X utf8 scripts/observability/grafana_admin.py plan --directory $review
& $py -B -X utf8 scripts/observability/grafana_admin.py apply --directory $review
& $py -B -X utf8 scripts/observability/grafana_admin.py verify --directory $review
# Khi cần phục hồi và dashboard chưa bị sửa ngoài luồng:
& $py -B -X utf8 scripts/observability/grafana_admin.py rollback --directory $review
```

Các lệnh nhận `--kubectl`, `--kubeconfig`, `--context` khi cần. Namespace cố
định monitoring; credential dùng trong sidecar, không ghi ra file hoặc Git.
Không gọi lại Apply nếu lỗi kết nối chưa rõ kết quả; đọc trạng thái/receipt
và đối chiếu backup trước. Mất version/source hash thì dừng để review lại.

CI/CD ứng dụng hiện hành không cài dashboard Grafana. Push lưu source và
kiểm hồi quy; Verify ở trên và trình duyệt Grafana mới kiểm bản dashboard thật.
Không sửa workflow/runner hoặc triển khai lại backend để đổi bố cục monitoring.

## Dọn danh sách dashboard

Giữ hai bảng admin ở gốc, gom21 bảng chuyên sâu vào thư mục **Technical**.
Gỡ ba bảng không phù hợp cụm Linux duy nhất: **Node Exporter / AIX**,
**Node Exporter / MacOS**, **Kubernetes / Compute Resources / Multi-Cluster**.
Prometheus / Overview vẫn giữ trong Technical để chẩn đoán giám sát.

Các bảng mặc định được provision từ ConfigMap; xóa qua UI không xử lý nguồn.
Gói catalog chỉ đổi nhãn/annotation của nguồn dashboard và bật phân thư mục
trong provider. Giữ nguyên JSON nguồn ba bảng đã gỡ để có thể phục hồi.
Không xóa ConfigMap, pod, datasource, metric, alert rule hoặc dữ liệu Prometheus.
Tham khảo [Grafana provisioning](https://grafana.com/docs/grafana/latest/administration/provisioning/#dashboards)
và [k8s-sidecar folder annotations](https://github.com/kiwigrid/k8s-sidecar#usage).

```powershell
& $py -B -X utf8 -m scripts.observability.catalog plan --directory $review
& $py -B -X utf8 -m scripts.observability.catalog dry-run --directory $review
# Apply thay đổi Kubernetes chỉ theo quyền được giao hoặc do user thực hiện:
& $py -B -X utf8 -m scripts.observability.catalog apply --directory $review
# Nếu provider mount bằng subPath, nhận cấu hình mới bằng restart Grafana
# một lần, chỉ khi user đã giao rõ bước restart:
kubectl -n monitoring rollout restart deployment/traffic-monitoring-grafana
kubectl -n monitoring rollout status deployment/traffic-monitoring-grafana --timeout=180s
& $py -B -X utf8 -m scripts.observability.catalog verify --directory $review
# Rollback chỉ khôi phục các field đã review; không force ghi đè drift:
& $py -B -X utf8 -m scripts.observability.catalog rollback --directory $review
```

Provider trong Helm hiện tại mount `provider.yaml` bằng **subPath**: sửa
ConfigMap rồi reload nóng chưa đủ; lần đầu bật phân thư mục cần restart riêng
Grafana theo quyền user giao. Deployment hiện dùng Recreate và dữ liệu nằm
trên PVC; kiểm lại hai điều này trước restart. Chỉ Grafana gián đoạn khi nhận
cấu hình mới, không restart Prometheus hoặc workload ứng dụng.

Verify chờ sidecar cập nhật và reload riêng provider Grafana; script catalog
không tự restart pod. Nếu chưa đạt, giữ backup/receipt và xem xét trước khi thử
lại. Sau Helm upgrade cần kiểm lại catalog/provider, không giả định chart mới
sẽ giữ các lựa chọn dashboard này. Backup và plan có resourceVersion/UID nằm
trong results ignored, không đưa credential hoặc manifest private vào Git.
