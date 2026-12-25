# RKE2: đổi secret mặc định và bật `APP_ENV=production`

Với `APP_ENV=production`, API từ chối khởi động khi:
- `AUTH_SECRET_KEY` ngắn hơn 32 ký tự;
- `AUTH_SECRET_KEY`, `INTERNAL_TRAINING_TOKEN`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`
  hoặc `AIRFLOW_ADMIN_PASSWORD` còn giá trị mặc định hay placeholder (`change-me…`, `replace-with…`);
- `BOOTSTRAP_ADMIN_PASSWORD` là `admin123456`.

Ngày 17/12/2026, `traffic-secrets` trên cụm RKE2 vẫn còn các giá trị mặc định hoặc placeholder đó. Vì vậy, bản phát hành #47
(manifest RKE2 ghi cứng `APP_ENV=production`) làm `api-next` crash-loop và CD đã rollback.

Từ bản sửa sau #47, RKE2 không ghi cứng `APP_ENV` trong manifest nữa. API đọc giá trị này từ ConfigMap
`traffic-config` của cụm (`envFrom`). Nếu chưa đặt, API chạy chế độ `development`: vẫn khởi động, nhưng
ghi cảnh báo `Insecure default settings in use`. Chỉ bật production sau khi đã đổi secret theo các bước dưới đây.

> Rủi ro hiện tại: khi `AUTH_SECRET_KEY` còn là placeholder, bất kỳ ai biết chuỗi đó đều tự ký được
> token admin. Nên làm bước 1 sớm nhất.

Quy ước trong tài liệu này:

```bash
export KUBECONFIG=~/Workspace/kubernetes/kltn/traffic-cluster-admin.yaml
NS=traffic-mlops
new() { openssl rand -hex 32; }        # 64 ký tự hex
```

Không dán giá trị secret vào chat, issue hay commit. Trước khi sửa, sao lưu Secret hiện tại vào nơi an toàn
ngoài git:
`kubectl -n $NS get secret traffic-secrets -o yaml > ~/traffic-secrets.backup.yaml && chmod 600 ~/traffic-secrets.backup.yaml`.

## Trước khi làm: tên deployment và cách khởi động lại API

**Slot đang phục vụ thay đổi sau mỗi lần phát hành.** Tài liệu này viết `api`, `tree-next`, `neural-next`; hãy thay bằng
tên thật đọc từ Service:

```bash
kubectl -n $NS get svc traffic-api traffic-training-tree traffic-training-worker -o custom-columns=SVC:.metadata.name,SLOT:.spec.selector.app
```

**Không chạy `rollout restart` thẳng cho API.** Mỗi node chỉ chứa một bản API và chỉ node-02, node-03 được dùng, nên với
`maxSurge: 1, maxUnavailable: 0` bản thứ ba không có chỗ và lệnh đứng yên (25/12/2026). Đổi tạm để thay tại chỗ, từng bản một
(web vẫn còn một bản phục vụ), rồi trả lại:

```bash
API=api-next    # slot đang phục vụ
kubectl -n $NS patch deployment $API --type merge -p '{"spec":{"strategy":{"rollingUpdate":{"maxSurge":0,"maxUnavailable":1}}}}'
kubectl -n $NS rollout restart deployment/$API && kubectl -n $NS rollout status deployment/$API
kubectl -n $NS patch deployment $API --type merge -p '{"spec":{"strategy":{"rollingUpdate":{"maxSurge":1,"maxUnavailable":0}}}}'
```

**Đã làm 25/12/2026:** bước 1–5 và (6). Còn `APP_ENV=production`: chờ bản có thay đổi nêu ở mục "Bật production".

## Thứ tự đổi (mỗi bước độc lập, làm khi không có training đang chạy)

| Bước | Key | Ai dùng | Ảnh hưởng khi đổi |
|---|---|---|---|
| 1 | `AUTH_SECRET_KEY` | Chỉ API (ký JWT) | Mọi người đăng nhập lại |
| 2 | `BOOTSTRAP_ADMIN_PASSWORD` | API lúc khởi động, chỉ khi chưa có admin | Không ảnh hưởng (đặt rỗng) |
| 3 | `INTERNAL_TRAINING_TOKEN` | API, `tree-next`, `neural-next`, DAG Airflow | Phải khởi động lại tất cả cùng lúc |
| 4 | `AIRFLOW_ADMIN_PASSWORD` | Tài khoản admin Airflow (lưu trong DB Airflow) và API gọi Airflow REST | Đổi trong Airflow trước, rồi mới đổi Secret |
| 5 | `MINIO_ROOT_USER` / `MINIO_ROOT_PASSWORD` | MinIO, API, worker, MLflow, Airflow, sidecar | Phạm vi lớn nhất, nên làm sau cùng và trong khung bảo trì |
| (6) | `AIRFLOW_SECRET_KEY` | Airflow webserver (cookie phiên) | Đăng nhập lại Airflow UI; không chặn API |

### 1. `AUTH_SECRET_KEY`

```bash
kubectl -n $NS patch secret traffic-secrets --type merge -p "{\"stringData\":{\"AUTH_SECRET_KEY\":\"$(new)\"}}"
kubectl -n $NS rollout restart deployment/api && kubectl -n $NS rollout status deployment/api
```

### 2. `BOOTSTRAP_ADMIN_PASSWORD`

Đã có admin trong DB nên giá trị này không còn tác dụng. Để rỗng thì API bỏ qua bước tạo tài khoản bootstrap:

```bash
kubectl -n $NS patch secret traffic-secrets --type merge -p '{"stringData":{"BOOTSTRAP_ADMIN_PASSWORD":""}}'
```

Nếu tài khoản `admin@example.com` vẫn dùng mật khẩu mặc định, đổi mật khẩu đó trong giao diện (Profile → Change password).

### 3. `INTERNAL_TRAINING_TOKEN`

Kiểm tra không có training đang chạy (trang Training Monitor), rồi:

```bash
kubectl -n $NS patch secret traffic-secrets --type merge -p "{\"stringData\":{\"INTERNAL_TRAINING_TOKEN\":\"$(new)\"}}"
for d in api tree-next neural-next airflow-scheduler airflow-webserver; do kubectl -n $NS rollout restart deployment/$d; done
for d in api tree-next neural-next airflow-scheduler airflow-webserver; do kubectl -n $NS rollout status deployment/$d; done
```

Nếu slot đang phục vụ là `train-tree` hay `train-neural` thay vì `*-next`, hãy khởi động lại slot đó. Xem selector của
Service `traffic-training-tree` và `traffic-training-worker` để biết slot nào đang phục vụ.

### 4. `AIRFLOW_ADMIN_PASSWORD`

Tài khoản đã nằm trong DB Airflow, nên đổi Secret thôi là chưa đủ:

```bash
P=$(new)
kubectl -n $NS exec deploy/airflow-webserver -- airflow users reset-password --username admin --password "$P"
kubectl -n $NS patch secret traffic-secrets --type merge -p "{\"stringData\":{\"AIRFLOW_ADMIN_PASSWORD\":\"$P\"}}"
kubectl -n $NS rollout restart deployment/api
unset P
```

Tên đăng nhập nằm ở key `AIRFLOW_ADMIN_USERNAME` của `traffic-config`.

### 5. MinIO root (làm trong khung bảo trì)

MinIO đọc root credential từ biến môi trường lúc khởi động. Mọi client đọc cùng hai key này, nên phải khởi động
lại tất cả: `minio`, `mlflow`, `api`, worker đang phục vụ, `airflow-*`. API chỉ tiếp tục phục vụ trong lúc MinIO khởi động
lại nếu bản đang chạy đã có thay đổi "serving-ready không hỏi MinIO, MLflow" (25/12/2026); bản cũ hơn sẽ rút cả hai pod
và web ngừng. Trước khi làm, sao lưu Postgres và MinIO
(xem `backup-restore.md`). Cách an toàn hơn về lâu dài: tạo access key riêng cho ứng dụng bằng `mc admin user svcacct`
và trỏ `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY` của các role vào key đó. Việc này cần sửa
`deployment/rke2/roles/*.json` và nên làm thành một thay đổi riêng.

## Bật production

**Điều kiện:** manifest API đang chạy phải cấp `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` cho cả hai init container
`restore-cache` và `artifact-sync` (thêm 25/12/2026). Với manifest cũ hơn, hai init này thấy khóa `AWS_*` mặc định nên
từ chối khởi động ở chế độ production: ngày 25/12 bản API mới kẹt ở `restore-cache`, chỉ còn một pod phục vụ trong
hơn 4 phút, tới khi đặt lại `APP_ENV=development`. **Quay về bản phát hành cũ hơn cũng phải đặt lại `development` trước.**

Sau khi đổi xong các bước 1–5, kiểm tra lại mà không in giá trị:

```bash
kubectl -n $NS get secret traffic-secrets -o json | python3 -c '
import json,sys,base64
d={k:base64.b64decode(v).decode() for k,v in json.load(sys.stdin)["data"].items()}
bad={"minioadmin","minioadmin123","admin","admin123456","change-me-in-production","local-internal-training-token"}
for k,v in sorted(d.items()):
    weak = v in bad or v.lower().startswith(("change-me","replace-with")) or (k=="AUTH_SECRET_KEY" and len(v)<32)
    print(k, "WEAK" if weak else "ok")'
```

Khi các key mà API kiểm tra đều `ok` (`AIRFLOW_SQL_ALCHEMY_CONN`, `DATABASE_URL`… không nằm trong danh sách kiểm tra):

```bash
kubectl -n $NS patch configmap traffic-config --type merge -p '{"data":{"APP_ENV":"production"}}'
```

Rồi khởi động lại API tại chỗ theo mục "Trước khi làm" ở trên. Không dùng `rollout restart` trần: mỗi node chỉ chứa
một pod API nên lệnh sẽ chờ mãi.

Nếu API không lên được, đặt lại `APP_ENV` thành `development`; pod đang kẹt tự khởi động lại sau 1–3 phút. Log khởi động liệt kê đúng tên
các key còn yếu (không in giá trị).
