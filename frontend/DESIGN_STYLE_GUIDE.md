# Design Style Guide - Traffic MLOps Admin

Tài liệu này mô tả giao diện thật của `frontend/` (React 18 + Vite, CSS thuần, không dùng
thư viện UI). Mọi giá trị nằm trong `src/styles.css`; khi thêm màn hình mới hãy dùng token và
component có sẵn thay vì viết giá trị cứng.

## 1. Tinh thần thiết kế

- **Bảng điều khiển dày thông tin** (phong cách Linear / Vercel / Grafana): chữ 13-14 px, khoảng
  cách theo bước 4 px, bóng rất nhẹ, viền mảnh. Ưu tiên hiển thị nhiều dữ liệu trên một màn hình.
- **Một hệ thống duy nhất**: màu, bo góc, bóng, cỡ chữ, chiều cao control đều lấy từ token.
- **Toàn chiều rộng**: trang luôn lấp đầy vùng main; chỉ khoảng lề `--page-gutter` thay đổi theo
  màn hình. Không có `max-width` cho nội dung trang.
- **Màu có nghĩa**: xanh dương = hành động chính / đang chọn; xanh lá = ổn định, hợp lệ; vàng/cam =
  cảnh báo, đang xử lý; đỏ = lỗi, drift, thao tác phá huỷ.

## 2. Cấu trúc mã giao diện

| Thư mục | Nội dung |
| --- | --- |
| `src/main.jsx` | Điểm vào, chỉ render `<App />` và import `styles.css`. |
| `src/App.jsx` | Khung ứng dụng: đăng nhập, sidebar, topbar, chọn region, định tuyến hash, tải dữ liệu chung. |
| `src/pages/` | Mỗi trang một file (Dashboard, Prediction, Regions, Datasets, Models, Drift, Users, Profile, AuthPage). Được tải lười bằng `React.lazy`. |
| `src/components/` | Thành phần dùng chung: `ui.jsx` (Card, Table, StatusBadge), `Sidebar`, `RegionDropdown`, `Icon`, `TrainModelModal`, `ChangePasswordModal`. |
| `src/lib/` | Hàm thuần: `time.js` (giờ theo region), `traffic.js`, `models.js`, `cache.js`, `debounce.js`, `visiblePoll.js`, `hooks.js`. |
| `src/*.jsx` ở gốc | `AppDialog`, `ConfirmDialog`, `CleanupDialog`, `ActivateCheckDialog`, `ModelQualityPanel`, `FeatureImportancePanel`, `TrainingMonitor`, `TrainingConfiguration`, `DatasetCheckReport`. |

## 3. Design tokens (`:root` trong `styles.css`)

### Màu

| Token | Giá trị | Dùng cho |
| --- | --- | --- |
| `--color-bg` | `#f6f8fb` | Nền ứng dụng (vùng main) |
| `--color-surface` | `#ffffff` | Card, sidebar, topbar, dialog |
| `--color-surface-muted` | `#f8fafc` | Header bảng, ô thống kê trong card |
| `--color-surface-sunken` | `#f1f5f9` | Track thanh bar, hover nhẹ, nền segmented control |
| `--color-border` / `--color-border-strong` | `#e2e8f0` / `#cbd5e1` | Viền card, bảng / viền input, nút phụ |
| `--color-text` / `--color-text-secondary` | `#0f172a` / `#334155` | Chữ chính / nhãn |
| `--color-muted` / `--color-subtle` | `#64748b` / `#94a3b8` | Chữ phụ, đơn vị / placeholder, số thứ tự |
| `--color-primary` (+ `-hover`, `-soft`, `-tint`, `-border`, `-text`) | `#2563eb` | Nút chính, mục đang chọn, focus |
| `--color-success*` | `#16a34a` | Hợp lệ, ổn định, active |
| `--color-warning*` | `#d97706` | Cảnh báo, đang chuẩn bị, kém hơn tuần trước |
| `--color-danger*` | `#dc2626` | Lỗi, drift, xoá, vô hiệu hoá |
| `--color-info*` | `#0284c7` | Ghi chú tiến trình huấn luyện |
| `--tone-light / moderate / busy / heavy` | xanh lá / hổ phách / cam / đỏ | Mức giao thông trên Dashboard |
| `--chart-actual` / `--chart-predicted` | `#0284c7` / `#f97316` | Đường thực tế / dự đoán (Model Quality) |

Mỗi màu trạng thái có bộ `-soft` (nền alert), `-tint` (nền badge), `-border`, `-text`.
Không viết mã hex mới trong component; nếu cần màu mới hãy thêm token.

### Chữ

| Token | Cỡ | Dùng cho |
| --- | --- | --- |
| `--fs-2xs` | 11 px | Badge, chú thích nhỏ, nhãn trục biểu đồ |
| `--fs-xs` | 12 px | Nhãn form, tiêu đề cột bảng, subtitle card |
| `--fs-sm` | 13 px | Nội dung bảng, nút, input, alert |
| `--fs-base` | 14 px | Chữ cơ bản của trang |
| `--fs-md` | 15 px | Tiêu đề card (`h2`) |
| `--fs-lg` | 17 px | Tiêu đề trang (topbar), tiêu đề dialog |
| `--fs-xl` | 20 px | Số KPI |
| `--fs-2xl` | 24 px | Kết quả dự đoán lớn |

Số liệu dùng `font-variant-numeric: tabular-nums` để các cột thẳng hàng.

### Khoảng cách, bo góc, bóng, control

- Khoảng cách: `--space-1..8` = 4, 8, 12, 16, 20, 24, 32 px. Card padding `--card-pad` = 16 px (12 px trên điện thoại).
- Bố cục: `--sidebar-w` 224 px (thu gọn 56 px), `--topbar-h` 52 px, `--page-gutter` = `clamp(12px, 1.25vw, 20px)`.
  `--shell-pad` và `--shell-gap` = 0: sidebar và vùng main nằm sát mép cửa sổ.
- Bo góc: `--radius-xs` 4 px, `--radius-control` 6 px (nút, input), `--radius-card` 8 px (card, bảng),
  `--radius-lg` 12 px (dialog, thẻ đăng nhập), `--radius-pill` (badge, chip).
- Bóng: `--shadow-xs` (card), `--shadow-sm` (hover), `--shadow-md` (menu thả xuống), `--shadow-lg` (dialog).
- Chiều cao control: `--control-h` 34 px, `--control-h-sm` 28 px. Trên màn hình cảm ứng
  (`@media (pointer: coarse)`) tự tăng lên 40 / 36 px để đủ vùng chạm.

## 4. Quy tắc mật độ

- Nút thường cao 34 px, nút trong bảng và thanh công cụ dùng `.compact-button` (28 px).
- Ô bảng `8px 10px`, chữ 13 px, header 12 px không viết hoa. Cột số thêm class `num` (căn phải).
- Tiêu đề card 15 px, subtitle 12 px ngay dưới tiêu đề (`<Card title subtitle action>`).
- Ô thống kê (KPI, metric) padding `12px 14px`, nhãn 12 px, số 20 px.
- Không đặt `min-height` lớn cho card; chiều cao theo nội dung.
- Danh sách dài (bảng Drift, giờ trong Model Quality, log huấn luyện) cuộn bên trong khung tối đa
  360-440 px với header dính (`position: sticky`).

## 5. Khung ứng dụng

- **Sidebar** (`components/Sidebar.jsx`): logo + tên, thẻ người dùng 28 px, mục điều hướng cao 32 px,
  icon 16 px, mục đang chọn nền `--color-primary-soft`. Nút mũi tên thu gọn còn icon.
- **Topbar**: dính trên cùng vùng main, cao 52 px, tiêu đề trang 17 px bên trái, chọn region bên phải.
- **Trang**: mỗi trang nằm trong `section.page-panel`; quy tắc duy nhất
  `.page-panel > *, main > .alert { margin: var(--page-gutter) }` tạo lề đều cho mọi trang.
- **Định tuyến**: địa chỉ dạng hash `#/dashboard`, `#/models`, … (`pageNavigation.js`).
  Back/Forward và link chia sẻ hoạt động; người dùng thường mở link trang admin sẽ về Dashboard.
  Trang đã mở gần nhất vẫn được nhớ trong `localStorage` khi không có hash.
- **Chỉ trang đang mở được mount**. Trang có việc dở dang (đang kiểm tra/lưu file, đã sửa cấu hình
  huấn luyện, đang chạy drift check) được giữ lại ở trạng thái ẩn cho tới khi xong.

## 6. Thành phần

### Button
- Mặc định: nền `--color-primary`, chữ trắng 13 px đậm 600.
- `.secondary`: nền trắng, viền `--color-border-strong`. Dùng cho hành động phụ (Close, Details, Refresh).
- `.danger`: nền đỏ nhạt, chữ đỏ (Delete, Disable). Trong dialog xác nhận dùng `.app-dialog-danger-button` (đỏ đặc).
- `.compact-button`: 28 px, dùng trong bảng và thanh công cụ. `.icon-button` vuông 28 px.
- Focus bàn phím dùng `:focus-visible` (viền 2 px màu primary); click chuột không hiện viền.

### Card — `<Card title subtitle action className>`
Nền trắng, viền 1 px, bo 8 px, bóng `--shadow-xs`, padding 16 px. `action` nằm bên phải tiêu đề.

### Table — `<Table columns rows emptyText>`
Bọc trong `.table-wrap` (cuộn ngang trên màn hình hẹp, không làm vỡ trang). Tên cột bắt đầu bằng `#`
(ví dụ `"#Rows"`) sẽ là cột số căn phải. Hàng được chọn: `.selectable-row.active`.

### Badge — `<StatusBadge value>`
Viên thuốc cao 20 px, chữ 11 px, tự đổi `_` thành khoảng trắng. Màu theo giá trị
(`badge-active`, `badge-failed`, `badge-candidate`, …).

### Alert
`.alert.alert-info | alert-success | alert-error`, padding `8px 12px`, chữ 13 px. Lỗi dùng `role="alert"`,
thông báo thường dùng `role="status"`.

### Dialog — `AppDialog`
`<dialog>` gốc với `aria-modal`, bẫy focus, Escape để đóng, khoá cuộn nền. Kích thước `medium` 480 px,
`large` 640 px, `wide` 960 px. `as="form"` + `onSubmit` cho dialog có form (Train, Change password).
`tone="danger"` cho thao tác phá huỷ; `eyebrow` đặt nhãn nhỏ phía trên tiêu đề.
Xác nhận xoá dùng `ConfirmDialog`. Không tạo overlay `div` thủ công.

### Region dropdown
Combobox chỉ-chọn theo WAI-ARIA: ArrowUp/Down mở và di chuyển, Home/End, Enter/Space chọn,
Escape đóng, gõ chữ cái để nhảy tới region; đóng khi bấm ra ngoài.

### Form
Nhãn 12 px nằm trên input (`label` dạng grid). Input cao 34 px. Nhóm nút cuối form dùng `.form-actions`.
Gợi ý nhỏ dùng `.form-hint`. Thời gian nhập vào là **giờ của region** (xem mục 8).

## 7. Mẫu theo trang

- **Dashboard**: hàng KPI (giờ tới, đỉnh 24h, trung bình, model đang phục vụ) → dải 24 thẻ giờ
  (78 px, viền trên theo mức giao thông) → bên trái danh sách 7 ngày (hàng 36 px), bên phải biểu đồ
  ngày được chọn. Từ 1100 px trở xuống hai khối xếp dọc.
- **Datasets**: thẻ upload (dropzone ngang 72 px, thanh tiến trình có nút Cancel) và Training
  configuration cạnh nhau; bảng dataset bên dưới.
- **Models / Users / Regions**: một card chứa bảng gọn; hành động trong bảng dùng nút compact.
  Users chặn tự hạ quyền / tự vô hiệu hoá và xác nhận mọi thay đổi quyền truy cập.
- **Model Quality / Feature Importance / Training Monitor / Drift**: card 16 px, ô số liệu 12 px padding,
  biểu đồ SVG chữ 11 px, đường 1.75-2 px.

## 8. Thời gian và múi giờ

- Thời điểm thật (`created_at`, `last_login_at`) hiển thị theo đồng hồ của trình duyệt (`formatDate`).
- Giờ của dataset (production window, khoảng dữ liệu, cửa sổ drift, `forecast_for`) là **giờ tường
  của region**; backend gửi dạng `2025-03-31T00:00:00` (đôi khi kèm `+00:00`). Giao diện giữ nguyên phần
  giờ đó (`wallValue`, `wallTimeText`), không đổi sang múi giờ trình duyệt.
- "Bây giờ" được tính theo `region.timezone` (`zoneNowValue`), giá trị gửi lên kèm offset của region
  (`wallToIsoInZone`). Mọi hàm nằm trong `src/lib/time.js` và có test.

## 9. Responsive

| Breakpoint | Thay đổi |
| --- | --- |
| > 1280 px | Feature Importance hai cột |
| ≤ 1280 px | Feature Importance một cột |
| ≤ 1100 px | `.grid.two`, tạo region, layout 7 ngày xếp một cột; Training configuration cao tối đa 480 px |
| ≤ 980 px | Sidebar thành thanh trên cùng 52 px với nút menu; menu mở dạng tấm thả xuống; trang cuộn theo body; topbar không dính |
| ≤ 640 px | Card padding 12 px, KPI hai cột, form một cột, nút trong dialog giãn đều, bảng cuộn ngang |

Đã kiểm tra ở 360, 390, 768, 1024, 1366 và 1920 px: không có cuộn ngang ở cấp trang.

## 10. Hiệu năng và hành vi

- Mỗi trang là một chunk riêng (`React.lazy` + `Suspense`).
- Poll dùng `startVisiblePoll` (`lib/visiblePoll.js`): không chồng request, tạm dừng khi tab ẩn,
  chạy ngay khi tab hiện lại.
- Báo cáo Model Quality, Feature Importance và dự báo Dashboard được nhớ trong bộ nhớ
  (`lib/cache.js`) theo region + model; nút Refresh luôn tải lại. Cache xoá khi đăng xuất.
- Phiên hết hạn (401) ở bất kỳ request nào: xoá token, về màn đăng nhập với thông báo
  "Session expired, please sign in again."

## 11. Chuyển động và trợ năng

- Chuyển tiếp 150 ms (`--transition`); tôn trọng `prefers-reduced-motion`.
- Mọi điều khiển dùng được bằng bàn phím; icon trang trí có `aria-hidden`, nút chỉ có icon có `aria-label`.
- Độ tương phản chữ phụ tối thiểu `--color-muted` trên nền trắng.
