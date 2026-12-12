"""Create (and execute) the E5 learning notebook — duplicate and missing hours in real datasets.

Inputs (already saved, no cluster call): experiments/outputs/e5/dataset_profile.csv and gaps.csv
(e5_profile_datasets.py), system_paths.json (e5_system_paths.py), cache/*.pkl (e5_prepare_cache.py),
imputation_backtest*.csv and imputation_examples.csv (e5_imputation_backtest.py),
preparation_timing.csv and preparation_hotspots.csv (e5_profile_preparation.py).
Usage: python -X utf8 experiments/scripts/build_e5_notebook.py experiments/notebooks/E5-du-lieu-lap-thieu.ipynb
"""
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

OUT = Path(sys.argv[1])
md = nbformat.v4.new_markdown_cell
code = nbformat.v4.new_code_cell

cells = [
md("""# E5 — Dữ liệu thật bị lặp giờ, thiếu giờ: hệ thống xử lý được không?

**Notebook học theo từng bước** của Khối 1. Yêu cầu của GVHD: *"xử lý dữ liệu, nội suy, điền khuyết"*. Báo cáo đi kèm: [`../E5-du-lieu-lap-thieu.md`](../E5-du-lieu-lap-thieu.md).

**Cách dùng trong VS Code:** chọn kernel `.venv`, chạy từng ô bằng **Shift + Enter**. Mỗi phần có: **Đang làm gì** → **Đoán trước** → ô code → **Đọc kết quả**. Notebook chỉ đọc file trong `outputs/e5/`, **không gọi vào cụm**.

| Bước | Câu hỏi | Trạng thái |
| --- | --- | --- |
| **5.1** | Mỗi bộ dữ liệu lặp bao nhiêu giờ, thiếu bao nhiêu, thiếu ở đâu? | Xong |
| **5.2** | Đưa từng bộ qua hệ thống hiện tại: upload, nhánh cây, LSTM/GRU — chỗ nào hỏng? | Xong |
| **5.3** | Điền khuyết sát thực tế đến đâu? (giấu giờ thật rồi điền lại, so với cách đoán đơn giản) | Xong |
| **5.4** | Điền mất bao lâu, chậm ở đâu? | Xong |
| **5.5** | Chốt quy tắc và ngưỡng cho hệ thống | Đã duyệt (13/12) |"""),
code("""from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "experiments" / "outputs" / "e5").is_dir())
DATA, FIG = ROOT / "experiments" / "outputs" / "e5", ROOT / "experiments" / "figures"
ORANGE, INK, MUTED, BAND = "#f47230", "#191919", "#666666", "#e6e6e6"   # bảng màu đã kiểm, dùng chung với E1–E4
profile = pd.read_csv(DATA / "dataset_profile.csv", parse_dates=["start", "end"])
gaps = pd.read_csv(DATA / "gaps.csv", parse_dates=["first_missing"])
print("Số bộ dữ liệu:", len(profile), "| tổng số đoạn thiếu:", len(gaps))"""),
md("""---
## Bước 5.1 — Mỗi bộ dữ liệu lặp và thiếu bao nhiêu?

**Đang làm gì.** Hệ thống dự báo theo **từng giờ**, nên một bộ dữ liệu "lý tưởng" có đúng 1 dòng cho mỗi giờ, không thiếu giờ nào. Script `scripts/e5_profile_datasets.py` đếm cho cả 7 bộ dữ liệu dự án đang có:

- **Giờ lặp:** cùng một giờ xuất hiện nhiều dòng. Quan trọng nhất là các dòng lặp đó có **lượng xe khác nhau** không. Nếu khác nhau thì không biết dòng nào đúng; nếu giống nhau thì gộp lại không mất gì.
- **Giờ thiếu:** đếm mọi giờ từ đầu đến cuối file mà không có dòng nào. Các giờ thiếu liền nhau tạo thành một **đoạn thiếu**; đoạn càng dài thì càng khó điền.

**Đoán trước.** Hai bộ Hà Nội, Hồ Chí Minh do AI tạo sinh. Bạn đoán chúng có thiếu giờ nào không? Còn dữ liệu thật đo bằng cảm biến ngoài đường (Glasgow, I-94), bạn đoán thiếu khoảng 1%, 5% hay 20%?"""),
code("""table = profile.assign(
    **{"Khoảng thời gian": profile.start.dt.strftime("%m/%Y") + " – " + profile.end.dt.strftime("%m/%Y"),
       "Giờ thiếu (%)": (profile.missing_share * 100).round(1),
       "Đoạn thiếu dài nhất (ngày)": (profile.longest_gap_hours / 24).round(1)})
table = table.rename(columns={"dataset": "Bộ dữ liệu", "kind": "Loại", "rows": "Số dòng",
    "duplicate_rows": "Dòng lặp", "hours_with_duplicates": "Số giờ bị lặp",
    "hours_with_conflicting_traffic": "Giờ lặp có lượng xe khác nhau",
    "missing_hours": "Giờ thiếu", "gap_count": "Số đoạn thiếu"})
table[["Bộ dữ liệu", "Loại", "Khoảng thời gian", "Số dòng", "Dòng lặp", "Số giờ bị lặp",
       "Giờ lặp có lượng xe khác nhau", "Giờ thiếu", "Giờ thiếu (%)", "Số đoạn thiếu",
       "Đoạn thiếu dài nhất (ngày)"]].set_index("Bộ dữ liệu")"""),
md("""**Đọc kết quả.**

- **Hai bộ synthetic (Hà Nội, Hồ Chí Minh) không thiếu và không lặp giờ nào.** Vì vậy hệ thống chạy ổn với chúng, và chưa bao giờ phải xử lý dữ liệu "bẩn".
- **Glasgow thiếu khoảng 4%**, không lặp. Ba điểm đo có cùng các đoạn thiếu, nên nhiều khả năng cả hệ thống đếm xe của thành phố cùng ngừng ghi, không phải một cảm biến hỏng.
- **I-94 thiếu 22,8–29,5%**, có đoạn thiếu khoảng **308 ngày** (gần 10 tháng). Bản gốc tải về còn có **5.161 dòng lặp**, nằm ở 3.638 giờ.
- **Không giờ lặp nào có lượng xe khác nhau.** Lặp chỉ vì nguồn ghi nhiều kiểu thời tiết cho cùng một giờ. Gộp lại không mất thông tin về lượng xe.

### 5.1b — Đoạn thiếu dài hay ngắn?

**Đang làm gì.** Cùng là 1.000 giờ thiếu, nhưng 1.000 đoạn mỗi đoạn 1 giờ thì dễ điền (biết ngay giờ trước và giờ sau), còn 1 đoạn dài 1.000 giờ thì rất khó. Ta chia đoạn thiếu theo độ dài và đếm **số giờ thiếu** rơi vào mỗi nhóm.

**Đoán trước.** Với I-94, phần lớn giờ thiếu nằm ở các đoạn ngắn vài giờ hay ở vài đoạn rất dài?"""),
code("""labels = ["1–6 giờ", "7–24 giờ", "1–7 ngày", "trên 7 ngày"]
real = profile[profile.missing_hours > 0].set_index("dataset")
counts = real[[f"gaps {label}" for label in labels]].set_axis(labels, axis=1)
hours = real[[f"missing hours {label}" for label in labels]].set_axis(labels, axis=1)
share = hours.div(hours.sum(axis=1), axis=0).mul(100).round(1)
pd.concat({"Số đoạn": counts, "Số giờ thiếu": hours, "% số giờ thiếu": share}, axis=1)"""),
md("""**Đọc kết quả.**

- **I-94:** khoảng 2.500 đoạn thiếu ngắn (1–6 giờ), chiếm khoảng **1/4 số giờ thiếu**. Khoảng **64% số giờ thiếu chỉ nằm trong 2 đoạn dài trên 7 ngày**: đoạn 08/2014 → 06/2015 (≈ 308 ngày) và một đoạn ≈ 10 ngày cuối 10/2013. Đoạn ngắn dễ điền; đoạn dài thì gần như phải đoán theo nhịp tuần.
- **Glasgow:** chỉ 26 đoạn. **82% số giờ thiếu nằm trong 2 đoạn dài trên 7 ngày**: ≈ 35 ngày từ 16/10/2019 (ngay sau ngày bắt đầu ghi) và ≈ 14 ngày từ 12/07/2023.

Vì vậy cách điền cần **phân biệt theo độ dài đoạn thiếu**, và với đoạn dài thì không được coi số điền là số thật. Bước 5.3 sẽ đo điền sát đến đâu theo từng độ dài.

### 5.1c — Nhìn tận mắt: thiếu ở đâu trên dòng thời gian?

**Đang làm gì.** Vẽ mỗi bộ dữ liệu thành một dải ngang theo thời gian: **xám = có dữ liệu**, **cam = thiếu**. (Ba điểm Glasgow có cùng đoạn thiếu nên chỉ vẽ một điểm.)

**Cách nhìn hình.** Vạch cam mảnh là thiếu vài giờ; khối cam to là thiếu nhiều ngày liền."""),
code("""shown = ["I-94 gốc tải về", "I-94 (bản dự án đã đổi định dạng)", "Glasgow GD0801"]
fig, axes = plt.subplots(len(shown), 1, figsize=(11, 3.6), constrained_layout=True)
for ax, name in zip(axes, shown):
    row = profile.set_index("dataset").loc[name]
    ax.axvspan(row.start, row.end, color=BAND, lw=0)
    for gap in gaps[gaps.dataset == name].itertuples():
        width = pd.Timedelta(hours=max(gap.length_hours, 6))   # đoạn 1 giờ vẫn nhìn thấy được
        ax.axvspan(gap.first_missing, gap.first_missing + width, color=ORANGE, lw=0)
    ax.set_xlim(row.start, row.end)
    ax.set_yticks([])
    ax.set_title(f"{name} — thiếu {row.missing_share:.1%} số giờ", loc="left", fontsize=10, color=INK)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(colors=MUTED, labelsize=9)
    for side in ax.spines.values():
        side.set_visible(False)
fig.suptitle("Giờ thiếu trên dòng thời gian (xám = có dữ liệu, cam = thiếu)", x=0.01, ha="left", fontsize=11, color=INK)
fig.savefig(FIG / "E5-1-gio-thieu-tren-dong-thoi-gian.png", dpi=150)
plt.show()"""),
md("""**Đọc kết quả.**

- **I-94** có một khối cam rất lớn từ 08/2014 đến khoảng 06/2015 (≈ 308 ngày). Vùng 09/2015 – 05/2016 trông như cam đặc, nhưng thực ra là **khoảng 1.570 đoạn thiếu rất ngắn** (tổng 1.839 giờ, chỉ 1 đoạn dài hơn 1 ngày) xen kẽ với giờ có dữ liệu: cảm biến ghi chập chờn chứ không tắt hẳn.
- **Glasgow** chủ yếu xám, chỉ có vài khối cam.

**Kết luận bước 5.1.** Dữ liệu thật **chắc chắn có lặp và thiếu**, khác hẳn dữ liệu synthetic đang dùng. Lặp thì dễ: gộp lại không mất gì. Thiếu thì có hai kiểu cần xử lý khác nhau: **nhiều đoạn ngắn** (dễ điền) và **vài đoạn rất dài** (chỉ điền để chuỗi liền mạch, không dùng làm đáp án). Bước 5.2 sẽ xem hệ thống hiện tại xử lý từng kiểu thế nào."""),
md("""---
## Bước 5.2 — Đưa từng bộ dữ liệu qua đúng mã hệ thống đang chạy

**Đang làm gì.** Một bộ dữ liệu đi qua 3 chặng trước khi model được train. Script `scripts/e5_system_paths.py` gọi **chính các hàm của hệ thống** (không viết lại), lần lượt cho từng bộ:

| Chặng | Hệ thống làm gì | Hàm được gọi |
| --- | --- | --- |
| A. Upload | Kiểm tra file trước khi nhận | `validate_training_csv` (`backend/app/services/datasets.py`) |
| B. Nhánh cây (RF, XGBoost, LightGBM) | Đọc file, làm sạch, cắt khoảng train, chia train/validation/test | phần dữ liệu của `run_pipeline` (`src/pipeline.py`) |
| C. Nhánh LSTM/GRU | Chuẩn hóa theo giờ (gộp lặp, chèn giờ thiếu, điền), rồi tạo feature | `prepare_hourly_time_series` → `create_time_series_features` |

Khoảng train dùng giá trị form admin tự điền: từ đầu đến cuối dataset. Bộ Hà Nội là **đối chứng**: nó phải qua hết, nếu không thì script sai chứ không phải hệ thống.

**Đoán trước.** Bước 5.1 cho thấy I-94 gốc có giờ lặp, I-94 thiếu nhiều giờ, Glasgow thiếu ít. Bạn đoán mỗi bộ sẽ dừng ở chặng nào?"""),
code("""import json
paths = json.loads((DATA / "system_paths.json").read_text(encoding="utf-8"))
def status(stage):
    return "Đạt" if stage["ok"] else f"Hỏng: {stage.get('code') or stage['error_type']}"
rows = []
for item in paths:
    neural = item["neural"]
    rows.append({
        "Bộ dữ liệu": item["dataset"],
        "A. Upload": status(item["upload"]),
        "B. Nhánh cây": status(item["tree"]),
        "Cây: giờ lặp vẫn giữ": item["tree"].get("duplicate_hours_kept"),
        "Cây: số dòng dùng": item["tree"].get("rows_used"),
        "C. Chuẩn hóa (giây)": neural["prepare"].get("seconds"),
        "C. Số giờ sau chuẩn hóa": neural["prepare"].get("hourly_rows"),
        "C. Giờ được điền": neural["prepare"].get("filled_hours"),
        "C. Tạo feature": status(neural["features"]) if "features" in neural else "-",
    })
pd.DataFrame(rows).set_index("Bộ dữ liệu")"""),
md("""**Đọc kết quả.**

- **Hà Nội (đối chứng) qua cả 3 chặng**, đúng như mong đợi: script gọi đúng mã hệ thống.
- **Glasgow (cả 3 điểm) qua cả 3 chặng.** Chuẩn hóa mất khoảng 35 giây và điền khoảng 1.420 giờ.
- **I-94 bản dự án** qua upload và nhánh cây, nhưng **nhánh LSTM/GRU hỏng ở bước tạo feature** sau khoảng 5 phút chuẩn hóa. Đây đúng là lỗi `TypeError` đã ghi từ 27/11.
- **I-94 gốc bị từ chối ngay ở upload** (`dataset_timestamp_duplicate`), nên trên hệ thống thật nó không đi tiếp được. Nếu được nhận, nó vẫn gặp hai vấn đề:
  - **nhánh cây giữ nguyên 5.161 giờ lặp**: một giờ bị tính 2–6 lần khi train và chấm điểm;
  - **nhánh LSTM/GRU** hỏng như bản dự án.
- **Nhánh cây "không hỏng" nhưng không xử lý gì.** Cây không dùng feature "lượng xe giờ trước", nên giờ thiếu không làm nó lỗi. Hậu quả là **hai nhánh nhìn hai bản dữ liệu khác nhau**: với I-94, cây dùng 40.575 dòng, còn LSTM/GRU dùng 52.551 giờ (trong đó 11.976 giờ là giờ điền). Khi so sánh model để chọn model tốt nhất, hai bên không cùng điều kiện.

### 5.2b — Vì sao LSTM/GRU hỏng với I-94 mà không hỏng với Glasgow?

**Đang làm gì.** Lỗi nằm ở `src/time_series_features.py:37`. Đoạn mã này tạo chuỗi "lượng xe dùng được cho feature": giờ nào không có số thật thì lần lượt lấy cùng giờ tuần trước → cùng giờ hôm qua → **trung vị (median) của 168 giờ trước** (dòng 37). Cột lượng xe là kiểu **số nguyên** (`Int64`). Trung vị của một số chẵn giá trị có thể ra số lẻ `.5`, ví dụ trung vị của 200 và 301 là 250,5.

**Đoán trước.** Đưa 250,5 vào cột chỉ nhận số nguyên thì pandas sẽ làm tròn hay báo lỗi?"""),
code("""demo = pd.Series([100, None, None, 300], dtype="Int64")
print("Điền 200.0 →", demo.fillna(pd.Series([None, 200.0, 200.0, None])).tolist())
try:
    demo.fillna(pd.Series([None, 250.5, 250.5, None]))
except TypeError as error:
    print("Điền 250.5 → TypeError:", error)

CACHE = DATA / "cache"   # tạo bằng scripts/e5_prepare_cache.py (chỉ trên máy, không đưa lên Git)
for key, label in [("glasgow_gd0801", "Glasgow GD0801"), ("i94_project", "I-94 bản dự án")]:
    if not (CACHE / f"{key}_hourly.pkl").exists():
        print(label, ": chưa có cache, chạy scripts/e5_prepare_cache.py trước"); continue
    hourly, audit = pd.read_pickle(CACHE / f"{key}_hourly.pkl"), pd.read_pickle(CACHE / f"{key}_audit.pkl")
    observed = hourly["traffic_volume"].where(audit["target_observed"].values)
    still_missing = observed.fillna(observed.shift(168)).fillna(observed.shift(24)).isna()
    median = observed.shift(1).rolling(168, min_periods=1).median()
    reach_line_37 = still_missing & median.notna()
    print(f"{label}: {int(reach_line_37.sum())} giờ phải dùng trung vị ở dòng 37, "
          f"trong đó {int((reach_line_37 & (median.astype(float) % 1 != 0)).sum())} giờ có trung vị lẻ .5")"""),
md("""**Đọc kết quả.**

- **Pandas báo lỗi chứ không làm tròn.** Điền 200,0 thì được, điền 250,5 thì `TypeError`.
- **I-94:** 1.179 giờ phải dùng tới trung vị ở dòng 37, trong đó 286 giờ có trung vị lẻ `.5`, nên hỏng.
- **Glasgow:** không giờ nào phải dùng tới dòng 37. Các giờ thiếu của Glasgow luôn được điền trước đó bằng "cùng giờ tuần trước" hoặc "cùng giờ hôm qua", hoặc nằm trong đoạn thiếu dài mà 168 giờ trước cũng trống. Glasgow qua được **nhờ may**, không phải vì mã đúng.

**Kết luận bước 5.2.** Hệ thống hiện tại có **4 chỗ cần sửa** để dùng được dữ liệu thật:

1. **Upload từ chối giờ lặp**, trong khi bước 5.1 cho thấy gộp giờ lặp không mất thông tin.
2. **Lỗi dòng 37**: trung vị lẻ đưa vào cột số nguyên. Sửa nhỏ: làm tròn trung vị, hoặc tính chuỗi này bằng số thực.
3. **Nhánh cây không chuẩn hóa dữ liệu**: giữ giờ lặp, và học trên bản dữ liệu khác LSTM/GRU.
4. **Chuẩn hóa chậm với dữ liệu thiếu nhiều**: I-94 mất khoảng 5 phút, Glasgow khoảng 35 giây, Hà Nội khoảng 7 giây. Bước 5.4 sẽ đo kỹ.

Trước khi sửa, bước 5.3 kiểm tra cách điền của module có **đáng tin** không: nếu điền sai nhiều thì nối nó vào khắp hệ thống cũng vô ích."""),
md("""---
## Bước 5.3 — Điền khuyết sát thực tế đến đâu?

**Đang làm gì.** Không thể chấm điểm cách điền trên giờ thật sự bị thiếu, vì không có đáp án. Cách làm: **lấy những đoạn có số thật, cố ý giấu đi, cho từng cách điền đoán lại, rồi so với số thật**. Script `scripts/e5_imputation_backtest.py` làm việc này với:

- **4 độ dài đoạn giấu:** 1 giờ, 6 giờ, 1 ngày, 7 ngày (khớp các nhóm ở bước 5.1).
- **Mỗi độ dài 5 lần chọn ngẫu nhiên** (5 seed), mỗi lần 200 / 80 / 40 / 20 đoạn. Kết quả ghi *trung bình ± độ lệch* giữa 5 lần.
- **5 cách điền:**

| Tên | Cách điền | Ai dùng |
| --- | --- | --- |
| **Module** | Cùng giờ, cùng thứ ở các tuần lân cận (±35 ngày, cả trước lẫn sau), rồi các cách dự phòng | Bước chuẩn hóa của hệ thống (`_estimate_target`) |
| **Chuỗi feature** | Cùng giờ tuần trước → cùng giờ hôm qua → trung vị 168 giờ trước → giá trị gần nhất; **chỉ nhìn quá khứ** | Feature "lượng xe giờ trước" mà model thật sự học (`build_causal_target_series`) |
| Tuần trước | Cùng giờ tuần trước (lùi tiếp từng tuần nếu cũng thiếu) | Cách đoán đơn giản để so |
| Nối thẳng | Đường thẳng giữa giờ thật trước và sau đoạn | Cách đoán đơn giản để so |
| Giờ trước | Lặp lại số thật cuối cùng trước đoạn | Cách đoán đơn giản để so |

**Vì sao có hai cách của hệ thống?** Module được nhìn cả dữ liệu **phía sau** chỗ thiếu, nên điền sát hơn. Nhưng số đó **không được đưa vào model**: lúc dự báo thật, ta không biết tương lai. Model chỉ dùng "chuỗi feature", vốn chỉ nhìn quá khứ.

**Chỉ số:** WAPE = tổng số xe đoán lệch / tổng số xe thật (%). Đây là chỉ số dự án đã chọn ở E1 để so giữa các bộ dữ liệu có lượng xe rất khác nhau: Glasgow trung bình khoảng 155 xe/giờ, I-94 khoảng 3.291 xe/giờ.

**Đoán trước.** Với đoạn thiếu 1 giờ, cách nào thắng? Còn đoạn 7 ngày thì sao?"""),
code("""backtest = pd.concat([pd.read_csv(DATA / "imputation_backtest.csv"),
                      pd.read_csv(DATA / "imputation_backtest_causal.csv")], ignore_index=True)
NAMES = {"module": "Module", "causal": "Chuỗi feature", "last_week": "Tuần trước",
         "linear": "Nối thẳng", "last_value": "Giờ trước"}
LENGTHS = {1: "1 giờ", 6: "6 giờ", 24: "1 ngày", 168: "7 ngày"}
print("Số giờ không điền được:", int(backtest.missing_estimates.sum()))
summary = backtest.groupby(["dataset", "length_hours", "method"]).WAPE_percent.agg(["mean", "std"])
cell = (summary["mean"].round(1).astype(str) + " ± " + summary["std"].round(1).astype(str)).unstack("method")
cell = cell[list(NAMES)].rename(columns=NAMES).rename(index=LENGTHS, level=1)
cell.index.names = ["Bộ dữ liệu", "Đoạn giấu"]
cell"""),
code("""BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"   # thứ tự màu đã kiểm (dataviz)
COLORS = {"module": BLUE, "causal": ORANGE, "linear": AQUA, "last_value": YELLOW}
MARKERS = {"module": "o", "causal": "s", "linear": "^", "last_value": "D"}

def end_labels(ax, x, items, min_gap=0.06):
    # Tên đặt cuối mỗi đường; giãn theo chiều dọc để không chồng nhau (min_gap = phần chiều cao trục).
    low, high = ax.get_ylim()
    gap = (high - low) * min_gap
    placed = []
    for text, y in sorted(items, key=lambda item: item[1]):
        y = max(y, placed[-1] + gap) if placed else y
        placed.append(y)
        ax.annotate(text, (x, y), xytext=(10, 0), textcoords="offset points", va="center",
                    fontsize=9, color=INK, annotation_clip=False)

mean_wape = summary["mean"].unstack("method")
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, constrained_layout=True)
for ax, dataset in zip(axes, mean_wape.index.get_level_values(0).unique()):
    data = mean_wape.loc[dataset]
    x = range(len(data))
    for method, color in COLORS.items():
        ax.plot(x, data[method], color=color, lw=2, marker=MARKERS[method], ms=8, mec="white", mew=2)
    ax.set_xticks(list(x), [LENGTHS[length] for length in data.index])
    ax.set_xlim(-0.2, len(data) + 0.6)
    ax.set_ylim(0, 72)
    end_labels(ax, len(data) - 1, [(NAMES[m], data[m].iloc[-1]) for m in COLORS])
    ax.set_title(dataset, loc="left", fontsize=10, color=INK)
    ax.grid(axis="y", color=BAND, lw=1)
    ax.tick_params(colors=MUTED, labelsize=9)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
axes[0].set_ylabel("WAPE (%) — càng thấp càng sát", color=MUTED)
fig.suptitle("Điền đoạn giấu: sai số theo độ dài đoạn (trung bình 5 lần chọn)", x=0.01, ha="left", fontsize=11, color=INK)
fig.savefig(FIG / "E5-2-sai-so-dien-theo-do-dai.png", dpi=150)
plt.show()"""),
md("""**Đọc kết quả** (bảng và hình trên).

- **Đoạn 6 giờ, 1 ngày, 7 ngày: Module thắng ở cả 5 lần chọn, trên cả hai bộ dữ liệu.** Sai khoảng 16–20% với Glasgow và 7–9% với I-94.
- **Đoạn 1 giờ: Nối thẳng nhỉnh hơn Module một chút** (Glasgow 15,6% so với 16,3%; I-94 7,7% so với 8,0%). Chênh lệch nhỏ, xấp xỉ độ lệch giữa các lần chọn. Thiếu 1 giờ thì hai giờ hai bên gần như quyết định giá trị.
- **Nối thẳng và Giờ trước sụp đổ khi đoạn dài**: 40–67% với đoạn 1 ngày trở lên. Đường thẳng không có giờ cao điểm.
- **Chuỗi feature (model thật sự dùng) kém Module khoảng 2–5 điểm %**, gần bằng "Tuần trước". Đây là cái giá của việc không nhìn tương lai, và là thiết kế đúng: nếu feature được nhìn tương lai thì điểm đánh giá model sẽ đẹp giả.
- **Glasgow sai nhiều hơn I-94 tính theo %**, vì đường ở Glasgow vắng (≈ 155 xe/giờ). Lệch vài chục xe đã thành phần trăm lớn.

### 5.3b — Nhìn một đoạn cụ thể

**Đang làm gì.** Vẽ một đoạn 24 giờ của I-94 bị giấu (bắt đầu 9 giờ sáng thứ Tư 14/11/2012): số thật và số mỗi cách điền.

**Cách nhìn hình.** Đường đen là số thật. Cách điền nào bám theo nhịp lên xuống của đường đen là tốt."""),
code("""examples = pd.read_csv(DATA / "imputation_examples.csv", parse_dates=["date_time"])
example = examples[(examples.dataset == "I-94 (bản dự án)") & (examples.length_hours == 24)]
fig, ax = plt.subplots(figsize=(11, 3.8), constrained_layout=True)
ax.plot(example.date_time, example.actual, color=INK, lw=2.5)
for method in ["module", "linear", "last_value"]:
    ax.plot(example.date_time, example[method], color=COLORS[method], lw=2, marker=MARKERS[method], ms=5,
            mec="white", mew=1)
ax.set_ylim(0, 7800)
end_labels(ax, example.date_time.iloc[-1], [("Số thật", example.actual.iloc[-1])]
           + [(NAMES[m], example[m].iloc[-1]) for m in ["module", "linear", "last_value"]])
ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M\\n%d/%m"))
ax.set_ylabel("Xe/giờ", color=MUTED)
ax.grid(axis="y", color=BAND, lw=1)
ax.tick_params(colors=MUTED, labelsize=9)
for side in ["top", "right", "left"]:
    ax.spines[side].set_visible(False)
ax.set_title("I-94: đoạn 24 giờ bị giấu, số thật và số điền", loc="left", fontsize=11, color=INK)
fig.savefig(FIG / "E5-3-vi-du-doan-24-gio.png", dpi=150)
plt.show()
print({NAMES[m]: round(float((example[m] - example.actual).abs().mean())) for m in ["module", "linear", "last_value"]},
      "xe/giờ lệch trung bình")"""),
md("""**Đọc kết quả.**

- **Module bám theo nhịp ngày**: buổi tối giảm, đêm thấp, sáng hôm sau tăng lại. Có lệch nhưng đúng hình dạng.
- **Nối thẳng là một đường gần như phẳng** giữa 9 giờ sáng hôm trước và 9 giờ sáng hôm sau, nên bỏ qua hẳn cả đêm vắng xe.
- **Giờ trước giữ nguyên một số suốt 24 giờ.**

**Một trường hợp Module sai nhiều (ghi lại để không giấu).** Trong các ví dụ có một đoạn 6 giờ của I-94 bắt đầu sáng 23/11/2012, **ngày sau Lễ Tạ ơn ở Mỹ**. Lượng xe thật thấp bất thường, còn Module lấy các thứ Sáu bình thường gần đó nên đoán cao gấp đôi. Module chưa xét ngày lễ khi điền lượng xe.

**Kết luận bước 5.3.**

1. **Cách điền của module đáng tin**: tốt nhất ở mọi độ dài từ 6 giờ trở lên, sai khoảng 7–20% tùy bộ dữ liệu. Không cần thay thuật toán.
2. **Đoạn 1 giờ** nối thẳng nhỉnh hơn một chút. Có thể cân nhắc cho đoạn rất ngắn, nhưng lợi ích nhỏ.
3. **Model không học trên số điền của module.** Feature dùng chuỗi chỉ nhìn quá khứ (sai thêm 2–5 điểm %, đúng thiết kế), và đáp án chỉ lấy giờ thật. Vì vậy dù có đoạn thiếu 10 tháng, điểm đánh giá model vẫn trung thực.
4. **Giới hạn:** ngày lễ, ngày bất thường điền sai nhiều. Nên báo cho admin bao nhiêu % giờ là giờ điền.

Bước 5.4 đo vì sao chuẩn hóa I-94 mất khoảng 5 phút và cách làm nhanh hơn."""),
md("""---
## Bước 5.4 — Chuẩn hóa mất bao lâu, chậm ở đâu?

**Đang làm gì.** Ở bước 5.2, chuẩn hóa Hà Nội mất 7 giây, Glasgow 35 giây, I-94 tới 5 phút. Script `scripts/e5_profile_preparation.py` chạy lại đúng các chặng con của `prepare_hourly_time_series`, bấm giờ từng chặng, và dùng **profiler** (công cụ đếm thời gian từng hàm) để chỉ ra hàm nào tốn thời gian nhất.

Profiler làm mọi thứ chậm khoảng gấp đôi, nên số giây ở đây chỉ dùng để xem **tỉ lệ**. Thời gian thật lấy ở bước 5.2.

**Đoán trước.** Chặng nào chậm nhất: gộp giờ lặp, chèn giờ thiếu, điền giờ thiếu, hay báo cáo chất lượng?"""),
code("""timing = pd.read_csv(DATA / "preparation_timing.csv").set_index("dataset")
STEP_NAMES = {"aggregate_duplicate_hours": "Gộp giờ lặp", "insert_missing_hours": "Chèn giờ thiếu",
              "impute_missing_hours": "Điền giờ thiếu", "round_to_source_format": "Làm tròn",
              "evaluate_target_imputation_quality": "Báo cáo: tự chấm cách điền",
              "rest_of_quality_report": "Báo cáo: phần còn lại"}
share = timing[list(STEP_NAMES)].div(timing.total_seconds, axis=0).mul(100).round(1).rename(columns=STEP_NAMES)
share.insert(0, "Giờ được điền", timing.filled_hours)
share.insert(1, "Tổng (giây, có profiler)", timing.total_seconds)
share"""),
md("""**Đọc kết quả** (các cột chặng là % tổng thời gian).

- **Gộp giờ lặp, chèn giờ thiếu, làm tròn gần như không tốn thời gian.**
- **Với dữ liệu thật, gần như toàn bộ thời gian là "Điền giờ thiếu"**: khoảng 91% ở Glasgow, 99% ở I-94.
- **Với Hà Nội (không thiếu giờ nào), phần tốn nhất là báo cáo tự chấm cách điền**: khoảng 8 giây, cố định với mọi bộ dữ liệu vì luôn thử 500 giờ.

### 5.4b — Trong bước điền, hàm nào tốn nhất?"""),
code("""hot = pd.read_csv(DATA / "preparation_hotspots.csv")
FUNCTION_NAMES = {"_estimate_numeric_from_seasonality": "Điền cột thời tiết dạng số (nhiệt độ, độ ẩm…)",
                  "_estimate_weather_pair": "Điền loại thời tiết (chữ)",
                  "_estimate_target": "Điền lượng xe",
                  "_seasonal_candidates": "  ↳ tìm các giờ 'cùng giờ, cùng thứ' lân cận",
                  "_climatology_candidates": "  ↳ tìm các giờ cùng tháng, cùng giờ"}
view = hot[hot.function.isin(FUNCTION_NAMES) & (hot.dataset != "Hà Nội")].copy()   # Hà Nội không có giờ thiếu
view["Việc"] = view.function.map(FUNCTION_NAMES)
total = timing.impute_missing_hours.rename("impute")
view = view.join(total, on="dataset")
view["% thời gian điền"] = (view.cumulative_seconds / view.impute * 100).round(0)
view.pivot_table(index="Việc", columns="dataset", values=["calls", "% thời gian điền"], sort=False)"""),
md("""**Đọc kết quả.**

Số lần gọi "Điền lượng xe" gồm cả 500 lần của báo cáo tự chấm (Glasgow 1.420 + 500).

- **Phần tốn nhất không phải điền lượng xe, mà là điền ~10 cột thời tiết.** Với I-94, điền cột thời tiết dạng số chiếm khoảng 76% thời gian điền, loại thời tiết khoảng 11%, còn lượng xe chỉ khoảng 10%.
- **Nguyên nhân là tìm đi tìm lại cùng một thứ.** Với mỗi giờ thiếu, module tìm các giờ "cùng giờ, cùng thứ" lân cận **riêng cho từng cột**. I-94 có 11.976 giờ thiếu nhưng hàm tìm kiếm bị gọi khoảng **190.000 lần**. Trong khi đó, các giờ lân cận của một giờ thiếu là như nhau với mọi cột.

### 5.4c — Thời gian tăng theo số giờ thiếu như thế nào?

**Đang làm gì.** Đặt thời gian chuẩn hóa thật (bước 5.2, không profiler) cạnh số giờ phải điền.

**Đoán trước.** Nếu mỗi giờ thiếu tốn một lượng thời gian gần như cố định, các điểm sẽ nằm trên một đường thẳng."""),
code("""points = pd.DataFrame([{"dataset": item["dataset"], "filled": item["neural"]["prepare"]["filled_hours"],
                        "seconds": item["neural"]["prepare"]["seconds"]} for item in paths])
with_gaps = points[points.filled > 0]
ms_per_hour = ((with_gaps.seconds - points.seconds[points.filled == 0].mean()) / with_gaps.filled * 1000)
print(points.to_string(index=False))
print(f"Mỗi giờ thiếu tốn khoảng {ms_per_hour.mean():.0f} ms (từ {ms_per_hour.min():.0f} đến {ms_per_hour.max():.0f} ms)")
fig, ax = plt.subplots(figsize=(7, 3.6), constrained_layout=True)
ax.scatter(points.filled, points.seconds, s=64, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
for label, group in points.assign(short=points.dataset.str.replace(r" \\(.*\\)", "", regex=True)
                                  .str.replace(r"Glasgow GD\\d+", "Glasgow (3 điểm)", regex=True)).groupby("short"):
    ax.annotate(label, (group.filled.mean(), group.seconds.mean()), xytext=(8, -4), textcoords="offset points",
                fontsize=9, color=INK)
ax.set_xlim(-500, 15500)
ax.set_xlabel("Số giờ phải điền", color=MUTED)
ax.set_ylabel("Thời gian chuẩn hóa (giây)", color=MUTED)
ax.grid(color=BAND, lw=1)
ax.tick_params(colors=MUTED, labelsize=9)
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
ax.set_title("Thời gian chuẩn hóa tăng theo số giờ thiếu (máy dev, không profiler)", loc="left", fontsize=10, color=INK)
fig.savefig(FIG / "E5-4-thoi-gian-theo-gio-thieu.png", dpi=150)
plt.show()"""),
md("""**Đọc kết quả.**

- **Các điểm gần như thẳng hàng:** mỗi giờ thiếu tốn khoảng **22 ms** (20–26 ms) trên máy dev, cộng khoảng 7 giây cố định (báo cáo tự chấm). Từ đó ước lượng được: dữ liệu 5 năm thiếu 30% (khoảng 13.000 giờ) sẽ mất khoảng 5–6 phút.
- **Ngoài lúc train, cái chậm này còn ảnh hưởng tới dự báo.** Phần dự báo (`backend/app/services/predictions.py`, `_hourly_context_cached`) cũng chạy chuẩn hóa **trên cả bộ dữ liệu**, lưu tạm trong bộ nhớ từng pod API. Với dữ liệu như I-94, **lần dự báo đầu tiên trên mỗi pod sau mỗi lần khởi động hoặc phát hành phải chờ vài phút**: pod API chỉ có 1 CPU, có thể còn chậm hơn máy dev. Hai nhánh LSTM và GRU trên Kaggle cũng mỗi nhánh tự chuẩn hóa lại từ đầu.

**Kết luận bước 5.4.**

1. **Chậm nằm ở bước điền**, cụ thể là điền ~10 cột thời tiết, vì mỗi cột tự tìm lại các giờ lân cận. Hai cách sửa:
   - **Tìm các giờ lân cận một lần cho mỗi giờ thiếu, dùng chung cho mọi cột.** Công thức không đổi nên kết quả phải giống hệt từng con số (kiểm được bằng cách so file trước và sau sửa). Dự kiến nhanh lên nhiều lần.
   - **Chuẩn hóa một lần lúc upload rồi lưu lại** (file đã chuẩn hóa + cờ giờ thật/giờ điền), để train và dự báo dùng lại, không ai phải tính lại.
2. **Báo cáo tự chấm cách điền** tốn khoảng 7–8 giây cố định. Chấp nhận được nếu chỉ chạy một lần lúc upload.

Bước 5.5 gom kết quả 5.1–5.4 thành quy tắc và ngưỡng cụ thể cho hệ thống."""),
md("""---
## Bước 5.5 — Quy tắc và ngưỡng cho hệ thống (người dùng duyệt 13/12)

Bản đầu (Q1–Q9) có chỗ mâu thuẫn: dataset tối thiểu 6 tháng nhưng khoảng train tối thiểu 60 ngày. Người dùng yêu cầu rà lại logic. Đọc mã thêm thấy dữ liệu thật nằm trong quá khứ, trong khi dự báo, Model Quality, drift và bước kiểm sau phát hành của CD đều cần **dữ liệu sau ngày kết thúc train**. Bảng dưới sắp theo đường đi của dữ liệu; **mỗi ngưỡng phía trước chứa đủ ngưỡng phía sau**.

| Chặng | # | Quy tắc | Bằng chứng |
| --- | --- | --- | --- |
| Upload | U1 | **Kiểm tra trước, lưu sau**: admin bấm "Kiểm tra", server quét bằng chính hàm của hệ thống, chưa lưu gì; đạt thì mới bấm "Lưu dataset". Giờ lặp được **gộp lúc lưu và lưu bản đã gộp** (mọi chỗ phía sau đọc cùng một bản), giữ file gốc riêng. Lúc lưu kiểm lại lần nữa; không đạt thì không lưu file. | 5.1: 5.161 dòng lặp, 0 giờ lượng xe khác nhau. Mã: dự báo, drift, nhánh cây đọc thẳng file gốc. Hiện file hỏng vẫn bị lưu. |
| | U2 | Từ chối khi **dưới 90 ngày giờ thật** (= 60 ngày train tối thiểu + 30 ngày sau train). Không từ chối vì tỉ lệ thiếu. | 5.3: model chỉ học và chấm trên giờ thật. |
| | U3 | Báo cáo khi kiểm tra (chỉ đếm, dưới 1 giây): dòng lặp sẽ gộp, giờ lặp có lượng xe khác nhau, % giờ thiếu, số đoạn thiếu, đoạn dài nhất, số giờ thật. Cảnh báo khi thiếu > 20% hoặc đoạn thiếu > 7 ngày. Thanh tiến độ theo phần gửi file. | 5.1, 5.3 (ngày lễ, đoạn dài điền kém). |
| Khoảng train | T1 | Ít nhất **60 ngày giờ thật** trong khoảng train. | Sự cố HN 12/12; mỗi fold CV dài hơn 1 tuần + 3 ngày; lượt hoàn tất ngắn nhất 122 ngày. |
| | T2 | Chừa ít nhất **30 ngày dữ liệu sau ngày kết thúc train**; form mặc định kết thúc = sớm hơn trong "hôm qua" và "cuối dataset − 30 ngày". | `predictions._production_frame` báo 409 khi không có dòng sau train; CD gọi trang dự báo của mọi vùng active, lỗi là rollback. |
| | T3 | Form chặn trước (ngày trong khoảng dataset, nút Train mờ kèm lý do); API chặn dự phòng; retrain tự động giữ nguyên. | Không âm thầm đổi lựa chọn của admin. |
| Train | P1 | Sửa dòng 37: tính bằng số thực. | 5.2. |
| | P2 | Nhánh cây dùng dữ liệu đã chuẩn hóa; synthetic phải cho kết quả trùng bản cũ. | 5.2. |
| | P3 | Tăng tốc bước điền (tìm giờ lân cận một lần cho mỗi giờ thiếu); kết quả giống hệt. | 5.4. |
| Dự báo / CD | S1 | Sau P3, **đo chuẩn hóa I-94 trên pod thật**; không dưới 90 giây với khoảng dư rõ thì lưu sẵn dữ liệu đã chuẩn hóa. **Chưa Activate model dữ liệu thật cho tới khi đo xong.** | 5.4; `scripts/cicd/role_probe.py` timeout 90 s. |
| | S2 | Kiểm drift với dữ liệu quá khứ; lỗi thì bỏ qua vùng đó với trạng thái rõ ràng. | `drift_monitoring` dùng giờ hiện tại. |
| Không làm lúc này | — | Xét ngày lễ khi điền; "đồng hồ mô phỏng" cho dữ liệu quá khứ (khối riêng nếu cần demo). | 5.3. |

Dữ liệu thật đưa vào **vùng mới "Glasgow"** (người dùng tạo trên trang admin). Không đổi cấu trúc database (báo cáo và đường dẫn file gốc lưu trong JSON/kho file), để pod nháp thử được và không cần migration.

**Cách kiểm sau khi sửa:** test viết trước; synthetic Hà Nội/HCM trùng kết quả cũ; Glasgow, I-94 chạy hết pipeline trên máy; đo tốc độ điền trước/sau ≥ 5 lần; người dùng thử kiểm tra/lưu dataset và chặn khoảng train trên pod nháp; đo S1 trên pod nháp; sau phát hành train thật Glasgow, I-94 và train lại HCM để so."""),
]

nb = nbformat.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python"},
})
NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(OUT.parent)}}).execute()
nbformat.write(nb, OUT)
print("Wrote", OUT)
