"""E5 step 5.1 — measure duplicate and missing hours in every dataset the project holds.

Reads CSV files only (no cluster call). Writes:
  experiments/outputs/e5/dataset_profile.csv  one row per dataset
  experiments/outputs/e5/gaps.csv             one row per run of missing hours
Usage: python -X utf8 experiments/scripts/e5_profile_datasets.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "outputs" / "e5"

# (short name, kind, path). Kind follows experiments/README.md rule 1.
DATASETS = [
    ("Glasgow GD0801", "thật", "data/real/glasgow/TrafficVolumeData_Glasgow_GD0801_A_2019_2023.csv"),
    ("Glasgow GD1351", "thật", "data/real/glasgow/TrafficVolumeData_Glasgow_GD1351_R_2019_2023.csv"),
    ("Glasgow GD1501", "thật", "data/real/glasgow/TrafficVolumeData_Glasgow_GD1501_A_2019_2023.csv"),
    ("I-94 (bản dự án đã đổi định dạng)", "thật", "data/real/i94-minneapolis/TrafficVolumeData_I94_Minneapolis_2012_2018.csv"),
    ("I-94 gốc tải về", "thật", "data/raw/TrafficVolumeData_original_2012_2017.csv"),
    ("Hà Nội", "synthetic", "data/synthetic/TrafficVolumeData_Hanoi_2026_2030_synthetic.csv"),
    ("Hồ Chí Minh", "synthetic", "data/synthetic/TrafficVolumeData_HCM_2015_2030_synthetic.csv"),
]

BUCKETS = [(1, 6, "1–6 giờ"), (7, 24, "7–24 giờ"), (25, 168, "1–7 ngày"), (169, None, "trên 7 ngày")]


def profile(name, kind, path):
    raw = pd.read_csv(ROOT / path, usecols=["date_time", "traffic_volume"])
    times = pd.to_datetime(raw["date_time"], errors="raise")
    per_hour = raw.assign(date_time=times).groupby("date_time")["traffic_volume"]
    unique_hours = times.drop_duplicates().sort_values().reset_index(drop=True)
    full_span = pd.date_range(unique_hours.iloc[0], unique_hours.iloc[-1], freq="h")

    # A gap is a run of consecutive missing hours between two present hours.
    step = unique_hours.diff().dt.total_seconds().div(3600)
    gap_rows = step[step > 1]
    gaps = pd.DataFrame({
        "dataset": name,
        "first_missing": unique_hours.shift(1)[gap_rows.index] + pd.Timedelta(hours=1),
        "length_hours": (gap_rows - 1).astype(int),
    })

    row = {
        "dataset": name, "kind": kind, "file": path,
        "start": unique_hours.iloc[0], "end": unique_hours.iloc[-1],
        "rows": len(raw), "hours_in_span": len(full_span),
        "duplicate_rows": int(times.duplicated().sum()),
        "hours_with_duplicates": int((per_hour.size() > 1).sum()),
        "max_rows_per_hour": int(per_hour.size().max()),
        "hours_with_conflicting_traffic": int((per_hour.nunique() > 1).sum()),
        "missing_hours": len(full_span) - len(unique_hours),
        "gap_count": len(gaps),
        "longest_gap_hours": int(gaps.length_hours.max()) if len(gaps) else 0,
    }
    row["missing_share"] = row["missing_hours"] / row["hours_in_span"]
    for low, high, label in BUCKETS:
        chosen = gaps.length_hours.ge(low) & (gaps.length_hours.le(high) if high else True)
        row[f"gaps {label}"] = int(chosen.sum())
        row[f"missing hours {label}"] = int(gaps.length_hours[chosen].sum())
    return row, gaps


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, all_gaps = [], []
    for name, kind, path in DATASETS:
        row, gaps = profile(name, kind, path)
        rows.append(row)
        all_gaps.append(gaps)
        print(f"{name:36} rows {row['rows']:>7}  duplicate rows {row['duplicate_rows']:>5}  "
              f"missing {row['missing_hours']:>6} ({row['missing_share']:.1%})  longest {row['longest_gap_hours']} h")
    pd.DataFrame(rows).to_csv(OUT / "dataset_profile.csv", index=False)
    pd.concat(all_gaps, ignore_index=True).to_csv(OUT / "gaps.csv", index=False)
    print("Saved", OUT / "dataset_profile.csv", "and", OUT / "gaps.csv")


if __name__ == "__main__":
    main()
