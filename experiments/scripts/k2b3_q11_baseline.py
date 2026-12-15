"""K2 block 3, question 1.1: is the active model better than "same hour last week"?

Rebuilds the production random forest offline with the project's own pipeline functions
(same window, final_test_ratio 0.15, seed 42), checks its final-test MAE against the value
the production run recorded, then scores it the way Model Quality does
(backend/app/services/model_quality.py::_error_share: same wall-clock hour 168 h earlier,
only hours where both exist) on (a) the final test part and (b) the first 28 days with data after train_end.
Nothing touches the database, object storage or the cluster.

Usage: python experiments/scripts/k2b3_q11_baseline.py
"""
import json
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "preprocess.py").is_file())
sys.path.insert(0, str(ROOT))
import pandas as pd  # noqa: E402

from src.pipeline import evaluate, train_random_forest  # noqa: E402
from src.preprocess import load_observed_target_data, preprocess, split_data  # noqa: E402

CASES = [  # region, dataset, production window, production run, production RF test MAE
    ("Glasgow", "data/real/glasgow/TrafficVolumeData_Glasgow_GD0801_A_2019_2023.csv",
     "2019-10-01", "2020-01-10", "07f38ab7", 37.81),
    ("Minneapolis", "data/real/i94-minneapolis/TrafficVolumeData_I94_Minneapolis_2012_2018.csv",
     "2013-01-01", "2015-01-01", "05de7084", 213.28),
]
AFTER_DAYS = 28


def compare(when, actual, predicted, last_week):
    rows = pd.DataFrame({"when": pd.to_datetime(when).to_numpy(), "actual": list(actual), "pred": list(predicted)})
    rows["past"] = rows["when"].map(lambda t: last_week.get(t - pd.Timedelta(hours=168)))
    rows = rows.dropna(subset=["past"])
    rows = rows[rows["past"] >= 0]
    model_mae = (rows["actual"] - rows["pred"]).abs().mean()
    naive_mae = (rows["actual"] - rows["past"]).abs().mean()
    return {"hours": int(len(rows)), "model_MAE": round(float(model_mae), 2), "last_week_MAE": round(float(naive_mae), 2),
            "change_percent": round(float((model_mae - naive_mae) / naive_mae * 100), 1),
            "model_WAPE_percent": round(float((rows["actual"] - rows["pred"]).abs().sum() / rows["actual"].sum() * 100), 1)}


def main():
    results = {}
    for region, path, start, end, run, prod_mae in CASES:
        raw = load_observed_target_data(str(ROOT / path))
        df = preprocess(raw)
        last_week = dict(zip(df["date_time"], df["traffic_volume"]))
        window = df[(df["date_time"] >= start) & (df["date_time"] < end)].copy()
        train_part, val_part, test_part = split_data(window, final_test_ratio=0.15)
        development = pd.concat([train_part, val_part], ignore_index=True).sort_values("date_time")
        dropped = ["traffic_volume", "date_time"]
        model = train_random_forest(development.drop(dropped, axis=1), development["traffic_volume"], 42)
        test_pred = model.predict(test_part.drop(dropped, axis=1))
        test_mae, _, _ = evaluate(test_part["traffic_volume"], test_pred)
        # From the first hour with data after train_end (I-94 has no data from 2014-08 to 2015-06).
        first_after = df.loc[df["date_time"] >= end, "date_time"].min()
        after = df[(df["date_time"] >= first_after) & (df["date_time"] < first_after + pd.Timedelta(days=AFTER_DAYS))]
        after_pred = model.predict(after.drop(dropped, axis=1))
        results[region] = {
            "run": run, "window": [start, end], "production_test_MAE": prod_mae,
            "offline_test_MAE": round(float(test_mae), 2),
            "final_test": {"from": str(test_part["date_time"].min()), "to": str(test_part["date_time"].max()),
                           **compare(test_part["date_time"], test_part["traffic_volume"], test_pred, last_week)},
            "after_train_28d": {"from": str(after["date_time"].min()), "to": str(after["date_time"].max()),
                                **compare(after["date_time"], after["traffic_volume"], after_pred, last_week)},
        }
        print(region, json.dumps(results[region], ensure_ascii=False), flush=True)
    out = ROOT / "experiments" / "outputs" / "k2b3" / "q11_baseline.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
