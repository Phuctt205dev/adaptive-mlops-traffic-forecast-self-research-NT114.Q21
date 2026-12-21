"""Build the bike rentals dataset (second forecasting problem) in its upload schema.

Usage (from the repository root):
    python data/real/build_bike_dataset.py fetch   # download the UCI archive into data/real/bike-sharing-dc/source/
    python data/real/build_bike_dataset.py build   # write the bike rentals CSV
    python data/real/build_bike_dataset.py check   # run the website's dataset validator offline

Source: UCI Bike Sharing (Capital Bikeshare, Washington DC, 2011-2012), CC BY 4.0,
doi:10.24432/C5W894; cite Fanaee-T and Gama (2013). The columns follow the
``BIKE_RENTALS`` profile in ``src/problem_profiles.py``:

- ``date_time``: the source date + hour, local wall-clock time of Washington DC.
- ``is_holiday``: "Holiday" on the 21 days the source marks as a DC holiday, else "None"
  (the source gives no holiday names).
- ``temperature``, ``feels_like_temperature`` (deg C): the source's normalised values
  turned back with the hourly formula of the UCI page, (t - t_min) / (t_max - t_min) with
  t_min = -8, t_max = +39 for temp and t_min = -16, t_max = +50 for atemp "(only in hourly
  scale)". The Readme's "divided to 41 / 50 (max)" is the daily file's scale: read that
  way, Washington DC would never drop below 0.8 deg C in two winters.
- ``humidity`` (%), ``wind_speed``: normalised values times 100 and 67 (Readme and UCI
  page agree). Neither gives a unit for wind speed.
- ``weather_situation``: the source's four weather classes as text.
- ``rentals``: the hourly rental count ``cnt``. ``casual`` and ``registered`` are left
  out because they add up to the target; the calendar columns (season, month, weekday,
  working day) are left out because the system derives them from ``date_time``.

Rentals are never invented: the 165 hours the source lacks stay absent and the
training pipeline marks them as unobserved.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FOLDER = HERE / "bike-sharing-dc"
ARCHIVE = FOLDER / "source" / "bike_sharing_dataset.zip"
OUTPUT = FOLDER / "BikeRentals_Washington_DC_2011_2012.csv"

UCI_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
ARCHIVE_SHA256 = "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"
COLUMNS = ["date_time", "is_holiday", "temperature", "feels_like_temperature", "humidity",
           "wind_speed", "weather_situation", "rentals"]
# UCI page, hourly scale: temp t_min=-8, t_max=+39; atemp t_min=-16, t_max=+50.
TEMPERATURE_RANGE = {"temp": (-8, 39), "atemp": (-16, 50)}
# Readme and UCI page: "hum ... divided to 100 (max)", "windspeed ... divided to 67 (max)".
SCALE = {"hum": 100, "windspeed": 67}
WEATHER_SITUATIONS = {1: "Clear", 2: "Mist", 3: "Light rain or snow", 4: "Heavy rain or snow"}


def download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "bike-dataset-builder/1.0"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return response.read()


def fetch() -> None:
    content = download(UCI_URL)
    digest = hashlib.sha256(content).hexdigest()
    if digest != ARCHIVE_SHA256:
        raise SystemExit(f"UCI archive sha256 {digest} does not match {ARCHIVE_SHA256}.")
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    ARCHIVE.write_bytes(content)
    print(f"  {ARCHIVE.relative_to(ROOT)}  {len(content):,} bytes  sha256 {digest[:12]}")


def read_source() -> pd.DataFrame:
    content = ARCHIVE.read_bytes()
    if hashlib.sha256(content).hexdigest() != ARCHIVE_SHA256:
        raise SystemExit("The stored UCI archive does not match its recorded sha256; run fetch again.")
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        return pd.read_csv(io.BytesIO(archive.read("hour.csv")))


def denormalise(values: pd.Series, low: float, high: float) -> pd.Series:
    return (values * (high - low) + low).round(2)


def convert(source: pd.DataFrame) -> pd.DataFrame:
    times = pd.to_datetime(source["dteday"]) + pd.to_timedelta(source["hr"], unit="h")
    if times.duplicated().any():
        raise SystemExit("The source repeats an hour.")
    if not (source["casual"] + source["registered"] == source["cnt"]).all():
        raise SystemExit("casual + registered no longer equals cnt; re-read the source.")
    unknown = set(source["weathersit"]) - set(WEATHER_SITUATIONS)
    if unknown:
        raise SystemExit(f"Unknown weather situations: {sorted(unknown)}.")
    output = pd.DataFrame({
        "date_time": times.dt.strftime("%Y-%m-%d %H:%M:%S"),
        "is_holiday": source["holiday"].map({0: "None", 1: "Holiday"}),
        "temperature": denormalise(source["temp"], *TEMPERATURE_RANGE["temp"]),
        "feels_like_temperature": denormalise(source["atemp"], *TEMPERATURE_RANGE["atemp"]),
        "humidity": (source["hum"] * SCALE["hum"]).round().astype(int),
        "wind_speed": (source["windspeed"] * SCALE["windspeed"]).round(1),
        "weather_situation": source["weathersit"].map(WEATHER_SITUATIONS),
        "rentals": source["cnt"].astype(int),
    })[COLUMNS]
    return output.sort_values("date_time").reset_index(drop=True)


def build() -> None:
    source = read_source()
    output = convert(source)
    output.to_csv(OUTPUT, index=False, lineterminator="\n")
    hours = pd.to_datetime(output["date_time"])
    expected = pd.date_range(hours.min(), hours.max(), freq="h")
    digest = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()[:12]
    print(f"{OUTPUT.relative_to(ROOT)}  sha256 {digest}  rows {len(output):,}  "
          f"{hours.min()} .. {hours.max()}  missing hours {len(expected) - len(output)}  "
          f"holiday days {output.loc[output.is_holiday != 'None', 'date_time'].str[:10].nunique()}")


def check() -> None:
    sys.path.insert(0, str(ROOT))
    from backend.app.services.datasets import validate_training_csv
    result = validate_training_csv(OUTPUT.read_bytes())
    print(f"{OUTPUT.name}: valid, {result.row_count:,} rows, {result.start_at} .. {result.end_at}, "
          f"contract {result.contract_version}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("fetch", "build", "check"))
    {"fetch": fetch, "build": build, "check": check}[parser.parse_args().command]()
