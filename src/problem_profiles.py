"""Problem profiles: the columns of one hourly forecasting problem, declared once.

The shared core (dataset checks, hourly preparation, features, training, forecasts,
drift and model quality) reads its columns from a ``ProblemProfile`` instead of naming
traffic columns. A new hourly problem is added by declaring one profile and converting
its data to the CSV layout the profile describes; the core is not edited.

Every problem shares two framework columns: ``date_time`` (one timestamp per row) and
``is_holiday`` (a holiday name, or empty / "None" on an ordinary day). A conversion
script maps the source data onto them. Everything else is declared by the profile:
the target, the numeric inputs with their checks and rounding, and the text inputs.

Profiles travel with their data: the dataset row records ``contract_version`` and a
training run copies the whole profile into ``configuration_json["problem_profile"]``,
so a Kaggle worker and every later forecast read the exact profile the model was
trained with. Runs and models saved before profiles existed are traffic.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

TIME_COLUMN = "date_time"
HOLIDAY_COLUMN = "is_holiday"
CONFIGURATION_KEY = "problem_profile"


@dataclass(frozen=True)
class NumericColumn:
    """One numeric column: the dataset check, and how filled hours are rounded."""

    name: str
    minimum: float | None = None
    maximum: float | None = None
    decimals: int = 0
    integer: bool = True

    def rule(self) -> dict:
        """The dataset check, in the form ``backend.app.services.datasets`` reports it."""
        rule = {}
        if self.minimum is not None:
            rule["min"] = self.minimum
        if self.maximum is not None:
            rule["max"] = self.maximum
        return rule


@dataclass(frozen=True)
class ProblemProfile:
    key: str
    contract_version: str
    target: NumericColumn
    numeric_features: tuple[NumericColumn, ...]
    # Text inputs that describe one situation together (traffic: weather type and its
    # description). A missing hour receives one whole observed combination, never a
    # mix of values taken from different hours.
    categorical_features: tuple[str, ...]
    # The text input one-hot encoded by the weather + calendar trees and the LSTM/GRU
    # models; the other text inputs are used by the lag trees only.
    encoded_categorical: str
    title: str
    target_label: str
    unit: str
    unit_short: str
    # Prefix of the LSTM/GRU history inputs ("<prefix>_history_value"). It is stored
    # in every saved neural preprocessor, so it can never change for a profile.
    history_prefix: str
    feature_labels: dict = field(default_factory=dict)
    # Dashboard levels: the forecast values where an hour turns Moderate, Busy and Heavy.
    # Display only (added 21/12/2026), so it is left out of equality and the hash: a
    # profile copied into an older training run without it is still the same problem.
    levels: tuple[float, ...] = field(default=(), compare=False)

    def __hash__(self):
        # feature_labels is a dict, so the generated hash would fail; profiles are used
        # as cache keys by serving.
        identity = {key: value for key, value in self.to_dict().items() if key != "levels"}
        return hash(json.dumps(identity, sort_keys=True))

    def __post_init__(self):
        names = [TIME_COLUMN, HOLIDAY_COLUMN, *self.numeric_feature_columns,
                 *self.categorical_features, self.target_column]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"Problem profile {self.key!r} repeats columns: {', '.join(duplicates)}.")
        if not self.categorical_features:
            raise ValueError(f"Problem profile {self.key!r} needs at least one text input.")
        if self.encoded_categorical not in self.categorical_features:
            raise ValueError(f"Problem profile {self.key!r}: {self.encoded_categorical!r} is not a text input.")
        if self.levels and (len(self.levels) != 3 or list(self.levels) != sorted(set(self.levels))):
            raise ValueError(f"Problem profile {self.key!r}: levels must be three increasing values.")

    # ----- column lists the core uses -------------------------------------------
    @property
    def time_column(self) -> str:
        return TIME_COLUMN

    @property
    def holiday_column(self) -> str:
        return HOLIDAY_COLUMN

    @property
    def target_column(self) -> str:
        return self.target.name

    @property
    def numeric_feature_columns(self) -> list[str]:
        return [column.name for column in self.numeric_features]

    @property
    def required_columns(self) -> list[str]:
        """The CSV columns, in the order the prepared hourly file keeps them."""
        return [TIME_COLUMN, HOLIDAY_COLUMN, *self.numeric_feature_columns,
                *self.categorical_features, self.target_column]

    @property
    def exogenous_columns(self) -> list[str]:
        """Inputs known at forecast time (everything except the time and the target)."""
        return [column for column in self.required_columns if column not in (TIME_COLUMN, self.target_column)]

    @property
    def numeric_rules(self) -> dict:
        return {column.name: column.rule() for column in (*self.numeric_features, self.target)}

    @property
    def rounding_rules(self) -> dict:
        return {column.name: column.decimals for column in (*self.numeric_features, self.target)}

    @property
    def integer_columns(self) -> list[str]:
        return [column.name for column in (*self.numeric_features, self.target) if column.integer]

    # ----- names derived from the target ---------------------------------------
    def lag_column(self, hours: int) -> str:
        return f"{self.target_column}_lag_{hours}h"

    def rolling_prefix(self, window: int) -> str:
        return f"{self.target_column}_rolling_{window}h"

    @property
    def history_value_column(self) -> str:
        return f"{self.history_prefix}_history_value"

    @property
    def history_observed_column(self) -> str:
        return f"{self.history_prefix}_history_observed"

    def bound_target(self, value: float) -> float:
        """A forecast kept inside the target's declared range (e.g. no negative counts).

        Models can extrapolate outside it (a GRU gave -10 bike rentals at night,
        21/12/2026). Values inside the range are returned unchanged, so forecasts that
        never left it are identical to before.
        """
        value = float(value)
        if self.target.minimum is not None and value < self.target.minimum:
            return float(self.target.minimum)
        if self.target.maximum is not None and value > self.target.maximum:
            return float(self.target.maximum)
        return value

    def label(self, column: str) -> str | None:
        """Display label of an input column, or None when the profile does not name it."""
        if column in self.feature_labels:
            return self.feature_labels[column]
        if column == self.history_value_column:
            return f"Past {self.target_label.lower()}"
        if column == self.history_observed_column:
            return f"Past {self.target_label.lower()} availability"
        return None

    def display(self) -> dict:
        """What the website needs to label this problem's numbers (API field ``problem``)."""
        return {"key": self.key, "title": self.title, "contract_version": self.contract_version,
                "target_column": self.target_column,
                "target_label": self.target_label, "unit": self.unit, "unit_short": self.unit_short,
                "levels": list(self.levels)}

    # ----- copy into a training run and back -----------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "ProblemProfile":
        data = dict(value)
        data["target"] = NumericColumn(**data["target"])
        data["numeric_features"] = tuple(NumericColumn(**item) for item in data["numeric_features"])
        data["categorical_features"] = tuple(data["categorical_features"])
        data["feature_labels"] = dict(data.get("feature_labels") or {})
        data["levels"] = tuple(data.get("levels") or ())
        return cls(**data)


TRAFFIC = ProblemProfile(
    key="traffic",
    contract_version="traffic-training-csv/v1",
    target=NumericColumn("traffic_volume", minimum=0, decimals=0, integer=True),
    numeric_features=(
        NumericColumn("air_pollution_index", minimum=0),
        NumericColumn("humidity", minimum=0, maximum=100),
        NumericColumn("wind_speed", minimum=0),
        NumericColumn("wind_direction", minimum=0, maximum=360),
        NumericColumn("visibility_in_miles", minimum=0),
        NumericColumn("dew_point"),
        NumericColumn("temperature", decimals=2, integer=False),
        NumericColumn("rain_p_h", minimum=0, decimals=2, integer=False),
        NumericColumn("snow_p_h", minimum=0, decimals=2, integer=False),
        NumericColumn("clouds_all", minimum=0, maximum=100),
    ),
    categorical_features=("weather_type", "weather_description"),
    encoded_categorical="weather_type",
    title="Traffic volume",
    target_label="Traffic volume",
    unit="vehicles/hour",
    unit_short="vehicles",
    history_prefix="traffic",
    # Labels the feature importance panel shows (text inputs: the label of their one-hot group).
    feature_labels={
        "temperature": "Temperature", "humidity": "Humidity", "air_pollution_index": "Air pollution",
        "wind_speed": "Wind speed", "wind_direction": "Wind direction",
        "visibility_in_miles": "Visibility", "dew_point": "Dew point",
        "rain_p_h": "Rainfall", "snow_p_h": "Snowfall", "clouds_all": "Cloud cover",
        "weather_type": "Weather conditions", "weather_description": "Weather description",
        "traffic_history_value": "Past traffic volume",
        "traffic_history_observed": "Past traffic availability",
    },
    # The dashboard's fixed traffic levels (frontend src/lib/traffic.js before 21/12/2026).
    levels=(1800, 3600, 5200),
)

# Hourly bike rentals of Capital Bikeshare, Washington DC (UCI Bike Sharing, 2011-2012).
# data/real/build_bike_dataset.py converts the source file to these columns: the
# normalised weather back to real units, holidays to "Holiday" / "None", and the
# rental count without its casual / registered split (which adds up to the target).
BIKE_RENTALS = ProblemProfile(
    key="bike_rentals",
    contract_version="bike-rentals-csv/v1",
    target=NumericColumn("rentals", minimum=0, decimals=0, integer=True),
    numeric_features=(
        NumericColumn("temperature", minimum=-30, maximum=50, decimals=2, integer=False),
        NumericColumn("feels_like_temperature", minimum=-40, maximum=60, decimals=2, integer=False),
        NumericColumn("humidity", minimum=0, maximum=100),
        NumericColumn("wind_speed", minimum=0, decimals=1, integer=False),
    ),
    categorical_features=("weather_situation",),
    encoded_categorical="weather_situation",
    title="Bike rentals",
    target_label="Bike rentals",
    unit="rentals/hour",
    unit_short="rentals",
    history_prefix="rentals",
    feature_labels={
        "temperature": "Temperature", "feels_like_temperature": "Feels-like temperature",
        "humidity": "Humidity", "wind_speed": "Wind speed",
        "weather_situation": "Weather conditions",
    },
    # Chosen so the four levels hold about the same share of hours as traffic on I-94
    # (29/23/28/20%): on the DC file 27.7/23.8/28.2/20.2%.
    levels=(50, 150, 320),
)

DEFAULT_PROFILE = TRAFFIC
_REGISTRY: dict[str, ProblemProfile] = {}


def register(profile: ProblemProfile) -> ProblemProfile:
    """Make a profile available to dataset uploads (by contract_version and by columns)."""
    for known in _REGISTRY.values():
        if known.key != profile.key and known.contract_version == profile.contract_version:
            raise ValueError(f"contract_version {profile.contract_version!r} already belongs to {known.key!r}.")
    _REGISTRY[profile.key] = profile
    return profile


def unregister(key: str) -> None:
    """Tests only: forget a profile registered for one test."""
    if key == DEFAULT_PROFILE.key:
        raise ValueError("The traffic profile cannot be removed.")
    _REGISTRY.pop(key, None)


def registered() -> list[ProblemProfile]:
    return list(_REGISTRY.values())


def get(key: str) -> ProblemProfile:
    try:
        return _REGISTRY[key]
    except KeyError:
        raise ValueError(f"Unknown problem profile: {key}.") from None


def contract_of(dataset) -> str | None:
    """contract_version of a stored dataset; a record without a text one is read as traffic."""
    value = getattr(dataset, "contract_version", None) if dataset is not None else None
    return value if isinstance(value, str) else None


def for_contract(contract_version: str | None) -> ProblemProfile:
    """The profile of a stored dataset. Datasets saved before profiles existed are traffic."""
    if not contract_version:
        return DEFAULT_PROFILE
    for profile in _REGISTRY.values():
        if profile.contract_version == contract_version:
            return profile
    raise ValueError(f"No problem profile handles dataset contract {contract_version}.")


def from_configuration(configuration: dict | None) -> ProblemProfile | None:
    """The profile a training run was started with, or None for runs saved before profiles."""
    stored = (configuration or {}).get(CONFIGURATION_KEY)
    return ProblemProfile.from_dict(stored) if stored else None


def resolve(configuration: dict | None = None, contract_version: str | None = None) -> ProblemProfile:
    """Profile of a training run first, then of its dataset, then traffic."""
    return from_configuration(configuration) or for_contract(contract_version)


def match_columns(columns) -> ProblemProfile | None:
    """The registered profile whose CSV columns are all present, preferring the most specific."""
    present = {str(column).strip() for column in columns}
    matches = [profile for profile in _REGISTRY.values() if set(profile.required_columns) <= present]
    return max(matches, key=lambda profile: len(profile.required_columns)) if matches else None


def closest(columns) -> ProblemProfile | None:
    """The profile an unmatched file was most probably meant for, to name its missing columns.

    None when no profile shares more columns with the file than every other one: guessing
    would explain a file of one problem with the columns of another.
    """
    present = {str(column).strip() for column in columns}
    shared = {profile.key: len(set(profile.required_columns) & present) for profile in _REGISTRY.values()}
    best = max(shared.values())
    leaders = [profile for profile in _REGISTRY.values() if shared[profile.key] == best]
    return leaders[0] if best and len(leaders) == 1 else None


def all_profiles() -> list[ProblemProfile]:
    """Every problem the website can forecast."""
    return list(_REGISTRY.values())


register(TRAFFIC)
register(BIKE_RENTALS)
