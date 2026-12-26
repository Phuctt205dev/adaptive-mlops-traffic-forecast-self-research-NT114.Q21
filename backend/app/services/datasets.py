import hashlib
import json
import uuid
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.core.errors import ApplicationError
from backend.app.db.models import Dataset, DatasetStatus, Region, User
from backend.app.services import dataset_quality, prepared_data, storage
from src import problem_profiles

# The columns and checks of a dataset come from its problem profile (src/problem_profiles.py),
# recognised from the file's header. The traffic profile's lists keep their old names here.
REQUIRED_COLUMNS = problem_profiles.TRAFFIC.required_columns

NUMERIC_RULES = problem_profiles.TRAFFIC.numeric_rules


@dataclass(frozen=True)
class DatasetValidationResult:
    row_count: int
    start_at: object
    end_at: object
    report: dict
    # The bytes to store: the upload itself, or one row per hour when it repeated hours (rule U1).
    content: bytes = b""
    merged: bool = False
    contract_version: str = problem_profiles.TRAFFIC.contract_version


def list_region_datasets(
    db: Session,
    region_id: uuid.UUID,
    page: int,
    page_size: int,
) -> tuple[list[Dataset], int]:
    ensure_region_exists(db, region_id)
    query = select(Dataset).where(Dataset.region_id == region_id)
    total = db.scalar(select(func.count()).select_from(query.subquery())) or 0
    datasets = list(
        db.scalars(
            query.order_by(Dataset.created_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
    )
    return datasets, total


def get_dataset_or_404(db: Session, dataset_id: uuid.UUID) -> Dataset:
    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise ApplicationError("dataset_not_found", "Dataset was not found.", 404)
    return dataset


def _stored_digest(validation: DatasetValidationResult) -> str:
    # Training compares the stored file with Dataset.sha256 (src/cloud_training/package.py),
    # so the hash is always the stored file's: the merged one when hours were merged.
    return hashlib.sha256(validation.content).hexdigest()


def _find_duplicate(db: Session, region_id: uuid.UUID, sha256: str) -> Dataset | None:
    return db.scalar(
        select(Dataset).where(
            Dataset.region_id == region_id,
            Dataset.sha256 == sha256,
        )
    )


def region_problem(db: Session, region_id: uuid.UUID):
    """The problem a region already forecasts (from its saved datasets), or None for a new region."""
    contract = db.scalar(
        select(Dataset.contract_version)
        .where(Dataset.region_id == region_id)
        .order_by(Dataset.created_at.desc())
        .limit(1)
    )
    if not isinstance(contract, str):
        return None
    try:
        return problem_profiles.for_contract(contract)
    except ValueError:
        raise ApplicationError("problem_profile_unknown",
                               "This region holds data of a forecasting problem this system does not know.", 409) from None


def _duplicate_error() -> ApplicationError:
    return ApplicationError(
        "dataset_duplicate",
        "This exact file is already saved for this region.",
        409,
    )


def check_region_dataset(
    db: Session,
    region_id: uuid.UUID,
    filename: str,
    content: bytes,
) -> dict:
    """Rule U1 "Check": scan with the same rules as Save, list every reason, store nothing."""
    ensure_region_exists(db, region_id)
    report: dict = {}
    try:
        validate_upload_file(filename, content)
    except ApplicationError as error:
        problems = [_problem(error.code, error.message)]
    else:
        problems, report, validation = scan_training_csv(content, region_problem(db, region_id))
        if validation is not None and _find_duplicate(db, region_id, _stored_digest(validation)) is not None:
            duplicate = _duplicate_error()
            problems = [_problem(duplicate.code, duplicate.message)]
    return {
        "can_save": not problems,
        "error": problems[0] if problems else None,
        "problems": problems,
        "quality_report": report,
    }


def upload_region_dataset(
    db: Session,
    region_id: uuid.UUID,
    uploader: User,
    filename: str,
    content: bytes,
    content_type: str | None,
) -> tuple[Dataset, dict]:
    """Rule U1 "Save": check again, store only a file that passes, merged when hours repeat."""
    settings = get_settings()
    ensure_region_exists(db, region_id)
    validate_upload_file(filename, content)
    validation = validate_training_csv(content, region_problem(db, region_id))

    sha256 = _stored_digest(validation)
    if _find_duplicate(db, region_id, sha256) is not None:
        raise _duplicate_error()

    name = Path(filename).name
    object_prefix = f"regions/{region_id}/datasets/{sha256}"
    report = dict(validation.report)
    if validation.merged:
        report["original_uri"] = storage.put_object(
            settings.dataset_bucket,
            f"{object_prefix}/original/{name}",
            content,
            content_type or "text/csv",
        )
        report["original_sha256"] = hashlib.sha256(content).hexdigest()
    raw_uri = storage.put_object(
        settings.dataset_bucket,
        f"{object_prefix}/{name}",
        validation.content,
        "text/csv" if validation.merged else content_type or "text/csv",
    )
    # Rule S1: the prepared hours are stored too, so serving does not prepare a large gapped
    # file when a forecast page is first opened. That takes up to about two minutes (I-94:
    # 102.4 s on production), so it runs in the background after the dataset row exists.
    report["prepared"] = {"status": "background"}
    report_uri = storage.put_object(
        settings.dataset_bucket,
        f"{object_prefix}/quality-report.json",
        json.dumps(report, indent=2, default=str).encode("utf-8"),
        "application/json",
    )
    dataset = Dataset(
        region_id=region_id,
        contract_version=validation.contract_version,
        original_filename=name,
        storage_uri=raw_uri,
        sha256=sha256,
        row_count=validation.row_count,
        start_at=validation.start_at,
        end_at=validation.end_at,
        status=DatasetStatus.VALID,
        quality_report_uri=report_uri,
        uploaded_by=uploader.id,
    )

    db.add(dataset)
    try:
        db.commit()
    except IntegrityError as error:
        db.rollback()
        raise _duplicate_error() from error
    db.refresh(dataset)
    prepared_data.submit(raw_uri, sha256, validation.content,
                         profile=problem_profiles.for_contract(validation.contract_version))
    return dataset, report


def _dataset_profile(dataset: Dataset):
    try:
        return problem_profiles.for_contract(problem_profiles.contract_of(dataset))
    except ValueError:
        return None  # unknown problem: its status reads as not ready instead of failing the list


def prepared_status(dataset: Dataset) -> str:
    """Whether forecasts can read this dataset's prepared hours. Read-only and cached."""
    profile = _dataset_profile(dataset)
    if profile is None:
        return "failed"
    return prepared_data.status(dataset.storage_uri, dataset.sha256, profile=profile)


def ensure_prepared(dataset: Dataset) -> str:
    """The prepared status, after queueing the preparation when nobody is preparing it."""
    profile = _dataset_profile(dataset)
    if profile is None:
        return "failed"
    return prepared_data.ensure(dataset.storage_uri, dataset.sha256, profile=profile)


def ensure_region_exists(db: Session, region_id: uuid.UUID) -> Region:
    region = db.get(Region, region_id)
    if region is None:
        raise ApplicationError("region_not_found", "Region was not found.", 404)
    return region


def validate_upload_file(filename: str, content: bytes) -> None:
    settings = get_settings()
    if not filename or Path(filename).suffix.lower() != ".csv":
        raise ApplicationError(
            "invalid_dataset_file",
            "Only CSV files can be saved.",
            400,
        )
    if not content:
        raise ApplicationError("empty_dataset_file", "The file is empty.", 400)
    if len(content) > settings.dataset_max_upload_bytes:
        raise ApplicationError(
            "dataset_too_large",
            f"The file is larger than the {settings.dataset_max_upload_bytes // (1024 * 1024)} MB upload limit.",
            413,
        )


def _rows_text(mask: pd.Series) -> str:
    """'2 rows (first at row 6)': row numbers as a spreadsheet shows them (the header is row 1)."""
    positions = np.flatnonzero(mask.to_numpy())
    noun = "row" if len(positions) == 1 else "rows"
    return f"{len(positions):,} {noun} (first at row {int(positions[0]) + 2:,})"


def _allowed_range(rules: dict) -> str:
    if "min" in rules and "max" in rules:
        return f"between {rules['min']:g} and {rules['max']:g}"
    if "lt" in rules:
        return f"less than {rules['lt']:g}"
    return f"{rules['min']:g} or more"


def _problem(code: str, message: str) -> dict:
    return {"code": code, "message": message}


def scan_training_csv(content: bytes, region_problem=None) -> tuple[list[dict], dict, DatasetValidationResult | None]:
    """Every reason the file cannot be saved, the file's details, and the result when it passes.

    The problem profile is recognised from the header. ``region_problem`` is the problem the
    region already forecasts (None for a region without datasets): a file of another
    problem is refused, because one region's models, drift and history must share columns.
    """
    try:
        frame = pd.read_csv(BytesIO(content))
    except UnicodeDecodeError:
        if content.startswith(b"PK\x03\x04"):   # an Excel workbook is a ZIP archive
            message = ("This is an Excel workbook with a .csv name, not a CSV file. Open it in Excel, choose "
                       "File > Save As > \"CSV UTF-8 (Comma delimited)\", then choose the new file.")
        else:
            message = ("The file's text is not saved as UTF-8, so some characters cannot be read. Open it in Excel, "
                       "choose File > Save As > \"CSV UTF-8 (Comma delimited)\", then choose the new file.")
        return [_problem("dataset_csv_invalid", message)], {}, None
    except Exception:
        return [_problem(
            "dataset_csv_invalid",
            "The file could not be read as a table. Save it as a CSV file with one header row and choose it again.",
        )], {}, None

    problems = []
    matched = problem_profiles.match_columns(frame.columns)
    if region_problem is not None and matched is not None and matched.key != region_problem.key:
        problems.append(_problem(
            "dataset_problem_mismatch",
            f"This region forecasts {region_problem.title.lower()}, but the file has the columns of "
            f"{matched.title.lower()}. Save it in a region for that problem.",
        ))
    problem = matched or region_problem or problem_profiles.closest(frame.columns)
    if problem is None:
        # A new region accepts any problem, so name what each one needs instead of guessing.
        needs = " ".join(f"{profile.title} needs: {', '.join(profile.required_columns)}."
                         for profile in problem_profiles.all_profiles())
        return [_problem(
            "dataset_problem_unknown",
            f"The column names do not match any problem this website can forecast. {needs} "
            "Rename the columns in the file to one of these sets and choose it again.",
        )], {}, None
    missing_columns = [column for column in problem.required_columns if column not in frame.columns]
    if missing_columns:
        problems.append(_problem(
            "dataset_schema_invalid",
            f"These required columns are missing: {', '.join(missing_columns)}.",
        ))
    if "date_time" not in frame.columns:
        return problems, {}, None

    timestamps = pd.to_datetime(frame["date_time"], errors="coerce")
    if timestamps.isna().any():
        problems.append(_problem(
            "dataset_timestamp_invalid",
            f"The date and time cannot be read in {_rows_text(timestamps.isna())}. "
            "Write it like 2019-10-01 13:00:00.",
        ))

    range_problems, numeric_problems = [], []
    for column, rules in problem.numeric_rules.items():
        if column not in frame.columns:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any():
            numeric_problems.append(_problem(
                "dataset_numeric_invalid",
                f"{column} is empty or not a number in {_rows_text(values.isna())}.",
            ))
        outside = pd.Series(False, index=values.index)
        if "min" in rules:
            outside |= values < rules["min"]
        if "max" in rules:
            outside |= values > rules["max"]
        if "lt" in rules:
            outside |= values >= rules["lt"]
        if outside.any():
            range_problems.append(_problem(
                "dataset_range_invalid",
                f"{column} must be {_allowed_range(rules)}, but {_rows_text(outside)} {'is' if int(outside.sum()) == 1 else 'are'} outside that.",
            ))
    problems.extend(range_problems + numeric_problems)

    valid_times = timestamps.notna()
    if not valid_times.any():
        return problems, {}, None
    frame = frame[valid_times.to_numpy()]
    timestamps = timestamps[valid_times]
    profile = dataset_quality.hourly_profile(frame, timestamps, problem)
    minimum_hours = dataset_quality.MIN_DATASET_DAYS * 24
    if profile["observed_hours"] < minimum_hours:
        problems.append(_problem(
            "dataset_too_short",
            f"The file has only {profile['observed_hours'] / 24:.1f} days of hourly data "
            f"({profile['observed_hours']:,} distinct hours). At least {dataset_quality.MIN_DATASET_DAYS} days "
            f"({minimum_hours:,} hours) are needed.",
        ))

    sorted_timestamps = timestamps.sort_values()
    report = {
        "contract_version": problem.contract_version,
        "problem": problem.key,
        # Words and units the website shows for this problem (added 21/12/2026).
        "problem_display": problem.display(),
        "rows_raw": len(frame),
        "rows_after_merge": profile["observed_hours"],
        "start": sorted_timestamps.iloc[0].isoformat(),
        "end": sorted_timestamps.iloc[-1].isoformat(),
        "duplicate_timestamps": profile["duplicate_extra_rows"],
        **profile,
        "min_observed_hours": minimum_hours,
        "missing_required_columns": missing_columns,
        "warnings": dataset_quality.profile_warnings(profile, problem),
    }
    if problems:
        return problems, report, None

    merged = profile["duplicate_extra_rows"] > 0
    stored = dataset_quality.merge_duplicate_hours(frame, timestamps, problem) if merged else content
    return [], report, DatasetValidationResult(
        row_count=profile["observed_hours"],
        start_at=sorted_timestamps.iloc[0].to_pydatetime(),
        end_at=sorted_timestamps.iloc[-1].to_pydatetime(),
        report=report,
        content=stored,
        merged=merged,
        contract_version=problem.contract_version,
    )


def validate_training_csv(content: bytes, region_problem=None) -> DatasetValidationResult:
    """Save path: refuse with the first reason (the check lists them all)."""
    problems, _report, validation = scan_training_csv(content, region_problem)
    if problems:
        raise ApplicationError(problems[0]["code"], problems[0]["message"], 400)
    return validation
