import time
import uuid
from decimal import Decimal

import httpx
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.core.errors import ApplicationError
from backend.app.core.config import get_settings
from backend.app.db.models import Dataset, ModelVersion, Region
from backend.app.schemas.region import RegionCreate, RegionUpdate
from src import problem_profiles


def _attach_problems(db: Session, regions: list[Region]) -> None:
    """Label each region with the problem of its newest dataset (one query for the page).

    A region holds datasets of one problem only (uploads of another are refused), so the
    newest dataset names it. Datasets saved before problem profiles are traffic; a contract
    this release does not know leaves ``problem`` empty instead of failing the list.
    """
    ids = [region.id for region in regions]
    newest: dict = {}
    if ids:
        rows = db.execute(
            select(Dataset.region_id, Dataset.contract_version)
            .where(Dataset.region_id.in_(ids))
            .order_by(Dataset.region_id, Dataset.created_at.desc())
        )
        for region_id, contract in rows:
            newest.setdefault(region_id, contract)
    for region in regions:
        problem = None
        if region.id in newest:
            contract = newest[region.id]
            try:
                problem = problem_profiles.for_contract(contract if isinstance(contract, str) else None).display()
            except ValueError:
                problem = None
        setattr(region, "problem", problem)


def _attach_active_model_details(db: Session, regions: list[Region]) -> None:
    _attach_problems(db, regions)
    active_model_ids = [region.active_model_version_id for region in regions if region.active_model_version_id]
    if not active_model_ids:
        return

    model_versions = {
        model.id: model
        for model in db.scalars(select(ModelVersion).where(ModelVersion.id.in_(active_model_ids)))
    }
    for region in regions:
        model = model_versions.get(region.active_model_version_id)
        setattr(region, "active_model_version", model.version if model else None)
        setattr(region, "active_model_variant", model.variant if model else None)


def list_regions(
    db: Session,
    page: int,
    page_size: int,
    include_inactive: bool,
) -> tuple[list[Region], int]:
    filters = [] if include_inactive else [Region.is_active.is_(True)]
    total = db.scalar(select(func.count()).select_from(Region).where(*filters)) or 0
    regions = list(
        db.scalars(
            select(Region)
            .where(*filters)
            .order_by(Region.name)
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
    )
    _attach_active_model_details(db, regions)
    return regions, total


def get_region_or_404(db: Session, region_id: uuid.UUID) -> Region:
    region = db.get(Region, region_id)
    if region is None:
        raise ApplicationError("region_not_found", "Region was not found.", 404)
    _attach_active_model_details(db, [region])
    return region


def create_region(db: Session, payload: RegionCreate) -> Region:
    region = Region(**payload.model_dump())
    db.add(region)
    try:
        db.commit()
    except IntegrityError as error:
        db.rollback()
        raise ApplicationError(
            "region_name_conflict",
            "A region with this name already exists.",
            409,
        ) from error
    db.refresh(region)
    _attach_active_model_details(db, [region])
    return region


def update_region(
    db: Session,
    region_id: uuid.UUID,
    payload: RegionUpdate,
) -> Region:
    region = get_region_or_404(db, region_id)
    for field, value in payload.model_dump(exclude_unset=True).items():
        setattr(region, field, value)
    try:
        db.commit()
    except IntegrityError as error:
        db.rollback()
        raise ApplicationError(
            "region_name_conflict",
            "A region with this name already exists.",
            409,
        ) from error
    db.refresh(region)
    _attach_active_model_details(db, [region])
    return region


def delete_region(db: Session, region_id: uuid.UUID) -> None:
    from backend.app.services.region_cleanup import delete_region as cleanup_region
    cleanup_region(db, region_id)


_RETRY_PAUSE_SECONDS = 0.5
_TIMEZONE_SOURCES = (
    # (url, params from latitude/longitude, answer key)
    ("https://timeapi.io/api/v1/timezone/coordinate",
     lambda lat, lon: {"latitude": lat, "longitude": lon}, ("timezone", "timeZone")),
    ("https://api.open-meteo.com/v1/forecast",
     lambda lat, lon: {"latitude": lat, "longitude": lon, "timezone": "auto", "forecast_days": 1}, ("timezone",)),
)


class _ServiceUnavailable(Exception):
    pass


def _lookup_transport() -> httpx.BaseTransport:
    # The cluster has no IPv6 route: binding to 0.0.0.0 keeps every connection on IPv4.
    return httpx.HTTPTransport(local_address="0.0.0.0", retries=1)


def _get_json(client: httpx.Client, url: str, params: dict):
    """Ask once more after a 5xx or a connection error (timeapi.io answered 502 in 4 of 20
    lookups on the api pod, 13/12/2026). A timeout or a 4xx is not asked again."""
    for attempt in range(2):
        try:
            response = client.get(url, params=params)
        except httpx.TimeoutException as error:
            raise _ServiceUnavailable(url) from error
        except httpx.TransportError as error:
            failure = error
        else:
            if response.status_code < 500:
                try:
                    response.raise_for_status()
                    return response.json()
                except Exception as error:
                    raise _ServiceUnavailable(url) from error
            failure = httpx.HTTPStatusError(f"{response.status_code}", request=response.request, response=response)
        if attempt == 0:
            time.sleep(_RETRY_PAUSE_SECONDS)
    raise _ServiceUnavailable(url) from failure


def _lookup_timezone(client: httpx.Client, latitude: Decimal, longitude: Decimal) -> str | None:
    for url, params, keys in _TIMEZONE_SOURCES:
        try:
            payload = _get_json(client, url, params(str(latitude), str(longitude)))
        except _ServiceUnavailable:
            continue
        timezone = next((payload.get(key) for key in keys if payload.get(key)), None)
        if timezone:
            return timezone
    return None


def lookup_region(query: str) -> dict:
    query = query.strip()
    if not query:
        raise ApplicationError("empty_region_lookup", "Search query is required.", 400)

    settings = get_settings()
    headers = {"User-Agent": f"{settings.app_name}/1.0"}
    with httpx.Client(timeout=8.0, headers=headers, transport=_lookup_transport()) as client:
        try:
            geocode_items = _get_json(
                client,
                "https://nominatim.openstreetmap.org/search",
                {
                    "q": query,
                    "format": "jsonv2",
                    "addressdetails": 1,
                    "limit": 1,
                },
            )
        except _ServiceUnavailable as error:
            raise ApplicationError(
                "region_lookup_failed",
                "The map search did not answer. Please try again in a moment.",
                502,
            ) from error
        if not geocode_items:
            raise ApplicationError(
                "region_lookup_not_found",
                "No matching location was found.",
                404,
            )

        item = geocode_items[0]
        latitude = Decimal(str(item["lat"])).quantize(Decimal("0.000001"))
        longitude = Decimal(str(item["lon"])).quantize(Decimal("0.000001"))
        timezone = _lookup_timezone(client, latitude, longitude)

    address = item.get("address") or {}
    country_code = (address.get("country_code") or "").lower()
    if country_code == "vn":
        timezone = "Asia/Ho_Chi_Minh"
    if not timezone:
        raise ApplicationError(
            "timezone_lookup_failed",
            "The time zone services did not answer. Please try again in a moment.",
            502,
        )

    name = (
        address.get("city")
        or address.get("town")
        or address.get("village")
        or address.get("municipality")
        or item.get("name")
        or query
    )

    return {
        "name": name,
        "display_name": item.get("display_name") or name,
        "latitude": latitude,
        "longitude": longitude,
        "timezone": timezone,
        "provider": "OpenStreetMap Nominatim + TimeAPI.io",
    }
