import logging
from functools import lru_cache
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

# Defaults and template placeholders that must never protect a production deployment.
DEFAULT_AUTH_SECRET_KEY = "change-me-in-production"
DEFAULT_INTERNAL_TRAINING_TOKEN = "local-internal-training-token"
DEFAULT_BOOTSTRAP_ADMIN_PASSWORD = "admin123456"
DEFAULT_MINIO_ACCESS_KEY = "minioadmin"
DEFAULT_MINIO_SECRET_KEY = "minioadmin123"
DEFAULT_AIRFLOW_PASSWORD = "admin"
MIN_AUTH_SECRET_LENGTH = 32
KNOWN_DEFAULT_SECRETS = {
    "auth_secret_key": {DEFAULT_AUTH_SECRET_KEY, "local-dev-auth-secret-change-me"},
    "internal_training_token": {DEFAULT_INTERNAL_TRAINING_TOKEN},
    "bootstrap_admin_password": {DEFAULT_BOOTSTRAP_ADMIN_PASSWORD},
    "aws_access_key_id": {DEFAULT_MINIO_ACCESS_KEY},
    "aws_secret_access_key": {DEFAULT_MINIO_SECRET_KEY},
    "airflow_admin_password": {DEFAULT_AIRFLOW_PASSWORD},
}
# Placeholders used by the committed .env/secret templates ("replace-with-...", "change-me").
PLACEHOLDER_MARKERS = ("replace-with", "change-me", "changeme")
PRIVATE_NETWORKS = [
    "127.0.0.0/8",
    "::1/128",
    "10.0.0.0/8",
    "172.16.0.0/12",
    "192.168.0.0/16",
    "fc00::/7",
]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # development (default, docker-compose), test, or production (k8s overlays). Production
    # refuses to start with a default/placeholder secret; development only warns.
    app_env: Literal["development", "test", "production"] = "development"
    app_name: str = "Traffic Management API"
    # LOG_FORMAT=json emits one JSON object per line (request id included); text is human readable.
    log_format: Literal["json", "text"] = "text"
    log_level: str = "INFO"
    api_v1_prefix: str = "/api/v1"
    database_url: str = (
        "postgresql+psycopg://traffic:traffic_dev_password"
        "@localhost:5432/traffic_management"
    )
    minio_health_url: str = "http://localhost:9000/minio/health/live"
    mlflow_health_url: str = "http://localhost:5000/health"
    external_health_timeout_seconds: float = 2.0
    s3_endpoint_url: str = "http://localhost:9000"
    aws_access_key_id: str = DEFAULT_MINIO_ACCESS_KEY
    aws_secret_access_key: str = DEFAULT_MINIO_SECRET_KEY
    aws_default_region: str = "us-east-1"
    s3_connect_timeout_seconds: float = 3.0
    s3_read_timeout_seconds: float = 30.0
    s3_max_attempts: int = 3
    dataset_bucket: str = "traffic-datasets"
    dataset_contract_version: str = "traffic-training-csv/v1"
    dataset_max_upload_bytes: int = 100 * 1024 * 1024
    airflow_api_url: str = "http://localhost:8080/api/v1"
    airflow_admin_username: str = "admin"
    airflow_admin_password: str = DEFAULT_AIRFLOW_PASSWORD
    training_dag_id: str = "traffic_region_training"
    training_control_enabled: bool = False
    cloud_training_enabled: bool = False
    local_training_enabled: bool = False
    local_training_image: str = ""
    local_training_namespace: str = "traffic-mlops"
    local_training_memory_mib: int = 3072
    local_training_cpu: int = 1
    local_training_reserve_mib: int = 1536
    local_training_deadline_seconds: int = 28800
    local_training_service_account: str = "traffic-local-training"
    kaggle_username: str = ""
    drift_dag_id: str = "traffic_region_drift_monitoring"
    internal_training_token: str = DEFAULT_INTERNAL_TRAINING_TOKEN
    drift_window_days: int = 7
    drift_reference_days: int = 30
    # 75% of a 7-day window (126 of 168 hours): weeks with a few missing days still get checked
    # (K2 1.4). Was 151 (90%) on 15/12/2026; E7 (16/12/2026) measured 126: more drops caught,
    # false alarms unchanged.
    drift_min_window_rows: int = 126
    drift_psi_threshold: float = 0.2
    drift_js_threshold: float = 0.15
    drift_min_drifted_features: int = 2
    # Three drift levels from the PSI of the forecast target (E3, E9). Weather PSI/JS above is reference only.
    # Above this: warning, recorded and shown only.
    drift_traffic_psi_threshold: float = 1.0
    # Above this: retrain at once.
    drift_traffic_retrain_psi_threshold: float = 1.5
    # A warning becomes a retrain after this many daily checks in a row (0 disables) ...
    drift_warning_checks: int = 3
    # ... or when the last week's error is this much larger than the model's first week (.5 = 50%).
    drift_error_growth_threshold: float = .5
    # Automatic retrain when the active model's training data is this old (0 disables). E3: 28 days, E14: 56.
    drift_scheduled_retrain_days: int = 56
    # After a drift retrain, the same active model is not retrained again for this long: the new model waits for
    # Activate. Separate from the schedule, so that a wider schedule never slows the reaction to drift.
    drift_pending_candidate_days: int = 28
    drift_auto_retrain: bool = True
    drift_auto_promote: bool = False
    drift_retrain_window_months: int = 24
    drift_retrain_cooldown_hours: int = 72
    # Regions checked by one daily run, the longest unchecked first (0 = every region). It was 1 until 26/12/2026:
    # with six regions each was checked every sixth day, while the three levels count daily checks.
    drift_max_regions_per_run: int = 0
    retrain_quality_mae_increase: float = .15
    retrain_quality_min_hours: int = 24
    retrain_quality_min_coverage: float = .8
    auth_secret_key: str = DEFAULT_AUTH_SECRET_KEY
    access_token_expire_minutes: int = 60 * 24
    auth_rate_limit_per_minute: int = 20
    prediction_rate_limit_per_minute: int = 120
    # Rate-limit buckets are per process (each API pod/worker counts on its own); at most
    # this many client keys are remembered, the least recently used are evicted first.
    rate_limit_max_keys: int = 10_000
    # X-Forwarded-For is trusted only when the direct peer is one of these networks
    # (the ingress/nginx/ngrok hop). Anything else is rate limited by its own address.
    trusted_proxies: list[str] = PRIVATE_NETWORKS
    # Seconds a forecast dashboard response is reused within the same hour (0 disables).
    forecast_dashboard_cache_seconds: float = 30
    # Prediction requests one API pod computes at the same time (the rest queue briefly).
    prediction_max_concurrency: int = 2
    # Loaded tabular models kept in memory per process. The real limit is the cache's byte
    # budget (model_cache.DEFAULT_FILE_BUDGET, 900 MB of model files); this count only has to
    # be large enough that every active region's model fits. With 2 (until 18/12/2026) the 4
    # active regions evicted each other, every dashboard reloaded a model of up to 202 MB, and
    # a pod's memory climbed in steps (a K2-shaped local run: peak 1,675 MiB with 2, 855 with 4).
    model_cache_max_entries: int = 8
    bootstrap_admin_email: str = "admin@example.com"
    # Empty disables the bootstrap account (allowed in production).
    bootstrap_admin_password: str = DEFAULT_BOOTSTRAP_ADMIN_PASSWORD
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:30073",
        "http://127.0.0.1:30073",
    ]

    def insecure_settings(self) -> list[str]:
        """Names of settings that still hold a known default or template placeholder."""
        problems = []
        for name, defaults in KNOWN_DEFAULT_SECRETS.items():
            value = getattr(self, name)
            if name == "bootstrap_admin_password" and not value:
                continue   # no bootstrap account is created
            lowered = value.strip().lower()
            if value in defaults or any(marker in lowered for marker in PLACEHOLDER_MARKERS):
                problems.append(name)
        if len(self.auth_secret_key) < MIN_AUTH_SECRET_LENGTH and "auth_secret_key" not in problems:
            problems.append("auth_secret_key")
        return problems

    @model_validator(mode="after")
    def _refuse_default_secrets_in_production(self):
        problems = self.insecure_settings()
        if not problems:
            return self
        names = ", ".join(name.upper() for name in problems)
        if self.app_env == "production":
            raise ValueError(
                "Refusing to start with APP_ENV=production: these settings still use a default "
                f"or placeholder value: {names}. Set strong values (AUTH_SECRET_KEY needs at "
                f"least {MIN_AUTH_SECRET_LENGTH} characters)."
            )
        if self.app_env == "development":
            logger.warning("Insecure default settings in use (development only): %s", names)
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
