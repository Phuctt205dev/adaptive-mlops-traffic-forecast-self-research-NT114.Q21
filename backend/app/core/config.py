from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Traffic Management API"
    api_v1_prefix: str = "/api/v1"
    database_url: str = (
        "postgresql+psycopg://traffic:traffic_dev_password"
        "@localhost:5432/traffic_management"
    )
    minio_health_url: str = "http://localhost:9000/minio/health/live"
    mlflow_health_url: str = "http://localhost:5000/health"
    external_health_timeout_seconds: float = 2.0
    s3_endpoint_url: str = "http://localhost:9000"
    aws_access_key_id: str = "minioadmin"
    aws_secret_access_key: str = "minioadmin123"
    aws_default_region: str = "us-east-1"
    dataset_bucket: str = "traffic-datasets"
    dataset_contract_version: str = "traffic-training-csv/v1"
    dataset_max_upload_bytes: int = 100 * 1024 * 1024
    airflow_api_url: str = "http://localhost:8080/api/v1"
    airflow_admin_username: str = "admin"
    airflow_admin_password: str = "admin"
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
    internal_training_token: str = "local-internal-training-token"
    drift_window_days: int = 7
    drift_reference_days: int = 30
    # 75% of a 7-day window (126 of 168 hours): weeks with a few missing days still get checked
    # (K2 1.4). Was 151 (90%) on 15/12/2026; E7 (16/12/2026) measured 126: more drops caught,
    # false alarms unchanged.
    drift_min_window_rows: int = 126
    drift_psi_threshold: float = 0.2
    drift_js_threshold: float = 0.15
    drift_min_drifted_features: int = 2
    # Drift that triggers retraining: PSI of traffic_volume (E3). Weather PSI/JS above is reference only.
    drift_traffic_psi_threshold: float = 1.0
    # Automatic retrain when the active model's training data is this old (0 disables). E3: 28 days.
    drift_scheduled_retrain_days: int = 28
    drift_auto_retrain: bool = True
    drift_auto_promote: bool = False
    drift_retrain_window_months: int = 24
    drift_retrain_cooldown_hours: int = 72
    drift_max_regions_per_run: int = 1
    retrain_quality_mae_increase: float = .15
    retrain_quality_min_hours: int = 24
    retrain_quality_min_coverage: float = .8
    auth_secret_key: str = "change-me-in-production"
    access_token_expire_minutes: int = 60 * 24
    auth_rate_limit_per_minute: int = 20
    prediction_rate_limit_per_minute: int = 120
    bootstrap_admin_email: str = "admin@example.com"
    bootstrap_admin_password: str = "admin123456"
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:30073",
        "http://127.0.0.1:30073",
    ]


@lru_cache
def get_settings() -> Settings:
    return Settings()
