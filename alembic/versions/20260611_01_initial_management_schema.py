"""Initial management schema.

Revision ID: 20260611_01
Revises:

This revision used to call ``Base.metadata.create_all()`` with the *current* models.
Because those models now include tables that later revisions create themselves
(``drift_checks`` in 20260624_01, ``training_executions`` in 20261028_01), an
``alembic upgrade head`` on an empty database failed with DuplicateTable.

It is now an explicit snapshot of the schema as it was on 2026-06-11: users (without
``display_name``, added by 20260620_01), regions, datasets (without ``dvc_rev``, added
by 20260625_01), training_runs, model_versions, predictions and audit_logs. Names of
types, indexes and named constraints are the ones ``create_all`` produced, so a
database created by the old revision and one created by this one end up identical.
Databases already at a later revision never run this again.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "20260611_01"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


ENUM_TYPES = {
    "user_role": ("admin", "user"),
    "dataset_status": (
        "uploaded", "validating", "validation_failed", "valid", "processing", "ready", "archived",
    ),
    "training_run_status": (
        "queued", "validating", "preprocessing", "training", "evaluating", "completed", "failed", "cancelled",
    ),
    "model_version_status": ("candidate", "active", "archived", "failed"),
    "forecast_mode": ("next_hour", "future_time"),
}


def _enum(name: str) -> sa.Enum:
    return sa.Enum(*ENUM_TYPES[name], name=name)


def _timestamps() -> list[sa.Column]:
    return [
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    ]


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("email", sa.String(length=320), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("role", _enum("user_role"), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("last_login_at", sa.DateTime(timezone=True), nullable=True),
        *_timestamps(),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("email"),
    )
    op.create_table(
        "regions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("latitude", sa.Numeric(precision=9, scale=6), nullable=False),
        sa.Column("longitude", sa.Numeric(precision=9, scale=6), nullable=False),
        sa.Column("timezone", sa.String(length=100), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        # Foreign key to model_versions is added below, once that table exists.
        sa.Column("active_model_version_id", sa.Uuid(), nullable=True),
        *_timestamps(),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("name"),
    )
    op.create_table(
        "datasets",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("region_id", sa.Uuid(), nullable=False),
        sa.Column("contract_version", sa.String(length=100), nullable=False),
        sa.Column("original_filename", sa.String(length=255), nullable=False),
        sa.Column("storage_uri", sa.Text(), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("row_count", sa.Integer(), nullable=True),
        sa.Column("start_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("end_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("status", _enum("dataset_status"), nullable=False),
        sa.Column("quality_report_uri", sa.Text(), nullable=True),
        sa.Column("validation_error", sa.Text(), nullable=True),
        sa.Column("uploaded_by", sa.Uuid(), nullable=False),
        *_timestamps(),
        sa.ForeignKeyConstraint(["region_id"], ["regions.id"]),
        sa.ForeignKeyConstraint(["uploaded_by"], ["users.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("region_id", "sha256", name="uq_datasets_region_sha256"),
    )
    op.create_index("ix_datasets_region_created_at", "datasets", ["region_id", "created_at"])
    op.create_index("ix_datasets_region_status", "datasets", ["region_id", "status"])
    op.create_table(
        "training_runs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("region_id", sa.Uuid(), nullable=False),
        sa.Column("dataset_id", sa.Uuid(), nullable=False),
        sa.Column("airflow_dag_run_id", sa.String(length=255), nullable=True),
        sa.Column("status", _enum("training_run_status"), nullable=False),
        sa.Column("split_policy", sa.String(length=100), nullable=False),
        sa.Column("configuration_json", sa.JSON(), nullable=False),
        # Foreign key to model_versions is added below, once that table exists.
        sa.Column("recommended_model_version_id", sa.Uuid(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("requested_by", sa.Uuid(), nullable=False),
        *_timestamps(),
        sa.ForeignKeyConstraint(["dataset_id"], ["datasets.id"]),
        sa.ForeignKeyConstraint(["region_id"], ["regions.id"]),
        sa.ForeignKeyConstraint(["requested_by"], ["users.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("airflow_dag_run_id"),
    )
    op.create_index("ix_training_runs_region_created_at", "training_runs", ["region_id", "created_at"])
    op.create_index("ix_training_runs_status", "training_runs", ["status"])
    op.create_table(
        "model_versions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("region_id", sa.Uuid(), nullable=False),
        sa.Column("training_run_id", sa.Uuid(), nullable=False),
        sa.Column("variant", sa.String(length=100), nullable=False),
        sa.Column("version", sa.String(length=100), nullable=False),
        sa.Column("mlflow_run_id", sa.String(length=255), nullable=False),
        sa.Column("mlflow_model_uri", sa.Text(), nullable=False),
        sa.Column("artifact_uri", sa.Text(), nullable=False),
        sa.Column("cv_mean_mae", sa.Float(), nullable=False),
        sa.Column("cv_std_mae", sa.Float(), nullable=False),
        sa.Column("final_test_mae", sa.Float(), nullable=False),
        sa.Column("status", _enum("model_version_status"), nullable=False),
        *_timestamps(),
        sa.ForeignKeyConstraint(["region_id"], ["regions.id"]),
        sa.ForeignKeyConstraint(["training_run_id"], ["training_runs.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("mlflow_run_id"),
        sa.UniqueConstraint("region_id", "version", name="uq_model_versions_region_version"),
    )
    op.create_index("ix_model_versions_region_status", "model_versions", ["region_id", "status"])
    op.create_foreign_key(
        "fk_regions_active_model_version", "regions", "model_versions",
        ["active_model_version_id"], ["id"],
    )
    op.create_foreign_key(
        "fk_training_runs_recommended_model", "training_runs", "model_versions",
        ["recommended_model_version_id"], ["id"],
    )
    op.create_table(
        "predictions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("region_id", sa.Uuid(), nullable=False),
        sa.Column("model_version_id", sa.Uuid(), nullable=False),
        sa.Column("forecast_for", sa.DateTime(timezone=True), nullable=False),
        sa.Column("forecast_mode", _enum("forecast_mode"), nullable=False),
        sa.Column("prediction", sa.Float(), nullable=False),
        sa.Column("feature_snapshot_json", sa.JSON(), nullable=False),
        *_timestamps(),
        sa.ForeignKeyConstraint(["model_version_id"], ["model_versions.id"]),
        sa.ForeignKeyConstraint(["region_id"], ["regions.id"]),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_predictions_user_created_at", "predictions", ["user_id", "created_at"])
    op.create_index("ix_predictions_region_created_at", "predictions", ["region_id", "created_at"])
    op.create_table(
        "audit_logs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("actor_user_id", sa.Uuid(), nullable=True),
        sa.Column("action", sa.String(length=100), nullable=False),
        sa.Column("entity_type", sa.String(length=100), nullable=False),
        sa.Column("entity_id", sa.Uuid(), nullable=False),
        sa.Column("before_json", sa.JSON(), nullable=True),
        sa.Column("after_json", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(["actor_user_id"], ["users.id"]),
        sa.PrimaryKeyConstraint("id"),
    )


def downgrade() -> None:
    op.drop_table("audit_logs")
    op.drop_index("ix_predictions_region_created_at", table_name="predictions")
    op.drop_index("ix_predictions_user_created_at", table_name="predictions")
    op.drop_table("predictions")
    op.drop_constraint("fk_training_runs_recommended_model", "training_runs", type_="foreignkey")
    op.drop_constraint("fk_regions_active_model_version", "regions", type_="foreignkey")
    op.drop_index("ix_model_versions_region_status", table_name="model_versions")
    op.drop_table("model_versions")
    op.drop_index("ix_training_runs_status", table_name="training_runs")
    op.drop_index("ix_training_runs_region_created_at", table_name="training_runs")
    op.drop_table("training_runs")
    op.drop_index("ix_datasets_region_status", table_name="datasets")
    op.drop_index("ix_datasets_region_created_at", table_name="datasets")
    op.drop_table("datasets")
    op.drop_table("regions")
    op.drop_table("users")
    bind = op.get_bind()
    for name in ENUM_TYPES:
        sa.Enum(name=name).drop(bind, checkfirst=True)
