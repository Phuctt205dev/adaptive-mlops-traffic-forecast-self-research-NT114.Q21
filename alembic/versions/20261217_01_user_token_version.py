"""Superseded: no schema change (was: add users.token_version).

Revision ID: 20261217_01
Revises: 20261028_01

Access tokens are revoked through security.session_fingerprint, which needs no
column, because the RKE2 delivery keeps the schema at its reviewed head
(deployment/rke2/role-baseline.json) and runs no migrations. This revision stays
so databases that applied its first version keep a valid chain; their unused
users.token_version column is harmless, and downgrade removes it.
"""
from alembic import op
import sqlalchemy as sa


revision = "20261217_01"
down_revision = "20261028_01"
branch_labels = None
depends_on = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    columns = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("users")}
    if "token_version" in columns:
        op.drop_column("users", "token_version")
