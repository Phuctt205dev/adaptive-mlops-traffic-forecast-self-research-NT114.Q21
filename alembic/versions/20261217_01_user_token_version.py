"""Add users.token_version so access tokens can be revoked.

Revision ID: 20261217_01
Revises: 20261028_01

Raised on password, role and activation changes; a token carrying an older value is
refused. Existing rows start at 0, which is also what tokens issued before this
revision imply, so nobody is signed out by the upgrade itself.
"""
from alembic import op
import sqlalchemy as sa


revision = "20261217_01"
down_revision = "20261028_01"
branch_labels = None
depends_on = None


def upgrade() -> None:
    columns = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("users")}
    if "token_version" not in columns:
        op.add_column(
            "users",
            sa.Column("token_version", sa.Integer(), server_default="0", nullable=False),
        )


def downgrade() -> None:
    columns = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("users")}
    if "token_version" in columns:
        op.drop_column("users", "token_version")
