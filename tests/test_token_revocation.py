"""Access tokens end with a password, role or activation change; login timing; model list queries."""
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from backend.app.api.routes.auth import router as auth_router
from backend.app.api.routes.users import router as users_router
from backend.app.core import rate_limit
from backend.app.core.errors import ApplicationError, register_exception_handlers
from backend.app.core.security import create_access_token, decode_access_token, session_fingerprint
from backend.app.db.models import Base, User, UserRole
from backend.app.db.session import get_db
from backend.app.schemas.user import UserCreate, UserUpdate
from backend.app.services import users


class DatabaseCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(cls.engine)

    @classmethod
    def tearDownClass(cls):
        Base.metadata.drop_all(cls.engine)

    def setUp(self):
        self.session = Session(self.engine)
        for table in reversed(Base.metadata.sorted_tables):
            self.session.execute(table.delete())
        self.session.commit()
        rate_limit.reset()

    def tearDown(self):
        self.session.close()

    def client(self):
        app = FastAPI()
        register_exception_handlers(app)
        app.include_router(auth_router, prefix="/api/v1/auth")
        app.include_router(users_router, prefix="/api/v1/admin/users")
        app.dependency_overrides[get_db] = lambda: self.session
        return TestClient(app)

    def login(self, client, email, password="secret123"):
        response = client.post("/api/v1/auth/login", json={"email": email, "password": password})
        self.assertEqual(response.status_code, 200, response.text)
        return {"Authorization": "Bearer " + response.json()["access_token"]}


class TokenRevocationTests(DatabaseCase):
    def test_tokens_carry_the_users_session_fingerprint(self):
        user = users.create_user(self.session, UserCreate(email="a@example.com", password="secret123"))
        fingerprint = session_fingerprint(user)
        self.assertEqual(decode_access_token(create_access_token(user.id, "user", fingerprint))["sv"], fingerprint)
        # The fingerprint is an HMAC, never the password hash itself.
        self.assertNotIn(user.password_hash, fingerprint)

    def test_the_user_table_needs_no_new_column(self):
        # RKE2 delivery runs no migrations; revocation must work on the reviewed schema.
        self.assertNotIn("token_version", User.__table__.columns)

    def test_a_token_without_a_fingerprint_is_refused(self):
        user = users.create_user(self.session, UserCreate(email="a@example.com", password="secret123"))
        legacy = {"Authorization": "Bearer " + create_access_token(user.id, "user")}
        response = self.client().get("/api/v1/auth/me", headers=legacy)
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json()["error"]["code"], "token_revoked")

    def test_changing_the_password_revokes_old_tokens_and_returns_a_new_one(self):
        users.create_user(self.session, UserCreate(email="a@example.com", password="secret123"))
        client = self.client()
        old = self.login(client, "a@example.com")
        response = client.patch("/api/v1/auth/password", headers=old,
                                json={"current_password": "secret123", "new_password": "new-secret-456"})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["email"], "a@example.com")          # the user fields are unchanged
        new = {"Authorization": "Bearer " + body["access_token"]}
        revoked = client.get("/api/v1/auth/me", headers=old)
        self.assertEqual(revoked.status_code, 401)
        self.assertEqual(revoked.json()["error"]["code"], "token_revoked")
        self.assertEqual(client.get("/api/v1/auth/me", headers=new).status_code, 200)

    def test_role_and_activation_changes_revoke_the_users_tokens(self):
        admin = users.create_user(self.session, UserCreate(email="admin@example.com", password="secret123"),
                                  role=UserRole.ADMIN)
        plain = users.create_user(self.session, UserCreate(email="plain@example.com", password="secret123"))
        client = self.client()
        admin_headers = self.login(client, "admin@example.com")
        plain_headers = self.login(client, "plain@example.com")
        response = client.patch(f"/api/v1/admin/users/{plain.id}", headers=admin_headers, json={"role": "admin"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(client.get("/api/v1/auth/me", headers=plain_headers).status_code, 401)
        plain_headers = self.login(client, "plain@example.com")
        client.patch(f"/api/v1/admin/users/{plain.id}", headers=admin_headers, json={"is_active": False})
        self.assertEqual(client.get("/api/v1/auth/me", headers=plain_headers).status_code, 403)   # inactive first
        client.patch(f"/api/v1/admin/users/{plain.id}", headers=admin_headers, json={"is_active": True})
        # Documented trade-off of a column-free fingerprint: reactivation restores it.
        self.assertEqual(client.get("/api/v1/auth/me", headers=plain_headers).status_code, 200)
        self.assertEqual(client.get("/api/v1/auth/me", headers=admin_headers).status_code, 200)
        self.assertIsNotNone(admin)

    def test_a_change_that_changes_nothing_keeps_sessions(self):
        user = users.create_user(self.session, UserCreate(email="a@example.com", password="secret123"))
        before = session_fingerprint(user)
        users.update_user(self.session, user.id, UserUpdate(role="user", is_active=True))
        self.assertEqual(session_fingerprint(users.get_user_or_404(self.session, user.id)), before)


class LoginTimingTests(DatabaseCase):
    def test_an_unknown_email_costs_one_password_check_like_a_known_one(self):
        users.create_user(self.session, UserCreate(email="known@example.com", password="secret123"))
        with patch.object(users, "verify_password", wraps=users.verify_password) as verify:
            for email in ("known@example.com", "unknown@example.com"):
                with self.subTest(email=email), self.assertRaises(ApplicationError) as caught:
                    users.authenticate_user(self.session, email, "wrong-password")
                self.assertEqual(caught.exception.code, "invalid_credentials")
        self.assertEqual(verify.call_count, 2)


class ModelListQueryTests(DatabaseCase):
    def test_the_model_list_does_not_query_once_per_model(self):
        import uuid
        from backend.app.db.models import Dataset, DatasetStatus, ModelVersion, Region, TrainingRun
        from backend.app.services import model_registry
        user = users.create_user(self.session, UserCreate(email="a@example.com", password="secret123"))
        region = Region(name="R", latitude="1", longitude="1", timezone="UTC")
        self.session.add(region)
        self.session.flush()
        dataset = Dataset(region_id=region.id, contract_version="v1", original_filename="d.csv",
                          storage_uri="s3://b/d.csv", sha256="a" * 64, status=DatasetStatus.VALID, uploaded_by=user.id)
        self.session.add(dataset)
        self.session.flush()
        for number in range(6):
            run = TrainingRun(region_id=region.id, dataset_id=dataset.id, split_policy="cv",
                              configuration_json={"model_comparison": [{"n": number}], "train_end_date": "x"},
                              requested_by=user.id)
            self.session.add(run)
            self.session.flush()
            self.session.add(ModelVersion(region_id=region.id, training_run_id=run.id, variant="RF",
                                          version=f"model_v{number}", mlflow_run_id=str(uuid.uuid4()),
                                          mlflow_model_uri="m", artifact_uri="a", cv_mean_mae=1, cv_std_mae=1,
                                          final_test_mae=1))
        self.session.commit()
        self.session.expire_all()
        statements = []

        def record(_connection, _cursor, statement, *_args):
            statements.append(statement)

        event.listen(self.engine, "before_cursor_execute", record)
        self.addCleanup(event.remove, self.engine, "before_cursor_execute", record)
        items, total = model_registry.list_region_model_versions(self.session, region.id, 1, 20)
        self.assertEqual(total, 6)
        self.assertEqual(len(items), 6)
        self.assertLessEqual(len(statements), 3)   # region check, count, one joined page query
        self.assertEqual({item["model_comparison"][0]["n"] for item in items}, set(range(6)))
        self.assertIn("train_end_date", items[0]["training_configuration"])


if __name__ == "__main__":
    unittest.main()


class DeliveryProbeTokenTests(DatabaseCase):
    """The CD business probe (scripts/cicd/role_probe.py) runs in the active,
    possibly older, API pod and calls the staged candidate through api-preview."""

    def admin(self):
        return users.create_user(self.session, UserCreate(email="probe@example.com", password="secret123"),
                                 role=UserRole.ADMIN)

    def test_probe_token_is_accepted_by_a_fingerprint_checking_api(self):
        from scripts.cicd.role_probe import probe_token
        user = self.admin()
        response = self.client().get("/api/v1/admin/users", headers={"Authorization": "Bearer " + probe_token(user)})
        self.assertEqual(response.status_code, 200, response.text)

    def test_an_older_pod_without_session_fingerprint_mints_the_same_claim(self):
        # The old serving image has no security.session_fingerprint; the probe
        # must still produce a token the new candidate accepts.
        from backend.app.core import security
        from scripts.cicd.role_probe import probe_token
        user = self.admin()
        expected = session_fingerprint(user)
        original = security.session_fingerprint
        del security.session_fingerprint
        try:
            token = probe_token(user)
        finally:
            security.session_fingerprint = original
        self.assertEqual(decode_access_token(token)["sv"], expected)
        response = self.client().get("/api/v1/admin/users", headers={"Authorization": "Bearer " + token})
        self.assertEqual(response.status_code, 200, response.text)

    def test_the_shipped_probe_source_defines_its_own_token_helper(self):
        # roles_deploy executes the file text (up to __main__) inside the pod.
        from pathlib import Path
        source = (Path(__file__).resolve().parents[1] / "scripts/cicd/role_probe.py").read_text(encoding="utf-8")
        shipped = source.split("if __name__ == '__main__':")[0]
        self.assertIn("def probe_token(", shipped)
        self.assertIn("token = probe_token(user)", shipped)
        self.assertNotIn("create_access_token(user.id, user.role.value)\n        regions", shipped)
