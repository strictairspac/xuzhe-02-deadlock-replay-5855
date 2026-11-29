"""HTTP 层集成：用内存 SQLite 与伪造 JWT 用户，不依赖 docker/MySQL/Redis。"""

import os

os.environ.setdefault("COMPOSE_PROJECT_NAME", "replay-test")
os.environ.setdefault("JWT_SECRET", "x" * 32)
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")
os.environ.setdefault("DEMO_PASSWORD", "whatever")
os.environ.setdefault("DB_DRIVER", "sqlite")
os.environ.setdefault("DB_USER", "")
os.environ.setdefault("DB_PASSWORD", "")
os.environ.setdefault("DB_NAME", "replay.db")

import src.config as _config  # noqa: E402
import sqlalchemy as _sa  # noqa: E402

_config.DATABASE = "sqlite:///:memory:"
_real_create_engine = _sa.create_engine


def _sqlite_create_engine(url, *args, **kwargs):
    if str(url).startswith("sqlite"):
        kwargs.pop("pool_size", None)
        kwargs.pop("max_overflow", None)
    return _real_create_engine(url, *args, **kwargs)


_sa.create_engine = _sqlite_create_engine

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from src import database  # noqa: E402
from src.constants import Role  # noqa: E402
from src.main import app  # noqa: E402
from src.models import metadata, users  # noqa: E402
from src.security import access  # noqa: E402
from src.security.passwords import hash_password  # noqa: E402

from test_replay_collector import grant, holding, render, rollback, snapshot  # noqa: E402


@pytest.fixture()
def client(monkeypatch):
    test_engine = _sa.create_engine("sqlite:///:memory:")
    metadata.create_all(test_engine)
    monkeypatch.setattr(database, "engine", test_engine)
    with test_engine.begin() as connection:
        for role in Role:
            connection.execute(
                users.insert().values(
                    email=f"{role}@demo.local",
                    role=str(role),
                    password_hash=hash_password("pw"),
                )
            )

    def fake_actor():
        return access.Actor(email="operator@demo.local", role=Role.OPERATOR)

    def fake_admin():
        return access.Actor(email="admin@demo.local", role=Role.ADMIN)

    def fake_viewer():
        return access.Actor(email="viewer@demo.local", role=Role.VIEWER)

    monkeypatch.setattr(access, "get_user", lambda email: {"email": email, "role": Role.OPERATOR})
    handlers = app.dependency_overrides.copy()
    app.dependency_overrides[access.actor] = fake_actor
    app.dependency_overrides[access.can_write] = fake_admin
    app.dependency_overrides[access.is_admin] = fake_admin
    yield TestClient(app)
    app.dependency_overrides = handlers
    test_engine.dispose()


def payload(snap, logs):
    return {"snapshot": snap.model_dump(), "logs": [log.model_dump() for log in logs]}


def test_replay_awaiting_then_verified(client):
    from src.domain.replay import ReplayLog

    snap = snapshot(
        [render("T1"), render("T2")],
        [holding("T1", "R1", "X"), holding("T2", "R2", "X")],
    )
    actions = [
        grant(1, 100, "T1", "R2", "S"),
        grant(2, 101, "T2", "R1", "S"),
        rollback(3, 200, "T1"),
    ]
    first = client.post(
        "/api/replay", json=payload(snap, [ReplayLog(last_seq=3, actions=[actions[2]])])
    )
    assert first.status_code == 200
    assert first.json()["status"] == "awaiting"
    assert first.json()["missing"] == [1, 2]

    complete = client.post(
        "/api/replay",
        json=payload(snap, [ReplayLog(last_seq=3, actions=actions)]),
    )
    assert complete.status_code == 200
    body = complete.json()
    assert body["status"] == "verified"
    assert body["verification_count"] == 1
    assert body["outcome"]["status"] == "schedulable"


def test_replay_conflict_returns_409(client):
    from src.domain.replay import ReplayLog

    snap = snapshot([render("T1")], [])
    logs = [
        ReplayLog(last_seq=2, actions=[grant(1, 10, "T1", "R1", "S")]),
        ReplayLog(
            last_seq=2,
            actions=[
                grant(1, 10, "T1", "R1", "X"),  # 同号冲突
                grant(2, 20, "T1", "R2", "S"),
            ],
        ),
    ]
    response = client.post("/api/replay", json=payload(snap, logs))
    assert response.status_code == 409
    assert response.json()["status"] == "rejected"
    assert response.json()["conflict_seq"] == 1


def test_replay_empty_logs_returns_422(client):
    snap = snapshot([render("T1")], [])
    response = client.post("/api/replay", json={"snapshot": snap.model_dump(), "logs": []})
    assert response.status_code == 422


def test_replay_unschedulable_reports_earliest_ms(client):
    from src.domain.replay import ReplayLog

    snap = snapshot([render("T1"), render("T2")], [holding("T1", "R1", "X")])
    logs = [
        ReplayLog(
            last_seq=2,
            actions=[
                grant(1, 10, "T2", "R1", "S"),
                rollback(2, 20, "T1"),  # T1 不在死锁环
            ],
        )
    ]
    response = client.post("/api/replay", json=payload(snap, logs))
    assert response.status_code == 200
    outcome = response.json()["outcome"]
    assert outcome["status"] == "unschedulable"
    assert outcome["earliest_unschedulable_ms"] == 20
