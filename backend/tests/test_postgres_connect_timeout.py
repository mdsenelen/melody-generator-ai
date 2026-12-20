"""An unreachable Postgres must fail fast, not hang.

psycopg.connect has no timeout by default: if the database host never
answers, every connect (each /health request and the worker loop) waits on
the OS TCP timeout, and the service looks dead without logging anything."""
from __future__ import annotations

import sys
import types
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from app.jobs import store as store_module  # noqa: E402


def test_postgres_connections_set_a_connect_timeout(monkeypatch):
    seen: dict = {}

    class StopAfterConnect(Exception):
        pass

    def fake_connect(dsn, **kwargs):
        seen["dsn"] = dsn
        seen.update(kwargs)
        raise StopAfterConnect

    monkeypatch.setitem(sys.modules, "psycopg", types.SimpleNamespace(connect=fake_connect))

    try:
        store_module.create_postgres_job_store("postgresql://example/db")
    except StopAfterConnect:
        pass

    assert seen["dsn"] == "postgresql://example/db"
    assert 0 < seen["connect_timeout"] <= store_module.POSTGRES_CONNECT_TIMEOUT_SECONDS
    assert store_module.POSTGRES_CONNECT_TIMEOUT_SECONDS <= 15
