"""The job database must be allowed to sleep, and must not be able to stop the
server from starting.

Production's Neon Postgres (free plan) ran out of monthly compute on
2026-12-19: the idle worker swept the store every 5 s and every /health ping
queried it, so Neon never auto-suspended. The new server then failed to boot,
because creating the job store at startup connects to the database.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).resolve().parents[1]))

from app import main  # noqa: E402
from app.jobs import activity  # noqa: E402
from app.jobs.queue import InProcessJobQueue  # noqa: E402
from app.jobs.storage import LocalFilesystemStorage  # noqa: E402
from app.jobs.store import create_sqlite_job_store  # noqa: E402
from app.jobs.worker import run_worker_loop  # noqa: E402

SWEEPS = ("reclaim_stale_processing_jobs", "get_ready_retry_job_ids", "reconcile_stuck_creating_jobs")


class CountingStore:
    """Wraps a real store and counts the idle-tick sweep calls."""

    def __init__(self, inner):
        self._inner = inner
        self.sweeps = 0

    def __getattr__(self, name):
        attr = getattr(self._inner, name)
        if name in SWEEPS:
            def counted(*a, **kw):
                self.sweeps += 1
                return attr(*a, **kw)
            return counted
        return attr


@pytest.fixture
def parts(tmp_path):
    store = CountingStore(create_sqlite_job_store(str(tmp_path / "jobs.db")))
    return store, InProcessJobQueue(), LocalFilesystemStorage(tmp_path / "storage")


def _start_loop(parts, **kwargs):
    store, queue, storage = parts
    stop = threading.Event()
    thread = threading.Thread(
        target=run_worker_loop,
        kwargs=dict(store=store, queue=queue, storage=storage, stop_event=stop,
                    poll_timeout=0.02, **kwargs),
        daemon=True,
    )
    thread.start()
    return stop, thread


def test_idle_worker_stops_touching_the_store_after_the_active_window(parts):
    store = parts[0]
    stop, thread = _start_loop(parts, active_window_seconds=0.3, idle_sweep_interval_seconds=60)
    try:
        time.sleep(0.5)
        after_window = store.sweeps
        time.sleep(0.6)
        assert after_window > 0, "should sweep every tick right after startup"
        assert store.sweeps == after_window, "an idle worker kept querying the database"
    finally:
        stop.set()
        thread.join(timeout=5)


def test_idle_worker_still_sweeps_on_the_idle_interval(parts):
    store = parts[0]
    stop, thread = _start_loop(parts, active_window_seconds=0.05, idle_sweep_interval_seconds=0.3)
    try:
        time.sleep(0.2)
        start = store.sweeps
        time.sleep(1.0)
        rounds = (store.sweeps - start) / len(SWEEPS)
        assert 2 <= rounds <= 5, f"expected about one sweep round per 0.3 s, got {rounds}"
    finally:
        stop.set()
        thread.join(timeout=5)


def test_a_new_job_brings_back_frequent_sweeps(parts, monkeypatch):
    store, queue, _storage = parts
    monkeypatch.setattr(
        "app.jobs.worker.process_one_job", lambda *a, **kw: None
    )
    stop, thread = _start_loop(parts, active_window_seconds=0.2, idle_sweep_interval_seconds=60)
    try:
        time.sleep(0.4)
        idle = store.sweeps
        queue.enqueue("job-1")
        time.sleep(0.15)
        assert store.sweeps > idle, "sweeps did not resume after a job arrived"
    finally:
        stop.set()
        thread.join(timeout=5)


def test_worker_loop_marks_activity_for_health(parts, monkeypatch):
    monkeypatch.setattr(activity, "_last", time.monotonic() - 10_000)
    stop, thread = _start_loop(parts, active_window_seconds=60, idle_sweep_interval_seconds=60)
    try:
        time.sleep(0.1)
        assert activity.seconds_since() < 5
    finally:
        stop.set()
        thread.join(timeout=5)


# --- startup must survive an unreachable database ---------------------------


def test_worker_start_survives_a_job_store_that_cannot_connect(monkeypatch):
    calls = []

    def broken_store():
        calls.append(1)
        raise RuntimeError("Your account or project has exceeded the quota")

    monkeypatch.setattr(main, "get_job_store", broken_store)
    monkeypatch.setattr(main, "get_job_queue", lambda: object())
    monkeypatch.setattr(main, "get_object_storage", lambda: object())
    loop_calls = []
    monkeypatch.setattr(main, "run_worker_loop", lambda **kw: (loop_calls.append(1), kw["stop_event"].wait(30)))

    worker = main.InProcessWorker()
    try:
        worker.start()  # must not raise: this used to abort app startup
        deadline = time.monotonic() + 2
        while worker.status()["alive"] and time.monotonic() < deadline:
            time.sleep(0.01)
        assert calls and not worker.status()["alive"]
        assert loop_calls == []

        # Database back: the watchdog's next ensure_running() starts the loop.
        monkeypatch.setattr(main, "get_job_store", lambda: object())
        assert worker.ensure_running() is True
        deadline = time.monotonic() + 2
        while not loop_calls and time.monotonic() < deadline:
            time.sleep(0.01)
        assert loop_calls == [1]
    finally:
        worker.stop()


# --- /health must not wake the database on every ping -----------------------


class FakeStore:
    def __init__(self):
        self.calls = 0

    def oldest_queued_job_age_seconds(self):
        self.calls += 1
        return None


@pytest.fixture
def fake_store(monkeypatch):
    s = FakeStore()
    monkeypatch.setattr(main, "get_job_store", lambda: s)
    monkeypatch.setattr(main, "_queue_status_cache", None)
    return s


def test_idle_health_pings_reuse_the_last_queue_check(fake_store, monkeypatch):
    monkeypatch.setattr(activity, "seconds_since", lambda: 10_000.0)
    first = main._queue_status()
    second = main._queue_status()
    assert fake_store.calls == 1
    assert first["reachable"] is True and second["reachable"] is True
    assert first["checked_seconds_ago"] == 0.0
    assert second["checked_seconds_ago"] >= 0.0


def test_health_queries_live_while_the_worker_is_active(fake_store, monkeypatch):
    monkeypatch.setattr(activity, "seconds_since", lambda: 1.0)
    main._queue_status()
    main._queue_status()
    assert fake_store.calls == 2


def test_idle_health_rechecks_once_the_cache_is_old(fake_store, monkeypatch):
    monkeypatch.setattr(activity, "seconds_since", lambda: 10_000.0)
    main._queue_status()
    monkeypatch.setattr(main, "IDLE_SWEEP_INTERVAL_SECONDS", 0.0)
    main._queue_status()
    assert fake_store.calls == 2


def test_health_still_reports_an_unreachable_store(monkeypatch):
    def broken():
        raise RuntimeError("quota")

    monkeypatch.setattr(main, "get_job_store", broken)
    monkeypatch.setattr(main, "_queue_status_cache", None)
    monkeypatch.setattr(activity, "seconds_since", lambda: 1.0)
    assert main._queue_status()["reachable"] is False
