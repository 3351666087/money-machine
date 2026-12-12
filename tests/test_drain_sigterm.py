"""A SIGTERM while a dead-task drain waits for a running decision must stop promptly (systemd
kills after TimeoutStopSec=60) and record the dropped decision."""
from __future__ import annotations

import asyncio
import time

import pytest

from test_live_tasks import SlowArm, committed, make_runner, start, stub_tasks


def test_sigterm_during_drain_stops_promptly(tmp_path, monkeypatch):
    st = SlowArm(delay=3.0)
    r = make_runner(tmp_path, monkeypatch, st)

    async def consumer():
        start(r, st)
        asyncio.get_running_loop().call_later(0.3, r.stop.set)   # SIGTERM 0.3 s into the drain
        raise RuntimeError("boom")

    stub_tasks(r, consumer=consumer)
    t0, took = time.monotonic(), []

    async def timed():
        try:
            await r.run()
        finally:
            took.append(time.monotonic() - t0)

    with pytest.raises(RuntimeError, match="consumer"):
        asyncio.run(asyncio.wait_for(timed(), 10))
    assert took[0] < 1.5, f"run() kept draining {took[0]:.1f}s after SIGTERM"
    # asyncio.run still joins the worker thread at exit; time run() itself via the drop event
    kinds = [k for _, s, k, _ in committed(tmp_path) if s == "pf"]
    assert kinds == ["decision_dropped"], kinds
