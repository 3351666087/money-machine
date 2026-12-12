"""Daily portfolio decisions in the live runner: no silent loss, and the trend arm retries a
failed or early market-data fetch within the same decision (rule and inputs unchanged)."""
from __future__ import annotations

import asyncio
import threading

import pytest

from moneymachine.config import Config, StrategyConfig
from moneymachine.engine import Engine
from moneymachine.ledger import Ledger
from moneymachine.live import LiveRunner
from moneymachine.market.okx_rest import OkxError
from moneymachine.sim.funding import FundingBook
from moneymachine.strategies.base import PortfolioContext
from moneymachine.strategies.trend import TrendTSMOM
from moneymachine.timeutil import now_ms
from moneymachine.types import Instrument

BTC, ETH = "BTC-USDT-SWAP", "ETH-USDT-SWAP"
INST = {BTC: Instrument(BTC, 0.01, 0.01, 0.01, 0.1), ETH: Instrument(ETH, 0.1, 0.01, 0.01, 0.01)}
T = 1_796_947_200_000  # 2026-12-11 00:00 UTC


class SlowArm:
    """Slow portfolio stub; blocks in its worker thread until ``gate`` is set (if given)."""
    kind, portfolio, slow, symbols = "stub", True, True, [BTC, ETH]

    def __init__(self, sid="T1b_trend", gate=None):
        self.id, self.gate = sid, gate

    def warmup(self):
        return 1

    def on_portfolio(self, ctx):
        if self.gate is not None:
            assert self.gate.wait(10)
        ctx.log("ml_targets", "stub")
        return None

    def get_state(self):
        return {}

    def set_state(self, st):
        pass


def _runner(tmp_path, arm):
    cfg = Config(run_name="t", db_path=tmp_path / "v2.sqlite", symbols=[BTC, ETH], strategy_tf="1D",
                 matching_tf="1m", store_dir=tmp_path, archive_dir=None, warmup_bars=5,
                 strategies=[StrategyConfig("hold", "buy_and_hold", [BTC])], benchmark="hold")
    lg = Ledger(cfg.db_path, "r1")
    lg.start_run("t", "paper", "")
    eng = Engine(cfg, INST, FundingBook(0, 8), lg, matching_tf="1m")
    eng.strategies.append(arm)
    eng.broker.add_account(arm.id, 1000.0)
    return LiveRunner(cfg, eng, None, lg, None), eng, lg


def _events(lg, sid):
    return lg.db.execute("SELECT level, kind, message FROM events WHERE strategy=? ORDER BY rowid", (sid,)).fetchall()


def test_failed_portfolio_job_leaves_an_error_event(tmp_path, monkeypatch):
    """The job task is never awaited: an exception outside run_portfolio_job (here: the worker
    thread cannot be started) used to vanish with no ledger row; it must be an error event."""
    arm = SlowArm()
    runner, eng, lg = _runner(tmp_path, arm)

    async def cannot_start(*a, **k):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(asyncio, "to_thread", cannot_start)

    async def go():
        runner._dispatch_portfolio([(arm, eng._pctx(arm, now_ms() - 60_000, False))], replay=False)
        await asyncio.gather(*runner.inflight.values(), return_exceptions=True)

    asyncio.run(go())
    ev = _events(lg, arm.id)
    assert any(lvl == "error" and kind == "strategy_error" and "can't start new thread" in msg for lvl, kind, msg in ev)
    lg.close()


def test_decision_still_running_next_day_is_reported(tmp_path):
    """A decision that never returns blocks every later one ('busy'). That used to be a warn-level
    row the monitor ignores, so the arm could stop deciding with only 'decision not executed' alerts."""
    from moneymachine.monitor import check

    gate = threading.Event()
    arm = SlowArm(gate=gate)
    runner, eng, lg = _runner(tmp_path, arm)
    day2 = now_ms() - 60_000

    async def go():
        runner._dispatch_portfolio([(arm, eng._pctx(arm, day2 - 90_000, False))], replay=False)   # stuck
        await asyncio.sleep(0.05)
        runner._dispatch_portfolio([(arm, eng._pctx(arm, day2, False))], replay=False)            # next decision
        gate.set()
        await asyncio.gather(*runner.inflight.values())

    asyncio.run(go())
    busy = [(lvl, msg) for lvl, kind, msg in _events(lg, arm.id) if kind == "busy"]
    assert busy and busy[0][0] == "error"
    probe = {"state": lambda s: "active", "memory": lambda s: (0, 0), "disk_free": lambda p: 10 * 2**30}
    alerts = check(tmp_path / "v2.sqlite", now_ms=now_ms(), since_ms=day2 - 1, probe=probe, services=())
    assert any(a.key.startswith(f"event:busy:{arm.id}:") for a in alerts)
    lg.close()


def _trend(sync=True):
    return TrendTSMOM(StrategyConfig("T1b_trend", "trend_tsmom", [BTC, ETH], {"long_only": True, "sync": sync}))


def _ctx():
    return PortfolioContext("T1b_trend", now=T, timeframe="1D", equity=1000.0, positions={}, marks={})


def test_trend_arm_retries_within_the_decision(monkeypatch):
    """2026-12-11: one failed or early fetch cost the trend arm the whole day. Now: an OKX error or a
    missing daily close is retried (same t, same rule) before giving up."""
    from moneymachine.ml import trend as TR

    calls, slept = [], []
    answers = [OkxError("/api/v5/market/history-candles code=50026 msg=System error"),
               (None, {"reason": f"daily close for decision time {T} not available yet"}),
               ({BTC: 0.25, ETH: 0.0}, {"signal": {BTC: 1 / 3, ETH: -1.0}, "gross": 0.25, "turnover": 0.25})]

    def fake(insts, t, current, *, long_only=True, sync=True):
        calls.append((t, sync))
        a = answers[min(len(calls), len(answers)) - 1]
        if isinstance(a, Exception):
            raise a
        return a

    monkeypatch.setattr(TR, "live_targets", fake)
    monkeypatch.setattr("time.sleep", lambda s: slept.append(s))
    ctx = _ctx()
    got = Engine.run_portfolio_job(_trend(), ctx)
    assert got == {BTC: 0.25, ETH: 0.0}
    assert [k for k, _, _ in ctx.logs] == ["ml_retry", "ml_retry", "ml_targets"]
    assert calls == [(T, True)] * 3 and len(slept) == 2

    # never there: gives up after the last retry with the usual ml_skip (bounded, no endless loop)
    calls.clear(), slept.clear()
    answers[:] = [(None, {"reason": "daily close not available yet"})]
    ctx = _ctx()
    assert Engine.run_portfolio_job(_trend(), ctx) is None
    assert [k for k, _, _ in ctx.logs][-1] == "ml_skip" and len(calls) == len(slept) + 1 and 2 <= len(slept) <= 4
    assert sum(slept) < 15 * 60                     # well inside the 60-minute decision window


def test_trend_arm_without_sync_never_waits(monkeypatch):
    """sync=False (tests, offline replays): one attempt, as before."""
    from moneymachine.ml import trend as TR

    calls, slept = [], []
    monkeypatch.setattr(TR, "live_targets", lambda *a, **k: calls.append(1) or (None, {"reason": "no data"}))
    monkeypatch.setattr("time.sleep", lambda s: slept.append(s))
    ctx = _ctx()
    assert Engine.run_portfolio_job(_trend(sync=False), ctx) is None
    assert calls == [1] and slept == [] and [k for k, _, _ in ctx.logs] == ["ml_skip"]
