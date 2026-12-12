"""LiveRunner process failures: a dead background task, a slow decision that fails after the
strategy answered, and a decision lost to a stop or a kill must each leave a ledger event."""
from __future__ import annotations

import asyncio
import sqlite3
import time

import pytest

from conftest import SYM
from moneymachine import live
from moneymachine.config import Config, StrategyConfig
from moneymachine.engine import Engine
from moneymachine.ledger import Ledger
from moneymachine.live import LiveRunner
from moneymachine.monitor import check
from moneymachine.sim.funding import FundingBook
from moneymachine.strategies.base import BarWindow
from moneymachine.types import Bar, Instrument

ETH = "ETH-USDT-SWAP"
INST = {SYM: Instrument(SYM, 0.01, 0.01, 0.01, 0.1), ETH: Instrument(ETH, 0.1, 0.01, 0.01, 0.01)}
D = 86_400_000
T0 = 1_704_067_200_000          # 2024-01-01 00:00 UTC
NOW = T0 + D + 60_000           # the tests' wall clock: one minute after the T0 + D decision
PROBE = {"state": lambda s: "active", "memory": lambda s: (0, 0), "disk_free": lambda p: 50 * 2**30}


class SlowArm:
    """Stands in for the ML / trend arms: slow portfolio strategy that logs ml_targets."""
    kind = "stub"
    portfolio = True
    slow = True
    symbols = [SYM, ETH]

    def __init__(self, sid="pf", delay=0.0):
        self.id, self.delay = sid, delay

    def warmup(self):
        return 1

    def on_portfolio(self, ctx):
        time.sleep(self.delay)
        ctx.log("ml_targets", "2 names")
        return {SYM: 0.5, ETH: -0.3}

    def get_state(self):
        return {}

    def set_state(self, st):
        pass


def make_runner(tmp_path, monkeypatch, *arms):
    monkeypatch.setattr(live, "now_ms", lambda: NOW)
    cfg = Config(run_name="t", db_path=tmp_path / "t.sqlite", symbols=[SYM, ETH], strategy_tf="1D", matching_tf="1m",
                 store_dir=tmp_path, archive_dir=None, warmup_bars=5,
                 strategies=[StrategyConfig("hold", "buy_and_hold", [SYM])], benchmark="hold")
    lg = Ledger(cfg.db_path, "r")
    lg.start_run("t", "paper", "")
    eng = Engine(cfg, INST, FundingBook(0, 8), lg, matching_tf="1m")
    for st in arms or (SlowArm(),):
        eng.strategies.append(st)
        eng.broker.add_account(st.id, 10_000.0)
    for s, px in ((SYM, 100.0), (ETH, 10.0)):
        eng.broker.on_bar(s, Bar(T0 + D - 60_000, px, px, px, px))   # last bar closes the T0 + D day
    return LiveRunner(cfg, eng, None, lg, FundingBook(0, 8))


def stub_tasks(r, **override):
    async def idle():
        await r.stop.wait()

    async def nothing():
        pass

    r.catch_up = nothing
    for n in ("ws_loop", "consumer", "funding_poll", "watchdog"):
        setattr(r, n, override.get(n, idle))


def start(r, st, decision=T0 + D):
    """What _dispatch_portfolio does for a slow arm."""
    r.inflight[(st.id, "*")] = asyncio.create_task(r._slow_portfolio_job(st, r.engine._pctx(st, decision, False)))


def stop_at_once(r):
    async def watchdog():             # what the watchdog does when --max-minutes is reached
        r.stop.set()
    return watchdog


def committed(tmp_path):
    """Events as another process (the monitor) sees them: committed rows only."""
    db = sqlite3.connect(tmp_path / "t.sqlite")
    try:
        return db.execute("SELECT level, strategy, kind, message FROM events ORDER BY rowid").fetchall()
    finally:
        db.close()


# ── (2) a dead background task ───────────────────────────────────────────
def test_dead_background_task_exits_nonzero_after_saving(tmp_path, monkeypatch):
    r = make_runner(tmp_path, monkeypatch)

    async def boom():
        raise sqlite3.OperationalError("database or disk is full")

    stub_tasks(r, consumer=boom)
    with pytest.raises(RuntimeError, match="consumer"):
        asyncio.run(asyncio.wait_for(r.run(), 5))       # before the fix: hangs → TimeoutError
    assert [(lv, k, m) for lv, _, k, m in committed(tmp_path)] == \
        [("error", "task_died", "consumer: OperationalError: database or disk is full")]


def test_dead_task_lets_the_running_decision_finish_first(tmp_path, monkeypatch):
    st = SlowArm(delay=0.3)
    r = make_runner(tmp_path, monkeypatch, st)

    async def consumer():   # releases the 00:00 decision, then dies while it runs
        start(r, st)
        raise RuntimeError("boom")

    stub_tasks(r, consumer=consumer)
    with pytest.raises(RuntimeError, match="consumer"):
        asyncio.run(asyncio.wait_for(r.run(), 5))
    assert [k for _, s, k, _ in committed(tmp_path) if s == "pf"] == ["ml_targets"]
    orders = r.ledger.load_state()["broker"]["accounts"]["pf"]["orders"]
    assert {o["symbol"] for o in orders.values()} == {SYM, ETH}       # committed and saved for the restart


def test_normal_stop_is_not_a_dead_task(tmp_path, monkeypatch):
    r = make_runner(tmp_path, monkeypatch)
    stub_tasks(r, watchdog=stop_at_once(r))
    asyncio.run(asyncio.wait_for(r.run(), 5))
    assert not [e for e in committed(tmp_path) if e[2] == "task_died"]


# ── (3) a slow decision failing after the strategy answered ───────────────
def test_slow_portfolio_commit_error_is_logged(tmp_path, monkeypatch):
    st = SlowArm()
    r = make_runner(tmp_path, monkeypatch, st)

    def broken(*a, **k):              # e.g. a held symbol that is no longer in the instrument list
        raise KeyError("RVN-USDT-SWAP")

    monkeypatch.setattr(r.engine.risk, "rebalance", broken)

    async def go():
        start(r, st)
        await asyncio.wait(list(r.inflight.values()))

    asyncio.run(go())
    assert r.inflight[("pf", "*")].exception() is None
    ev = [(lv, k, m) for lv, s, k, m in r.ledger.db.execute("SELECT level, strategy, kind, message FROM events")
          if s == "pf"]
    assert ev[0][:2] == ("info", "ml_targets")
    assert ev[1][:2] == ("error", "strategy_error") and "KeyError" in ev[1][2] and len(ev) == 2


def test_slow_symbol_commit_error_is_logged(tmp_path, monkeypatch):
    class SlowRule:                   # per-symbol slow arm (the LLM kinds)
        id, portfolio, slow, symbols = "llm", False, True, [SYM]

        def on_bar(self, ctx, bw):
            return ["intent"]

    r = make_runner(tmp_path, monkeypatch)
    st = SlowRule()
    r.engine.broker.add_account(st.id, 10_000.0)

    def broken(*a, **k):
        raise ValueError("bad intent")

    monkeypatch.setattr(r.engine.risk, "apply", broken)
    ctx = r.engine._ctx(st, SYM, T0 + D, False)
    asyncio.run(r._slow_job(st, ctx, BarWindow.from_bars([Bar(T0, 1, 1, 1, 1)]), T0 + D))
    ev = r.ledger.db.execute("SELECT level, kind, message FROM events WHERE strategy='llm'").fetchall()
    assert len(ev) == 1 and ev[0][:2] == ("error", "strategy_error") and "bad intent" in ev[0][2]


# ── (4) a decision lost to a stop or a kill ───────────────────────────────
def test_graceful_stop_records_the_dropped_decision(tmp_path, monkeypatch):
    st = SlowArm(delay=1.0)
    r = make_runner(tmp_path, monkeypatch, st)

    async def watchdog():             # releases the decision; SIGTERM arrives while it runs
        start(r, st)
        await asyncio.sleep(0.1)
        r.stop.set()

    stub_tasks(r, watchdog=watchdog)
    asyncio.run(asyncio.wait_for(r.run(), 5))
    assert [(lv, k) for lv, s, k, _ in committed(tmp_path) if s == "pf"] == [("warn", "decision_dropped")]


def test_answer_arriving_after_stop_records_the_dropped_decision(tmp_path, monkeypatch):
    st = SlowArm()
    r = make_runner(tmp_path, monkeypatch, st)

    async def go():
        r.stop.set()
        await r._slow_portfolio_job(st, r.engine._pctx(st, T0 + D, False))

    asyncio.run(go())
    assert [k for (k,) in r.ledger.db.execute("SELECT kind FROM events WHERE strategy='pf'")] == ["decision_dropped"]


def test_resume_records_a_decision_left_without_outcome(tmp_path, monkeypatch):
    lost, decided, running, added = SlowArm("lost"), SlowArm("decided"), SlowArm("running", delay=0.5), SlowArm("added")
    r = make_runner(tmp_path, monkeypatch, lost, decided, running)
    r.engine.record_equity(T0)                                         # these existed before the T0 + D decision
    r.ledger.event(T0 + D + 30_000, "info", "decided", "ml_targets", "2 names")
    r.engine.strategies.append(added)                                  # a new arm added on this resume
    r.engine.broker.add_account(added.id, 10_000.0)
    stub_tasks(r, watchdog=stop_at_once(r))

    async def catch_up():                                              # catch-up released one arm's decision
        start(r, running)

    r.catch_up = catch_up
    asyncio.run(asyncio.wait_for(r.run(), 5))

    def missed():
        return [(lv, s) for lv, s, k, _ in committed(tmp_path) if k == "missed_decision"]

    assert missed() == [("warn", "lost")]
    again = LiveRunner(r.cfg, r.engine, None, r.ledger, r.funding)     # a second restart the same day
    stub_tasks(again, watchdog=stop_at_once(again))
    asyncio.run(asyncio.wait_for(again.run(), 5))
    assert missed() == [("warn", "lost"), ("warn", "running")]        # once each; "running" was dropped by the stop
    alerts = check(tmp_path / "t.sqlite", now_ms=NOW, since_ms=0, services=(), probe=PROBE)
    assert [a.level for a in alerts if a.key.startswith("event:missed_decision:lost:")] == ["warn"]
