"""Live portfolio decisions: catch-up replay near 00:00 UTC and late-closing symbols."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from conftest import SYM
from moneymachine import live
from moneymachine.config import Config, StrategyConfig
from moneymachine.engine import Engine
from moneymachine.ledger import Ledger
from moneymachine.sim.funding import FundingBook
from moneymachine.types import Bar, Instrument

ETH = "ETH-USDT-SWAP"
M = 60_000
DAY = 86_400_000
D = 1_704_153_600_000  # 2024-01-02 00:00 UTC: the daily decision time under test
INST = {SYM: Instrument(SYM, 0.01, 0.01, 0.01, 0.1), ETH: Instrument(ETH, 0.1, 0.01, 0.01, 0.01)}


class SlowDaily:
    """Stand-in for an ML / trend arm: slow, portfolio, skips catch-up decisions."""
    kind = "stub"
    portfolio = True
    slow = True
    symbols = [SYM, ETH]

    def __init__(self):
        self.id = "pf"
        self.calls: list[tuple[int, bool]] = []

    def warmup(self):
        return 1

    def on_portfolio(self, ctx):
        self.calls.append((ctx.now, ctx.catchup))
        if ctx.catchup:
            ctx.log("ml_skip", "stale decision (catch-up) — positions left unchanged")
            return None
        ctx.log("ml_targets", "stub", {"targets": {SYM: 0.5}})
        return {SYM: 0.5}

    def get_state(self):
        return {}

    def set_state(self, st):
        pass


class FakeRest:
    def __init__(self, data: dict[str, list[Bar]]):
        self.data = data

    def fetch_range(self, sym, tf, start, end, history=False):
        return [b for b in self.data[sym] if start <= b.ts <= end]


def _engine(st: SlowDaily) -> tuple[Config, Engine]:
    cfg = Config(run_name="t", db_path=Path("unused.sqlite"), symbols=[SYM, ETH], strategy_tf="1D",
                 matching_tf="1m", warmup_bars=5, strategies=[StrategyConfig("hold", "buy_and_hold", [SYM])])
    eng = Engine(cfg, INST, FundingBook(0, 8), Ledger(":memory:", "lp"), matching_tf="1m")
    eng.strategies.append(st)
    eng.broker.add_account(st.id, 10_000.0)
    eng.trading_from = D - DAY
    return cfg, eng


def _bars(lo: int, hi: int, p0: float) -> list[Bar]:
    # every minute has its own open, so the fill price tells which bar filled the order
    return [Bar(t, p0 + i, p0 + i + 1, p0 + i - 1, p0 + i + 0.5, 1.0)
            for i, t in enumerate(range(lo, hi + 1, M))]


def _restart(monkeypatch, now: int):
    """Process ran until 23:50, was down over 00:00 and catches up at ``now``."""
    st = SlowDaily()
    cfg, eng = _engine(st)
    data = {SYM: _bars(D - 60 * M, D + 30 * M, 40_000.0), ETH: _bars(D - 60 * M, D + 30 * M, 2_000.0)}
    for i in range(51):  # 23:00 … 23:50
        for s in (SYM, ETH):
            eng.process_bar(s, data[s][i])
    monkeypatch.setattr(live, "now_ms", lambda: now)
    runner = live.LiveRunner(cfg, eng, FakeRest(data), eng.ledger, FundingBook(0, 8))

    async def go():
        await runner.catch_up()
        await asyncio.gather(*runner.inflight.values())

    asyncio.run(go())
    return st, eng, data


def test_recent_decision_replayed_on_restart_is_acted_on_from_wall_clock(monkeypatch):
    now = D + 15 * M + 30_000  # restart finished 00:15:30 UTC: 23:59 bar replayed as catch-up
    st, eng, data = _restart(monkeypatch, now)
    assert st.calls == [(D, False)]  # within PORTFOLIO_STALE_MS → a real decision, not a catch-up skip
    acct = eng.broker.accounts["pf"]
    orders = acct.open_orders()
    assert [(o.symbol, o.role, o.active_from) for o in orders] == [(SYM, "rebalance", now)]
    # no look-ahead: bars before the wall-clock time (00:00 … 00:15) never fill it
    assert SYM not in acct.positions or acct.positions[SYM].qty == 0
    bar_0015, bar_0016 = data[SYM][75], data[SYM][76]
    assert bar_0015.ts < now <= bar_0016.ts
    eng.process_bar(SYM, bar_0015)
    assert acct.open_orders()
    eng.process_bar(SYM, bar_0016)
    assert not acct.open_orders()
    fill = eng.ledger.db.execute("SELECT ts, price FROM fills WHERE strategy='pf'").fetchall()
    assert len(fill) == 1 and fill[0][0] == bar_0016.ts
    assert fill[0][1] > bar_0016.open  # bar open + slippage


def test_decision_older_than_stale_limit_still_skipped_on_restart(monkeypatch):
    st, eng, _ = _restart(monkeypatch, D + 61 * M)
    assert st.calls == [(D, True)]
    assert eng.broker.accounts["pf"].open_orders() == []


def test_decision_released_by_grace_is_not_released_again_by_late_symbol():
    st = SlowDaily()
    _, eng = _engine(st)
    for t in range(D - 60 * M, D, M):
        eng.process_bar(SYM, Bar(t, 100, 100, 100, 100))      # SYM closes the day at 23:59
    for t in range(D - 60 * M, D - M, M):
        eng.process_bar(ETH, Bar(t, 10, 10, 10, 10))          # ETH's 23:59 bar is late
    assert [p.now for _, p in eng.portfolio_jobs(now_wall=D + 4 * M)] == [D]  # grace release

    resumed = Engine(eng.cfg, INST, FundingBook(0, 8), Ledger(":memory:", "lp2"), matching_tf="1m")
    resumed.strategies.append(SlowDaily())
    resumed.load_state(json.loads(json.dumps(eng.to_state())))  # also across a restart

    for e in (eng, resumed):
        e.process_bar(ETH, Bar(D - M, 10, 10, 10, 10))      # late bar re-closes the same day
        assert e.portfolio_jobs(now_wall=D + 5 * M) == []
        for s, px in ((SYM, 100), (ETH, 10)):                 # next day still decides normally
            e.process_bar(s, Bar(D + DAY - M, px, px, px, px))
        assert [p.now for _, p in e.portfolio_jobs(now_wall=D + DAY + M)] == [D + DAY]
