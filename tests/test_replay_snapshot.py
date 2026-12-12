"""A decision released while catch-up replays bars must be sized from the state at the time it
runs, not from the replayed release instant: a 'keep what I hold' answer must not trade."""
from __future__ import annotations

import asyncio
from pathlib import Path

from conftest import SYM
from moneymachine import live
from moneymachine.config import Config, StrategyConfig
from moneymachine.engine import Engine
from moneymachine.ledger import Ledger
from moneymachine.sim.funding import FundingBook
from moneymachine.types import Bar, Instrument

ETH = "ETH-USDT-SWAP"
M, DAY = 60_000, 86_400_000
D = 1_704_153_600_000  # 2024-01-02 00:00 UTC
INST = {SYM: Instrument(SYM, 0.01, 0.01, 0.01, 0.1), ETH: Instrument(ETH, 0.1, 0.01, 0.01, 0.01)}


class Hold:
    """Slow portfolio arm whose rule says 'no trade' (as T1b inside its 25% band): target = current weights."""
    kind, portfolio, slow, symbols, id = "stub", True, True, [SYM, ETH], "pf"

    def warmup(self):
        return 1

    def on_portfolio(self, ctx):
        if ctx.catchup:
            return None
        ctx.log("ml_targets", "hold")
        return ctx.weights()

    def get_state(self):
        return {}

    def set_state(self, st):
        pass


class FakeRest:
    def __init__(self, data):
        self.data = data

    def fetch_range(self, sym, tf, start, end, history=False):
        return [b for b in self.data[sym] if start <= b.ts <= end]


def px(t):  # flat until 00:00, then +0.25%/minute (BTC +3.5% by 00:14)
    return 40_000.0 * (1 + 0.0025 * max(0, (t - D) // M))


def test_replayed_release_is_sized_from_current_state(monkeypatch):
    cfg = Config(run_name="t", db_path=Path("unused.sqlite"), symbols=[SYM, ETH], strategy_tf="1D",
                 matching_tf="1m", warmup_bars=5, strategies=[StrategyConfig("hold", "buy_and_hold", [SYM])])
    eng = Engine(cfg, INST, FundingBook(0, 8), Ledger(":memory:", "lp"), matching_tf="1m")
    st = Hold()
    eng.strategies.append(st)
    eng.broker.add_account(st.id, 10_000.0)
    eng.trading_from = D - DAY
    data = {SYM: [Bar(t, px(t), px(t), px(t), px(t), 1) for t in range(D - 60 * M, D + 30 * M, M)],
            ETH: [Bar(t, 2000.0, 2000.0, 2000.0, 2000.0, 1) for t in range(D - 60 * M, D + 30 * M, M)]}
    eng.broker.submit("pf", symbol=SYM, side="buy", type="market", qty=0.12, price=None, role="rebalance",
                      active_from=D - 60 * M, now=D - 60 * M)       # ~48% of equity in BTC
    for i in range(51):  # 23:00 … 23:50, then the process stops
        for s in (SYM, ETH):
            eng.process_bar(s, data[s][i])
    assert abs(eng.broker.accounts["pf"].positions[SYM].qty - 0.12) < 1e-9
    now = D + 15 * M + 30_000  # restart, catch-up done 00:15:30
    monkeypatch.setattr(live, "now_ms", lambda: now)
    runner = live.LiveRunner(cfg, eng, FakeRest(data), eng.ledger, FundingBook(0, 8))

    async def go():
        await runner.catch_up()
        await asyncio.gather(*runner.inflight.values())

    asyncio.run(go())
    kinds = [k for (k,) in eng.ledger.db.execute("SELECT kind FROM events WHERE strategy='pf'")]
    assert kinds == ["ml_targets"]                       # decided (item 1)
    assert eng.broker.accounts["pf"].open_orders() == []  # ... and 'hold' did not turn into a trade
