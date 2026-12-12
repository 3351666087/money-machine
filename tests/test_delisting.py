"""A configured symbol that OKX delists (RVN 2026-11-19, SOPH 2026-12-10) must not crash the paper
process, hold back portfolio decisions, or leave positions frozen at a price that never updates."""
from __future__ import annotations

import asyncio

import pytest

from conftest import SYM
from moneymachine import live
from moneymachine.config import Config, StrategyConfig
from moneymachine.engine import Engine
from moneymachine.ledger import Ledger
from moneymachine.market.okx_rest import OkxError
from moneymachine.sim.funding import FundingBook
from moneymachine.types import Bar, Instrument

ETH, DEAD = "ETH-USDT-SWAP", "SOPH-USDT-SWAP"
M, DAY = 60_000, 86_400_000
T0 = 1_765_324_800_000  # 2025-12-10 00:00 UTC
INST = {SYM: Instrument(SYM, 0.01, 1, 1, 0.1), ETH: Instrument(ETH, 0.1, 1, 1, 0.01),
        DEAD: Instrument(DEAD, 10, 1, 1, 0.0001)}


class Book:
    """Portfolio stub; the targets are set by the test."""
    kind, portfolio, slow, id, symbols = "fixed", True, False, "pf", [SYM, ETH, DEAD]

    def __init__(self):
        self.targets = {}

    def warmup(self):
        return 1

    def on_portfolio(self, ctx):
        return self.targets

    def get_state(self):
        return {}

    def set_state(self, st):
        pass


def make_cfg(tmp_path):
    return Config(run_name="t", db_path=tmp_path / "p.sqlite", symbols=[SYM, ETH, DEAD], strategy_tf="1D",
                  matching_tf="1m", store_dir=tmp_path / "store", archive_dir=None, warmup_bars=5,
                  strategies=[StrategyConfig("hold", "buy_and_hold", [SYM])])


def engine_with_dead_position(cfg, ledger):
    """pf: short 200 DEAD (avg ~0.5, last mark 0.4) and long 5 ETH; an unfilled order on DEAD."""
    eng = Engine(cfg, dict(INST), FundingBook(0, 8), ledger, matching_tf="1m")
    st = Book()
    eng.strategies.append(st)
    eng.broker.add_account("pf", 1000.0)
    eng.trading_from = T0
    for s, px in ((SYM, 100.0), (ETH, 10.0), (DEAD, 0.5)):
        eng.process_bar(s, Bar(T0 + DAY - 4 * M, px, px, px, px))
    st.targets = {DEAD: -0.1, ETH: 0.05}
    eng.risk.rebalance("pf", st.targets, now=T0 + DAY - 4 * M, active_from=T0 + DAY - 4 * M)
    for s, px in ((SYM, 100.0), (ETH, 10.0), (DEAD, 0.5)):
        eng.process_bar(s, Bar(T0 + DAY - 3 * M, px, px, px, px))   # fills
    for s, px in ((SYM, 100.0), (ETH, 10.0), (DEAD, 0.4)):
        eng.process_bar(s, Bar(T0 + DAY - 2 * M, px, px, px, px))   # DEAD's last bar
    acct = eng.broker.accounts["pf"]
    assert acct.positions[DEAD].qty == -200 and acct.positions[ETH].qty == 5
    eng.broker.submit("pf", symbol=DEAD, side="buy", type="market", qty=10, price=None, role="rebalance",
                      active_from=T0 + DAY, now=T0 + DAY - 2 * M)
    for s, px in ((SYM, 100.0), (ETH, 10.0)):                         # DEAD: no more bars
        eng.process_bar(s, Bar(T0 + DAY - M, px, px, px, px))
    return eng, st


def test_delisted_symbol_is_settled_and_no_longer_blocks_decisions(tmp_path):
    lg = Ledger(":memory:", "d")
    eng, st = engine_with_dead_position(make_cfg(tmp_path), lg)
    d = T0 + DAY
    assert eng.portfolio_jobs(now_wall=d + 10_000) == []          # waits for DEAD's bar (180 s grace)
    acct = eng.broker.accounts["pf"]
    bal, avg = acct.balance, acct.positions[DEAD].avg_px

    eng.mark_delisted(DEAD, d + 20_000, "test")

    assert DEAD not in eng.symbols and DEAD in eng.delisted
    assert [j[0].id for j in eng.portfolio_jobs(now_wall=d + 21_000)] == ["pf"]   # released at once
    assert acct.positions[DEAD].qty == 0 and acct.open_orders(DEAD) == []
    fee = 200 * 0.4 * eng.broker.taker_fee
    assert acct.balance == pytest.approx(bal + 200 * (avg - 0.4) - fee)   # short closed at the last mark
    fills = lg.db.execute("SELECT side, role, qty, price FROM fills WHERE symbol=? AND role='delisted'",
                          (DEAD,)).fetchall()
    assert fills == [("buy", "delisted", 200.0, 0.4)]
    assert lg.db.execute("SELECT exit_reason FROM trades WHERE symbol=?", (DEAD,)).fetchall() == [("delisted",)]
    assert lg.db.execute("SELECT level FROM events WHERE kind='delisted'").fetchall() == [("error",)]
    # a target for the delisted symbol can no longer become an order
    eng.risk.rebalance("pf", {DEAD: -0.2, ETH: 0.05}, now=d + 30_000, active_from=d + 30_000)
    assert acct.open_orders(DEAD) == []
    assert DEAD not in eng.to_state()["broker"]["last_bar_ts"]


def test_runtime_51001_marks_symbol_delisted_once(tmp_path):
    lg = Ledger(":memory:", "r")
    cfg = make_cfg(tmp_path)
    eng, _ = engine_with_dead_position(cfg, lg)

    class Rest:
        calls = 0

        def fetch_range(self, inst, *a, **k):
            Rest.calls += 1
            raise OkxError(f"/api/v5/market/candles code=51001 msg=Instrument ID {inst} does not exist")

        def instruments(self, kind):
            return {SYM: INST[SYM], ETH: INST[ETH]}

    async def go():
        runner = live.LiveRunner(cfg, eng, Rest(), lg, FundingBook(0, 8))
        task = asyncio.create_task(runner.consumer())
        for _ in range(3):                                   # three watchdog polls
            runner.queue.put_nowait(("poll", DEAD))
        for _ in range(100):
            await asyncio.sleep(0.01)
            if runner.queue.empty() and DEAD in eng.delisted:
                break
        await asyncio.sleep(0.05)
        task.cancel()
        return runner

    runner = asyncio.run(go())
    assert DEAD in eng.delisted and DEAD not in runner._last_bar_wall
    assert Rest.calls == 1                                   # later polls are dropped, not retried
    assert lg.db.execute("SELECT COUNT(*) FROM events WHERE kind='handler_error'").fetchone()[0] == 0
    assert lg.db.execute("SELECT COUNT(*) FROM events WHERE kind='delisted'").fetchone()[0] == 1
    assert eng.broker.accounts["pf"].positions[DEAD].qty == 0


@pytest.mark.parametrize("still_configured", [True, False])  # False: removed from candidates.txt by hand
def test_paper_resume_with_delisted_symbol_starts_and_settles(tmp_path, monkeypatch, still_configured):
    monkeypatch.chdir(tmp_path)
    cfg = make_cfg(tmp_path)
    lg = Ledger(cfg.db_path, "run1")
    lg.start_run("t", "paper", "")
    eng, _ = engine_with_dead_position(cfg, lg)
    eng.strategies.pop()                    # the stub is not in the config; its account stays in the state
    lg.save_state(T0 + DAY, eng.to_state())
    lg.close()

    class Rest:
        def instruments(self, kind):
            return {SYM: INST[SYM], ETH: INST[ETH]}   # OKX's current list: DEAD is gone

        def funding_recent(self, inst, since):
            return []

    async def no_run(self):
        self.save_state(force=True)

    monkeypatch.setattr(live, "OkxRest", Rest)
    monkeypatch.setattr(live.LiveRunner, "run", no_run)
    if not still_configured:
        cfg.symbols = [SYM, ETH]
    asyncio.run(live.run_paper(cfg, resume_run="run1"))   # used to raise "instrument specs missing"

    lg = Ledger(cfg.db_path, "run1")
    st = lg.load_state()["broker"]
    assert DEAD not in st["accounts"]["pf"]["positions"] and ETH in st["accounts"]["pf"]["positions"]
    assert DEAD not in st["last_bar_ts"]
    assert lg.db.execute("SELECT price FROM fills WHERE role='delisted'").fetchall() == [(0.4,)]
    msg = lg.db.execute("SELECT message FROM events WHERE kind='delisted'").fetchone()[0]
    assert "start-up" in msg and "'pf': -200" in msg
    lg.close()
