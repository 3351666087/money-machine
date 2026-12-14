"""A configured symbol that OKX delists (RVN 2026-11-19, SOPH 2026-12-10) must not crash the paper
process, hold back portfolio decisions, or leave positions frozen at a price that never updates."""
from __future__ import annotations

import asyncio
import os
import subprocess
from pathlib import Path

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


@pytest.mark.parametrize("missing", [3, 4])  # 32 configured symbols: start-up goes on without max(2, 32 // 10) = 3
def test_monitor_knows_how_many_missing_symbols_start_up_accepts(tmp_path, monkeypatch, missing):
    from moneymachine.monitor import startup_refuses

    monkeypatch.chdir(tmp_path)
    cfg = make_cfg(tmp_path)
    lg = Ledger(cfg.db_path, "run1")
    lg.start_run("t", "paper", "")
    eng, _ = engine_with_dead_position(cfg, lg)
    eng.strategies.pop()
    lg.save_state(T0 + DAY, eng.to_state())
    lg.close()
    extra = [f"C{i:02d}-USDT-SWAP" for i in range(29)]
    cfg.symbols = [SYM, ETH, DEAD, *extra]
    gone = {DEAD, *extra[:missing - 1]}

    class Rest:
        def instruments(self, kind):
            return {SYM: INST[SYM], ETH: INST[ETH],
                    **{s: Instrument(s, 1, 1, 1, 0.01) for s in extra if s not in gone}}

        def funding_recent(self, inst, since):
            return []

    async def no_run(self):
        self.save_state(force=True)

    monkeypatch.setattr(live, "OkxRest", Rest)
    monkeypatch.setattr(live.LiveRunner, "run", no_run)
    refuses = startup_refuses(missing, len(cfg.symbols))
    assert refuses == (missing == 4)
    if refuses:
        with pytest.raises(ValueError, match="not starting"):
            asyncio.run(live.run_paper(cfg, resume_run="run1"))
    else:
        asyncio.run(live.run_paper(cfg, resume_run="run1"))


# ── scripts/drop_candidate.sh: the only way a symbol leaves store/ml/candidates.txt ──────────────
SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
LIMITED, DOWN = "LIMITED-USDT-SWAP", "DOWN-USDT-SWAP"
FAKE_CURL = f"""#!/bin/sh
for a in "$@"; do url="$a"; done
case "$url" in
  *instId={DEAD}) echo '{{"code":"51001","data":[],"msg":"Instrument ID does not exist."}}' ;;
  *instId={LIMITED}) echo '{{"code":"50011","data":[],"msg":"Too Many Requests"}}' ;;
  *instId={DOWN}) echo "curl: (28) timed out" >&2; exit 28 ;;
  *instId=*) echo '{{"code":"0","data":[{{"alias":"","instId":"'"${{url##*instId=}}"'","state":"live"}}],"msg":""}}' ;;
esac
"""


def _on_path(tmp_path, name: str, text: str) -> dict:
    """Environment in which ``name`` is the given stand-in program (no network, no ssh)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / name).write_text(text)
    (bin_dir / name).chmod(0o755)
    return {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "HOME": str(tmp_path)}


def _drop(tmp_path, *symbols):
    names = tmp_path / "candidates.txt"
    names.write_text("".join(f"{s}\n" for s in (SYM, LIMITED, DOWN, DEAD, ETH)))
    env = {**_on_path(tmp_path, "curl", FAKE_CURL), "MM_CANDIDATES": str(names)}
    r = subprocess.run(["bash", str(SCRIPTS / "drop_candidate.sh"), *symbols], env=env, capture_output=True,
                       text=True, timeout=60)
    return r, names.read_text().split(), sorted(tmp_path.glob("candidates.txt.bak-*"))


def test_drop_candidate_removes_a_delisted_contract_and_keeps_a_backup(tmp_path):
    r, left, backups = _drop(tmp_path, DEAD)
    assert r.returncode == 0, r.stderr
    assert left == [SYM, LIMITED, DOWN, ETH]                       # order kept, nothing else touched
    assert [b.read_text().split() for b in backups] == [[SYM, LIMITED, DOWN, DEAD, ETH]]
    assert "5 → 4" in r.stdout and DEAD in r.stdout
    assert not list(tmp_path.glob("candidates.txt.new*"))


@pytest.mark.parametrize("symbols, code", [
    ((ETH,), 3),                    # still trading: removing it would change what the arms can trade
    ((DEAD, ETH), 3),               # one bad name stops the whole call
    ((LIMITED,), 2),                # OKX answered something else than "does not exist"
    ((DOWN,), 2),                   # OKX unreachable
    (("BTC-USDT",), 1), (("btc-usdt-swap",), 1), (("X-USDT-SWAP; reboot",), 1), ((), 1),
])
def test_drop_candidate_refuses_and_leaves_the_list_alone(tmp_path, symbols, code):
    r, left, backups = _drop(tmp_path, *symbols)
    assert r.returncode == code, r.stdout + r.stderr
    assert left == [SYM, LIMITED, DOWN, DEAD, ETH] and backups == []


def test_drop_candidate_skips_a_name_that_is_not_in_the_list(tmp_path):
    r, left, backups = _drop(tmp_path, "GONE-USDT-SWAP")
    assert r.returncode == 0 and "跳过" in r.stdout
    assert left == [SYM, LIMITED, DOWN, DEAD, ETH] and backups == []


def test_server_sh_sends_the_script_and_only_contract_names(tmp_path):
    env = _on_path(tmp_path, "ssh", '#!/bin/sh\nprintf "%s\\n" "$@" > "$HOME/args"\ncat > "$HOME/stdin"\n')
    server = ["bash", str(SCRIPTS / "server.sh"), "root@host", "drop-candidate"]
    r = subprocess.run([*server, DEAD, "RVN-USDT-SWAP"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    host, remote = (tmp_path / "args").read_text().splitlines()
    assert host == "root@host"
    assert remote == f"su -s /bin/bash mm -c 'cd /opt/money-machine/app && bash -s -- {DEAD} RVN-USDT-SWAP'"
    assert (tmp_path / "stdin").read_text() == (SCRIPTS / "drop_candidate.sh").read_text()
    (tmp_path / "args").unlink()
    for bad in (["X-USDT-SWAP'; reboot; '"], ["$(reboot)-USDT-SWAP"], []):
        r = subprocess.run([*server, *bad], env=env, capture_output=True, text=True, timeout=60)
        assert r.returncode == 1 and not (tmp_path / "args").exists()      # ssh was never called
