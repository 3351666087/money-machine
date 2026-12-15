"""Real-money trend account (T1c): safety rails of the exchange client and the trader's behaviour
against a fake exchange. No network, no keys."""
from __future__ import annotations

import json
from decimal import Decimal

import httpx
import numpy as np
import pandas as pd
import pytest

from moneymachine.ml import trend as T
from moneymachine.ml.portfolio import CostModel
from moneymachine.realtrade.exchange import OkxSpot, OrderState, TradeError, floor_to
from moneymachine.realtrade.trader import DAY, RealConfig, Trader

PERPS = ["BTC-USDT-SWAP", "ETH-USDT-SWAP"]
T0 = 1_800_000_000_000 - 1_800_000_000_000 % DAY


# ── fakes ────────────────────────────────────────────────────────────────
class Clock:
    def __init__(self, t: int):
        self.t = t

    def now(self) -> int:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += int(s * 1000)


class FakeSpot:
    def __init__(self, usdt=1000.0, fee="0.001", spread_bp=2):
        self.bal = {"USDT": Decimal(str(usdt)), "BTC": Decimal(0), "ETH": Decimal(0)}
        self.px = {"BTC-USDT": Decimal("50000"), "ETH-USDT": Decimal("2500")}
        self.fee, self.spread = Decimal(fee), Decimal(spread_bp) / 10_000
        self.maker = "fill"            # fill | rest | half
        self.orders: dict[str, dict] = {}
        self.log: list[tuple] = []
        self.perm = "read_only,trade"
        self.after_accept = None       # callable(n) run after the n-th order is accepted (may raise)
        self.foreign: list[tuple[str, str]] = []

    def check(self) -> dict:
        if "withdraw" in self.perm:
            raise TradeError("this key can withdraw")
        return {"perm": self.perm}

    def _reserved(self, ccy: str) -> Decimal:
        r = Decimal(0)
        for o in self.orders.values():
            if o["state"] in ("live", "partially_filled"):
                left = o["sz"] - o["fill"]
                base, quote = o["inst"].split("-")
                if o["side"] == "buy" and ccy == quote:
                    r += left * o["px"]
                if o["side"] == "sell" and ccy == base:
                    r += left
        return r

    def balances(self) -> dict:
        return {c: {"total": v, "avail": v - self._reserved(c)} for c, v in self.bal.items()}

    def instrument(self, inst: str) -> dict:
        return {"lot": Decimal("0.00000001"), "min": Decimal("0.00001"), "tick": Decimal("0.01")}

    def ticker(self, inst: str) -> dict:
        half = self.px[inst] * self.spread / 2
        return {"bid": self.px[inst] - half, "ask": self.px[inst] + half}

    def _fill(self, o: dict, qty: Decimal, px: Decimal) -> None:
        base, quote = o["inst"].split("-")
        if o["side"] == "buy":
            self.bal[quote] -= qty * px
            self.bal[base] += qty * (1 - self.fee)
            o["fee"], o["fee_ccy"] = o["fee"] - qty * self.fee, base
        else:
            self.bal[base] -= qty
            self.bal[quote] += qty * px * (1 - self.fee)
            o["fee"], o["fee_ccy"] = o["fee"] - qty * px * self.fee, quote
        o["notional"] += qty * px
        o["fill"] += qty

    def place(self, inst, side, sz, px, kind, cl_id) -> None:
        if cl_id in self.orders:
            return                                              # duplicate id: already placed
        sz, px = Decimal(sz), Decimal(px)
        q = self.ticker(inst)
        base, quote = inst.split("-")
        if side == "buy" and sz * px > self.balances()[quote]["avail"]:
            raise TradeError("insufficient balance", "1", "51008")
        if side == "sell" and sz > self.balances()[base]["avail"]:
            raise TradeError("insufficient balance", "1", "51008")
        o = {"inst": inst, "side": side, "sz": sz, "px": px, "kind": kind, "state": "live", "fill": Decimal(0),
             "notional": Decimal(0), "fee": Decimal(0), "fee_ccy": ""}
        self.orders[cl_id] = o
        self.log.append((inst, side, kind, sz, px))
        crosses = px >= q["ask"] if side == "buy" else px <= q["bid"]
        if kind == "post_only":
            if crosses:
                o["state"] = "canceled"
            elif self.maker == "fill":
                self._fill(o, sz, px)
                o["state"] = "filled"
            elif self.maker == "half":
                self._fill(o, floor_to(sz / 2, Decimal("0.00000001")), px)
                o["state"] = "partially_filled"
        else:
            if crosses:
                self._fill(o, sz, q["ask"] if side == "buy" else q["bid"])
                o["state"] = "filled"
            else:
                o["state"] = "canceled"
        if self.after_accept:
            self.after_accept(len(self.log))

    def order(self, inst, cl_id) -> OrderState | None:
        o = self.orders.get(cl_id)
        if o is None:
            return None
        avg = o["notional"] / o["fill"] if o["fill"] else Decimal(0)
        return OrderState(cl_id, o["state"], o["fill"], avg, o["fee"], o["fee_ccy"])

    def cancel(self, inst, cl_id) -> None:
        o = self.orders.get(cl_id)
        if o and o["state"] in ("live", "partially_filled"):
            o["state"] = "canceled"

    def pending(self) -> list:
        return [(o["inst"], c) for c, o in self.orders.items() if o["state"] in ("live", "partially_filled")] + self.foreign


def closes(direction: float, days: int = 200, end: int = T0) -> pd.DataFrame:
    """Daily closes ending at ``end``: a steady trend with a little noise."""
    rng = np.random.default_rng(1)
    idx = pd.Index([end - (days - 1 - k) * DAY for k in range(days)], dtype="int64")
    steps = direction * 0.01 + rng.normal(0, 0.004, size=(days, 2))
    return pd.DataFrame(np.exp(np.cumsum(steps, axis=0)) * [50_000, 2_500], index=idx, columns=PERPS)


def make(tmp_path, px: pd.DataFrame, *, usdt=1000.0, at=T0 + 60_000, **cfg):
    cfg = RealConfig(**({"max_order_usdt": 600.0, "max_day_usdt": 2500.0, "root": tmp_path / "t1c", "maker_wait_s": 120.0,
                         "reprice_s": 30.0} | cfg))
    ex, clock = FakeSpot(usdt), Clock(at)
    ex.px = {"BTC-USDT": Decimal(str(round(px[PERPS[0]].iloc[-1], 2))), "ETH-USDT": Decimal(str(round(px[PERPS[1]].iloc[-1], 2)))}
    state = {"px": px}
    tr = Trader(cfg, ex, lambda t: state["px"].loc[:t] if t in state["px"].index else None, now=clock.now, sleep=clock.sleep)
    return tr, ex, clock, state


def kinds(ex: FakeSpot) -> list[str]:
    return [x[2] for x in ex.log]


def crit(tr: Trader) -> list[str]:
    return [e["kind"] for e in tr.L.events("crit")]


# ── exchange client: what it cannot do ───────────────────────────────────
def client(config: dict, seen: list, *, demo=False, reply=None) -> OkxSpot:
    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        if req.url.path == "/api/v5/account/config":
            return httpx.Response(200, json={"code": "0", "data": [config]})
        return httpx.Response(200, json=reply or {"code": "0", "data": [{"sCode": "0"}]})
    return OkxSpot("KEYZZ", "SECRETZZ", "PASSZZ", demo=demo, http=httpx.Client(transport=httpx.MockTransport(handler)))


def test_client_refuses_unsafe_keys_and_account_modes():
    good = {"perm": "read_only,trade", "acctLv": "1", "ip": "203.0.113.7"}
    assert client(good, []).check()["perm"] == "read_only,trade"
    for bad, word in (({**good, "perm": "read_only,trade,withdraw"}, "withdraw"), ({**good, "perm": "read_only"}, "cannot trade"),
                      ({**good, "acctLv": "3"}, "spot mode"), ({**good, "ip": ""}, "IP")):
        with pytest.raises(TradeError, match=word):
            client(bad, []).check()
    assert client({**good, "ip": "", "acctLv": "2"}, [], demo=True).check()["demo"] is True   # demo: no IP rule
    assert client({**good, "acctLv": "3"}, [], demo=True).check()["acct_level"] == "3"       # demo: multi-currency margin ok
    with pytest.raises(TradeError, match="spot mode"):
        client({**good, "acctLv": "4"}, [], demo=True).check()
    # demo keys cannot move real money: withdraw permission is reported, not refused; live still refuses
    chk = client({**good, "perm": "read_only,withdraw,trade"}, [], demo=True).check()
    assert chk["demo"] is True and "withdraw" in chk["warnings"][0]
    with pytest.raises(TradeError, match="withdraw"):
        client({**good, "perm": "read_only,withdraw,trade"}, [], demo=False).check()


def test_client_can_only_trade_two_spot_pairs_with_bounded_orders():
    seen: list = []
    c = client({}, seen)
    for method, path in (("POST", "/api/v5/asset/withdrawal"), ("POST", "/api/v5/asset/transfer"),
                         ("POST", "/api/v5/account/set-leverage"), ("GET", "/api/v5/account/positions"),
                         ("DELETE", "/api/v5/trade/order")):
        with pytest.raises(PermissionError):
            c._request(method, path)
    with pytest.raises(PermissionError):
        c.place("SOL-USDT", "buy", Decimal("1"), Decimal("10"), "ioc", "a1")
    with pytest.raises(PermissionError):
        c.place("BTC-USDT-SWAP", "sell", Decimal("1"), Decimal("10"), "ioc", "a1")
    with pytest.raises(PermissionError):
        c.place("BTC-USDT", "buy", Decimal("1"), Decimal("10"), "market", "a1")
    with pytest.raises(ValueError):
        c.place("BTC-USDT", "buy", Decimal("0"), Decimal("10"), "ioc", "a1")
    assert seen == []                                           # none of the above reached the network
    c.place("BTC-USDT", "buy", Decimal("0.00012"), Decimal("50000.1"), "post_only", "T1c1")
    body = json.loads(seen[-1].content)
    assert body == {"instId": "BTC-USDT", "tdMode": "cash", "side": "buy", "ordType": "post_only", "sz": "0.00012",
                    "px": "50000.1", "clOrdId": "T1c1"}
    assert seen[-1].headers["OK-ACCESS-SIGN"] and "x-simulated-trading" not in seen[-1].headers
    assert not any(s in repr(c) for s in ("KEYZZ", "SECRETZZ", "PASSZZ")) and "hidden" in repr(c)
    assert seen[-1].headers["OK-ACCESS-KEY"] == "KEYZZ" and "SECRETZZ" not in str(seen[-1].headers)
    # demo account in multi-currency margin: spot orders go out as cross (cash is refused there), auto-borrow off
    m_seen: list = []
    m = client({"perm": "read_only,trade", "acctLv": "3", "autoLoan": False}, m_seen, demo=True)
    m.check()
    m.place("BTC-USDT", "buy", Decimal("0.00012"), Decimal("50000.1"), "post_only", "T1c2")
    assert json.loads(m_seen[-1].content)["tdMode"] == "cross"
    with pytest.raises(TradeError, match="auto-borrow"):
        client({"perm": "read_only,trade", "acctLv": "3", "autoLoan": True}, [], demo=True).check()
    demo_seen: list = []
    d = client({}, demo_seen, demo=True)
    d.place("ETH-USDT", "sell", Decimal("0.01"), Decimal("2500"), "ioc", "T1c2")
    assert demo_seen[-1].headers["x-simulated-trading"] == "1"


def test_client_treats_duplicate_id_as_placed_and_missing_order_as_none():
    dup = {"code": "1", "data": [{"sCode": "51016", "sMsg": "Client order ID already exists"}]}
    client({}, [], reply=dup).place("BTC-USDT", "buy", Decimal("0.001"), Decimal("50000"), "ioc", "T1c1")
    gone = {"code": "51603", "msg": "Order does not exist", "data": []}
    assert client({}, [], reply=gone).order("BTC-USDT", "T1c1") is None
    client({}, [], reply={"code": "1", "data": [{"sCode": "51402", "sMsg": "already completed"}]}).cancel("BTC-USDT", "T1c1")
    with pytest.raises(TradeError, match="51008"):
        client({}, [], reply={"code": "1", "data": [{"sCode": "51008", "sMsg": "insufficient"}]}).place(
            "BTC-USDT", "buy", Decimal("1"), Decimal("50000"), "ioc", "T1c9")


# ── trader ───────────────────────────────────────────────────────────────
def test_downtrend_means_no_position_and_no_orders(tmp_path):
    tr, ex, _, _ = make(tmp_path, closes(-1))
    assert tr.run_once() == "done"
    assert ex.log == [] and ex.bal["USDT"] == Decimal("1000")
    assert json.loads(tr.L.decision(T0)["new"]) == {"BTC-USDT": 0.0, "ETH-USDT": 0.0}


def test_uptrend_buys_to_the_rule_weights_once(tmp_path):
    tr, ex, _, _ = make(tmp_path, closes(+1))
    assert tr.run_once() == "done"
    new = json.loads(tr.L.decision(T0)["new"])
    snap = tr.snapshot()
    assert all(new[i] > 0.1 for i in new) and sum(new.values()) <= 1 + 1e-9
    assert all(abs(snap.w[i] - new[i]) < 0.01 for i in new)
    assert set(kinds(ex)) == {"post_only"} and all(x[1] == "buy" for x in ex.log)
    n = len(ex.log)
    assert tr.run_once() == "idle" and len(ex.log) == n          # the same day again: nothing more
    assert crit(tr) == []


def test_unfilled_maker_orders_are_repriced_then_taken_with_a_price_cap(tmp_path):
    tr, ex, clock, _ = make(tmp_path, closes(+1))
    ex.maker = "rest"
    start = clock.t
    assert tr.run_once() == "done"
    ks = kinds(ex)
    assert ks.count("post_only") >= 2 and ks[-1] == "ioc"        # re-quoted, then crossed
    assert clock.t - start >= 120_000                            # only after the maker window
    for inst, side, kind, sz, px in ex.log:
        if kind == "ioc":
            assert px <= ex.ticker(inst)["ask"] * Decimal("1.0021")   # at most 20 bp through the quote
    snap, new = tr.snapshot(), json.loads(tr.L.decision(T0)["new"])
    assert all(abs(snap.w[i] - new[i]) < 0.01 for i in new)
    assert not [o for o in ex.orders.values() if o["state"] in ("live", "partially_filled")]


def test_partial_fills_are_completed(tmp_path):
    tr, ex, _, _ = make(tmp_path, closes(+1))
    ex.maker = "half"
    assert tr.run_once() == "done"
    snap, new = tr.snapshot(), json.loads(tr.L.decision(T0)["new"])
    assert all(abs(snap.w[i] - new[i]) < 0.01 for i in new)
    bought = sum(Decimal(o["fill_sz"]) for o in tr.L.orders("inst='BTC-USDT'"))
    assert abs(bought * (1 - ex.fee) - ex.bal["BTC"]) < Decimal("1e-9")   # ledger fills explain the balance


def test_caps_refuse_instead_of_trading_smaller(tmp_path):
    tr, ex, _, _ = make(tmp_path, closes(+1), max_order_usdt=50.0, max_day_usdt=50.0)
    assert tr.run_once() == "partial"
    assert ex.log == [] and "cap_refused" in crit(tr)


def test_stop_file_blocks_new_orders_and_halt_survives_restarts(tmp_path):
    tr, ex, _, _ = make(tmp_path, closes(+1))
    tr.stop_file.write_text("x")
    assert tr.run_once() == "stopped" and ex.log == []
    tr.stop_file.unlink()
    tr.L.set("halted", True)
    again = Trader(tr.cfg, ex, tr.closes, now=tr.now, sleep=tr.sleep)
    assert again.run_once() == "stopped" and ex.log == []
    again.resume()
    assert again.run_once() == "done" and ex.log


def test_interrupted_run_finishes_towards_the_stored_targets(tmp_path):
    tr, ex, clock, state = make(tmp_path, closes(+1))

    def boom(n):
        if n == 1:
            raise RuntimeError("process killed")
    ex.after_accept = boom
    with pytest.raises(RuntimeError):
        tr.run_once()
    assert tr.L.decision(T0)["status"] == "executing" and "run_failed" in crit(tr)
    stored = json.loads(tr.L.decision(T0)["new"])
    ex.after_accept = None
    state["px"] = closes(-1)                                     # a fresh decision would now say "flat"
    clock.sleep(300)
    again = Trader(tr.cfg, ex, tr.closes, now=clock.now, sleep=clock.sleep)
    assert again.run_once() == "done"
    snap = again.snapshot()
    assert all(abs(snap.w[i] - stored[i]) < 0.01 for i in stored)   # the first decision, not a new one, not double
    assert len(again.L.db.execute("SELECT * FROM decisions").fetchall()) == 1
    assert [e["kind"] for e in again.L.events("warn")].count("external_flow") == 0


def test_network_error_after_the_exchange_accepted_does_not_duplicate(tmp_path):
    tr, ex, _, _ = make(tmp_path, closes(+1))

    def flaky(n):
        if n == 1:
            raise httpx.ConnectError("reset")
    ex.after_accept = flaky
    assert tr.run_once() == "done"
    assert len(ex.orders) == len(ex.log) == 2                    # one order per coin, none sent twice
    snap, new = tr.snapshot(), json.loads(tr.L.decision(T0)["new"])
    assert all(abs(snap.w[i] - new[i]) < 0.01 for i in new)


def test_drawdown_stop_sells_everything_and_halts(tmp_path):
    tr, ex, clock, state = make(tmp_path, closes(+1))
    assert tr.run_once() == "done"
    ex.px = {i: p * Decimal("0.5") for i, p in ex.px.items()}    # both coins halve
    clock.sleep(600)
    assert tr.run_once() == "halted"
    assert "drawdown_stop" in crit(tr) and tr.L.get("halted") is True
    assert all(ex.bal[c] * ex.px[f"{c}-USDT"] < 1 for c in ("BTC", "ETH"))
    assert all(x[2] == "ioc" for x in ex.log if x[1] == "sell")
    n = len(ex.log)
    clock.sleep(600)
    assert tr.run_once() == "stopped" and len(ex.log) == n


def test_deposits_and_withdrawals_are_not_performance_and_not_traded(tmp_path):
    tr, ex, clock, _ = make(tmp_path, closes(+1))
    assert tr.run_once() == "done"
    nav, n = tr.nav, len(ex.log)
    ex.bal["USDT"] -= ex.bal["USDT"] * Decimal("0.9")            # most of the cash is withdrawn
    ex.bal["BTC"] += Decimal("0.01")                             # and some BTC deposited
    clock.sleep(600)
    assert tr.run_once() == "idle"
    assert abs(tr.nav / nav - 1) < 0.002 and tr.L.get("halted", False) is False
    assert [e["kind"] for e in tr.L.events("warn")].count("external_flow") == 1 and len(ex.log) == n


def test_late_or_missing_data_never_trades_on_a_stale_decision(tmp_path):
    px = closes(+1)
    tr, ex, clock, state = make(tmp_path, px)
    state["px"] = px.iloc[:-1]                                   # today's close is not published yet
    assert tr.run_once() == "waiting" and ex.log == []
    clock.t = T0 + 7 * 3_600_000                                 # still nothing at 07:00 UTC
    assert tr.run_once() == "missed" and ex.log == []
    assert "decision_missed" in crit(tr)
    state["px"] = px
    assert tr.run_once() == "idle" and ex.log == []              # the day stays missed


def test_dust_is_not_a_position(tmp_path):
    tr, ex, _, _ = make(tmp_path, closes(-1))
    ex.bal["BTC"] = Decimal("0.00002")                           # about 1 USDT
    assert tr.run_once() == "done" and ex.log == []


def test_unsafe_key_stops_the_run_before_anything_else(tmp_path):
    tr, ex, _, _ = make(tmp_path, closes(+1))
    ex.perm = "read_only,trade,withdraw"
    with pytest.raises(TradeError):
        tr.run_once()
    assert ex.log == [] and crit(tr) == ["run_failed"]


def test_foreign_orders_are_reported_not_touched(tmp_path):
    tr, ex, _, _ = make(tmp_path, closes(-1))
    ex.foreign = [("BTC-USDT", "manual123"), ("SOL-USDT", "")]
    assert tr.run_once() == "done" and tr.run_once() == "idle"
    assert [e["kind"] for e in tr.L.events("warn")].count("foreign_order") == 2   # once each, not every run


def test_smoke_round_trip_and_cost_report(tmp_path):
    tr, ex, _, _ = make(tmp_path, closes(-1))
    out = tr.smoke()
    assert out["status"] == "ok" and 0 < out["cost_usdt"] < 0.05
    assert ex.bal["BTC"] * ex.px["BTC-USDT"] < Decimal("0.01")
    f = tr.fills()
    assert len(f) == 2 and set(f["kind"]) == {"ioc"}
    assert all(abs(f["fee_bp"] - 10) < 0.01) and all(f["slip_bp"].between(0.5, 1.5))   # 10 bp fee + half of a 2 bp spread


def test_live_weights_and_returns_match_the_backtest_day_by_day(tmp_path):
    """Same rule code, a fake exchange with no fees or spread: the account must follow the backtest."""
    rng = np.random.default_rng(7)
    n = 420
    idx = pd.Index([T0 + k * DAY for k in range(n)], dtype="int64")
    drift = np.repeat(rng.choice([-0.004, 0.006], size=n // 30), 30)[:, None]
    px = pd.DataFrame(np.exp(np.cumsum(drift + rng.normal(0, 0.025, size=(n, 2)), axis=0)) * [50_000, 2_500],
                      index=idx, columns=PERPS)
    start = 150
    tr, ex, clock, state = make(tmp_path, px.iloc[:start + 1], usdt=100_000.0, at=idx[start] + 1000, maker_wait_s=0.0,
                                max_order_usdt=1e9, max_day_usdt=1e9, dd_stop=0.999, dust_usdt=0.01, fee_buffer=0.0)
    ex.fee, ex.spread = Decimal(0), Decimal(0)
    state["px"] = px
    gross, equity = [], []
    for k in range(start, n):
        t = int(idx[k])
        ex.px = {"BTC-USDT": Decimal(repr(float(px.iloc[k, 0]))), "ETH-USDT": Decimal(repr(float(px.iloc[k, 1])))}
        clock.t = t + 1000
        equity.append(tr.snapshot().equity)
        assert tr.run_once() == "done"
        gross.append(sum(tr.snapshot().w.values()))
    inp = {"px": px, "adv": px * 0 + 1e9, "fund": px * 0.0, "universe": px.notna(), "n": 2}
    bt = T.backtest(inp, long_only=True, start=int(idx[start]), end=int(idx[-1]) + 1, costs=CostModel(multiplier=0.0),
                    funding=False)["daily"]
    assert len(bt) == len(gross) and bt["turnover"].gt(0).sum() > 20          # the rule really traded
    assert np.allclose(bt["gross_exp"].to_numpy(), gross, atol=2e-4)
    live_ret = np.array(equity[1:]) / np.array(equity[:-1]) - 1
    assert np.allclose(bt["net"].to_numpy()[:-1], live_ret, atol=2e-5)
    assert crit(tr) == []


# ── monitoring: the account's ledger in the alerts and the daily report ──────────────────────────────
def today() -> int:
    import time

    return int(time.time() * 1000) // DAY * DAY


def test_watch_is_silent_until_installed_then_reports_what_the_ledger_recorded(tmp_path, monkeypatch):
    import time

    from moneymachine.realtrade import watch

    monkeypatch.delenv("MM_REAL_DEMO", raising=False)
    root, start = tmp_path / "t1c", time.time() - 1
    assert watch.problems(root, now=start, since=start, enabled=False) == [] and watch.summary(root, now=start) == []
    assert [p[:2] for p in watch.problems(root, now=start, since=start, enabled=True)] == [("real:ledger", "crit")]
    t0 = today()
    tr, ex, _, _ = make(tmp_path, closes(+1, end=t0), at=t0 + 60_000, max_order_usdt=50.0, max_day_usdt=50.0)
    assert tr.run_once() == "partial" and ex.log == []                    # both buys are above the caps
    got = watch.problems(root, now=time.time(), since=start, enabled=True)
    keys = {k for k, _, _ in got}
    assert {k.split(":")[2] for k in keys} == {"cap_refused", "target_miss", "decision_partial"}
    assert all(lv == "crit" and m.startswith("T1c 真钱账户 ") for _, lv, m in got)
    assert any("订单超过设定的上限，没有下单：BTC-USDT" in m for _, _, m in got)
    tr.L.event("crit", "cap_refused", "BTC-USDT: buy of 7.01 USDT is above the configured caps (order 50, day 50); not traded")
    again = watch.problems(root, now=time.time(), since=start, enabled=True)
    assert {k for k, _, _ in again} == keys                               # other numbers, same problem, same key
    assert watch.problems(root, now=time.time(), since=time.time() + 1, enabled=True) == []     # old events drop out
    monkeypatch.setenv("MM_REAL_DEMO", "1")                               # a demo account is never called real money
    demo = watch.problems(root, now=time.time(), since=start, enabled=True) + [("", "", m) for m in watch.summary(root, now=time.time())]
    assert demo and all("T1c 模拟交易账户" in m and "真钱" not in m for _, _, m in demo)


def test_watch_flags_missing_runs_and_halts(tmp_path, monkeypatch):
    import time

    from moneymachine.realtrade import watch

    monkeypatch.delenv("MM_REAL_DEMO", raising=False)
    t0 = today()
    tr, _, _, _ = make(tmp_path, closes(-1, end=t0), at=t0 + 60_000)
    assert tr.run_once() == "done"
    root, now = tmp_path / "t1c", time.time()
    look = lambda minutes, enabled=True: [p[:2] for p in watch.problems(root, now=now + minutes * 60, since=now + 1, enabled=enabled)]
    assert look(39) == []                                                 # a trading run may take 25 minutes
    assert look(41) == [("real:stale", "crit")]
    assert look(41, enabled=False) == []                                  # installed, timer off: nothing is expected
    tr.L.set("halted", True)
    assert look(1) == [("real:halted", "warn")] and look(1, enabled=False) == [("real:halted", "warn")]
    tr.L.set("halted", False)
    tr.stop_file.write_text("x")
    (msg,) = [m for _, _, m in watch.problems(root, now=now, since=now + 1, enabled=True)]
    assert "STOP" in msg


def test_daily_report_lines_show_equity_position_decision_and_cost(tmp_path, monkeypatch):
    import time

    from moneymachine.realtrade import watch

    monkeypatch.delenv("MM_REAL_DEMO", raising=False)
    t0 = today()
    tr, _, clock, _ = make(tmp_path, closes(+1, end=t0), at=t0 + 60_000)
    assert watch.summary(tmp_path / "t1c", now=time.time()) == ["T1c 真钱账户：已安装，还没有成功运行过"]
    assert tr.run_once() == "done"
    clock.sleep(300)
    assert tr.run_once() == "idle"                                        # this run records the account after the trades
    account, decision, cost = watch.summary(tmp_path / "t1c", now=time.time())
    snap, new, f = tr.snapshot(), json.loads(tr.L.decision(t0)["new"]), tr.fills()
    assert f"权益 {snap.equity:,.2f} USDT" in account and "状态 正常" in account
    assert all(f"{i.split('-')[0]} {snap.w[i]:.0%}" in account for i in new)
    assert "今日决策（已完成）" in decision and all(f"{i.split('-')[0]} 信号 +1.00 → 仓位 {new[i]:.0%}" in decision for i in new)
    assert f"累计成交 {len(f)} 笔" in cost and f"{(f.cost_bp * f.notional).sum() / f.notional.sum():.1f} bp" in cost
    tr.L.set("halted", True)
    assert "状态 停机" in watch.summary(tmp_path / "t1c", now=time.time())[0]
    late = watch.summary(tmp_path / "t1c", now=time.time() + 86_400)     # tomorrow, before that day's decision
    assert late[1].endswith("今日决策：还没有")


def test_monitor_pushes_an_account_problem_once_and_puts_the_account_in_the_daily_report(tmp_path, monkeypatch):
    import time

    from moneymachine.ledger import Ledger as PaperLedger
    from moneymachine.monitor import run_once

    monkeypatch.delenv("MM_REAL_DEMO", raising=False)
    lg = PaperLedger(tmp_path / "v2.sqlite", "r1")
    lg.start_run("t", "paper", "")
    lg.save_state(0, {"broker": {"accounts": {}, "marks": {}, "last_bar_ts": {}}})
    lg.commit()
    t0 = today()
    tr, _, _, _ = make(tmp_path, closes(+1, end=t0), at=t0 + 60_000, max_order_usdt=50.0, max_day_usdt=50.0)
    assert tr.run_once() == "partial"
    got, now = [], int(time.time() * 1000)
    probe = {"state": lambda s: "active", "memory": lambda s: (0, 0), "disk_free": lambda p: 10 * 2**30,
             "timer_enabled": lambda name: True}
    kw = dict(probe=probe, sender=lambda t, x: got.append((t, x)) or ["email"], summary_after_min=24 * 60,
              real_root=tmp_path / "t1c")
    db, st = tmp_path / "v2.sqlite", tmp_path / "m.json"
    run_once(db, st, now_ms=now, **kw)
    assert [t for t, _ in got] == ["【刷钱机告警】"] and "T1c 真钱账户 订单超过设定的上限" in got[0][1]
    run_once(db, st, now_ms=now + 300_000, **kw)
    assert len(got) == 1                                                  # still open: not sent again
    quiet = []
    run_once(db, tmp_path / "other.json", now_ms=now, **{**kw, "real_root": None, "sender": lambda t, x: quiet.append(t) or ["email"]})
    assert quiet == []                                                    # not asked to watch it: nothing about it
    run_once(db, st, now_ms=now + 600_000, **{**kw, "summary_after_min": 0, "funding": lambda ms: "资金费观察：测试行"})
    title, text = got[-1]
    assert title == "【刷钱机日报】" and "T1c 真钱账户：权益 1,000.00 USDT" in text and "资金费观察：测试行" in text
    assert "今日决策（没有全部完成）" in text
    lg.close()


def test_funding_watch_line_and_its_fixed_trigger():
    from moneymachine.monitor import funding_line

    now, step = T0 + 5 * 3_600_000, 8 * 3_600_000

    def feed(btc, eth, days=50, until=0):
        """One settlement every 8 hours; ``btc`` / ``eth`` give the rate at time t."""
        rate = {"BTC-USDT-SWAP": btc, "ETH-USDT-SWAP": eth}
        return lambda inst, since: [(t, rate[inst](t)) for t in range(now - days * DAY, now - until * DAY, step)]

    flat = lambda r: (lambda t: r)
    low = funding_line(now, feed(flat(0.00001), flat(-0.00002)))          # 3 a day: +1.1% and −2.2% a year
    assert "BTC 7 天 +1.1%、30 天 +1.1%" in low and "ETH 7 天 -2.2%、30 天 -2.2%" in low
    assert "未达到，现在 -0.5%" in low and "需要处理" not in low
    assert funding_line(now, feed(flat(0.0001), flat(0.0001))).startswith("【需要处理】")       # 10.95% for all 14 days
    assert funding_line(now, feed(flat(0.0002), flat(0.0))).startswith("【需要处理】")          # it is the average of the two
    assert "未达到，现在 +5.5%" in funding_line(now, feed(flat(0.0001), flat(0.0)))
    # 10.95% only since 35 days ago: the 30-day average is 10.95% for windows ending 0–5 days ago, then
    # 10.59%, 10.22%, 9.86% → at or above 10% on 8 days in a row, short of 14
    rising = lambda t: 0.0001 if t >= now - 35 * DAY else 0.0
    assert "：已连续 8 天达到，" in funding_line(now, feed(rising, rising))
    assert "数据不完整" in funding_line(now, feed(flat(0.0001), flat(0.0001), days=20))
    assert "数据不完整" in funding_line(now, feed(flat(0.0001), flat(0.0001), until=3))

    def broken(inst, since):
        raise RuntimeError("boom")

    assert funding_line(now, broken) == "资金费观察：查询失败 — RuntimeError: boom"


# ── the key is bound to an IPv4 address ──────────────────────────────────────────────────────────────
def test_connections_start_from_ipv4_and_a_refusal_is_one_line_without_the_key(tmp_path, monkeypatch, capsys):
    made = []

    def refused(req: httpx.Request) -> httpx.Response:        # what OKX answered on 2026-12-14 to a call over IPv6
        return httpx.Response(401, json={"code": "50110", "data": [],
                                         "msg": "Your IP 2001:db8::1 is not included in your API key's KEYZZ IP whitelist."})

    def transport(**kw):
        made.append(kw)
        return httpx.MockTransport(refused)

    monkeypatch.setattr(httpx, "HTTPTransport", transport)
    ex = OkxSpot("KEYZZ", "SECRETZZ", "PASSZZ", demo=True)     # no client handed in: the one the server uses
    assert made == [{"local_address": "0.0.0.0"}]
    with pytest.raises(TradeError, match="50110") as e:
        ex.check()
    assert "KEYZZ" not in str(e.value) and "<api key>" in str(e.value)

    from moneymachine.realtrade.__main__ import main
    for k, v in (("MM_REAL_API_KEY", "KEYZZ"), ("MM_REAL_SECRET_KEY", "SECRETZZ"), ("MM_REAL_PASSPHRASE", "PASSZZ"), ("MM_REAL_DEMO", "1")):
        monkeypatch.setenv(k, v)
    cfg = tmp_path / "t1c.toml"
    cfg.write_text(open("configs/real_t1c.toml").read().replace('root = "runs/real/t1c"', f'root = "{tmp_path}/t1c"'))
    assert main(["check", "--config", str(cfg)]) == 1
    out = capsys.readouterr().out
    assert out.startswith("check failed: TradeError: OKX error 50110") and "KEYZZ" not in out and "Traceback" not in out


# ── busy exchange, and the demo-only drill ───────────────────────────────────────────────────────────
def test_reads_are_asked_again_when_okx_is_busy_but_orders_are_never_resent():
    def busy_client(answers: list, seen: list, naps: list) -> OkxSpot:
        def handler(req: httpx.Request) -> httpx.Response:
            seen.append(req)
            a = answers[min(len(seen), len(answers)) - 1]
            return httpx.Response(a, text="slow down") if isinstance(a, int) else httpx.Response(200, json=a)
        return OkxSpot("KEYZZ", "SECRETZZ", "PASSZZ", demo=False, sleep=naps.append,
                       http=httpx.Client(transport=httpx.MockTransport(handler)))

    limit, ok = {"code": "50011", "msg": "Rate limit reached", "data": []}, {"code": "0", "data": [{"x": 1}]}
    seen, naps = [], []
    assert busy_client([limit, 429, ok], seen, naps)._request("GET", "/api/v5/account/balance") == [{"x": 1}]
    assert len(seen) == 3 and naps == [0.5, 1.0]
    seen, naps = [], []
    with pytest.raises(TradeError, match="50011"):                        # still busy after four tries: give up
        busy_client([limit], seen, naps)._request("GET", "/api/v5/account/balance")
    assert len(seen) == 4 and naps == [0.5, 1.0, 2.0]
    seen, naps = [], []
    with pytest.raises(TradeError, match="50011"):                        # an order is sent once; the trader asks what happened
        busy_client([limit], seen, naps).place("BTC-USDT", "buy", Decimal("0.001"), Decimal("50000"), "ioc", "T1c1")
    assert len(seen) == 1 and naps == []
    seen, naps = [], []
    with pytest.raises(TradeError, match="51008"):                        # an ordinary refusal is not retried either
        busy_client([{"code": "51008", "msg": "insufficient", "data": []}], seen, naps)._request("GET", "/api/v5/account/balance")
    assert len(seen) == 1


def test_drill_is_demo_only_and_walks_the_whole_order_path(tmp_path):
    tr, ex, _, _ = make(tmp_path, closes(-1))
    with pytest.raises(TradeError, match="demo trading only"):            # the fake has no demo flag: a real account
        tr.drill()
    assert ex.log == []
    ex.demo, ex.maker = True, "rest"                                      # post-only orders are never hit
    out = tr.drill()
    assert out["status"] == "ok" and all(out[i]["unsold"] == "0E-8" or Decimal(out[i]["unsold"]) == 0 for i in tr.cfg.insts)
    seen = {(x[0], x[1], x[2]) for x in ex.log}
    assert seen == {(i, s, k) for i in tr.cfg.insts for s in ("buy", "sell") for k in ("post_only", "ioc")}
    assert all(ex.bal[c] * ex.px[f"{c}-USDT"] < Decimal("0.01") for c in ("BTC", "ETH"))
    tally = tr.tally()
    assert tally["orders"] == len(ex.log) and tally["filled_in_full"] == 4 and tally["cancelled_unfilled"] == len(ex.log) - 4
    assert tally["filled_in_part"] == 0 and tally["problems"] == {}
    assert tr.run_once() == "done"                                        # the rule still holds nothing…
    assert tr.L.events("warn") == [] and crit(tr) == []                   # …and the drill's fills are not an unexplained flow
    ex.maker = "half"
    assert tr.drill()["status"] == "ok" and tr.tally()["filled_in_part"] > 0


def test_drill_respects_the_order_cap(tmp_path):
    tr, ex, _, _ = make(tmp_path, closes(-1), max_order_usdt=10.0)
    ex.demo = True
    with pytest.raises(TradeError, match="above the per-order cap"):
        tr.drill()
    assert ex.log == []
