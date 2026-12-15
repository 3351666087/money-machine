"""Combination forward trial on the OKX demo account (research/2026-12-15_组合前向试验登记.md): the live rules
against the backtest (ml/multi.py), the exchange client's limits, and the trader against a fake exchange.
No network, no keys."""
from __future__ import annotations

import inspect
import json
import time
from decimal import Decimal

import httpx
import numpy as np
import pandas as pd
import pytest

from moneymachine.combo import rules as R
from moneymachine.combo.exchange import OkxCombo, parse_spec
from moneymachine.combo.rules import COINS, DAY, PERP, SPOT
from moneymachine.combo.trader import ComboConfig, ComboTrader
from moneymachine.ml import multi as M
from moneymachine.ml import trend as T
from moneymachine.realtrade.exchange import OrderState, TradeError, floor_to

D = Decimal
SPOTS, PERPS = tuple(SPOT.values()), tuple(PERP.values())
T0 = 1_800_000_000_000 - 1_800_000_000_000 % DAY            # 2027-01-15 00:00 UTC
E0 = 53268.0


# ── the rules against the backtest ───────────────────────────────────────
def test_cost_constants_are_the_backtests():
    assert (R.SPOT_TAKER, R.PERP_TAKER, R.HALF_SPREAD, R.SLIP) == (M.SPOT_TAKER, M.PERP_TAKER, M.HALF_SPREAD, M.SLIP)
    assert R.CARRY_COST == M.CARRY_COST and R.SLIP == T.SLIP
    assert f"nan={R.BORROW_DEFAULT}" in inspect.getsource(M.s7_borrow_short)
    assert abs(R.CARRY_N - 0.1) < 1e-12 and R.TREND_SHARE + R.CARRY_SHARE == 1.0
    assert (R.DD_STOP, R.MARGIN_ALERT, R.MARGIN_STOP, R.MAX_ORDER_FRAC) == (0.35, 5.0, 2.0, 0.25)


def synthetic_d(n: int = 640, seed: int = 11) -> dict:
    """Backtest inputs shaped like multi.load(): regimes up, flat and down, a basis between spot and perp, funding
    with gaps, borrow rates with gaps (S7's default), volumes that move the half-spread."""
    t0 = int(pd.Timestamp("2023-07-01", tz="UTC").value // 10**6)
    idx = pd.Index(t0 + DAY * np.arange(n), dtype="int64")
    rng = np.random.default_rng(seed)
    drift = np.repeat(rng.choice([-0.006, 0.0, 0.006], size=n // 40 + 1), 40)[:n, None]
    px = pd.DataFrame(np.exp(np.cumsum(drift + rng.normal(0, 0.03, size=(n, 2)), axis=0)) * [40_000, 2_000],
                      index=idx, columns=list(COINS))
    spot = px * (1 + rng.normal(0, 0.0008, size=(n, 2)))
    fund = pd.DataFrame(rng.normal(0.0002, 0.0002, size=(n, 2)), index=idx, columns=list(COINS))
    fund.iloc[::17] = np.nan
    lend = {c: pd.DataFrame({"rate": rng.uniform(0.005, 0.05, n), "lendingRate": rng.uniform(0.01, 0.03, n)}, index=idx)
            for c in ("USDT", *COINS)}
    lend["BTC"].iloc[::23, 0] = np.nan
    adv = pd.DataFrame(rng.uniform(5e6, 5e9, size=(n, 2)), index=idx, columns=list(COINS))
    adv.iloc[:30] = np.nan
    return {"days": idx, "px": px, "spot": spot, "fund": fund, "lend": lend, "adv": adv}


def replay(d: dict) -> dict:
    """Run the live rule functions day by day the way the trader does (trend weight now → targets; carry kept or
    reset; shadow_day for the day's return) and return their S1 / S7 / S2 series next to the backtest's."""
    days = M.window(d["days"])
    bt1, ws1 = M.trend_path(d, start=int(days[0]), end=int(days[-1]) + 1)
    bt7, bt2 = M.s7_borrow_short(d)["net"], M.s2_carry(d)["net"]
    px, spot = d["px"], d["spot"]
    w1 = w7 = pd.Series(0.0, index=list(COINS))
    E2, carry, rows, resets = 1.0, None, [], []
    for t in days:
        t, t1 = int(t), int(t) + DAY
        cur = (w1 + w7).to_dict()
        tr = R.trend_targets(px, t, cur)
        reset = R.carry_due(t, carry["t"] if carry else None)
        qs_before = {c: (carry["qs"][c] if carry else 0.0) for c in COINS}
        if reset:
            size = R.carry_size(E2 / R.CARRY_SHARE, spot.loc[t].to_dict(), px.loc[t].to_dict())
            carry = {"t": t, "N": size["BTC"]["N"], "qs": {c: size[c]["qs"] for c in COINS},
                     "qp": {c: size[c]["qp"] for c in COINS}}
            resets.append(t)
        mkt = {c: {"perp0": px.loc[t, c], "perp1": px.loc[t1, c], "spot0": spot.loc[t, c], "spot1": spot.loc[t1, c],
                   "adv": d["adv"].loc[t, c], "fund": d["fund"].loc[t, c], "borrow": d["lend"][c].loc[t, "rate"]}
               for c in COINS}
        mkt["lend_usdt"] = d["lend"]["USDT"].loc[t, "lendingRate"]
        sh = R.shadow_day({"E": E2 / R.CARRY_SHARE, "current": cur, "new_long": tr["new_long"], "new_short": tr["new_short"],
                           "carry": carry, "carry_reset": reset, "qs_before": qs_before}, mkt)
        s2 = (sh["carry_pnl_usdt"] - sh["carry_cost_usdt"]) / E2
        rows.append({"t": t, "s1": sh["s1"], "s7": sh["s7"], "s2": s2, "long": sum(tr["new_long"].values()),
                     "short": sum(tr["new_short"].values()), "kept": sum(tr["new"][c] == cur[c] != 0 for c in COINS),
                     **{f"w1_{c}": tr["new_long"][c] for c in COINS}})
        # the account's trend weights tomorrow: each side drifts with its own prices and return (as the backtest)
        r_perp, r_spot = px.loc[t1] / px.loc[t] - 1, spot.loc[t1] / spot.loc[t] - 1
        w1 = pd.Series(tr["new_long"]) * (1 + r_perp) / (1 + sh["s1"])
        w7 = pd.Series(tr["new_short"]) * (1 + r_spot) / (1 + sh["s7"])
        E2 += sh["carry_pnl_usdt"] - sh["carry_cost_usdt"]
    live = pd.DataFrame(rows).set_index("t")
    return {"live": live, "bt1": bt1, "ws1": ws1, "bt7": bt7, "bt2": bt2, "resets": resets, "days": days}


def check_replay(out: dict, min_days: int = 200) -> None:
    live, days = out["live"], out["days"]
    assert len(live) >= min_days and len(live) == len(out["bt1"]) == len(out["bt7"]) == len(out["bt2"])
    # S1: the same weights and returns every day; S7 and S2: the same returns every day (same weights, same
    # quantities, same monthly resets — any difference in those would show here)
    for c in COINS:
        assert np.allclose(live[f"w1_{c}"].to_numpy(), out["ws1"][c].to_numpy(), rtol=0, atol=1e-12)
    assert np.allclose(live["s1"].to_numpy(), out["bt1"]["net"].to_numpy(), rtol=0, atol=1e-12)
    assert np.allclose(live["s7"].to_numpy(), out["bt7"].to_numpy(), rtol=0, atol=1e-12)
    assert np.allclose(live["s2"].to_numpy(), out["bt2"].to_numpy(), rtol=0, atol=1e-12)
    first_of_month = [int(t) for t in days if pd.Timestamp(int(t), unit="ms").day == 1]
    assert out["resets"] == sorted({int(days[0]), *first_of_month}) and len(first_of_month) >= 6
    # the rule really did things: long days, short days, band holds
    assert (live["long"] > 0).sum() > 30 and (live["short"] < 0).sum() > 30 and live["kept"].sum() > 20


def test_live_rules_replay_the_backtest_day_by_day(monkeypatch):
    d = synthetic_d()
    monkeypatch.setattr(M, "START", int(d["days"][200]))
    monkeypatch.setattr(M, "END", int(d["days"][620]))
    check_replay(replay(d), min_days=400)


def test_live_rules_replay_the_backtest_on_the_registered_data(monkeypatch):
    """The real inputs of the 2026-12-14 trial (store/ml/multi, not in git): the last 18 months of its window."""
    try:
        d = M.load()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"backtest data not available here: {type(e).__name__}")
    monkeypatch.setattr(M, "START", int(pd.Timestamp("2025-06-01", tz="UTC").value // 10**6))
    check_replay(replay(d), min_days=500)


def test_trend_sides_one_direction_and_bounds():
    idx = pd.Index(T0 + DAY * np.arange(200), dtype="int64")
    down = pd.DataFrame(np.exp(np.cumsum(np.full((200, 2), -0.01), axis=0)) * [50_000, 2_500], index=idx, columns=list(COINS))
    t = int(idx[-1])
    tr = R.trend_targets(down, t, {"BTC": 0.4, "ETH": 0.0})           # held long, rule says short: one order flips it
    assert tr["new_long"] == {"BTC": 0.0, "ETH": 0.0} and tr["new"] == tr["new_short"] == {"BTC": -0.5, "ETH": -0.5}
    kept = R.trend_targets(down, t, {"BTC": -0.6, "ETH": -0.45})        # inside the band: kept as it is
    assert kept["new"] == {"BTC": -0.6, "ETH": -0.45}
    with pytest.raises(ValueError):
        R.trend_targets(down.iloc[:-1], t, {})
    assert R.carry_due(T0, None) and not R.carry_due(T0 + DAY, T0)
    assert R.carry_due(int(pd.Timestamp("2027-02-01", tz="UTC").value // 10**6), T0)
    assert R.carry_due(int(pd.Timestamp("2027-02-02", tz="UTC").value // 10**6), T0)   # the 1st was missed: next decision


# ── contracts ────────────────────────────────────────────────────────────
# OKX's public instrument records (fields that matter), checked against /api/v5/public/instruments on 2026-12-15
OKX_SPECS = {
    "BTC-USDT": {"instId": "BTC-USDT", "state": "live", "lotSz": "0.00000001", "minSz": "0.00001", "tickSz": "0.1"},
    "ETH-USDT": {"instId": "ETH-USDT", "state": "live", "lotSz": "0.000001", "minSz": "0.0001", "tickSz": "0.01"},
    "BTC-USDT-SWAP": {"instId": "BTC-USDT-SWAP", "state": "live", "lotSz": "0.01", "minSz": "0.01", "tickSz": "0.1",
                      "ctVal": "0.01", "ctValCcy": "BTC", "ctType": "linear", "settleCcy": "USDT", "ctMult": "1"},
    "ETH-USDT-SWAP": {"instId": "ETH-USDT-SWAP", "state": "live", "lotSz": "0.01", "minSz": "0.01", "tickSz": "0.01",
                      "ctVal": "0.1", "ctValCcy": "ETH", "ctType": "linear", "settleCcy": "USDT", "ctMult": "1"},
}


def test_contract_sizing_from_okx_terms():
    btc, eth = parse_spec("BTC-USDT-SWAP", OKX_SPECS["BTC-USDT-SWAP"]), parse_spec("ETH-USDT-SWAP", OKX_SPECS["ETH-USDT-SWAP"])
    assert btc["ct"] == D("0.01") and eth["ct"] == D("0.1") and parse_spec("BTC-USDT", OKX_SPECS["BTC-USDT"])["ct"] == 1
    size = R.carry_size(E0, {"BTC": 50_000.0, "ETH": 2_500.0}, {"BTC": 50_010.0, "ETH": 2_501.0})
    assert abs(size["BTC"]["N"] - 5326.8) < 1e-9 and abs(size["BTC"]["qs"] - 5326.8 / 50_000) < 1e-15
    # N / perp price coins, / ctVal contracts, to the nearest 0.01 contract
    assert R.contracts(size["BTC"]["qp"], btc["ct"], btc["lot"]) == D("10.65")      # 0.106515 BTC = 10.6515
    assert R.contracts(size["ETH"]["qp"], eth["ct"], eth["lot"]) == D("21.30")      # 2.129948 ETH = 21.29948
    assert R.contracts(0.053268, btc["ct"], btc["lot"]) == D("5.33") and R.contracts(-0.053268, btc["ct"], btc["lot"]) == D("-5.33")
    assert R.contracts(0.00004, btc["ct"], btc["lot"]) == 0
    for bad in ({"ctType": "inverse"}, {"settleCcy": "BTC"}, {"ctValCcy": "ETH"}, {"state": "suspend"}):
        with pytest.raises(TradeError):
            parse_spec("BTC-USDT-SWAP", {**OKX_SPECS["BTC-USDT-SWAP"], **bad})


# ── exchange client: what it cannot do ───────────────────────────────────
def client(config: dict | None = None, seen: list | None = None, reply=None, demo=True) -> OkxCombo:
    seen = [] if seen is None else seen

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        if req.url.path == "/api/v5/account/config":
            return httpx.Response(200, json={"code": "0", "data": [config or {}]})
        return httpx.Response(200, json=reply or {"code": "0", "data": [{"sCode": "0"}]})
    return OkxCombo("KEYZZ", "SECRETZZ", "PASSZZ", demo=demo, http=httpx.Client(transport=httpx.MockTransport(handler)))


def test_client_refuses_to_exist_outside_demo_trading(monkeypatch):
    seen: list = []
    with pytest.raises(TradeError, match="demo trading only"):
        client(seen=seen, demo=False)
    for k, v in (("MM_REAL_API_KEY", "KEYZZ"), ("MM_REAL_SECRET_KEY", "SECRETZZ"), ("MM_REAL_PASSPHRASE", "PASSZZ")):
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("MM_REAL_DEMO", raising=False)
    with pytest.raises(TradeError, match="demo trading only"):
        OkxCombo(http=httpx.Client(transport=httpx.MockTransport(lambda r: seen.append(r) or httpx.Response(200))))
    monkeypatch.setenv("MM_REAL_DEMO", "0")
    with pytest.raises(TradeError, match="demo trading only"):
        OkxCombo()
    assert seen == []
    monkeypatch.setenv("MM_REAL_DEMO", "1")
    ok = OkxCombo(http=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200))))
    assert ok.demo is True and "KEYZZ" not in repr(ok) and "hidden" in repr(ok)
    ok.demo = False                                     # even if someone flips the flag afterwards
    with pytest.raises(PermissionError):
        ok.ticker("BTC-USDT")


def test_client_allow_lists_and_order_bodies():
    seen: list = []
    c = client(seen=seen)
    for method, path in (("POST", "/api/v5/asset/withdrawal"), ("POST", "/api/v5/asset/transfer"),
                         ("POST", "/api/v5/account/set-leverage"), ("POST", "/api/v5/account/set-position-mode"),
                         ("POST", "/api/v5/account/spot-manual-borrow-repay"), ("POST", "/api/v5/account/set-account-level"),
                         ("GET", "/api/v5/account/bills"), ("GET", "/api/v5/asset/balances"),
                         ("POST", "/api/v5/trade/batch-orders"), ("DELETE", "/api/v5/trade/order")):
        with pytest.raises(PermissionError):
            c._request(method, path)
    for inst in ("SOL-USDT", "BTC-USD-SWAP", "BTC-USDT-250328", "SOL-USDT-SWAP", "BTC-USDC"):
        with pytest.raises(PermissionError):
            c.place(inst, "sell", D("1"), D("10"), "ioc", "a1")
        with pytest.raises(PermissionError):
            c.instrument(inst)
    with pytest.raises(PermissionError):
        c.place("BTC-USDT-SWAP", "sell", D("1"), D("10"), "market", "a1")
    with pytest.raises(PermissionError):
        c.place("BTC-USDT-SWAP", "short", D("1"), D("10"), "ioc", "a1")
    with pytest.raises(ValueError):
        c.place("BTC-USDT", "buy", D("0"), D("10"), "ioc", "a1")
    assert seen == []                                   # none of the above reached the network
    c.place("BTC-USDT", "sell", D("0.13420576"), D("43941.2"), "post_only", "CMB1")
    assert json.loads(seen[-1].content) == {"instId": "BTC-USDT", "tdMode": "cross", "side": "sell", "ordType": "post_only",
                                            "sz": "0.13420576", "px": "43941.2", "clOrdId": "CMB1", "ccy": "USDT"}
    c.place("ETH-USDT-SWAP", "sell", D("39.30"), D("1356.21"), "ioc", "CMB2")
    assert json.loads(seen[-1].content) == {"instId": "ETH-USDT-SWAP", "tdMode": "cross", "side": "sell", "ordType": "ioc",
                                            "sz": "39.3", "px": "1356.21", "clOrdId": "CMB2"}
    c.set_auto_loan(True)
    assert seen[-1].url.path == "/api/v5/account/set-auto-loan" and json.loads(seen[-1].content) == {"autoLoan": True}
    assert client(seen=seen, reply={"code": "0", "data": []}).pending() == []
    assert seen[-1].method == "GET" and seen[-1].url.path == "/api/v5/trade/orders-pending" and not seen[-1].url.query
    assert all(r.headers["x-simulated-trading"] == "1" for r in seen)
    assert all("SECRETZZ" not in str(r.headers) for r in seen)


def test_client_checks_the_account_mode():
    good = {"perm": "read_only,trade", "acctLv": "3", "posMode": "net_mode", "autoLoan": True}
    assert client(good).check()["auto_loan"] is True
    for bad, word in (({"acctLv": "2"}, "multi-currency"), ({"acctLv": "1"}, "multi-currency"),
                      ({"posMode": "long_short_mode"}, "net"), ({"autoLoan": False}, "auto-borrow"),
                      ({"perm": "read_only"}, "cannot trade")):
        with pytest.raises(TradeError, match=word):
            client({**good, **bad}).check()
    assert client({**good, "autoLoan": False}).check(require_auto_loan=False)["auto_loan"] is False   # setup-demo
    assert "withdraw" in client({**good, "perm": "read_only,withdraw,trade"}).check()["warnings"][0]


def test_client_reads_signed_balances_margin_ratio_and_positions():
    bal = {"code": "0", "data": [{"mgnRatio": "", "totalEq": "53300.1", "adjEq": "52000", "imr": "0", "mmr": "0", "details": [
        {"ccy": "USDT", "cashBal": "64000.5", "eq": "64010.5", "availBal": "60000", "liab": "0"},
        {"ccy": "BTC", "cashBal": "-0.2", "eq": "-0.2", "availBal": "0", "liab": "0.2", "interest": "0.00001"}]}]}
    a = client(reply=bal).account()
    assert a["mgn_ratio"] is None and a["bal"]["BTC"]["eq"] == D("-0.2") and a["bal"]["USDT"]["eq"] == D("64010.5")
    assert a["bal"]["ETH"]["eq"] == 0 and a["bal"]["BTC"]["liab"] == D("0.2")
    bal["data"][0]["mgnRatio"] = "4.25"
    assert client(reply=bal).account()["mgn_ratio"] == 4.25
    pos = {"code": "0", "data": [
        {"instId": "BTC-USDT-SWAP", "pos": "-10.65", "mgnMode": "cross", "posSide": "net", "markPx": "50000", "upl": "-3", "avgPx": "49990"},
        {"instId": "SOL-USDT-SWAP", "pos": "2", "mgnMode": "cross", "posSide": "net", "markPx": "100", "upl": "0", "avgPx": "100"}]}
    p = client(reply=pos).positions()
    assert p["perp"]["BTC-USDT-SWAP"]["pos"] == D("-10.65") and p["perp"]["ETH-USDT-SWAP"]["pos"] == 0
    assert p["foreign"] == ["SOL-USDT-SWAP"]
    pos["data"][0]["mgnMode"] = "isolated"
    with pytest.raises(TradeError, match="isolated"):
        client(reply=pos).positions()


# ── fakes for the trader ─────────────────────────────────────────────────
class Clock:
    def __init__(self, t: int):
        self.t = t

    def now(self) -> int:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += int(s * 1000)


class FakeCombo:
    """Multi-currency margin demo account: signed spot balances (auto-borrow), perps in contracts (net mode)."""

    demo = True

    def __init__(self, usdt=E0, fee="0.001", spread_bp=2):
        self.cash = {"USDT": D(str(usdt)), "BTC": D(0), "ETH": D(0)}
        self.pos, self.avg = {i: D(0) for i in PERPS}, {i: D(0) for i in PERPS}
        self.px = {"BTC-USDT": D("50000"), "ETH-USDT": D("2500"), "BTC-USDT-SWAP": D("50000"), "ETH-USDT-SWAP": D("2500")}
        self.fee, self.spread = D(fee), D(spread_bp) / 10_000
        self.maker = "fill"                    # fill | rest | half
        self.orders: dict[str, dict] = {}
        self.log: list[tuple] = []
        self.mgn_ratio = None
        self.after_accept = None
        self.foreign_orders: list = []
        self.foreign_pos: list = []
        self.auto_loan = True

    def set_px(self, btc, eth) -> None:
        for c, p in (("BTC", btc), ("ETH", eth)):
            self.px[SPOT[c]] = self.px[PERP[c]] = D(repr(float(p)))

    def check(self, require_auto_loan=True) -> dict:
        if require_auto_loan and not self.auto_loan:
            raise TradeError("account auto-borrow is off")
        return {"warnings": []}

    def ct(self, i):
        return parse_spec(i, OKX_SPECS[i])["ct"]

    def upl(self, i) -> D:
        return self.pos[i] * self.ct(i) * (self.px[i] - self.avg[i])

    def equity(self) -> float:
        return float(self.cash["USDT"] + sum(self.upl(i) for i in PERPS) + sum(self.cash[c] * self.px[SPOT[c]] for c in COINS))

    def account(self) -> dict:
        upl = sum(self.upl(i) for i in PERPS)
        bal = {c: {"cash": v, "eq": v + (upl if c == "USDT" else 0), "avail": v, "liab": max(-v, D(0)), "interest": D(0)}
               for c, v in self.cash.items()}
        return {"bal": bal, "mgn_ratio": self.mgn_ratio, "total_eq": self.equity(), "adj_eq": self.equity(), "imr": 0.0, "mmr": 0.0}

    def balances(self) -> dict:
        return {c: {"total": v, "avail": v} for c, v in self.cash.items()}

    def positions(self) -> dict:
        return {"perp": {i: {"pos": self.pos[i], "mark": self.px[i] if self.pos[i] else D(0), "upl": self.upl(i),
                             "avg": self.avg[i]} for i in PERPS}, "foreign": list(self.foreign_pos)}

    def instrument(self, inst) -> dict:
        return parse_spec(inst, OKX_SPECS[inst])

    def ticker(self, inst) -> dict:
        half = self.px[inst] * self.spread / 2
        return {"bid": self.px[inst] - half, "ask": self.px[inst] + half}

    def _fill(self, o: dict, qty: D, px: D) -> None:
        inst = o["inst"]
        if inst in SPOTS:
            base = inst.split("-")[0]
            if o["side"] == "buy":
                self.cash["USDT"] -= qty * px
                self.cash[base] += qty * (1 - self.fee)
                o["fee"], o["fee_ccy"] = o["fee"] - qty * self.fee, base
            else:
                self.cash[base] -= qty
                self.cash["USDT"] += qty * px * (1 - self.fee)
                o["fee"], o["fee_ccy"] = o["fee"] - qty * px * self.fee, "USDT"
        else:
            q, old, ct = (qty if o["side"] == "buy" else -qty), self.pos[inst], self.ct(inst)
            if old == 0 or (old > 0) == (q > 0):
                self.avg[inst] = (old * self.avg[inst] + q * px) / (old + q)
            else:
                closed = min(abs(q), abs(old))
                self.cash["USDT"] += closed * ct * (px - self.avg[inst]) * (1 if old > 0 else -1)
                if abs(q) > abs(old):
                    self.avg[inst] = px
            self.pos[inst] = old + q
            if self.pos[inst] == 0:
                self.avg[inst] = D(0)
            fee = qty * ct * px * self.fee
            self.cash["USDT"] -= fee
            o["fee"], o["fee_ccy"] = o["fee"] - fee, "USDT"
        o["notional"] += qty * px
        o["fill"] += qty

    def place(self, inst, side, sz, px, kind, cl_id) -> None:
        assert inst in SPOTS + PERPS and kind in ("post_only", "ioc")
        if cl_id in self.orders:
            return
        sz, px = D(sz), D(px)
        q = self.ticker(inst)
        o = {"inst": inst, "side": side, "sz": sz, "px": px, "kind": kind, "state": "live", "fill": D(0),
             "notional": D(0), "fee": D(0), "fee_ccy": ""}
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
                lot = parse_spec(inst, OKX_SPECS[inst])["lot"]
                self._fill(o, floor_to(sz / 2, lot), px)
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
        avg = o["notional"] / o["fill"] if o["fill"] else D(0)
        return OrderState(cl_id, o["state"], o["fill"], avg, o["fee"], o["fee_ccy"])

    def cancel(self, inst, cl_id) -> None:
        o = self.orders.get(cl_id)
        if o and o["state"] in ("live", "partially_filled"):
            o["state"] = "canceled"

    def pending(self) -> list:
        return [(o["inst"], c) for c, o in self.orders.items() if o["state"] in ("live", "partially_filled")] + self.foreign_orders


class FakeMarket:
    def __init__(self, perp: pd.DataFrame, spot: pd.DataFrame | None = None, *, fund=0.0, borrow=0.01, lend=0.02,
                 complete=True):
        self.perp, self.spot = perp, (perp if spot is None else spot)
        self.fund, self.borrow, self.lend, self.complete = fund, borrow, lend, complete

    def daily(self, t: int) -> dict | None:
        if t not in self.perp.index or t not in self.spot.index:
            return None
        p = self.perp.loc[:t]
        return {"perp": p, "spot": self.spot.loc[:t], "adv": p * 0 + 1e10}

    def funding(self, t0, t1) -> dict:
        return {c: {"sum": self.fund, "n": 3, "complete": self.complete} for c in COINS}

    def lending(self, t0, t1) -> dict:
        return {"USDT": {"rate": 0.03, "lendingRate": self.lend, "hours": 24},
                **{c: {"rate": self.borrow, "lendingRate": 0.001, "hours": 24} for c in COINS}}

    def lending_latest(self) -> float:
        return self.lend


def closes(direction: float, days: int = 200, end: int = T0, start_px=(50_000, 2_500)) -> pd.DataFrame:
    """Daily closes (columns = coins) ending at ``end``: a steady trend with a little noise, ending at ``start_px``."""
    rng = np.random.default_rng(1)
    idx = pd.Index([end - (days - 1 - k) * DAY for k in range(days)], dtype="int64")
    steps = direction * 0.01 + rng.normal(0, 0.004, size=(days, 2))
    path = np.exp(np.cumsum(steps, axis=0))
    return pd.DataFrame(path / path[-1] * list(start_px), index=idx, columns=list(COINS))


def make(tmp_path, px: pd.DataFrame, *, usdt=E0, at=T0 + 60_000, **cfg):
    cfg = ComboConfig(**({"root": tmp_path / "combo", "maker_wait_s": 120.0, "reprice_s": 30.0} | cfg))
    ex, clock = FakeCombo(usdt), Clock(at)
    mk = FakeMarket(px)
    tr = ComboTrader(cfg, ex, mk, now=clock.now, sleep=clock.sleep)
    return tr, ex, clock, mk


def crit(tr) -> list[str]:
    return [e["kind"] for e in tr.L.events("crit")]


def plan_of(tr, t=T0) -> dict:
    return json.loads(tr.L.decision(t)["new"])


def notional(ex: FakeCombo, inst: str, sz: D) -> float:
    return float(sz * (ex.ct(inst) if inst in PERPS else 1) * ex.px[inst])


def assert_on_target(tr, ex, p, tol_usdt=30.0):
    for c in COINS:
        assert abs(float(ex.cash[c]) - p["spot_qty"][SPOT[c]]) * float(ex.px[SPOT[c]]) < tol_usdt
        assert abs(ex.pos[PERP[c]] - D(p["perp_ct"][PERP[c]])) < D("0.01")


# ── the trader ───────────────────────────────────────────────────────────
def test_uptrend_day_one_holds_trend_plus_carry(tmp_path):
    tr, ex, _, _ = make(tmp_path, closes(+1))
    assert tr.run_once() == "done"
    p = plan_of(tr)
    assert p["new"] == {"BTC": 0.5, "ETH": 0.5} and p["carry_reset"] is True
    assert p["perp_ct"] == {"BTC-USDT-SWAP": "-10.65", "ETH-USDT-SWAP": "-21.31"}       # N = 5326.80 USDT per coin
    for c in COINS:                                       # spot: 0.7 × E × 0.5 + N = 0.45 × E per coin
        assert abs(p["spot_qty"][SPOT[c]] * float(ex.px[SPOT[c]]) - 0.45 * E0) < 1e-6
    assert_on_target(tr, ex, p)
    assert {x[2] for x in ex.log} == {"post_only"} and crit(tr) == []
    assert all(notional(ex, i, sz) <= 0.25 * E0 for i, _, _, sz, _ in ex.log)          # 0.45 × E went out in pieces
    n = len(ex.log)
    assert tr.run_once() == "idle" and len(ex.log) == n                                # the same day again: nothing
    assert tr.L.get("carry")["t"] == T0


def test_trend_short_and_carry_long_on_the_same_coin_net_to_one_sell(tmp_path):
    tr, ex, _, _ = make(tmp_path, closes(-1))
    assert tr.run_once() == "done"
    p = plan_of(tr)
    assert p["new"] == {"BTC": -0.5, "ETH": -0.5}
    for c in COINS:                                        # −0.7 × E × 0.5 + 0.1 × E = −0.25 × E: borrowed
        want = (-0.35 + 0.1) * E0 / float(ex.px[SPOT[c]])
        assert abs(p["spot_qty"][SPOT[c]] - want) < 1e-12
        assert abs(float(ex.cash[c]) - want) * float(ex.px[SPOT[c]]) < 20 and ex.cash[c] < 0
    assert all(side == "sell" for _, side, _, _, _ in ex.log)                         # no buy anywhere: netted
    for c in COINS:
        sold = sum(sz for i, _, _, sz, _ in ex.log if i == SPOT[c])
        assert abs(float(sold) - 0.25 * E0 / float(ex.px[SPOT[c]])) < 1e-6
    assert ex.pos["BTC-USDT-SWAP"] == D("-10.65") and ex.pos["ETH-USDT-SWAP"] == D("-21.31")
    assert all(notional(ex, i, sz) <= 0.25 * E0 for i, _, _, sz, _ in ex.log) and crit(tr) == []


def test_every_order_stays_under_a_quarter_of_equity_on_a_trend_flip(tmp_path):
    tr, ex, clock, mk = make(tmp_path, closes(+1))
    assert tr.run_once() == "done"
    mk.perp = mk.spot = closes(-1, end=T0 + DAY)                                       # the trend turns overnight
    clock.t = T0 + DAY + 60_000
    n = len(ex.log)
    assert tr.run_once() == "done"
    flip = ex.log[n:]
    E = ex.equity()
    sells = [x for x in flip if x[0] in SPOTS]
    assert sells and all(side == "sell" for _, side, *_ in sells)
    assert sum(notional(ex, i, sz) for i, _, _, sz, _ in sells) > 1.3 * E                # 0.45 → −0.25 × E per coin
    assert all(notional(ex, i, sz) <= 0.25 * E * 1.001 for i, _, _, sz, _ in flip)
    assert_on_target(tr, ex, plan_of(tr, T0 + DAY))
    assert [x for x in flip if x[0] in PERPS] == []                                     # the carry leg keeps its size


def test_carry_resets_on_the_first_of_the_month_only(tmp_path):
    t_jan30 = int(pd.Timestamp("2027-01-30", tz="UTC").value // 10**6)
    px = closes(+1, days=210, end=t_jan30 + 3 * DAY)
    tr, ex, clock, mk = make(tmp_path, px, at=t_jan30 + 60_000)
    seen = {}
    for k in range(4):                                     # 01-30, 01-31, 02-01, 02-02
        t = t_jan30 + k * DAY
        clock.t = t + 60_000
        if k == 2:
            ex.cash["USDT"] += D("10000")                  # equity is different on the 1st: N follows it
        assert tr.run_once() == "done"
        seen[pd.Timestamp(t, unit="ms").strftime("%m-%d")] = plan_of(tr, t)
    assert [d for d, p in seen.items() if p["carry_reset"]] == ["01-30", "02-01"]
    assert seen["01-31"]["carry"] == seen["01-30"]["carry"] and seen["02-02"]["carry"] == seen["02-01"]["carry"]
    assert seen["02-01"]["carry"]["N"] > seen["01-30"]["carry"]["N"] + 900
    assert ex.pos["BTC-USDT-SWAP"] == D(seen["02-01"]["perp_ct"]["BTC-USDT-SWAP"]) != D(seen["01-30"]["perp_ct"]["BTC-USDT-SWAP"])
    assert [e["kind"] for e in tr.L.events("warn")].count("external_flow") == 1       # the 10,000 USDT, not traded on


def test_drawdown_stop_closes_everything_and_halts(tmp_path):
    tr, ex, clock, _ = make(tmp_path, closes(+1))
    assert tr.run_once() == "done"
    ex.set_px(50_000 * 0.4, 2_500 * 0.4)                  # −60%: spot 0.9 × E long, perps 0.2 × E short → −42%
    clock.sleep(600)
    n = len(ex.log)
    assert tr.run_once() == "halted"
    assert "drawdown_stop" in crit(tr) and tr.L.get("halted") is True and "external_flow" not in [e["kind"] for e in tr.L.events()]
    assert all(abs(ex.cash[c]) * ex.px[SPOT[c]] < 1 for c in COINS) and all(ex.pos[i] == 0 for i in PERPS)
    closing = ex.log[n:]
    assert {(i, s) for i, s, *_ in closing} == {(SPOT["BTC"], "sell"), (SPOT["ETH"], "sell"), (PERP["BTC"], "buy"), (PERP["ETH"], "buy")}
    assert all(k == "ioc" for _, _, k, *_ in closing)                                  # no waiting while closing
    assert all(notional(ex, i, sz) <= 0.25 * ex.equity() * 1.001 for i, _, _, sz, _ in closing)
    n = len(ex.log)
    clock.sleep(600)
    assert tr.run_once() == "stopped" and len(ex.log) == n


def test_margin_ratio_alerts_below_500_and_closes_everything_below_200(tmp_path):
    tr, ex, clock, _ = make(tmp_path, closes(-1))
    assert tr.run_once() == "done"
    ex.mgn_ratio = 4.0
    clock.sleep(300)
    n = len(ex.log)
    assert tr.run_once() == "idle" and crit(tr).count("margin_low") == 1 and len(ex.log) == n
    clock.sleep(300)
    assert tr.run_once() == "idle" and crit(tr).count("margin_low") == 1                # not every five minutes
    ex.mgn_ratio = 1.8
    clock.sleep(300)
    assert tr.run_once() == "halted" and "margin_stop" in crit(tr) and tr.L.get("halted") is True
    assert all(ex.cash[c] >= 0 for c in COINS)                                         # borrowed coin bought back in full…
    assert all(ex.cash[c] * ex.px[SPOT[c]] < tr.cfg.dust_usdt for c in COINS)          # …with only the fee buffer left over
    assert all(ex.pos[i] == 0 for i in PERPS) and "flatten_incomplete" not in crit(tr)
    clock.sleep(300)
    assert tr.run_once() == "stopped" and "margin_stop_blocked" in crit(tr)            # still low, halted: says so


def test_an_order_placed_but_not_settled_is_finished_after_a_restart(tmp_path):
    tr, ex, clock, mk = make(tmp_path, closes(+1))
    assert tr.run_once() == "done"
    mk.perp = mk.spot = closes(-1, end=T0 + DAY)
    clock.t = T0 + DAY + 60_000
    ex.maker = "half"                                       # the first order is half filled and still open…

    def killed(n):
        raise RuntimeError("process killed")
    ex.after_accept = killed                                # …when the process dies right after OKX accepted it
    with pytest.raises(RuntimeError):
        tr.run_once()
    stored = plan_of(tr, T0 + DAY)
    assert tr.L.decision(T0 + DAY)["status"] == "executing" and "run_failed" in crit(tr)
    (cid, o), = [(c, o) for c, o in ex.orders.items() if o["state"] == "partially_filled"]
    assert tr.L.orders("cl_id=?", (cid,))[0]["state"] == "sending"
    ex.after_accept, ex.maker = None, "fill"
    mk.perp = mk.spot = closes(+1, end=T0 + DAY)            # a fresh decision would now say "long"
    clock.sleep(300)
    again = ComboTrader(tr.cfg, ex, mk, now=clock.now, sleep=clock.sleep)
    assert again.run_once() == "done"
    row = again.L.orders("cl_id=?", (cid,))[0]
    assert row["state"] == "canceled" and D(row["fill_sz"]) == o["fill"] > 0         # recorded, not sent again
    assert "order_recovered" in [e["kind"] for e in again.L.events("warn")]
    assert len(ex.orders) == len(again.L.orders())                                     # every order once, all in the ledger
    assert plan_of(again, T0 + DAY) == stored and len(again.L.db.execute("SELECT * FROM decisions").fetchall()) == 2
    assert_on_target(again, ex, stored)                                               # the stored targets, not new ones
    assert "external_flow" not in [e["kind"] for e in again.L.events("warn")]


def test_stop_file_and_halt_block_orders_until_resume(tmp_path):
    tr, ex, _, _ = make(tmp_path, closes(+1))
    tr.stop_file.write_text("x")
    assert tr.run_once() == "stopped" and ex.log == []
    tr.stop_file.unlink()
    tr.L.set("halted", True)
    again = ComboTrader(tr.cfg, ex, tr.market, now=tr.now, sleep=tr.sleep)
    assert again.run_once() == "stopped" and ex.log == []
    again.resume()
    assert again.run_once() == "done" and ex.log


def test_manual_flatten_closes_borrowed_coin_and_perps(tmp_path):
    tr, ex, _, _ = make(tmp_path, closes(-1))
    assert tr.run_once() == "done" and ex.cash["BTC"] < 0
    assert tr.flatten() == "flat"
    assert all(ex.cash[c] >= 0 and ex.cash[c] * ex.px[SPOT[c]] < tr.cfg.dust_usdt for c in COINS)
    assert all(ex.pos[i] == 0 for i in PERPS)
    assert tr.L.get("halted") is True and "manual_flatten" in crit(tr) and "flatten_incomplete" not in crit(tr)


# ── resting orders (maker_hold_h, amendment of 2026-12-15) ───────────────
HOLD = {"maker_hold_h": 4.0}


def trade_through(ex: FakeCombo, frac: float = 1.0) -> int:
    """The market trades through our resting post-only orders: ``frac`` of what each still needs fills at its price."""
    n = 0
    for o in ex.orders.values():
        if o["kind"] == "post_only" and o["state"] in ("live", "partially_filled"):
            q = floor_to((o["sz"] - o["fill"]) * D(str(frac)), parse_spec(o["inst"], OKX_SPECS[o["inst"]])["lot"])
            if q > 0:
                ex._fill(o, q, o["px"])
                n += 1
            o["state"] = "filled" if o["fill"] >= o["sz"] else "partially_filled"
    return n


def ours_open(ex: FakeCombo) -> list:
    return [c for i, c in ex.pending() if c.startswith("CMB")]


def test_resting_orders_wait_on_the_book_then_what_is_left_goes_out_as_ioc(tmp_path):
    tr, ex, clock, _ = make(tmp_path, closes(+1), **HOLD)
    ex.maker = "rest"
    assert tr.run_once() == "working"
    p, n = plan_of(tr), len(ex.log)
    assert tr.L.decision(T0)["status"] == "executing" and n == len(ours_open(ex)) >= 6       # 4 legs, spot in pieces
    assert {x[2] for x in ex.log} == {"post_only"} and set(tr.L.get("resting")) == set(ours_open(ex))
    assert all(r["until"] == T0 + 60_000 + 4 * 3_600_000 for r in tr.L.get("resting").values())
    assert all(notional(ex, i, sz) <= 0.25 * E0 for i, _, _, sz, _ in ex.log)
    for k in range(3):                                     # the market comes to us in steps; the price runs away
        assert trade_through(ex, 0.5) == n
        ex.set_px(50_000 * (1.05 + 0.02 * k), 2_500 * (1.05 + 0.02 * k))
        clock.sleep(300)
        assert tr.run_once() == "working" and len(ex.log) == n                         # nothing new is sent
    warns = [e["kind"] for e in tr.L.events("warn")]
    assert "external_flow" not in warns and "order_recovered" not in warns and "order_cancelled" not in warns
    assert all(D(o["fill_sz"]) == ex.orders[o["cl_id"]]["fill"] for o in tr.L.orders())    # fills on record as they come
    clock.t = T0 + 60_000 + 4 * 3_600_000                  # the hold is over: cancel, the rest goes out as IOC
    assert tr.run_once() == "done" and tr.L.decision(T0)["status"] == "done"
    assert ours_open(ex) == [] and tr.L.get("resting") == {}
    ioc = [x for x in ex.log[n:]]
    assert ioc and {x[2] for x in ioc} == {"ioc"}
    assert len([e for e in tr.L.events() if e["kind"] == "rest_ended"]) == n
    assert_on_target(tr, ex, p) and crit(tr) == []
    assert "external_flow" not in [e["kind"] for e in tr.L.events("warn")]
    assert tr.run_once() == "idle"


def test_resting_orders_all_filled_finish_the_day_without_ioc(tmp_path):
    tr, ex, clock, _ = make(tmp_path, closes(-1), **HOLD)
    ex.maker = "rest"
    assert tr.run_once() == "working"
    n = len(ex.log)
    trade_through(ex, 1.0)
    clock.sleep(300)
    assert tr.run_once() == "done" and len(ex.log) == n and crit(tr) == []
    assert_on_target(tr, ex, plan_of(tr))


def test_a_restart_never_quotes_twice(tmp_path):
    tr, ex, clock, mk = make(tmp_path, closes(+1), **HOLD)
    ex.maker = "rest"
    assert tr.run_once() == "working"
    n = len(ex.log)
    clock.sleep(300)
    again = ComboTrader(tr.cfg, ex, mk, now=clock.now, sleep=clock.sleep)
    assert again.run_once() == "working" and len(ex.log) == n and len(ours_open(ex)) == n
    assert "order_recovered" not in [e["kind"] for e in again.L.events("warn")]


def test_a_crash_while_quoting_leaves_the_missing_legs_to_the_ioc_step(tmp_path):
    tr, ex, clock, mk = make(tmp_path, closes(+1), **HOLD)
    ex.maker = "rest"

    def killed(k):
        if k == 3:
            raise RuntimeError("process killed")
    ex.after_accept = killed                                # dies right after the third quote was accepted
    with pytest.raises(RuntimeError):
        tr.run_once()
    ex.after_accept = None
    clock.sleep(300)
    again = ComboTrader(tr.cfg, ex, mk, now=clock.now, sleep=clock.sleep)
    assert again.run_once() == "working" and len(ex.log) == 3                          # no second round of quotes
    assert len(again.L.get("resting")) == 2                                            # the third was never recorded…
    assert "order_recovered" in [e["kind"] for e in again.L.events("warn")]            # …so it was cancelled as such
    trade_through(ex, 1.0)
    clock.sleep(300)
    assert again.run_once() == "done" and {x[2] for x in ex.log[3:]} == {"ioc"}
    assert_on_target(again, ex, plan_of(again))


def test_stop_cancels_resting_orders_and_resume_finishes_the_day(tmp_path):
    tr, ex, clock, _ = make(tmp_path, closes(+1), **HOLD)
    ex.maker = "rest"
    assert tr.run_once() == "working"
    n = len(ex.log)
    tr.stop_file.write_text("x")
    clock.sleep(300)
    assert tr.run_once() == "stopped" and ours_open(ex) == [] and len(ex.log) == n and tr.L.get("resting") == {}
    tr.stop_file.unlink()
    tr.resume()
    clock.sleep(300)
    assert tr.run_once() == "done" and {x[2] for x in ex.log[n:]} == {"ioc"}
    assert_on_target(tr, ex, plan_of(tr))


def test_margin_stop_while_orders_rest_cancels_them_and_closes_everything(tmp_path):
    tr, ex, clock, _ = make(tmp_path, closes(-1), **HOLD)
    ex.maker = "rest"
    assert tr.run_once() == "working"
    trade_through(ex, 0.5)
    ex.mgn_ratio = 1.8
    clock.sleep(300)
    assert tr.run_once() == "halted" and ours_open(ex) == []
    assert all(ex.pos[i] == 0 for i in PERPS) and all(ex.cash[c] >= 0 for c in COINS)
    assert all(ex.cash[c] * ex.px[SPOT[c]] < tr.cfg.dust_usdt for c in COINS)
    clock.sleep(300)
    assert tr.run_once() == "stopped" and tr.L.get("resting") == {}


def test_a_late_start_uses_the_short_maker_path_and_hold_is_bounded(tmp_path):
    px = closes(+1)
    tr, ex, clock, mk = make(tmp_path, px, at=T0 + int(5.4 * 3_600_000), **HOLD)
    assert tr.run_once() == "done" and tr.L.get("resting", {}) == {}                    # 6 min of hold left: not worth it
    tr2, ex2, _, _ = make(tmp_path / "b", px, at=T0 + 3 * 3_600_000, **HOLD)
    ex2.maker = "rest"
    assert tr2.run_once() == "working"
    assert all(r["until"] == T0 + int(5.5 * 3_600_000) for r in tr2.L.get("resting").values())   # not past 05:30
    p = tmp_path / "c.toml"
    p.write_text('maker_hold_h = 5.5\n')
    with pytest.raises(ValueError):
        ComboConfig.load(p)
    p.write_text('maker_hold_h = 4\n')
    assert ComboConfig.load(p).maker_hold_h == 4.0


def test_late_data_waits_then_the_day_is_missed(tmp_path):
    px = closes(+1)
    tr, ex, clock, mk = make(tmp_path, px)
    mk.perp = mk.spot = px.iloc[:-1]
    assert tr.run_once() == "waiting" and ex.log == []
    clock.t = T0 + 7 * 3_600_000
    assert tr.run_once() == "missed" and ex.log == [] and "decision_missed" in crit(tr)
    mk.perp = mk.spot = px
    assert tr.run_once() == "idle" and ex.log == []


def test_transfers_and_foreign_things_are_reported_not_traded(tmp_path):
    tr, ex, clock, _ = make(tmp_path, closes(+1))
    assert tr.run_once() == "done"
    nav, n = tr.nav, len(ex.log)
    ex.cash["USDT"] -= D("3000")                            # withdrawn
    ex.foreign_orders = [("SOL-USDT", "manual1")]
    ex.foreign_pos = ["SOL-USDT-SWAP"]
    clock.sleep(600)
    assert tr.run_once() == "idle" and tr.run_once() == "idle"
    warns = [e["kind"] for e in tr.L.events("warn")]
    assert warns.count("external_flow") == 1 and warns.count("foreign_order") == 1 and warns.count("foreign_position") == 1
    assert abs(tr.nav / nav - 1) < 1e-3 and len(ex.log) == n


def test_shadow_backtest_matches_the_account_when_execution_is_free(tmp_path):
    """No fees, no spread, no funding: the account's daily return must equal the backtest's return before costs, and
    the gap must be exactly the backtest's cost assumptions. Covers trend changes, band holds and carry resets."""
    rng = np.random.default_rng(5)
    n, start = 260, 150
    t_first = int(pd.Timestamp("2026-06-01", tz="UTC").value // 10**6)
    idx = pd.Index([t_first + k * DAY for k in range(n)], dtype="int64")
    drift = np.repeat(rng.choice([-0.006, 0.006], size=n // 25 + 1), 25)[:n, None]
    px = pd.DataFrame(np.exp(np.cumsum(drift + rng.normal(0, 0.025, size=(n, 2)), axis=0)) * [50_000, 2_500],
                      index=idx, columns=list(COINS))
    tr, ex, clock, mk = make(tmp_path, px.iloc[:start + 1], usdt=100_000.0, at=int(idx[start]) + 1000,
                             maker_wait_s=0.0, dust_usdt=0.01)
    ex.fee, ex.spread = D(0), D(0)
    mk.perp = mk.spot = px
    mk.borrow, mk.fund = 0.0, 0.0
    expect_cur = None
    for k in range(start, n - 1):
        t = int(idx[k])
        ex.set_px(px.iloc[k, 0], px.iloc[k, 1])
        clock.t = t + 1000
        E = ex.equity()
        if expect_cur is not None:                         # the trend weight the trader must see: its own leg / (0.7 E)
            expect_cur = {c: (float(ex.cash[c]) - qs[c]) * float(ex.px[SPOT[c]]) / (0.7 * E) for c in COINS}
        assert tr.run_once() == "done"
        p = plan_of(tr, t)
        if expect_cur is not None:
            assert all(abs(p["current"][c] - expect_cur[c]) < 1e-9 for c in COINS)
        qs, expect_cur = {c: p["carry"]["qs"][c] for c in COINS}, {}
    rows = [dict(r) for r in tr.L.shadow_rows()]
    assert len(rows) == n - 2 - start and all(r["status"] == "complete" for r in rows)
    sh = [json.loads(r["data"])["shadow"] for r in rows]
    actual = np.array([r["actual"] for r in rows])
    assert np.allclose(actual, [s["ret_before_costs"] for s in sh], rtol=0, atol=2e-6)
    assert np.allclose([r["gap"] for r in rows], [s["ret_before_costs"] - s["ret"] for s in sh], rtol=0, atol=2e-6)
    plans = [plan_of(tr, int(idx[k])) for k in range(start, n - 1)]
    assert sum(p["carry_reset"] for p in plans) >= 4                                   # launch + three 1sts
    assert any(p["new"]["BTC"] > 0 for p in plans) and any(p["new"]["BTC"] < 0 for p in plans)
    assert all(max(json.loads(r["data"])["position_gap"].values()) < 1e-6 for r in rows)
    assert sum(r["lending_usdt"] for r in rows) > 0 and crit(tr) == []


def test_shadow_row_waits_for_the_days_funding_then_writes_what_it_has(tmp_path):
    px = closes(+1, days=201, end=T0 + DAY)
    tr, ex, clock, mk = make(tmp_path, px.iloc[:-1])
    assert tr.run_once() == "done"
    mk.perp = mk.spot = px
    mk.complete = False                                    # the 00:00 funding settlement is not published yet
    clock.t = T0 + DAY + 60_000
    assert tr.run_once() == "done" and tr.L.shadow_rows() == []
    clock.t = T0 + DAY + 31 * 3_600_000                    # past shadow_wait_h: written, marked incomplete
    tr.run_once()
    (row,) = tr.L.shadow_rows()
    assert row["t"] == T0 and row["status"] == "incomplete" and row["shadow"] is not None


# ── monitoring ───────────────────────────────────────────────────────────
def today() -> int:
    return int(time.time() * 1000) // DAY * DAY


def test_watch_and_monitor_report_the_combo_under_its_own_name(tmp_path):
    from moneymachine.combo import watch
    from moneymachine.ledger import Ledger as PaperLedger
    from moneymachine.monitor import daily_summary, run_once

    root, start = tmp_path / "combo", time.time() - 1
    assert watch.problems(root, now=start, since=start, enabled=False) == [] and watch.summary(root, now=start) == []
    assert [p[:2] for p in watch.problems(root, now=start, since=start, enabled=True)] == [("combo:ledger", "crit")]
    t0 = today()
    tr, ex, _, _ = make(tmp_path, closes(-1, end=t0), at=t0 + 60_000, max_day_frac=0.1)
    assert tr.run_once() == "partial"                                     # the day cap refuses the big legs
    got = watch.problems(root, now=time.time(), since=start, enabled=True)
    assert got and all(k.startswith("event:combo:") and m.startswith("组合模拟账户 ") for k, _, m in got)
    assert any("当天成交额超过上限" in m for _, _, m in got) and "decision_partial" in {k.split(":")[2] for k, _, _ in got}
    lines = watch.summary(root, now=time.time())
    assert lines[0].startswith("组合模拟账户：权益 ") and "状态 正常" in lines[0]
    assert "今日决策（没有全部完成）" in lines[1] and "套利腿今天按权益重设" in lines[1]
    tr.L.set("halted", True)
    assert ("combo:halted", "warn") in [p[:2] for p in watch.problems(root, now=time.time(), since=time.time(), enabled=True)]
    tr.L.set("halted", False)
    # the monitor: pushed once under the combo's name, and its lines in the daily report
    lg = PaperLedger(tmp_path / "v2.sqlite", "r1")
    lg.start_run("t", "paper", "")
    lg.save_state(0, {"broker": {"accounts": {}, "marks": {}, "last_bar_ts": {}}})
    lg.commit()
    sent, now = [], int(time.time() * 1000)
    probe = {"state": lambda s: "active", "memory": lambda s: (0, 0), "disk_free": lambda p: 10 * 2**30,
             "timer_enabled": lambda name: name == "money-machine-combo.timer"}
    kw = dict(probe=probe, sender=lambda t, x: sent.append((t, x)) or ["email"], summary_after_min=24 * 60, combo_root=root)
    run_once(tmp_path / "v2.sqlite", tmp_path / "m.json", now_ms=now, **kw)
    assert [t for t, _ in sent] == ["【刷钱机告警】"] and "组合模拟账户 当天成交额超过上限" in sent[0][1]
    run_once(tmp_path / "v2.sqlite", tmp_path / "m.json", now_ms=now + 300_000, **kw)
    assert len(sent) == 1
    text = daily_summary(tmp_path / "v2.sqlite", combo_root=root)
    assert "组合模拟账户：权益 " in text and "组合模拟账户 今日决策" in text
    lg.close()


def test_cli_refuses_without_demo_and_plans_without_keys(tmp_path, monkeypatch, capsys):
    from moneymachine.combo import __main__ as cli

    cfg = tmp_path / "combo.toml"
    cfg.write_text(open("configs/demo_combo.toml").read().replace('root = "runs/real/combo"', f'root = "{tmp_path}/combo"'))
    monkeypatch.setattr(cli, "load_env_file", lambda *a, **k: None)     # never this machine's .env in a test
    for k, v in (("MM_REAL_API_KEY", "KEYZZ"), ("MM_REAL_SECRET_KEY", "SECRETZZ"), ("MM_REAL_PASSPHRASE", "PASSZZ")):
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("MM_REAL_DEMO", "")
    assert cli.main(["run-once", "--config", str(cfg)]) == 1
    out = capsys.readouterr().out
    assert out.startswith("refused: the combination trial runs on OKX demo trading only") and "KEYZZ" not in out
    assert not (tmp_path / "combo" / "ledger.sqlite").exists()
    # plan with an assumed balance: public data only (faked here), the account's ledger untouched
    t = today()
    monkeypatch.setattr(cli, "PublicView", lambda usdt: FakeCombo(usdt))
    monkeypatch.setattr(cli, "OkxMarket", lambda root: FakeMarket(closes(-1, end=t)))
    assert cli.main(["plan", "--assume-usdt", "53268", "--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "equity E 53,268.00 USDT (assumed" in out and "reset today" in out and "BTC-USDT-SWAP: sell 10.65" in out
    assert "borrowed" in out and "idle USDT (bookkeeping only)" in out
    assert not (tmp_path / "combo" / "ledger.sqlite").exists()
