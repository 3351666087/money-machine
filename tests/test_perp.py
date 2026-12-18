"""Perp trend account (P3's rule at 2x, OKX main account): the live rule against the backtest, the exchange client's
limits, and the trader against a fake exchange. No network, no keys."""
from __future__ import annotations

import json
from decimal import Decimal

import httpx
import numpy as np
import pandas as pd
import pytest
from test_combo import OKX_SPECS, T0, Clock, FakeMarket, closes, synthetic_d

from moneymachine.combo.exchange import parse_spec
from moneymachine.ml import multi as M
from moneymachine.perp import trader as P
from moneymachine.perp.exchange import COINS, PERP, SWAPS, OkxPerp
from moneymachine.perp.trader import PerpConfig, PerpTrader
from moneymachine.realtrade.exchange import OrderState, TradeError, floor_to

D = Decimal
E0 = 47.83
DAY = P.DAY


# ── the rule against the backtest ────────────────────────────────────────
def replay(d: dict, lev: float, start: int, end: int):
    daily, ws = M.trend_path(d, start=start, end=end, long_only=False, scale=lev, fee=M.PERP_TAKER, funding=True)
    px, w, rows = d["px"], pd.Series(0.0, index=list(COINS)), []
    for t in M.window(d["days"], start, end):
        t, t1 = int(t), int(t) + DAY
        cur = w.to_dict()
        out = P.perp_targets(px, t, cur, lev)
        mkt = {c: {"perp0": px.loc[t, c], "perp1": px.loc[t1, c], "adv": d["adv"].loc[t, c],
                   "fund": d["fund"].loc[t, c]} for c in COINS}
        sh = P.shadow_day({"new": out["new"], "current": cur}, mkt)
        rows.append({"t": t, "ret": sh["ret"], **{f"w_{c}": out["new"][c] for c in COINS},
                     "kept": sum(out["new"][c] == cur[c] != 0 for c in COINS)})
        new = pd.Series(out["new"])
        w = new * (px.loc[t1] / px.loc[t]) / (1 + sh["ret"])
    return pd.DataFrame(rows).set_index("t"), daily, ws


@pytest.mark.parametrize("lev", [1.0, 2.0, 3.0])
def test_live_rule_replays_the_backtest_day_by_day(lev):
    d = synthetic_d()
    start, end = int(d["days"][200]), int(d["days"][620])
    live, daily, ws = replay(d, lev, start, end)
    assert len(live) == len(daily) >= 400
    for c in COINS:
        assert np.allclose(live[f"w_{c}"].to_numpy(), ws[c].to_numpy(), rtol=0, atol=1e-12)
    assert np.allclose(live["ret"].to_numpy(), daily["net"].to_numpy(), rtol=0, atol=1e-12)
    assert (live[[f"w_{c}" for c in COINS]] > 0).any(axis=1).sum() > 30
    assert (live[[f"w_{c}" for c in COINS]] < 0).any(axis=1).sum() > 30 and live["kept"].sum() > 20
    assert live[[f"w_{c}" for c in COINS]].abs().max().max() <= lev / 2 / 0.75 + 1e-9


def test_live_rule_replays_the_registered_backtest_data():
    try:
        d = M.load()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"backtest data not available here: {type(e).__name__}")
    from moneymachine.ml import perp3x as P3

    live, daily, ws = replay(d, 2.0, int(pd.Timestamp("2025-06-01", tz="UTC").value // 10**6), P3.END)
    assert len(live) >= 500
    assert np.allclose(live["ret"].to_numpy(), daily["net"].to_numpy(), rtol=0, atol=1e-12)


# ── the exchange client ──────────────────────────────────────────────────
GOOD = {"perm": "read_only,trade", "acctLv": "2", "posMode": "net_mode", "ip": "SERVER-IP"}


def client(config: dict | None = None, seen: list | None = None, lever="5", demo=False, reply=None) -> OkxPerp:
    seen = [] if seen is None else seen

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        if req.url.path == "/api/v5/account/config":
            return httpx.Response(200, json={"code": "0", "data": [GOOD | (config or {})]})
        if req.url.path == "/api/v5/account/leverage-info":
            return httpx.Response(200, json={"code": "0", "data": [{"lever": lever, "mgnMode": "cross"}]})
        return httpx.Response(200, json=reply or {"code": "0", "data": [{"sCode": "0"}]})
    return OkxPerp("KEYZZ", "SECRETZZ", "PASSZZ", demo=demo, http=httpx.Client(transport=httpx.MockTransport(handler)))


def test_client_needs_its_own_keys_and_hides_them(monkeypatch):
    for n in ("MM_PERP_API_KEY", "MM_PERP_SECRET_KEY", "MM_PERP_PASSPHRASE", "MM_PERP_DEMO"):
        monkeypatch.delenv(n, raising=False)
    for k, v in (("MM_REAL_API_KEY", "A"), ("MM_REAL_SECRET_KEY", "B"), ("MM_REAL_PASSPHRASE", "C")):
        monkeypatch.setenv(k, v)                                 # the combination trial's demo keys are not used
    with pytest.raises(TradeError, match="MM_PERP_API_KEY"):
        OkxPerp()
    for k, v in (("MM_PERP_API_KEY", "KEYZZ"), ("MM_PERP_SECRET_KEY", "S"), ("MM_PERP_PASSPHRASE", "P")):
        monkeypatch.setenv(k, v)
    ok = OkxPerp(http=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200))))
    assert ok.demo is False and "KEYZZ" not in repr(ok)


@pytest.mark.parametrize("cfg, lever, demo, why", [
    ({"perm": "read_only,trade,withdraw"}, "5", False, "can withdraw"),
    ({"perm": "read_only,trade,withdraw"}, "5", True, "can withdraw"),
    ({"perm": "read_only"}, "5", False, "cannot trade"),
    ({"ip": ""}, "5", False, "not bound to an IP"),
    ({"acctLv": "1"}, "5", False, "acctLv=1"),
    ({"acctLv": "3"}, "5", False, "acctLv=3"),
    ({"posMode": "long_short_mode"}, "5", False, "net"),
    ({}, "2", False, "leverage below 3x"),
])
def test_client_refuses_unsafe_keys_and_account_modes(cfg, lever, demo, why):
    with pytest.raises(TradeError, match=why):
        client(cfg, lever=lever, demo=demo).check()


def test_client_accepts_the_main_account_and_demo_without_ip():
    assert client().check()["acct_level"] == "2"
    assert client({"ip": "", "acctLv": "3"}, demo=True).check()["demo"] is True
    assert client(lever="2").check(require_lever=False)["leverage"] == {i: 2.0 for i in SWAPS}


def test_client_allow_lists_and_order_bodies():
    seen: list = []
    c = client(seen=seen)
    for bad in ("BTC-USDT", "ETH-USDT", "SOL-USDT-SWAP"):
        with pytest.raises(PermissionError):
            c.place(bad, "buy", D("0.01"), D("1"), "ioc", "P2X1")
    with pytest.raises(PermissionError):
        c.place("BTC-USDT-SWAP", "buy", D("0.01"), D("1"), "market", "P2X1")
    for path in ("/api/v5/asset/transfer", "/api/v5/asset/withdrawal", "/api/v5/account/set-position-mode",
                 "/api/v5/account/set-account-level", "/api/v5/account/borrow-repay"):
        with pytest.raises(PermissionError):
            c._request("POST", path, body={})
    assert seen == []
    c.place("ETH-USDT-SWAP", "sell", D("0.19"), D("1466.12"), "post_only", "P2X20261219ETH0000")
    body = json.loads(seen[-1].content)
    assert body == {"instId": "ETH-USDT-SWAP", "tdMode": "cross", "side": "sell", "ordType": "post_only", "sz": "0.19",
                    "px": "1466.12", "clOrdId": "P2X20261219ETH0000"}
    assert "x-simulated-trading" not in seen[-1].headers
    c.set_leverage()
    assert [json.loads(r.content) for r in seen[-2:]] == [{"instId": i, "lever": "5", "mgnMode": "cross"} for i in SWAPS]


def test_client_reads_usdt_equity_and_margin_ratio():
    reply = {"code": "0", "data": [{"totalEq": "47.9", "mgnRatio": "", "details": [
        {"ccy": "USDT", "cashBal": "47.83", "eq": "47.5", "availBal": "20", "mgnRatio": "93.5"},
        {"ccy": "BTC", "cashBal": "0.00000001", "eq": "0.00000001"}]}]}
    a = client(reply=reply).account()
    assert a["bal"]["USDT"]["eq"] == D("47.5") and a["mgn_ratio"] == 93.5 and a["bal"]["BTC"]["eq"] == 0


# ── the trader against a fake account ────────────────────────────────────
class FakePerp:
    """Single-currency margin: USDT cash, perps in contracts (net mode); equity = cash + unrealised PnL."""

    demo = False

    def __init__(self, usdt=E0, fee="0.0005", spread_bp=2):
        self.cash = D(str(usdt))
        self.pos, self.avg = {i: D(0) for i in SWAPS}, {i: D(0) for i in SWAPS}
        self.px = {"BTC-USDT-SWAP": D("44850"), "ETH-USDT-SWAP": D("1466")}
        self.fee, self.spread = D(fee), D(spread_bp) / 10_000
        self.maker = "fill"                    # fill | rest | half
        self.orders: dict[str, dict] = {}
        self.log: list[tuple] = []
        self.mgn_ratio = None
        self.foreign_pos: list = []

    def set_px(self, btc, eth) -> None:
        self.px = {"BTC-USDT-SWAP": D(repr(float(btc))), "ETH-USDT-SWAP": D(repr(float(eth)))}

    def check(self, require_auto_loan=False) -> dict:
        return {"warnings": []}

    def ct(self, i):
        return parse_spec(i, OKX_SPECS[i])["ct"]

    def upl(self, i) -> D:
        return self.pos[i] * self.ct(i) * (self.px[i] - self.avg[i])

    def equity(self) -> float:
        return float(self.cash + sum(self.upl(i) for i in SWAPS))

    def account(self) -> dict:
        z = {"cash": D(0), "eq": D(0), "avail": D(0), "liab": D(0), "interest": D(0)}
        eq = self.cash + sum(self.upl(i) for i in SWAPS)
        bal = {"USDT": {**z, "cash": self.cash, "eq": eq, "avail": self.cash}, "BTC": dict(z), "ETH": dict(z)}
        return {"bal": bal, "mgn_ratio": self.mgn_ratio, "total_eq": float(eq), "adj_eq": float(eq), "imr": 0.0, "mmr": 0.0}

    def positions(self) -> dict:
        return {"perp": {i: {"pos": self.pos[i], "mark": self.px[i] if self.pos[i] else D(0), "upl": self.upl(i),
                             "avg": self.avg[i]} for i in SWAPS}, "foreign": list(self.foreign_pos)}

    def instrument(self, inst) -> dict:
        assert inst in SWAPS
        return parse_spec(inst, OKX_SPECS[inst])

    def ticker(self, inst) -> dict:
        assert inst in SWAPS
        half = self.px[inst] * self.spread / 2
        return {"bid": self.px[inst] - half, "ask": self.px[inst] + half}

    def _fill(self, o: dict, qty: D, px: D) -> None:
        inst = o["inst"]
        q, old, ct = (qty if o["side"] == "buy" else -qty), self.pos[inst], self.ct(inst)
        if old == 0 or (old > 0) == (q > 0):
            self.avg[inst] = (old * self.avg[inst] + q * px) / (old + q)
        else:
            closed = min(abs(q), abs(old))
            self.cash += closed * ct * (px - self.avg[inst]) * (1 if old > 0 else -1)
            if abs(q) > abs(old):
                self.avg[inst] = px
        self.pos[inst] = old + q
        if self.pos[inst] == 0:
            self.avg[inst] = D(0)
        fee = qty * ct * px * self.fee
        self.cash -= fee
        o["fee"], o["fee_ccy"] = o["fee"] - fee, "USDT"
        o["notional"] += qty * px
        o["fill"] += qty

    def place(self, inst, side, sz, px, kind, cl_id) -> None:
        assert inst in SWAPS and kind in ("post_only", "ioc")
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
                self._fill(o, floor_to(sz / 2, parse_spec(inst, OKX_SPECS[inst])["lot"]), px)
                o["state"] = "partially_filled"
        else:
            if crosses:
                self._fill(o, sz, q["ask"] if side == "buy" else q["bid"])
                o["state"] = "filled"
            else:
                o["state"] = "canceled"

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
        return [(o["inst"], c) for c, o in self.orders.items() if o["state"] in ("live", "partially_filled")]


def make(tmp_path, px: pd.DataFrame, *, usdt=E0, at=T0 + 60_000, **cfg):
    cfg = PerpConfig(**({"root": tmp_path / "perp", "maker_hold_h": 4.0, "dust_usdt": 1.0, "flow_usdt": 3.0,
                         "max_day_frac": 6.0} | cfg))
    ex, clock = FakePerp(usdt), Clock(at)
    ex.set_px(px.iloc[-1]["BTC"], px.iloc[-1]["ETH"])
    mk = FakeMarket(px)
    return PerpTrader(cfg, ex, mk, now=clock.now, sleep=clock.sleep), ex, clock, mk


def crit(tr) -> list[str]:
    return [e["kind"] for e in tr.L.events("crit")]


def plan_of(tr, t=T0) -> dict:
    return json.loads(tr.L.decision(t)["new"])


def weight(ex: FakePerp, c: str) -> float:
    i = PERP[c]
    return float(ex.pos[i] * ex.ct(i) * ex.px[i]) / ex.equity()


def test_downtrend_day_one_rests_then_holds_the_rule_short(tmp_path):
    tr, ex, clock, _ = make(tmp_path, closes(-1.0, start_px=(44_850, 1_466)))
    assert tr.run_once() == "done"
    p = plan_of(tr)
    assert all(p["new"][c] < -0.4 for c in COINS) and p["lev"] == 2.0
    assert all(k == "post_only" for _, _, k, _, _ in ex.log)
    for c in COINS:
        assert ex.pos[PERP[c]] == D(p["perp_ct"][PERP[c]]) < 0
        assert abs(weight(ex, c) - p["new"][c]) < 0.12          # contract rounding on a 48 USDT account
    assert crit(tr) == []
    n = len(ex.log)
    clock.t += 5 * 60_000
    assert tr.run_once() == "idle" and len(ex.log) == n


def test_uptrend_goes_long_up_to_lev_over_two(tmp_path):
    tr, ex, _, _ = make(tmp_path, closes(+1.0, start_px=(44_850, 1_466)), usdt=5000)
    assert tr.run_once() == "done"
    p = plan_of(tr)
    assert all(0.4 < p["new"][c] <= 1.0 for c in COINS)
    assert all(ex.pos[PERP[c]] > 0 for c in COINS)
    assert 1.0 < sum(abs(weight(ex, c)) for c in COINS) <= 2.02         # contract rounding and fees


def test_resting_orders_wait_then_the_rest_goes_out_as_ioc(tmp_path):
    tr, ex, clock, _ = make(tmp_path, closes(-1.0, start_px=(44_850, 1_466)), usdt=5000)
    ex.maker = "rest"
    assert tr.run_once() == "working"
    assert {r["inst"] for r in tr.L.get("resting").values()} == set(SWAPS)
    assert all(k == "post_only" for _, _, k, _, _ in ex.log)
    clock.t += 60 * 60_000
    assert tr.run_once() == "working"
    clock.t = T0 + 4 * 3_600_000 + 120_000
    assert tr.run_once() == "done"
    assert {i for i, _, k, _, _ in ex.log if k == "ioc"} == set(SWAPS) and tr.L.get("resting") == {}
    p = plan_of(tr)
    assert all(ex.pos[PERP[c]] == D(p["perp_ct"][PERP[c]]) for c in COINS)


def test_no_drawdown_stop_but_the_margin_stop_closes_everything(tmp_path):
    px = closes(-1.0, start_px=(44_850, 1_466))
    tr, ex, clock, _ = make(tmp_path, px, usdt=5000)
    assert tr.run_once() == "done"
    ex.set_px(44_850 * 1.25, 1_466 * 1.25)                     # shorts lose about half the account
    clock.t += 5 * 60_000
    assert tr.run_once() == "idle" and tr.nav < 0.7 and not tr.L.get("halted")
    ex.mgn_ratio = 1.5
    clock.t += 5 * 60_000
    assert tr.run_once() == "halted"
    assert all(ex.pos[i] == 0 for i in SWAPS) and "margin_stop" in crit(tr) and tr.L.get("halted")


def test_transfers_are_recorded_not_traded(tmp_path):
    tr, ex, clock, _ = make(tmp_path, closes(-1.0, start_px=(44_850, 1_466)))
    assert tr.run_once() == "done"
    n = len(ex.log)
    ex.cash += D("1000")                                       # the user tops the account up on 12-31
    clock.t += 5 * 60_000
    assert tr.run_once() == "idle" and len(ex.log) == n
    assert abs(tr.nav - 1.0) < 0.02
    assert any(e["kind"] == "external_flow" for e in tr.L.events("warn"))


def test_the_band_keeps_positions_and_a_flip_trades_through_zero(tmp_path):
    px = closes(-1.0, start_px=(44_850, 1_466))
    tr, ex, clock, mk = make(tmp_path, px, usdt=5000)
    assert tr.run_once() == "done"
    held = dict(ex.pos)
    nxt = pd.DataFrame([px.iloc[-1] * 0.995], index=[T0 + DAY], columns=list(COINS))
    mk.perp = mk.spot = pd.concat([px, nxt])
    clock.t = T0 + DAY + 60_000
    assert tr.run_once() == "done" and ex.pos == held          # inside the band: nothing traded
    last = (44_850 * 0.995, 1_466 * 0.995)                   # a history that trends up, ending where prices are now
    mk.perp = mk.spot = closes(+3.0, days=200, end=T0 + 2 * DAY, start_px=last)
    ex.set_px(*last)
    clock.t = T0 + 2 * DAY + 60_000
    assert tr.run_once() == "done"
    assert all(ex.pos[PERP[c]] > 0 for c in COINS)


def test_flatten_closes_both_perps_and_halts(tmp_path):
    tr, ex, _, _ = make(tmp_path, closes(-1.0, start_px=(44_850, 1_466)), usdt=5000)
    tr.run_once()
    assert tr.flatten() == "flat"
    assert all(ex.pos[i] == 0 for i in SWAPS) and tr.L.get("halted")


def test_shadow_row_matches_the_account_when_execution_is_free(tmp_path):
    px = closes(-1.0, start_px=(44_850, 1_466))
    tr, ex, clock, mk = make(tmp_path, px, usdt=100_000)
    ex.fee, ex.spread = D(0), D(0)
    mk.fund = 0.0
    assert tr.run_once() == "done"
    nxt = pd.DataFrame([[44_850 * 0.97, 1_466 * 0.98]], index=[T0 + DAY], columns=list(COINS))
    mk.perp = mk.spot = pd.concat([px, nxt])
    ex.set_px(44_850 * 0.97, 1_466 * 0.98)
    clock.t = T0 + DAY + 60_000
    tr.run_once()
    sh = tr.shadow_table()
    assert len(sh) == 1 and sh.iloc[0]["actual"] > 0.01
    # the backtest charges taker fee + spread + slippage; the free account does not; contracts are rounded
    assert abs(sh.iloc[0]["gap"]) < 0.002


def test_watch_and_monitor_name_the_account(tmp_path):
    from moneymachine.perp import watch as W

    tr, ex, clock, _ = make(tmp_path, closes(-1.0, start_px=(44_850, 1_466)))
    tr.run_once()
    clock.t += 5 * 60_000
    tr.run_once()                                              # the equity row after the day's trades
    lines = W.summary(tmp_path / "perp", now=clock.t / 1000)
    assert lines and lines[0].startswith("永续趋势真钱账户") and "BTC -" in lines[0]
    assert W.problems(tmp_path / "missing", now=clock.t / 1000, since=0, enabled=True)[0][0] == "perp:ledger"


def test_config_file_loads():
    cfg = PerpConfig.load("configs/perp2x.toml")
    assert cfg.lev == 2.0 and cfg.name == "P2X" and cfg.maker_hold_h == 4 and str(cfg.root) == "runs/real/perp2x"
    assert cfg.insts == SWAPS


def test_monitor_alerts_and_reports_the_perp_account(tmp_path):
    import time

    from moneymachine.ledger import Ledger as PaperLedger
    from moneymachine.monitor import daily_summary, run_once

    t0 = int(time.time() * 1000) // DAY * DAY
    tr, ex, clock, _ = make(tmp_path, closes(-1.0, end=t0, start_px=(44_850, 1_466)), at=t0 + 60_000, max_day_frac=0.1)
    assert tr.run_once() == "partial"                          # the day cap refuses the legs
    root = tmp_path / "perp"
    lg = PaperLedger(tmp_path / "v2.sqlite", "r1")
    lg.start_run("t", "paper", "")
    lg.save_state(0, {"broker": {"accounts": {}, "marks": {}, "last_bar_ts": {}}})
    lg.commit()
    sent, now = [], int(time.time() * 1000)
    probe = {"state": lambda s: "active", "memory": lambda s: (0, 0), "disk_free": lambda p: 10 * 2**30,
             "timer_enabled": lambda name: name == "money-machine-perp.timer"}
    kw = dict(probe=probe, sender=lambda t, x: sent.append((t, x)) or ["email"], summary_after_min=24 * 60, perp_root=root)
    run_once(tmp_path / "v2.sqlite", tmp_path / "m.json", now_ms=now, **kw)
    assert [t for t, _ in sent] == ["【刷钱机告警】"] and "永续趋势真钱账户 当天成交额超过上限" in sent[0][1]
    text = daily_summary(tmp_path / "v2.sqlite", perp_root=root)
    assert "永续趋势真钱账户：权益 " in text and "永续趋势真钱账户 今日决策（没有全部完成）" in text
    lg.close()


def test_cli_plans_without_keys_and_refuses_without_them(tmp_path, monkeypatch, capsys):
    from moneymachine.perp import __main__ as cli

    for n in ("MM_PERP_API_KEY", "MM_PERP_SECRET_KEY", "MM_PERP_PASSPHRASE"):
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setattr(cli, "load_env_file", lambda: None)
    cfg = tmp_path / "p.toml"
    cfg.write_text(f'root = "{tmp_path / "perp"}"\n')
    assert cli.main(["status", "--config", str(cfg)]) == 1
    assert "refused: perp account credentials missing" in capsys.readouterr().out
    assert cli.main(["stop", "--config", str(cfg)]) == 0 and (tmp_path / "perp" / "STOP").exists()


def test_switched_on_after_the_window_starts_tomorrow_without_an_alert(tmp_path):
    px = closes(-1.0, start_px=(44_850, 1_466))
    tr, ex, clock, mk = make(tmp_path, px, at=T0 + 15 * 3_600_000)
    assert tr.run_once() == "waiting" and ex.log == [] and crit(tr) == [] and tr.L.decision(T0) is None
    nxt = pd.DataFrame([px.iloc[-1]], index=[T0 + DAY], columns=list(COINS))
    mk.perp = mk.spot = pd.concat([px, nxt])
    clock.t = T0 + DAY + 60_000
    assert tr.run_once() == "done" and all(ex.pos[i] < 0 for i in SWAPS)
    clock.t = T0 + 2 * DAY + 7 * 3_600_000                     # from then on a late day is a missed decision
    assert tr.run_once() == "missed" and "decision_missed" in crit(tr)
