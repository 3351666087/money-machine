"""Upbit listing follower (rule F, OKX main account): rules, sizing and hard caps, the exchange client's limits, the
service against fake exchanges (paper, live), the exchange-side backstop, reconciliation, and the watcher fix it relies
on. No network, no keys."""
from __future__ import annotations

import asyncio
import json
import time
from decimal import Decimal
from pathlib import Path

import httpx
import pytest

from moneymachine.listing import config as C
from moneymachine.listing.config import ListingConfig
from moneymachine.listing.engine import Follower
from moneymachine.listing.exchange import Fill, OkxListing
from moneymachine.listing.ledger import Ledger, View
from moneymachine.listing.rules import (Spec, Trail, backstop_ratio, build_universe, classify_upbit, cl_id, day_of,
                                        daily_stopped, lever_for, parse_seen, size_event)
from moneymachine.realtrade.exchange import TradeError

D = Decimal
T0 = 1_797_000_000.0          # 2026-12-13 (a fixed local clock, seconds)


# ── fakes ─────────────────────────────────────────────────────────────────
class Clock:
    def __init__(self, t: float = T0):
        self.t = t

    def __call__(self) -> float:
        return self.t


async def nosleep(_s: float) -> None:
    return None


def okx_inst(coin, *, lever="20", ct="10", lot="1", min_sz="1", cat="1", rule="normal", state="live", max_mkt="100000",
             settle="USDT", ctype="linear"):
    return {"instId": f"{coin}-USDT-SWAP", "state": state, "instCategory": cat, "ruleType": rule, "ctType": ctype,
            "settleCcy": settle, "ctValCcy": coin, "ctMult": "1", "ctVal": ct, "lotSz": lot, "minSz": min_sz,
            "lever": lever, "maxMktSz": max_mkt, "tickSz": "0.0001"}


class FakePublic:
    def __init__(self, coins=("AAA", "BBB", "CCC", "DDD"), krw=("XRP",), extra=()):
        self.ins = [okx_inst(c) for c in coins] + list(extra)
        self.krw = krw

    async def swap_instruments(self):
        return self.ins

    async def upbit_markets(self):
        return [{"market": f"KRW-{c}"} for c in self.krw]

    async def ticker(self, inst):
        return {"bid": 0.99, "ask": 1.0, "last": 1.0, "ts": 0}


class FakeOkx:
    """The private API as the follower uses it: buys fill at fill_px (fill_ratio of the size), close-position flattens
    on attempt `closes_needed`, backstops are kept as pending algos."""

    def __init__(self, *, fill_px=1.0, fill_ratio=1.0, exit_px=1.05, positions=None, algos=None, closes_needed=1,
                 lever=None, eq=50.0, avail=40.0):
        self.calls: list[tuple] = []
        self.pos = dict(positions or {})
        self.algos = list(algos or [])
        self.orders: dict[str, Fill] = {}
        self.fill_list: list[dict] = []
        self.fill_px, self.fill_ratio, self.exit_px = fill_px, fill_ratio, exit_px
        self.closes_needed, self.n_close = closes_needed, 0
        self.lever = dict(lever or {})
        self.eq, self.avail = eq, avail
        self.t = int(T0 * 1000)

    async def check(self):
        self.calls.append(("check",))
        return {"perm": "read_only,trade", "acct_level": "2", "pos_mode": "net_mode", "ct_iso_mode": "automatic",
                "mgn_iso_mode": "auto_transfers_ccy", "auto_loan": False, "ip_bound": True, "demo": False, "warnings": []}

    async def balance(self):
        self.calls.append(("balance",))
        return {"eq": self.eq, "avail_eq": self.avail, "avail_bal": self.avail, "iso_eq": 0.0}

    async def positions(self, inst=None):
        self.calls.append(("positions", inst))
        return [{"inst": i, "mgn_mode": "isolated", "pos_side": "net", "lever": "10", "liq_px": D(0), "upl": D(0),
                 "margin": D(1), **v} for i, v in self.pos.items() if inst in (None, i)]

    async def leverage(self, insts):
        self.calls.append(("leverage", tuple(insts)))
        return {i: self.lever.get(i, 20.0) for i in insts}

    async def set_leverage(self, inst, lever):
        self.calls.append(("set_leverage", inst, lever))
        self.lever[inst] = float(lever)

    async def buy(self, inst, sz, cl):
        self.calls.append(("buy", inst, sz, cl))
        got = (D(sz) * D(str(self.fill_ratio))).to_integral_value()
        self.orders[cl] = Fill(cl, "filled" if got == sz else "canceled", got, D(str(self.fill_px)),
                               D(str(-0.0005 * float(got) * 10 * self.fill_px)), self.t, self.t)
        if got > 0:
            old = self.pos.get(inst, {}).get("pos", D(0))
            self.pos[inst] = {"pos": old + got, "avg_px": D(str(self.fill_px)), "c_time": self.t}
            self.fill_list.append({"inst": inst, "side": "buy", "px": D(str(self.fill_px)), "sz": got, "fee": D(0),
                                   "ts": self.t, "cl_id": cl, "ord_id": "o"})

    async def order(self, inst, cl):
        self.calls.append(("order", inst, cl))
        return self.orders.get(cl)

    async def close(self, inst, cl):
        self.calls.append(("close", inst, cl))
        self.n_close += 1
        if inst not in self.pos:
            raise TradeError("OKX error 51023/51023: position does not exist", "51023", "51023")
        if self.n_close < self.closes_needed:
            return                                   # accepted, but the position is still there
        sz = self.pos.pop(inst)["pos"]
        fee = D(str(-0.0005 * float(sz) * 10 * self.exit_px))
        self.orders[cl] = Fill(cl, "filled", sz, D(str(self.exit_px)), fee, self.t + 5000, self.t + 5000)
        self.fill_list.append({"inst": inst, "side": "sell", "px": D(str(self.exit_px)), "sz": sz, "fee": fee,
                               "ts": self.t + 5000, "cl_id": cl, "ord_id": "c"})

    async def fills(self, inst, begin_ms):
        self.calls.append(("fills", inst))
        return [f for f in self.fill_list if f["inst"] == inst and f["ts"] >= begin_ms]

    async def backstop(self, inst, sz, ratio, acl):
        self.calls.append(("backstop", inst, sz, ratio, acl))
        aid = f"A{len([c for c in self.calls if c[0] == 'backstop'])}"
        self.algos.append({"algo_id": aid, "algo_cl_id": acl, "inst": inst, "sz": D(sz), "side": "sell",
                           "reduce_only": True, "ratio": str(ratio), "state": "live"})
        return aid

    async def cancel_backstops(self, inst, ids):
        self.calls.append(("cancel", inst, tuple(ids)))
        self.algos = [a for a in self.algos if a["algo_id"] not in ids]

    async def backstops(self, inst=None):
        self.calls.append(("backstops", inst))
        return [a for a in self.algos if inst in (None, a["inst"])]

    async def ping(self):
        return None

    def names(self) -> list[str]:
        return [c[0] for c in self.calls]


def make_cfg(tmp_path: Path, **kw) -> ListingConfig:
    base = dict(root=tmp_path / "listing", ann=tmp_path / "ann", rec="", paper_equity=50.0, notify=False)
    return ListingConfig(**{**base, **kw})


def tg_line(coins, *, seen_s=T0, rid="clwtg-233", first=True, kind="up_list_tg", key="clwtg") -> str:
    return json.dumps({"key": key, "id": rid, "title": "UPBIT Listing Notice – " + ", ".join(f"${c}" for c in coins),
                       "seen_ms": seen_s * 1000, "first_of_keys": first, "kind": kind, "coins": list(coins),
                       "feed_detected_ms": seen_s * 1000 - 1300})


def poll_line(title, *, seen_s, nid=5001, first=False, with_kind=False) -> str:
    r = {"key": "up_trade", "id": nid, "title": title, "stated_ms": int(seen_s * 1000) - 5000, "seen_ms": seen_s * 1000,
         "first_of_keys": first}
    if with_kind:
        k = classify_upbit(title)
        r.update(kind=k[0], coins=k[1])
    return json.dumps(r)


def quote(f: Follower, inst: str, px: float = 1.0) -> None:
    f.on_ws(json.dumps({"arg": {"channel": "tickers", "instId": inst},
                        "data": [{"instId": inst, "bidPx": str(px * 0.999), "askPx": str(px), "last": str(px)}]}))


def trade(f: Follower, inst: str, px: float, ts_s: float, side: str) -> None:
    f.on_ws(json.dumps({"arg": {"channel": "trades", "instId": inst},
                        "data": [{"instId": inst, "px": str(px), "ts": str(int(ts_s * 1000)), "side": side}]}))


# ── config and hard caps ──────────────────────────────────────────────────
def test_config_file_loads_with_the_agreed_defaults():
    cfg = ListingConfig.load(Path(__file__).parents[1] / "configs" / "listing.toml")
    assert (cfg.exposure, cfg.iso_lever, cfg.trail, cfg.max_hold_s, cfg.daily_stop, cfg.max_events_day) == \
        (3.0, 10, 0.03, 600, 0.30, 6)
    assert cfg.margin_buffer == 5.0 and cfg.balance_max_age_s == 60


@pytest.mark.parametrize("line, why", [
    ("exposure = 5.5", "exposure"), ("iso_lever = 11", "iso_lever"), ("trail = 0.09", "trail"),
    ("trail = 0.01", "trail"), ("max_events_day = 7", "max_events_day"), ("daily_stop = 0.31", "daily_stop"),
    ("max_hold_s = 601", "max_hold_s"), ("balance_max_age_s = 61", "balance_max_age_s"),
    ("leverage = 3", "unknown settings"), ('name = "LS-T"', "name"),
])
def test_config_cannot_raise_the_hard_caps(tmp_path, line, why):
    p = tmp_path / "c.toml"
    p.write_text(line + "\n")
    with pytest.raises(ValueError, match=why):
        ListingConfig.load(p)


# ── records and titles ────────────────────────────────────────────────────
TITLES = [
    "[거래] 쎄타토큰(THETA) KRW 마켓 디지털 자산 추가",
    "[거래] 아이오넷(IO), 메테오라(MET) 신규 거래지원 안내 (KRW, BTC, USDT 마켓)",
    "[거래] 스토리(IP) 신규 거래지원 안내 (BTC, USDT 마켓)",
    "[거래] 에이에이(AAA) 비트코인 마켓 디지털 자산 추가 (BTC 마켓)",
    "[거래지원 종료] 어떤코인(ABC) 거래지원 종료 안내",
    "[투자유의] 어떤코인(ABC) 유의 종목 지정 안내",
    "[투자유의] 어떤코인(ABC) 유의 종목 지정 해제 안내",
    "[안내] 원화 마켓 신규 거래지원 안내 이벤트(EVT)",
]


@pytest.mark.parametrize("title", TITLES)
def test_title_classifier_agrees_with_the_research_classifier(title):
    from moneymachine.mslab.study_announce import classify
    ref = classify("upbit", title)
    mine = classify_upbit(title)
    if ref is None or ref[0] not in ("up_list_krw", "up_list_other"):
        assert mine is None
    else:
        assert mine == (ref[0], ref[2])


def test_seen_records_are_parsed_for_entries_and_confirmations():
    r = parse_seen(json.loads(tg_line(["AAA", "BBB*", "aaa"], seen_s=T0)))
    assert r.kind == "up_list_tg" and r.first and r.coins == ("AAA",) and r.coinset == ("AAA",)
    assert abs(r.detect_delay_s - 1.3) < 1e-9
    # a polling record that another source beat had no kind / coins before the watcher fix: taken from the title
    p = parse_seen(json.loads(poll_line("[거래] 에이(AAA) 신규 거래지원 안내 (BTC, USDT 마켓)", seen_s=T0 + 4)))
    assert p.kind == "up_list_other" and p.coins == ("AAA",) and not p.first and abs(p.detect_delay_s - 5) < 1e-9
    assert parse_seen({"type": "update", "id": 1, "seen_ms": 1, "kind": "up_list_krw"}) is None
    assert parse_seen({"id": 1}) is None


# ── the tradable perps ────────────────────────────────────────────────────
def test_universe_keeps_only_crypto_usdt_perps_not_on_upbit_krw():
    ins = [okx_inst("AAA"), okx_inst("AAPL", cat="3"), okx_inst("XAU", cat="4"), okx_inst("OPENAI", rule="pre_market"),
           okx_inst("BTC"), okx_inst("ETH"), okx_inst("USDC"), okx_inst("XRP"), okx_inst("OLD", state="suspend"),
           okx_inst("INV", ctype="inverse"), okx_inst("SETL", settle="USDC"), okx_inst("LOW", lever="5", max_mkt="7"),
           {**okx_inst("NOCAT"), "instCategory": None}, {**okx_inst("SPOT"), "instId": "SPOT-USDT"}]
    uni = build_universe(ins, [{"market": "KRW-XRP"}, {"market": "BTC-AAA"}])
    assert sorted(uni) == ["AAA", "LOW"]
    assert uni["LOW"].max_lever == 5 and uni["LOW"].max_mkt_sz == 7 and uni["AAA"].ct == 10


# ── sizing ────────────────────────────────────────────────────────────────
def spec(coin, *, ct="10", lot="1", min_sz="1", max_lever=20, max_mkt="0") -> Spec:
    return Spec(f"{coin}-USDT-SWAP", coin, D(ct), D(lot), D(min_sz), max_lever, D(max_mkt))


def test_sizing_is_exposure_times_equity_split_equally():
    a, b = spec("AAA", ct="10"), spec("BBB", ct="1", max_lever=5)
    plan = size_event([a, b], {a.inst: D("1.0"), b.inst: D("2.0")}, 50.0, 50.0, exposure=3.0, iso_lever=10,
                      margin_buffer=5.0)
    assert plan.target == 150 and plan.scale == 1
    la, lb = plan.legs
    # 75 USDT each, sized at the quote + 3% (the most the market IOC can pay inside OKX's price band)
    assert (la.sz, la.lever, la.notional, la.margin) == (D(7), 10, 70.0, 7.0)           # 75 / 10.3 → 7 of 10
    assert (lb.sz, lb.lever, lb.notional) == (D(36), 5, 72.0) and abs(lb.margin - 14.4) < 1e-9   # 75 / 2.06 → 36
    assert plan.notional_max <= 150 and abs(la.notional_max - 72.1) < 1e-9
    one = size_event([a], {a.inst: D("1.0")}, 50.0, 50.0, exposure=2.0, iso_lever=10, margin_buffer=5.0)
    assert one.target == 100 and one.legs[0].sz == 9


def test_sizing_shrinks_every_leg_to_fit_the_free_margin():
    a, b = spec("AAA", ct="10"), spec("BBB", ct="1", max_lever=5)
    plan = size_event([a, b], {a.inst: D("1.0"), b.inst: D("2.0")}, 50.0, 15.0, exposure=3.0, iso_lever=10,
                      margin_buffer=5.0)
    assert abs(plan.scale - 10 / 22.5) < 1e-12 and any("shrunk" in n for n in plan.notes)
    assert [x.sz for x in plan.legs] == [D(3), D(16)] and plan.margin <= 10 + 1e-9
    none = size_event([a], {a.inst: D("1.0")}, 50.0, 5.0, exposure=3.0, iso_lever=10, margin_buffer=5.0)
    assert none.legs == () and "no free margin" in none.notes[0]


def test_sizing_hard_caps_hold_whatever_the_inputs():
    c = spec("CCC", ct="1", max_lever=3)
    plan = size_event([c], {c.inst: D("1.0")}, 1000.0, 1000.0, exposure=9.0, iso_lever=50, margin_buffer=5.0)
    assert plan.target == C.MAX_EVENT_NOTIONAL                         # 5 × 1000 capped at 300
    # 300 at 3x = 100 margin > 60 → shrunk to 180 USDT → 174 contracts at 1.03
    assert plan.legs[0].lever == 3 and plan.notional == 174 and C.MAX_EVENT_MARGIN - 0.5 < plan.margin_max <= 60
    big = spec("DDD", ct="1", max_mkt="50")
    capped = size_event([big], {big.inst: D("1.0")}, 50.0, 50.0, exposure=3.0, iso_lever=10, margin_buffer=5.0)
    assert capped.legs[0].sz == 50 and any("largest market order" in n for n in capped.notes)


def test_max_leverage_clamps_isolated_leverage():
    assert lever_for(spec("A", max_lever=5), 10) == 5
    assert lever_for(spec("A", max_lever=20), 10) == 10
    assert lever_for(spec("A", max_lever=20), 3) == 3
    assert lever_for(spec("A", max_lever=100), 99) == C.MAX_ISO_LEVER


def test_a_leg_below_one_minimum_order_is_dropped():
    a, b = spec("AAA", ct="100"), spec("BBB", ct="1")
    plan = size_event([a, b], {a.inst: D("1.0"), b.inst: D("1.0")}, 50.0, 50.0, exposure=3.0, iso_lever=10,
                      margin_buffer=5.0)
    assert [x.spec.coin for x in plan.legs] == ["BBB"] and any("below one minimum order" in n for n in plan.notes)


def test_daily_stop_is_a_share_of_the_days_starting_equity():
    assert not daily_stopped(-14.9, 50.0, 0.30)
    assert daily_stopped(-15.0, 50.0, 0.30)
    assert daily_stopped(-15.0, 50.0, 0.90)                       # the config cannot loosen it beyond 30%
    assert not daily_stopped(-100.0, 0.0, 0.30)


def test_trailing_exit_from_the_highest_trade_after_the_fill():
    t = Trail(0.03, 1.0, since_ms=1000)
    assert not t.on_trade(5.0, 999)                              # before the fill: ignored
    assert not t.on_trade(1.2, 1001) and t.high == 1.2
    assert not t.on_trade(1.165, 1002)
    assert t.on_trade(1.164, 1003)                               # 1.2 × 0.97 = 1.164
    with pytest.raises(ValueError):
        Trail(0.01, 1.0, 0)
    assert backstop_ratio(0.03) == 0.05 and backstop_ratio(0.08) == 0.10


def test_client_order_ids_are_okx_safe():
    x = cl_id("LST", "E", int(T0 * 1000), 7)
    assert x.isalnum() and len(x) <= 32 and x.startswith("LSTE")


# ── the exchange client ───────────────────────────────────────────────────
def okx_client(reply=None, cfg=None, demo=False, seen=None):
    def handler(req: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append((req.method, req.url.path, json.loads(req.content) if req.content else None, dict(req.headers)))
        if req.url.path == "/api/v5/account/config":
            base = {"perm": "read_only,trade", "acctLv": "2", "posMode": "net_mode", "ip": "192.0.2.4",
                    "ctIsoMode": "automatic", "mgnIsoMode": "auto_transfers_ccy", "autoLoan": False}
            return httpx.Response(200, json={"code": "0", "data": [{**base, **(cfg or {})}]})
        if req.url.path == "/api/v5/trade/order-algo":
            return httpx.Response(200, json={"code": "0", "data": [{"algoId": "777", "sCode": "0"}]})
        return httpx.Response(200, json=reply or {"code": "0", "data": [{"sCode": "0"}]})
    return OkxListing(demo=demo, key="KEYZZ", secret="SECRETZZ", passphrase="PASSZZ",
                      http=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


def test_client_keys_live_demo_and_hidden(monkeypatch):
    for n in ("MM_PERP_API_KEY", "MM_PERP_SECRET_KEY", "MM_PERP_PASSPHRASE", "MM_PERP_DEMO", "MM_REAL_API_KEY",
              "MM_REAL_SECRET_KEY", "MM_REAL_PASSPHRASE"):
        monkeypatch.delenv(n, raising=False)
    with pytest.raises(TradeError, match="MM_PERP_API_KEY"):
        OkxListing(demo=False)
    for k in ("MM_REAL_API_KEY", "MM_REAL_SECRET_KEY", "MM_REAL_PASSPHRASE"):
        monkeypatch.setenv(k, "D")
    assert OkxListing(demo=True).demo is True                     # demo uses the demo-trading keys
    for k in ("MM_PERP_API_KEY", "MM_PERP_SECRET_KEY", "MM_PERP_PASSPHRASE"):
        monkeypatch.setenv(k, "KEYZZ")
    live = OkxListing(demo=False)
    assert "KEYZZ" not in repr(live) and live.demo is False
    monkeypatch.setenv("MM_PERP_DEMO", "1")
    with pytest.raises(TradeError, match="MM_PERP_DEMO"):
        OkxListing(demo=False)


def test_client_allow_lists_and_order_bodies():
    async def go():
        seen = []
        x = okx_client(seen=seen)
        with pytest.raises(PermissionError):
            await x._request("POST", "/api/v5/asset/withdrawal", body={})
        with pytest.raises(PermissionError):
            await x._request("POST", "/api/v5/account/set-position-mode", body={})
        with pytest.raises(PermissionError):
            await x._request("GET", "/api/v5/trade/orders-algo-history")
        for bad in ("BTC-USDT-SWAP", "ETH-USDT-SWAP", "AAA-USDT", "AAA-USD-SWAP"):
            with pytest.raises(PermissionError):
                await x.buy(bad, D(1), "LSTE1")
        with pytest.raises(PermissionError):
            await x.set_leverage("AAA-USDT-SWAP", 11)
        with pytest.raises(PermissionError):
            await x.backstop("AAA-USDT-SWAP", D(3), 0.2, "LSTB1")
        assert not seen                                           # nothing left the process
        await x.buy("AAA-USDT-SWAP", D(15), "LSTE1")
        await x.set_leverage("AAA-USDT-SWAP", 10)
        await x.close("AAA-USDT-SWAP", "LSTX1")
        assert await x.backstop("AAA-USDT-SWAP", D(15), 0.05, "LSTB1") == "777"
        await x.cancel_backstops("AAA-USDT-SWAP", ["777"])
        bodies = {p: b for m, p, b, _ in seen if m == "POST"}
        assert bodies["/api/v5/trade/order"] == {"instId": "AAA-USDT-SWAP", "tdMode": "isolated", "side": "buy",
                                                  "ordType": "optimal_limit_ioc", "sz": "15", "clOrdId": "LSTE1"}
        assert bodies["/api/v5/account/set-leverage"] == {"instId": "AAA-USDT-SWAP", "lever": "10", "mgnMode": "isolated"}
        assert bodies["/api/v5/trade/close-position"] == {"instId": "AAA-USDT-SWAP", "mgnMode": "isolated",
                                                          "autoCxl": True, "clOrdId": "LSTX1"}
        assert bodies["/api/v5/trade/order-algo"] == {"instId": "AAA-USDT-SWAP", "tdMode": "isolated", "side": "sell",
                                                      "ordType": "move_order_stop", "sz": "15", "callbackRatio": "0.05",
                                                      "reduceOnly": True, "algoClOrdId": "LSTB1"}
        assert bodies["/api/v5/trade/cancel-algos"] == [{"algoId": "777", "instId": "AAA-USDT-SWAP"}]
        assert all("x-simulated-trading" not in h for _, _, _, h in seen)
        seen.clear()
        d = okx_client(demo=True, seen=seen)
        await d.ping()
        assert seen[0][3].get("x-simulated-trading") == "1"
    asyncio.run(go())


@pytest.mark.parametrize("cfg, demo, why", [
    ({"perm": "read_only,trade,withdraw"}, False, "can withdraw"),
    ({"perm": "read_only"}, False, "cannot trade"),
    ({"ip": ""}, False, "not bound to an IP"),
    ({"acctLv": "3"}, False, "acctLv=3"),
    ({"acctLv": "1"}, True, "acctLv=1"),
    ({"posMode": "long_short_mode"}, False, "net"),
])
def test_client_refuses_unsafe_keys_and_accounts(cfg, demo, why):
    with pytest.raises(TradeError, match=why):
        asyncio.run(okx_client(cfg=cfg, demo=demo).check())


def test_client_reports_the_isolated_margin_setting_without_changing_it():
    seen = []
    acct = asyncio.run(okx_client(seen=seen).check())
    assert acct["ct_iso_mode"] == "automatic" and acct["mgn_iso_mode"] == "auto_transfers_ccy"
    assert [m for m, *_ in seen] == ["GET"]
    assert asyncio.run(okx_client(cfg={"ip": "", "acctLv": "3"}, demo=True).check())["demo"] is True


# ── the service: paper ────────────────────────────────────────────────────
def test_paper_entry_trails_and_exits_on_public_trades(tmp_path):
    async def go():
        clock = Clock()
        f = Follower(make_cfg(tmp_path), mode="paper", public=FakePublic(), clock=clock, sleep=nosleep)
        await f.start()
        quote(f, "AAA-USDT-SWAP", 1.0)
        trade(f, "AAA-USDT-SWAP", 1.01, T0, "buy")                 # the first buy at/after the order: paper fill
        f.on_seen_line(tg_line(["AAA", "BTC"], seen_s=T0 - 0.02))
        await f.drain()
        p = f.pos["AAA-USDT-SWAP"]
        assert p.entry_px == 1.01 and p.lever == 10 and p.sz == 14        # E 50 × 3 = 150 USDT at ask 1.0 × 1.03 → 14
        for px, dt_ in ((1.2, 1), (1.3, 2), (1.27, 3)):
            trade(f, "AAA-USDT-SWAP", px, T0 + dt_, "buy")
        assert "AAA-USDT-SWAP" in f.pos and f.pos["AAA-USDT-SWAP"].trail.high == 1.3
        trade(f, "AAA-USDT-SWAP", 1.26, T0 + 4, "sell")             # 1.3 × 0.97 = 1.261
        await f.drain()
        assert not f.pos
        v = View.of(f.L)
        close = v.closed[-1]
        assert close["reason"] == "trail" and close["exit_px"] == 1.26
        gross = (1.26 - 1.01) * 14 * 10
        assert abs(close["pnl"] - (gross - 0.0005 * 14 * 10 * (1.01 + 1.26))) < 1e-9
        enter = [e for e in f.L.rows("events.jsonl") if e["kind"] == "enter"][0]
        assert enter["coinset"] == ["AAA", "BTC"] and any("BTC: never traded here" in d for d in enter["dropped"])
        assert (tmp_path / "listing" / "paper" / "trades.jsonl").exists()
        assert not (tmp_path / "listing" / "trades.jsonl").exists()   # paper never writes the live ledger
    asyncio.run(go())


def test_gates_stop_file_stale_duplicate_and_event_cap(tmp_path):
    async def go():
        clock = Clock()
        cfg = make_cfg(tmp_path, max_events_day=2)
        f = Follower(cfg, mode="paper", public=FakePublic(), clock=clock, sleep=nosleep)
        await f.start()
        for c in ("AAA", "BBB", "CCC", "DDD"):
            quote(f, f"{c}-USDT-SWAP", 1.0)
            trade(f, f"{c}-USDT-SWAP", 1.0, T0 + 0.5, "buy")
        cfg.root.joinpath("STOP").write_text("x")
        f.on_seen_line(tg_line(["AAA"], rid="r1"))
        await f.drain()
        cfg.root.joinpath("STOP").unlink()
        f.on_seen_line(tg_line(["AAA"], rid="r2", seen_s=T0 - 20))      # read 20 s late
        f.on_seen_line(tg_line(["AAA"], rid="r3"))
        await f.drain()
        f.on_seen_line(tg_line(["AAA"], rid="r4", key="clw"))            # same coin set again
        f.on_seen_line(tg_line(["BBB"], rid="r5"))
        await f.drain()
        f.on_seen_line(tg_line(["CCC"], rid="r6"))                       # third event today, cap 2
        await f.drain()
        skips = [e["reason"] for e in f.L.rows("events.jsonl") if e["kind"] == "skip"]
        assert skips[0] == "STOP file" and "read 20.0 s after" in skips[1]
        assert "entered in the last 24 h" in skips[2] and "2 events today already" in skips[3]
        assert sorted(f.pos) == ["AAA-USDT-SWAP", "BBB-USDT-SWAP"]
    asyncio.run(go())


def test_daily_stop_blocks_entries_until_the_next_utc_day(tmp_path):
    async def go():
        clock = Clock()
        cfg = make_cfg(tmp_path)
        L = Ledger(cfg.root / "paper", clock)
        L.event("day_start", day=day_of(T0 * 1000), equity=50.0)
        L.trade("close", tid="x", inst="ZZZ-USDT-SWAP", pnl=-15.0)       # −30% of the day's starting equity
        f = Follower(cfg, mode="paper", public=FakePublic(), clock=clock, sleep=nosleep)
        await f.start()
        f.on_seen_line(tg_line(["AAA"], rid="r1"))
        await f.drain()
        assert "daily stop" in [e for e in f.L.rows("events.jsonl") if e["kind"] == "skip"][-1]["reason"]
        nxt = (day_of(T0 * 1000) + 1) * 86_400 + 60.0
        clock.t = nxt
        quote(f, "AAA-USDT-SWAP", 1.0)
        trade(f, "AAA-USDT-SWAP", 1.0, nxt, "buy")
        f.on_seen_line(tg_line(["AAA"], rid="r2", seen_s=nxt))
        await f.drain()
        assert "AAA-USDT-SWAP" in f.pos
        # E for sizing includes the realised loss: (50 − 15) × 3 = 105 USDT → 10 contracts of 10 at 1.0
        assert f.pos["AAA-USDT-SWAP"].sz == 10
    asyncio.run(go())


def test_max_hold_exit_and_restart_replay_of_a_recent_signal(tmp_path):
    async def go():
        clock = Clock()
        cfg = make_cfg(tmp_path)
        cfg.ann.mkdir(parents=True)
        (cfg.ann / "seen.jsonl").write_text(tg_line(["DDD"], seen_s=T0 - 60, rid="old") + "\n"
                                            + tg_line(["AAA"], seen_s=T0 - 1, rid="new") + "\n")
        f = Follower(cfg, mode="paper", public=FakePublic(), clock=clock, sleep=nosleep)
        await f.start()
        quote(f, "AAA-USDT-SWAP", 1.0)
        trade(f, "AAA-USDT-SWAP", 1.0, T0, "buy")
        f._start_offset(cfg.ann / "seen.jsonl", True)                  # what tail_loop does first
        await f.drain()
        assert list(f.pos) == ["AAA-USDT-SWAP"]                        # the 60 s old one is not replayed
        clock.t = T0 + 601
        trade(f, "AAA-USDT-SWAP", 1.02, T0 + 601, "sell")
        await f.tick()
        await f.drain()
        assert not f.pos and View.of(f.L).closed[-1]["reason"] == "max_hold"
    asyncio.run(go())


def test_a_restart_keeps_the_24h_coin_set_dedupe_and_the_day_count(tmp_path):
    async def go():
        clock = Clock()
        cfg = make_cfg(tmp_path)
        f = Follower(cfg, mode="paper", public=FakePublic(), clock=clock, sleep=nosleep)
        await f.start()
        quote(f, "AAA-USDT-SWAP", 1.0)
        trade(f, "AAA-USDT-SWAP", 1.0, T0, "buy")
        f.on_seen_line(tg_line(["AAA"], rid="r1"))
        await f.drain()
        assert "AAA-USDT-SWAP" in f.pos
        clock.t = T0 + 3600
        g = Follower(cfg, mode="paper", public=FakePublic(), clock=clock, sleep=nosleep)
        await g.start()
        assert g.view.events_by_day[day_of(T0 * 1000)] == 1
        g.on_seen_line(tg_line(["AAA"], rid="r2", seen_s=T0 + 3600, key="clw"))
        await g.drain()
        assert "entered in the last 24 h" in [e for e in g.L.rows("events.jsonl") if e["kind"] == "skip"][-1]["reason"]
    asyncio.run(go())


def test_the_notice_body_giving_no_krw_market_exits(tmp_path):
    async def go():
        clock = Clock()
        f = Follower(make_cfg(tmp_path), mode="paper", public=FakePublic(), clock=clock, sleep=nosleep)
        await f.start()
        for c in ("AAA", "BBB"):
            quote(f, f"{c}-USDT-SWAP", 1.0)
            trade(f, f"{c}-USDT-SWAP", 1.0, T0, "buy")
        f.on_seen_line(tg_line(["AAA", "BBB"]))
        await f.drain()
        assert sorted(f.pos) == ["AAA-USDT-SWAP", "BBB-USDT-SWAP"]
        trade(f, "BBB-USDT-SWAP", 1.0, T0 + 2, "sell")
        trade(f, "AAA-USDT-SWAP", 1.0, T0 + 2, "sell")
        f.on_rec_line(json.dumps({"type": "open_times", "id": 5001, "times": {
            "AAA": {"t_o": 1, "src": "table", "markets": "BTC, USDT"},
            "BBB": {"t_o": 1, "src": "table", "markets": "KRW, BTC, USDT"}}}))
        await f.drain()
        assert list(f.pos) == ["BBB-USDT-SWAP"] and View.of(f.L).closed[-1]["reason"] == "no_krw_market"
    asyncio.run(go())


# ── the service: live, with the exchange-side backstop ────────────────────
def test_live_entry_places_a_backstop_and_a_btc_usdt_only_notice_closes_then_cancels_it(tmp_path):
    async def go():
        clock = Clock()
        x = FakeOkx(fill_px=1.0, exit_px=1.04)
        f = Follower(make_cfg(tmp_path), mode="live", exch=x, public=FakePublic(), clock=clock, sleep=nosleep)
        await f.start()
        quote(f, "AAA-USDT-SWAP", 1.0)
        f.on_seen_line(tg_line(["AAA"], seen_s=T0 - 0.01))
        await f.drain()
        p = f.pos["AAA-USDT-SWAP"]
        # E 50, exposure 3 → 150 USDT at ask 1.0 × 1.03 → 14 contracts of 10; 10x → 14 margin ≤ availEq 40 − 5
        assert p.sz == 14 and p.lever == 10 and abs(p.margin - 14) < 1e-9
        names = x.names()
        assert names.index("set_leverage") < names.index("buy") < names.index("backstop")
        bs = [c for c in x.calls if c[0] == "backstop"][0]
        assert bs[1:4] == ("AAA-USDT-SWAP", D(14), 0.05) and p.algo_ids == ["A1"]
        assert x.algos[0]["reduce_only"] and x.algos[0]["side"] == "sell"
        # Upbit's own record 4 s later: BTC / USDT markets only → out
        clock.t = T0 + 4
        f.on_seen_line(poll_line("[거래] 에이(AAA) 신규 거래지원 안내 (BTC, USDT 마켓)", seen_s=T0 + 4))
        await f.drain()
        assert not f.pos and not x.pos and not x.algos
        names = x.names()
        i_close, i_cancel = names.index("close"), names.index("cancel")
        assert i_close < i_cancel and "positions" in names[i_cancel:]          # close, cancel, then check flat
        c = View.of(f.L).closed[-1]
        assert c["reason"] == "not_krw" and c["exit_px"] == 1.04 and c["how"] == "close orders"
        assert abs(c["pnl"] - ((1.04 - 1.0) * 140 - 0.0005 * 140 * (1.0 + 1.04))) < 1e-9
        assert [e["kind"] for e in f.L.rows("events.jsonl") if e["kind"] == "confirm"] == ["confirm"]
    asyncio.run(go())


def test_live_exit_retries_until_flat_and_rearms_the_backstop_meanwhile(tmp_path):
    async def go():
        clock = Clock()
        x = FakeOkx(closes_needed=2, lever={"AAA-USDT-SWAP": 10.0})
        f = Follower(make_cfg(tmp_path), mode="live", exch=x, public=FakePublic(), clock=clock, sleep=nosleep)
        await f.start()
        await f.verify_leverage(["AAA-USDT-SWAP"])
        quote(f, "AAA-USDT-SWAP", 1.0)
        f.on_seen_line(tg_line(["AAA"]))
        await f.drain()
        assert "set_leverage" not in x.names()                       # verified 10x already: no extra request
        trade(f, "AAA-USDT-SWAP", 1.2, T0 + 1, "buy")
        trade(f, "AAA-USDT-SWAP", 1.15, T0 + 2, "sell")              # 1.2 × 0.97 = 1.164 → exit
        await f.drain()
        assert not f.pos and not x.pos
        names = x.names()
        assert names.count("close") == 2 and names.count("backstop") == 2 and names.count("cancel") == 2
        assert not x.algos                                           # the re-armed backstop was cancelled too
    asyncio.run(go())


def test_a_failing_exit_backs_off_instead_of_hammering_the_close_endpoint(tmp_path):
    async def go():
        clock = Clock()
        x = FakeOkx(closes_needed=10**6)                             # close-position never takes
        f = Follower(make_cfg(tmp_path), mode="live", exch=x, public=FakePublic(), clock=clock, sleep=nosleep)
        await f.start()
        quote(f, "AAA-USDT-SWAP", 1.0)
        f.on_seen_line(tg_line(["AAA"]))
        await f.drain()
        clock.t = T0 + 601
        await f.tick()
        await f.drain()
        assert x.names().count("close") == 5 and "AAA-USDT-SWAP" in f.pos and x.algos      # re-armed backstop
        for dt_ in (0.1, 0.2, 10, 29):
            clock.t = T0 + 601 + dt_
            await f.tick()
            await f.drain()
        assert x.names().count("close") == 5
        clock.t = T0 + 632
        await f.tick()
        await f.drain()
        assert x.names().count("close") == 10
        assert any(e["kind"] == "alert" and e["key"].startswith("exitfail") for e in f.L.rows("events.jsonl"))
    asyncio.run(go())


def test_reconcile_rearms_a_missing_backstop_and_blocks_foreign_positions(tmp_path):
    async def go():
        clock = Clock()
        cfg = make_cfg(tmp_path)
        L = Ledger(cfg.root, clock)
        L.trade("open", tid="e1-AAA-USDT-SWAP", inst="AAA-USDT-SWAP", coin="AAA", sz="15", entry_px=1.0,
                fill_ms=(T0 - 100) * 1000, lever=10, margin=15.0, event="e1", ct="10", entry_fee=-0.075,
                opened=T0 - 100, high=1.1)
        L.trade("backstop", tid="e1-AAA-USDT-SWAP", inst="AAA-USDT-SWAP", algo_id="gone-1", sz="15", ratio=0.05)
        pos = {"AAA-USDT-SWAP": {"pos": D(15), "avg_px": D(1), "c_time": int((T0 - 100) * 1000)},
               "BBB-USDT-SWAP": {"pos": D(3), "avg_px": D(2), "c_time": 0},          # opened by hand
               "BTC-USDT-SWAP": {"pos": D(-1), "avg_px": D(90000), "c_time": 0, "mgn_mode": "cross"}}
        x = FakeOkx(positions=pos)
        f = Follower(cfg, mode="live", exch=x, public=FakePublic(), clock=clock, sleep=nosleep)
        await f.start()
        p = f.pos["AAA-USDT-SWAP"]
        assert p.trail.high == 1.1 and p.sz == 15 and abs(p.deadline - (T0 - 100 + 600)) < 1e-9
        assert [c for c in x.calls if c[0] == "backstop"][0][1:4] == ("AAA-USDT-SWAP", D(15), 0.05)
        assert p.algo_ids == ["A1"]
        assert any(e["kind"] == "alert" and e["key"].startswith("rebackstop") for e in f.L.rows("events.jsonl"))
        assert f.blocked == {"BBB-USDT-SWAP"}                         # the trend program's BTC is not even looked at
        f.on_seen_line(tg_line(["BBB"]))
        await f.drain()
        skip = [e for e in f.L.rows("events.jsonl") if e["kind"] == "skip"][-1]
        assert "did not open" in skip["dropped"][0]
        # a second start with the backstop in place does not add another
        f2 = Follower(cfg, mode="live", exch=x, public=FakePublic(), clock=clock, sleep=nosleep)
        await f2.start()
        assert x.names().count("backstop") == 1 and f2.pos["AAA-USDT-SWAP"].algo_ids == ["A1"]
    asyncio.run(go())


def test_a_position_closed_by_the_backstop_is_booked_from_fills(tmp_path):
    async def go():
        clock = Clock()
        x = FakeOkx(fill_px=1.0)
        f = Follower(make_cfg(tmp_path), mode="live", exch=x, public=FakePublic(), clock=clock, sleep=nosleep)
        await f.start()
        quote(f, "AAA-USDT-SWAP", 1.0)
        f.on_seen_line(tg_line(["AAA"]))
        await f.drain()
        sz = x.pos.pop("AAA-USDT-SWAP")["pos"]                       # OKX's trailing stop sold everything
        x.algos.clear()
        x.fill_list.append({"inst": "AAA-USDT-SWAP", "side": "sell", "px": D("0.95"), "sz": sz, "fee": D("-0.07"),
                            "ts": x.t + 9000, "cl_id": "", "ord_id": "algo"})
        clock.t = T0 + 10
        await f.poll_positions()
        assert not f.pos
        c = View.of(f.L).closed[-1]
        assert c["reason"] == "gone" and c["how"] == "fills" and c["exit_px"] == 0.95
    asyncio.run(go())


def test_a_crash_between_order_and_ledger_is_adopted_on_restart(tmp_path):
    async def go():
        clock = Clock()
        cfg = make_cfg(tmp_path)
        L = Ledger(cfg.root, clock)
        L.order("entry_sent", cl="LSTEx1", inst="AAA-USDT-SWAP", sz="15", event="e9")
        x = FakeOkx(positions={"AAA-USDT-SWAP": {"pos": D(15), "avg_px": D("1.02"), "c_time": int(T0 * 1000)}})
        f = Follower(cfg, mode="live", exch=x, public=FakePublic(), clock=clock, sleep=nosleep)
        await f.start()
        assert f.pos["AAA-USDT-SWAP"].entry_px == 1.02 and "backstop" in x.names()
    asyncio.run(go())


def test_ledger_view_tracks_open_backstops_and_unfilled_entries(tmp_path):
    L = Ledger(tmp_path, Clock())
    L.order("entry_sent", cl="c1", inst="A-USDT-SWAP")
    L.order("entry_fill", cl="c1", inst="A-USDT-SWAP", fill_sz="0")
    L.order("entry_sent", cl="c2", inst="B-USDT-SWAP")
    L.trade("open", tid="t", inst="B-USDT-SWAP", sz="1", entry_px=1.0, algo_ids=[])
    L.trade("backstop", tid="t", inst="B-USDT-SWAP", algo_id="a1")
    L.trade("backstop", tid="t", inst="B-USDT-SWAP", algo_id="a2")
    L.trade("backstop_cancelled", tid="t", inst="B-USDT-SWAP", algo_ids=["a1"])
    v = View.of(L)
    assert not v.pending and v.open["B-USDT-SWAP"]["algo_ids"] == ["a2"]
    assert v.recent_inst("A-USDT-SWAP", T0) and not v.recent_inst("A-USDT-SWAP", T0 + 86_401)


def test_cli_stop_resume_and_status_without_network(tmp_path, capsys, monkeypatch):
    from moneymachine.listing.__main__ import main
    monkeypatch.chdir(tmp_path)                                      # no project .env in reach
    p = tmp_path / "c.toml"
    p.write_text(f'root = "{tmp_path / "root"}"\nann = "{tmp_path}"\nrec = ""\n')
    assert main(["stop", "--config", str(p)]) == 0 and (tmp_path / "root" / "STOP").exists()
    assert main(["resume", "--config", str(p)]) == 1
    assert main(["resume", "--yes", "--config", str(p)]) == 0 and not (tmp_path / "root" / "STOP").exists()
    assert main(["status", "--config", str(p)]) == 0
    assert "持仓：无" in capsys.readouterr().out


# ── the watcher fix the follower and the recorder rely on ─────────────────
def test_watcher_polling_record_keeps_kind_and_coins_when_the_channel_was_first(tmp_path):
    from moneymachine.mslab.ann_watch import Watch

    class Resp:
        headers: dict = {}

    async def go():
        w = Watch(str(tmp_path))
        w.okx_perps = set()                                          # no OKX perps -> no ticker REST call
        seen = time.time()
        await w.on_feed("clwtg", "UPBIT Listing Notice – $AAA, $BBB", ["AAA", "BBB"], seen,
                        {"kind_hint": "up_list_tg", "post": 7})
        n = {"id": 5001, "title": "[거래] 에이(AAA), 비(BBB) 신규 거래지원 안내 (KRW, BTC 마켓)",
             "first_listed_at": "2026-12-19T10:00:00+09:00", "listed_at": "2026-12-19T10:00:00+09:00"}
        await w.on_new("up_trade", n, seen + 4, Resp(), seen + 3.9)
        await w.okx.aclose()
        rows = [json.loads(x) for x in open(tmp_path / "seen.jsonl")]
        assert rows[0]["first_of_keys"] is True and rows[0]["kind"] == "up_list_tg"
        assert rows[1]["first_of_keys"] is False and rows[1]["kind"] == "up_list_krw"
        assert rows[1]["coins"] == ["AAA", "BBB"] and "okx" not in rows[1]
    asyncio.run(go())


def test_gate_refuses_late_signals_by_source(tmp_path):
    """Lateness limits from the decay history: 1.5 s after a relay's detection, 3 s after Upbit's stated second."""
    from moneymachine.listing.engine import Follower
    from moneymachine.listing.rules import Record
    now = 1_797_668_183.0
    f = Follower(make_cfg(tmp_path), mode="paper", public=FakePublic(), clock=lambda: now)

    def gate(stated, detected):
        return f._gate(Record("x", "k", "up_list_tg", ("GALA",), now * 1000, True, "", stated, detected), now)
    assert gate(None, now * 1000 - 1300) is None                       # the push path: well inside
    assert "1.80 s after the relay detected it (limit 1.5 s" in gate(None, now * 1000 - 1800)
    assert gate(now * 1000 - 2500, None) is None                       # a fast poll of Upbit's own list
    assert "4.50 s after Upbit's stated time (limit 3 s" in gate(now * 1000 - 4500, None)
    assert gate(None, None) is None                                    # no timestamp: only the age gate applies


def test_other_exchange_kinds_enter_only_when_a_config_names_them(tmp_path):
    """The live config (Upbit kinds) ignores Bithumb / Binance records; a config with rules.OTHER_KINDS enters on them,
    with each kind's own relay lateness limit, and ignores the Upbit kinds."""
    from moneymachine.listing.rules import OTHER_KINDS

    def line(coins, rid, kind, delay_s):
        return json.dumps({"key": "clwweb", "id": rid, "title": "x", "seen_ms": T0 * 1000, "first_of_keys": True,
                           "kind": kind, "coins": list(coins), "feed_detected_ms": T0 * 1000 - delay_s * 1000})

    async def run(cfg, lines):
        f = Follower(cfg, mode="paper", public=FakePublic(), clock=Clock(), sleep=nosleep)
        await f.start()
        for c in ("AAA", "BBB", "CCC", "DDD"):
            quote(f, f"{c}-USDT-SWAP", 1.0)
            trade(f, f"{c}-USDT-SWAP", 1.0, T0 + 0.5, "buy")
        for x in lines:
            f.on_seen_line(x)
        await f.drain()
        return f, [e["reason"] for e in f.L.rows("events.jsonl") if e["kind"] == "skip"]

    async def go():
        f, skips = await run(make_cfg(tmp_path / "live"), [line(["AAA"], "r1", "bt_list_tg", 0.3)])
        assert f.pos == {} and skips == []                                   # not an entry kind there: ignored
        cfg = make_cfg(tmp_path / "other", entry_kinds=OTHER_KINDS,
                       relay_delays={"bt_list_tg": 0.6, "bn_list_spot_tg": 0.8, "bn_list_perp_tg": 0.8})
        f, skips = await run(cfg, [line(["AAA"], "r1", "bt_list_tg", 0.9), line(["BBB"], "r2", "bn_list_perp_tg", 0.5),
                                   line(["CCC"], "r3", "up_list_tg", 0.3), line(["DDD"], "r4", "bn_list_spot_tg", 0.7)])
        assert sorted(f.pos) == ["BBB-USDT-SWAP", "DDD-USDT-SWAP"]
        f.on_seen_line(line(["BBB"], "r5", "up_list_other", 0.3))     # Upbit lists BBB on BTC: not this event's market
        await f.drain()
        assert sorted(f.pos) == ["BBB-USDT-SWAP", "DDD-USDT-SWAP"] and not any(p.exiting for p in f.pos.values())
        assert len(skips) == 1 and "0.90 s after the relay detected it (limit 0.6 s" in skips[0]
    asyncio.run(go())


def test_one_follower_on_all_sources_blocks_re_entry_per_exchange_and_skips_coins_upbit_listed(tmp_path):
    """All kinds in one follower (one position book on one account). A Bithumb trade on AAA does not block Upbit's
    later notice of AAA (2026: Upbit after Bithumb still moved BSB / DOS / RE), but blocks a second Bithumb notice of
    AAA for 24 h. Once Upbit lists BBB, another exchange's notice of BBB is not traded, also after a restart."""
    from moneymachine.listing.rules import ENTRY_KINDS, OTHER_KINDS

    def line(coins, rid, kind, at_s, delay_s=0.3):
        return json.dumps({"key": "clwweb", "id": rid, "title": "x", "seen_ms": at_s * 1000, "first_of_keys": True,
                           "kind": kind, "coins": list(coins), "feed_detected_ms": at_s * 1000 - delay_s * 1000})

    clock = Clock()
    cfg = make_cfg(tmp_path, entry_kinds=ENTRY_KINDS + OTHER_KINDS,
                   relay_delays={"bt_list_tg": 0.6, "bn_list_spot_tg": 0.8, "bn_list_perp_tg": 0.8})

    async def follower():
        f = Follower(cfg, mode="paper", public=FakePublic(), clock=clock, sleep=nosleep)
        await f.start()
        for c in ("AAA", "BBB"):
            quote(f, f"{c}-USDT-SWAP", 1.0)
            trade(f, f"{c}-USDT-SWAP", 1.0, clock() + 0.5, "buy")
        return f

    def skips(f):
        return [e["reason"] for e in f.L.rows("events.jsonl") if e["kind"] == "skip"]

    def feed(f, coin, rid, kind):
        x = line([coin], rid, kind, clock())
        with open(tmp_path / "ann" / "seen.jsonl", "a") as fh:
            fh.write(x + "\n")
        trade(f, f"{coin}-USDT-SWAP", 1.0, clock() + 0.1, "buy")
        f.on_seen_line(x)

    async def close(f, coin):
        trade(f, f"{coin}-USDT-SWAP", 1.0, clock() + 0.1, "sell")
        await f.exit(f.pos[f"{coin}-USDT-SWAP"], "test")
        await f.drain()

    async def go():
        f = await follower()
        feed(f, "AAA", "b1", "bt_list_tg")
        await f.drain()
        assert "AAA-USDT-SWAP" in f.pos
        await close(f, "AAA")
        assert "AAA-USDT-SWAP" not in f.pos
        clock.t += 3600                                          # Upbit lists AAA an hour later: entered
        feed(f, "AAA", "u1", "up_list_tg")
        await f.drain()
        assert "AAA-USDT-SWAP" in f.pos, skips(f)
        await close(f, "AAA")
        clock.t += 3600                                          # Bithumb again within 24 h of its own trade: not
        feed(f, "AAA", "b2", "bt_list_tg")
        await f.drain()
        assert "AAA-USDT-SWAP" not in f.pos and "entered in the last 24 h (bithumb notice)" in skips(f)[-1]
        feed(f, "BBB", "u2", "up_list_other")                  # Upbit lists BBB (BTC market; not an entry kind)
        clock.t += 600
        feed(f, "BBB", "n1", "bn_list_perp_tg")
        await f.drain()
        last = [e for e in f.L.rows("events.jsonl") if e["kind"] == "skip"][-1]
        assert "BBB-USDT-SWAP" not in f.pos and any("BBB: Upbit listed it 0.2 h ago" in d for d in last["dropped"])
        g = await follower()                                     # restart: the memory comes back from seen.jsonl
        assert "BBB" in g.upbit_listed and "AAA" in g.upbit_listed
        rows = [json.loads(x) for x in (cfg.root / "paper" / "orders.jsonl").read_text().splitlines()]
        assert [r["fam"] for r in rows if r["kind"] == "entry_sent"] == ["bithumb", "upbit"]
    (tmp_path / "ann").mkdir(exist_ok=True)
    asyncio.run(go())


def test_config_refuses_unknown_entry_kinds_and_loose_relay_limits(tmp_path):
    import pytest
    for kw in ({"entry_kinds": ("up_list_krw", "xx")}, {"entry_kinds": ()}, {"relay_delays": {"xx": 0.5}},
               {"relay_delays": {"bt_list_tg": 2.0}}):
        with pytest.raises(ValueError):
            make_cfg(tmp_path, **kw).validate()
    cfg = tmp_path / "o.toml"
    cfg.write_text('entry_kinds = ["bt_list_tg"]\n[relay_delays]\nbt_list_tg = 0.6\n')
    c = ListingConfig.load(cfg)
    assert c.entry_kinds == ("bt_list_tg",) and c.relay_delays == {"bt_list_tg": 0.6}


def test_gate_refuses_a_signal_dated_in_the_future(tmp_path):
    """A mis-scaled seen_ms (ns instead of ms, found in the server's paper test) must not pass the age check."""
    from moneymachine.listing.engine import Follower
    from moneymachine.listing.rules import Record
    f = Follower(make_cfg(tmp_path), mode="paper", public=FakePublic(), clock=lambda: 1_797_668_183.0)
    r = Record("x", "test", "up_list_tg", ("GALA",), 1_797_668_183.190317e9, True, "", None, None)
    assert "future" in (f._gate(r, 1_797_668_183.0) or "")


# ── the live self-test (the user runs it; here against a fake exchange) ─────
class FakeSelftestX:
    """Fills at once; the position shows only after the first read (OKX's position list lags a fill)."""
    def __init__(self, backstop_needs_position=False, autocxl_removes=False):
        self.pos, self.algos, self.orders, self.calls = Decimal(0), {}, {}, []
        self.reads_since_fill = 0
        self.needs_pos, self.autocxl = backstop_needs_position, autocxl_removes

    async def check(self):
        return {"acct_level": "2", "pos_mode": "net_mode"}

    async def positions(self, inst=None):
        self.reads_since_fill += 1
        shown = self.pos if self.reads_since_fill > 1 else Decimal(0)
        return [{"inst": "XRP-USDT-SWAP", "pos": shown}] if shown else []

    async def backstops(self, inst=None):
        return [{"algo_id": a, "reduce_only": True, "ratio": "0.05", "inst": inst} for a in self.algos]

    async def buy(self, inst, sz, cl):
        self.calls.append(("buy", inst, sz))
        self.pos, self.reads_since_fill = sz, 0
        from moneymachine.listing.exchange import Fill
        self.orders[cl] = Fill(cl, "filled", sz, Decimal("1.00"), Decimal("-0.0005"), 1, 1)

    async def order(self, inst, cl):
        return self.orders.get(cl)

    async def backstop(self, inst, sz, ratio, cl):
        from moneymachine.realtrade.exchange import TradeError
        if self.needs_pos and self.reads_since_fill < 2:
            raise TradeError("OKX error 1/51169: no position to reduce", "1", "51169")
        self.calls.append(("backstop", inst, sz, ratio))
        self.algos[f"A{len(self.algos)}"] = sz
        return f"A{len(self.algos) - 1}"

    async def close(self, inst, cl):
        from moneymachine.listing.exchange import Fill
        self.calls.append(("close", inst))
        self.orders[cl] = Fill(cl, "filled", self.pos, Decimal("1.01"), Decimal("-0.0005"), 2, 2)
        self.pos = Decimal(0)
        if self.autocxl:
            self.algos.clear()

    async def cancel_backstops(self, inst, ids):
        self.calls.append(("cancel", inst, tuple(ids)))
        for a in ids:
            self.algos.pop(a, None)


@pytest.mark.parametrize("needs_pos,autocxl", [(False, False), (True, True)])
def test_selftest_runs_the_order_path_and_leaves_nothing_behind(tmp_path, needs_pos, autocxl, capsys):
    from moneymachine.listing.selftest import run
    pub = FakePublic(coins=("AAA",), krw=("XRP",), extra=[okx_inst("XRP", ct="1")])
    x = FakeSelftestX(backstop_needs_position=needs_pos, autocxl_removes=autocxl)
    assert asyncio.run(run(x, pub, False, None, tmp_path / "s.jsonl")) == 0 and x.calls == []   # plan only
    rc = asyncio.run(run(x, pub, True, None, tmp_path / "s.jsonl"))
    out = capsys.readouterr().out
    assert rc == 0, out
    assert x.pos == 0 and not x.algos and [c[0] for c in x.calls][0] == "buy" and x.calls[0][1] == "XRP-USDT-SWAP"
    rows = [json.loads(line) for line in open(tmp_path / "s.jsonl")]
    assert rows[-1]["rc"] == 0 and rows[-1]["pnl"] is not None
    assert any(s["step"] == "backstop after close-position" and s["removed_by_okx"] is autocxl for s in rows[-1]["steps"])


def test_selftest_never_picks_a_perp_the_follower_trades():
    from moneymachine.listing.selftest import pick
    pub = FakePublic(coins=("AAA",), krw=(), extra=[])
    with pytest.raises(SystemExit):
        asyncio.run(pick(pub, "AAA-USDT-SWAP"))
