"""Combination forward trial on the OKX demo account: one short run every few minutes (systemd timer).

Rules: research/2026-12-15_组合前向试验登记.md, as pure functions in combo/rules.py. The run-once shape, the lock,
the order path (post-only at the touch, repriced, then IOC limit orders capped at ``taker_cap_bp`` through the
quote; never a market order), restart-safe order settlement, client order ids, the stop file and resume are the
trend account's (realtrade/trader.py), imported. What is new here:

- The account: spot coin balances are signed (negative = borrowed by the account's auto-borrow), perp positions are
  contracts in net mode, equity E = USDT equity (it includes the perps' unrealised PnL) + coins at the spot mid.
- One decision a day at 00:00 UTC: trend leg (S1 long side + S7 short side, banded) on 0.7 × E, carry leg (spot long
  N, perp short N, N = 0.1 × E, reset on the first decision and on the 1st of each month), net spot = trend + carry.
  The decision, with its carry quantities and target positions, is stored before the first order goes out; an
  interrupted run finishes towards it.
- Orders: risk-reducing legs first; every single order at most 25% of E (a larger leg goes out in pieces).
- Stops (§6): STOP file / halted flag = no new orders; margin ratio below 500% alerts, below 200% closes everything
  and halts; a 35% fall of NAV from its peak closes everything and halts; only ``resume`` clears a halt.
- Transfers: an equity change that prices, our own fills and fees do not explain (beyond funding-sized noise) is
  recorded as an external flow and taken out of NAV, never traded on.
- Shadow backtest (§4): for every executed day, a row with the backtest's return for that decision and the day's
  closes (S1, S7, S2 formulas and cost assumptions) next to the account's return over the same closes; the
  difference is the execution error. Idle-USDT lending is accrued in the same row, bookkeeping only.
"""
from __future__ import annotations

import json
import logging
import math
import time
import tomllib
from dataclasses import dataclass, fields
from decimal import Decimal
from pathlib import Path

import pandas as pd

from moneymachine.combo import rules as R
from moneymachine.combo.exchange import CCYS
from moneymachine.combo.rules import COINS, DAY, PERP, SPOT
from moneymachine.combo.watch import combo_fill_costs
from moneymachine.realtrade.exchange import ceil_to, floor_to
from moneymachine.realtrade.trader import Ledger, Trader

log = logging.getLogger(__name__)
PERPS, SPOTS = tuple(PERP.values()), tuple(SPOT.values())
HOUR = 3_600_000


@dataclass(frozen=True)
class ComboConfig:
    name: str = "CMB"                      # client order id prefix
    root: Path = Path("runs/real/combo")
    maker_wait_s: float = 240.0            # per leg (split evenly between a leg's pieces)
    reprice_s: float = 60.0
    poll_s: float = 5.0
    taker_cap_bp: float = 20.0
    taker_tries: int = 3
    max_delay_h: float = 6.0               # a decision later than this is recorded as missed
    dust_usdt: float = 20.0                # differences smaller than this are not traded
    max_day_frac: float = 2.5              # sanity cap: filled notional in a day, as a multiple of E
    fee_buffer: float = 0.002              # used by the shared order code when a buy is refused for balance
    flow_usdt: float = 50.0                # unexplained equity change above max(this, 0.5% of E) = a transfer
    shadow_wait_h: float = 30.0            # wait this long after a day ends for its funding / lending data

    @property
    def insts(self) -> tuple[str, ...]:
        return R.INSTS

    @classmethod
    def load(cls, path: str | Path) -> "ComboConfig":
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown keys in {path}: {sorted(unknown)}")
        if "root" in data:
            data["root"] = Path(data["root"])
        cfg = cls(**data)
        if not cfg.name.isalnum() or len(cfg.name) > 8:
            raise ValueError("name must be alphanumeric, at most 8 characters")
        if cfg.dust_usdt <= 0 or cfg.max_day_frac <= 0 or cfg.maker_wait_s < 0:
            raise ValueError("dust_usdt and max_day_frac must be positive, maker_wait_s not negative")
        return cfg


@dataclass
class CSnap:
    acct: dict           # exchange.account(): bal per ccy, mgn_ratio, total_eq …
    perp: dict           # perp inst -> {'pos' (contracts), 'mark', 'upl', 'avg'}
    foreign: list        # perp positions on other instruments
    quote: dict          # inst -> {'bid', 'ask'}
    mid: dict            # inst -> Decimal
    qty: dict            # coin -> net spot quantity (Decimal, negative = borrowed)
    mark: dict           # perp inst -> mark price (the mid when there is no position)
    ct: dict             # perp inst -> coin per contract
    equity: float        # USDT

    def perp_coins(self, c: str) -> Decimal:
        return self.perp[PERP[c]]["pos"] * self.ct[PERP[c]]

    def state(self) -> dict:
        """What the flow check and the daily marks need, JSON-ready."""
        return {"equity": self.equity, "qty": {c: str(self.qty[c]) for c in COINS},
                "perp": {c: str(self.perp_coins(c)) for c in COINS},
                "mid": {c: str(self.mid[SPOT[c]]) for c in COINS}, "mark": {c: str(self.mark[PERP[c]]) for c in COINS}}


class ComboLedger(Ledger):
    """The trend account's ledger (decisions, orders, events, equity, kv) plus the daily marks and shadow rows."""

    def __init__(self, path: Path | str):
        super().__init__(path)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS marks (t INTEGER PRIMARY KEY, ts REAL, equity REAL, units REAL, data TEXT);
            CREATE TABLE IF NOT EXISTS shadow (t INTEGER PRIMARY KEY, ts REAL, status TEXT, actual REAL, shadow REAL,
                gap REAL, lending_usdt REAL, data TEXT);
        """)
        self.db.commit()

    def mark(self, t: int):
        return self.db.execute("SELECT * FROM marks WHERE t=?", (t,)).fetchone()

    def shadow_rows(self) -> list:
        return self.db.execute("SELECT * FROM shadow ORDER BY t").fetchall()


class ComboTrader(Trader):
    def __init__(self, cfg: ComboConfig, exch, market, *, now=lambda: int(time.time() * 1000), sleep=time.sleep,
                 ledger: ComboLedger | None = None):
        self.cfg, self.x, self.market, self.now, self.sleep = cfg, exch, market, now, sleep
        if ledger is None:
            cfg.root.mkdir(parents=True, exist_ok=True)
            ledger = ComboLedger(cfg.root / "ledger.sqlite")
        self.L = ledger
        self._specs: dict[str, dict] = {}
        self.nav = self.peak = 1.0

    # ── account view ─────────────────────────────────────────────────────
    def snapshot(self) -> CSnap:
        acct = self.x.account()
        pz = self.x.positions()
        quote = {i: self.x.ticker(i) for i in R.INSTS}
        mid = {i: (q["bid"] + q["ask"]) / 2 for i, q in quote.items()}
        ct = {i: self.spec(i)["ct"] for i in PERPS}
        mark = {i: (pz["perp"][i]["mark"] if pz["perp"][i]["pos"] != 0 and pz["perp"][i]["mark"] > 0 else mid[i]) for i in PERPS}
        bal = acct["bal"]
        equity = float(bal["USDT"]["eq"]) + sum(float(bal[c]["eq"] * mid[SPOT[c]]) for c in COINS)
        return CSnap(acct, pz["perp"], list(pz.get("foreign", [])), quote, mid, {c: bal[c]["eq"] for c in COINS},
                     mark, ct, equity)

    def _throttled(self, level: str, kind: str, msg: str, hours: float = 24.0) -> None:
        """An event at most once per ``hours`` for a condition that is checked every run."""
        last = self.L.get(f"last_event:{kind}")
        if last is None or time.time() - float(last) > hours * 3600:
            self.L.event(level, kind, msg)
            self.L.set(f"last_event:{kind}", time.time())

    # ── one run ──────────────────────────────────────────────────────────
    def _run(self) -> str:
        for w in (self.x.check() or {}).get("warnings", []):
            log.debug(w)                                         # journal only: not an alert, not every 5 minutes
        if self.L.get("ct") is None:
            self.L.set("ct", {i: str(self.spec(i)["ct"]) for i in PERPS})
        self._settle_open_orders()
        snap = self.snapshot()
        self._account(snap)
        now = self.now()
        self._mark(now - now % DAY, snap)
        self._look_around(snap)
        mr = snap.acct.get("mgn_ratio")
        if mr is not None and R.MARGIN_STOP <= mr < R.MARGIN_ALERT:
            self._throttled("crit", "margin_low", f"account margin ratio {mr:.0%} is below {R.MARGIN_ALERT:.0%}")
        if self.stopped:
            if mr is not None and mr < R.MARGIN_STOP:
                self._throttled("crit", "margin_stop_blocked", f"account margin ratio {mr:.0%} is below "
                                f"{R.MARGIN_STOP:.0%}, but the STOP file / halt blocks every order: close positions by hand "
                                "or run 'flatten --yes'", hours=1)
            out = "stopped"
        elif mr is not None and mr < R.MARGIN_STOP:
            self.L.event("crit", "margin_stop", f"account margin ratio {mr:.0%} is below {R.MARGIN_STOP:.0%}: "
                         "closing every position and halting")
            out, snap = self._halt_and_flatten()
        elif 1 - self.nav / self.peak >= R.DD_STOP:
            self.L.event("crit", "drawdown_stop", f"NAV {self.nav:.4f} is {1 - self.nav / self.peak:.1%} below its peak "
                         f"{self.peak:.4f}: closing every position and halting")
            out, snap = self._halt_and_flatten()
        else:
            out, snap = self._decide(snap)
        try:
            self._shadow_pending()
        except Exception as e:  # noqa: BLE001 — the bookkeeping must never block trading or the stops
            self._throttled("warn", "shadow_failed", f"shadow backtest row not written: {type(e).__name__}: {e}")
        self._remember(snap)
        return out

    def _halt_and_flatten(self) -> tuple[str, CSnap]:
        self.L.set("halted", True)
        self._flatten()
        return "halted", self.snapshot()

    def _remember(self, snap: CSnap) -> None:
        self.L.set("last", {"ts": time.time(), **snap.state()})

    def _look_around(self, snap: CSnap) -> None:
        """Positions this program does not trade, and assets outside USDT / BTC / ETH: reported, never touched."""
        seen = set(self.L.get("foreign_positions", []))
        for i in snap.foreign:
            if i not in seen:
                seen.add(i)
                self.L.event("warn", "foreign_position", f"an open position on {i} was not opened by this program")
        self.L.set("foreign_positions", sorted(seen))
        other = snap.acct.get("total_eq", 0.0) - snap.equity
        if snap.equity > 0 and abs(other) > 0.02 * snap.equity:
            self._throttled("warn", "other_assets", f"OKX's total equity {snap.acct.get('total_eq', 0.0):,.2f} USD differs "
                            f"from USDT + BTC + ETH ({snap.equity:,.2f} USDT) by {other:+,.2f}: other currencies in the "
                            "account are not part of E")

    # ── NAV, transfers, daily marks ──────────────────────────────────────
    def _fill_value(self, since: float, snap: CSnap) -> float:
        """Equity change our own fills (and their fees) explain, for orders created after ``since``: each fill is
        worth its quantity times (price now − fill price)."""
        out = Decimal(0)
        for o in self.L.orders("created > ?", (since,)):
            fill, px = Decimal(o["fill_sz"]), Decimal(o["avg_px"])
            if fill == 0:
                continue
            inst, sign = o["inst"], (1 if o["side"] == "buy" else -1)
            coin = R.COIN_OF[inst]
            if inst in PERPS:
                price, coins = snap.mark[inst], fill * snap.ct[inst]
            else:
                price, coins = snap.mid[inst], fill
            out += sign * coins * (price - px)
            if o["fee_ccy"] == coin:
                out += Decimal(o["fee"]) * snap.mid[SPOT[coin]]
            elif o["fee_ccy"]:
                out += Decimal(o["fee"])
        return float(out)

    def _account(self, snap: CSnap) -> None:
        last, units = self.L.get("last"), self.L.get("units")
        ext = 0.0
        if last is not None:
            expected = float(last["equity"]) + self._fill_value(last["ts"], snap)
            for c in COINS:
                expected += float(Decimal(last["qty"][c]) * (snap.mid[SPOT[c]] - Decimal(last["mid"][c])))
                expected += float(Decimal(last["perp"][c]) * (snap.mark[PERP[c]] - Decimal(last["mark"][c])))
            ext = snap.equity - expected
        before = snap.equity - ext
        threshold = max(self.cfg.flow_usdt, 0.005 * abs(snap.equity))
        if units is None or units <= 0 or before < 1.0:
            units, self.peak = (snap.equity if snap.equity > 0 else 1.0), 1.0          # (re)start at NAV 1
            if last is not None and abs(ext) > threshold:
                self.L.event("warn", "external_flow", f"{ext:+.2f} USDT moved in or out of the account; NAV restarted at 1")
        else:
            self.peak = float(self.L.get("peak", 1.0))
            if abs(ext) > threshold:
                units += ext / (before / units)
                self.L.event("warn", "external_flow", f"{ext:+.2f} USDT of equity change is not explained by prices, "
                             "this program's fills or fees (a transfer?); NAV adjusted, nothing traded")
        self.nav = snap.equity / units if snap.equity > 0 else 1.0
        self.peak = max(self.peak, self.nav)
        self.L.set("units", units)
        self.L.set("peak", self.peak)
        st = snap.state()
        detail = {k: st[k] for k in ("qty", "perp", "mid", "mark")} | {
            "mgn_ratio": snap.acct.get("mgn_ratio"), "total_eq_usd": snap.acct.get("total_eq"),
            "liab": {c: str(snap.acct["bal"][c]["liab"]) for c in CCYS},
            "w": {c: (float(snap.qty[c] * snap.mid[SPOT[c]]) / snap.equity if snap.equity > 0 else 0.0) for c in COINS},
            "w_perp": {c: (float(snap.perp_coins(c) * snap.mark[PERP[c]]) / snap.equity if snap.equity > 0 else 0.0)
                       for c in COINS}}
        self.L.db.execute("INSERT INTO equity VALUES (?,?,?,?,?)",
                          (time.time(), snap.equity, self.nav, float(snap.acct["bal"]["USDT"]["eq"]), json.dumps(detail)))
        self.L.db.commit()

    def _mark(self, t: int, snap: CSnap) -> None:
        """The day's first view of the account, before that day's orders: the start of its daily return."""
        if self.L.mark(t) is None:
            self.L.db.execute("INSERT INTO marks VALUES (?,?,?,?,?)",
                              (t, time.time(), snap.equity, float(self.L.get("units", 1.0)), json.dumps(snap.state())))
            self.L.db.commit()

    # ── decision ─────────────────────────────────────────────────────────
    def plan(self, t: int, snap: CSnap, mkt: dict) -> dict:
        """Targets for decision time t from the account as it is: trend weights (rules.trend_targets), carry
        quantities (kept, or reset to 0.1 × E), and the resulting net spot quantity and perp contracts per coin."""
        E = snap.equity
        if E <= 0:
            raise RuntimeError(f"equity {E:.2f}: nothing to trade")
        old = self.L.get("carry")
        qs_before = {c: (float(old["qs"][c]) if old else 0.0) for c in COINS}
        trend_qty_now, cur = {}, {}
        for c in COINS:
            mid = float(snap.mid[SPOT[c]])
            tq = float(snap.qty[c]) - qs_before[c]          # the spot the trend leg holds = net spot − carry spot
            trend_qty_now[c] = tq
            cur[c] = tq * mid / (R.TREND_SHARE * E) if abs(tq * mid) >= self.cfg.dust_usdt else 0.0
        tr = R.trend_targets(mkt["perp"], t, cur)
        reset = R.carry_due(t, old["t"] if old else None)
        if reset:
            size = R.carry_size(E, {c: snap.mid[SPOT[c]] for c in COINS}, {c: snap.mid[PERP[c]] for c in COINS})
            carry = {"t": t, "E": E, "N": size[COINS[0]]["N"], "qs": {c: size[c]["qs"] for c in COINS},
                     "qp": {c: size[c]["qp"] for c in COINS},
                     "ct": {PERP[c]: str(R.contracts(size[c]["qp"], self.spec(PERP[c])["ct"], self.spec(PERP[c])["lot"]))
                            for c in COINS}}
        else:
            carry = old
        spot_qty, perp_ct = {}, {}
        for c in COINS:
            kept = cur[c] != 0.0 and tr["new"][c] == cur[c]        # inside the band: the leg's holding is not traded
            trend_q = trend_qty_now[c] if kept else R.TREND_SHARE * E * tr["new"][c] / float(snap.mid[SPOT[c]])
            spot_qty[SPOT[c]] = trend_q + float(carry["qs"][c])
            perp_ct[PERP[c]] = str(-Decimal(carry["ct"][PERP[c]]))
        return {"t": t, "E": E, "signal": tr["signal"], "target_long": tr["target_long"],
                "target_short": tr["target_short"], "current": tr["current"], "new_long": tr["new_long"],
                "new_short": tr["new_short"], "new": tr["new"], "gross": tr["gross"],
                "carry": carry, "carry_reset": reset, "qs_before": qs_before,
                "spot_qty": spot_qty, "perp_ct": perp_ct, "mid": {i: str(m) for i, m in snap.mid.items()}}

    def _decide(self, snap: CSnap) -> tuple[str, CSnap]:
        now = self.now()
        t = now - now % DAY
        row = self.L.decision(t)
        if row is not None and row["status"] != "executing":
            return "idle", snap
        if now - t > self.cfg.max_delay_h * HOUR:
            if row is None:
                self.L.decision_put(t, "missed")
                self.L.event("crit", "decision_missed", f"no decision within {self.cfg.max_delay_h:g} h of 00:00 UTC; "
                             "positions left unchanged")
            else:
                self.L.decision_status(t, "partial")
                self.L.event("crit", "decision_incomplete", "the day's orders were not finished in time")
            return "missed", snap
        if row is None:
            mkt = self.market.daily(t)
            if mkt is None:
                return "waiting", snap                           # the daily close is not published yet
            p = self.plan(t, snap, mkt)
            self.L.decision_put(t, "executing", signal=p["signal"],
                                target={"long": p["target_long"], "short": p["target_short"]}, new=p,
                                current={"trend_w": p["current"], "spot_qty": {c: str(snap.qty[c]) for c in COINS},
                                         "perp_ct": {i: str(snap.perp[i]["pos"]) for i in PERPS}},
                                equity=p["E"], mids=p["mid"])
        else:
            p = json.loads(row["new"])                           # interrupted: finish towards the same targets
        if p["carry_reset"]:
            self.L.set("carry", p["carry"])                      # the carry leg's quantities from now on
        status, snap = self._execute(t, p, snap)
        self.L.decision_status(t, status)
        self.L.event("info" if status == "done" else "crit", f"decision_{status}", "after trading: " + "; ".join(
            f"{c} spot {snap.qty[c]:.6f} (rule {p['spot_qty'][SPOT[c]]:.6f}), perp {snap.perp[PERP[c]]['pos']} "
            f"(rule {p['perp_ct'][PERP[c]]})" for c in COINS))
        return status, snap

    # ── execution ────────────────────────────────────────────────────────
    def _positions(self, p: dict, snap: CSnap):
        """(instrument, held, wanted, price, coin per unit) for the four legs."""
        for c in COINS:
            yield SPOT[c], snap.qty[c], Decimal(repr(float(p["spot_qty"][SPOT[c]]))), snap.mid[SPOT[c]], Decimal(1)
            yield PERP[c], snap.perp[PERP[c]]["pos"], Decimal(p["perp_ct"][PERP[c]]), snap.mark[PERP[c]], snap.ct[PERP[c]]

    def _pieces(self, inst: str, qty: Decimal, price: Decimal, ct: Decimal, equity: float) -> list[Decimal]:
        """Split a trade so that every single order is at most 25% of equity (2% headroom for the price moving)."""
        sp = self.spec(inst)
        cap = R.MAX_ORDER_FRAC * equity * 0.98
        n = max(1, math.ceil(float(qty * ct * price) / cap)) if cap > 0 else 1
        per = floor_to(qty / n, sp["lot"])
        return [per] * (n - 1) + [qty - per * (n - 1)]

    def legs(self, p: dict, snap: CSnap) -> list[dict]:
        """The orders that take the account from ``snap`` to the plan, risk-reducing legs first."""
        out = []
        for inst, have, want, price, ct in self._positions(p, snap):
            delta = want - have
            value = float(abs(delta) * ct * price)
            if value < self.cfg.dust_usdt:
                continue
            sp = self.spec(inst)
            qty = floor_to(abs(delta), sp["lot"])
            out.append({"inst": inst, "side": "buy" if delta > 0 else "sell", "qty": qty, "value": value,
                        "reduce": abs(want) < abs(have), "min": sp["min"],
                        "pieces": self._pieces(inst, qty, price, ct, snap.equity)})
        out.sort(key=lambda leg: not leg["reduce"])
        return out

    def _day_notional(self, t: int) -> float:
        ct = {i: Decimal(v) for i, v in (self.L.get("ct") or {}).items()}
        return sum(float(Decimal(o["fill_sz"]) * Decimal(o["avg_px"]) * ct.get(o["inst"], Decimal(1)))
                   for o in self.L.orders("t=?", (t,)))

    def _execute(self, t: int, p: dict, snap: CSnap) -> tuple[str, CSnap]:
        clean = True
        for leg in self.legs(p, snap):
            inst, side = leg["inst"], leg["side"]
            if leg["qty"] < leg["min"]:
                self.L.event("info", "below_minimum", f"{inst}: {side} {leg['qty']} is below the exchange minimum {leg['min']}")
                continue
            if self._day_notional(t) + leg["value"] > self.cfg.max_day_frac * snap.equity:
                self.L.event("crit", "cap_refused", f"{inst}: {side} of {leg['value']:.2f} USDT would take today's traded "
                             f"notional above {self.cfg.max_day_frac:g} × equity; not traded")
                clean = False
                continue
            mid = Decimal(p["mid"][inst])                         # costs are measured against the decision-time mid
            wait = self.cfg.maker_wait_s / len(leg["pieces"])
            for piece in leg["pieces"]:
                if piece < leg["min"]:
                    continue
                if self._work(inst, side, piece, t, mid, wait_s=wait) >= leg["min"]:
                    clean = False
                    break
            snap = self.snapshot()                                # positions after this leg
        for inst, have, want, price, ct in self._positions(p, snap):
            miss = float(abs(want - have) * ct * price)
            tol = max(self.cfg.dust_usdt, 0.01 * snap.equity, 2 * float(self.spec(inst)["min"] * ct * price))
            if miss > tol:
                self.L.event("crit", "target_miss", f"{inst}: position is {miss:.2f} USDT away from the rule's target")
                clean = False
        return ("done" if clean else "partial"), snap

    # ── manual operations and stops ──────────────────────────────────────
    def _flatten(self) -> None:
        """Close everything with capped IOC orders: spot longs sold, borrowed coin bought back, perps closed."""
        for inst, cid in self.x.pending():
            if inst in R.INSTS and cid.startswith(self.cfg.name):
                self.x.cancel(inst, cid)
        now = self.now()
        t = now - now % DAY
        snap = self.snapshot()
        todo = []
        for c in COINS:
            sp = self.spec(SPOT[c])
            if snap.qty[c] > 0:
                todo.append((0, SPOT[c], "sell", floor_to(snap.qty[c], sp["lot"]), Decimal(1)))
            elif snap.qty[c] < 0:
                # repay all of it: a spot buy's fee is taken from the coin bought, so buy the fee buffer on top
                todo.append((1, SPOT[c], "buy", ceil_to(-snap.qty[c] * Decimal(str(1 + self.cfg.fee_buffer)), sp["lot"]),
                             Decimal(1)))
            pos = snap.perp[PERP[c]]["pos"]
            if pos != 0:
                todo.append((2, PERP[c], "buy" if pos < 0 else "sell", abs(pos), snap.ct[PERP[c]]))
        for _, inst, side, qty, ct in sorted(todo):
            sp = self.spec(inst)
            if qty < sp["min"]:
                continue
            price = snap.mark[inst] if inst in PERPS else snap.mid[inst]
            for piece in self._pieces(inst, qty, price, ct, max(snap.equity, 1.0)):
                if piece >= sp["min"]:
                    self._work(inst, side, piece, t, snap.mid[inst], maker=False)
        after = self.snapshot()
        left = {i: float(abs(have) * ct * price) for i, have, _, price, ct in self._positions(
            {"spot_qty": {s: 0.0 for s in SPOTS}, "perp_ct": {i: "0" for i in PERPS}}, after)}
        if any(v > self.cfg.dust_usdt for v in left.values()):
            self.L.event("crit", "flatten_incomplete", "positions left after closing: " +
                         ", ".join(f"{i} {v:.2f} USDT" for i, v in left.items() if v > self.cfg.dust_usdt))

    def flatten(self) -> str:
        """Close every position and halt (manual emergency exit)."""
        with self._lock() as ok:
            if not ok:
                return "busy"
            self.x.check(require_auto_loan=False)
            self.L.set("halted", True)
            self.L.event("crit", "manual_flatten", "every position closed on request; halted until 'resume'")
            self._flatten()
            self._remember(self.snapshot())
            return "flat"

    # ── shadow backtest (§4) ─────────────────────────────────────────────
    @staticmethod
    def _nav_at_close(m, spot: dict, perp: dict) -> tuple[float, float]:
        """A daily mark revalued at the daily closes: (equity, NAV)."""
        d = json.loads(m["data"])
        eq = float(m["equity"])
        for c in COINS:
            eq += float(d["qty"][c]) * (spot[c] - float(d["mid"][c])) + float(d["perp"][c]) * (perp[c] - float(d["mark"][c]))
        return eq, eq / float(m["units"])

    def _shadow_pending(self) -> None:
        now = self.now()
        today = now - now % DAY
        rows = self.L.db.execute("SELECT t, status, new FROM decisions WHERE t >= ? AND t < ? ORDER BY t",
                                 (today - 10 * DAY, today)).fetchall()
        for r in rows:
            t = int(r["t"])
            if r["status"] == "executing" or self.L.db.execute("SELECT 1 FROM shadow WHERE t=?", (t,)).fetchone():
                continue
            m0, m1 = self.L.mark(t), self.L.mark(t + DAY)
            if m0 is None or m1 is None:
                continue
            mk = self.market.daily(t + DAY)
            if mk is None:
                continue
            px0 = {"spot": {c: float(mk["spot"].loc[t, c]) for c in COINS}, "perp": {c: float(mk["perp"].loc[t, c]) for c in COINS}}
            px1 = {"spot": {c: float(mk["spot"].loc[t + DAY, c]) for c in COINS},
                   "perp": {c: float(mk["perp"].loc[t + DAY, c]) for c in COINS}}
            e0, nav0 = self._nav_at_close(m0, px0["spot"], px0["perp"])
            e1, nav1 = self._nav_at_close(m1, px1["spot"], px1["perp"])
            actual = nav1 / nav0 - 1
            data = {"equity_close": [e0, e1], "closes": [px0, px1]}
            if r["status"] == "missed":
                self._shadow_put(t, "no_decision", actual, None, 0.0, data)
                continue
            fund, lend = self.market.funding(t, t + DAY), self.market.lending(t, t + DAY)
            complete = all(fund[c]["complete"] for c in COINS) and all(lend[x]["hours"] >= 20 for x in CCYS)
            if not complete and now < t + DAY + self.cfg.shadow_wait_h * HOUR:
                continue                                          # the day's funding / lending rates are not all out yet
            p = json.loads(r["new"])
            mkt = {c: {"perp0": px0["perp"][c], "perp1": px1["perp"][c], "spot0": px0["spot"][c], "spot1": px1["spot"][c],
                       "adv": float(mk["adv"].loc[t, c]) if t in mk["adv"].index else None,
                       "fund": fund[c]["sum"], "borrow": lend[c]["rate"]} for c in COINS}
            mkt["lend_usdt"] = lend["USDT"]["lendingRate"]
            sh = R.shadow_day(p, mkt)
            d1 = json.loads(m1["data"])
            gaps = {SPOT[c]: abs(float(d1["qty"][c]) - float(p["spot_qty"][SPOT[c]])) * px1["spot"][c] / e1 for c in COINS}
            ct = {i: float(v) for i, v in (self.L.get("ct") or {}).items()}
            gaps |= {PERP[c]: abs(float(d1["perp"][c]) - float(p["perp_ct"][PERP[c]]) * ct.get(PERP[c], 1.0))
                     * px1["perp"][c] / e1 for c in COINS}
            fills = combo_fill_costs(self.L.orders("t=? AND CAST(fill_sz AS REAL) > 0", (t,)), self.L.get("ct") or {})
            notional = sum(f["notional"] for f in fills)
            data |= {"shadow": sh, "position_gap": gaps, "funding": fund, "lending": lend,
                     "fills": {"n": len(fills), "notional": notional,
                               "cost_bp": (sum(f["cost_bp"] * f["notional"] for f in fills) / notional) if notional else None}}
            self._shadow_put(t, "complete" if complete else "incomplete", actual, sh["ret"], sh["lending_usdt"], data)

    def _shadow_put(self, t: int, status: str, actual: float, shadow: float | None, lending: float, data: dict) -> None:
        gap = None if shadow is None else actual - shadow
        self.L.db.execute("INSERT OR REPLACE INTO shadow VALUES (?,?,?,?,?,?,?,?)",
                          (t, time.time(), status, actual, shadow, gap, lending, json.dumps(data, default=str)))
        self.L.db.commit()

    # ── reporting ────────────────────────────────────────────────────────
    def fills(self) -> pd.DataFrame:
        """One row per order that filled, with its all-in cost against the decision-time mid in bp (perps in coin)."""
        return pd.DataFrame(combo_fill_costs(self.L.orders("CAST(fill_sz AS REAL) > 0"), self.L.get("ct") or {}))

    def shadow_table(self) -> pd.DataFrame:
        rows = [dict(r) for r in self.L.shadow_rows()]
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        df["day"] = pd.to_datetime(df["t"], unit="ms").dt.strftime("%Y-%m-%d")
        df["cum_gap"] = df["gap"].fillna(0.0).cumsum()
        return df[["day", "status", "actual", "shadow", "gap", "cum_gap", "lending_usdt"]]
