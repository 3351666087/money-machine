"""The perp trend account: P3's rule at 2x on the user's OKX main account (real money), one short run every few minutes.

Rule (research/2026-12-18_三倍永续多空趋势登记.md, run at 2x after the P3 result): per coin, the v5 T1a target
``trend.target_weights(px, n = 2 / lev, long/short)`` on OKX perp daily closes, the 25% band against the current
weight (perp notional / E), positions in BTC-USDT-SWAP / ETH-USDT-SWAP contracts. E = the trading account's USDT
equity (it includes the perps' unrealised PnL). Exactly multi.trend_path(long_only=False, scale=lev, fee=PERP_TAKER,
funding=True), which tests/test_perp.py checks day by day.

Everything else is the combination trader's (combo/trader.py), inherited: one decision a day at 00:00 UTC, stored
before the first order; post-only orders resting at the touch for ``maker_hold_h``, then capped IOC; restart-safe
settlement; client order ids; STOP file / halt / resume; margin ratio below 500% alerts and below 200% closes
everything and halts; transfers recorded as external flows, never traded on; a shadow backtest row per day.
Differences: perps only; no drawdown stop (registration §5: no stop beyond the rule); every single order at most
``max_order_frac`` of E.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import pandas as pd

from moneymachine.combo import rules as R
from moneymachine.combo.trader import CSnap, ComboConfig, ComboTrader
from moneymachine.ml import trend as T
from moneymachine.perp.exchange import COINS, PERP, SWAPS

DAY = R.DAY
HOUR = 3_600_000


@dataclass(frozen=True)
class PerpConfig(ComboConfig):
    name: str = "P2X"
    root: Path = Path("runs/real/perp2x")
    lev: float = 2.0                        # the rule's scale: per-coin target up to lev / 2 of E
    max_order_frac: float = 1.0             # a single order at most this share of E

    @property
    def insts(self) -> tuple[str, ...]:
        return SWAPS

    @classmethod
    def load(cls, path) -> "PerpConfig":
        cfg = super().load(path)
        if not 0 < cfg.lev <= 3:
            raise ValueError("lev must be in (0, 3]")
        if not 0 < cfg.max_order_frac <= 2:
            raise ValueError("max_order_frac must be in (0, 2]")
        return cfg


class PSnap(CSnap):
    def state(self) -> dict:
        return {"equity": self.equity, "perp": {c: str(self.perp_coins(c)) for c in COINS},
                "mark": {c: str(self.mark[PERP[c]]) for c in COINS}}


def perp_targets(px: pd.DataFrame, t: int, current: dict[str, float], lev: float) -> dict:
    """The rule at decision time t: target weights (share of E, signed) and the banded new weights."""
    px = px.loc[:t, list(COINS)]
    if t not in px.index or px.loc[t].isna().any():
        raise ValueError(f"no daily close for decision time {t}")
    tgt = T.target_weights(px, 2 / lev, False, px.notna()).loc[t]
    cur = pd.Series(current, dtype=float).reindex(px.columns).fillna(0.0)
    new = T.apply_band(tgt, cur)
    sig = T.signal(px).loc[t]
    out = {"signal": {c: (float(sig[c]) if pd.notna(sig[c]) else None) for c in COINS},
           "target": {c: float(tgt[c]) for c in COINS}, "current": {c: float(cur[c]) for c in COINS},
           "new": {c: float(new[c]) for c in COINS}, "gross": float(new.abs().sum())}
    cap = lev / 2
    bad = [c for c in COINS if abs(tgt[c]) > cap + 1e-9 or abs(new[c]) > cap / (1 - T.BAND) + 1e-6]
    if bad:
        raise RuntimeError(f"weights outside the rule's bounds for {bad}: {out}")
    return out


def shadow_day(dec: dict, mkt: dict, k: float = 1.0) -> dict:
    """trend_path's return over (t, t + 1] for the decision at t, as a share of E at t. ``mkt`` per coin: perp0,
    perp1 (closes at t, t + 1), adv (half-spread), fund (funding settled in (t, t + 1])."""
    gross = cost = fpay = 0.0
    for c in COINS:
        m = mkt[c]
        new, cur = float(dec["new"][c]), float(dec["current"][c])
        gross += new * (m["perp1"] / m["perp0"] - 1)
        cost += abs(new - cur) * (R.PERP_TAKER + R.half_spread(m.get("adv")) + T.SLIP) * k
        f = m.get("fund")
        fpay -= new * (0.0 if f is None or f != f else float(f))
    return {"gross": gross, "cost": cost, "funding": fpay, "ret": gross + fpay - cost}


class PerpTrader(ComboTrader):
    DD_STOP = None

    def __init__(self, cfg: PerpConfig, exch, market, **kw):
        super().__init__(cfg, exch, market, **kw)
        self.MAX_ORDER_FRAC = cfg.max_order_frac

    # ── account view ─────────────────────────────────────────────────────
    def snapshot(self) -> PSnap:
        acct = self.x.account()
        pz = self.x.positions()
        quote = {i: self.x.ticker(i) for i in SWAPS}
        mid = {i: (q["bid"] + q["ask"]) / 2 for i, q in quote.items()}
        ct = {i: self.spec(i)["ct"] for i in SWAPS}
        mark = {i: (pz["perp"][i]["mark"] if pz["perp"][i]["pos"] != 0 and pz["perp"][i]["mark"] > 0 else mid[i])
                for i in SWAPS}
        equity = float(acct["bal"]["USDT"]["eq"])
        return PSnap(acct, pz["perp"], list(pz.get("foreign", [])), quote, mid, {c: Decimal(0) for c in COINS},
                     mark, ct, equity)

    def _look_around(self, snap: PSnap) -> None:
        seen = set(self.L.get("foreign_positions", []))
        for i in snap.foreign:
            if i not in seen:
                seen.add(i)
                self.L.event("warn", "foreign_position", f"an open position on {i} was not opened by this program")
        self.L.set("foreign_positions", sorted(seen))

    def _account(self, snap: PSnap) -> None:
        last, units = self.L.get("last"), self.L.get("units")
        ext = 0.0
        if last is not None:
            expected = float(last["equity"]) + self._fill_value(last["ts"], snap, last.get("open_fills"))
            for c in COINS:
                expected += float(Decimal(last["perp"][c]) * (snap.mark[PERP[c]] - Decimal(last["mark"][c])))
            ext = snap.equity - expected
        before = snap.equity - ext
        threshold = max(self.cfg.flow_usdt, 0.005 * abs(snap.equity))
        if units is None or units <= 0 or before < 1.0:
            units, self.peak = (snap.equity if snap.equity > 0 else 1.0), 1.0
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
        detail = {"perp": st["perp"], "mark": st["mark"], "mgn_ratio": snap.acct.get("mgn_ratio"),
                  "total_eq_usd": snap.acct.get("total_eq"),
                  "w_perp": {c: (float(snap.perp_coins(c) * snap.mark[PERP[c]]) / snap.equity if snap.equity > 0 else 0.0)
                             for c in COINS}}
        self.L.db.execute("INSERT INTO equity VALUES (?,?,?,?,?)",
                          (time.time(), snap.equity, self.nav, float(snap.acct["bal"]["USDT"]["eq"]),
                           json.dumps(detail)))
        self.L.db.commit()

    # ── decision ─────────────────────────────────────────────────────────
    def plan(self, t: int, snap: PSnap, mkt: dict) -> dict:
        E = snap.equity
        if E <= 0:
            raise RuntimeError(f"equity {E:.2f}: nothing to trade")
        cur = {}
        for c in COINS:
            value = float(snap.perp_coins(c) * snap.mark[PERP[c]])
            cur[c] = value / E if abs(value) >= self.cfg.dust_usdt else 0.0
        tr = perp_targets(mkt["perp"], t, cur, self.cfg.lev)
        perp_ct = {}
        for c in COINS:
            i = PERP[c]
            kept = cur[c] != 0.0 and tr["new"][c] == cur[c]           # inside the band: not traded
            if kept:
                perp_ct[i] = str(snap.perp[i]["pos"])
            else:
                sp = self.spec(i)
                perp_ct[i] = str(R.contracts(tr["new"][c] * E / float(snap.mid[i]), sp["ct"], sp["lot"]))
        return {"t": t, "E": E, "lev": self.cfg.lev, **tr, "perp_ct": perp_ct,
                "mid": {i: str(m) for i, m in snap.mid.items()}}

    def _decide(self, snap: PSnap) -> tuple[str, PSnap]:
        now = self.now()
        t = now - now % DAY
        row = self.L.decision(t)
        if row is not None and row["status"] != "executing":
            return "idle", snap
        if now - t > self.cfg.max_delay_h * HOUR:
            if row is None and self.L.db.execute("SELECT 1 FROM decisions LIMIT 1").fetchone() is None:
                return "waiting", snap                           # switched on after today's window: start tomorrow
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
                return "waiting", snap
            p = self.plan(t, snap, mkt)
            self.L.decision_put(t, "executing", signal=p["signal"], target=p["target"], new=p,
                                current={"w": p["current"], "perp_ct": {i: str(snap.perp[i]["pos"]) for i in SWAPS}},
                                equity=p["E"], mids=p["mid"])
        else:
            p = json.loads(row["new"])
        status, snap = self._execute(t, p, snap)
        if status == "working":
            return status, snap
        self.L.decision_status(t, status)
        self.L.event("info" if status == "done" else "crit", f"decision_{status}", "after trading: " + "; ".join(
            f"{PERP[c]} {snap.perp[PERP[c]]['pos']} contracts (rule {p['perp_ct'][PERP[c]]})" for c in COINS))
        return status, snap

    # ── execution ────────────────────────────────────────────────────────
    def _positions(self, p: dict, snap: PSnap):
        for c in COINS:
            i = PERP[c]
            yield i, snap.perp[i]["pos"], Decimal(p["perp_ct"][i]), snap.mark[i], snap.ct[i]

    def _flatten(self) -> None:
        """Close both perps with capped IOC orders."""
        for inst, cid in self.x.pending():
            if inst in SWAPS and cid.startswith(self.cfg.name):
                self.x.cancel(inst, cid)
        now = self.now()
        t = now - now % DAY
        snap = self.snapshot()
        for c in COINS:
            i = PERP[c]
            pos = snap.perp[i]["pos"]
            if pos == 0 or abs(pos) < self.spec(i)["min"]:
                continue
            for piece in self._pieces(i, abs(pos), snap.mark[i], snap.ct[i], max(snap.equity, 1.0)):
                if piece >= self.spec(i)["min"]:
                    self._work(i, "buy" if pos < 0 else "sell", piece, t, snap.mid[i], maker=False)
        after = self.snapshot()
        left = {i: float(abs(after.perp[i]["pos"]) * after.ct[i] * after.mark[i]) for i in SWAPS}
        if any(v > self.cfg.dust_usdt for v in left.values()):
            self.L.event("crit", "flatten_incomplete", "positions left after closing: " +
                         ", ".join(f"{i} {v:.2f} USDT" for i, v in left.items() if v > self.cfg.dust_usdt))

    # ── shadow backtest ──────────────────────────────────────────────────
    @staticmethod
    def _nav_at_close(m, perp: dict) -> tuple[float, float]:
        d = json.loads(m["data"])
        eq = float(m["equity"]) + sum(float(d["perp"][c]) * (perp[c] - float(d["mark"][c])) for c in COINS)
        return eq, eq / float(m["units"])

    def _shadow_pending(self) -> None:
        from moneymachine.combo.watch import combo_fill_costs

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
            p0 = {c: float(mk["perp"].loc[t, c]) for c in COINS}
            p1 = {c: float(mk["perp"].loc[t + DAY, c]) for c in COINS}
            e0, nav0 = self._nav_at_close(m0, p0)
            e1, nav1 = self._nav_at_close(m1, p1)
            actual = nav1 / nav0 - 1
            data = {"equity_close": [e0, e1], "closes": [p0, p1]}
            if r["status"] == "missed":
                self._shadow_put(t, "no_decision", actual, None, 0.0, data)
                continue
            fund = self.market.funding(t, t + DAY)
            complete = all(fund[c]["complete"] for c in COINS)
            if not complete and now < t + DAY + self.cfg.shadow_wait_h * HOUR:
                continue
            p = json.loads(r["new"])
            mkt = {c: {"perp0": p0[c], "perp1": p1[c], "fund": fund[c]["sum"],
                       "adv": float(mk["adv"].loc[t, c]) if t in mk["adv"].index else None} for c in COINS}
            sh = shadow_day(p, mkt)
            d1 = json.loads(m1["data"])
            ct = {i: float(v) for i, v in (self.L.get("ct") or {}).items()}
            gaps = {PERP[c]: abs(float(d1["perp"][c]) - float(p["perp_ct"][PERP[c]]) * ct.get(PERP[c], 1.0))
                    * p1[c] / e1 for c in COINS}
            fills = combo_fill_costs(self.L.orders("t=? AND CAST(fill_sz AS REAL) > 0", (t,)), self.L.get("ct") or {})
            notional = sum(f["notional"] for f in fills)
            data |= {"shadow": sh, "position_gap": gaps, "funding": fund,
                     "fills": {"n": len(fills), "notional": notional,
                               "cost_bp": (sum(f["cost_bp"] * f["notional"] for f in fills) / notional) if notional else None}}
            self._shadow_put(t, "complete" if complete else "incomplete", actual, sh["ret"], 0.0, data)
