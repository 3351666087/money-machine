"""Public OKX data for the combination trial (no key): daily closes for the decision, and the inputs of the daily
shadow backtest (funding settlements, OKX's lending-rate history). Kept in the trial's own folder.

Interface the trader uses (tests hand in a fake with the same methods):
  daily(t)            -> {'perp', 'spot', 'adv'} DataFrames indexed by close time, columns = coins, up to t;
                         None while the close at t (perp or spot) is not published
  funding(t0, t1)     -> {coin: {'sum', 'n', 'complete'}}  funding rates settled in (t0, t1]
  lending(t0, t1)     -> {ccy: {'rate', 'lendingRate', 'hours'}}  hourly means over [t0, t1); USDT, BTC, ETH
  lending_latest()    -> the latest USDT lender rate (annual), for ``plan``
"""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from moneymachine.combo.exchange import CCYS, parse_spec
from moneymachine.combo.rules import COINS, DAY, PERP, SPOT

HISTORY_DAYS = 600          # the rule needs 121 closes; the half-spread 30 days of volume
LENDING_PATH = "/api/v5/finance/savings/lending-rate-history"


class OkxMarket:
    def __init__(self, root: Path, rest=None):
        self.root = Path(root)
        self._rest = rest

    @property
    def rest(self):
        if self._rest is None:
            from moneymachine.market.okx_rest import OkxRest

            self._rest = OkxRest()
        return self._rest

    def daily(self, t: int) -> dict | None:
        from moneymachine.ml import data as D
        from moneymachine.ml.features import _wide

        insts = [*PERP.values(), *SPOT.values()]
        for i in insts:
            D.sync_candles(self.rest, i, "1Dutc", "bars_1D", start=t - HISTORY_DAYS * DAY, root=self.root)
        close = _wide("bars_1D", insts, "close", self.root, DAY).sort_index()
        vq = _wide("bars_1D", list(PERP.values()), "vol_quote", self.root, DAY).sort_index()
        if t not in close.index or close.loc[t, insts].isna().any():
            return None
        perp = close[list(PERP.values())].rename(columns={v: c for c, v in PERP.items()}).loc[:t]
        spot = close[list(SPOT.values())].rename(columns={v: c for c, v in SPOT.items()}).loc[:t]
        adv = vq.rename(columns={v: c for c, v in PERP.items()}).rolling(30, min_periods=20).median().loc[:t]
        return {"perp": perp, "spot": spot, "adv": adv.reindex(perp.index)}

    def funding(self, t0: int, t1: int) -> dict[str, dict]:
        out = {}
        for c in COINS:
            rows = [(ts, r) for ts, r in self.rest.funding_recent(PERP[c], t0) if t0 < ts <= t1]
            out[c] = {"sum": float(sum(r for _, r in rows)), "n": len(rows), "complete": any(ts == t1 for ts, _ in rows)}
        return out

    def _lending_rows(self, ccy: str, before: int, limit: int = 100) -> list[dict]:
        return self.rest.get(LENDING_PATH, {"ccy": ccy, "after": before, "limit": limit})

    def lending(self, t0: int, t1: int) -> dict[str, dict]:
        out = {}
        for c in CCYS:
            rows = [r for r in self._lending_rows(c, t1) if t0 <= int(r["ts"]) < t1]
            rate = [float(r["rate"]) for r in rows if r.get("rate") not in (None, "")]
            lend = [float(r["lendingRate"]) for r in rows if r.get("lendingRate") not in (None, "")]
            out[c] = {"rate": float(np.mean(rate)) if rate else None,
                      "lendingRate": float(np.mean(lend)) if lend else None, "hours": len(rows)}
        return out

    def lending_latest(self) -> float | None:
        rows = self.rest.get(LENDING_PATH, {"ccy": "USDT", "limit": 1})
        return float(rows[0]["lendingRate"]) if rows and rows[0].get("lendingRate") not in (None, "") else None


class PublicView:
    """An assumed all-USDT account and public quotes: lets ``plan`` run without any key. It cannot place orders."""

    demo = True

    def __init__(self, usdt: float, rest=None):
        if rest is None:
            from moneymachine.market.okx_rest import OkxRest

            rest = OkxRest()
        self.rest, self.usdt = rest, Decimal(str(usdt))

    def check(self, require_auto_loan: bool = True) -> dict:
        return {"warnings": []}

    def account(self) -> dict:
        z = {"cash": Decimal(0), "eq": Decimal(0), "avail": Decimal(0), "liab": Decimal(0), "interest": Decimal(0)}
        bal = {c: dict(z) for c in CCYS}
        bal["USDT"] = {**z, "cash": self.usdt, "eq": self.usdt, "avail": self.usdt}
        return {"bal": bal, "mgn_ratio": None, "total_eq": float(self.usdt), "adj_eq": float(self.usdt), "imr": 0.0, "mmr": 0.0}

    def positions(self) -> dict:
        z = {"pos": Decimal(0), "mark": Decimal(0), "upl": Decimal(0), "avg": Decimal(0)}
        return {"perp": {i: dict(z) for i in PERP.values()}, "foreign": []}

    def ticker(self, inst: str) -> dict:
        d = self.rest.get("/api/v5/market/ticker", {"instId": inst})[0]
        return {"bid": Decimal(d["bidPx"]), "ask": Decimal(d["askPx"])}

    def instrument(self, inst: str) -> dict:
        kind = "SWAP" if inst in PERP.values() else "SPOT"
        return parse_spec(inst, self.rest.get("/api/v5/public/instruments", {"instType": kind, "instId": inst})[0])

    def pending(self) -> list:
        return []
