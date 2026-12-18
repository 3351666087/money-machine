"""Tick-level paths around extreme funding settlements (exploration, OKX public trade history, last ~3 months).

For every settlement in OUT/funding/events.parquet with |f| >= MIN_ABS: all trades from T-10 s to T+70 s
(GET /api/v5/market/history-trades, type=2 paginates by timestamp). Everything is the PnL in bp of a position on the
side that PAYS funding (f > 0: long; f < 0: short), which takes no funding if opened after T:
  path:   payer x (last price at T+x / last trade price before T - 1)
  entry:  enter at the size-weighted price of the trades in [T+a, T+b] s (roughly what a taker arriving then pays),
          exit at the last price at T+h s.

  python -m moneymachine.mslab.study_funding_ticks --out DIR [--min-abs 0.001]
Cache: OUT/funding/ticks/{inst}_{T}.parquet
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from moneymachine.mslab.study_funding import Api

POINTS_S = (-10, -5, -1, -0.2, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 30, 60)
ENTRIES = ((0.0, 0.1), (0.1, 0.3), (0.3, 1.0), (1.0, 2.0), (2.0, 5.0))
EXITS_S = (10, 30, 60)


def trades_around(api: Api, inst: str, t_ms: int, before_s=10, after_s=70) -> pd.DataFrame:
    rows, after = [], t_ms + after_s * 1000
    lo = t_ms - before_s * 1000
    for _ in range(400):
        d = api.get("/api/v5/market/history-trades", {"instId": inst, "type": "2", "after": str(after), "limit": 100}, gap=0.11)
        if not d:
            break
        rows += [(int(x["ts"]), float(x["px"]), float(x["sz"]), 1 if x["side"] == "buy" else -1) for x in d]
        oldest = min(int(x["ts"]) for x in d)
        if oldest < lo or oldest >= after:
            break
        after = oldest
    df = pd.DataFrame(rows, columns=["ts", "px", "sz", "side"]).drop_duplicates()
    return df[(df.ts >= lo) & (df.ts <= t_ms + after_s * 1000)].sort_values("ts").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-abs", type=float, default=0.001)
    ap.add_argument("--max", type=int, default=0, help="most extreme settlements first; 0 = all")
    a = ap.parse_args()
    ev = pd.read_parquet(os.path.join(a.out, "funding", "events.parquet"))
    ev = ev[ev.f.abs() >= a.min_abs].assign(absf=lambda x: x.f.abs()).sort_values("absf", ascending=False)
    if a.max:
        ev = ev.head(a.max)
    cdir = os.path.join(a.out, "funding", "ticks")
    os.makedirs(cdir, exist_ok=True)
    api = Api()
    res = []
    for k, r in enumerate(ev.itertuples()):
        p = os.path.join(cdir, f"{r.inst}_{r.t}.parquet")
        if os.path.exists(p):
            df = pd.read_parquet(p)
        else:
            df = trades_around(api, r.inst, int(r.t))
            df.to_parquet(p)
        if k % 25 == 0:
            print(k, "/", len(ev), r.inst, len(df), "trades", flush=True)
        if len(df) < 20:
            continue
        df = df[(df.ts >= r.t - 10_000) & (df.ts <= r.t + 70_000)].reset_index(drop=True)
        ts, px = df.ts.to_numpy(), df.px.to_numpy()
        i0 = np.searchsorted(ts, r.t, side="left") - 1          # last trade strictly before T
        if i0 < 0:
            continue
        p0 = px[i0]
        payer = -1 if r.f < 0 else 1                               # f<0: shorts pay -> payer side is short
        def price_at(sec):
            i = np.searchsorted(ts, r.t + sec * 1000, side="right") - 1
            return px[i] if i >= 0 else np.nan
        rec = {"inst": r.inst, "t": r.t, "f": r.f, "n_trades": len(df),
               "n_first_s": int(((ts >= r.t) & (ts < r.t + 1000)).sum())}
        for x in POINTS_S:
            rec[f"p{x}"] = payer * (price_at(x) / p0 - 1) * 1e4
        for (e0, e1) in ENTRIES:
            m = (ts >= r.t + e0 * 1000) & (ts < r.t + e1 * 1000)
            if m.sum():
                w = df.sz.to_numpy()[m]
                ent = float((px[m] * w).sum() / w.sum())
                for h in EXITS_S:
                    rec[f"e{e0}-{e1}_x{h}"] = payer * (price_at(h) / ent - 1) * 1e4
        res.append(rec)
    R = pd.DataFrame(res)
    R.to_parquet(os.path.join(a.out, "funding", "tick_events.parquet"))
    R["absf"] = R.f.abs()
    print(f"\n{len(R)} settlements with ticks (|f| >= {a.min_abs}); payer-side PnL in bp, before costs")
    for name, g in (("0.1-0.3%", R[R.absf < 0.003]), (">=0.3%", R[R.absf >= 0.003])):
        print(f"\n== |f| {name}: n={len(g)}, median trades in first second {g.n_first_s.median():.0f}")
        path = g[[f"p{x}" for x in POINTS_S]].agg(["mean", "median", "sem"]).round(1)
        print("price path vs the last trade before T (payer side):")
        print(path.to_string())
        cols = [c for c in g.columns if c.startswith("e")]
        tab = g[cols].agg(["mean", "median", "sem", "count"]).T.round(1)
        print("enter at the VWAP of [a, b] s after T, exit at the last price at h s:")
        print(tab.to_string())


if __name__ == "__main__":
    main()
