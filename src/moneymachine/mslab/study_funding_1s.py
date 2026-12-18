"""Second-level paths around funding settlements (exploration; OKX 1-second candles, kept for months).

For every settlement with |f| >= MIN_ABS in OUT/funding/events.parquet: 1 s bars from T-30 s to T+69 s (one request).
p0 = close of the bar [T-1 s, T) = last price before the settlement. Everything is the PnL in bp of a position on the
side that PAYS funding (f > 0 long, f < 0 short), which pays nothing if opened after T:
  jump      open of the bar [T, T+1): the first trade after the settlement (nobody can be faster than this)
  path x    close of the bar ending at T+x
  entries   optimistic = that first trade; conservative = close of [T, T+1) (about T+1 s); late = close at T+2 s
  exits     close at T+10/30/60 s
  python -m moneymachine.mslab.study_funding_1s --out DIR [--min-abs 0.001]
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from moneymachine.mslab.study_funding import Api

PATH_S = (-20, -10, -5, -2, 1, 2, 3, 5, 10, 20, 30, 45, 60)
EXITS_S = (10, 30, 60)


def bars(api: Api, inst: str, t_ms: int) -> pd.DataFrame:
    d = api.get("/api/v5/market/history-candles", {"instId": inst, "bar": "1s", "after": str(t_ms + 70_000), "limit": 100})
    rows = [(int(x[0]), float(x[1]), float(x[4])) for x in d]
    df = pd.DataFrame(rows, columns=["ts", "open", "close"]).sort_values("ts")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-abs", type=float, default=0.001)
    a = ap.parse_args()
    ev = pd.read_parquet(os.path.join(a.out, "funding", "events.parquet"))
    ev = ev[ev.f.abs() >= a.min_abs].sort_values("t")
    cdir = os.path.join(a.out, "funding", "s1")
    os.makedirs(cdir, exist_ok=True)
    api = Api()
    res = []
    for k, r in enumerate(ev.itertuples()):
        p = os.path.join(cdir, f"{r.inst}_{r.t}.parquet")
        if os.path.exists(p):
            df = pd.read_parquet(p)
        else:
            df = bars(api, r.inst, int(r.t))
            df.to_parquet(p)
        if k % 100 == 0:
            print(k, "/", len(ev), flush=True)
        if len(df) < 50:
            continue
        s = df.set_index("ts")
        full = pd.RangeIndex(int(r.t) - 30_000, int(r.t) + 70_000, 1000)
        close = s.close.reindex(full).ffill()
        first = s.open.reindex(full)
        p0 = close.get(int(r.t) - 1000)
        if p0 is None or not p0 == p0:
            continue
        payer = 1 if r.f > 0 else -1
        def c(x):                                   # close of the bar ending at T + x s
            return close.get(int(r.t) + (x - 1) * 1000)
        o0 = first.get(int(r.t))
        if not (o0 == o0):                          # no trade in the first second
            o0 = c(1)
        rec = {"inst": r.inst, "t": r.t, "f": r.f, "jump": payer * (o0 / p0 - 1) * 1e4}
        for x in PATH_S:
            v = c(x) if x > 0 else close.get(int(r.t) + x * 1000 - 1000)
            rec[f"p{x}"] = payer * (v / p0 - 1) * 1e4
        for name, ent in (("opt", o0), ("cons", c(1)), ("late", c(2))):
            for h in EXITS_S:
                rec[f"{name}_x{h}"] = payer * (c(h) / ent - 1) * 1e4
        res.append(rec)
    R = pd.DataFrame(res)
    R.to_parquet(os.path.join(a.out, "funding", "s1_events.parquet"))
    R["absf"] = R.f.abs()
    print(f"\n{len(R)} settlements; payer-side PnL in bp before costs (+ = good for a position opened after T on the paying side)")
    for name, g in (("0.1-0.3%", R[R.absf < 0.003]), (">=0.3%", R[R.absf >= 0.003])):
        print(f"\n== |f| {name}: n={len(g)}")
        cols = ["jump"] + [f"p{x}" for x in PATH_S]
        print("path vs the last price before T:")
        print(g[cols].agg(["mean", "median", "sem"]).round(1).to_string())
        cols = [f"{n}_x{h}" for n in ("opt", "cons", "late") for h in EXITS_S]
        t = g[cols].agg(["mean", "median", "sem"]).T.round(1)
        t["win"] = (g[cols] > 0).mean().round(2)
        print("entry (opt = first trade after T, cons = price at T+1 s, late = T+2 s) -> exit at T+h:")
        print(t.to_string())


if __name__ == "__main__":
    main()
