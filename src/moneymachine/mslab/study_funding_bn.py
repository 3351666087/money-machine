"""Do Binance's extreme funding settlements move the OKX price the same way? (exploration)

Binance USDT-M funding history for the universe's coins (last ~3 months); for every Binance settlement with
|rate| >= MIN_ABS: OKX 1-second candles from T-30 s to T+69 s. PnL on the Binance PAYER side, measured on OKX prices:
entry at the first OKX trade after T (opt), at T+1 s (cons), at T+2 s (late), exit at T+10/30/60 s. Split by whether
OKX settles at the same time (then OKX's own flow adds to it) or not (a pure spill-over, extra events for OKX).

  python -m moneymachine.mslab.study_funding_bn --out DIR [--days 90] [--min-abs 0.001]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import httpx
import numpy as np
import pandas as pd

from moneymachine.mslab.study_funding import Api
from moneymachine.mslab.study_funding_1s import bars

EXITS_S = (10, 30, 60)


def bn_rates(c: httpx.Client, sym: str, days: float) -> list[dict]:
    end = int(time.time() * 1000)
    start = end - int(days * 86400_000)
    out = []
    while start < end:
        r = c.get("https://fapi.binance.com/fapi/v1/fundingRate", params={"symbol": sym, "startTime": start, "limit": 1000})
        d = r.json() if r.status_code == 200 else []
        if not d:
            break
        out += [{"t": int(x["fundingTime"]), "f": float(x["fundingRate"])} for x in d]
        start = int(d[-1]["fundingTime"]) + 1
        time.sleep(0.6)
        if len(d) < 1000:
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--days", type=float, default=90)
    ap.add_argument("--min-abs", type=float, default=0.001)
    a = ap.parse_args()
    u = json.load(open(os.path.join(a.out, "universe.json")))
    d = os.path.join(a.out, "funding_bn")
    os.makedirs(d, exist_ok=True)
    c = httpx.Client(timeout=20)
    api = Api()
    res = []
    for x in u:
        inst, sym = x["inst"], x.get("bn")
        if not sym:
            continue
        rp = os.path.join(d, f"{sym}.json")
        if os.path.exists(rp):
            rs = json.load(open(rp))
        else:
            rs = bn_rates(c, sym, a.days)
            json.dump(rs, open(rp, "w"))
        okx_path = os.path.join(a.out, "funding", f"{inst}.json")
        okx_times = {r["t"] for r in json.load(open(okx_path))} if os.path.exists(okx_path) else set()
        for r in rs:
            if abs(r["f"]) < a.min_abs or r["t"] > time.time() * 1000 - 120_000:
                continue
            t = r["t"] - r["t"] % 1000
            cp = os.path.join(d, f"s1_{inst}_{t}.parquet")
            if os.path.exists(cp):
                df = pd.read_parquet(cp)
            else:
                df = bars(api, inst, t)
                df.to_parquet(cp)
            if len(df) < 50:
                continue
            s = df.set_index("ts")
            full = pd.RangeIndex(t - 30_000, t + 70_000, 1000)
            close = s.close.reindex(full).ffill()
            first = s.open.reindex(full)
            p0 = close.get(t - 1000)
            if not (p0 == p0):
                continue
            payer = 1 if r["f"] > 0 else -1
            def cl(k):
                return close.get(t + (k - 1) * 1000)
            o0 = first.get(t)
            if not (o0 == o0):
                o0 = cl(1)
            # OKX settles on the hour; Binance's fundingTime can be a few ms late, so match to the second
            okx_same = any(abs(t - ot) < 5_000 for ot in okx_times)
            rec = {"inst": inst, "t": t, "f": r["f"], "okx_same_time": okx_same, "p1": payer * (cl(1) / p0 - 1) * 1e4,
                   "p60": payer * (cl(60) / p0 - 1) * 1e4}
            for name, ent in (("opt", o0), ("cons", cl(1)), ("late", cl(2))):
                for h in EXITS_S:
                    rec[f"{name}_x{h}"] = payer * (cl(h) / ent - 1) * 1e4
            res.append(rec)
        print(inst, len(rs), "Binance settlements,", sum(abs(r["f"]) >= a.min_abs for r in rs), "extreme", flush=True)
    R = pd.DataFrame(res)
    R.to_parquet(os.path.join(d, "events.parquet"))
    R["absf"] = R.f.abs()
    cols = ["p1", "p60"] + [f"{n}_x{h}" for n in ("opt", "cons", "late") for h in EXITS_S]
    for same in (True, False):
        for name, g in (("0.1-0.3%", R[(R.absf < 0.003) & (R.okx_same_time == same)]),
                        (">=0.3%", R[(R.absf >= 0.003) & (R.okx_same_time == same)])):
            if not len(g):
                continue
            print(f"\n== Binance |f| {name}, OKX settles at the same time: {same}; n={len(g)}, coins={g.inst.nunique()}")
            t = g[cols].agg(["mean", "median", "sem"]).T.round(1)
            t["win"] = (g[cols] > 0).mean().round(2)
            print(t.to_string())


if __name__ == "__main__":
    main()
