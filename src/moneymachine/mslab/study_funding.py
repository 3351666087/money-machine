"""Price drift around funding settlements (exploration, OKX public history).

Hypothesis: when funding is extreme, the paying side closes before the settlement instant and reopens after, so the
price moves against the paying side into the settlement and back after it. For each settlement of each universe
perp over the last ~3 months: realized funding rate f, 1-minute candles from -60 to +60 minutes. Signed returns use
s = -sign(f) (the direction that receives funding): r(a, b) = s * (close at b / close at a - 1), in bp.

  python -m moneymachine.mslab.study_funding --out DIR [--days 90]
Cache: OUT/funding/{inst}.json (rates) and OUT/funding/m1_{inst}.parquet (candles around settlements).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import httpx
import numpy as np
import pandas as pd

BASE = "https://www.okx.com"
WINDOWS = {"-60..-30": (-60, -30), "-30..-5": (-30, -5), "-5..-1": (-5, -1), "-1..0": (-1, 0),
           "0..+1": (0, 1), "+1..+5": (1, 5), "+5..+30": (5, 30), "+30..+60": (30, 60)}
BUCKETS = [0, 0.0001, 0.0003, 0.001, 0.003, 1.0]


class Api:
    def __init__(self):
        self.c = httpx.Client(timeout=20)
        self.last = 0.0
        self.failed = False          # True when the last get() gave up after its retries (rate limit, outage)

    def get(self, path, params, gap=0.12):
        self.failed = False
        for k in range(6):
            w = self.last + gap - time.time()
            if w > 0:
                time.sleep(w)
            self.last = time.time()
            try:
                j = self.c.get(BASE + path, params=params).json()
            except Exception:       # noqa: BLE001
                time.sleep(2)
                continue
            if j.get("code") == "0":
                return j["data"]
            time.sleep(1 + k)
        self.failed = True
        return []


def rates(api, inst, days):
    out, after = [], ""
    stop = (time.time() - days * 86400) * 1000
    while True:
        p = {"instId": inst, "limit": 100}
        if after:
            p["after"] = after
        d = api.get("/api/v5/public/funding-rate-history", p)
        if not d:
            break
        out += [{"t": int(x["fundingTime"]), "f": float(x["realizedRate"] or x["fundingRate"])} for x in d]
        after = d[-1]["fundingTime"]
        if int(after) < stop:
            break
    return [x for x in out if x["t"] >= stop]


def candles(api, inst, t_ms):
    """1m closes from t-61 to t+60 minutes (one call of 100 + one more)."""
    rows = []
    for end in (t_ms + 61 * 60000, t_ms - 39 * 60000):
        d = api.get("/api/v5/market/history-candles", {"instId": inst, "bar": "1m", "after": str(end), "limit": 100})
        rows += [(int(x[0]), float(x[4])) for x in d]
    s = pd.Series(dict(rows)).sort_index()
    return s[(s.index >= t_ms - 61 * 60000) & (s.index <= t_ms + 60 * 60000)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--days", type=float, default=90)
    ap.add_argument("--min-abs", type=float, default=0.0003, help="fetch candles only for |f| >= this (plus a 10%% sample below)")
    a = ap.parse_args()
    d = os.path.join(a.out, "funding")
    os.makedirs(d, exist_ok=True)
    u = json.load(open(os.path.join(a.out, "universe.json")))
    api = Api()
    rows = []
    rng = np.random.default_rng(0)
    for x in u:
        inst = x["inst"]
        rp = os.path.join(d, f"{inst}.json")
        if os.path.exists(rp):
            rs = json.load(open(rp))
        else:
            rs = rates(api, inst, a.days)
            json.dump(rs, open(rp, "w"))
        cp = os.path.join(d, f"m1_{inst}.parquet")
        cache = pd.read_parquet(cp) if os.path.exists(cp) else pd.DataFrame(columns=["t", "m", "close"])
        have = set(cache.t.unique()) if len(cache) else set()
        new = []
        for r in rs:
            if r["t"] > time.time() * 1000 - 61 * 60000:
                continue
            if abs(r["f"]) < a.min_abs and rng.random() > 0.1:
                continue
            if r["t"] not in have:
                s = candles(api, inst, r["t"])
                new += [{"t": r["t"], "m": (k - r["t"]) // 60000, "close": v} for k, v in s.items()]
            rows.append({"inst": inst, "t": r["t"], "f": r["f"]})
        if new:
            cache = pd.concat([cache, pd.DataFrame(new)], ignore_index=True)
            cache.to_parquet(cp)
        print(inst, len(rs), "settlements,", sum(abs(r["f"]) >= a.min_abs for r in rs), "with |f| >=", a.min_abs, flush=True)
    ev = pd.DataFrame(rows)
    res = []
    for inst, g in ev.groupby("inst"):
        c = pd.read_parquet(os.path.join(d, f"m1_{inst}.parquet"))
        for r in g.itertuples():
            cc = c[c.t == r.t].set_index("m").close            # close of the minute starting at m (minute -1 ends at 0)
            if len(cc) < 100:
                continue
            s = -np.sign(r.f)
            rec = {"inst": inst, "t": r.t, "f": r.f}
            for name, (m0, m1) in WINDOWS.items():
                a0, a1 = cc.get(m0 - 1), cc.get(m1 - 1)              # close of minute m-1 = price at minute m
                rec[name] = s * (a1 / a0 - 1) * 1e4 if a0 and a1 else np.nan
            res.append(rec)
    R = pd.DataFrame(res)
    R.to_parquet(os.path.join(d, "events.parquet"))
    R["absf"] = R.f.abs()
    R["bucket"] = pd.cut(R.absf, BUCKETS)
    cols = list(WINDOWS)
    print(f"\n{len(R)} settlements with candles; signed returns in bp (+ = in the direction that receives funding)")
    t = R.groupby("bucket", observed=True)[cols].mean().round(1)
    t.insert(0, "n", R.groupby("bucket", observed=True).size())
    t.insert(1, "funding_bp", (R.groupby("bucket", observed=True).absf.mean() * 1e4).round(1))
    print(t.to_string())
    se = R.groupby("bucket", observed=True)[cols].sem().round(1)
    print("\nstandard errors:")
    print(se.to_string())


if __name__ == "__main__":
    main()
