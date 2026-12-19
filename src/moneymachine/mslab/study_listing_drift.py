"""New OKX USDT perps: the price path from the first trade to +24 h (exploration, OKX public candles).

For every OKX USDT perp listed in the last DAYS days (public/instruments listTime): the first 1-second candle with
volume (the open), then the close at open + x for x in POINTS (1 s candles up to 10 min, 1 m candles up to 4 h, 1 H
to 24 h). Entries: taker at the close of open + d, exit at open + h; long-signed bp (a short earns the negative), before
costs (taker 5 bp a side plus the spread, wide in the first minutes) and funding (new perps often pay extreme rates).

  python -m moneymachine.mslab.study_listing_drift --out DIR [--days 85]
Cache: DIR/listing_drift/{inst}.json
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

POINTS_S = (1, 5, 10, 30, 60, 300, 600, 1800, 3600, 14400, 86400)
DELAYS_S = (5, 10, 60, 300)
EXITS_S = (300, 1800, 3600, 14400, 86400)


def candles(api: Api, inst: str, bar: str, t0: int, t1: int, step_ms: int) -> list[tuple[int, float, float]]:
    """(ts, close, volume) from history-candles between t0 and t1, paging backward from t1."""
    out, after = [], t1 + step_ms
    for _ in range(40):
        d = api.get("/api/v5/market/history-candles", {"instId": inst, "bar": bar, "after": str(after), "limit": 100})
        if api.failed:
            raise RuntimeError(f"history-candles failed for {inst} {bar}")
        if not d:
            break
        out += [(int(x[0]), float(x[4]), float(x[5])) for x in d]
        oldest = min(int(x[0]) for x in d)
        if oldest <= t0:
            break
        after = oldest
    return sorted(set(z for z in out if t0 <= z[0] <= t1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--days", type=float, default=85)
    a = ap.parse_args()
    cdir = os.path.join(a.out, "listing_drift")
    os.makedirs(cdir, exist_ok=True)
    api = Api()
    c = httpx.Client(timeout=20)
    ins = c.get("https://www.okx.com/api/v5/public/instruments", params={"instType": "SWAP"}).json()["data"]
    now = time.time() * 1000
    new = sorted((x for x in ins if x["instId"].endswith("-USDT-SWAP") and x.get("listTime")
                  and now - a.days * 86400_000 < int(x["listTime"]) < now - 86400_000 - 3600_000),
                 key=lambda x: int(x["listTime"]))
    print("listings:", len(new), flush=True)
    res = []
    for x in new:
        inst, lt = x["instId"], int(x["listTime"])
        p = os.path.join(cdir, f"{inst}.json")
        if os.path.exists(p):
            d = json.load(open(p))
        else:
            try:
                s1 = candles(api, inst, "1s", lt - 60_000, lt + 900_000, 1000)
                m1 = candles(api, inst, "1m", lt, lt + 4 * 3600_000 + 120_000, 60_000)
                h1 = candles(api, inst, "1H", lt, lt + 26 * 3600_000, 3600_000)
            except RuntimeError as e:
                print(e, flush=True)
                continue
            d = {"s1": s1, "m1": m1, "h1": h1}
            json.dump(d, open(p, "w"))
        s1 = [z for z in d["s1"] if z[2] > 0]
        if not s1:
            print(inst, "no 1 s candles with volume", flush=True)
            continue
        t_open, p_open = s1[0][0], s1[0][1]
        s1t = np.array([z[0] + 1000 for z in d["s1"]])          # a candle's close is known at its end
        s1c = np.array([z[1] for z in d["s1"]])
        m1t = np.array([z[0] + 60_000 for z in d["m1"]])
        m1c = np.array([z[1] for z in d["m1"]])
        h1t = np.array([z[0] + 3600_000 for z in d["h1"]])
        h1c = np.array([z[1] for z in d["h1"]])

        def at(t):
            for ts, cs, lim in ((s1t, s1c, 600_000), (m1t, m1c, 4 * 3600_000), (h1t, h1c, 1e18)):
                if t - t_open <= lim and len(ts):
                    j = np.searchsorted(ts, t, side="right") - 1
                    return cs[j] if j >= 0 else np.nan
            return np.nan

        rec = {"inst": inst, "list": time.strftime("%m-%d %H:%M", time.gmtime(lt / 1000)), "open_s_after_list": (t_open - lt) / 1000,
               "usd_first_10m": None}
        for s in POINTS_S:
            rec[f"p{s}"] = (at(t_open + s * 1000) / p_open - 1) * 1e4
        for dly in DELAYS_S:
            e = at(t_open + dly * 1000)
            for h in EXITS_S:
                if h > dly:
                    rec[f"d{dly}_x{h}"] = (at(t_open + h * 1000) / e - 1) * 1e4
        res.append(rec)
        print(inst, rec["list"], f"+60s {rec['p60']:+.0f} +1h {rec['p3600']:+.0f} +24h {rec['p86400']:+.0f}", flush=True)
    R = pd.DataFrame(res)
    R.to_parquet(os.path.join(a.out, "listing_drift_events.parquet"))
    pd.set_option("display.width", 250)
    cols = [f"p{s}" for s in POINTS_S]
    print(f"\nlistings with candles: {len(R)}   (long-signed bp from the first trade)")
    t = pd.DataFrame({"mean": R[cols].mean(), "median": R[cols].median(), "sem": R[cols].sem(), "up": (R[cols] > 0).mean(),
                      "p10": R[cols].quantile(0.1), "p90": R[cols].quantile(0.9)})
    print(t.round(0).to_string())
    print("\nentries (long-signed; a short earns the negative):")
    ent = [c for c in R.columns if c.startswith("d")]
    t = pd.DataFrame({"mean": R[ent].mean(), "median": R[ent].median(), "t": R[ent].mean() / R[ent].sem(), "up": (R[ent] > 0).mean(),
                      "p10": R[ent].quantile(0.1), "p90": R[ent].quantile(0.9)})
    print(t.round(1).to_string())


if __name__ == "__main__":
    main()
