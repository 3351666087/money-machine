"""New OKX perp listings: how far from the existing market does the first trading open, and how fast does it come back?
(exploration, OKX public trade history ~3 months; Binance USDT-M aggTrades as the reference market)

For every OKX USDT perp listed in the last DAYS days (public/instruments listTime) whose coin already trades as a
Binance USDT-M perp at the listing time: OKX trades from the open to +10 min and Binance aggTrades from -1 min to
+10 min.
  gap(t)   OKX last price / Binance last price - 1 at open + t, in bp
  revert   OKX taker at open + d against the gap (short if OKX is above Binance), exit at open + h, in bp of the OKX
           price (unhedged: what a single OKX account earns), for |gap at entry| >= G bp
Costs are not subtracted (taker 5 bp a side plus the spread, which is wide in the first seconds).

  python -m moneymachine.mslab.study_listing_open --out DIR [--days 85]
Cache: DIR/listing/{inst}_{okx|bn}.parquet
"""
from __future__ import annotations

import argparse
import os
import time

import httpx
import numpy as np
import pandas as pd

from moneymachine.mslab.study_funding import Api
from moneymachine.mslab.study_funding_bn_ticks import bn_trades, last_px

POINTS_S = (0.2, 1, 2, 5, 10, 30, 60, 120, 300, 600)
DELAYS_S = (1, 2, 5, 10, 30)
EXITS_S = (10, 30, 60, 300, 600)
GAPS_BP = (30, 100, 300)


def okx_trades(api: Api, inst: str, t0: int, t1: int) -> pd.DataFrame:
    rows, after = [], t1
    for _ in range(3000):
        d = api.get("/api/v5/market/history-trades", {"instId": inst, "type": "2", "after": str(after), "limit": 100}, gap=0.11)
        if api.failed:
            raise RuntimeError(f"OKX history-trades failed for {inst}")    # never cache a window with a hole
        if not d:
            break
        rows += [(int(x["ts"]), float(x["px"]), float(x["sz"])) for x in d]
        oldest = min(int(x["ts"]) for x in d)
        if oldest <= t0 or oldest >= after:
            break
        after = oldest
    df = pd.DataFrame(rows, columns=["ts", "px", "sz"]).drop_duplicates()
    return df[(df.ts >= t0) & (df.ts <= t1)].sort_values("ts").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--days", type=float, default=85)
    a = ap.parse_args()
    cdir = os.path.join(a.out, "listing")
    os.makedirs(cdir, exist_ok=True)
    c = httpx.Client(timeout=20)
    api = Api()
    ins = c.get("https://www.okx.com/api/v5/public/instruments", params={"instType": "SWAP"}).json()["data"]
    now = time.time() * 1000
    new = [x for x in ins if x["instId"].endswith("-USDT-SWAP") and x.get("listTime")
           and now - a.days * 86400_000 < int(x["listTime"]) < now - 3600_000]
    info = c.get("https://fapi.binance.com/fapi/v1/exchangeInfo").json()["symbols"]
    bn = {}
    for s in info:
        if s.get("contractType") == "PERPETUAL" and s.get("quoteAsset") == "USDT":
            bn.setdefault(s["baseAsset"], []).append((s["symbol"], int(s.get("onboardDate") or 0)))
    print("OKX USDT perps listed in the window:", len(new), flush=True)
    res = []
    for x in sorted(new, key=lambda z: int(z["listTime"])):
        inst, t0 = x["instId"], int(x["listTime"])
        base = inst.split("-")[0]
        cands = [(sym, ob) for b in (base, "1000" + base) for sym, ob in bn.get(b, []) if 0 < ob < t0 - 60_000]
        if not cands:
            continue
        sym = cands[0][0]
        po, pb = os.path.join(cdir, f"{inst}_okx.parquet"), os.path.join(cdir, f"{inst}_bn.parquet")
        if os.path.exists(po):
            to = pd.read_parquet(po)
        else:
            try:
                to = okx_trades(api, inst, t0, t0 + 600_000)
            except RuntimeError as e:
                print(e, flush=True)
                continue
            to.to_parquet(po)
        if os.path.exists(pb) and len(pd.read_parquet(pb)):
            tb = pd.read_parquet(pb)
        else:
            tb = bn_trades(c, sym, [(t0 - 60_000, t0 + 600_000)], os.path.join(a.out, "bn_zip"))[0]
            tb.to_parquet(pb)
        if len(to) < 20 or len(tb) < 20:
            print(inst, "too few trades", len(to), len(tb), flush=True)
            continue
        ots, opx = to.ts.to_numpy(), to.px.to_numpy()
        bts, bpx = tb.ts.to_numpy(), tb.px.to_numpy()
        first = ots[0]
        scale = 1000.0 if sym.startswith("1000") and not base.startswith("1000") else 1.0
        ref0 = last_px(bts, bpx, first) / scale
        if abs(opx[0] / ref0 - 1) > 0.5:                              # a different coin under the same ticker
            print(inst, sym, "price mismatch", opx[0], ref0, flush=True)
            continue
        rec = {"inst": inst, "bn": sym, "open_ms_after_list": int(first - t0), "n_okx_10m": len(to),
               "usd_10m": float((to.px * to.sz).sum())}
        for s in POINTS_S:
            t = first + s * 1000
            rec[f"gap{s}"] = (last_px(ots, opx, t) / (last_px(bts, bpx, t) / scale) - 1) * 1e4
        for dly in DELAYS_S:
            t = first + dly * 1000
            e, r = last_px(ots, opx, t), last_px(bts, bpx, t) / scale
            g = (e / r - 1) * 1e4
            side = -1 if g > 0 else 1
            rec[f"g_at{dly}"] = g
            for h in EXITS_S:
                if h > dly:
                    rec[f"r{dly}_x{h}"] = side * (last_px(ots, opx, first + h * 1000) / e - 1) * 1e4
        res.append(rec)
        print(inst, sym, f"gap at 1 s {rec['gap1']:+.0f} bp, 10 s {rec['gap10']:+.0f}, 60 s {rec['gap60']:+.0f}", flush=True)
    R = pd.DataFrame(res)
    R.to_parquet(os.path.join(a.out, "listing_events.parquet"))
    if not len(R):
        print("no listings with a Binance reference")
        return
    pd.set_option("display.width", 250)
    print(f"\nlistings with a Binance perp already trading: {len(R)}")
    print("gap (OKX vs Binance, bp), quantiles of |gap| and mean signed:")
    g = R[[f"gap{s}" for s in POINTS_S]]
    print(pd.concat([g.abs().quantile([0.25, 0.5, 0.75, 0.9]), g.mean().to_frame("mean").T]).round(0).to_string())
    for G in GAPS_BP:
        for dly in DELAYS_S:
            sel = R[R[f"g_at{dly}"].abs() >= G]
            if len(sel) < 3:
                continue
            cols = [f"r{dly}_x{h}" for h in EXITS_S if h > dly]
            m = sel[cols].mean().round(1).to_dict()
            w = (sel[cols] > 0).mean().round(2).to_dict()
            print(f"|gap| >= {G} bp at +{dly} s: n={len(sel)}  mean {m}  win {w}")


if __name__ == "__main__":
    main()
