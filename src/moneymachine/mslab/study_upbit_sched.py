"""Upbit KRW listings: the stated trading start time S vs the first traded minute T_o (exploration).

Upbit's listing notices state each coin's trading start ("거래지원 개시 시점", possibly moved by later updates of the same
notice) and, in recent notices, that buy orders are blocked for about 5 minutes after the start. This reads every
listing notice body once, newest first (pub-info.upbit.com, one request per BODY_GAP_S: one IP gets about 10 requests a
minute across Upbit's notice hosts, and the live watcher already uses 7.5 of them: on 2026-12-19 one extra read per
30 s pushed the watcher into a 429 after 3 minutes, so run this only with --max-fetch 0 or when the watcher is stopped),
parses each coin's final S and markets (upbit_rec.open_times), joins the first traded minute T_o from
study_upbit_open (DIR/upbit_open/opens.json) and prints T_o - S by year. Then the global price around S, as
study_upbit_open measures around T_o (1 s closes: OKX perp, else Binance spot, from its cache or fetched).
  python -m moneymachine.mslab.study_upbit_sched --out DIR [--since 2022-01-01]
Cache: DIR/upbit_open/bodies.json; results DIR/upbit_sched.parquet
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time

import httpx
import numpy as np
import pandas as pd

from moneymachine.mslab.study_announce import STABLE, classify
from moneymachine.mslab.study_funding import Api
from moneymachine.mslab.study_upbit_hist import bn_series, okx_series
from moneymachine.mslab.upbit_rec import open_times

BODY = "https://pub-info.upbit.com/api/v1/announcements/{}"
BODY_GAP_S = 30.0
PRE_S, POST_S = 900, 3700


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--since", default="2022-01-01")
    ap.add_argument("--max-fetch", type=int, default=10**6, help="read at most this many missing bodies (0: cached only)")
    a = ap.parse_args()
    cdir = os.path.join(a.out, "upbit_open")
    ns = json.load(open(os.path.join(a.out, "upbit_hist", "notices.json")))
    opens = json.load(open(os.path.join(cdir, "opens.json")))
    bp = os.path.join(cdir, "bodies.json")
    bodies = json.load(open(bp)) if os.path.exists(bp) else {}
    since = dt.datetime.fromisoformat(a.since).replace(tzinfo=dt.UTC).timestamp() * 1000
    todo = []
    for n in ns:
        k = classify("upbit", n["title"])
        if k and k[0] == "up_list_krw" and n["t"] >= since:
            todo.append((n, [c for c in dict.fromkeys(k[2]) if c not in STABLE]))
    c = httpx.Client(timeout=30, headers={"Accept": "application/json"})
    missing = sorted((n for n, _ in todo if str(n["id"]) not in bodies), key=lambda n: -n["t"])[:a.max_fetch]
    print(f"{len(todo)} KRW listing notices, {len(bodies)} bodies cached, {len(missing)} to read (~{len(missing) * BODY_GAP_S / 60:.0f} min)", flush=True)
    for n in missing:
        for k in range(5):
            r = c.get(BODY.format(n["id"]), params={"os": "web"})
            if r.status_code == 200:
                bodies[str(n["id"])] = r.json()["data"].get("body") or ""
                break
            print("body", n["id"], "HTTP", r.status_code, "- waiting 15 min", flush=True)
            time.sleep(900)
        json.dump(bodies, open(bp, "w"))
        time.sleep(BODY_GAP_S)
    api = Api()
    listed = {x["instId"]: int(x["listTime"]) for x in
              c.get("https://www.okx.com/api/v5/public/instruments", params={"instType": "SWAP"}).json()["data"]
              if x["instId"].endswith("-USDT-SWAP") and x.get("listTime")}
    rows = []
    for n, coins in todo:
        if str(n["id"]) not in bodies:
            continue
        ot = open_times(bodies.get(str(n["id"]), ""), coins, n["t"])
        for coin in coins:
            v = ot.get(coin, {})
            o = opens.get(f"{coin}_{n['t']}")
            rec = {"nid": n["id"], "coin": coin, "t_notice": n["t"], "S": v.get("t_o"), "S_src": v.get("src"), "S_text": v.get("text"),
                   "markets": v.get("markets"), "T_o": o["t_o"] if o else None, "year": pd.Timestamp(n["t"], unit="ms").year}
            if rec["S"] and rec["T_o"]:
                rec["To_minus_S_min"] = (rec["T_o"] - rec["S"]) / 60_000
            if rec["S"] and "KRW" in (rec["markets"] or "KRW"):
                S = rec["S"]
                for src in ("okx", "bn"):
                    p = os.path.join(cdir, f"{src}_{coin}_S{S}.parquet")
                    if os.path.exists(p):
                        s = pd.read_parquet(p)
                    else:
                        try:
                            inst = f"{coin}-USDT-SWAP"
                            s = (okx_series(api, inst, S, PRE_S, POST_S) if listed.get(inst, 1 << 62) < S - PRE_S * 1000 else None) \
                                if src == "okx" else bn_series(c, coin, S, PRE_S, POST_S)
                        except (RuntimeError, httpx.HTTPError) as e:
                            print("skip", src, coin, e, flush=True)
                            s = None
                        s = s if s is not None else pd.DataFrame({"ts": [], "px": []})
                        s.to_parquet(p)
                    if len(s) < 100:
                        continue
                    ts, px = s.ts.to_numpy(), s.px.to_numpy()

                    def at(x_ms, ts=ts, px=px, S=S):
                        j = np.searchsorted(ts, S + x_ms, side="right") - 1
                        return px[j] if j >= 0 and S + x_ms - ts[j] < 900_000 else np.nan
                    p0 = at(0)
                    for x in (-600, -300, -60, 60, 240, 290, 300, 310, 330, 360, 420, 600, 900, 1800, 3600):
                        rec[f"{src}_{x}"] = (at(x * 1000) / p0 - 1) * 1e4
            rows.append(rec)
    R = pd.DataFrame(rows)
    R.to_parquet(os.path.join(a.out, "upbit_sched.parquet"))
    pd.set_option("display.width", 250)
    k = R[R.markets.fillna("KRW").str.contains("KRW")]
    print(f"\nKRW (notice, coin): {len(k)}; S parsed {k.S.notna().sum()} (from updates {(k.S_src == 'update').sum()}); with T_o {k.T_o.notna().sum()}")
    print("unparsed S texts:", k[k.S.isna()].S_text.value_counts().head(8).to_dict())
    d = k.dropna(subset=["To_minus_S_min"])
    print("\nT_o - S (min) by year:")
    print(d.groupby("year").To_minus_S_min.describe(percentiles=[.1, .25, .5, .75, .9]).round(1).to_string())
    print("share exactly 5 min:", d.groupby("year").To_minus_S_min.apply(lambda x: (x == 5).mean()).round(2).to_dict(),
          " exactly 0:", d.groupby("year").To_minus_S_min.apply(lambda x: (x == 0).mean()).round(2).to_dict())
    for src in ("okx", "bn"):
        cols = [c_ for c_ in R.columns if c_.startswith(src + "_")]
        g = k.dropna(subset=cols[:1])
        if len(g) < 5:
            continue
        print(f"\n== [{src}] global price vs P(S), bp, {len(g)} coins ({g.year.value_counts().sort_index().to_dict()})")
        print(pd.DataFrame({"mean": g[cols].mean(), "median": g[cols].median(), "t": g[cols].mean() / g[cols].sem(),
                            "win": (g[cols] > 0).mean()}).round(1).to_string())


if __name__ == "__main__":
    main()
