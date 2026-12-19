"""Upbit KRW listings: the scheduled moment trading opens on Upbit (exploration). No race: the notice states the time.

For every up_list_krw (notice, coin) since --since: the first 1-minute candle of KRW-{coin} after the notice, from the
documented quotation API (api.upbit.com/v1/candles/minutes/1, 10 requests/s per IP, used at <= 3/s) = the open T_o.
The first minute's open/high/close in KRW, converted with the KRW-USDT close of that minute, against the global price
at T_o: Upbit's premium at its open. Then the global price path around T_o from 1 s closes (OKX USDT perp, else
Binance spot), long-signed bp vs P(T_o):
  run-up     P(T_o) / P(T_o - x) for x in 60 min, 10 min, 1 min
  after      P(T_o + x) / P(T_o) for x in 10 s .. 60 min
  trades     long from T_o - 10 min / - 1 min to T_o + x; short from T_o + 1 min / + 5 min to T_o + 60 min
  python -m moneymachine.mslab.study_upbit_open --out DIR [--since 2022-01-01]
Cache: DIR/upbit_open/opens.json, DIR/upbit_open/{src}_{coin}_{T_o}.parquet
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

CANDLES = "https://api.upbit.com/v1/candles/minutes/1"
PRE_S, POST_S = 3900, 3700


def upbit_candles(c: httpx.Client, market: str, to_ms: int) -> list[dict] | None:
    to = dt.datetime.fromtimestamp(to_ms / 1000, dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    for k in range(6):
        r = c.get(CANDLES, params={"market": market, "to": to, "count": 200})
        time.sleep(0.35)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 404:
            return None
        time.sleep(5 * 2 ** k)
    return None


def find_open(c: httpx.Client, coin: str, t: int) -> dict | None:
    """First KRW-{coin} minute candle at or after the notice (within 48 h), with KRW-USDT for that minute."""
    m = f"KRW-{coin}"
    for k in range(1, 15):
        cs = upbit_candles(c, m, t + k * 200 * 60_000)
        if cs is None:
            return None
        after = [x for x in cs if dt.datetime.fromisoformat(x["candle_date_time_utc"] + "+00:00").timestamp() * 1000 >= t - 60_000]
        if after:
            first = min(after, key=lambda x: x["candle_date_time_utc"])
            t_o = int(dt.datetime.fromisoformat(first["candle_date_time_utc"] + "+00:00").timestamp() * 1000)
            if t_o < t:                          # traded before the notice (a relisting or a market that already existed)
                return None
            usdt = upbit_candles(c, "KRW-USDT", t_o + 60_000) or []
            fx = next((float(x["trade_price"]) for x in usdt if x["candle_date_time_utc"] == first["candle_date_time_utc"]),
                      float(usdt[0]["trade_price"]) if usdt else np.nan)
            return {"t_o": t_o, "open_krw": first["opening_price"], "high_krw": first["high_price"],
                    "close_krw": first["trade_price"], "vol_krw": first["candle_acc_trade_price"], "krw_per_usdt": fx}
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--since", default="2022-01-01")
    a = ap.parse_args()
    cdir = os.path.join(a.out, "upbit_open")
    os.makedirs(cdir, exist_ok=True)
    c = httpx.Client(timeout=60, follow_redirects=True)
    api = Api()
    ns = json.load(open(os.path.join(a.out, "upbit_hist", "notices.json")))
    since = dt.datetime.fromisoformat(a.since).replace(tzinfo=dt.UTC).timestamp() * 1000
    op_path = os.path.join(cdir, "opens.json")
    opens = json.load(open(op_path)) if os.path.exists(op_path) else {}
    listed = {x["instId"]: int(x["listTime"]) for x in
              c.get("https://www.okx.com/api/v5/public/instruments", params={"instType": "SWAP"}).json()["data"]
              if x["instId"].endswith("-USDT-SWAP") and x.get("listTime")}
    rows = []
    for n in ns:
        k = classify("upbit", n["title"])
        if not k or k[0] != "up_list_krw" or n["t"] < since:
            continue
        for coin in dict.fromkeys(k[2]):
            if coin in STABLE:
                continue
            key = f"{coin}_{n['t']}"
            if key not in opens:
                opens[key] = find_open(c, coin, n["t"])
                json.dump(opens, open(op_path, "w"))
            o = opens[key]
            if not o:
                continue
            t_o = o["t_o"]
            for src in ("okx", "bn"):
                p = os.path.join(cdir, f"{src}_{coin}_{t_o}.parquet")
                if os.path.exists(p):
                    s = pd.read_parquet(p)
                else:
                    try:
                        if src == "okx":
                            inst = f"{coin}-USDT-SWAP"
                            s = okx_series(api, inst, t_o, PRE_S, POST_S) if listed.get(inst, 1 << 62) < t_o - PRE_S * 1000 else None
                        else:
                            s = bn_series(c, coin, t_o, PRE_S, POST_S)
                    except (RuntimeError, httpx.HTTPError) as e:
                        print("skip", src, coin, e, flush=True)
                        continue
                    s = s if s is not None else pd.DataFrame({"ts": [], "px": []})
                    s.to_parquet(p)
                if len(s) < 100:
                    continue
                ts, px = s.ts.to_numpy(), s.px.to_numpy()

                def at(x_ms, ts=ts, px=px):
                    j = np.searchsorted(ts, t_o + x_ms, side="right") - 1
                    return px[j] if j >= 0 and t_o + x_ms - ts[j] < 900_000 else np.nan
                p0 = at(0)
                usd = lambda krw: krw / o["krw_per_usdt"]
                rec = {"src": src, "coin": coin, "nid": n["id"], "t_notice": n["t"], "t_o": t_o,
                       "notice_to_open_min": (t_o - n["t"]) / 60_000,
                       "up_open_prem": (usd(o["open_krw"]) / p0 - 1) * 1e4, "up_high_prem": (usd(o["high_krw"]) / p0 - 1) * 1e4,
                       "up_close1m_prem": (usd(o["close_krw"]) / p0 - 1) * 1e4, "up_vol1m_usd": usd(o["vol_krw"])}
                for x in (3600, 600, 60):
                    rec[f"run{x}"] = (p0 / at(-x * 1000) - 1) * 1e4
                for x in (10, 30, 60, 120, 300, 600, 1800, 3600):
                    rec[f"a{x}"] = (at(x * 1000) / p0 - 1) * 1e4
                for e_ in (600, 60):
                    for x in (10, 60, 300, 600):
                        rec[f"L{e_}_x{x}"] = (at(x * 1000) / at(-e_ * 1000) - 1) * 1e4
                for e_ in (60, 300):
                    rec[f"S{e_}_x3600"] = -(at(3600_000) / at(e_ * 1000) - 1) * 1e4
                rows.append(rec)
                print(f"{coin:8s} {src:3s} notice->open {rec['notice_to_open_min']:6.0f} min  Upbit 1st-min high prem {rec['up_high_prem']:+6.0f}"
                      f"  run-up 10m {rec['run600']:+5.0f}  after 60s {rec['a60']:+5.0f}  10m {rec['a600']:+5.0f}  60m {rec['a3600']:+5.0f}", flush=True)
    R = pd.DataFrame(rows)
    R.to_parquet(os.path.join(a.out, "upbit_open_events.parquet"))
    pd.set_option("display.width", 250)
    cols = [c_ for c_ in R.columns if c_ not in ("src", "coin", "nid", "t_notice", "t_o")]
    for src, g in R.groupby("src"):
        n = g.groupby("nid")[cols].mean()
        print(f"\n== [{src}] opens {len(g)}  notices {len(n)}  years {pd.to_datetime(g.t_o, unit='ms').dt.year.value_counts().sort_index().to_dict()}")
        print(pd.DataFrame({"mean": n.mean(), "median": n.median(), "t": n.mean() / n.sem(), "win": (n > 0).mean(),
                            "p10": n.quantile(0.1), "p90": n.quantile(0.9)}).round(1).to_string())


if __name__ == "__main__":
    main()
