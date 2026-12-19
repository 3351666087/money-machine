"""Binance USDT-M perp launches: a short from the open + d to the open + h (exploration, Binance public archive).

Universe: perps in exchangeInfo (onboardDate) launched in the last YEARS years; delisted perps are missing (survivorship
works against the short: the dead ones mostly fell). Prices: 1 m klines from the daily archive (futures/um/daily/klines);
the open = the first 1 m candle with volume. Funding: fapi/v1/fundingRate during the hold (a short receives a positive
rate). Control: BTCUSDT over the same window. Short-signed bp; costs 10 bp (taker in and out) subtracted in 'net'.

  python -m moneymachine.mslab.study_bn_newperp --out DIR [--years 3]
Cache: DIR/bn_newperp/{sym}.parquet (1 m closes, first 8 days), {sym}_fund.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import time
import zipfile

import httpx
import numpy as np
import pandas as pd

FAPI = "https://fapi.binance.com"
ARCH = "https://data.binance.vision/data/futures/um/daily/klines/{s}/1m/{s}-1m-{d}.zip"
DELAYS_M = (5, 60)
EXITS_M = (60, 240, 1440, 4320, 10080)
DAYS = 8


def kline_day(c: httpx.Client, sym: str, d: str) -> pd.DataFrame | None:
    r = c.get(ARCH.format(s=sym, d=d))
    if r.status_code != 200:
        return None
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        raw = z.read(z.namelist()[0])
    df = pd.read_csv(io.BytesIO(raw), header=None, usecols=[0, 4, 5], names=["open", "px", "vol"])
    if not str(df.open.iloc[0]).isdigit():
        df = df.iloc[1:]
    return df.astype({"open": "int64", "px": "float64", "vol": "float64"})


def days_from(t0: int, ndays: int) -> list[str]:
    return [dt.datetime.fromtimestamp(t0 / 1000 + 86400 * k, dt.UTC).strftime("%Y-%m-%d") for k in range(ndays)]


def klines(c: httpx.Client, sym: str, t0: int, ndays: int, cache: dict | None = None) -> pd.DataFrame:
    parts = []
    for d in days_from(t0, ndays):
        if cache is not None and d in cache:
            df = cache[d]
        else:
            df = kline_day(c, sym, d)
            if cache is not None:
                cache[d] = df
        if df is not None:
            parts.append(df)
    if not parts:
        return pd.DataFrame({"open": [], "px": [], "vol": []})
    return pd.concat(parts).drop_duplicates("open").sort_values("open")


def funding(c: httpx.Client, sym: str, t0: int, t1: int) -> list[tuple[int, float]]:
    out, start = [], t0
    while start < t1:
        for k in range(8):
            try:
                r = c.get(FAPI + "/fapi/v1/fundingRate", params={"symbol": sym, "startTime": start, "endTime": t1, "limit": 1000})
                if r.status_code == 200 and r.headers.get("content-type", "").startswith("application/json"):
                    break
                print(f"fundingRate {sym}: HTTP {r.status_code} {r.text[:80]!r}", flush=True)
            except httpx.HTTPError as e:
                print(f"fundingRate {sym}: {e}", flush=True)
            time.sleep(min(300, 15 * 2 ** k))
        else:
            raise RuntimeError(f"fundingRate keeps failing for {sym}")
        js = r.json()
        if not js:
            break
        out += [(int(x["fundingTime"]), float(x["fundingRate"])) for x in js]
        if len(js) < 1000:
            break
        start = int(js[-1]["fundingTime"]) + 1
        time.sleep(0.3)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--years", type=float, default=3)
    a = ap.parse_args()
    cdir = os.path.join(a.out, "bn_newperp")
    os.makedirs(cdir, exist_ok=True)
    c = httpx.Client(timeout=60, follow_redirects=True)
    info = c.get(FAPI + "/fapi/v1/exchangeInfo").json()["symbols"]
    now = time.time() * 1000
    perps = sorted((s for s in info if s["contractType"] == "PERPETUAL" and s["quoteAsset"] == "USDT"
                    and now - a.years * 365 * 86400_000 < s["onboardDate"] < now - DAYS * 86400_000),
                   key=lambda s: s["onboardDate"])
    print("launches:", len(perps), flush=True)
    btc_days: dict = {}
    rows = []
    for s in perps:
        sym, ob = s["symbol"], s["onboardDate"]
        p = os.path.join(cdir, f"{sym}.parquet")
        k = pd.read_parquet(p) if os.path.exists(p) else klines(c, sym, ob, DAYS)
        if not os.path.exists(p):
            k.to_parquet(p)
        k = k[k.vol > 0]
        if len(k) < 60:
            continue
        t_open = int(k.open.iloc[0])
        ts, px = k.open.to_numpy() + 60_000, k.px.to_numpy()

        def at(t, ts=ts, px=px):
            j = np.searchsorted(ts, t, side="right") - 1
            return px[j] if j >= 0 and t - ts[j] < 6 * 3600_000 else np.nan
        bk = klines(c, "BTCUSDT", t_open, DAYS, btc_days)
        bts, bpx = bk.open.to_numpy() + 60_000, bk.px.to_numpy()
        fp = os.path.join(cdir, f"{sym}_fund.json")
        if os.path.exists(fp):
            fr = json.load(open(fp))
        else:
            fr = funding(c, sym, t_open, t_open + DAYS * 86400_000)
            json.dump(fr, open(fp, "w"))
        rec = {"sym": sym, "open": dt.datetime.fromtimestamp(t_open / 1000, dt.UTC).strftime("%Y-%m-%d %H:%M"), "t_open": t_open}
        for d in DELAYS_M:
            e = at(t_open + d * 60_000)
            for h in EXITS_M:
                if h <= d:
                    continue
                t_in, t_out = t_open + d * 60_000, t_open + h * 60_000
                x = at(t_out)
                f = sum(r for t, r in fr if t_in < t <= t_out)
                jb0 = np.searchsorted(bts, t_in, side="right") - 1
                jb1 = np.searchsorted(bts, t_out, side="right") - 1
                b = (bpx[jb1] / bpx[jb0] - 1) * 1e4 if jb0 >= 0 and jb1 >= 0 else np.nan
                seg = px[(ts > t_in) & (ts <= t_out)]
                rec[f"d{d}_x{h}"] = -(x / e - 1) * 1e4
                rec[f"d{d}_x{h}_net"] = rec[f"d{d}_x{h}"] + f * 1e4 - 10
                rec[f"d{d}_x{h}_vsbtc"] = rec[f"d{d}_x{h}_net"] + b
                rec[f"d{d}_x{h}_fund"] = f * 1e4
                rec[f"d{d}_x{h}_worst"] = (seg.max() / e - 1) * 1e4 if len(seg) else np.nan
        rows.append(rec)
        print(sym, rec["open"], f"short 5m->1d net {rec.get('d5_x1440_net', np.nan):+.0f} worst {rec.get('d5_x1440_worst', np.nan):+.0f}", flush=True)
    R = pd.DataFrame(rows)
    R["year"] = R.open.str[:4]
    R["day"] = R.open.str[:10]
    R.to_parquet(os.path.join(a.out, "bn_newperp_events.parquet"))
    pd.set_option("display.width", 250)
    for d in DELAYS_M:
        for h in EXITS_M:
            if h <= d:
                continue
            col = f"d{d}_x{h}"
            g = R.dropna(subset=[col])
            byday = g.groupby("day")[[col + "_net", col + "_vsbtc"]].mean()
            print(f"\n== short open+{d}m -> open+{h}m  n={len(g)} launch-days={len(byday)}")
            for c_ in (col, col + "_fund", col + "_net", col + "_vsbtc", col + "_worst"):
                s = g[c_]
                print(f"  {c_:22s} mean {s.mean():8.1f} median {s.median():8.1f} t {s.mean() / s.sem():5.2f} win {(s > 0).mean():.2f}"
                      f"  p10 {s.quantile(.1):8.1f} p90 {s.quantile(.9):8.1f}")
            print(f"  by launch day: net mean {byday[col + '_net'].mean():.1f} t {byday[col + '_net'].mean() / byday[col + '_net'].sem():.2f};"
                  f" vs BTC mean {byday[col + '_vsbtc'].mean():.1f} t {byday[col + '_vsbtc'].mean() / byday[col + '_vsbtc'].sem():.2f}")
            print("  by year (net):", g.groupby("year")[col + "_net"].agg(["count", "mean", "median"]).round(0).to_dict("index"))


if __name__ == "__main__":
    main()
