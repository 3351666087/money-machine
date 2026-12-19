"""Upbit trade notices, full history -> price path from seconds to hours after (exploration).

Notices: the Upbit announcements API, category=trade, every page (first_listed_at, to the second, KST).
Kinds and the side a bot would take: study_announce.classify.
Prices, 1 s closes, per (notice, coin), from two sources:
  okx   OKX USDT perp: 1 s candles to t+15 min, 1 m candles to t+4 h (OKX keeps 1 s candles ~6 months), if the perp was
        listed at least 1 h before the notice
  bn    Binance spot SYMUSDT: 1 s klines from the daily archive (years back), if they exist for that day
Measures (side-signed bp; P(x) = last trade before x; t = the notice's stated second, publication is in [t, t+1 s)):
  pre    P(t) / P(t-60 s)
  path   P(t+x) / P(t)
  entry  at P(t+d), exit at P(t+h)          d = detection + reaction time
Costs not subtracted (taker 5 bp perp / 10 bp spot a side plus the spread, wide in a pump).

  python -m moneymachine.mslab.study_upbit_hist --out DIR
Cache: DIR/upbit_hist/notices.json, DIR/upbit_hist/{src}_{sym}_{t}.parquet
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

from moneymachine.mslab.study_announce import STABLE, classify
from moneymachine.mslab.study_funding import Api

PATH_S = (1, 2, 3, 5, 10, 30, 60, 300, 600, 3600, 14400)
DELAYS_S = (1, 2, 3, 5, 10, 30, 60)
EXITS_S = (30, 60, 120, 300, 600, 1800, 3600, 14400)
PRE_S, POST_S = 120, 14400 + 120
UPBIT = "https://api-manager.upbit.com/api/v1/announcements"
BN_ARCHIVE = "https://data.binance.vision/data/spot/daily/klines/{s}/1s/{s}-1s-{d}.zip"


def notices(c: httpx.Client, path: str) -> list[dict]:
    if os.path.exists(path):
        return json.load(open(path))
    out, page, pages = [], 1, 1
    while page <= pages:
        for k in range(8):
            resp = c.get(UPBIT, params={"os": "web", "page": page, "per_page": 20, "category": "trade"})
            if resp.status_code == 200 and resp.headers.get("content-type", "").startswith("application/json"):
                break
            print(f"upbit page {page}: HTTP {resp.status_code} {resp.text[:120]!r}; retry in {5 * 2 ** k} s", flush=True)
            time.sleep(5 * 2 ** k)
        else:
            raise RuntimeError(f"upbit page {page} keeps failing")
        r = resp.json()["data"]
        pages = r["total_pages"]
        for n in r["notices"]:
            t = int(dt.datetime.fromisoformat(n["first_listed_at"]).timestamp() * 1000)
            out.append({"id": n["id"], "t": t, "title": n["title"]})
        page += 1
        time.sleep(0.4)
    out = sorted({n["id"]: n for n in out}.values(), key=lambda n: n["t"])
    json.dump(out, open(path, "w"), ensure_ascii=False)
    return out


def okx_series(api: Api, inst: str, t: int, pre_s: int = PRE_S, post_s: int = POST_S) -> pd.DataFrame | None:
    """1 s closes t-pre..t+15 min and 1 m closes to t+post, indexed by the time the close is known."""
    def pull(bar: str, step: int, t0: int, t1: int) -> list[tuple[int, float]]:
        out, after = [], t1 + step
        for _ in range(60):
            d = api.get("/api/v5/market/history-candles", {"instId": inst, "bar": bar, "after": str(after), "limit": 100})
            if api.failed:
                raise RuntimeError(f"OKX {bar} candles failed for {inst}")
            if not d:
                break
            out += [(int(x[0]) + step, float(x[4])) for x in d if float(x[5]) > 0 or bar != "1s"]
            oldest = min(int(x[0]) for x in d)
            if oldest <= t0:
                break
            after = oldest
        return [z for z in out if t0 <= z[0] - step <= t1]
    s1 = pull("1s", 1000, t - pre_s * 1000, t + 900_000)
    if not s1 or min(z[0] for z in s1) > t:
        return None
    m1 = [z for z in pull("1m", 60_000, t + 840_000, t + post_s * 1000) if z[0] > t + 900_000]
    return pd.DataFrame(sorted(set(s1 + m1)), columns=["ts", "px"])


def bn_series(c: httpx.Client, sym: str, t: int, pre_s: int = PRE_S, post_s: int = POST_S) -> pd.DataFrame | None:
    days = sorted({dt.datetime.fromtimestamp(x / 1000, dt.UTC).strftime("%Y-%m-%d")
                   for x in (t - pre_s * 1000, t + post_s * 1000)})
    parts = []
    for d in days:
        r = c.get(BN_ARCHIVE.format(s=f"{sym}USDT", d=d))
        if r.status_code != 200:
            return None if not parts else pd.concat(parts)
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            raw = z.read(z.namelist()[0])
        df = pd.read_csv(io.BytesIO(raw), header=None, usecols=[0, 4], names=["open", "px"])
        if not str(df.open.iloc[0]).lstrip("-").isdigit():
            df = df.iloc[1:]
        df = df.astype({"open": "int64", "px": "float64"})
        if df.open.iloc[0] > 10**14:                    # microseconds since 2025
            df["open"] //= 1000
        df["ts"] = df.open + 1000
        parts.append(df[(df.ts >= t - pre_s * 1000) & (df.ts <= t + post_s * 1000 + 1000)][["ts", "px"]])
    s = pd.concat(parts)
    return s if len(s) and s.ts.min() <= t else None


def measure(s: pd.DataFrame, t: int, side: int) -> dict:
    ts, px = s.ts.to_numpy(), s.px.to_numpy()

    def at(x_ms: int) -> float:
        j = np.searchsorted(ts, t + x_ms, side="right") - 1
        return px[j] if j >= 0 and t + x_ms - ts[j] < 3_600_000 else np.nan
    p0 = at(0)
    rec = {"pre": side * (p0 / at(-60_000) - 1) * 1e4}
    for x in PATH_S:
        rec[f"p{x}"] = side * (at(x * 1000) / p0 - 1) * 1e4
    for d in DELAYS_S:
        e = at(d * 1000)
        for h in EXITS_S:
            if h > d:
                rec[f"d{d}_x{h}"] = side * (at(h * 1000) / e - 1) * 1e4
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cdir = os.path.join(a.out, "upbit_hist")
    os.makedirs(cdir, exist_ok=True)
    c = httpx.Client(timeout=60, follow_redirects=True)
    api = Api()
    ns = notices(c, os.path.join(cdir, "notices.json"))
    listed = {x["instId"]: int(x["listTime"]) for x in
              c.get("https://www.okx.com/api/v5/public/instruments", params={"instType": "SWAP"}).json()["data"]
              if x["instId"].endswith("-USDT-SWAP") and x.get("listTime")}
    ev = []
    for n in ns:
        k = classify("upbit", n["title"])
        if k:
            for s in dict.fromkeys(k[2]):
                if s not in STABLE:
                    ev.append((k[0], k[1], s, n["t"], n["id"], n["title"][:60]))
    print(f"notices {len(ns)} from {dt.datetime.fromtimestamp(ns[0]['t'] / 1000, dt.UTC):%Y-%m-%d}; (notice, coin) events {len(ev)}",
          pd.Series([e[0] for e in ev]).value_counts().to_dict(), flush=True)
    rows = []
    for kind, side, sym, t, nid, title in ev:
        for src in ("okx", "bn"):
            p = os.path.join(cdir, f"{src}_{sym}_{t}.parquet")
            if os.path.exists(p):
                s = pd.read_parquet(p)
            else:
                try:
                    if src == "okx":
                        inst = f"{sym}-USDT-SWAP"
                        s = okx_series(api, inst, t) if listed.get(inst, 1 << 62) < t - 3_600_000 else None
                    else:
                        s = bn_series(c, sym, t)
                except (RuntimeError, httpx.HTTPError, zipfile.BadZipFile) as e:
                    print("skip", src, sym, t, e, flush=True)
                    continue
                s = s if s is not None else pd.DataFrame({"ts": [], "px": []})
                s.to_parquet(p)
            if len(s) < 10:
                continue
            rec = {"kind": kind, "src": src, "sym": sym, "t": t, "nid": nid, "title": title, **measure(s, t, side)}
            rows.append(rec)
            print(f"{kind:14s} {src:3s} {sym:8s} {dt.datetime.fromtimestamp(t / 1000, dt.UTC):%Y-%m-%d %H:%M:%S}"
                  f" p2 {rec['p2']:+6.0f} p10 {rec['p10']:+6.0f} p600 {rec['p600']:+6.0f}", flush=True)
    R = pd.DataFrame(rows)
    R["year"] = pd.to_datetime(R.t, unit="ms").dt.year
    R.to_parquet(os.path.join(a.out, "upbit_hist_events.parquet"))
    pd.set_option("display.width", 250)
    ent = [f"d{d}_x{h}" for d in (2, 5, 10, 30) for h in (60, 600, 3600, 14400) if h > d]
    for (kind, src), g in R.groupby(["kind", "src"]):
        if len(g) < 5:
            continue
        per_notice = g.groupby("nid")[["pre"] + [f"p{x}" for x in PATH_S] + ent].mean()
        print(f"\n== {kind} [{src}]  events {len(g)}  notices {len(per_notice)}  years {g.year.value_counts().sort_index().to_dict()}")
        tab = pd.DataFrame({"mean": per_notice.mean(), "median": per_notice.median(),
                            "t": per_notice.mean() / per_notice.sem(), "win": (per_notice > 0).mean(),
                            "p10": per_notice.quantile(0.1), "p90": per_notice.quantile(0.9)})
        print(tab.round(1).to_string())


if __name__ == "__main__":
    main()
