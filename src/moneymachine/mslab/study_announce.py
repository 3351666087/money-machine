"""Exchange announcements -> OKX price in the next seconds and minutes (exploration, OKX public trade history ~3 months).

Announcements (fetched separately into ANN json: src, t in ms, title): Upbit trade notices (first_listed_at, to the
second) and Binance CMS 'New Cryptocurrency Listing' (48) and 'Delisting' (161) articles (releaseDate, ms).
Kinds and the side a bot would take:
  up_list_krw / up_list_other   Upbit new trading support (KRW market / BTC-USDT markets only)       long
  up_delist                     Upbit end of trading support                                          short
  up_caution / up_caution_ext   Upbit caution designation / extension                                 short
  up_warn                       Upbit caution urged (a step before designation)                       short
  up_caution_off                Upbit caution released                                                long
  bn_list_spot / bn_add / bn_list_perp   Binance spot listing / products added / new USDT-M perp      long
  bn_delist                     Binance spot delisting                                                short
For every (announcement, coin) with an OKX USDT perp (else spot) listed before it: OKX trades from t-60 s to
t+10 min and 1-minute candles to t+4 h. Side-signed bp:
  pre      side x (p(t) / p(t-60 s) - 1)                         (did it leak?)
  path     side x (p(t+x) / p(t) - 1)
  entry    taker at the last trade price at t+d, exit at t+h      (d = detection + reaction time)
Costs not subtracted (taker 5 bp perp / 10 bp spot a side plus the spread, wide in a pump).

  python -m moneymachine.mslab.study_announce --ann ann.json --out DIR
Cache: DIR/announce/{inst}_{t}.parquet (trades), {inst}_{t}_1m.json (candles)
"""
from __future__ import annotations

import argparse
import json
import os
import re

import httpx
import numpy as np
import pandas as pd

from moneymachine.mslab.study_funding import Api
from moneymachine.mslab.study_funding_bn_ticks import last_px
from moneymachine.mslab.study_listing_open import okx_trades

PATH_S = (1, 2, 5, 10, 30, 60, 120, 300, 600)
DELAYS_S = (1, 2, 3, 5, 10, 30)
EXITS_S = (30, 60, 120, 300, 600, 1800, 3600, 14400)
PAREN = re.compile(r"\(([A-Z0-9]{2,15})\)")
STABLE = {"USDT", "USDC", "FDUSD", "PYUSD", "OUSD", "JPYC", "DAI", "USDE", "USD1", "RLUSD", "USDS", "TUSD", "RWUSD"}


def classify(src: str, title: str) -> tuple[str, int, list[str]] | None:
    if src == "upbit":
        syms = PAREN.findall(title)
        if "거래지원 종료" in title:
            return "up_delist", -1, syms
        if "유의 종목 지정 해제" in title:
            return "up_caution_off", 1, syms
        if "유의 종목 지정 기간 연장" in title:
            return "up_caution_ext", -1, syms
        if "유의 종목 지정" in title:
            return "up_caution", -1, syms
        if "유의 촉구" in title:
            return "up_warn", -1, syms
        if "신규 거래지원" in title or "디지털 자산 추가" in title:
            other = ("BTC" in title or "USDT 마켓" in title) and "KRW" not in title and "원화" not in title
            return ("up_list_other" if other else "up_list_krw"), 1, syms
        return None
    if re.search(r"TradFi|bStock|Stock|JPY|Collateral|Alpha|Removal|\bMargin (?:And|and) Loans\b|Binance Margin", title):
        return None
    if src == "binance48":
        if "Futures Will Launch" in title:
            syms = [s[4:] if s.startswith("1000") else s for s in re.findall(r"\b([A-Z0-9]{2,20})USDT\b", title)]
            return "bn_list_perp", 1, syms
        if "Will List" in title or "Resume Listing" in title:
            return "bn_list_spot", 1, PAREN.findall(title)
        if "Will Add" in title:
            return "bn_add", 1, PAREN.findall(title)
        return None
    if src == "binance161" and title.startswith("Binance Will Delist"):
        m = re.search(r"Delist (.+?) on \d{4}-", title)
        return ("bn_delist", -1, re.findall(r"\b[A-Z0-9]{2,15}\b", m.group(1))) if m else None
    return None


def candles_1m(api: Api, inst: str, t0: int, t1: int) -> list[tuple[int, float]]:
    out, after = [], t1 + 60_000
    for _ in range(10):
        d = api.get("/api/v5/market/history-candles", {"instId": inst, "bar": "1m", "after": str(after), "limit": 100})
        if api.failed:
            raise RuntimeError(f"OKX history-candles failed for {inst}")
        if not d:
            break
        out += [(int(x[0]), float(x[4])) for x in d]
        oldest = min(int(x[0]) for x in d)
        if oldest <= t0:
            break
        after = oldest
    return sorted(set(z for z in out if t0 <= z[0] <= t1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cdir = os.path.join(a.out, "announce")
    os.makedirs(cdir, exist_ok=True)
    c = httpx.Client(timeout=20)
    api = Api()
    listed = {}
    for typ in ("SWAP", "SPOT"):
        for x in c.get("https://www.okx.com/api/v5/public/instruments", params={"instType": typ}).json()["data"]:
            if x["instId"].endswith(("-USDT-SWAP", "-USDT")) and x.get("listTime"):
                listed[x["instId"]] = int(x["listTime"])
    ev = []
    for x in json.load(open(a.ann)):
        k = classify(x["src"], x["title"])
        if not k:
            continue
        kind, side, syms = k
        for s in dict.fromkeys(syms):
            if s in STABLE:
                continue
            inst = next((i for i in (f"{s}-USDT-SWAP", f"{s}-USDT") if listed.get(i, 1e18) < x["t"] - 3600_000), None)
            if inst:
                ev.append((kind, side, inst, int(x["t"]), x["title"][:80]))
    ev = sorted(set(ev), key=lambda e: e[3])
    print("events with an OKX market:", len(ev), pd.Series([e[0] for e in ev]).value_counts().to_dict(), flush=True)
    res = []
    for kind, side, inst, t, title in ev:
        p = os.path.join(cdir, f"{inst}_{t}.parquet")
        if os.path.exists(p):
            tr = pd.read_parquet(p)
        else:
            try:
                tr = okx_trades(api, inst, t - 60_000, t + 600_000)
            except RuntimeError as e:
                print(e, flush=True)
                continue
            tr.to_parquet(p)
        pc = os.path.join(cdir, f"{inst}_{t}_1m.json")
        if os.path.exists(pc):
            cs = [tuple(z) for z in json.load(open(pc))]
        else:
            try:
                cs = candles_1m(api, inst, t, t + 14_400_000)
            except RuntimeError as e:
                print(e, flush=True)
                continue
            json.dump(cs, open(pc, "w"))
        if len(tr) < 5:
            print(kind, inst, "no trades", flush=True)
            continue
        ts, px = tr.ts.to_numpy(), tr.px.to_numpy()
        cts = np.array([z[0] + 60_000 for z in cs]) if cs else np.array([])   # a 1 m close is known at its end
        cpx = np.array([z[1] for z in cs]) if cs else np.array([])

        def at(tt):
            if tt <= t + 600_000:
                return last_px(ts, px, tt)
            return last_px(cts, cpx, tt) if len(cts) else np.nan

        p0, pm = last_px(ts, px, t), last_px(ts, px, t - 60_000)
        if not (p0 == p0):
            continue
        rec = {"kind": kind, "inst": inst, "t": t, "title": title, "pre": side * (p0 / pm - 1) * 1e4 if pm == pm else np.nan,
               "usd_10m": float((tr[tr.ts >= t].px * tr[tr.ts >= t].sz).sum())}
        for x in PATH_S:
            rec[f"p{x}"] = side * (at(t + x * 1000) / p0 - 1) * 1e4
        for d in DELAYS_S:
            e = at(t + d * 1000)
            for h in EXITS_S:
                if h > d:
                    rec[f"d{d}_x{h}"] = side * (at(t + h * 1000) / e - 1) * 1e4
        res.append(rec)
        print(kind, inst, title[:50], f"p2 {rec['p2']:+.0f} p60 {rec['p60']:+.0f} p600 {rec['p600']:+.0f}", flush=True)
    R = pd.DataFrame(res)
    R.to_parquet(os.path.join(a.out, "announce_events.parquet"))
    pd.set_option("display.width", 250)
    cols_p = ["pre"] + [f"p{x}" for x in PATH_S]
    for kind, g in R.groupby("kind"):
        print(f"\n== {kind}: n={len(g)} coins={g.inst.nunique()}  (side-signed bp, gross)")
        print("path mean  ", g[cols_p].mean().round(0).to_dict())
        print("path median", g[cols_p].median().round(0).to_dict())
        for d in (1, 2, 5, 10):
            cols = [f"d{d}_x{h}" for h in EXITS_S if h > d]
            print(f"entry +{d}s mean  ", g[cols].mean().round(0).to_dict())
            print(f"entry +{d}s median", g[cols].median().round(0).to_dict())
            print(f"entry +{d}s win   ", (g[cols] > 0).mean().round(2).to_dict())


if __name__ == "__main__":
    main()
