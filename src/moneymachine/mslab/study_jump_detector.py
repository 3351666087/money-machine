"""One jump detector on listing pumps and on ordinary days (exploration): can it tell an Upbit listing from noise?

Coin-days, Binance USDT-M perp aggTrades from the public archive (ms, buyer/seller-initiated, quantity):
  listing  the day of every Upbit listing notice (up_list_krw / up_list_other) since 2022 whose coin had a perp
  normal   random days in the last year for perps whose coin is not on an Upbit KRW market today (the listing
           candidates), at least 3 days away from any Upbit notice naming the coin; SEED fixed
100 ms bars: last price, last buyer- / seller-initiated price, buyer / seller notional.
Detector: last price >= theta above the lowest last price of the previous 1 s (one trigger per coin per 60 s).
Per trigger: jump_bp, buy_usd_1s / sell_usd_1s (notional in the trigger second), med_min_usd (the day's median
notional per minute), ratio = buy_usd_1s / med_min_usd, pre60_bp (price change over the minute before), and the
follower: buy at the first buyer-initiated price >= trigger + L ms (the ask), sell at the first seller-initiated price
>= entry + h (the bid), bp, before the 10 bp of taker fees. is_listing = trigger within [t-2 s, t+10 s] of the notice.

  python -m moneymachine.mslab.study_jump_detector --out DIR [--normal-coins 40 --days-per-coin 3]
Cache: DIR/jump_det/{sym}_{day}.parquet (bars); results DIR/jump_det_triggers.parquet
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import zipfile

import httpx
import numpy as np
import pandas as pd

from moneymachine.mslab.study_announce import PAREN, STABLE, classify

THETAS_BP = (100, 200, 300, 500, 800)
LAGS_MS = (100, 200, 500)
HOLDS_S = (5, 10, 30, 60, 600)
SEED = 20261219
NAMES = ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id", "transact_time", "is_buyer_maker"]


def day_bars(sym: str, day: str, zdir: str) -> pd.DataFrame | None:
    url = f"https://data.binance.vision/data/futures/um/daily/aggTrades/{sym}/{sym}-aggTrades-{day}.zip"
    zp = os.path.join(zdir, f"{sym}-{day}.zip")
    try:
        with httpx.stream("GET", url, timeout=600) as r:
            if r.status_code != 200:
                return None
            with open(zp, "wb") as fh:
                for chunk in r.iter_bytes(1 << 20):
                    fh.write(chunk)
        with zipfile.ZipFile(zp) as z:
            first = z.open(z.namelist()[0]).readline().decode()
        hdr = 0 if first[:1].isalpha() else None
        parts = []
        for ch in pd.read_csv(zp, chunksize=500_000, header=hdr, names=None if hdr == 0 else NAMES,
                              usecols=["price", "quantity", "transact_time", "is_buyer_maker"]):
            px = ch.price.to_numpy(np.float64)
            usd = px * ch.quantity.to_numpy(np.float64)
            sell = ch.is_buyer_maker.astype(str).str.lower().eq("true").to_numpy()
            b = pd.DataFrame({"bar": ch.transact_time.to_numpy(np.int64) // 100, "px": px,
                              "bpx": np.where(~sell, px, np.nan), "spx": np.where(sell, px, np.nan),
                              "busd": np.where(~sell, usd, 0.0), "susd": np.where(sell, usd, 0.0)})
            g = b.groupby("bar")
            parts.append(pd.DataFrame({"px": g.px.last(), "bpx": g.bpx.last(), "spx": g.spx.last(),
                                       "busd": g.busd.sum(), "susd": g.susd.sum()}))
        if not parts:
            return None
        B = pd.concat(parts)
        B = B.groupby(level=0).agg({"px": "last", "bpx": "last", "spx": "last", "busd": "sum", "susd": "sum"})
        return B.reset_index()
    finally:
        if os.path.exists(zp):
            os.remove(zp)


def triggers(B: pd.DataFrame, t_notice: int | None) -> list[dict]:
    bar = B.bar.to_numpy()
    idx = np.arange(bar[0], bar[-1] + 1)
    F = B.set_index("bar").reindex(idx)
    px = F.px.ffill().to_numpy()
    bpx, spx = F.bpx.to_numpy(), F.spx.to_numpy()
    busd, susd = F.busd.fillna(0).to_numpy(), F.susd.fillna(0).to_numpy()
    lo1 = pd.Series(px).rolling(10, min_periods=1).min().shift(1).to_numpy()
    b1 = pd.Series(busd).rolling(10, min_periods=1).sum().to_numpy()
    s1 = pd.Series(susd).rolling(10, min_periods=1).sum().to_numpy()
    per_min = pd.Series(busd + susd).groupby(idx // 600).sum()
    med_min = float(per_min[per_min > 0].median()) if (per_min > 0).any() else np.nan
    out = []
    for th in THETAS_BP:
        hit = np.where(px >= lo1 * (1 + th / 1e4))[0]
        last = -10**18
        for i in hit:
            tb = int(idx[i]) * 100
            if tb - last < 60_000:
                continue
            last = tb
            rec = {"theta": th, "trig_ts": tb, "jump_bp": (px[i] / lo1[i] - 1) * 1e4, "buy_usd_1s": b1[i], "sell_usd_1s": s1[i],
                   "med_min_usd": med_min, "pre60_bp": (px[i] / px[max(0, i - 600)] - 1) * 1e4 if i >= 600 else np.nan,
                   "is_listing": bool(t_notice and t_notice - 2000 <= tb <= t_notice + 10_000),
                   "since_notice_s": (tb - t_notice) / 1000 if t_notice else np.nan}
            for lag in LAGS_MS:
                j = i + max(1, lag // 100)
                while j < len(px) and np.isnan(bpx[j]):
                    j += 1
                if j >= len(px):
                    break
                e = bpx[j]
                for h in HOLDS_S:
                    k = j + h * 10
                    while k < len(px) and np.isnan(spx[k]):
                        k += 1
                    if k < len(px):
                        rec[f"L{lag}_h{h}"] = (spx[k] / e - 1) * 1e4
            out.append(rec)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--normal-coins", type=int, default=40)
    ap.add_argument("--days-per-coin", type=int, default=3)
    a = ap.parse_args()
    cdir = os.path.join(a.out, "jump_det")
    os.makedirs(cdir, exist_ok=True)
    c = httpx.Client(timeout=30)
    info = {s["symbol"]: s for s in c.get("https://fapi.binance.com/fapi/v1/exchangeInfo").json()["symbols"]
            if s["contractType"] == "PERPETUAL" and s["quoteAsset"] == "USDT"}
    base_of = {sym: (s["baseAsset"][4:] if s["baseAsset"].startswith("1000") else s["baseAsset"]) for sym, s in info.items()}
    ns = json.load(open(os.path.join(a.out, "upbit_hist", "notices.json")))
    mentioned: dict[str, list[int]] = {}
    for n in ns:
        for s in PAREN.findall(n["title"]):
            mentioned.setdefault(s, []).append(n["t"])
    jobs = []                                               # (kind, sym, day, t_notice)
    since = dt.datetime(2022, 1, 1, tzinfo=dt.UTC).timestamp() * 1000
    for n in ns:
        k = classify("upbit", n["title"])
        if not k or k[0] not in ("up_list_krw", "up_list_other") or n["t"] < since:
            continue
        for coin in dict.fromkeys(k[2]):
            sym = next((s for s, b in base_of.items() if b == coin), None)
            if coin in STABLE or not sym or info[sym]["onboardDate"] > n["t"] - 3_600_000:
                continue
            jobs.append(("listing", sym, dt.datetime.fromtimestamp(n["t"] / 1000, dt.UTC).strftime("%Y-%m-%d"), n["t"]))
    krw = {m["market"][4:] for m in c.get("https://api.upbit.com/v1/market/all").json() if m["market"].startswith("KRW-")}
    now = dt.datetime.now(dt.UTC)
    cands = sorted(s for s, b in base_of.items() if b not in krw and info[s]["status"] == "TRADING"
                   and info[s]["onboardDate"] < (now - dt.timedelta(days=400)).timestamp() * 1000)
    rnd = random.Random(SEED)
    for sym in rnd.sample(cands, min(a.normal_coins, len(cands))):
        days = 0
        for _ in range(50):
            d = now - dt.timedelta(days=rnd.randint(3, 365))
            ms = d.timestamp() * 1000
            if any(abs(ms - t) < 3 * 86_400_000 for t in mentioned.get(base_of[sym], [])):
                continue
            jobs.append(("normal", sym, d.strftime("%Y-%m-%d"), None))
            days += 1
            if days >= a.days_per_coin:
                break
    print(f"coin-days: listing {sum(j[0] == 'listing' for j in jobs)}, normal {sum(j[0] == 'normal' for j in jobs)}"
          f" (candidates not on Upbit KRW: {len(cands)})", flush=True)
    rows = []
    for kind, sym, day, t_n in jobs:
        p = os.path.join(cdir, f"{sym}_{day}.parquet")
        if os.path.exists(p):
            B = pd.read_parquet(p)
        else:
            try:
                B = day_bars(sym, day, cdir)
            except (httpx.HTTPError, zipfile.BadZipFile, ValueError) as e:
                print("skip", sym, day, e, flush=True)
                continue
            B = B if B is not None else pd.DataFrame(columns=["bar", "px", "bpx", "spx", "busd", "susd"])
            B.to_parquet(p)
        if len(B) < 1000:
            continue
        tr = triggers(B, t_n)
        rows += [{"kind": kind, "sym": sym, "day": day, **r} for r in tr]
        nl = sum(1 for r in tr if r["theta"] == 300 and r["is_listing"])
        print(f"{kind:7s} {sym:14s} {day}  triggers +3%: {sum(1 for r in tr if r['theta'] == 300)} (listing pump {nl})", flush=True)
    R = pd.DataFrame(rows)
    R.to_parquet(os.path.join(a.out, "jump_det_triggers.parquet"))
    R["ratio"] = R.buy_usd_1s / R.med_min_usd
    pd.set_option("display.width", 250)
    ncd = R.groupby("kind").apply(lambda g: g[["sym", "day"]].drop_duplicates().shape[0])
    for th in THETAS_BP:
        for rmin in (0, 3, 10, 30):
            g = R[(R.theta == th) & (R.ratio >= rmin)]
            L = g[g.is_listing]
            N = g[(g.kind == "normal")]
            O = g[(g.kind == "listing") & ~g.is_listing]
            print(f"theta +{th / 100:.0f}%  buy(1s)/median-minute >= {rmin:>2}:  listing pumps caught {L.sym.count()}"
                  f" | normal-day false {len(N)} = {len(N) / max(1, ncd.get('normal', 1)):.2f} per coin-day"
                  f" | listing-day other {len(O)}"
                  f"  || L200_h10 bp: pumps med {L.L200_h10.median():+.0f} mean {L.L200_h10.mean():+.0f};"
                  f" normal false med {N.L200_h10.median():+.0f} mean {N.L200_h10.mean():+.0f}", flush=True)


if __name__ == "__main__":
    main()
