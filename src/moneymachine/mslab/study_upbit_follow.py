"""Upbit listings: follow the first bots at millisecond resolution instead of racing them (exploration).

For every Upbit listing notice (up_list_krw / up_list_other, study_announce.classify) whose coin had a Binance USDT-M perp,
one day of Binance aggTrades from the public archive (ms timestamps, buyer/seller-initiated flag):
  event window   t-120 s .. t+3600 s, every trade (t = the notice's stated second; publication is in [t, t+1 s))
  whole day      100 ms bars (last price, last buyer-initiated price) for the false-trigger scan
Trigger: price >= theta above the 1 s low (bars) / above P(t) (event window). Follower: enters at the first
buyer-initiated trade (an ask being lifted) at or after trigger + L ms; exits at the last price at entry + h.
Returns are long, in bp, gross (subtract ~10 bp taker fees and the spread for net).
False triggers: the same detector on the same coin-days, at least 1 h before / 2 h after the notice, one per 10 min.
A live version would hold a trigger only if Upbit confirms within ~10 s and exit otherwise, so the 10 s return of
false triggers is the price of a false alarm.

  python -m moneymachine.mslab.study_upbit_follow --out DIR
Cache: DIR/upbit_follow/{sym}_{t}_ev.parquet, {sym}_{t}_bars.parquet; results DIR/upbit_follow_{events,false}.parquet
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import zipfile

import httpx
import numpy as np
import pandas as pd

from moneymachine.mslab.study_announce import STABLE, classify

THETAS_BP = (50, 100, 200)
LAGS_MS = (50, 100, 200, 500, 1000)
HOLDS_S = (10, 60, 600, 3600)
NAMES = ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id", "transact_time", "is_buyer_maker"]


def load_day(sym: str, day: str, t: int, zdir: str) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """(event-window trades, whole-day 100 ms bars) for one symbol-day, or None if the archive has no file."""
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
        ev, bars = [], []
        for ch in pd.read_csv(zp, chunksize=500_000, header=hdr, names=None if hdr == 0 else NAMES,
                              usecols=["price", "transact_time", "is_buyer_maker"]):
            ts = ch.transact_time.to_numpy(np.int64)
            px = ch.price.to_numpy(np.float64)
            buy = ~ch.is_buyer_maker.astype(str).str.lower().eq("true").to_numpy()
            m = (ts >= t - 120_000) & (ts <= t + 3_600_000)
            if m.any():
                ev.append(pd.DataFrame({"ts": ts[m], "px": px[m], "buy": buy[m]}))
            b = pd.DataFrame({"bar": ts // 100, "px": px, "bpx": np.where(buy, px, np.nan)})
            g = b.groupby("bar")
            bars.append(pd.DataFrame({"px": g.px.last(), "bpx": g.bpx.last()}))
        if not bars:
            return None
        B = pd.concat(bars)
        B = B.groupby(level=0).last()           # a bar split between two chunks: keep the later part
        E = pd.concat(ev).sort_values("ts", kind="stable").reset_index(drop=True) if ev else pd.DataFrame(columns=["ts", "px", "buy"])
        return E, B.reset_index()
    finally:
        if os.path.exists(zp):
            os.remove(zp)


def follow(ts: np.ndarray, px: np.ndarray, buy: np.ndarray, trig: int) -> dict:
    out = {}
    for lag in LAGS_MS:
        j = np.searchsorted(ts, trig + lag, side="left")
        while j < len(ts) and not buy[j]:
            j += 1
        if j >= len(ts):
            continue
        e, te = px[j], ts[j]
        out[f"L{lag}_slip"] = (te - trig)
        for h in HOLDS_S:
            k = np.searchsorted(ts, te + h * 1000, side="right") - 1
            if ts[-1] >= te + h * 1000:
                out[f"L{lag}_h{h}"] = (px[k] / e - 1) * 1e4
    return out


def event_measures(E: pd.DataFrame, t: int) -> list[dict]:
    ts, px, buy = E.ts.to_numpy(), E.px.to_numpy(), E.buy.to_numpy()
    j0 = np.searchsorted(ts, t, side="left") - 1
    if j0 < 0:
        return []
    p0 = px[j0]
    rows = []
    for th in THETAS_BP:
        k = np.where((ts >= t - 2000) & (ts <= t + 120_000) & (px >= p0 * (1 + th / 1e4)))[0]
        rec = {"theta": th, "trig_ms": int(ts[k[0]] - t) if len(k) else None}
        if len(k):
            rec["at_trig_bp"] = (px[k[0]] / p0 - 1) * 1e4
            rec.update(follow(ts, px, buy, int(ts[k[0]])))
            for lag in LAGS_MS:
                jj = np.searchsorted(ts, ts[k[0]] + lag, side="left")
                if jj < len(ts):
                    rec[f"L{lag}_entry_bp"] = (px[jj] / p0 - 1) * 1e4
        rows.append(rec)
    return rows


def false_triggers(B: pd.DataFrame, t: int) -> list[dict]:
    """Detector on 100 ms bars: last price >= theta above the lowest last price of the previous 1 s."""
    bar, px, bpx = B.bar.to_numpy(), B.px.to_numpy(), B.bpx.to_numpy()
    s = pd.Series(px, index=bar)
    full = s.reindex(np.arange(bar[0], bar[-1] + 1)).ffill()
    lo = full.rolling(10, min_periods=1).min().shift(1).to_numpy()
    fb = full.index.to_numpy()
    fpx = full.to_numpy()
    bfull = pd.Series(bpx, index=bar).reindex(fb).to_numpy()
    rows = []
    for th in THETAS_BP:
        hit = np.where(fpx >= lo * (1 + th / 1e4))[0]
        last = -10**18
        for i in hit:
            tb = fb[i] * 100
            if tb - last < 600_000 or t - 3_600_000 <= tb <= t + 7_200_000:
                continue
            last = tb
            rec = {"theta": th, "trig_ts": int(tb)}
            for lag in LAGS_MS:
                j = i + max(1, lag // 100)
                while j < len(fb) and np.isnan(bfull[j]):
                    j += 1
                if j >= len(fb):
                    break
                e = bfull[j]
                for h in HOLDS_S:
                    k = j + h * 10
                    if k < len(fb):
                        rec[f"L{lag}_h{h}"] = (fpx[k] / e - 1) * 1e4
            rows.append(rec)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--since", default="2022-01-01")
    a = ap.parse_args()
    cdir = os.path.join(a.out, "upbit_follow")
    os.makedirs(cdir, exist_ok=True)
    ns = json.load(open(os.path.join(a.out, "upbit_hist", "notices.json")))
    c = httpx.Client(timeout=30)
    info = {s["symbol"]: s for s in c.get("https://fapi.binance.com/fapi/v1/exchangeInfo").json()["symbols"]}
    since = dt.datetime.fromisoformat(a.since).replace(tzinfo=dt.UTC).timestamp() * 1000
    ev = []
    for n in ns:
        k = classify("upbit", n["title"])
        if not k or k[0] not in ("up_list_krw", "up_list_other") or n["t"] < since:
            continue
        for coin in dict.fromkeys(k[2]):
            if coin in STABLE:
                continue
            sym = next((p + coin + "USDT" for p in ("", "1000", "1000000") if p + coin + "USDT" in info), coin + "USDT")
            ob = info.get(sym, {}).get("onboardDate", 0)
            if ob and ob > n["t"] - 3_600_000:
                continue                                    # perp launched after (or with) the notice
            ev.append((k[0], coin, sym, n["t"], n["id"]))
    print("listing events with a Binance perp candidate:", len(ev), flush=True)
    E_rows, F_rows = [], []
    for kind, coin, sym, t, nid in ev:
        day = dt.datetime.fromtimestamp(t / 1000, dt.UTC).strftime("%Y-%m-%d")
        pe, pb = os.path.join(cdir, f"{sym}_{t}_ev.parquet"), os.path.join(cdir, f"{sym}_{t}_bars.parquet")
        if os.path.exists(pe):
            E, B = pd.read_parquet(pe), pd.read_parquet(pb)
        else:
            try:
                got = load_day(sym, day, t, cdir)
            except (httpx.HTTPError, zipfile.BadZipFile, ValueError) as e:
                print("skip", sym, day, e, flush=True)
                continue
            if got is None:
                pd.DataFrame(columns=["ts", "px", "buy"]).to_parquet(pe)
                pd.DataFrame(columns=["bar", "px", "bpx"]).to_parquet(pb)
                continue
            E, B = got
            E.to_parquet(pe)
            B.to_parquet(pb)
        if len(E) < 20 or len(B) < 100:
            continue
        for rec in event_measures(E, t):
            E_rows.append({"kind": kind, "coin": coin, "sym": sym, "t": t, "nid": nid, **rec})
        for rec in false_triggers(B, t):
            F_rows.append({"kind": kind, "coin": coin, "sym": sym, "nid": nid, **rec})
        r1 = next((r for r in E_rows[::-1] if r["nid"] == nid and r["theta"] == 100), {})
        print(f"{kind:13s} {sym:14s} {day} trig+1% at {r1.get('trig_ms')} ms, L200 -> 10 min {r1.get('L200_h600', float('nan')):+.0f} bp;"
              f" false triggers that day {sum(1 for f in F_rows if f['nid'] == nid and f['theta'] == 100)}", flush=True)
    R, F = pd.DataFrame(E_rows), pd.DataFrame(F_rows)
    R.to_parquet(os.path.join(a.out, "upbit_follow_events.parquet"))
    F.to_parquet(os.path.join(a.out, "upbit_follow_false.parquet"))
    pd.set_option("display.width", 250)
    for kind in ("up_list_krw", "up_list_other"):
        for th in THETAS_BP:
            g = R[(R.kind == kind) & (R.theta == th)].dropna(subset=["trig_ms"])
            if len(g) < 5:
                continue
            n = g.groupby("nid").mean(numeric_only=True)
            print(f"\n== {kind} trigger +{th} bp: {len(n)} notices; bots' first move (trig) median {n.trig_ms.median():.0f} ms,"
                  f" p25 {n.trig_ms.quantile(.25):.0f}, p75 {n.trig_ms.quantile(.75):.0f}")
            cols = [f"L{lag}_h{h}" for lag in LAGS_MS for h in HOLDS_S if f"L{lag}_h{h}" in n]
            print(pd.DataFrame({"mean": n[cols].mean(), "median": n[cols].median(), "t": n[cols].mean() / n[cols].sem(),
                                "win": (n[cols] > 0).mean()}).round(1).to_string())
            print("  entry already above P(t), median bp:", {lag: round(n[f"L{lag}_entry_bp"].median()) for lag in LAGS_MS if f"L{lag}_entry_bp" in n})
    for th in THETAS_BP:
        f = F[F.theta == th]
        if len(f):
            cols = [c for c in f.columns if c.startswith("L") and f[c].notna().any()]
            print(f"\n== false triggers +{th} bp: {len(f)} on {f.nid.nunique()} coin-days"
                  f" ({len(f) / max(1, f.nid.nunique()):.1f} per coin-day)")
            print(pd.DataFrame({"mean": f[cols].mean(), "median": f[cols].median(), "win": (f[cols] > 0).mean()}).round(1).to_string())


if __name__ == "__main__":
    main()
