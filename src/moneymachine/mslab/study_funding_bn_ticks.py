"""Binance-only extreme funding settlements: does OKX follow within milliseconds, and does it come back? (exploration)

Coins: OKX USDT perps also listed on Binance, the lab universe (77, in sample: the 1 s study_funding_bn found +36 bp
in the first second and -51 by 60 s on 26 events, 4 coins) and the out-of-sample set (fund_all, 162 coins).
Events: every Binance settlement in the last ~90 days with |rate| >= MIN_ABS at which OKX does not settle that coin
(no OKX funding time within 5 s). Data: OKX trades T-10 s .. T+70 s (history-trades) and Binance aggTrades for the
same window. Payer = Binance's payer side (rate > 0: long). bp numbers are payer-signed, before costs.

  path      payer x (last price at T+x / last price before T - 1), OKX and Binance
  follow    OKX taker entry at T+d (last OKX trade price at that instant), exit at T+h
  trigger   entry 35 ms after Binance's payer move from T first reaches +X bp, exit at T+h
  fade      receiver side on OKX: entry at T+1 s / T+2 s, exit at T+30 / T+60 s

  python -m moneymachine.mslab.study_funding_bn_ticks --out DIR --all DIR2 [--days 90] [--min-abs 0.002]
Caches: DIR2/funding_bn/{sym}.json (Binance rates), DIR2/bn_ticks/{inst}_{T}_{okx|bn}.parquet
"""
from __future__ import annotations

import argparse
import json
import os
import time
import zipfile

import httpx
import numpy as np
import pandas as pd

from moneymachine.mslab.study_funding import Api
from moneymachine.mslab.study_funding_bn import bn_rates
from moneymachine.mslab.study_funding_ticks import trades_around

POINTS_MS = (-5000, -1000, 50, 100, 200, 300, 500, 1000, 2000, 5000, 10000, 30000, 60000)
DELAYS_MS = (50, 100, 200, 300, 500, 1000)
EXITS_MS = (1000, 2000, 5000, 10000, 30000, 60000)
TRIG_BP = (10, 20)
REACT_MS = 35


def bn_aggtrades(c: httpx.Client, sym: str, t0: int, t1: int) -> pd.DataFrame:
    rows, start = [], t0
    for _ in range(60):
        r = c.get("https://fapi.binance.com/fapi/v1/aggTrades", params={"symbol": sym, "startTime": start, "endTime": t1,
                                                                         "limit": 1000})
        if r.status_code in (418, 429):
            time.sleep(30)
            continue
        d = r.json() if r.status_code == 200 else []
        time.sleep(0.6)                                  # aggTrades weight 20, limit 2400 a minute
        if not d:
            break
        rows += [(int(x["T"]), float(x["p"]), float(x["q"])) for x in d]
        if len(d) < 1000:
            break
        start = int(d[-1]["T"]) + 1
        if start > t1:
            break
    return pd.DataFrame(rows, columns=["ts", "px", "sz"]).drop_duplicates().sort_values("ts").reset_index(drop=True)


def bn_archive_windows(sym: str, windows: list[tuple[int, int]], zdir: str) -> list[pd.DataFrame]:
    """Binance USDT-M aggTrades for several [t0, t1] ms windows from the daily files on data.binance.vision (the REST
    endpoint only searches the last 2 days). Each day's zip is downloaded once, read in chunks, then deleted."""
    os.makedirs(zdir, exist_ok=True)
    days = sorted({time.strftime("%Y-%m-%d", time.gmtime(t / 1000)) for w in windows for t in w})
    parts: list[list[pd.DataFrame]] = [[] for _ in windows]
    for day in days:
        url = f"https://data.binance.vision/data/futures/um/daily/aggTrades/{sym}/{sym}-aggTrades-{day}.zip"
        zp = os.path.join(zdir, f"{sym}-{day}.zip")
        try:
            with httpx.stream("GET", url, timeout=300) as r:
                if r.status_code != 200:
                    print("archive missing", sym, day, r.status_code, flush=True)
                    continue
                with open(zp, "wb") as fh:
                    for chunk in r.iter_bytes(1 << 20):
                        fh.write(chunk)
            with zipfile.ZipFile(zp) as z:
                first = z.open(z.namelist()[0]).readline().decode()
            hdr = 0 if first[:1].isalpha() else None
            names = ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id", "transact_time", "is_buyer_maker"]
            for ch in pd.read_csv(zp, chunksize=400_000, header=hdr, names=None if hdr == 0 else names,
                                  usecols=["price", "quantity", "transact_time"]):
                tt = ch.transact_time.to_numpy()
                for i, (a, b) in enumerate(windows):
                    m = (tt >= a) & (tt <= b)
                    if m.any():
                        parts[i].append(pd.DataFrame({"ts": tt[m], "px": ch.price.to_numpy()[m], "sz": ch.quantity.to_numpy()[m]}))
        finally:
            if os.path.exists(zp):
                os.remove(zp)
    return [pd.concat(p).drop_duplicates().sort_values("ts").reset_index(drop=True) if p
            else pd.DataFrame(columns=["ts", "px", "sz"]) for p in parts]


def bn_trades(c: httpx.Client, sym: str, windows: list[tuple[int, int]], zdir: str) -> list[pd.DataFrame]:
    """REST for windows in the last 30 h (the archive is published the next day), the archive for older ones."""
    now = time.time() * 1000
    out: list[pd.DataFrame | None] = [None] * len(windows)
    old = [i for i, w in enumerate(windows) if w[1] < now - 30 * 3600_000]
    for i, w in enumerate(windows):
        if i not in old:
            out[i] = bn_aggtrades(c, sym, *w)
    if old:
        for i, df in zip(old, bn_archive_windows(sym, [windows[i] for i in old], zdir)):
            out[i] = df
    return out


def bn_symbols() -> dict[str, str]:
    """OKX USDT perp -> Binance USDT-M perpetual of the same coin: same base (or 1000 x base), last prices within 3%
    (tickers alone are not enough: some names are stocks or gold on one venue)."""
    c = httpx.Client(timeout=20)
    okx = {d["instId"]: float(d["last"]) for d in c.get("https://www.okx.com/api/v5/market/tickers",
                                                       params={"instType": "SWAP"}).json()["data"] if d["last"]}
    info = c.get("https://fapi.binance.com/fapi/v1/exchangeInfo").json()["symbols"]
    live = {s["symbol"] for s in info if s.get("contractType") == "PERPETUAL" and s.get("quoteAsset") == "USDT"
            and s.get("status") == "TRADING"}
    px = {d["symbol"]: float(d["price"]) for d in c.get("https://fapi.binance.com/fapi/v1/ticker/price").json()}
    out = {}
    for inst, p in okx.items():
        if not inst.endswith("-USDT-SWAP") or p <= 0:
            continue
        base = inst.split("-")[0]
        for sym, scale in ((f"{base}USDT", 1.0), (f"1000{base}USDT", 1000.0), (f"1000000{base}USDT", 1e6)):
            if sym in live and sym in px and abs(px[sym] / (p * scale) - 1) < 0.03:
                out[inst] = sym
                break
    return out


def last_px(ts: np.ndarray, px: np.ndarray, t: float) -> float:
    j = np.searchsorted(ts, t, side="right") - 1
    return px[j] if j >= 0 else np.nan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="lab data dir (universe.json, funding/)")
    ap.add_argument("--all", required=True, help="out-of-sample dir (universe.json, funding/)")
    ap.add_argument("--days", type=float, default=90)
    ap.add_argument("--min-abs", type=float, default=0.002)
    a = ap.parse_args()
    bn_of = bn_symbols()
    coins = []
    for d, tag in ((a.out, "in"), (a.all, "oos")):
        for x in json.load(open(os.path.join(d, "universe.json"))):
            sym = x.get("bn") or bn_of.get(x["inst"])
            if sym:
                coins.append((x["inst"], sym, tag, os.path.join(d, "funding", f"{x['inst']}.json")))
    print("coins with a Binance perp:", {t: sum(1 for c in coins if c[2] == t) for t in ("in", "oos")}, flush=True)
    rdir, cdir = os.path.join(a.all, "funding_bn"), os.path.join(a.all, "bn_ticks")
    os.makedirs(rdir, exist_ok=True)
    os.makedirs(cdir, exist_ok=True)
    c = httpx.Client(timeout=20, transport=httpx.HTTPTransport(local_address="0.0.0.0"))
    api = Api()
    now = time.time() * 1000
    events = []
    for inst, sym, tag, okx_path in coins:
        rp = os.path.join(rdir, f"{sym}.json")
        if os.path.exists(rp):
            rs = json.load(open(rp))
        else:
            rs = bn_rates(c, sym, a.days)
            json.dump(rs, open(rp, "w"))
        okx_t = np.array(sorted(r["t"] for r in json.load(open(okx_path)))) if os.path.exists(okx_path) else np.array([])
        for r in rs:
            if abs(r["f"]) < a.min_abs or r["t"] > now - 300_000 or r["t"] < now - a.days * 86400_000:
                continue
            if len(okx_t) and np.min(np.abs(okx_t - r["t"])) < 5_000:
                continue                                  # OKX settles too: not a Binance-only event
            if not len(okx_t):
                continue                                  # no OKX funding history: can't tell
            events.append((inst, sym, tag, r["t"] - r["t"] % 1000, r["f"]))
    print("Binance-only events", len(events), "coins", len({e[0] for e in events}), flush=True)
    by_sym: dict[str, list[tuple[str, int]]] = {}
    for inst, sym, tag, T, f in events:
        pb = os.path.join(cdir, f"{inst}_{T}_bn.parquet")
        if not os.path.exists(pb) or len(pd.read_parquet(pb)) == 0:
            by_sym.setdefault(sym, []).append((inst, T))
    for sym, evs in by_sym.items():
        dfs = bn_trades(c, sym, [(T - 10_000, T + 70_000) for _, T in evs], os.path.join(a.all, "bn_zip"))
        for (inst, T), df in zip(evs, dfs):
            df.to_parquet(os.path.join(cdir, f"{inst}_{T}_bn.parquet"))
        print("binance", sym, len(evs), "windows,", sum(len(d) for d in dfs), "trades", flush=True)
    res = []
    for k, (inst, sym, tag, T, f) in enumerate(sorted(events, key=lambda e: -abs(e[4]))):
        po, pb = os.path.join(cdir, f"{inst}_{T}_okx.parquet"), os.path.join(cdir, f"{inst}_{T}_bn.parquet")
        if os.path.exists(po):
            to = pd.read_parquet(po)
        else:
            to = trades_around(api, inst, T)
            to.to_parquet(po)
        tb = pd.read_parquet(pb)
        if k % 20 == 0:
            print(k, "/", len(events), inst, len(to), len(tb), flush=True)
        if len(to) < 10 or len(tb) < 10:
            continue
        payer = 1 if f > 0 else -1
        ots, opx = to.ts.to_numpy(), to.px.to_numpy()
        bts, bpx = tb.ts.to_numpy(), tb.px.to_numpy()
        o0, b0 = last_px(ots, opx, T - 1), last_px(bts, bpx, T - 1)
        if not (o0 == o0 and b0 == b0):
            continue
        rec = {"inst": inst, "tag": tag, "T": T, "f": f, "absf": abs(f)}
        for x in POINTS_MS:
            rec[f"o{x}"] = payer * (last_px(ots, opx, T + x) / o0 - 1) * 1e4
            rec[f"b{x}"] = payer * (last_px(bts, bpx, T + x) / b0 - 1) * 1e4
        for dly in DELAYS_MS:
            e = last_px(ots, opx, T + dly)
            for h in EXITS_MS:
                if h > dly:
                    rec[f"f{dly}_x{h}"] = payer * (last_px(ots, opx, T + h) / e - 1) * 1e4
        bm = payer * (bpx / b0 - 1) * 1e4
        after = bts >= T
        for X in TRIG_BP:
            hit = np.nonzero(after & (bm >= X) & (bts <= T + 10_000))[0]
            if len(hit):
                t_e = bts[hit[0]] + REACT_MS
                rec[f"trig{X}_ms"] = t_e - T
                e = last_px(ots, opx, t_e)
                rec[f"trig{X}_okx_already"] = payer * (e / o0 - 1) * 1e4
                for h in EXITS_MS:
                    if T + h > t_e:
                        rec[f"t{X}_x{h}"] = payer * (last_px(ots, opx, T + h) / e - 1) * 1e4
        for ent in (1000, 2000):
            e = last_px(ots, opx, T + ent)
            for h in (30000, 60000):
                rec[f"fade{ent}_x{h}"] = -payer * (last_px(ots, opx, T + h) / e - 1) * 1e4
        res.append(rec)
    R = pd.DataFrame(res)
    R.to_parquet(os.path.join(a.all, "bn_ticks_events.parquet"))
    if not len(R):
        print("no events")
        return

    def table(g, cols, title):
        t = g[cols].agg(["mean", "sem"]).T
        t["win"] = (g[cols] > 0).mean()
        print(f"\n{title}  n={len(g)} coins={g.inst.nunique()} (top: {g.inst.value_counts().head(4).to_dict()})")
        print(t.round(1).to_string())

    paths = [f"o{x}" for x in POINTS_MS] + [f"b{x}" for x in POINTS_MS]
    follow = [c for c in R.columns if c.startswith(("f50_", "f100_", "f200_", "f300_", "f500_", "f1000_"))]
    trig = [c for c in R.columns if c.startswith(("t10_", "t20_", "trig"))]
    fade = [c for c in R.columns if c.startswith("fade")]
    for lo, hi, name in ((0.002, 0.003, "0.2-0.3%"), (0.003, 1, ">=0.3%")):
        for tag in ("in", "oos"):
            g = R[(R.absf >= lo) & (R.absf < hi) & (R.tag == tag)]
            if len(g) < 3:
                continue
            table(g, paths, f"== {name} {tag}: paths (payer bp, OKX o*, Binance b*)")
            table(g, follow + trig + fade, f"== {name} {tag}: OKX trades (gross bp, before ~12 bp costs)")


if __name__ == "__main__":
    main()
