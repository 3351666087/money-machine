"""Cross-venue gaps OKX vs Binance on the same perp (exploration on the recordings).

basis(t) = log(OKX mid) - log(Binance mid); its slow mean (EMA, half-life HL s) absorbs any constant premium.
Executable deviation, sell OKX / buy Binance:  dev_s = log(OKX bid) - log(BN ask) - mean
                       buy OKX / sell Binance: dev_b = mean - (log(OKX ask) - log(BN bid))
An entry at threshold X: the first moment dev >= X that is still >= X after LAT ms (our order reaches the venue).
Exit when the mid basis is back within EXIT bp of the mean, or after MAXH s, crossing both books again.
PnL = deviation at the (lagged) entry + the reverse crossing at exit, minus 4 taker legs (OKX 5 bp, Binance 5 bp).

  python -m moneymachine.mslab.study_xgap --out DIR
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

from moneymachine.mslab.feed import lines

HL_S = 60.0
LAT_NS = 35_000_000
THRESH = (5, 10, 15, 20, 30, 50)
EXIT_BP = 1.0
MAXH_NS = 60_000_000_000
FEES_BP = 20.0


def load(files):
    ev = defaultdict(list)          # inst -> list of (t, venue, bid, ask)
    for p in files:
        for line in lines(p):
            x = line.split("\t")
            if len(x) < 8 or x[1] not in ("B", "X"):
                continue
            ev[x[2]].append((int(x[0]), 0 if x[1] == "B" else 1, float(x[3]), float(x[5])))
    return ev


def series(rows):
    """Merged state after every update: t, okx bid/ask, bn bid/ask (forward-filled)."""
    rows.sort()
    n = len(rows)
    t = np.empty(n, np.int64); ob = np.full(n, np.nan); oa = np.full(n, np.nan); bb = np.full(n, np.nan); ba = np.full(n, np.nan)
    cur = [np.nan] * 4
    for i, (ti, v, b, a) in enumerate(rows):
        if v == 0:
            cur[0], cur[1] = b, a
        else:
            cur[2], cur[3] = b, a
        t[i] = ti; ob[i], oa[i], bb[i], ba[i] = cur
    ok = ~(np.isnan(ob) | np.isnan(bb))
    return t[ok], ob[ok], oa[ok], bb[ok], ba[ok]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--files", default="ev_*.tsv.gz")
    ap.add_argument("--json")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.out, "ev", a.files)))
    ev = load(files)
    trades, dist, hours = [], [], 0.0
    for inst, rows in ev.items():
        t, ob, oa, bb, ba = series(rows)
        if len(t) < 1000:
            continue
        hours = max(hours, (t[-1] - t[0]) / 3.6e12)
        basis = np.log((ob + oa) / 2) - np.log((bb + ba) / 2)
        mean = np.empty_like(basis)
        m = basis[0]
        for i in range(len(t)):                     # EMA in event time
            if i:
                w = 1 - 0.5 ** ((t[i] - t[i - 1]) / (HL_S * 1e9))
                m += w * (basis[i] - m)
            mean[i] = m
        warm = t >= t[0] + int(2 * HL_S * 1e9)
        dev_s = (np.log(ob) - np.log(ba) - mean) * 1e4
        dev_b = (mean - (np.log(oa) - np.log(bb))) * 1e4
        mx = np.maximum(dev_s, dev_b)[warm]
        if len(mx):
            dist.append({"inst": inst, **{f"p_ge{x}": float((mx >= x).mean()) for x in THRESH},
                         "p999": float(np.quantile(mx, 0.999))})
        for X in THRESH:
            i = 0
            n = len(t)
            while i < n:
                if not warm[i] or max(dev_s[i], dev_b[i]) < X:
                    i += 1
                    continue
                side = 1 if dev_s[i] >= dev_b[i] else -1      # +1: sell OKX buy BN
                j = np.searchsorted(t, t[i] + LAT_NS)           # state when our orders arrive
                if j >= n:
                    break
                entry = dev_s[j] if side > 0 else dev_b[j]     # what we actually get (can be < X or negative)
                mu = mean[i]
                k = j
                while k < n and abs(basis[k] - mu) * 1e4 > EXIT_BP and t[k] - t[j] < MAXH_NS:
                    k += 1
                k = min(k, n - 1)
                k2 = min(np.searchsorted(t, t[k] + LAT_NS), n - 1)
                # reverse: buy OKX at ask / sell BN at bid (side +1), or the opposite
                exit_ = ((mu - (np.log(oa[k2]) - np.log(bb[k2]))) if side > 0 else (np.log(ob[k2]) - np.log(ba[k2]) - mu)) * 1e4
                trades.append({"inst": inst, "X": X, "entry": entry, "exit": exit_, "gross": entry + exit_,
                               "net": entry + exit_ - FEES_BP, "hold_s": (t[k2] - t[j]) / 1e9})
                i = k2 + 1
    print(f"{len(files)} files, {hours:.2f} h, {len(ev)} instruments")
    d = pd.DataFrame(dist)
    if len(d):
        print("\nshare of time the executable deviation is >= X bp (median / 90th pct over instruments):")
        print(d[[f"p_ge{x}" for x in THRESH]].quantile([0.5, 0.9]).round(5).to_string())
        print(d.sort_values("p999", ascending=False).head(12).round(2).to_string(index=False))
    tr = pd.DataFrame(trades)
    if len(tr):
        g = tr.groupby("X").agg(n=("net", "size"), entry=("entry", "mean"), exit=("exit", "mean"), gross=("gross", "mean"),
                                net=("net", "mean"), se=("net", "sem"), win=("net", lambda v: (v > 0).mean()),
                                hold=("hold_s", "median"))
        g["per_h"] = g.n / max(hours, 1e-9)
        g["usd_per_h_10U"] = g.per_h * 10 * g.net / 1e4
        print("\nround trips (4 taker legs, 20 bp):")
        print(g.round(2).to_string())
        print("\nbest instruments at X=20:")
        print(tr[tr.X == 20].groupby("inst").net.agg(["size", "mean"]).sort_values("mean", ascending=False).head(10).round(1).to_string())
    if a.json:
        json.dump({"hours": hours, "dist": dist, "trades": len(tr)}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
