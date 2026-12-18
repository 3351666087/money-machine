"""Do prices snap back after a taker prints deep through the book? (exploration on the recordings)

A resting order sits d bp from the OKX mid as it was LAG ms earlier (what a strategy re-centering on every update,
with our latency, would have in the book). A trade printing strictly through it fills it (conservative: no queue
credit at the price itself). One position per instrument at a time; the next fill is possible after DEAD s.
PnL if closed at the mid h seconds later, in bp, minus 2 bp maker fee in and 2 (passive exit) or 5 (IOC exit) out.

  python -m moneymachine.mslab.study_sweeps --out DIR [--files ev_2026121819*]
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

DEPTHS = (2, 5, 10, 20, 35, 50, 100, 200)
HS = (1, 5, 30, 300)
LAG_NS = 100_000_000
DEAD_NS = 1_000_000_000


def load(files):
    bt, bm, bs = defaultdict(list), defaultdict(list), defaultdict(list)
    tt, tp, tsz, tsd = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    xt, xm = defaultdict(list), defaultdict(list)
    for p in files:
        for line in lines(p):
            x = line.split("\t")
            if len(x) < 8:
                continue
            k = x[1]
            if k == "X":
                xt[x[2]].append(int(x[0])); xm[x[2]].append((float(x[3]) + float(x[5])) / 2)
            elif k == "B":
                b, a = float(x[3]), float(x[5])
                bt[x[2]].append(int(x[0])); bm[x[2]].append((a + b) / 2); bs[x[2]].append((a - b) / ((a + b) / 2) * 1e4)
            elif k == "T":
                tt[x[2]].append(int(x[0])); tp[x[2]].append(float(x[3])); tsz[x[2]].append(float(x[4])); tsd[x[2]].append(int(float(x[5])))
    B = {k: (np.array(bt[k]), np.array(bm[k]), np.array(bs[k])) for k in bt}
    T = {k: (np.array(tt[k]), np.array(tp[k]), np.array(tsz[k]), np.array(tsd[k])) for k in tt}
    X = {k: (np.array(xt[k]), np.array(xm[k])) for k in xt}
    return B, T, X


def fair_series(bt, bm, xt, xm, hl_s=30.0):
    """Binance-implied OKX price at each OKX book update: BN mid x exp(EMA of log(OKX mid / BN mid))."""
    if len(xt) == 0:
        return None
    j = np.searchsorted(xt, bt, side="right") - 1
    ok = j >= 0
    xn = np.where(ok, xm[np.clip(j, 0, None)], np.nan)
    basis = np.log(bm / xn)
    mean = np.full(len(bt), np.nan)
    m = np.nan
    for i in range(len(bt)):
        if not ok[i]:
            continue
        if m != m:
            m = basis[i]
        else:
            m += (1 - 0.5 ** ((bt[i] - bt[i - 1]) / (hl_s * 1e9))) * (basis[i] - m)
        mean[i] = m
    # fair at OKX update times, but using the latest Binance mid: evaluate on the union later via searchsorted on xt
    return mean


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--files", default="ev_*.tsv.gz")
    ap.add_argument("--ref", choices=["okx", "fair"], default="okx")
    ap.add_argument("--json")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.out, "ev", a.files)))
    ct = {x["inst"]: x["ct"] for x in json.load(open(os.path.join(a.out, "universe.json")))}
    B, T, X = load(files)
    hours = 0.0
    rows = []
    for inst, (t, px, sz, sd) in T.items():
        if inst not in B:
            continue
        bt, bm, bs = B[inst]
        hours = max(hours, (bt[-1] - bt[0]) / 3.6e12)
        med_sp = float(np.median(bs))
        i_ref = np.searchsorted(bt, t - LAG_NS, side="right") - 1
        ok = (i_ref >= 0) & (t - LAG_NS >= bt[0] + 60_000_000_000)
        ref = np.where(ok, bm[np.clip(i_ref, 0, None)], np.nan)
        if a.ref == "fair":
            if inst not in X:
                continue
            xt, xm = X[inst]
            mean = fair_series(bt, bm, xt, xm)
            jx = np.searchsorted(xt, t - LAG_NS, side="right") - 1
            ok = ok & (jx >= 0)
            ref = np.where(ok, xm[np.clip(jx, 0, None)] * np.exp(mean[np.clip(i_ref, 0, None)]), np.nan)
        dev = sd * (px - ref) / ref * 1e4               # how far beyond the reference mid the print went, on its side
        end = bt[-1]
        for d in DEPTHS:
            cand = np.nonzero(ok & (dev > d))[0]
            last = -10**19
            for j in cand:
                if t[j] < last + DEAD_NS:
                    continue
                last = t[j]
                fill = ref[j] * (1 + sd[j] * d / 1e4)  # our resting order's price; we take the other side
                r = {"inst": inst, "spread": med_sp, "d": d, "usd": px[j] * sz[j] * ct.get(inst, 1.0)}
                for h in HS:
                    th = t[j] + int(h * 1e9)
                    if th > end:
                        r[f"h{h}"] = np.nan
                        continue
                    m = bm[np.searchsorted(bt, th, side="right") - 1]
                    r[f"h{h}"] = -sd[j] * (m - fill) / fill * 1e4      # we are short after a buy print, long after a sell
                rows.append(r)
    d = pd.DataFrame(rows)
    print(f"{len(files)} files, {hours:.2f} h, {len(T)} instruments, {len(d)} fills, reference {a.ref}")
    if not len(d):
        return
    d["sp"] = pd.cut(d.spread, [0, 2, 4, 7, 100], labels=["<2", "2-4", "4-7", ">=7"])
    out = {}
    for name, g in (("all", d), *((f"spread {k}", g) for k, g in d.groupby("sp", observed=True))):
        agg = g.groupby("d").agg(n=("h1", "size"), **{f"h{h}": (f"h{h}", "mean") for h in HS},
                                 **{f"se{h}": (f"h{h}", "sem") for h in (5, 30)})
        agg["per_h"] = agg.n / max(hours, 1e-9)
        agg["net30_passive"] = agg.h30 - 4
        agg["net30_ioc"] = agg.h30 - 7
        agg["usd_per_h_10U"] = agg.per_h * 10 * agg.net30_passive / 1e4
        print(f"\n== {name} ==")
        print(agg.round(2).to_string())
        out[name] = agg.reset_index().to_dict("records")
    if a.json:
        json.dump({"hours": hours, "fills": len(d), "tables": out}, open(a.json, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
