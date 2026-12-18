"""Millisecond view of one live funding settlement from the lab's own recording, plus what the simulated funding
strategies did around it.

  python -m moneymachine.mslab.study_live_settlement --out DIR --t 2026-12-18T20:00 [--min-abs 0.001]

For each instrument whose last funding push before T had |rate| >= min_abs: OKX mid path (payer side, bp, relative to
the last mid before T, local receive time), first trade after T and the delay of the first mid change, and the moves
at fixed offsets. Then the funding strategies' fills (fp_*, fr_*) for that settlement with per-trade PnL.
"""
from __future__ import annotations

import argparse
import glob
import os
from collections import defaultdict

import numpy as np
import pandas as pd

from moneymachine.mslab.feed import lines

OFFSETS_MS = (-5000, -1000, -200, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 30000, 60000, 120000, 300000)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--t", required=True, help="settlement time, UTC, e.g. 2026-12-18T20:00")
    ap.add_argument("--min-abs", type=float, default=0.001)
    a = ap.parse_args()
    T = int(pd.Timestamp(a.t, tz="UTC").value)                      # ns
    hours = {pd.Timestamp(T + k * 3_600_000_000_000, tz="UTC").strftime("%Y%m%d_%H") for k in (-1, 0)}
    files = sorted(f for f in glob.glob(os.path.join(a.out, "ev", "ev_*.tsv.gz")) if os.path.basename(f)[3:14] in hours)
    rate: dict[str, float] = {}
    bt, bm, tt, tp = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    lo, hi = T - 400_000_000_000, T + 310_000_000_000
    for p in files:
        for line in lines(p):
            x = line.split("\t")
            if len(x) < 8:
                continue
            t = int(x[0])
            if x[1] == "F" and t < T and int(float(x[4])) * 1_000_000 == T:
                rate[x[2]] = float(x[3])
            if t < lo or t > hi:
                continue
            if x[1] == "B":
                bt[x[2]].append(t); bm[x[2]].append((float(x[3]) + float(x[5])) / 2)
            elif x[1] == "T":
                tt[x[2]].append(t); tp[x[2]].append(float(x[3]))
    sel = {i: r for i, r in rate.items() if abs(r) >= a.min_abs}
    print(f"settlement {a.t} UTC: {len(sel)} instruments with |rate| >= {a.min_abs}: " +
          ", ".join(f"{i.split('-')[0]} {r*100:+.3f}%" for i, r in sorted(sel.items(), key=lambda z: z[1])))
    rows = []
    for inst, r in sel.items():
        t, m = np.array(bt[inst]), np.array(bm[inst])
        if len(t) == 0:
            continue
        payer = 1 if r > 0 else -1
        i0 = np.searchsorted(t, T, side="left") - 1
        m0 = m[i0]
        rec = {"inst": inst.split("-")[0], "rate_%": round(r * 100, 3)}
        later = np.nonzero((t >= T) & (m != m0))[0]
        rec["first_mid_change_ms"] = round((t[later[0]] - T) / 1e6, 1) if len(later) else None
        tts = np.array(tt[inst])
        after = tts[tts >= T]
        rec["first_trade_ms"] = round((after[0] - T) / 1e6, 1) if len(after) else None
        rec["trades_first_s"] = int(((tts >= T) & (tts < T + 1_000_000_000)).sum())
        for off in OFFSETS_MS:
            j = np.searchsorted(t, T + off * 1_000_000, side="right") - 1
            rec[f"{off/1000:g}s"] = round(payer * (m[j] / m0 - 1) * 1e4, 1) if j >= 0 else None
        rows.append(rec)
    if rows:
        print("\npayer-side mid move in bp vs the last mid before T (local receive time):")
        print(pd.DataFrame(rows).to_string(index=False))
    fp = os.path.join(a.out, "sim", "fills.csv")
    if os.path.exists(fp):
        f = pd.read_csv(fp)
        f = f[f.tag.astype(str).str.startswith(("fp_", "fr_")) & (f.t_ns >= T - 400e9) & (f.t_ns <= T + 400e9)].copy()
        if len(f):
            f["inst"] = f.inst.str.split("-").str[0]
            f["ms_vs_T"] = ((f.t_ns - T) / 1e6).round(1)
            print("\nfunding strategy fills around the settlement:")
            print(f[["strategy", "inst", "tag", "side", "px", "sz", "ms_vs_T"]].to_string(index=False))
            ev = []
            rate_by = {i.split("-")[0]: r for i, r in sel.items()}
            for (st, inst), g in f.sort_values("t_ns").groupby(["strategy", "inst"]):
                ins, outs = g[g.tag.str.endswith("_in")], g[~g.tag.str.endswith("_in")]
                if not len(ins) or not len(outs):
                    continue
                side = int(ins.side.iloc[0])
                pin = (ins.px * ins.sz).sum() / ins.sz.sum()
                pout = (outs.px * outs.sz).sum() / outs.sz.sum()
                gross = side * (pout / pin - 1) * 1e4
                fees = sum(2.0 if m else 5.0 for m in g.maker)
                fund = abs(rate_by.get(inst, 0.0)) * 1e4 if st.startswith("fr") else 0.0
                ev.append({"strategy": st, "inst": inst, "side": side, "gross_bp": round(gross, 1), "fees_bp": fees,
                           "funding_bp": round(fund, 1), "net_bp": round(gross - fees + fund, 1)})
            if ev:
                E = pd.DataFrame(ev)
                print("\nper-event result (bp of notional):")
                print(E.to_string(index=False))
                print("\nmean net per strategy:")
                print(E.groupby("strategy").net_bp.agg(["size", "mean"]).round(1).to_string())


if __name__ == "__main__":
    main()
