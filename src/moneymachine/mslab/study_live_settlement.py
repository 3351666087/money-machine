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
    ap.add_argument("--api", action="store_true", help="take the settled rates from OKX funding history "
                    "(for recordings made before the funding channel was recorded)")
    a = ap.parse_args()
    T = int(pd.Timestamp(a.t, tz="UTC").value)                      # ns
    hours = {pd.Timestamp(T + k * 3_600_000_000_000, tz="UTC").strftime("%Y%m%d_%H") for k in (-1, 0)}
    files = sorted(f for f in glob.glob(os.path.join(a.out, "ev", "ev_*.tsv.gz")) if os.path.basename(f)[3:14] in hours)
    rate: dict[str, float] = {}
    bt, bm, tt, tp = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    tx = defaultdict(list)                       # (exchange ms, px, contracts, side) per trade
    fpush = defaultdict(list)                    # (local ms vs T, funding time == T?) per funding push
    lo, hi = T - 400_000_000_000, T + 310_000_000_000
    for p in files:
        for line in lines(p):
            x = line.split("\t")
            if len(x) < 8:
                continue
            t = int(x[0])
            if x[1] == "F" and t < T and int(float(x[4])) * 1_000_000 == T:
                rate[x[2]] = float(x[3])
            if x[1] == "F" and abs(t - T) < 180_000_000_000:
                fpush[x[2]].append((round((t - T) / 1e6, 1), int(float(x[4])) * 1_000_000 == T))
            if t < lo or t > hi:
                continue
            if x[1] == "B":
                bt[x[2]].append(t); bm[x[2]].append((float(x[3]) + float(x[5])) / 2)
            elif x[1] == "T":
                tt[x[2]].append(t); tp[x[2]].append(float(x[3]))
                tx[x[2]].append((int(x[7]), float(x[3]), float(x[4]), int(float(x[5]))))
    if a.api:
        import json
        import time
        import httpx
        c = httpx.Client(timeout=15)
        for x in json.load(open(os.path.join(a.out, "universe.json"))):
            d = c.get("https://www.okx.com/api/v5/public/funding-rate-history",
                      params={"instId": x["inst"], "limit": 10}).json().get("data") or []
            for r in d:
                if int(r["fundingTime"]) * 1_000_000 == T:
                    rate[x["inst"]] = float(r["realizedRate"] or r["fundingRate"])
            time.sleep(0.25)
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
    import json as _json
    ct = {u["inst"]: u["ct"] for u in _json.load(open(os.path.join(a.out, "universe.json")))}
    Tm = T // 1_000_000
    prof, onset = {}, {}
    for inst, r in sel.items():
        payer = 1 if r > 0 else -1
        z = np.array(tx[inst]) if tx[inst] else np.zeros((0, 4))
        if not len(z):
            continue
        usd = z[:, 1] * z[:, 2] * ct.get(inst, 1.0) * np.where(z[:, 3] == payer, 1.0, -1.0)   # + = receivers' exit side
        rel = z[:, 0] - Tm
        base = np.abs(np.array([usd[(rel >= k) & (rel < k + 50)].sum() for k in range(-60_000, -1_000, 50)])).mean()
        bins = range(-1000, 3000, 50)
        net = [usd[(rel >= k) & (rel < k + 50)].sum() for k in bins]
        prof[inst.split("-")[0]] = net
        hit = [k for k, v in zip(bins, net) if k >= 0 and v > max(5 * base, 500.0)]
        onset[inst] = hit[0] if hit else None
        cum = {f"cum_{w}ms": round(usd[(rel >= 0) & (rel < w)].sum()) for w in (100, 250, 500, 1000, 2000)}
        flips = [ms for ms, same in sorted(fpush[inst]) if ms > -5000 and not same]
        pushes_after = [ms for ms, _ in sorted(fpush[inst]) if -2000 < ms < 120_000]
        print(f"{inst.split('-')[0]:12s} flow onset {onset[inst]} ms (exchange time; baseline |net| {base:,.0f} $/50ms) "
              f"{cum}  funding channel: first push with the next period at {flips[0] if flips else None} ms local, "
              f"pushes after T at {pushes_after[:6]}")
    if prof:
        P = pd.DataFrame(prof, index=[f"{k:+d}" for k in range(-1000, 3000, 50)]).round(0).astype(int)
        print("\nnet taker notional in the receivers' exit direction per 50 ms bin (USD, exchange time vs T):")
        print(P.loc["-300":"+1500"].to_string())
    fp = os.path.join(a.out, "sim", "fills.csv")
    if os.path.exists(fp):
        f = pd.read_csv(fp)
        f = f[f.tag.astype(str).str.startswith(("fp_", "fr_", "fw_")) & (f.t_ns >= T - 400e9) & (f.t_ns <= T + 400e9)].copy()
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
                fees = float((g.px * g.sz * np.where(g.maker == 1, 2.0, 5.0)).sum() / (ins.px * ins.sz).sum())
                rabs = abs(rate_by.get(inst, 0.0)) * 1e4
                fund = rabs if st.startswith("fr") else 0.0          # fr_ and frs_ hold through the settlement
                net = gross - fees + fund
                # if OKX snapshots positions when it processes the contract (not at T), a payer entering before that
                # pays the funding and a receiver leaving before that forfeits it. Worst case: processing at T+2 s;
                # onset case: processing when the receivers' exit flow starts (exchange time, ~+22 ms to local)
                act = (ins.t_ns.iloc[0] if st.startswith("fp") else outs.t_ns.iloc[0]) - T
                o_ms = onset.get(next((k for k in sel if k.startswith(inst + "-")), ""), None)
                flow_lab = st.startswith(("fs_", "fs2_", "frs_", "fw_"))       # batch 3 already charges at the burst
                early_w = act < 2_000_000_000 and not flow_lab
                early_o = o_ms is not None and act < (o_ms + 22) * 1_000_000 and not flow_lab
                ev.append({"strategy": st, "inst": inst, "side": side, "act_ms": round(act / 1e6), "gross_bp": round(gross, 1),
                           "fees_bp": round(fees, 1), "funding_bp": round(fund, 1), "net_bp_T": round(net, 1),
                           "net_bp_onset": round(net - rabs * early_o, 1), "net_bp_worst": round(net - rabs * early_w, 1)})
            if ev:
                E = pd.DataFrame(ev)
                print("\nper-event result (bp of notional):")
                print(E.to_string(index=False))
                print("\nmean net per strategy:")
                print(E.groupby("strategy")[["net_bp_T", "net_bp_onset", "net_bp_worst"]].agg(["size", "mean"]).round(1).to_string())


if __name__ == "__main__":
    main()
