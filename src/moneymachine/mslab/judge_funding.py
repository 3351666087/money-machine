"""Forward results of the funding strategies (batches 2 and 3), entry by entry, against their registered rules.

  python -m moneymachine.mslab.judge_funding --out /opt/money-machine/mslab/data [--since 2026-12-18T18:42]

Every entry ("*_in" fill) and the exits that flatten it form one episode. T = the settlement the episode belongs to
(the whole hour nearest to the entry; the funding strategies only trade within 5 minutes of one). Result in bp of the
entry notional: price PnL - fees (2 bp maker, 5 bp taker on each fill's notional) + funding.
Funding and OKX's snapshot instant (see core.Lab):
  batch 2 was simulated with positions charged AT T. Three readings per episode:
    T       as simulated: receivers (fr_*) collect |rate|, payers (fp_*) entering after T pay nothing
    onset   charged when the contract was evidently processed (first 50 ms of receivers' exit flow, exchange time,
            from the recording): a payer entering before it pays |rate|, a receiver leaving before it gets nothing
    worst   the same with processing assumed at T + 2 s
  batch 3 runs in a lab that already charges at the flow onset: its simulated funding is the only reading.
Pass rule (registration): >= 30 entries (>= 20 for the 0.3% variants), mean > 0 and t > 2; fail: 30 entries, mean <= 0.
The onsets are cached in OUT/sim/onsets.json (recordings are kept 48 h).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from collections import defaultdict

import httpx
import numpy as np
import pandas as pd

from moneymachine.mslab.feed import lines

HOUR = 3_600_000_000_000
FAMILIES = ("fp_", "fr_", "fw_", "fs_", "fs2_", "frs_")


def rates_for(insts_T: set[tuple[str, int]], cache_path: str) -> dict[str, float]:
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    c = httpx.Client(timeout=15)
    for inst, T in sorted(insts_T):
        k = f"{inst}|{T}"
        if k in cache:
            continue
        d = c.get("https://www.okx.com/api/v5/public/funding-rate-history",
                  params={"instId": inst, "after": str(T // 1_000_000 + 1), "limit": 5}).json().get("data") or []
        for r in d:
            if int(r["fundingTime"]) * 1_000_000 == T:
                cache[k] = float(r["realizedRate"] or r["fundingRate"])
        time.sleep(0.25)
    json.dump(cache, open(cache_path, "w"))
    return cache


def onsets_for(out: str, insts_T: set[tuple[str, int]], rates: dict[str, float], cache_path: str) -> dict[str, int]:
    """First 50 ms bin at/after T whose net taker notional on the payers' side (receivers leaving) exceeds
    max(5x the mean |net| per bin over T-5..T-0.5 s, $1,000); exchange time, ms after T. None: no burst in 10 s."""
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    todo = {(i, T) for i, T in insts_T if f"{i}|{T}" not in cache and f"{i}|{T}" in rates}
    if not todo:
        return cache
    ct = {u["inst"]: u["ct"] for u in json.load(open(os.path.join(out, "universe.json")))}
    by_hour = defaultdict(set)
    for i, T in todo:
        by_hour[time.strftime("%Y%m%d_%H", time.gmtime(T / 1e9 - 1))].add((i, T))
        by_hour[time.strftime("%Y%m%d_%H", time.gmtime(T / 1e9))].add((i, T))
    trades = defaultdict(list)
    want = {i for i, _ in todo}
    for h, items in by_hour.items():
        p = os.path.join(out, "ev", f"ev_{h}.tsv.gz")
        if not os.path.exists(p):
            continue
        Ts = {T for _, T in items}
        for line in lines(p):
            x = line.split("\t")
            if len(x) < 8 or x[1] != "T" or x[2] not in want:
                continue
            ems = int(x[7])
            for T in Ts:
                if -5000 <= ems - T // 1_000_000 < 10_000:
                    trades[(x[2], T)].append((ems - T // 1_000_000, float(x[3]) * float(x[4]) * ct.get(x[2], 1.0),
                                              int(float(x[5]))))
    for i, T in todo:
        z = trades.get((i, T))
        if not z:
            continue
        payer = 1 if rates[f"{i}|{T}"] > 0 else -1
        rel = np.array([a for a, _, _ in z])
        usd = np.array([u * (1.0 if s == payer else -1.0) for _, u, s in z])
        base = np.abs([usd[(rel >= b) & (rel < b + 50)].sum() for b in range(-5000, -500, 50)]).mean()
        hit = [b for b in range(0, 10_000, 50) if usd[(rel >= b) & (rel < b + 50)].sum() > max(5 * base, 1000.0)]
        cache[f"{i}|{T}"] = hit[0] if hit else None
    json.dump(cache, open(cache_path, "w"))
    return cache


def episodes(f: pd.DataFrame) -> list[dict]:
    out = []
    for (run, st, inst), g in f.sort_values("t_ns").groupby(["run_id", "strategy", "inst"]):
        pos, cur = 0.0, None
        for r in g.itertuples():
            if r.tag.endswith("_in") and abs(pos) < 1e-12:
                cur = {"run_id": run, "strategy": st, "inst": inst, "side": int(r.side), "t_in": int(r.t_ns),
                       "in_val": 0.0, "in_sz": 0.0, "out_val": 0.0, "out_sz": 0.0, "fee_usd_px": 0.0, "t_out": None}
                out.append(cur)
            if cur is None:
                continue
            pos += r.side * r.sz
            cur["fee_usd_px"] += r.px * r.sz * (0.0002 if r.maker else 0.0005)
            if r.tag.endswith("_in"):
                cur["in_val"] += r.px * r.sz
                cur["in_sz"] += r.sz
            else:
                cur["out_val"] += r.px * r.sz
                cur["out_sz"] += r.sz
                cur["t_out"] = int(r.t_ns)
            if abs(pos) < 1e-12:
                cur = None
    return [e for e in out if e["out_sz"] > 0 and abs(e["out_sz"] - e["in_sz"]) < 1e-9 * max(1.0, e["in_sz"])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--since", default="2026-12-18T18:42")
    a = ap.parse_args()
    f = pd.read_csv(os.path.join(a.out, "sim", "fills.csv"))
    f = f[f.strategy.astype(str).str.startswith(FAMILIES) & (f.t_ns >= pd.Timestamp(a.since, tz="UTC").value)]
    E = pd.DataFrame(episodes(f))
    if E.empty:
        print("no completed funding episodes yet")
        return
    E["T"] = ((E.t_in + HOUR // 2) // HOUR) * HOUR
    E.loc[E.strategy.str.startswith("fw_"), "T"] = ((E.t_out + HOUR // 2) // HOUR) * HOUR
    keys = {(r.inst, int(r.T)) for r in E.itertuples()}
    rates = rates_for(keys, os.path.join(a.out, "sim", "rates.json"))
    ons = onsets_for(a.out, keys, rates, os.path.join(a.out, "sim", "onsets.json"))
    rows = []
    for e in E.itertuples():
        k = f"{e.inst}|{int(e.T)}"
        rate = rates.get(k)
        if rate is None:
            continue
        pin, pout = e.in_val / e.in_sz, e.out_val / e.out_sz
        gross = e.side * (pout / pin - 1) * 1e4
        fees = e.fee_usd_px / e.in_val * 1e4
        receives = (e.side == (1 if rate < 0 else -1))           # long receives when the rate is negative
        held_at_T = e.t_in < e.T <= (e.t_out or 0)
        fund_T = abs(rate) * 1e4 * (1 if receives else -1) if held_at_T else 0.0
        o = ons.get(k)
        rec = {"strategy": e.strategy, "inst": e.inst.split("-")[0], "T": pd.Timestamp(int(e.T), tz="UTC").strftime("%m-%d %H:%M"),
               "rate_%": round(rate * 100, 3), "gross": gross, "fees": fees, "onset_ms": o}
        if e.strategy.startswith(("fw_", "fs_", "fs2_", "frs_")):       # batch 3: flow-mode lab
            # by design only frs_ holds through the processing (it leaves on the burst); fw_ is flat before T,
            # fs_/fs2_ enter on or after the burst. Cross-check: the funding column of summary.jsonl.
            fund = abs(rate) * 1e4 if (e.strategy.startswith("frs_") and e.t_in < e.T <= (e.t_out or 0)) else 0.0
            rec.update(net_T=gross - fees + fund, net_onset=gross - fees + fund, net_worst=gross - fees + fund)
        else:
            def held_at(snap_ns):
                return e.t_in < snap_ns <= (e.t_out or 0)
            snap_o = e.T + ((o if o is not None else 2000) + 22) * 1_000_000
            snap_w = e.T + 2_000_000_000
            f_o = abs(rate) * 1e4 * (1 if receives else -1) if held_at(snap_o) else 0.0
            f_w = abs(rate) * 1e4 * (1 if receives else -1) if held_at(snap_w) else 0.0
            rec.update(net_T=gross - fees + fund_T, net_onset=gross - fees + f_o, net_worst=gross - fees + f_w)
        rows.append(rec)
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("episodes (bp of entry notional):")
    print(R.round(1).to_string(index=False))
    print("\nper strategy:")
    out = []
    for st, g in R.groupby("strategy"):
        need = 20 if "_030" in st else 30
        row = {"strategy": st, "n": len(g), "need": need}
        for col in ("net_T", "net_onset", "net_worst"):
            m, sd = g[col].mean(), g[col].std(ddof=1) if len(g) > 1 else float("nan")
            row[col] = round(m, 1)
            row[f"t_{col[4:]}"] = round(m / (sd / np.sqrt(len(g))), 2) if len(g) > 1 and sd > 0 else None
        verdict = "running"
        tt = row["t_onset"]
        if len(g) >= need and row["net_onset"] > 0 and tt is not None and tt > 2:
            verdict = "PASS (onset reading)"
        elif len(g) >= 30 and row["net_onset"] <= 0:
            verdict = "FAIL"
        row["verdict"] = verdict
        out.append(row)
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    main()
