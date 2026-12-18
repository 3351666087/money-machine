"""Fill diagnostics for the millisecond lab: where does each strategy's PnL come from?

  python -m moneymachine.mslab.analyze --out DIR [--run RUN_ID] [--hours 6]

For every fill: edge = side x (mid at fill - fill price) / mid, in bp (what the fill captured relative to the mid),
markout_h = side x (mid at fill + h - mid at fill) / mid (how the price moved for the position afterwards),
fee in bp. Net if held h = edge + markout_h - fee. Grouped by strategy and tag, and by the instrument's median spread.
Also hourly PnL per strategy from summary.jsonl (differences of the cumulative snapshots).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from bisect import bisect_right
from collections import defaultdict

import numpy as np
import pandas as pd

from moneymachine.mslab.feed import lines

HS = (1, 5, 30, 300)


def mids(files: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    t, m, sp = defaultdict(list), defaultdict(list), defaultdict(list)
    for p in files:
        for line in lines(p):
            if "\tB\t" not in line[:32]:
                continue
            x = line.split("\t")
            if len(x) < 8 or x[1] != "B":
                continue
            b, a = float(x[3]), float(x[5])
            t[x[2]].append(int(x[0]))
            m[x[2]].append((a + b) / 2)
            sp[x[2]].append((a - b) / ((a + b) / 2) * 1e4)
    return {k: (np.array(t[k]), np.array(m[k]), np.array(sp[k])) for k in t}


def at(series, ts: int) -> float:
    tt, mm, _ = series
    i = bisect_right(tt, ts) - 1
    return float(mm[i]) if i >= 0 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--run")
    ap.add_argument("--hours", type=float, default=0)
    ap.add_argument("--json")
    a = ap.parse_args()
    fills = pd.read_csv(os.path.join(a.out, "sim", "fills.csv"))
    run = a.run or fills.run_id.iloc[-1]
    fills = fills[fills.run_id == run]
    if a.hours:
        fills = fills[fills.t_ns >= fills.t_ns.max() - a.hours * 3.6e12]
    files = sorted(glob.glob(os.path.join(a.out, "ev", "ev_*.tsv.gz")))
    ct = {x["inst"]: x["ct"] for x in json.load(open(os.path.join(a.out, "universe.json")))}
    ms = mids(files)
    med_sp = {k: float(np.median(v[2])) for k, v in ms.items()}
    rows = []
    for r in fills.itertuples():
        s = ms.get(r.inst)
        if s is None:
            continue
        m0 = at(s, r.t_ns)
        if not m0 == m0:
            continue
        row = {"strategy": r.strategy, "tag": r.tag, "inst": r.inst, "maker": r.maker, "usd": r.px * r.sz * ct.get(r.inst, 1.0),
               "edge": r.side * (m0 - r.px) / m0 * 1e4, "fee": 2.0 if r.maker else 5.0,
               "spread": med_sp.get(r.inst, np.nan)}
        last_t = s[0][-1]
        for h in HS:
            th = r.t_ns + int(h * 1e9)
            row[f"m{h}"] = r.side * (at(s, th) - m0) / m0 * 1e4 if th <= last_t else np.nan
        rows.append(row)
    d = pd.DataFrame(rows)
    out = {"run": run, "fills": len(d)}
    if len(d):
        d["sp_bucket"] = pd.cut(d.spread, [0, 2, 4, 7, 100], labels=["<2", "2-4", "4-7", ">=7"])
        agg = {"n": ("edge", "size"), "usd": ("usd", "sum"), "edge": ("edge", "mean"), "fee": ("fee", "mean")}
        agg.update({f"m{h}": (f"m{h}", "mean") for h in HS})
        by = d.groupby(["strategy", "tag"]).agg(**agg).round(2)
        print(by.to_string())
        mk = d[d.maker == 1]
        if len(mk):
            print("\nmaker fills by median spread of the instrument:")
            print(mk.groupby(["strategy", "sp_bucket"], observed=True).agg(**agg).round(2).to_string())
        out["by"] = by.reset_index().to_dict("records")
    summ = os.path.join(a.out, "sim", "summary.jsonl")
    if os.path.exists(summ):
        s = pd.read_json(summ, lines=True)
        s = s[s.run_id == run]
        if len(s):
            s["hour"] = pd.to_datetime(s.t, unit="ns").dt.floor("h")
            last = s.sort_values("t").groupby(["strategy", "hour"]).pnl.last().unstack(0)
            hourly = last.diff().fillna(last.iloc[:1])
            print("\ncumulative PnL USDT at each hour end, then per-hour changes:")
            print(last.round(3).to_string())
            print(hourly.round(3).to_string())
            fin = s.sort_values("t").groupby("strategy").last()
            print("\nlatest:")
            print(fin[["pnl", "fees", "volume", "fills", "inv_usd"]].assign(bp_per_usd=lambda x: x.pnl / x.volume.where(x.volume > 0) * 1e4).round(3).to_string())
            out["latest"] = fin[["pnl", "fees", "volume", "fills", "inv_usd"]].reset_index().to_dict("records")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
