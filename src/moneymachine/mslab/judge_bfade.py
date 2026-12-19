"""Forward results of batch 4 (Binance-only settlements), entry by entry, against the registered rule.

  python -m moneymachine.mslab.judge_bfade --out /opt/money-machine/mslab/data [--since 2026-12-19T04:00]

Every "bf_in" fill and the exits that flatten it form one episode (judge_funding.episodes). T = the Binance settlement
(the whole hour nearest to the entry: entries are 0.1-2 s after it). Result in bp of the entry notional: price PnL -
fees (2 bp maker, 5 bp taker on each fill's notional). No funding: the rule only trades when OKX does not settle the
coin at T and holds at most 60 s.
Pass rule (registration, research/2026-12-19_毫秒实验室_第四批登记.md): >= 20 entries, mean > 0 and t > 2 on entries,
and the mean by coin-day > 0; fail: 20 entries with mean <= 0. Lab coins and extended coins are shown separately too.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import httpx
import numpy as np
import pandas as pd

from moneymachine.mslab.judge_funding import HOUR, episodes

FAMILIES = ("bf_", "bfp_")


def bn_rates_for(keys: set[tuple[str, int]], sym_of: dict[str, str], cache_path: str) -> dict[str, float]:
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    c = httpx.Client(timeout=15)
    for inst, T in sorted(keys):
        k = f"{inst}|{T}"
        if k in cache or inst not in sym_of:
            continue
        ms = T // 1_000_000
        d = c.get("https://fapi.binance.com/fapi/v1/fundingRate",
                  params={"symbol": sym_of[inst], "startTime": ms - 5_000, "endTime": ms + 5_000}).json()
        for r in d if isinstance(d, list) else []:
            if abs(int(r["fundingTime"]) - ms) < 5_000:
                cache[k] = float(r["fundingRate"])
        time.sleep(0.3)
    json.dump(cache, open(cache_path, "w"))
    return cache


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--since", default="2026-12-19T04:00")
    a = ap.parse_args()
    f = pd.read_csv(os.path.join(a.out, "sim", "fills.csv"))
    f = f[f.strategy.astype(str).str.startswith(FAMILIES) & (f.t_ns >= pd.Timestamp(a.since, tz="UTC").value)]
    if not len(f):
        print("no batch-4 fills yet")
        return
    E = pd.DataFrame(episodes(f))
    if not len(E):
        print("no complete batch-4 episodes yet")
        return
    E["T"] = ((E.t_in + HOUR // 2) // HOUR) * HOUR
    u = json.load(open(os.path.join(a.out, "universe.json")))
    pe = os.path.join(a.out, "universe_ext.json")
    ue = json.load(open(pe)) if os.path.exists(pe) else []
    sym_of = {x["inst"]: x["bn"] for x in u + ue}
    ext = {x["inst"] for x in ue}
    rates = bn_rates_for(set(zip(E.inst, E["T"])), sym_of, os.path.join(a.out, "sim", "bn_rates.json"))
    E["bn_rate_%"] = [round(100 * rates.get(f"{i}|{T}", np.nan), 3) for i, T in zip(E.inst, E["T"])]
    pin, pout = E.in_val / E.in_sz, E.out_val / E.out_sz
    E["gross_bp"] = E.side * (pout / pin - 1) * 1e4
    E["fee_bp"] = E.fee_usd_px / E.in_val * 1e4
    E["net_bp"] = E.gross_bp - E.fee_bp
    E["held_s"] = (E.t_out - E.t_in) / 1e9
    E["entry_ms"] = (E.t_in - E["T"]) / 1e6
    E["coins"] = np.where(E.inst.isin(ext), "ext", "lab")
    E["day"] = pd.to_datetime(E["T"], unit="ns").dt.strftime("%m-%d")
    E["when"] = pd.to_datetime(E["T"], unit="ns").dt.strftime("%m-%d %H:%M")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(E.sort_values(["strategy", "T"])[["strategy", "inst", "coins", "when", "bn_rate_%", "side", "entry_ms", "held_s",
                                            "gross_bp", "fee_bp", "net_bp"]].round(1).to_string(index=False))
    rows = []
    for st, g in E.groupby("strategy"):
        n, m = len(g), g.net_bp.mean()
        t = m / (g.net_bp.std(ddof=1) / np.sqrt(n)) if n > 1 and g.net_bp.std(ddof=1) > 0 else np.nan
        cd = g.groupby(["inst", "day"]).net_bp.mean()
        verdict = "running"
        if n >= 20:
            verdict = "PASS" if (m > 0 and t > 2 and cd.mean() > 0) else ("FAIL" if m <= 0 else "running")
        rows.append({"strategy": st, "n": n, "net_mean": m, "t": t, "win": (g.net_bp > 0).mean(), "coin_days": len(cd),
                     "net_by_coin_day": cd.mean(), "lab_n": int((g.coins == "lab").sum()),
                     "lab_mean": g[g.coins == "lab"].net_bp.mean(), "ext_n": int((g.coins == "ext").sum()),
                     "ext_mean": g[g.coins == "ext"].net_bp.mean(), "verdict": verdict})
    print("\nper strategy (pass: >= 20 entries, mean > 0, t > 2, coin-day mean > 0):")
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
