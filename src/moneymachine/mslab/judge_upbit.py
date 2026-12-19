"""Judge the registered Upbit listing rules on the live recordings (research/2026-12-19_毫秒实验室_Upbit上币登记.md).

Inputs: REC (upbit_rec output: events.jsonl, n{id}_{inst}.tsv.gz, o{id}_{coin}_{S}_{inst}.tsv.gz) and ANN (ann_watch
output: seen.jsonl). Prices are OKX trades from the recordings (exchange timestamps); a taker buy fills at the first
buy-side trade at or after the order time (it lifted the ask), a taker sell at the first sell-side trade. Net of 10 bp
taker fees (5 + 5); the short also pays or receives OKX funding settled inside the holding period.
  F   follower: KRW-market coins of an up_list_krw notice; buy at seen + 100 ms; sell after a 3% fall from the highest
      trade since entry (first sell-side trade >= 300 ms after the fall), at the latest at entry + 600 s.
      Readouts (not the rule): fixed holds 10 / 30 / 60 / 600 s.
  O1  pre-open long: T_o = S + 5 min (S = the notice's final stated start; Upbit blocks buy orders until S + 5 min);
      buy at T_o - 60 s, sell at T_o + 10 s.
  O2  post-open short: sell at T_o + 60 s, buy back at T_o + 3600 s.
  python -m moneymachine.mslab.judge_upbit --rec REC --ann ANN
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import re

import httpx
import numpy as np
import pandas as pd

FEE_BP = 10.0
ORDER_MS, STOP_MS, TRAIL, MAX_HOLD_S = 100, 300, 0.03, 600
HOLDS_S = (10, 30, 60, 600)


def trades(path: str) -> pd.DataFrame:
    rows = []
    try:
        with gzip.open(path, "rt") as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) >= 7 and p[1] == "T":
                    rows.append((int(p[3]), float(p[4]), float(p[5]), int(p[6])))
    except EOFError:                                 # still being written (or cut by a restart): use what is there
        pass
    return pd.DataFrame(rows, columns=["ms", "px", "sz", "side"]).sort_values("ms", kind="stable").reset_index(drop=True)


def first(T: pd.DataFrame, t_ms: float, side: int) -> tuple[float, int] | None:
    k = T[(T.ms >= t_ms) & (T.side == side)]
    return (float(k.px.iloc[0]), int(k.ms.iloc[0])) if len(k) else None


def follower(T: pd.DataFrame, seen_ms: float) -> dict:
    out: dict = {}
    e = first(T, seen_ms + ORDER_MS, +1)
    if not e:
        return out
    px, te = e
    out.update(entry_px=px, entry_delay_ms=te - seen_ms)
    for h in HOLDS_S:
        x = first(T, te + h * 1000, -1)
        if x:
            out[f"hold{h}"] = (x[0] / px - 1) * 1e4 - FEE_BP
    seg = T[(T.ms >= te) & (T.ms <= te + MAX_HOLD_S * 1000)]
    runmax = np.maximum.accumulate(seg.px.to_numpy())
    hit = np.where(seg.px.to_numpy() <= runmax * (1 - TRAIL))[0]
    xt = int(seg.ms.iloc[hit[0]]) + STOP_MS if len(hit) else te + MAX_HOLD_S * 1000
    x = first(T, xt, -1)
    if x:
        out.update(F=(x[0] / px - 1) * 1e4 - FEE_BP, F_exit_s=(x[1] - te) / 1000, F_reason="trail" if len(hit) else "max_hold")
    return out


def funding_paid_short(inst: str, t0: int, t1: int) -> float:
    """bp a short receives (positive) from OKX funding settled in (t0, t1]."""
    try:
        d = httpx.get("https://www.okx.com/api/v5/public/funding-rate-history",
                      params={"instId": inst, "limit": 100}, timeout=10).json()["data"]
    except (httpx.HTTPError, ValueError, KeyError):
        return float("nan")
    return sum(float(x["realizedRate"] or x["fundingRate"]) * 1e4 for x in d if t0 < int(x["fundingTime"]) <= t1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", required=True)
    ap.add_argument("--ann", required=True)
    a = ap.parse_args()
    ev = [json.loads(x) for x in open(os.path.join(a.rec, "events.jsonl"))] if os.path.exists(os.path.join(a.rec, "events.jsonl")) else []
    markets: dict[tuple, str] = {}
    for e in ev:
        if e.get("type") == "open_times":
            for c, v in e["times"].items():
                markets[(e["id"], c)] = v.get("markets") or ""
    # A relay / channel reported it first (id like 'clwtg1797...'): the polling record that follows (notice_id event,
    # same coin set, within 15 min) brings Upbit's notice id, stated time and - for the channel - the market kind.
    nid_ev = [e for e in ev if e.get("type") == "notice_id"]
    link: dict = {}
    for e in ev:
        if e.get("type") == "notice" and not isinstance(e.get("id"), int):
            cs = sorted(set(e.get("coins") or []))
            link[e["id"]] = next((x for x in nid_ev if sorted(set(x.get("coins") or [])) == cs
                                  and 0 <= (x.get("seen_ms") or 0) - (e.get("seen_ms") or 0) < 900_000), None)
    unlinked = [k for k, v in link.items() if v is None]
    if unlinked:
        print("relay notices without a polling record (market unknown, not judged):", unlinked)
    rows = []
    for e in ev:
        if e.get("type") != "notice":
            continue
        lx = link.get(e["id"])
        kind = (lx or {}).get("kind") if e.get("kind") == "up_list_tg" else e.get("kind")
        if kind != "up_list_krw":
            continue
        nid = lx["id"] if lx else e["id"]
        stated = e.get("stated_ms") or (lx or {}).get("stated_ms")
        src = "poll" if isinstance(e["id"], int) else re.match(r"[a-z]+", str(e["id"])).group(0)
        for inst in e["insts"]:
            coin = inst.split("-")[0]
            mk = markets.get((nid, coin))
            if mk is not None and "KRW" not in mk:
                continue                            # this coin gets BTC/USDT markets only
            T = trades(os.path.join(a.rec, f"n{e['id']}_{inst}.tsv.gz"))
            r = {"rule": "F", "id": nid, "src": src, "inst": inst, "seen_minus_stated_s": (e["seen_ms"] - stated) / 1000 if stated else None,
                 "n_trades": len(T), "markets": mk}
            if len(T):
                r.update(follower(T, e["seen_ms"]))
            rows.append(r)
    for path in sorted(glob.glob(os.path.join(a.rec, "o*_*.tsv.gz"))):
        m = re.match(r"o(\d+)_([A-Z0-9]+)_(\d+)_(.+)\.tsv\.gz", os.path.basename(path))
        if not m:
            continue
        nid, coin, S, inst = int(m.group(1)), m.group(2), int(m.group(3)), m.group(4)
        mk = markets.get((nid, coin), "")
        if "KRW" not in mk:
            continue
        T, t_o = trades(path), S + 300_000
        r1 = {"rule": "O1", "id": nid, "inst": inst, "T_o": pd.Timestamp(t_o, unit="ms"), "n_trades": len(T)}
        e, x = first(T, t_o - 60_000, +1), first(T, t_o + 10_000, -1)
        if e and x:
            r1["net"] = (x[0] / e[0] - 1) * 1e4 - FEE_BP
        r2 = {"rule": "O2", "id": nid, "inst": inst, "T_o": pd.Timestamp(t_o, unit="ms"), "n_trades": len(T)}
        e, x = first(T, t_o + 60_000, -1), first(T, t_o + 3_600_000, +1)
        if e and x:
            r2["funding_bp"] = funding_paid_short(inst, e[1], x[1])
            r2["net"] = -(x[0] / e[0] - 1) * 1e4 - FEE_BP + (r2["funding_bp"] if r2["funding_bp"] == r2["funding_bp"] else 0.0)
        rows += [r1, r2]
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    if not len(R):
        print("no registered events recorded yet")
        return
    print(R.round(1).to_string())
    for rule, col in (("F", "F"), ("O1", "net"), ("O2", "net")):
        g = R[R.rule == rule]
        if col in g and g[col].notna().any():
            v = g[col].dropna()
            print(f"{rule}: n {len(v)}  mean {v.mean():+.0f} bp  median {v.median():+.0f}  win {(v > 0).mean():.2f}")


if __name__ == "__main__":
    main()
