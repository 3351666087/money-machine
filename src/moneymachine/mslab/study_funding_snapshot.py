"""Which public signal marks OKX's funding processing, and what does a payer earn entering after it? (exploration)

Why: at the live 20:00 settlement of O (2026-12-18) the batch-3 flow trigger (first 50 ms window after T with net taker
notional in the receivers' exit direction above max(5x the pre-T mean, $1k)) fired at +40 ms on two-sided trading at T,
while the price only broke at +300 ms (-60 bp in one 50 ms bin, Binance -100 bp at the same time). If OKX charges the
position held when it processes the contract, an entry before the break pays the funding.

Uses the cached trades of study_funding_onset (OUT/funding/ticks_onset, T-5..T+10 s) and 1 s candles (OUT/funding/s1).
For every settlement with |f| >= 0.1%:
  1. flow profile in fixed 100 ms windows (net and one-sidedness = net/gross in the receivers' exit direction) and the
     payer-side price path, so the "escape, then burst" pattern is measured without the onset rule's selection;
  2. the break: the 50 ms bin in T..T+3 s with the largest payer-favorable move of the last trade price;
  3. entries for a payer, exit at the T+60 s candle close, priced at the last trade at entry time:
     flow trigger as in the lab (+ 35 ms reaction), price trigger (first trade X bp payer-favorable from the last price
     before T, + 35 ms), fixed T+1 s / T+2 s; with the share of entries before the break (would pay if processing = break).

  python -m moneymachine.mslab.study_funding_snapshot --out DIR
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

REACT_MS = 35
WIN = 50
PRICE_X = (10, 20, 30, 50)


def last_px(ts: np.ndarray, px: np.ndarray, t_ms: float) -> float:
    j = np.searchsorted(ts, t_ms, side="right") - 1
    return float(px[j]) if j >= 0 else float("nan")


def one(tr: pd.DataFrame, t: int, f: float, ct: float, s1p: str) -> dict | None:
    ts, px = tr.ts.to_numpy().astype(np.int64), tr.px.to_numpy().astype(float)
    if len(ts) < 5 or ts[0] > t - 1000:
        return None
    payer = 1 if f > 0 else -1
    usd = px * tr.sz.to_numpy() * ct
    rec_dir = np.where(tr.side.to_numpy() == payer, 1.0, -1.0)    # +: receivers leaving
    rel = ts - t
    p0 = last_px(ts, px, t - 1)
    if not np.isfinite(p0):
        return None
    ps = lambda p: payer * (p / p0 - 1) * 1e4                     # payer-side bp: + when the payer gains
    x60 = np.nan
    if os.path.exists(s1p):
        s1 = pd.read_parquet(s1p).set_index("ts")
        x60 = s1.close.reindex(pd.RangeIndex(t - 30_000, t + 70_000, 1000)).ffill().get(t + 59_000, np.nan)
    out = {"absf_bp": abs(f) * 1e4}
    for b in range(-1000, 3000, 100):
        m = (rel >= b) & (rel < b + 100)
        g = usd[m].sum()
        out[f"net{b:+d}"] = float((usd[m] * rec_dir[m]).sum())
        out[f"gross{b:+d}"] = float(g)
        out[f"px{b + 100:+d}"] = ps(last_px(ts, px, t + b + 100))
    # the break: largest payer-favorable 50 ms move of the last trade price in T..T+3 s
    edges = np.arange(0, 3001, WIN)
    lv = np.array([ps(last_px(ts, px, t + e)) for e in edges])
    d = np.diff(lv)
    k = int(np.nanargmax(d)) if np.isfinite(d).any() else 0
    out["break_ms"], out["break_bp"] = float(edges[k]), float(d[k])
    out["move_3s"] = float(lv[-1])
    # flow trigger as in the lab
    w = (rel >= -5000) & (rel < -500)
    bins = np.zeros(90)
    for r_, u in zip(rel[w], (usd * rec_dir)[w]):
        bins[int((r_ + 5000) // WIN)] += u
    base = np.abs(bins).mean()
    thr = max(5 * base, 1000.0)
    after = np.where(rel >= 0)[0]
    trig = np.nan
    sv = usd * rec_dir
    lo = 0
    for i in after:
        while rel[lo] <= rel[i] - WIN:
            lo += 1
        if sv[max(lo, after[0]):i + 1].sum() > thr:
            trig = float(rel[i])
            break
    out["flow_trig_ms"] = trig
    # price triggers
    psv = payer * (px / p0 - 1) * 1e4
    for X in PRICE_X:
        hit = np.where((rel >= 0) & (rel <= 3000) & (psv >= X))[0]
        out[f"px{X}_trig_ms"] = float(rel[hit[0]]) if len(hit) else np.nan
    # entries
    def entry(ms):
        if not np.isfinite(ms) or not np.isfinite(x60):
            return np.nan
        e = last_px(ts, px, t + ms)
        return payer * (x60 / e - 1) * 1e4
    out["x60_T+1s"], out["x60_T+2s"] = entry(1000), entry(2000)
    out["x60_flow"] = entry(trig + REACT_MS) if np.isfinite(trig) else np.nan
    for X in PRICE_X:
        tm = out[f"px{X}_trig_ms"]
        out[f"x60_px{X}"] = entry(tm + REACT_MS) if np.isfinite(tm) else np.nan
    out["x60_break"] = entry(out["break_ms"] + WIN + REACT_MS)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    D = os.path.join(a.out, "funding")
    E = pd.read_parquet(os.path.join(D, "s1_events.parquet"))
    E = E[E.f.abs() >= 0.001].sort_values("t").reset_index(drop=True)
    ct = {u["inst"]: u["ct"] for u in json.load(open(os.path.join(a.out, "universe.json")))}
    rows = []
    for r in E.itertuples():
        cp = os.path.join(D, "ticks_onset", f"{r.inst}_{int(r.t)}.parquet")
        if not os.path.exists(cp):
            continue
        o = one(pd.read_parquet(cp), int(r.t), float(r.f), ct.get(r.inst, 1.0),
                os.path.join(D, "s1", f"{r.inst}_{int(r.t)}.parquet"))
        if o:
            o.update(inst=r.inst, t=int(r.t), f=float(r.f))
            rows.append(o)
    R = pd.DataFrame(rows)
    R.to_parquet(os.path.join(D, "snapshot_events.parquet"))
    pd.set_option("display.width", 250)
    for name, S in (("|f| >= 0.3%", R[R.f.abs() >= 0.003]), ("|f| 0.1-0.3%", R[R.f.abs() < 0.003])):
        print(f"\n== {name}: n={len(S)}, coins={S.inst.nunique()}")
        prof = []
        for b in range(-1000, 3000, 100):
            net, gross = S[f"net{b:+d}"], S[f"gross{b:+d}"]
            share = (net / gross.replace(0, np.nan))
            prof.append({"win_ms": f"{b:+d}..{b + 100:+d}", "net_usd_mean": net.mean(), "net_usd_median": net.median(),
                         "one_sided_mean": share.mean(), "share_net_neg": (net < 0).mean(),
                         "gross_usd_mean": gross.mean(), "payer_px_bp_at_end": S[f"px{b + 100:+d}"].mean()})
        P = pd.DataFrame(prof).set_index("win_ms")
        print("flow (+ = receivers leaving; one_sided = net/gross) and payer-side price path:")
        print(P.round(2).to_string())
        print("\nbreak (largest payer-favorable 50 ms move in T..T+3 s): ms quantiles 10/25/50/75/90%:",
              S.break_ms.quantile([.1, .25, .5, .75, .9]).tolist(), " size bp mean", round(S.break_bp.mean(), 1),
              " median", round(S.break_bp.median(), 1))
        print("flow trigger ms quantiles:", S.flow_trig_ms.quantile([.1, .25, .5, .75, .9]).round(0).tolist(),
              " fires before the break:", round((S.flow_trig_ms < S.break_ms).mean(), 2))
        for X in PRICE_X:
            c = S[f"px{X}_trig_ms"]
            print(f"price trigger {X:>2} bp: fires in {c.notna().mean():.0%}; ms quantiles",
                  c.quantile([.1, .25, .5, .75, .9]).round(0).tolist(),
                  f" before the break: {(c < S.break_ms).mean():.2f}")
        cols = ["x60_T+1s", "x60_T+2s", "x60_flow", "x60_break"] + [f"x60_px{X}" for X in PRICE_X]
        T = S[cols].agg(["count", "mean", "median", "sem"]).T
        T["win"] = [(S[c] > 0).sum() / S[c].notna().sum() if S[c].notna().sum() else np.nan for c in cols]
        T["net_after_10bp"] = T["mean"] - 10
        print("\npayer entry -> T+60 s close, gross bp:")
        print(T.round(1).to_string())


if __name__ == "__main__":
    main()
