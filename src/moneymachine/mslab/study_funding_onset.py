"""When does the post-settlement flow start, and what is left for a payer who waits for it? (exploration)

Why: OKX books funding contract by contract 0.25-0.9 s after T (demo bills), and its help pages say a position held
"at the point of fee assessment" pays. The live 18:00 settlement of O showed taker flow AGAINST the expected direction
for the first 100 ms (latecomers escaping the fee before processing?) and then one 50 ms burst of receivers leaving at
+200 ms. If OKX snapshots at processing time, a payer entering before it pays the funding: the entry has to wait for
the processing, and the only public sign of it is that burst.

For every settlement in OUT/funding/s1_events.parquet with |f| >= MIN_ABS: trades from T-5 s to T+10 s (OKX trade
history, exchange timestamps), net taker notional in the receivers' exit direction per 50 ms bin, the onset (first bin
at or after T above max(5x the pre-T mean |net|, MIN_USD)), the escape flow between T and the onset, and the payer-side
return of an entry at the last trade price ONSET + L ms (L = 20, 50, 100, 250: our reaction after seeing the burst),
exit at the 1 s candle close at T+60 s (OUT/funding/s1 cache). Also: the price move from T to the onset.

  python -m moneymachine.mslab.study_funding_onset --out DIR [--min-abs 0.001]
Cache: OUT/funding/ticks_onset/{inst}_{T}.parquet
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from moneymachine.mslab.study_funding import Api
from moneymachine.mslab.study_funding_ticks import trades_around

MIN_USD = 1000.0
LAGS_MS = (20, 50, 100, 250)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-abs", type=float, default=0.001)
    a = ap.parse_args()
    D = os.path.join(a.out, "funding")
    E = pd.read_parquet(os.path.join(D, "s1_events.parquet"))
    E = E[E.f.abs() >= a.min_abs].sort_values("t").reset_index(drop=True)
    import json
    ct = {u["inst"]: u["ct"] for u in json.load(open(os.path.join(a.out, "universe.json")))}
    cache = os.path.join(D, "ticks_onset")
    os.makedirs(cache, exist_ok=True)
    api = Api()
    res = []
    for k, r in enumerate(E.itertuples()):
        t = int(r.t)
        cp = os.path.join(cache, f"{r.inst}_{t}.parquet")
        if os.path.exists(cp):
            tr = pd.read_parquet(cp)
        else:
            tr = trades_around(api, r.inst, t, before_s=5, after_s=10)
            tr.to_parquet(cp)
        if len(tr) < 5:
            continue
        payer = 1 if r.f > 0 else -1
        rel = tr.ts.to_numpy() - t
        usd = tr.px.to_numpy() * tr.sz.to_numpy() * ct.get(r.inst, 1.0) * np.where(tr.side.to_numpy() == payer, 1.0, -1.0)
        base = np.abs(np.array([usd[(rel >= b) & (rel < b + 50)].sum() for b in range(-5000, -500, 50)])).mean()
        bins = np.arange(0, 10_000, 50)
        net = np.array([usd[(rel >= b) & (rel < b + 50)].sum() for b in bins])
        thr = max(5 * base, MIN_USD)
        hit = np.nonzero(net > thr)[0]
        onset = int(bins[hit[0]]) if len(hit) else None
        px, ts = tr.px.to_numpy(), tr.ts.to_numpy()
        i0 = np.searchsorted(ts, t, side="left") - 1
        if i0 < 0:
            continue
        p0 = px[i0]

        def last_at(ms):
            j = np.searchsorted(ts, t + ms, side="right") - 1
            return px[j] if j >= 0 else np.nan
        s1p = os.path.join(D, "s1", f"{r.inst}_{t}.parquet")
        x60 = np.nan
        if os.path.exists(s1p):
            s1 = pd.read_parquet(s1p).set_index("ts")
            c = s1.close.reindex(pd.RangeIndex(t - 30_000, t + 70_000, 1000)).ffill()
            x60 = c.get(t + 59_000, np.nan)
        rec = {"inst": r.inst, "t": t, "f": r.f, "onset_ms": onset, "base_usd": round(base),
               "escape_usd": round(-usd[(rel >= 0) & (rel < (onset if onset is not None else 0))].sum()),
               "burst_usd": round(net[hit[0]]) if len(hit) else 0,
               "move_T_to_onset": payer * (last_at(onset) / p0 - 1) * 1e4 if onset is not None else np.nan,
               "move_1s": payer * (last_at(1000) / p0 - 1) * 1e4, "x60_from_p0": payer * (x60 / p0 - 1) * 1e4}
        for L in LAGS_MS:
            if onset is None:
                rec[f"onset+{L}_x60"] = np.nan
                continue
            ent = last_at(onset + 50 + L)      # the burst bin ends at onset+50 ms; we react L ms later
            rec[f"onset+{L}_x60"] = payer * (x60 / ent - 1) * 1e4
        rec["T+2s_x60"] = payer * (x60 / last_at(2000) - 1) * 1e4
        res.append(rec)
        if k % 25 == 0:
            print(f"{k}/{len(E)} {r.inst} onset {onset}", flush=True)
    R = pd.DataFrame(res)
    R.to_parquet(os.path.join(D, "onset_events.parquet"))
    R["absf"] = R.f.abs()
    for name, g in (("0.1-0.3%", R[R.absf < 0.003]), (">=0.3%", R[R.absf >= 0.003])):
        if not len(g):
            continue
        print(f"\n== |f| {name}: n={len(g)}, coins={g.inst.nunique()}, onset found in {g.onset_ms.notna().mean():.0%}")
        print("onset ms quantiles (10/25/50/75/90%):", g.onset_ms.quantile([.1, .25, .5, .75, .9]).round(0).tolist())
        print("share of onsets < 100 ms: %.0f%%, 100-500 ms: %.0f%%, 0.5-2 s: %.0f%%, > 2 s: %.0f%%" % tuple(
            100 * x for x in (np.mean(g.onset_ms < 100), np.mean((g.onset_ms >= 100) & (g.onset_ms < 500)),
                              np.mean((g.onset_ms >= 500) & (g.onset_ms < 2000)), np.mean(g.onset_ms >= 2000))))
        print("escape flow between T and the onset (USD; positive = against the receivers' exit direction, i.e. "
              "payers closing late): median %.0f, share > 0: %.0f%%" % (g.escape_usd.median(), 100 * np.mean(g.escape_usd > 0)))
        cols = ["move_T_to_onset", "move_1s", "x60_from_p0"] + [f"onset+{L}_x60" for L in LAGS_MS] + ["T+2s_x60"]
        t_ = g[cols].agg(["mean", "median", "sem", "count"]).T.round(1)
        t_["win"] = (g[cols] > 0).mean().round(2)
        print(t_.to_string())
        per = g.groupby("inst").onset_ms.agg(["count", "median", "min", "max"])
        print("onset by coin:\n" + per.to_string())


if __name__ == "__main__":
    main()
