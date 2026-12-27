"""Rule F on history with a fill condition (2026-12-27, after the first live signal bought nothing).

The research took "the first taker buy at or after our time" as our entry, however late. On 2026-12-23 (DNA) one sweep
took every ask up to OKX's price limit (+2.1 %) 15 ms after the relay's detection and bids worth ~0.46 M USDT queued
there: our market IOC 0.28 s later had nothing to buy. Here an entry at A + D counts only if another taker buy printed
within WIN ms (asks existed inside the limit) or the price had not moved yet; otherwise the notice earns 0.
A = the relay's detection for its own posts, else the first print >= +1 % after Upbit's stated second.
Net = after 10 bp fees and 1 % friction. Trades only (no sizes): a fill here can still be a partial one live.

  python -m moneymachine.mslab.study_listing_fill [study_other_listings' --dir]
"""
import sys

import numpy as np
import pandas as pd

d = sys.argv[1] if len(sys.argv) > 1 else "/opt/money-machine/mslab/study_other"
M = pd.read_parquet(d + "/measured.parquet")
M = M[M.ok & ~M.on_upbit_krw & ~M.coin.isin(["BTC", "ETH"])]
WIN, HOLD, TRAIL, FEE = 350, 600_000, 0.03, 10
def ev(r, D):
    W = pd.read_parquet(f"{d}/okx/{r.inst}_{int(r.t)}.parquet")
    if len(W) < 5: return None
    ts, px, buy = W.ts.to_numpy(np.int64), W.px.to_numpy(float), W.buy.to_numpy(bool)
    pre = ts < r.t - (0 if r.kind.startswith("up_list_krw") else 1500)
    if pre.sum() < 3: return None
    p0 = px[pre][-1]
    if r.kind == "up_list_krw":
        k = np.where((ts >= r.t - 500) & (ts <= r.t + 30_000) & (px >= p0 * 1.01))[0]
        if not len(k): return None
        A = ts[k[0]]
    else: A = r.t
    t = A + D * 1000
    j0 = np.searchsorted(ts, t, side="right") - 1
    moved = px[j0] / p0 - 1
    bi, si = np.where(buy)[0], np.where(~buy)[0]
    kb = np.searchsorted(ts[bi], t, side="left")
    if kb >= len(bi) or ts[bi[kb]] > t + 60_000: return None
    j, wait = bi[kb], ts[bi[kb]] - t
    n_win = int(((ts[bi] >= t) & (ts[bi] <= t + WIN)).sum())
    sg_t, sg_p = ts[j:np.searchsorted(ts, ts[j] + HOLD, side="right")], px[j:np.searchsorted(ts, ts[j] + HOLD, side="right")]
    hit = np.where(sg_p <= np.maximum.accumulate(sg_p) * (1 - TRAIL))[0]
    xt = sg_t[hit[0]] if len(hit) else ts[j] + HOLD
    ks = np.searchsorted(ts[si], xt, side="left")
    if ks >= len(si): return None
    net = (px[si[ks]] / px[j] - 1) * 1e4 - FEE - 100
    return dict(eid=r.eid, coin=r.coin, day=pd.to_datetime(r.t, unit="ms").strftime("%y-%m-%d"), moved=moved * 100, wait=wait, n=n_win, net=net / 100,
                fill=(wait <= WIN) or moved < 0.005, jump_ms=int(A - r.t))
def show(name, S):
    for D in (0.02, 0.1, 0.28, 0.5, 1.0, 1.3, 1.5, 1.7, 2.0):
        R = pd.DataFrame([x for x in (ev(r, D) for r in S.itertuples(index=False)) if x])
        if not len(R): print(name, D, "none"); continue
        g = R.groupby("eid").agg(net=("net", "mean"), fill=("fill", "mean")); f = R[R.fill]
        R["eff"] = np.where(R.fill, R.net, 0.0)
        e = R.groupby("eid").eff.mean()
        print(f"{name:26} +{D:4.2f}s n={len(g):3d} fillable {100*R.fill.mean():4.0f}%  assumed {g.net.mean():+5.1f}%  only fills {f.net.mean():+5.1f}% (median {f.net.median():+5.1f}, win {100*(f.net>0).mean():3.0f}%)  "
              f"unfilled ones {R[~R.fill].net.mean():+5.1f}%  per notice incl. zeros {e.mean():+5.2f}% ±{e.std()/len(e)**.5:4.2f}")
    return
T = lambda s: pd.Timestamp(s, tz="UTC").timestamp() * 1000
show("relay KRW, own detection", M[M.kind == "up_list_clw"])
show("Upbit KRW 2025-26, jump", M[(M.kind == "up_list_krw") & (M.t >= T("2025-01-01"))])
show("Upbit KRW 2026, jump", M[(M.kind == "up_list_krw") & (M.t >= T("2026-01-01"))])
show("Upbit KRW 2022-24, jump", M[(M.kind == "up_list_krw") & (M.t < T("2025-01-01"))])
show("Bithumb, relay detection", M[M.kind == "bt_list"])
print("\nlast 31 relay events at +0.28 s")
for r in M[M.kind == "up_list_clw"].sort_values("t").itertuples(index=False):
    x = ev(r, 0.28)
    if x: print(f"{x['day']} {x['coin']:9} moved {x['moved']:+5.1f}%  first taker buy after {x['wait']:6.0f} ms, buys in window {x['n']:4d}  {'FILL' if x['fill'] else 'no  '} net {x['net']:+6.1f}%")
