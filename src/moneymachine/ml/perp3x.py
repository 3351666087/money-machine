"""P3: the v5 T1a trend rule (BTC + ETH, long/short) at 3x on OKX perps, one registered run.

Registration: research/2026-12-18_三倍永续多空趋势登记.md (family ``dev-v11-perp3x``; trials: 3x, plus 2x and 1x
as the pre-registered fallbacks). References (not trials): 5x, long-only 3x, the Binance 2019-12 → 2026-10 sample.

    python -m moneymachine.ml.perp3x run
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from moneymachine.ml import data as D
from moneymachine.ml import multi as M
from moneymachine.ml import trend as T
from moneymachine.ml.features import _wide

FAMILY = "dev-v11-perp3x"
DAY = T.DAY
START = int(pd.Timestamp("2021-09-01", tz="UTC").value // 10**6)      # first day with OKX funding data
END = M.END                                                           # exclusive: last day 2026-12-12
LIQ_LOSS = 0.85                       # intraday worst-case loss of the day's starting equity counted as liquidation
PASS = {"sharpe": 0.7, "nw_t": 2.0, "sharpe_cost2x": 0.5}
OUT = Path("runs/ml/perp3x")


def cagr(r: pd.Series) -> float:
    eq = float((1 + r).prod())
    return eq ** (365 / len(r)) - 1 if eq > 0 else -1.0


def intraday_worst(weights: pd.DataFrame, px: pd.DataFrame) -> pd.Series:
    """Worst-case return within each holding day: longs at the day's low, shorts at its high, both coins at once.
    weights are decided at t (share of equity at t) and held to t + 1; the bar closing at t + 1 holds that day's
    high and low (the same close-time index as ``px``)."""
    insts = [M.PERP[c] for c in M.COINS]
    hi = _wide("bars_1D", insts, "high", D.ROOT, DAY).sort_index().rename(columns={M.PERP[c]: c for c in M.COINS})
    lo = _wide("bars_1D", insts, "low", D.ROOT, DAY).sort_index().rename(columns={M.PERP[c]: c for c in M.COINS})
    w = weights.reindex(columns=list(M.COINS)).fillna(0.0)
    t1 = w.index + DAY
    p0 = px.reindex(w.index)[list(M.COINS)].to_numpy()
    h1 = hi.reindex(t1)[list(M.COINS)].to_numpy()
    l1 = lo.reindex(t1)[list(M.COINS)].to_numpy()
    wv = w.to_numpy()
    adverse = np.where(wv > 0, wv * (l1 / p0 - 1), np.where(wv < 0, wv * (h1 / p0 - 1), 0.0))
    return pd.Series(np.nansum(adverse, axis=1), index=w.index)


def evaluate(d: dict, lev: float, *, long_only: bool = False, k: float = 1.0) -> tuple[dict, pd.Series]:
    daily, ws = M.trend_path(d, start=START, end=END, long_only=long_only, scale=lev, fee=M.PERP_TAKER,
                             funding=True, k=k)
    r = daily["net"]
    s = M.stats(r)
    worst = intraday_worst(ws, d["px"])
    liq_days = worst[worst <= -LIQ_LOSS]
    s.update({"half_edge_cagr": cagr(r - 0.5 * r.mean()),
              "ann_cost": float(daily["cost"].mean() * 365), "ann_funding": float(daily["funding"].mean() * 365),
              "avg_gross": float(daily["gross_exp"].mean()), "max_gross": float(daily["gross_exp"].max()),
              "worst_intraday": float(worst.min()),
              "worst_intraday_day": str(pd.Timestamp(int(worst.idxmin()), unit="ms").date()),
              "liquidations": int(len(liq_days)),
              "liquidation_days": [str(pd.Timestamp(int(t), unit="ms").date()) for t in liq_days.index[:10]]})
    return s, r


def binance_reference(lev: float) -> dict:
    """Longer sample, descriptive only: Binance spot closes + Binance funding, 2019-12 → 2026-10 (data end)."""
    T.END = int(pd.Timestamp("2026-10-16", tz="UTC").value // 10**6)
    bn = T.inputs_t1()
    end = int(bn["px"].dropna().index.max())
    fee0 = T.FEE
    T.FEE = M.PERP_TAKER
    try:
        res = T.backtest({**bn, "n": 2 / lev}, long_only=False, start=T.T1_START, end=end)
    finally:
        T.FEE = fee0
    r = res["daily"]["net"]
    s = M.stats(r)
    s["half_edge_cagr"] = cagr(r - 0.5 * r.mean())
    return s


def verdict(m: dict, m2: dict) -> dict:
    v = {"sharpe": m["sharpe"] >= PASS["sharpe"], "nw_t": m["nw_t"] >= PASS["nw_t"],
         "sharpe_cost2x": m2["sharpe"] >= PASS["sharpe_cost2x"], "no_liquidation": m["liquidations"] == 0,
         "half_edge_cagr": m["half_edge_cagr"] > 0}
    v["passed"] = all(v.values())
    return v


def run() -> dict:
    from moneymachine.ml.registry import Registry

    d = M.load()
    out: dict = {"window": [str(pd.Timestamp(START, unit="ms").date()), str(pd.Timestamp(END - DAY, unit="ms").date())],
                 "trials": {}, "reference": {}}
    reg = Registry()
    for lev in (3.0, 2.0, 1.0):
        m, r = evaluate(d, lev)
        m2, _ = evaluate(d, lev, k=2.0)
        m["sharpe_cost2x"] = m2["sharpe"]
        m["verdict"] = verdict(m, m2)
        cfg = {"rule": "T1a", "lev": lev, "venue": "okx_perp", "start": START, "end": END, "n": 2,
               "vol_target": T.VOL_TARGET, "band": T.BAND, "fee": M.PERP_TAKER, "liq_loss": LIQ_LOSS}
        reg.record(FAMILY, f"P3_{int(lev)}x", cfg, m, r)
        out["trials"][f"{int(lev)}x"] = m
    for name, kw in (("5x", {"lev": 5.0}), ("3x_long_only", {"lev": 3.0, "long_only": True})):
        m, _ = evaluate(d, **kw)
        out["reference"][name] = m
    out["reference"]["binance_3x"] = binance_reference(3.0)
    out["reference"]["binance_1x"] = binance_reference(1.0)
    chosen = next((k for k in ("3x", "2x", "1x") if out["trials"][k]["verdict"]["passed"]), None)
    edge_ok = all(out["trials"]["3x"]["verdict"][c] for c in ("sharpe", "nw_t", "sharpe_cost2x"))
    out["decision"] = {"live_leverage": chosen, "signal_edge_ok": edge_ok}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(json.dumps(out, indent=1, default=float, ensure_ascii=False))
    return out


def show(out: dict) -> None:
    print(f"window {out['window'][0]} → {out['window'][1]}")
    rows = {**{f"trial {k}": v for k, v in out["trials"].items()}, **{f"ref {k}": v for k, v in out["reference"].items()}}
    for name, m in rows.items():
        extra = (f"  liq {m['liquidations']}  worst intraday {m['worst_intraday']:+.1%} ({m['worst_intraday_day']})"
                 f"  funding {m['ann_funding']:+.1%}/yr  cost {m['ann_cost']:.1%}/yr" if "liquidations" in m else "")
        c2 = f"  cost×2 Sharpe {m['sharpe_cost2x']:.2f}" if "sharpe_cost2x" in m else ""
        print(f"{name:18s} ann {m['ann']:+7.1%}  Sharpe {m['sharpe']:.2f}  t {m['nw_t']:.2f}  maxDD {m['max_dd']:.0%}"
              f"  worst week {m['worst_week']:+.0%}  half-edge {m['half_edge_cagr']:+.1%}{c2}{extra}")
        if "verdict" in m:
            print(f"{'':18s} verdict {m['verdict']}")
        print(f"{'':18s} by year { {y: round(v, 3) for y, v in m['by_year'].items()} }")
    print("decision", out["decision"])


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        show(run())
    else:
        print(__doc__)
