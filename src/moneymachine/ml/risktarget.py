"""P4: the T1a trend signal with leverage set by portfolio risk instead of a fixed multiple, one registered run.

Registration: research/2026-12-18_风险目标杠杆登记.md (family ``dev-v12-risktarget``, one trial). Compared with
P3's fixed 2x (runs/ml/perp3x/result.json). ``target_weights`` is shared with the live trader.

    python -m moneymachine.ml.risktarget run
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from moneymachine.ml import multi as M
from moneymachine.ml import perp3x as P3
from moneymachine.ml import trend as T

FAMILY = "dev-v12-risktarget"
RISK_TARGET = 0.55          # annual vol of the full-signal portfolio (fixed 2x realised 57.6% in P3)
COV_DAYS, COV_MIN = 60, 40
MAX_COIN, MAX_GROSS = 2.0, 3.0
OUT = Path("runs/ml/risktarget")


def target_weights(px: pd.DataFrame) -> pd.DataFrame:
    """Target weight per day (share of equity, signed) for the columns of px, before the band."""
    lr = np.log(px).diff()
    s = T.signal(px)
    sig = lr.rolling(COV_DAYS, min_periods=COV_MIN).std() * np.sqrt(365)
    cov = lr.rolling(COV_DAYS, min_periods=COV_MIN).cov() * 365          # MultiIndex (t, coin)
    cols = list(px.columns)
    out = np.zeros((len(px), len(cols)))
    for i, t in enumerate(px.index):
        st, vt = s.loc[t].to_numpy(dtype=float), sig.loc[t].to_numpy(dtype=float)
        if np.isnan(st).any() or np.isnan(vt).any() or (vt <= 0).any():
            continue
        try:
            C = cov.loc[t].reindex(index=cols, columns=cols).to_numpy(dtype=float)
        except KeyError:
            continue
        if np.isnan(C).any():
            continue
        v = np.sign(st) / vt
        if not v.any():
            continue
        sp = float(np.sqrt(v @ C @ v))
        if sp <= 0:
            continue
        w = RISK_TARGET / sp * np.abs(st) * v
        w = w * min(1.0, MAX_COIN / np.abs(w).max()) if np.abs(w).max() > 0 else w
        g = np.abs(w).sum()
        w = w * min(1.0, MAX_GROSS / g) if g > 0 else w
        out[i] = w
    return pd.DataFrame(out, index=px.index, columns=cols)


def path(d: dict, *, k: float = 1.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Same loop and costs as multi.trend_path (perp taker, funding), with P4 targets."""
    from moneymachine.ml.portfolio import CostModel

    px, costs = d["px"], CostModel(multiplier=k)
    days = M.window(d["days"], P3.START, P3.END)
    tgt = target_weights(px)
    r_fwd = (px.shift(-1) / px - 1).fillna(0.0)
    fund = d["fund"].reindex(index=px.index, columns=px.columns).fillna(0.0)
    hs = np.clip(costs.hs_a * (1e8 / d["adv"].clip(lower=1.0)) ** costs.hs_b, costs.hs_min, costs.hs_max)
    w = pd.Series(0.0, index=px.columns)
    rows, ws = [], []
    for t in days:
        new = T.apply_band(tgt.loc[t], w)
        trade = (new - w).abs()
        cost = float((trade * (M.PERP_TAKER + hs.loc[t].fillna(costs.hs_max) + T.SLIP)).sum()) * costs.multiplier
        r, f = r_fwd.loc[t], fund.loc[t]
        gross, fpay = float((new * r).sum()), float(-(new * f).sum())
        net = gross + fpay - cost
        rows.append((int(t), net, float(new.abs().sum()), cost, fpay))
        ws.append(new.rename(int(t)))
        w = new * (1 + r) / (1 + net) if 1 + net > 0 else new * 0
    daily = pd.DataFrame(rows, columns=["t", "net", "gross_exp", "cost", "funding"]).set_index("t")
    return daily, pd.DataFrame(ws)


def evaluate(d: dict, k: float = 1.0) -> tuple[dict, pd.Series]:
    daily, ws = path(d, k=k)
    r = daily["net"]
    s = M.stats(r)
    worst = P3.intraday_worst(ws, d["px"])
    liq = worst[worst <= -P3.LIQ_LOSS]
    s.update({"half_edge_cagr": P3.cagr(r - 0.5 * r.mean()),
              "ann_cost": float(daily["cost"].mean() * 365), "ann_funding": float(daily["funding"].mean() * 365),
              "avg_gross": float(daily["gross_exp"].mean()), "max_gross": float(daily["gross_exp"].max()),
              "gross_by_year": {int(y): float(v) for y, v in
                                daily["gross_exp"].groupby(pd.to_datetime(daily.index, unit="ms").year).mean().items()},
              "worst_intraday": float(worst.min()),
              "worst_intraday_day": str(pd.Timestamp(int(worst.idxmin()), unit="ms").date()),
              "liquidations": int(len(liq))})
    return s, r


def run() -> dict:
    from moneymachine.ml.registry import Registry

    base = json.loads((P3.OUT / "result.json").read_text())["trials"]["2x"]
    d = M.load()
    m, r = evaluate(d)
    m2, _ = evaluate(d, k=2.0)
    m["sharpe_cost2x"] = m2["sharpe"]
    v = {"max_dd": m["max_dd"] <= base["max_dd"], "cagr": m["ann"] >= base["ann"] - 0.02,
         "half_edge": m["half_edge_cagr"] >= base["half_edge_cagr"], "sharpe": m["sharpe"] >= base["sharpe"],
         "no_liquidation": m["liquidations"] == 0}
    v["switch_live"] = all(v.values())
    m["verdict"] = v
    m["absolute"] = {"sharpe>=0.7": m["sharpe"] >= 0.7, "nw_t>=2": m["nw_t"] >= 2.0}
    cfg = {"rule": "T1a_risk_target", "risk_target": RISK_TARGET, "cov_days": COV_DAYS, "max_coin": MAX_COIN,
           "max_gross": MAX_GROSS, "band": T.BAND, "start": P3.START, "end": P3.END, "fee": M.PERP_TAKER}
    Registry().record(FAMILY, "P4_risk_target", cfg, m, r)
    out = {"P4": m, "fixed_2x": base}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(json.dumps(out, indent=1, default=float, ensure_ascii=False))
    return out


def show(out: dict) -> None:
    for name, m in out.items():
        print(f"{name:9s} ann {m['ann']:+7.1%}  Sharpe {m['sharpe']:.3f}  t {m['nw_t']:.2f}  maxDD {m['max_dd']:.1%}"
              f"  worst week {m['worst_week']:+.0%}  half-edge {m['half_edge_cagr']:+.1%}  cost×2 Sharpe {m['sharpe_cost2x']:.2f}"
              f"  liq {m['liquidations']}  worst intraday {m['worst_intraday']:+.1%}  avg gross {m['avg_gross']:.2f}"
              f"  max gross {m['max_gross']:.2f}  cost {m['ann_cost']:.1%}  funding {m['ann_funding']:+.1%}")
        print(f"{'':9s} by year { {y: round(v, 3) for y, v in m['by_year'].items()} }")
        if "gross_by_year" in m:
            print(f"{'':9s} avg gross by year { {y: round(v, 2) for y, v in m['gross_by_year'].items()} }")
        if "verdict" in m:
            print(f"{'':9s} verdict {m['verdict']}  absolute {m.get('absolute')}")


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        show(run())
    else:
        print(__doc__)
