"""v6 (2026-12-12): funding-aware construction after Gate B (research/2026-12-12_门槛B考试结果.md).

Gate B showed the signal still predicts (IC 0.072, t 3.83) but funding ate the money (B1b paid
19.8 %/yr). F2 = B1b's construction ranked by expected return net of funding, with the hedge on
half-shrunk betas. Recorded as one trial (family ``dev-v6``) on the same clean dev window as
the v3 trials. The exam window is spent: results there are reported, never confirmatory.
F1 = trial A2 exactly as registered in v3 (optimizer + funding in alpha), not a new trial.
"""
from __future__ import annotations

import json
from dataclasses import replace
from functools import partial

import numpy as np
import pandas as pd

from moneymachine.ml.exam import OUT as EXAM_OUT
from moneymachine.ml.exam import SEED, newey_west_t, signals
from moneymachine.ml.experiment import KRONOS_CLEAN_FROM, dev_long, evaluate, load_panel, run_trial
from moneymachine.ml.portfolio import CostModel, run_concentrated
from moneymachine.ml.registry import Registry
from moneymachine.ml.research_v3 import V2_CFG, v2_signal
from moneymachine.ml.validation import DAY, HOLDOUT_START

FAMILY = "dev-v6"
DEV = (KRONOS_CLEAN_FROM, HOLDOUT_START - 3 * DAY)
SHRINK = 0.5
CONSTRUCTIONS = {
    "B1b": (V2_CFG, partial(run_concentrated, n=8, nav=1000.0, lots=None)),
    "F2": (V2_CFG, partial(run_concentrated, n=8, nav=1000.0, lots=None, funding_aware=True, beta_shrink=SHRINK)),
    "ML_v2": (V2_CFG, None),
    "F1(A2)": (replace(V2_CFG, funding_in_alpha=True), None),
    "L1": (V2_CFG, partial(run_concentrated, n=8, nav=1000.0, lots=None, long_only=True)),
}
KEYS = ("sharpe", "gross_sharpe", "ann_return", "ann_cost", "ann_funding", "turnover_day", "max_dd")


def _runs(panel, sig, start, end) -> dict:
    out = {}
    for name, (cfg, runner) in CONSTRUCTIONS.items():
        m, d, _ = evaluate(panel, sig, cfg, CostModel(), start=start, end=end, runner=runner)
        btc = np.expm1(panel.fwd_lr[1]["BTC-USDT-SWAP"]).reindex(d.index).to_numpy()
        ok = np.isfinite(btc)
        out[name] = ({k: float(m[k]) for k in KEYS} | {"realised_beta": float(np.polyfit(btc[ok], d["net"][ok], 1)[0])},
                     d)
    return out


def _paired(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Daily differences a − b on the same days: net and funding, mean per year and NW t."""
    out = {}
    for col in ("net", "funding"):
        x = (a[col] - b[col]).dropna().to_numpy()
        out[col] = {"ann_diff": float(x.mean() * 365), "nw_t": newey_west_t(x), "sd_day": float(x.std(ddof=1)),
                    "days": int(len(x))}
    return out


def lowvol_like(sig: pd.Series, panel) -> pd.Series:
    """Trial T2a: the plain low-volatility factor, z(−idio_vol60), on the same (day, coin) set."""
    from moneymachine.ml.exam import _z

    v = panel.feats["idio_vol60"].stack(future_stack=True)
    v.index.names = ["t", "inst"]
    return _z(-v.reindex(sig.index).dropna())


def run_more() -> dict:
    """L1 (long leg + BTC hedge, v2 signal) and T2a (low-vol factor through B1b's construction):
    two more dev-v6 trials, 2026-12-12."""
    panel = load_panel()
    df = dev_long(panel, 1)
    sig = v2_signal()
    lv = lowvol_like(sig, panel)
    b1b = CONSTRUCTIONS["B1b"][1]
    reg = Registry()
    run_trial(reg, panel, df, family=FAMILY, name="L1:long_only+btc_hedge:n8:nav1000", signal=sig, pcfg=V2_CFG,
              costs=CostModel(), start=DEV[0], end=DEV[1], runner=CONSTRUCTIONS["L1"][1],
              extra={"construction": "concentrated", "n": 8, "buffer": 16, "nav": 1000.0, "long_only": True})
    run_trial(reg, panel, df, family=FAMILY, name="T2a:lowvol_factor:B1b_construction", signal=lv, pcfg=V2_CFG,
              costs=CostModel(), start=DEV[0], end=DEV[1], runner=b1b,
              extra={"signal": "-idio_vol60", "construction": "concentrated", "n": 8, "nav": 1000.0})
    ex = json.loads((EXAM_OUT / "result.json").read_text())
    start, end = ex["window"]
    _, _, prod = signals(panel, start, end, f"exam_s{SEED}")
    res = {}
    for part, s_model, s_lv, a, b in (("dev", sig, lv, *DEV), ("exam_window_not_confirmatory", prod,
                                                                 lowvol_like(prod, panel), start, end)):
        rows = {}
        for name, s, runner in (("B1b", s_model, b1b), ("L1", s_model, CONSTRUCTIONS["L1"][1]),
                                ("T2a", s_lv, b1b)):
            m, d, _ = evaluate(panel, s, V2_CFG, CostModel(), start=a, end=b, runner=runner)
            btc = np.expm1(panel.fwd_lr[1]["BTC-USDT-SWAP"]).reindex(d.index).to_numpy()
            ok = np.isfinite(btc)
            rows[name] = {k: float(m[k]) for k in KEYS} | {
                "realised_beta": float(np.polyfit(btc[ok], d["net"][ok], 1)[0])}
        res[part] = rows
    (EXAM_OUT.parent / "v6_more.json").write_text(json.dumps(res, indent=1))
    return res


def run() -> dict:
    panel = load_panel()
    res = {}
    sig = v2_signal()
    dev = _runs(panel, sig, *DEV)
    df = dev_long(panel, 1)
    run_trial(Registry(), panel, df, family=FAMILY, name="F2:funding_aware+beta_shrink0.5:n8:nav1000",
              signal=sig, pcfg=V2_CFG, costs=CostModel(), start=DEV[0], end=DEV[1],
              runner=CONSTRUCTIONS["F2"][1], extra={"construction": "concentrated", "n": 8, "buffer": 16,
                                                    "nav": 1000.0, "funding_aware": True, "beta_shrink": SHRINK})
    res["dev"] = {k: v[0] for k, v in dev.items()}
    res["dev_paired"] = {"F2-B1b": _paired(dev["F2"][1], dev["B1b"][1]),
                         "F1-ML_v2": _paired(dev["F1(A2)"][1], dev["ML_v2"][1])}
    ex = json.loads((EXAM_OUT / "result.json").read_text())
    start, end = ex["window"]
    _, _, prod = signals(panel, start, end, f"exam_s{SEED}")
    hold = _runs(panel, prod, start, end)
    res["exam_window_not_confirmatory"] = {k: v[0] for k, v in hold.items()}
    res["exam_window_paired"] = {"F2-B1b": _paired(hold["F2"][1], hold["B1b"][1]),
                                 "F1-ML_v2": _paired(hold["F1(A2)"][1], hold["ML_v2"][1])}
    (EXAM_OUT.parent / "v6_f2.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["more"]:
        for part, rows in run_more().items():
            print(f"== {part}")
            for name, m in rows.items():
                print(f"  {name:5s} " + "  ".join(f"{k} {m[k]:+.3f}" for k in (*KEYS, "realised_beta")))
        sys.exit()
    r = run()
    for part in ("dev", "exam_window_not_confirmatory"):
        print(f"== {part}")
        for name, m in r[part].items():
            print(f"  {name:8s} " + "  ".join(f"{k} {m[k]:+.3f}" for k in (*KEYS, "realised_beta")))
    for part in ("dev_paired", "exam_window_paired"):
        print(f"== {part}")
        for name, d in r[part].items():
            print(f"  {name:9s} " + " | ".join(f"{c}: {v['ann_diff']:+.1%}/yr t={v['nw_t']:.2f} sd/day={v['sd_day']:.4f}"
                                              for c, v in d.items()))
