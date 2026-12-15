"""Conditional short puts (registered 2026-12-15, research/2026-12-15_有条件卖看跌试验登记.md).

Each week, per coin (half the book each): sell a 7-day cash-secured put 1 standard deviation out of the money
only if the trend rule is long that coin AND its implied vol (DVOL) is at or above its own 90-day mean.
Otherwise that half stays in USDT. Premium = haircut x Black-Scholes at DVOL; marked at full Black-Scholes.

    python -m moneymachine.ml.optcond run
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd

from moneymachine.ml import multi as M
from moneymachine.ml import trend as T

FAMILY = "dev-v10-optcond"
HAIRCUT = 0.95                      # OKX coin-margined ~1-week 1-sd puts: bid ~95% of mark (public data, 2026-12-15)
STRESS = 0.85
LOOKBACK = 90
PASS = {"sharpe": 0.7, "nw_t": 2.0, "max_dd": 0.30, "alpha_t": 2.0, "sharpe_stress": 0.5}


def cond_short_put(d: dict, *, haircut: float = HAIRCUT, k: float = 1.0, use_trend: bool = True,
                   use_iv: bool = True, lend: bool = False) -> pd.DataFrame:
    px, iv = d["px"], d["dvol"]
    days = M.window(d["days"])
    rolls = set(days[::M.WEEK])
    trend_long = T.target_weights(px, 2, True, px.notna()) > 0
    iv_mean = iv.shift(1).rolling(LOOKBACK, min_periods=LOOKBACK // 2).mean()
    rate = d["lend"]["USDT"]["lendingRate"].reindex(px.index).ffill().fillna(0.0) / 365
    cash, legs, rows, dead, eq_prev, used = 1.0, [], [], False, 1.0, 0.0

    def liab(t, S):
        return sum(q * M.bs(S[c], K, max(e - t, 0) / M.DAY / 365, s0 if not np.isfinite(iv[c].get(t, np.nan)) else float(iv[c].get(t)), "put")
                   for c, q, K, e, s0 in legs)

    for t in days:
        if dead:
            rows.append((int(t), 0.0, 1.0))
            continue
        S = {c: float(px.loc[t, c]) for c in M.COINS}
        if t in rolls:
            for c, q, K, e, s0 in legs:
                pay = q * max(K - S[c], 0.0)
                cash -= pay + (M.SPOT_TAKER * k * q * S[c] if pay > 0 else 0.0)
            legs, used = [], 0.0
            eq = cash
            for c in M.COINS:
                s = float(iv[c].get(t, np.nan))
                ok = np.isfinite(s) and s > 0
                ok = ok and (not use_trend or bool(trend_long.loc[t, c]))
                ok = ok and (not use_iv or (np.isfinite(iv_mean.loc[t, c]) and s >= float(iv_mean.loc[t, c])))
                if not ok:
                    continue
                K = S[c] * (1 - s * math.sqrt(M.WEEK / 365))
                q = (eq / 2) / K
                cash += q * (haircut * M.bs(S[c], K, M.WEEK / 365, s, "put") - M.OPT_FEE * k * S[c])
                legs.append((c, q, K, t + M.WEEK * M.DAY, s))
                used += 0.5
        if lend:
            cash += (1 - used) * eq_prev * float(rate.loc[t])
        t1 = t + M.DAY
        S1 = {c: float(px.loc[t1, c]) if np.isfinite(px.loc[t1, c]) else S[c] for c in M.COINS}
        eq1 = cash - liab(t1, S1)
        if eq1 <= 0:
            rows.append((int(t), -1.0, 1 - used))
            dead = True
            continue
        rows.append((int(t), eq1 / eq_prev - 1, 1 - used))
        eq_prev = eq1
    return pd.DataFrame(rows, columns=["t", "net", "idle"]).set_index("t")


def run() -> dict:
    from moneymachine.ml.meme import alpha
    from moneymachine.ml.registry import Registry

    d = M.load()
    s1 = M.s1_trend(d)["net"]
    main = cond_short_put(d)
    r = main["net"]
    m = M.stats(r)
    m["sharpe_stress"] = M.stats(cond_short_put(d, haircut=STRESS)["net"])["sharpe"]
    m["sharpe_cost2x"] = M.stats(cond_short_put(d, k=2.0)["net"])["sharpe"]
    m.update({f"vs_S1_{a}": b for a, b in alpha(r, s1).items()})
    m["share_weeks_selling"] = float(1 - main["idle"].mean())
    m["pass"] = {"sharpe": m["sharpe"] >= PASS["sharpe"], "nw_t": m["nw_t"] >= PASS["nw_t"], "max_dd": m["max_dd"] <= PASS["max_dd"],
                 "alpha_vs_S1": m["vs_S1_alpha_ann"] > 0 and m["vs_S1_alpha_t"] >= PASS["alpha_t"],
                 "sharpe_stress": m["sharpe_stress"] >= PASS["sharpe_stress"]}
    m["passed"] = all(m["pass"].values())
    desc = {"unconditional_h095": M.stats(cond_short_put(d, use_trend=False, use_iv=False)["net"]),
            "trend_only": M.stats(cond_short_put(d, use_iv=False)["net"]),
            "iv_only": M.stats(cond_short_put(d, use_trend=False)["net"]),
            "main_h100": M.stats(cond_short_put(d, haircut=1.0)["net"]),
            "main_h110": M.stats(cond_short_put(d, haircut=1.10)["net"]),
            "main_with_lending": M.stats(cond_short_put(d, lend=True)["net"]),
            "corr_with_S1": float(pd.concat([r, s1], axis=1).corr().iloc[0, 1])}
    out = {"main": m, "descriptive": desc}
    M.OUT.mkdir(parents=True, exist_ok=True)
    (M.OUT.parent / "optcond_metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    Registry().record(FAMILY, "O1:cond_short_put", {"haircut": HAIRCUT, "lookback": LOOKBACK, "start": M.START, "end": M.END},
                      {k: v for k, v in m.items() if not isinstance(v, dict)} | {"by_year": m["by_year"]}, r)
    return out


if __name__ == "__main__":
    if (sys.argv[1] if len(sys.argv) > 1 else "") == "run":
        o = run()
        print(json.dumps({k: o["main"][k] for k in ("ann", "sharpe", "nw_t", "max_dd", "vs_S1_alpha_ann", "vs_S1_alpha_t",
                                                    "sharpe_stress", "share_weeks_selling", "passed")}, indent=1, default=float))
    else:
        print(__doc__)
