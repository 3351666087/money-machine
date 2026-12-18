"""P5: dynamic rebalancing times for the 2x perp trend (registration research/2026-12-19_动态调仓时机登记.md).

Family ``dev-v13-dynamic-rebalance``: V1 tranches, V2 event trigger (CUSUM), V3 signal flips with hysteresis,
V4 intraday stop, V5 volatility-shock de-risking, each against V0 (the live rule: 00:00 UTC once a day).
Hourly engine: weights are shares of equity, drift with prices every hour and trade only at decision times.

    .venv/bin/python -m moneymachine.ml.dynreb run
"""
import json
import sys

import numpy as np
import pandas as pd

from moneymachine.ml import multi as M
from moneymachine.ml import trend as T

FAMILY = "dev-v13-dynamic-rebalance"
HR, DAY = 3_600_000, M.DAY
START = int(pd.Timestamp("2022-03-01", tz="UTC").value // 10**6)
END = M.END                                                     # exclusive: last day 2026-12-12
MID = int(pd.Timestamp("2024-07-01", tz="UTC").value // 10**6)
COINS = list(M.COINS)
LEV, VT = 2.0, T.VOL_TARGET
COST = M.PERP_TAKER + M.HALF_SPREAD + M.SLIP                    # 8 bp per unit of notional traded
LIQ_LOSS = 0.85
CUSUM_K, HYST_K, STOP_K, SHOCK_X = 1.0, 0.5, 2.0, 2.0
PHASES = (0, 6, 12, 18)


def prepare(d: dict) -> dict:
    """Hourly closes (index = close time), funding per hour, signal and 60-day vol evaluated at every hour."""
    grid = np.arange(int(pd.Timestamp("2021-11-01", tz="UTC").value // 10**6) + HR, END + DAY + HR, HR)
    P = pd.DataFrame({c: pd.Series(d["hourly"][c]["c"].to_numpy(float), index=d["hourly"][c]["ts"].to_numpy() + HR)
                      for c in COINS}).reindex(grid).ffill()
    lp = np.log(P)
    sig = sum(np.sign(lp - lp.shift(L * 24)) for L in T.LOOKBACKS) / len(T.LOOKBACKS)
    sig = sig.where(lp.shift(max(T.LOOKBACKS) * 24).notna())
    r24 = lp - lp.shift(24)
    phase = P.index.to_numpy() % DAY
    vol = pd.DataFrame(index=P.index, columns=COINS, dtype=float)
    for ph in np.unique(phase):                                 # 60 daily returns ending at the same hour of day
        m = phase == ph
        vol.loc[m] = r24[m].rolling(60, min_periods=40).std().to_numpy() * np.sqrt(365)
    vol_short = (lp - lp.shift(1)).rolling(24).std() * np.sqrt(24 * 365)
    fd = d["fund"].fillna(0.0)
    day_of = (P.index.to_numpy() // DAY) * DAY
    FH = pd.DataFrame({c: fd[c].reindex(day_of).to_numpy() / 24 for c in COINS}, index=P.index).fillna(0.0)
    R1 = (P.shift(-1) / P - 1).fillna(0.0)
    return {"P": P, "lp": lp.to_numpy(), "sig": sig.to_numpy(), "vol": vol.to_numpy(float),
            "vol_short": vol_short.to_numpy(), "FH": FH.to_numpy(), "R1": R1.to_numpy(), "t": P.index.to_numpy()}


def target(s: float, vol: float) -> float:
    """The live rule: T.target_weights(px, n=2/LEV) = s * min(1, VT/vol) * LEV/2 per coin (gross at most LEV)."""
    if not np.isfinite(s) or not np.isfinite(vol) or vol <= 0:
        return 0.0
    return LEV / len(COINS) * s * min(1.0, VT / vol)


def band(tgt: float, cur: float) -> float:
    flip = np.sign(tgt) != np.sign(cur)
    big = abs(tgt - cur) > T.BAND * max(abs(tgt), abs(cur))
    return tgt if (flip or big) else cur


def path(h: dict, variant: str, *, k: float = 1.0, phase_h: int = 0) -> pd.DataFrame:
    """Hourly equity path of one account following ``variant`` from START to END."""
    t, lp, sig, vol, vs, FH, R1 = h["t"], h["lp"], h["sig"], h["vol"], h["vol_short"], h["FH"], h["R1"]
    i0, i1 = np.searchsorted(t, START), np.searchsorted(t, END)
    n = len(COINS)
    w = np.zeros(n)
    eq = 1.0
    anchor, last_eval = np.full(n, np.nan), np.full(n, -10**15)
    z = None
    sig_d, vol_d, ref, stopped = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, bool)
    prev_s = np.full(n, np.nan)
    rows = []
    sd = 1 / np.sqrt(365)
    for i in range(i0, i1):
        ti = t[i]
        daily = (ti - phase_h * HR) % DAY == 0
        new = w.copy()
        for j in range(n):
            if variant in ("V0", "V1", "V4", "V5") and daily:
                sig_d[j], vol_d[j] = sig[i, j], vol[i, j]
                new[j] = band(target(sig_d[j], vol_d[j]), 0.0 if (variant == "V4" and stopped[j]) else w[j])
                ref[j], stopped[j] = lp[i, j], False
            elif variant == "V4" and w[j] != 0 and np.isfinite(ref[j]) and np.isfinite(vol_d[j]):
                if np.sign(w[j]) * (lp[i, j] - ref[j]) <= -STOP_K * vol_d[j] * sd:
                    new[j], stopped[j] = 0.0, True
            elif variant == "V5" and np.isfinite(vol_d[j]) and np.isfinite(vs[i, j]) and vs[i, j] > SHOCK_X * vol_d[j]:
                new[j] = band(target(sig_d[j], vs[i, j]), w[j])
            elif variant == "V2":
                moved = np.isfinite(anchor[j]) and abs(lp[i, j] - anchor[j]) >= CUSUM_K * vol[i, j] * sd
                stale = daily and ti - last_eval[j] >= DAY
                if not np.isfinite(anchor[j]) or moved or stale:
                    new[j] = band(target(sig[i, j], vol[i, j]), w[j])
                    anchor[j], last_eval[j] = lp[i, j], ti
            elif variant == "V3":
                if z is None:
                    z = np.full((n, len(T.LOOKBACKS)), np.nan)
                for q, L in enumerate(T.LOOKBACKS):
                    if i - L * 24 < 0 or not np.isfinite(vol[i, j]):
                        continue
                    x = lp[i, j] - lp[i - L * 24, j]
                    dlt = HYST_K * vol[i, j] * sd
                    if not np.isfinite(z[j, q]):
                        z[j, q] = np.sign(x) if x != 0 else 1.0
                    elif x > dlt:
                        z[j, q] = 1.0
                    elif x < -dlt:
                        z[j, q] = -1.0
                s = float(np.mean(z[j])) if np.isfinite(z[j]).all() else np.nan
                if daily:
                    vol_d[j] = vol[i, j]
                changed = np.isfinite(s) and s != prev_s[j]
                if daily or changed:
                    new[j] = band(target(s, vol_d[j]), w[j])
                prev_s[j] = s
        trade = np.abs(new - w).sum()
        cost = trade * COST * k
        fund = float((new * FH[i]).sum())
        gross = float((new * R1[i]).sum())
        net = gross - fund - cost
        eq_new = eq * (1 + net)
        rows.append((ti, eq, eq_new, gross, fund, cost, trade, np.abs(new).sum()))
        w = new * (1 + R1[i]) / (1 + net) if 1 + net > 0 else new * 0
        eq = max(eq_new, 0.0)
    return pd.DataFrame(rows, columns=["t", "eq0", "eq1", "gross", "funding", "cost", "turnover", "gross_exp"]).set_index("t")


def combine(paths: list[pd.DataFrame]) -> pd.DataFrame:
    """Equal-capital tranches in one cross-margin account."""
    eq0 = sum(p["eq0"] for p in paths) / len(paths)
    eq1 = sum(p["eq1"] for p in paths) / len(paths)
    out = pd.DataFrame({"eq0": eq0, "eq1": eq1})
    for c in ("funding", "cost", "turnover", "gross_exp"):
        out[c] = sum(p[c] * p["eq0"] for p in paths) / len(paths) / eq0
    return out


def run_variant(h: dict, v: str, k: float = 1.0) -> pd.DataFrame:
    if v == "V1":
        return combine([path(h, "V0", k=k, phase_h=ph) for ph in PHASES])
    return path(h, v, k=k)


def daily_returns(p: pd.DataFrame) -> pd.Series:
    day = (p.index.to_numpy() // DAY) * DAY
    e0 = p["eq0"].groupby(day).first()
    e1 = p["eq1"].groupby(day).last()
    return e1 / e0 - 1


def cagr(r: pd.Series) -> float:
    e = float((1 + r).prod())
    return e ** (365 / len(r)) - 1 if e > 0 else -1.0


def metrics(p: pd.DataFrame, r: pd.Series) -> dict:
    s = M.stats(r)
    day = (p.index.to_numpy() // DAY) * DAY
    worst = (p["eq1"].groupby(day).min() / p["eq0"].groupby(day).first() - 1)
    yrs = len(r) / 365
    return {"ann": s["ann"], "sharpe": s["sharpe"], "nw_t": s["nw_t"], "max_dd": s["max_dd"],
            "worst_week": s["worst_week"], "by_year": s["by_year"],
            "cagr_design": cagr(r[r.index < MID]), "cagr_check": cagr(r[r.index >= MID]),
            "half_edge_cagr": cagr(r - 0.5 * r.mean()),
            "turnover_per_year": float(p["turnover"].sum() / yrs), "ann_cost": float(p["cost"].sum() / yrs),
            "ann_funding": float(-p["funding"].sum() / yrs), "avg_gross": float(p["gross_exp"].mean()),
            "worst_intraday": float(worst.min()), "liquidations": int((worst <= -LIQ_LOSS).sum())}


def run() -> dict:
    from moneymachine.ml.exam import newey_west_t
    from moneymachine.ml.registry import Registry

    d = M.load()
    h = prepare(d)
    res, rets = {}, {}
    for v in ("V0", "V1", "V2", "V3", "V4", "V5"):
        p = run_variant(h, v)
        r = daily_returns(p)
        m = metrics(p, r)
        m["cagr_cost2x"] = cagr(daily_returns(run_variant(h, v, k=2.0)))
        res[v], rets[v] = m, r
    base = res["V0"]
    for v in ("V1", "V2", "V3", "V4", "V5"):
        m, diff = res[v], (rets[v] - rets["V0"]).dropna()
        m["diff_ann_mean"] = float(diff.mean() * 365)
        m["diff_nw_t"] = newey_west_t(diff.to_numpy())
        verdict = {"cagr_plus_2pp": m["ann"] >= base["ann"] + 0.02, "diff_t>=2": m["diff_nw_t"] >= 2.0,
                   "both_halves": m["cagr_design"] > base["cagr_design"] and m["cagr_check"] > base["cagr_check"],
                   "dd_within_5pp": m["max_dd"] <= base["max_dd"] + 0.05,
                   "cost2x": m["cagr_cost2x"] >= base["cagr_cost2x"], "no_liquidation": m["liquidations"] == 0}
        verdict["pass"] = all(verdict.values())
        m["verdict"] = verdict
        cfg = {"rule": "T1a_2x_hourly_engine", "variant": v, "lev": LEV, "vol_target": VT, "band": T.BAND,
               "lookbacks": T.LOOKBACKS, "cost": COST, "start": START, "end": END, "cusum_k": CUSUM_K,
               "hyst_k": HYST_K, "stop_k": STOP_K, "shock_x": SHOCK_X, "phases": PHASES}
        Registry().record(FAMILY, f"P5_{v}", cfg, m, rets[v])
    passed = [v for v in ("V1", "V2", "V3", "V4", "V5") if res[v]["verdict"]["pass"]]
    res["decision"] = max(passed, key=lambda v: res[v]["ann"]) if passed else "keep V0"
    out_dir = M.OUT.parent / "dynreb"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "result.json").write_text(json.dumps(res, indent=1, default=float, ensure_ascii=False))
    return res


def show(res: dict) -> None:
    for v, m in res.items():
        if v == "decision":
            continue
        print(f"{v}  CAGR {m['ann']:+6.1%}  Sharpe {m['sharpe']:.2f}  t {m['nw_t']:.2f}  DD {m['max_dd']:.1%}"
              f"  design {m['cagr_design']:+.1%}  check {m['cagr_check']:+.1%}  half-edge {m['half_edge_cagr']:+.1%}"
              f"  cost×2 {m['cagr_cost2x']:+.1%}  turn {m['turnover_per_year']:.0f}x  cost {m['ann_cost']:.1%}"
              f"  funding {m['ann_funding']:+.1%}  liq {m['liquidations']}  worst day {m['worst_intraday']:+.1%}")
        print(f"     by year { {y: f'{x:+.0%}' for y, x in m['by_year'].items()} }")
        if "verdict" in m:
            print(f"     diff {m['diff_ann_mean']:+.1%}/yr  t {m['diff_nw_t']:.2f}  verdict {m['verdict']}")
    print("decision:", res["decision"])


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        show(run())
    else:
        print(__doc__)
