"""P6: longs held as spot, shorts as perps, for the 2x trend (registration research/2026-12-19_现货做多省资金费登记.md).

Family ``dev-v14-spot-long``: P6a spot longs within cash (no borrowing), P6b all longs spot with borrowed USDT,
against V0 = all perps (the live rule, identical to M.trend_path(scale=2, fee=PERP_TAKER, funding=True)).

    .venv/bin/python -m moneymachine.ml.spotlong run
"""
import json
import sys

import numpy as np
import pandas as pd

from moneymachine.ml import multi as M
from moneymachine.ml import perp3x as P3
from moneymachine.ml import trend as T

FAMILY = "dev-v14-spot-long"
START, END = P3.START, P3.END
MID = int(pd.Timestamp("2024-04-22", tz="UTC").value // 10**6)
COINS = list(M.COINS)
RESERVE = 0.5                      # USDT kept per unit of perp notional (spot coins are not USDT-perp margin)
BORROW_FLOOR, BORROW_MULT, BORROW_MISSING = 0.05, 2.0, 0.05
OUT = M.OUT.parent / "spotlong"


def _inputs(d: dict) -> dict:
    from moneymachine.ml.portfolio import CostModel

    px, spot = d["px"], d["spot"].reindex(d["px"].index)
    cm = CostModel()
    hs = np.clip(cm.hs_a * (1e8 / d["adv"].clip(lower=1.0)) ** cm.hs_b, cm.hs_min, cm.hs_max)
    rate = d["lend"]["USDT"]["rate"] if "USDT" in d["lend"] else None
    return {"px": px, "spot": spot, "tgt": T.target_weights(px, 2 / 2.0, False, px.notna()),
            "rp": (px.shift(-1) / px - 1).fillna(0.0), "rs": (spot.shift(-1) / spot - 1),
            "fund": d["fund"].reindex(index=px.index, columns=px.columns).fillna(0.0), "hs": hs,
            "hs_max": cm.hs_max, "rate": rate}


def borrow_apr(inp: dict, t: int) -> float:
    r = inp["rate"]
    v = float(r.get(t, np.nan)) if r is not None else np.nan
    return BORROW_MISSING if not np.isfinite(v) else max(BORROW_FLOOR, BORROW_MULT * v)


def run_path(d: dict, inp: dict, variant: str, k: float = 1.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily path. variant: V0 all perps, P6a spot longs within cash, P6b spot longs with borrowing."""
    days = M.window(d["days"], START, END)
    tgt, rp, rs, fund, hs = inp["tgt"], inp["rp"], inp["rs"], inp["fund"], inp["hs"]
    ws = pd.Series(0.0, index=COINS)              # spot weight (>= 0), share of equity
    wp = pd.Series(0.0, index=COINS)              # perp weight (signed)
    rows, wrows = [], []
    for t in days:
        cur = ws + wp
        new = T.apply_band(tgt.loc[t], cur)
        trading = [c for c in COINS if new[c] != cur[c]]
        ns, npp = ws.copy(), wp.copy()
        if variant == "V0":
            for c in trading:
                ns[c], npp[c] = 0.0, new[c]
        else:
            gross = float(new.abs().sum())
            room = max(0.0, 2.0 - gross - float(sum(ws[c] for c in COINS if c not in trading)))
            for c in trading:
                if new[c] > 0:
                    s = new[c] if variant == "P6b" else min(new[c], room)
                    room -= s if variant == "P6a" else 0.0
                    ns[c], npp[c] = s, new[c] - s
                else:
                    ns[c], npp[c] = 0.0, new[c]
        h = hs.loc[t].reindex(COINS).fillna(inp["hs_max"])
        ds, dp = (ns - ws).abs(), (npp - wp).abs()
        cost = float((ds * (M.SPOT_TAKER + h + T.SLIP)).sum() + (dp * (M.PERP_TAKER + h + T.SLIP)).sum()) * k
        perp_gross = float(npp.abs().sum())
        borrowed = max(0.0, float(ns.sum()) + RESERVE * perp_gross - 1.0) if variant == "P6b" else 0.0
        interest = borrowed * borrow_apr(inp, t) / 365 * k
        r_s = rs.loc[t].reindex(COINS)
        r_s = r_s.fillna(rp.loc[t].reindex(COINS))                # spot close missing: use the perp move
        gross_ret = float((ns * r_s).sum() + (npp * rp.loc[t]).sum())
        fpay = float(-(npp * fund.loc[t]).sum())
        net = gross_ret + fpay - cost - interest
        rows.append((int(t), net, gross_ret, fpay, cost, interest, borrowed, float(ns.sum()), perp_gross,
                     float((ns + npp).abs().sum())))
        wrows.append((ns + npp).rename(int(t)))
        if 1 + net > 0:
            ws, wp = ns * (1 + r_s) / (1 + net), npp * (1 + rp.loc[t]) / (1 + net)
        else:
            ws, wp = ns * 0, npp * 0
    daily = pd.DataFrame(rows, columns=["t", "net", "gross", "funding", "cost", "interest", "borrowed", "spot",
                                        "perp", "gross_exp"]).set_index("t")
    return daily, pd.DataFrame(wrows)


def metrics(d: dict, daily: pd.DataFrame, weights: pd.DataFrame) -> dict:
    r = daily["net"]
    s = M.stats(r)
    worst = P3.intraday_worst(weights, d["px"])
    yrs = len(r) / 365
    return {"ann": s["ann"], "sharpe": s["sharpe"], "nw_t": s["nw_t"], "max_dd": s["max_dd"],
            "worst_week": s["worst_week"], "by_year": s["by_year"],
            "cagr_first": P3.cagr(r[r.index < MID]), "cagr_second": P3.cagr(r[r.index >= MID]),
            "half_edge_cagr": P3.cagr(r - 0.5 * r.mean()),
            "ann_cost": float(daily["cost"].sum() / yrs), "ann_funding": float(daily["funding"].sum() / yrs),
            "ann_interest": float(daily["interest"].sum() / yrs), "avg_borrowed": float(daily["borrowed"].mean()),
            "share_days_borrowing": float((daily["borrowed"] > 0).mean()),
            "avg_spot": float(daily["spot"].mean()), "avg_perp": float(daily["perp"].mean()),
            "avg_gross": float(daily["gross_exp"].mean()),
            "worst_intraday": float(worst.min()), "liquidations": int((worst <= -P3.LIQ_LOSS).sum())}


def run() -> dict:
    from moneymachine.ml.exam import newey_west_t
    from moneymachine.ml.registry import Registry

    d = M.load()
    inp = _inputs(d)
    res, rets = {}, {}
    for v in ("V0", "P6a", "P6b"):
        daily, w = run_path(d, inp, v)
        m = metrics(d, daily, w)
        m["cagr_cost2x"] = P3.cagr(run_path(d, inp, v, k=2.0)[0]["net"])
        res[v], rets[v] = m, daily["net"]
    base = res["V0"]
    for v in ("P6a", "P6b"):
        m, diff = res[v], (rets[v] - rets["V0"]).dropna()
        m["diff_ann_mean"] = float(diff.mean() * 365)
        m["diff_nw_t"] = newey_west_t(diff.to_numpy())
        verdict = {"cagr_plus_2pp": m["ann"] >= base["ann"] + 0.02, "diff_t>=2": m["diff_nw_t"] >= 2.0,
                   "both_halves": m["cagr_first"] > base["cagr_first"] and m["cagr_second"] > base["cagr_second"],
                   "dd_within_5pp": m["max_dd"] <= base["max_dd"] + 0.05,
                   "cost2x": m["cagr_cost2x"] >= base["cagr_cost2x"], "no_liquidation": m["liquidations"] == 0}
        verdict["pass"] = all(verdict.values())
        m["verdict"] = verdict
        cfg = {"rule": "T1a_2x_spot_long", "variant": v, "lev": 2.0, "band": T.BAND, "lookbacks": T.LOOKBACKS,
               "vol_target": T.VOL_TARGET, "reserve": RESERVE, "borrow": [BORROW_FLOOR, BORROW_MULT, BORROW_MISSING],
               "spot_fee": M.SPOT_TAKER, "perp_fee": M.PERP_TAKER, "start": START, "end": END}
        Registry().record(FAMILY, f"P6_{v}", cfg, m, rets[v])
    passed = [v for v in ("P6a", "P6b") if res[v]["verdict"]["pass"]]
    if not passed:
        res["decision"] = "keep V0"
    elif len(passed) == 2 and abs(res["P6a"]["ann"] - res["P6b"]["ann"]) < 0.01:
        res["decision"] = "P6a"
    else:
        res["decision"] = max(passed, key=lambda v: res[v]["ann"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(json.dumps(res, indent=1, default=float, ensure_ascii=False))
    return res


def show(res: dict) -> None:
    for v, m in res.items():
        if v == "decision":
            continue
        print(f"{v:4s} CAGR {m['ann']:+6.1%}  Sharpe {m['sharpe']:.2f}  t {m['nw_t']:.2f}  DD {m['max_dd']:.1%}"
              f"  1st {m['cagr_first']:+.1%}  2nd {m['cagr_second']:+.1%}  half-edge {m['half_edge_cagr']:+.1%}"
              f"  cost×2 {m['cagr_cost2x']:+.1%}  cost {m['ann_cost']:.1%}  funding {m['ann_funding']:+.1%}"
              f"  interest {m['ann_interest']:.1%}  spot {m['avg_spot']:.2f} perp {m['avg_perp']:.2f}"
              f"  borrow days {m['share_days_borrowing']:.0%}  liq {m['liquidations']}  worst day {m['worst_intraday']:+.1%}")
        print(f"     by year { {y: f'{x:+.0%}' for y, x in m['by_year'].items()} }")
        if "verdict" in m:
            print(f"     diff {m['diff_ann_mean']:+.1%}/yr  t {m['diff_nw_t']:.2f}  verdict {m['verdict']}")
    print("decision:", res["decision"])


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        show(run())
    else:
        print(__doc__)
