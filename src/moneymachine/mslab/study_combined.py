"""The live Upbit follower alone vs the same follower with Bithumb / Binance notices added: replay on history.

The user's two conditions for real money (2026-12-19): the sources must not conflict when one follower trades them
all on one account, and the combination must earn more than Upbit alone.

Per (notice, coin) the research's cached OKX trade windows (study_other_listings, --dir) give rule F's result
(entry = first taker buy at or after anchor + D, trail 3 % from the high, 600 s at most, 10 bp fee) at the entry
time the live pipeline reaches:
  Upbit KRW       Upbit's stated second + 1.5 s  (the channel detects ~1.2 s after it, the push adds ~0.3 s)
  Bithumb KRW     the channel's detection + d    (coins not on Upbit KRW at the notice)
  Binance spot    releaseDate + 2.4 s (when the channel sees the article) + d
  Binance perp    releaseDate + 0.9 s + d
d = our delay after the channel's detection (push ~0.3 s; the live gates refuse > 0.6 s Bithumb, > 0.8 s Binance).

Replay in time order on one account, as the follower sizes (rules.size_event) with the live config: notional
min(3 E, 300 U) split over the notice's coins, isolated 10x; the trend program's margin 0.4 E (2x notional at 5x
cross, its full size) and the 5 U buffer come off the room first; an event's margin is freed after its hold; ≤ 6
entries per UTC day; daily stop 30 %; a coin held, or traded in the last 24 h, is not entered (rule "any": the
code as it is; rule "family": the 24 h block only within the same exchange). 1 % friction per unit notional on top
of the fee, as in the research.

  PYTHONPATH=... python -m moneymachine.mslab.study_combined --dir /opt/money-machine/mslab/study_other
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os

import numpy as np
import pandas as pd

from moneymachine.mslab import study_other_listings as S

DAY_MS = 86_400_000
FAMILY = {"up_list_krw": "upbit", "bt_list": "bithumb", "bn_list_spot": "binance_spot", "bn_list_perp": "binance_perp"}
ANCHOR_LAG = {"up_list_krw": 1.5, "bt_list": 0.0, "bn_list_spot": 2.4, "bn_list_perp": 0.9}
NEW = ("bt_list", "bn_list_spot", "bn_list_perp")
LABEL = {"up_list_krw": "Upbit", "bt_list": "Bithumb", "bn_list_spot": "Binance spot", "bn_list_perp": "Binance perp"}
E0, LEVER, EXPOSURE, MAX_NOTIONAL, BUFFER_U = 47.4, 10, 3.0, 300.0, 5.0


def at(W: pd.DataFrame, t: float, D: float) -> tuple[float, float]:
    keep, S.D_S = S.D_S, (D,)
    try:
        rec = S.measure_pair(W, t)
    finally:
        S.D_S = keep
    if rec is None or f"trail3_d{D}" not in rec:
        return np.nan, np.nan
    return rec[f"trail3_d{D}"] / 1e4, rec[f"held_d{D}"]


def pair_table(d: str, delays: tuple[float, ...]) -> pd.DataFrame:
    M = pd.read_parquet(os.path.join(d, "measured.parquet"))
    M = M[M.ok & M.kind.isin(list(FAMILY)) & ~M.on_upbit_krw & ~M.coin.isin(["BTC", "ETH"])]
    rows = []
    for r in M.itertuples(index=False):
        W = pd.read_parquet(os.path.join(d, "okx", f"{r.inst}_{int(r.t)}.parquet"))
        for dn in (delays if r.kind in NEW else (0.0,)):
            D = round(ANCHOR_LAG[r.kind] + dn, 3)
            ret, held = at(W, r.t, D)
            rows.append({"kind": r.kind, "fam": FAMILY[r.kind], "eid": r.eid, "coin": r.coin, "d": dn,
                         "t": r.t + D * 1000, "year": int(r.year), "r": ret, "held": held})
    return pd.DataFrame(rows).dropna(subset=["r"])


def notices(P: pd.DataFrame, d_new: float) -> list[dict]:
    out = []
    Q = P[(P.kind == "up_list_krw") | (P.d == d_new)]
    for (kind, eid), g in Q.groupby(["kind", "eid"]):
        out.append({"kind": kind, "fam": FAMILY[kind], "eid": eid, "t": float(g.t.min()), "year": int(g.year.iloc[0]),
                    "coins": dict(zip(g.coin, g.r)), "held": float(g.held.max())})
    return sorted(out, key=lambda e: e["t"])


def replay(evs: list[dict], kinds, rule: str = "any", trend: float = 0.4, cap: int = 6, stop: float = 0.30,
           t0: float = 0, t1: float = 1e18, absolute: bool = True) -> tuple[float, pd.DataFrame]:
    E, open_, traded, nday, dstart, rows = E0, [], {}, {}, {}, []
    for ev in evs:
        if ev["kind"] not in kinds or not t0 <= ev["t"] <= t1:
            continue
        t = ev["t"]
        open_ = [o for o in open_ if o[0] > t]
        held = {c for o in open_ for c in o[2]}
        day = int(t // DAY_MS)
        dstart.setdefault(day, E)
        why, coins, scale = None, {}, 0.0
        if nday.get(day, 0) >= cap:
            why = "6 a day"
        elif E < dstart[day] * (1 - stop):
            why = "daily stop"
        else:
            for c, r in ev["coins"].items():
                last = traded.get(c)
                if c in held:
                    continue
                if last and t - last[0] < DAY_MS and (rule == "any" or last[1] == ev["fam"]):
                    continue
                coins[c] = r
            if not coins:
                why = "coin held or traded in 24 h"
        if why is None:
            notional = min(EXPOSURE * E, MAX_NOTIONAL) if absolute else EXPOSURE * E
            need = notional / LEVER
            room = E * (1 - trend) - (BUFFER_U if absolute else 0.1 * E) - sum(o[1] for o in open_)
            scale = max(0.0, min(1.0, room / need)) if need > 0 else 0.0
            if scale <= 0:
                why = "no margin room"
        if why:
            rows.append({"t": t, "kind": ev["kind"], "eid": ev["eid"], "skip": why})
            continue
        r = float(np.mean(list(coins.values())))
        pnl = notional * scale * (r - S.FRICTION)
        E_new = max(E + pnl, 1e-9)
        rows.append({"t": t, "kind": ev["kind"], "eid": ev["eid"], "skip": None, "scale": scale, "r": r,
                     "pnl": pnl, "logg": float(np.log(E_new / E)), "E": E_new, "concurrent": len(open_)})
        E = E_new
        open_.append((t + ev["held"] * 1000, need * scale, set(coins)))
        for c in coins:
            traded[c] = (t, ev["fam"])
        nday[day] = nday.get(day, 0) + 1
    return E, pd.DataFrame(rows)


def per_source(evs: list[dict], t0: float, t1: float) -> list[dict]:
    yrs = (t1 - t0) / (365.25 * DAY_MS)
    out = []
    for k in FAMILY:
        x = [e for e in evs if e["kind"] == k and t0 <= e["t"] <= t1]
        if not x:
            continue
        r = np.array([np.mean(list(e["coins"].values())) for e in x])
        g = np.log(np.maximum(1 + EXPOSURE * (r - S.FRICTION), 1e-9))
        out.append({"source": LABEL[k], "notices": len(x), "per_year": round(len(x) / yrs, 1),
                    "mean_net_pct": round(100 * (r - S.FRICTION).mean(), 2),
                    "median_net_pct": round(100 * float(np.median(r - S.FRICTION)), 2),
                    "win_pct": round(100 * float((r - S.FRICTION > 0).mean())),
                    "elog3_x100": round(100 * g.mean(), 1), "se_x100": round(100 * g.std(ddof=1) / np.sqrt(len(g)), 1)
                    if len(g) > 1 else None, "worst_pct": round(100 * (r.min() - S.FRICTION), 1),
                    "log_per_year": round(len(x) / yrs * g.mean(), 2)})
    return out


def conflicts(evs: list[dict]) -> dict:
    """Pairs of notices of different exchanges: overlapping holds (any coins) and the same coin within 24 h."""
    over, same, perday = [], [], {}
    for i, a in enumerate(evs):
        perday[int(a["t"] // DAY_MS)] = perday.get(int(a["t"] // DAY_MS), 0) + 1
        for b in evs[i + 1:]:
            if b["t"] - a["t"] > DAY_MS:
                break
            if b["fam"] == a["fam"]:
                continue
            if b["t"] - a["t"] < a["held"] * 1000:
                over.append((a["kind"], b["kind"], round((b["t"] - a["t"]) / 1000), sorted(set(a["coins"]) & set(b["coins"]))))
            common = sorted(set(a["coins"]) & set(b["coins"]))
            if common:
                same.append({"first": LABEL[a["kind"]], "then": LABEL[b["kind"]], "coins": common,
                             "after_h": round((b["t"] - a["t"]) / 3.6e6, 2),
                             "date": dt.datetime.fromtimestamp(a["t"] / 1000, dt.timezone.utc).strftime("%Y-%m-%d"),
                             "first_net_pct": round(100 * (np.mean([a["coins"][c] for c in common]) - S.FRICTION), 1),
                             "then_net_pct": round(100 * (np.mean([b["coins"][c] for c in common]) - S.FRICTION), 1)})
    return {"overlapping_holds": over, "same_coin_24h": same, "max_per_day": max(perday.values()) if perday else 0,
            "days_over_6": sum(v > 6 for v in perday.values())}


def monte_carlo(evs: list[dict], t0: float, t1: float, rates_from: dict[str, tuple[float, float]], n: int = 20000,
                seed: int = 7) -> dict:
    """One year ahead: each source's notices ~ Poisson(its rate), each notice's log growth at 3x drawn from a
    bootstrap resample of that source's history (estimation error and luck together). Δ = the added sources' sum."""
    rng = np.random.default_rng(seed)
    samples, rates = {}, {}
    for k in FAMILY:
        a, b = rates_from.get(k, (t0, t1))
        x = [e for e in evs if e["kind"] == k and a <= e["t"] <= b]
        r = np.array([np.mean(list(e["coins"].values())) for e in x])
        samples[k] = np.log(np.maximum(1 + EXPOSURE * (r - S.FRICTION), 1e-9))
        rates[k] = len(x) / ((b - a) / (365.25 * DAY_MS))
    up, add = np.zeros(n), np.zeros(n)
    for i in range(n):
        for k, g in samples.items():
            res = rng.choice(g, size=len(g), replace=True)
            m = rng.poisson(rates[k])
            s = rng.choice(res, size=m, replace=True).sum() if m else 0.0
            if k == "up_list_krw":
                up[i] += s
            else:
                add[i] += s
    return {"rates": {LABEL[k]: round(v, 1) for k, v in rates.items()},
            "p_added_positive": round(float((add > 0).mean()), 4),
            "added_log_p5_p50_p95": [round(float(np.percentile(add, q)), 2) for q in (5, 50, 95)],
            "upbit_log_p5_p50_p95": [round(float(np.percentile(up, q)), 2) for q in (5, 50, 95)]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", default="combined.json")
    a = ap.parse_args()
    delays = (0.35, 0.5, 0.6, 0.8)
    P = pair_table(a.dir, delays)
    ts = lambda s: dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc).timestamp() * 1000   # noqa: E731
    windows = {"channel era 2026-06-19..2026-12-17 (all four sources)": (ts("2026-06-19"), ts("2026-12-18")),
               "2024-03-12..2026-12-17 (Upbit + Binance; Bithumb from 2026-06)": (ts("2024-03-12"), ts("2026-12-18"))}
    sets = {"Upbit only (live now)": ("up_list_krw",), "+ Bithumb": ("up_list_krw", "bt_list"),
            "+ Binance spot": ("up_list_krw", "bn_list_spot"), "+ Binance perp": ("up_list_krw", "bn_list_perp"),
            "all four": tuple(FAMILY)}
    res: dict = {"per_source": {}, "replay": [], "conflicts": None, "monte_carlo": {}}
    pd.set_option("display.width", 250)
    for dn in delays:
        evs = notices(P, dn)
        if dn == 0.5:
            for w, (t0, t1) in windows.items():
                res["per_source"][w] = per_source(evs, t0, t1)
                print(f"\n== per source, d = {dn} s, {w}")
                print(pd.DataFrame(res["per_source"][w]).to_string(index=False))
            res["conflicts"] = conflicts([e for e in evs if e["t"] >= ts("2024-03-12")])
        for w, (t0, t1) in windows.items():
            for name, kinds in sets.items():
                for rule in ("any", "family"):
                    if rule == "family" and name != "all four":
                        continue
                    for absolute in (True, False):
                        E, L = replay(evs, kinds, rule=rule, t0=t0, t1=t1, absolute=absolute)
                        took = L[L.skip.isna()] if len(L) else L
                        res["replay"].append({
                            "d_new": dn, "window": w, "set": name, "rule": rule, "caps": absolute,
                            "entries": int(len(took)), "skipped": L.skip.value_counts().to_dict() if len(L) else {},
                            "end_U": round(E, 1) if absolute else None,
                            "log_growth": round(float(np.log(E / E0)), 2),
                            "shrunk": int((took.scale < 1).sum()) if len(took) else 0,
                            "worst_entry_pct": round(100 * float(np.exp(took.logg.min()) - 1), 1) if len(took) else None})
        rates = {"bt_list": (ts("2026-06-19"), ts("2026-12-18"))}
        res["monte_carlo"][str(dn)] = monte_carlo(evs, ts("2025-01-01"), ts("2026-12-18"), rates)
    R = pd.DataFrame(res["replay"])
    print("\n== replay (E0 47.4 U; caps = 300 U notional / event as live; log_growth = ln(end / start))")
    print(R.to_string(index=False))
    print("\n== conflicts 2024-03..2026-12 at d = 0.5 s")
    c = res["conflicts"]
    print("overlapping holds (different exchanges):", c["overlapping_holds"])
    print("same coin within 24 h (different exchanges):")
    print(pd.DataFrame(c["same_coin_24h"]).to_string(index=False) if c["same_coin_24h"] else "none")
    print("max entries in one UTC day:", c["max_per_day"], " days over 6:", c["days_over_6"])
    print("\n== one year ahead (Monte Carlo, rates 2025-26; Bithumb from its 6 months)")
    for dn, m in res["monte_carlo"].items():
        print(dn, m)
    with open(os.path.join(a.dir, a.out), "w") as f:
        json.dump(res, f, ensure_ascii=False, default=str)


if __name__ == "__main__":
    main()
