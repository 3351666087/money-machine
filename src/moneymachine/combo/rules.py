"""The registered rules of the combination trial as pure functions (research/2026-12-15_组合前向试验登记.md).

Nothing here talks to the exchange. The trader hands in daily closes, the account's current trend weight and the
carry quantities, and stores what comes back. tests/test_combo.py replays these functions day by day against the
backtest (ml/multi.py: S1 trend_path, S7 s7_borrow_short, S2 s2_carry) and requires the same weights and returns.

§2 rules
- Trend leg, 70% of E: per coin w = S1's long side (trend.target_weights(n=2, long only) with the 25% band) plus S7's
  short side (target_weights(n=2, long/short) clipped at 0, with the 25% band). One direction per coin at a time,
  |target| <= 0.5. The leg's spot holding is 0.7 × E × w.
- Carry leg, 30%: per coin spot long N and perp short N, N = 0.3 × E / 1.5 / 2 = 0.1 × E, set on the first decision
  and on the first decision of each UTC month (the 1st, as in the backtest), quantities fixed in between.
- Net spot per coin = trend + carry spot; a negative net is borrowed by the account's auto-borrow.
- Idle USDT lending is bookkeeping: 0.7 × E × (1 − trend gross) × lender rate / 365 a day.
§4 shadow backtest: the backtest's return for the same decision and the same closes, next to the account's.
§6 safety: 35% drawdown, margin ratio 500% (alert) / 200% (flatten and stop), single order <= 25% of E.
"""
from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Decimal

import numpy as np
import pandas as pd

from moneymachine.ml import trend as T
from moneymachine.ml.portfolio import CostModel

DAY = T.DAY
COINS = ("BTC", "ETH")
SPOT = {c: f"{c}-USDT" for c in COINS}
PERP = {c: f"{c}-USDT-SWAP" for c in COINS}
INSTS = (*SPOT.values(), *PERP.values())
COIN_OF = {**{v: c for c, v in SPOT.items()}, **{v: c for c, v in PERP.items()}}

# §2 (fixed by the registration)
TREND_SHARE = 0.7
CARRY_SHARE = 0.3
CARRY_N = CARRY_SHARE / 1.5 / len(COINS)       # N per coin as a share of E: 0.1
N_TREND = 2                                     # target_weights(n=2)
MAX_W = 1 / N_TREND                             # |rule target| per coin
MAX_HELD = MAX_W / (1 - T.BAND)                 # a position kept inside the band can drift up to this
# §6 (fixed by the registration)
DD_STOP = 0.35
MARGIN_ALERT = 5.0                              # OKX mgnRatio 5 = 500%
MARGIN_STOP = 2.0                               # 200%
MAX_ORDER_FRAC = 0.25

# The backtest's cost assumptions (ml/multi.py; tests/test_combo.py checks these are the same numbers). Copied so
# that the live program does not import the research module and its data dependencies.
SPOT_TAKER, PERP_TAKER, HALF_SPREAD, SLIP = 0.0010, 0.0005, 0.0001, 0.0002
CARRY_COST = SPOT_TAKER + PERP_TAKER + 2 * (HALF_SPREAD + SLIP)
BORROW_DEFAULT = 0.02                           # S7: borrow rate used when OKX published none


def day_of(ms: int) -> int:
    return int(ms) - int(ms) % DAY


# ── trend leg ────────────────────────────────────────────────────────────
def trend_targets(perp_px: pd.DataFrame, t: int, current: dict[str, float]) -> dict:
    """Trend leg at decision time t, as weights of the leg (0.7 × E).

    ``perp_px``: perp daily closes indexed by close time, columns = coins (the same data as T1c and the backtest);
    ``current``: the leg's weight per coin now (negative = short). S1 and S7 are computed exactly as in
    ml/multi.py and banded separately, each against its own side of the current weight."""
    px = perp_px.loc[:t, list(COINS)]
    if t not in px.index or px.loc[t].isna().any():
        raise ValueError(f"no daily close for decision time {t}")
    uni = px.notna()
    long_t = T.target_weights(px, N_TREND, True, uni).loc[t]                     # S1 (trend_path, long only)
    short_t = T.target_weights(px, N_TREND, False, uni).clip(upper=0.0).loc[t]   # S7
    cur = pd.Series(current, dtype=float).reindex(px.columns).fillna(0.0)
    new_long = T.apply_band(long_t, cur.clip(lower=0.0))
    new_short = T.apply_band(short_t, cur.clip(upper=0.0))
    new = new_long + new_short
    sig = T.signal(px).loc[t]
    out = {"signal": {c: (float(sig[c]) if pd.notna(sig[c]) else None) for c in COINS},
           "target_long": {c: float(long_t[c]) for c in COINS}, "target_short": {c: float(short_t[c]) for c in COINS},
           "current": {c: float(cur[c]) for c in COINS},
           "new_long": {c: float(new_long[c]) for c in COINS}, "new_short": {c: float(new_short[c]) for c in COINS},
           "new": {c: float(new[c]) for c in COINS}, "gross": float(new.abs().sum())}
    bad = [c for c in COINS if abs(long_t[c]) > MAX_W + 1e-9 or abs(short_t[c]) > MAX_W + 1e-9
           or (long_t[c] != 0 and short_t[c] != 0) or (new_long[c] != 0 and new_short[c] != 0)
           or abs(new[c]) > MAX_HELD + 1e-6]
    if bad:
        raise RuntimeError(f"trend weights outside the rule's bounds for {bad}: {out}")
    return out


# ── carry leg ────────────────────────────────────────────────────────────
def carry_due(t: int, last_reset: int | None) -> bool:
    """Reset on the first decision, then on the first decision of each UTC month: the 1st whenever that day's
    decision runs, which is the backtest's rule (S2 resets on the first day and on every 1st)."""
    if last_reset is None:
        return True
    a, b = pd.Timestamp(int(t), unit="ms"), pd.Timestamp(int(last_reset), unit="ms")
    return (a.year, a.month) != (b.year, b.month)


def carry_size(E: float, spot: dict[str, float], perp: dict[str, float]) -> dict[str, dict[str, float]]:
    """N = 0.1 × E per coin: spot long N / spot price coins, perp short N / perp price coins (as S2)."""
    out = {}
    for c in COINS:
        N = CARRY_N * E
        out[c] = {"N": N, "qs": N / float(spot[c]), "qp": N / float(perp[c])}
    return out


def contracts(coins: float, ct: Decimal, lot: Decimal) -> Decimal:
    """Perp size in contracts for a quantity of coin: coins / ctVal, to the nearest lot."""
    if coins < 0:
        return -contracts(-coins, ct, lot)
    return (Decimal(repr(float(coins))) / ct / lot).to_integral_value(ROUND_HALF_EVEN) * lot


# ── shadow backtest (§4) ─────────────────────────────────────────────────
def half_spread(adv: float | None, k: float = 1.0) -> float:
    """S1's half-spread from 30-day median quote volume, as trend_path (CostModel defaults)."""
    cm = CostModel()
    if adv is None or not np.isfinite(adv):
        return cm.hs_max
    return float(np.clip(cm.hs_a * (1e8 / max(float(adv), 1.0)) ** cm.hs_b, cm.hs_min, cm.hs_max))


def shadow_day(dec: dict, mkt: dict, k: float = 1.0) -> dict:
    """The backtest's return over (t, t + 1 day] for the decision taken at t, as a share of E at t.

    ``dec``: E, current (trend weight before trading), new_long, new_short, carry (qs, qp, N per coin), carry_reset,
    qs_before (carry spot quantity before a reset). ``mkt`` per coin: perp0, perp1, spot0, spot1 (closes at t and
    t + 1), adv (S1 half-spread), fund (funding settled in (t, t + 1]), borrow (S7 annual rate, None = default);
    lend_usdt (USDT lender rate, annual) for the bookkeeping-only lending line.
    S1 = trend_path, S7 = s7_borrow_short, S2 = s2_carry in ml/multi.py, line for line."""
    E = float(dec["E"])
    cur = {c: float(dec["current"][c]) for c in COINS}
    s1_gross = s1_cost = s7_gross = s7_cost = s7_borrow = 0.0
    carry_pnl = carry_cost = 0.0
    for c in COINS:
        m = mkt[c]
        nl, ns = float(dec["new_long"][c]), float(dec["new_short"][c])
        r_perp = m["perp1"] / m["perp0"] - 1
        r_spot = m["spot1"] / m["spot0"] - 1
        s1_gross += nl * r_perp
        s1_cost += abs(nl - max(cur[c], 0.0)) * (SPOT_TAKER + half_spread(m.get("adv")) + T.SLIP) * k
        s7_gross += ns * r_spot
        s7_cost += abs(ns - min(cur[c], 0.0)) * (SPOT_TAKER + HALF_SPREAD + SLIP) * k
        b = m.get("borrow")
        s7_borrow += abs(ns) * (BORROW_DEFAULT if b is None or not np.isfinite(b) else float(b)) / 365
        qs, qp = float(dec["carry"]["qs"][c]), float(dec["carry"]["qp"][c])
        if dec.get("carry_reset"):
            carry_cost += CARRY_COST * k * abs(float(dec["carry"]["N"]) - float(dec["qs_before"][c]) * m["spot0"])
        fund = m.get("fund")
        fund = 0.0 if fund is None or not np.isfinite(fund) else float(fund)
        carry_pnl += qs * (m["spot1"] - m["spot0"]) - qp * (m["perp1"] - m["perp0"]) + qp * m["perp0"] * fund
    s1, s7 = s1_gross - s1_cost, s7_gross - s7_cost - s7_borrow
    gross_w = sum(abs(float(dec["new_long"][c]) + float(dec["new_short"][c])) for c in COINS)
    lend = mkt.get("lend_usdt")
    lend = 0.0 if lend is None or not np.isfinite(lend) else float(lend)
    out = {"s1": s1, "s1_gross": s1_gross, "s1_cost": s1_cost, "s7": s7, "s7_gross": s7_gross, "s7_cost": s7_cost,
           "s7_borrow": s7_borrow, "carry_pnl_usdt": carry_pnl, "carry_cost_usdt": carry_cost,
           "trend": TREND_SHARE * (s1 + s7), "carry": (carry_pnl - carry_cost) / E}
    out["ret"] = out["trend"] + out["carry"]
    out["ret_before_costs"] = TREND_SHARE * (s1_gross + s7_gross) + carry_pnl / E
    out["lending"] = TREND_SHARE * max(0.0, 1.0 - gross_w) * lend / 365      # bookkeeping only, not in "ret"
    out["lending_usdt"] = out["lending"] * E
    return out
