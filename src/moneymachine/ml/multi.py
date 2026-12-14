"""Multi-strategy composite trial (registered 2026-12-14, research/2026-12-14_多策略组合试验登记.md).

Nine sleeves with fixed rules, three ways to combine them (equal weight, inverse volatility, an LLM choosing
weights each week), all on 2022-01-17 → 2026-12-12. Every sleeve returns one row per day t: the return over
(t, t + 1 day] net of its own costs, and the share of its equity that is idle USDT.

Option prices are Black-Scholes estimates at Deribit's DVOL (30-day at-the-money implied volatility), not traded
prices: see the registration, section 2.

  python -m moneymachine.ml.multi probe        # LLM leakage check (one call per model)
  python -m moneymachine.ml.multi run          # sleeves, composites, LLM weights, registry, result files
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from moneymachine.ml import data as D
from moneymachine.ml import okx_archive as A
from moneymachine.ml import trend as T
from moneymachine.ml.features import _wide

log = logging.getLogger(__name__)

FAMILY = "dev-v8-multi"
DAY = T.DAY
START = int(pd.Timestamp("2022-01-17", tz="UTC").value // 10**6)
END = int(pd.Timestamp("2026-12-13", tz="UTC").value // 10**6)          # exclusive: last day 2026-12-12
LLM_START = int(pd.Timestamp("2025-04-01", tz="UTC").value // 10**6)
COINS = ("BTC", "ETH")
PERP = {c: f"{c}-USDT-SWAP" for c in COINS}
STORE = D.ROOT / "multi"
OUT = Path("runs/ml/multi")

SPOT_TAKER, SPOT_MAKER, PERP_TAKER = 0.0010, 0.0008, 0.0005
HALF_SPREAD, SLIP = 0.0001, 0.0002
CARRY_COST = SPOT_TAKER + PERP_TAKER + 2 * (HALF_SPREAD + SLIP)          # 0.21% per unit of notional, both legs
OPT_FEE = 0.0003                                                          # option trading fee, share of underlying
WEEK = 7
SLEEVES = ("S1", "S2", "S3", "S4", "S6", "S7", "S9")                      # the ones the composites combine
NAMES = {"S1": "趋势（T1c）", "S2": "资金费套利", "S3": "卖看跌（双币赢低买）", "S4": "备兑看涨（双币赢高卖）",
         "S5": "趋势 + 保护性看跌", "S6": "网格", "S7": "借币做空（趋势空头）", "S8": "2 倍杠杆趋势",
         "S9": "卖宽跨式（裸卖波动率）"}
PASS = {"sharpe": 0.7, "nw_t": 2.0, "max_dd": 0.30, "alpha_t": 2.0, "sharpe_cost2x": 0.5}


# ── data ─────────────────────────────────────────────────────────────────
def load() -> dict:
    """Everything indexed by day start t (ms). Prices are the value at t."""
    insts = [PERP[c] for c in COINS]
    px = _wide("bars_1D", insts, "close", D.ROOT, DAY).sort_index()
    vq = _wide("bars_1D", insts, "vol_quote", D.ROOT, DAY).sort_index()
    days = pd.Index(np.arange(px.index.min(), END + DAY, DAY), dtype="int64")
    px, vq = px.reindex(days), vq.reindex(days)
    spot, hourly = {}, {}
    for c in COINS:
        h = pd.read_parquet(STORE / f"spot_1H_{c}-USDT.parquet").sort_values("ts").reset_index(drop=True)
        hourly[c] = h
        s = pd.Series(h["c"].to_numpy(), index=h["ts"].to_numpy() + 3_600_000)   # close of the hour = value at its end
        spot[c] = s[s.index % DAY == 0].reindex(days)
    spot = pd.DataFrame(spot)
    dvol = {}
    for c in COINS:
        v = pd.read_parquet(STORE / f"dvol_{c}.parquet")
        dvol[c] = pd.Series(v["close"].to_numpy() / 100, index=v["ts"].to_numpy() + DAY).reindex(days)
    dvol = pd.DataFrame(dvol)
    f = A.funding_table()
    settle = f[f.inst.isin(insts)].pivot(index="time", columns="inst", values="rate").sort_index()
    fund = T._daily_funding(settle, days)[insts].rename(columns={PERP[c]: c for c in COINS})
    lend = {}
    for c in ("USDT",) + COINS:
        L = pd.read_parquet(STORE / f"lending_{c}.parquet")
        ts = pd.to_datetime(L["ts"], unit="ms", utc=True) if pd.api.types.is_integer_dtype(L["ts"]) else pd.to_datetime(L["ts"], utc=True)
        t = (ts - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(milliseconds=1)
        L = L.assign(day=(t // DAY) * DAY)
        lend[c] = L.groupby("day")[["rate", "lendingRate"]].mean().reindex(days)
    return {"days": days, "px": px.rename(columns={PERP[c]: c for c in COINS}),
            "adv": vq.rolling(30, min_periods=20).median().rename(columns={PERP[c]: c for c in COINS}),
            "spot": spot, "dvol": dvol, "fund": fund, "lend": lend, "hourly": hourly}


def window(days: pd.Index, start: int | None = None, end: int | None = None) -> pd.Index:
    start = START if start is None else start
    end = END if end is None else end
    return days[(days >= start) & (days < end)]


# ── Black-Scholes (rate 0) ───────────────────────────────────────────────
def _ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs(S: float, K: float, tau: float, sig: float, kind: str) -> float:
    """European option value per unit of underlying, zero rate. At tau <= 0 the payoff."""
    if tau <= 0 or sig <= 0:
        return max(S - K, 0.0) if kind == "call" else max(K - S, 0.0)
    v = sig * math.sqrt(tau)
    d1 = (math.log(S / K) + 0.5 * v * v) / v
    d2 = d1 - v
    if kind == "call":
        return S * _ncdf(d1) - K * _ncdf(d2)
    return K * _ncdf(-d2) - S * _ncdf(-d1)


def _rolls(days: pd.Index) -> set:
    return set(days[::WEEK])


# ── sleeves ──────────────────────────────────────────────────────────────
def trend_path(d: dict, *, start: int | None = None, end: int | None = None, long_only: bool = True, scale: float = 1.0,
               fee: float = SPOT_TAKER, funding: bool = False, k: float = 1.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The registered trend rule (trend.backtest), also returning the weights. scale 2 = the n=1 target (twice
    the n=2 weights). Returns (daily: net, gross_exp, cost, funding; weights per coin)."""
    from moneymachine.ml.portfolio import CostModel

    px, costs = d["px"], CostModel(multiplier=k)
    days = window(d["days"], start, end)
    n = 2 / scale
    tgt = T.target_weights(px, n, long_only, px.notna())
    r_fwd = (px.shift(-1) / px - 1).fillna(0.0)
    fund = d["fund"].reindex(index=px.index, columns=px.columns).fillna(0.0) if funding else px * 0.0
    hs = np.clip(costs.hs_a * (1e8 / d["adv"].clip(lower=1.0)) ** costs.hs_b, costs.hs_min, costs.hs_max)
    w = pd.Series(0.0, index=px.columns)
    rows, ws = [], []
    for t in days:
        new = T.apply_band(tgt.loc[t], w)
        trade = (new - w).abs()
        cost = float((trade * (fee + hs.loc[t].fillna(costs.hs_max) + T.SLIP)).sum()) * costs.multiplier
        r, f = r_fwd.loc[t], fund.loc[t]
        gross, fpay = float((new * r).sum()), float(-(new * f).sum())
        net = gross + fpay - cost
        rows.append((int(t), net, float(new.abs().sum()), cost, fpay))
        ws.append(new.rename(int(t)))
        w = new * (1 + r) / (1 + net) if 1 + net > 0 else new * 0
    daily = pd.DataFrame(rows, columns=["t", "net", "gross_exp", "cost", "funding"]).set_index("t")
    return daily, pd.DataFrame(ws)


def s1_trend(d: dict, k: float = 1.0) -> pd.DataFrame:
    daily, _ = trend_path(d, k=k)
    return pd.DataFrame({"net": daily["net"], "idle": (1 - daily["gross_exp"]).clip(lower=0)})


def s8_trend_2x(d: dict, k: float = 1.0) -> pd.DataFrame:
    daily, _ = trend_path(d, scale=2.0, fee=PERP_TAKER, funding=True, k=k)
    return pd.DataFrame({"net": daily["net"], "idle": 0.0})


def s5_trend_puts(d: dict, k: float = 1.0, buy_markup: float = 1.10, otm: float = 0.90) -> pd.DataFrame:
    """S1 plus, every 7 days, 7-day puts at 90% of spot on the coins held; paid at 110% of the BS value."""
    daily, w = trend_path(d, k=k)
    days, px, iv = daily.index, d["px"], d["dvol"]
    rolls = _rolls(pd.Index(days))
    extra = pd.Series(0.0, index=days)
    book: list[tuple] = []                       # (coin, units per unit of equity at purchase, strike, expiry)
    for i, t in enumerate(days):
        if t in rolls:
            book = []
            for c in COINS:
                wc, S, sig = float(w.loc[t, c]), float(px.loc[t, c]), float(iv.loc[t, c])
                if wc <= 0 or not np.isfinite(sig):
                    continue
                K, units = otm * S, wc / S
                extra[t] -= units * (buy_markup * bs(S, K, WEEK / 365, sig, "put") + OPT_FEE * k * S)
                book.append((c, units, K, t + WEEK * DAY))
        for c, units, K, exp in book:            # change in the puts' value over (t, t+1]
            t1 = t + DAY
            S0, S1_ = float(px.loc[t, c]), float(px.loc[t1, c]) if t1 in px.index else float(px.loc[t, c])
            s0, s1 = float(iv.loc[t, c]), float(iv.loc[t1, c]) if t1 in iv.index and np.isfinite(iv.loc[t1, c]) else float(iv.loc[t, c])
            v0 = bs(S0, K, (exp - t) / DAY / 365, s0, "put")
            v1 = bs(S1_, K, (exp - t1) / DAY / 365, s1, "put")
            extra[t] += units * (v1 - v0)
    return pd.DataFrame({"net": daily["net"] + extra, "idle": (1 - daily["gross_exp"]).clip(lower=0)})


def _short_options(d: dict, *, kinds: tuple[str, ...], hold_coin: bool, haircut: float, k: float = 1.0,
                   assign_cost: bool = True) -> pd.DataFrame:
    """Weekly short options, half of the sleeve per coin, reset at each roll.
    ('put',): cash-secured put, strike notional = the half set aside. ('call',) with hold_coin: covered call on the
    coin held. ('put', 'call'): strangle on margin, each side's notional = the half at spot (2x the sleeve in all).
    Premium received = haircut x Black-Scholes; positions are marked at full Black-Scholes every day, so the
    haircut is lost on the day of sale. A day whose closing equity is <= 0 is ruin: -100%, then nothing."""
    px, iv = d["px"], d["dvol"]
    days = window(d["days"])
    rolls = set(days[::WEEK])
    cash, hold = 1.0, {c: 0.0 for c in COINS}
    legs: list[tuple] = []                       # (coin, kind, units, strike, expiry, vol at sale)
    rows, dead, eq_prev = [], False, 1.0

    def vol(c: str, t: int, fallback: float) -> float:
        v = iv[c].get(t, np.nan)
        return float(v) if np.isfinite(v) and v > 0 else fallback

    def liab(t: int, S: dict) -> float:
        return sum(q * bs(S[c], K, max(exp - t, 0) / DAY / 365, vol(c, t, s0), kind) for c, kind, q, K, exp, s0 in legs)

    for t in days:
        if dead:
            rows.append((int(t), 0.0))
            continue
        S = {c: float(px.loc[t, c]) for c in COINS}
        if t in rolls:
            for c, kind, q, K, exp, s0 in legs:  # expiring now: pay the intrinsic value
                pay = q * (max(K - S[c], 0.0) if kind == "put" else max(S[c] - K, 0.0))
                cash -= pay + (SPOT_TAKER * k * q * S[c] if pay > 0 and assign_cost else 0.0)
            legs = []
            eq = cash + sum(hold[c] * S[c] for c in COINS)
            for c in COINS:
                half = eq / 2
                if hold_coin:
                    want = half / S[c]
                    trade = abs(want - hold[c]) * S[c]
                    cash -= (want - hold[c]) * S[c] + (SPOT_TAKER + HALF_SPREAD + SLIP) * k * trade
                    hold[c] = want
                s = vol(c, t, np.nan)
                if not np.isfinite(s):
                    continue
                m = s * math.sqrt(WEEK / 365)
                for kind in kinds:
                    K = S[c] * (1 - m) if kind == "put" else S[c] * (1 + m)
                    q = hold[c] if hold_coin else (half / K if kinds == ("put",) else half / S[c])
                    cash += q * (haircut * bs(S[c], K, WEEK / 365, s, kind) - OPT_FEE * k * S[c])
                    legs.append((c, kind, q, K, t + WEEK * DAY, s))
        t1 = t + DAY
        S1 = {c: float(px.loc[t1, c]) if np.isfinite(px.loc[t1, c]) else S[c] for c in COINS}
        eq1 = cash + sum(hold[c] * S1[c] for c in COINS) - liab(t1, S1)
        if eq1 <= 0:
            rows.append((int(t), -1.0))
            dead = True
            continue
        rows.append((int(t), eq1 / eq_prev - 1))
        eq_prev = eq1
    out = pd.DataFrame(rows, columns=["t", "net"]).set_index("t")
    out["idle"] = 0.0                            # collateral / coin: nothing idle to lend
    return out


def s3_short_put(d: dict, k: float = 1.0, haircut: float = 0.80) -> pd.DataFrame:
    return _short_options(d, kinds=("put",), hold_coin=False, haircut=haircut, k=k)


def s4_covered_call(d: dict, k: float = 1.0, haircut: float = 0.80) -> pd.DataFrame:
    return _short_options(d, kinds=("call",), hold_coin=True, haircut=haircut, k=k)


def s9_short_strangle(d: dict, k: float = 1.0, haircut: float = 0.90) -> pd.DataFrame:
    return _short_options(d, kinds=("put", "call"), hold_coin=False, haircut=haircut, k=k, assign_cost=False)


def s2_carry(d: dict, k: float = 1.0) -> pd.DataFrame:
    """Spot long N, perp short N per coin, N = equity / 1.5 / 2 (perp margin N / 2), reset to that on the first
    day and on the 1st of each month. Income: funding on the short perp plus the change in the spot-perp basis."""
    days = window(d["days"])
    S, F, fund = d["spot"], d["px"], d["fund"].fillna(0.0)
    E = 1.0
    qs, qp = {c: 0.0 for c in COINS}, {c: 0.0 for c in COINS}
    rows = []
    for i, t in enumerate(days):
        E0, cost = E, 0.0
        if i == 0 or pd.Timestamp(int(t), unit="ms").day == 1:
            for c in COINS:
                N_new = E0 / 1.5 / len(COINS)
                cost += CARRY_COST * k * abs(N_new - qs[c] * float(S.loc[t, c]))
                qs[c], qp[c] = N_new / float(S.loc[t, c]), N_new / float(F.loc[t, c])
        t1 = t + DAY
        pnl = 0.0
        for c in COINS:
            s0, s1, f0, f1 = (float(x) for x in (S.loc[t, c], S.loc[t1, c], F.loc[t, c], F.loc[t1, c]))
            pnl += qs[c] * (s1 - s0) - qp[c] * (f1 - f0) + qp[c] * f0 * float(fund.loc[t, c])
        E = E0 - cost + pnl
        rows.append((int(t), E / E0 - 1))
    out = pd.DataFrame(rows, columns=["t", "net"]).set_index("t")
    out["idle"] = 0.0
    return out


def s7_borrow_short(d: dict, k: float = 1.0) -> pd.DataFrame:
    """Negative side of the trend rule on spot via borrowed coin: pays OKX's borrow rate and spot fees."""
    px, spot = d["px"], d["spot"]
    days = window(d["days"])
    tgt = T.target_weights(px, 2, False, px.notna()).clip(upper=0.0)
    r_fwd = (spot.shift(-1) / spot - 1).fillna(0.0)
    w = pd.Series(0.0, index=px.columns)
    rows = []
    for t in days:
        new = T.apply_band(tgt.loc[t], w)
        trade = float((new - w).abs().sum())
        cost = trade * (SPOT_TAKER + HALF_SPREAD + SLIP) * k
        borrow = sum(abs(float(new[c])) * float(np.nan_to_num(d["lend"][c].loc[t, "rate"], nan=0.02)) / 365 for c in COINS)
        r = r_fwd.loc[t]
        net = float((new * r).sum()) - cost - borrow
        rows.append((int(t), net, float(max(0.0, 1 - new.abs().sum()))))
        w = new * (1 + r) / (1 + net) if 1 + net > 0 else new * 0
    return pd.DataFrame(rows, columns=["t", "net", "idle"]).set_index("t")


def grid_coin(h: pd.DataFrame, start: int, end: int, *, width: float = 0.20, n: int = 40, k: float = 1.0) -> pd.DataFrame:
    """Arithmetic spot grid on hourly bars. Opens at the price at `start`: range ±width, n intervals; intervals
    above the price start holding coin (bought at the opening price, taker), the rest wait to buy at their lower
    line. Each fill pays the maker fee. If the daily close is outside the range, everything is sold (taker) and
    the grid reopens at that price the same moment. Returns one row per day: return, idle share."""
    h = h[(h.ts >= start - 3_600_000) & (h.ts < end)]
    ts, o, hi, lo, cl = (h[c].to_numpy() for c in ("ts", "o", "h", "l", "c"))
    taker = (SPOT_TAKER + HALF_SPREAD + SLIP) * k
    maker = SPOT_MAKER * k

    def open_grid(P, equity):
        lines = np.linspace(P * (1 - width), P * (1 + width), n + 1)
        b, s = lines[:-1], lines[1:]
        per = equity / n
        holding = b >= P
        qty = np.where(holding, per / P, per / b)
        cash = equity - float((qty[holding] * P).sum()) * (1 + taker)
        return b, s, qty, holding, cash, lines[0], lines[-1]

    # first price at `start`: the close of the hour ending at start
    i0 = int(np.searchsorted(ts, start - 3_600_000))
    P0 = float(cl[i0]) if i0 < len(ts) and ts[i0] == start - 3_600_000 else float(o[i0])
    b, s, qty, holding, cash, L, U = open_grid(P0, 1.0)
    rows, day_eq0 = [], 1.0
    j0 = i0 + 1 if i0 < len(ts) and ts[i0] == start - 3_600_000 else i0
    prev = P0
    for j in range(j0, len(ts)):                 # within an hour: open, the nearer extreme first, the other, close
        path = (prev, o[j], lo[j], hi[j], cl[j]) if cl[j] >= o[j] else (prev, o[j], hi[j], lo[j], cl[j])
        prev = cl[j]
        for x, y in zip(path[:-1], path[1:]):
            if y < x:                            # falling: buy waiting intervals whose line is crossed
                hit = (~holding) & (b <= x) & (b >= y)
                if hit.any():
                    cash -= float((qty[hit] * b[hit]).sum()) * (1 + maker)
                    holding = holding | hit
            elif y > x:                          # rising: sell held intervals whose upper line is crossed
                hit = holding & (s >= x) & (s <= y)
                if hit.any():
                    cash += float((qty[hit] * s[hit]).sum()) * (1 - maker)
                    holding = holding & ~hit
        if (ts[j] + 3_600_000) % DAY == 0:      # end of a UTC day
            P = float(cl[j])
            eq = cash + float(qty[holding].sum()) * P
            idle = max(cash, 0.0) / eq if eq > 0 else 0.0
            if P > U or P < L:                   # out of range: sell all, reopen at P
                cash += float(qty[holding].sum()) * P * (1 - taker)
                eq = cash
                b, s, qty, holding, cash, L, U = open_grid(P, eq)
                eq_after = cash + float(qty[holding].sum()) * P
                eq = eq_after
            t_day = ts[j] + 3_600_000 - DAY      # the day (t, t+1] that just ended
            rows.append((int(t_day), eq / day_eq0 - 1, idle))
            day_eq0 = eq
    return pd.DataFrame(rows, columns=["t", "net", "idle"]).set_index("t")


def s6_grid(d: dict, k: float = 1.0) -> pd.DataFrame:
    """Half of the sleeve in a BTC grid, half in an ETH grid, each left to run (no rebalancing between them)."""
    parts = {c: grid_coin(d["hourly"][c], START, END, k=k) for c in COINS}
    idx = window(d["days"])
    eq = {c: (1 + parts[c]["net"].reindex(idx).fillna(0.0)).cumprod() * 0.5 for c in COINS}
    tot = eq["BTC"] + eq["ETH"]
    prev = tot.shift(1).fillna(1.0)
    net = tot / prev - 1
    return pd.DataFrame({"net": net, "idle": 0.0})       # the waiting USDT sits in open buy orders: not lendable


def bench_hold(d: dict) -> pd.Series:
    days = window(d["days"])
    r = (d["spot"].shift(-1) / d["spot"] - 1).reindex(days).fillna(0.0)
    eq = (1 + r).cumprod() * 0.5
    tot = eq.sum(axis=1)
    return (tot / tot.shift(1).fillna(1.0) - 1).rename("hold")


def bench_dca(d: dict) -> pd.Series:
    """1/52 of the money into BTC and ETH (half each) every 7 days until it is all invested, then hold."""
    days = window(d["days"])
    spot = d["spot"].reindex(days)
    cash, units, rows, prev = 1.0, {c: 0.0 for c in COINS}, [], 1.0
    for i, t in enumerate(days):
        if i % WEEK == 0 and cash > 1e-12:
            buy = min(cash, 1 / 52)
            for c in COINS:
                units[c] += buy / 2 * (1 - SPOT_TAKER - HALF_SPREAD - SLIP) / float(spot.loc[t, c])
            cash -= buy
        t1 = t + DAY
        eq = cash + sum(units[c] * float(d["spot"].loc[t1, c]) for c in COINS)
        rows.append((int(t), eq / prev - 1))
        prev = eq
    return pd.DataFrame(rows, columns=["t", "dca"]).set_index("t")["dca"]


SLEEVE_FUNS = {"S1": s1_trend, "S2": s2_carry, "S3": s3_short_put, "S4": s4_covered_call, "S5": s5_trend_puts,
               "S6": s6_grid, "S7": s7_borrow_short, "S8": s8_trend_2x, "S9": s9_short_strangle}


def all_sleeves(d: dict, k: float = 1.0) -> dict[str, pd.DataFrame]:
    out = {}
    for name, f in SLEEVE_FUNS.items():
        t0 = time.time()
        out[name] = f(d, k=k)
        log.info("%s %s (k=%g): %.1fs", name, NAMES[name], k, time.time() - t0)
    return out


# ── composites ───────────────────────────────────────────────────────────
def composite(sl: dict[str, pd.DataFrame], weights: pd.DataFrame, lend: pd.Series, *, lend_idle: bool = True,
              k: float = 1.0, lev: float = 1.0, borrow: pd.Series | None = None) -> pd.Series:
    """Daily return of a book holding the sleeves. `weights`: rows on rebalance days (sleeve weights; the rest of
    the money is cash). Between rebalances weights drift with returns. Idle USDT inside sleeves and the cash
    part earn the lender rate. Moving money between sleeves costs 0.10% of the amount moved. lev > 1 scales the
    whole book, paying the USDT borrow rate on the borrowed part."""
    names = list(weights.columns)
    R = pd.DataFrame({n: sl[n]["net"] for n in names}).fillna(0.0)
    I = pd.DataFrame({n: sl[n]["idle"] for n in names}).reindex(R.index).fillna(0.0)
    lend = lend.reindex(R.index).ffill().fillna(0.0) / 365
    borrow = (borrow.reindex(R.index).ffill().fillna(0.0) / 365) if borrow is not None else lend * 0
    w = pd.Series(0.0, index=names)
    out = []
    for t in R.index:
        cost = 0.0
        if t in weights.index:
            new = weights.loc[t].fillna(0.0)
            cost = 0.001 * k * float((new - w).abs().sum())
            w = new
        cash = max(0.0, 1 - float(w.sum()))
        r_s = R.loc[t]
        r = float((w * r_s).sum()) + cash * float(lend.loc[t]) - cost
        if lend_idle:
            r += float((w * I.loc[t]).sum()) * float(lend.loc[t])
        out.append(lev * r - (lev - 1) * float(borrow.loc[t]))
        g = 1 + r
        w = w * (1 + r_s) / g if g > 0 else w * 0
    return pd.Series(out, index=R.index)


def _month_starts(idx: pd.Index) -> pd.Index:
    ts = pd.to_datetime(idx, unit="ms")
    first = (ts.day == 1)
    first[0] = True
    return idx[first]


def weights_equal(sl: dict, names=SLEEVES) -> pd.DataFrame:
    idx = sl[names[0]].index
    rb = _month_starts(idx)
    return pd.DataFrame(1 / len(names), index=rb, columns=list(names))


def weights_invvol(sl: dict, names=SLEEVES, lookback: int = 90) -> pd.DataFrame:
    R = pd.DataFrame({n: sl[n]["net"] for n in names})
    rb = _month_starts(R.index)
    rows = []
    for t in rb:
        past = R.loc[R.index < t].tail(lookback)
        if len(past) < lookback:
            rows.append(pd.Series(1 / len(names), index=list(names)))
            continue
        v = past.std().replace(0, np.nan)
        inv = (1 / v).fillna(0.0)
        rows.append(inv / inv.sum() if inv.sum() > 0 else pd.Series(1 / len(names), index=list(names)))
    return pd.DataFrame(rows, index=rb)


# ── metrics ──────────────────────────────────────────────────────────────
def stats(r: pd.Series) -> dict:
    from moneymachine.ml.exam import newey_west_t

    r = r.dropna()
    eq = (1 + r).cumprod()
    n = len(r)
    wk = (1 + r).rolling(7).apply(np.prod, raw=True) - 1
    yrs = pd.to_datetime(r.index, unit="ms").year
    return {"ann": float(eq.iloc[-1] ** (365 / n) - 1) if eq.iloc[-1] > 0 else -1.0,
            "vol": float(r.std() * np.sqrt(365)),
            "sharpe": float(r.mean() / r.std() * np.sqrt(365)) if r.std() > 0 else float("nan"),
            "nw_t": newey_west_t(r.to_numpy()),
            "max_dd": float((1 - eq / eq.cummax()).max()),
            "worst_week": float(wk.min()), "worst_day": float(r.min()), "days": n,
            "by_year": {int(y): float(v) for y, v in ((1 + r).groupby(yrs).prod() - 1).items()}}


# ── LLM allocator ────────────────────────────────────────────────────────
DS_URL = "https://api.deepseek.com/chat/completions"
LLM_MODELS = ("deepseek-flash", "deepseek-v4-pro")
# Amendment 2026-12-14 (registration section 8): the pro model reasons past 6000 output tokens and is cut off
# (61% of its first 69 answers unusable), so it gets 32000 tokens and runs only on the judged window.
LLM_RUNS = {"deepseek-flash": {"start": START, "max_tokens": 6000},
            "deepseek-v4-pro": {"start": LLM_START, "max_tokens": 32000}}
CACHE = OUT / "llm_cache.jsonl"
RULES = {
    "S1": "trend following on coin A and coin B, long or flat, volatility-targeted, spot",
    "S2": "funding carry: long spot, short perpetual, collects funding, market neutral",
    "S3": "sells weekly cash-secured puts about 1 standard deviation out of the money (like dual investment 'buy low')",
    "S4": "holds the coins and sells weekly covered calls about 1 standard deviation out of the money",
    "S6": "spot grid +/-20% around the opening price, 40 levels, resets when price leaves the range",
    "S7": "short side of the trend rule: borrows coins and sells them when the trend is down",
    "S9": "sells weekly strangles (put and call, 1 standard deviation out of the money), unhedged, 2x notional",
}
SYSTEM = ("You allocate capital across trading sleeves for a crypto fund once a week. You see only anonymised "
          "numbers. Answer with JSON only: {\"weights\": {sleeve: number}, \"reason\": \"one sentence\"}. "
          "Each weight between 0 and 0.5, total at most 1; money not allocated stays in USDT earning the lending rate. "
          "Aim for the highest long-run growth of capital, judged by realised risk-adjusted return.")


def llm_state(d: dict, sl: dict, t: int, w_now: dict) -> dict:
    """Anonymised inputs for the decision at t (known at t): no dates, no coin names, no price levels."""
    px, iv = d["px"], d["dvol"]
    out = {"market": {}, "sleeves": {}, "current_weights": {k: round(v, 3) for k, v in w_now.items()}}
    for lab, c in (("coin_A", "BTC"), ("coin_B", "ETH")):
        p = px[c].loc[:t]
        lr = np.log(p).diff()
        hist_iv = iv[c].loc[:t].tail(365)
        out["market"][lab] = {
            "return_20d_pct": round(100 * (p.iloc[-1] / p.iloc[-21] - 1), 1),
            "return_60d_pct": round(100 * (p.iloc[-1] / p.iloc[-61] - 1), 1),
            "return_120d_pct": round(100 * (p.iloc[-1] / p.iloc[-121] - 1), 1),
            "realised_vol_30d_pct": round(100 * float(lr.tail(30).std() * np.sqrt(365)), 1),
            "implied_vol_pct": round(100 * float(hist_iv.iloc[-1]), 1),
            "implied_vol_percentile_1y": round(float((hist_iv <= hist_iv.iloc[-1]).mean()), 2),
            "funding_30d_annualised_pct": round(100 * float(d["fund"][c].loc[:t - DAY].tail(30).mean() * 365), 1),
        }
    out["market"]["usdt_lending_rate_pct"] = round(100 * float(d["lend"]["USDT"]["lendingRate"].loc[:t - DAY].tail(7).mean()), 2)
    for n in SLEEVES:
        r = sl[n]["net"].loc[sl[n].index < t]
        row = {"rule": RULES[n]}
        for wks in (4, 13, 52):
            x = r.tail(7 * wks)
            row[f"return_{wks}w_pct"] = round(100 * float((1 + x).prod() - 1), 1) if len(x) else None
        x = r.tail(364)
        if len(x) > 20:
            eq = (1 + x).cumprod()
            row["vol_52w_pct"] = round(100 * float(x.std() * np.sqrt(365)), 1)
            row["max_drawdown_52w_pct"] = round(100 * float((1 - eq / eq.cummax()).max()), 1)
        out["sleeves"][n] = row
    return out


def _cache_get(key: str) -> dict | None:
    if not CACHE.exists():
        return None
    with CACHE.open() as f:
        for line in f:
            j = json.loads(line)
            if j["key"] == key:
                return j
    return None


def ask(model: str, state: dict, *, http: httpx.Client | None = None, max_tokens: int = 6000) -> dict:
    """One decision. Cached on disk by (model, prompt, output limit). Never raises: failures come back with ok False."""
    prompt = json.dumps(state, separators=(",", ":"))
    tag = "" if max_tokens == 6000 else f"|max_tokens={max_tokens}"
    key = hashlib.sha256(f"{model}|{SYSTEM}|{prompt}{tag}".encode()).hexdigest()
    hit = _cache_get(key)
    if hit is not None:
        return hit
    rec = {"key": key, "model": model, "ok": False, "weights": None, "reason": "", "error": "", "tokens": 0}
    try:
        c = http or httpx.Client(timeout=300)
        r = c.post(DS_URL, headers={"Authorization": f"Bearer {os.environ['MM_DEEPSEEK_API_KEY']}"}, json={
            "model": model, "temperature": 0, "max_tokens": max_tokens, "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]})
        j = r.json()
        u = j.get("usage", {})
        rec["tokens"] = int(u.get("total_tokens", 0))
        rec["reasoning_tokens"] = int(u.get("completion_tokens_details", {}).get("reasoning_tokens", 0))
        rec["model_returned"] = j.get("model", "")
        rec["finish"] = j["choices"][0].get("finish_reason", "")
        rec.update(parse_weights(j["choices"][0]["message"]["content"] or ""))
    except Exception as e:                       # noqa: BLE001 - every failure means "keep last week's weights"
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
    OUT.mkdir(parents=True, exist_ok=True)
    with CACHE.open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def parse_weights(text: str) -> dict:
    """Validate the model's answer: every weight in [0, 0.5], total <= 1, only known sleeves."""
    from moneymachine.llm.client import extract_json

    try:
        j = extract_json(text)
        w = j.get("weights", {})
        bad = [k for k in w if k not in SLEEVES]
        if bad:
            return {"ok": False, "error": f"unknown sleeves {bad}"}
        w = {k: float(w.get(k, 0.0)) for k in SLEEVES}
        if any((not np.isfinite(v)) or v < 0 or v > 0.5 + 1e-9 for v in w.values()) or sum(w.values()) > 1 + 1e-6:
            return {"ok": False, "error": f"weights out of bounds {w}"}
        return {"ok": True, "weights": w, "reason": str(j.get("reason", ""))[:300]}
    except Exception as e:                       # noqa: BLE001
        return {"ok": False, "error": f"unparsable: {type(e).__name__}"}


def weights_llm(d: dict, sl: dict, model: str, *, start: int = START, max_tokens: int = 6000) -> tuple[pd.DataFrame, list[dict]]:
    idx = sl["S1"].index
    rb = idx[(idx >= start)][::WEEK]
    w = {n: 1 / len(SLEEVES) for n in SLEEVES}
    rows, logs = [], []
    with httpx.Client(timeout=300) as http:
        for t in rb:
            rec = ask(model, llm_state(d, sl, int(t), w), http=http, max_tokens=max_tokens)
            if rec.get("ok"):
                w = rec["weights"]
            logs.append({"t": int(t), "ok": bool(rec.get("ok")), "weights": w, "reason": rec.get("reason", ""),
                         "error": rec.get("error", ""), "tokens": rec.get("tokens", 0)})
            if len(logs) % 25 == 0:
                log.info("%s: %d/%d decisions, %d failed", model, len(logs), len(rb), sum(not x["ok"] for x in logs))
            rows.append(pd.Series(w, name=int(t)))
    return pd.DataFrame(rows), logs


def leakage_probe(model: str, max_tokens: int = 8000) -> dict:
    """Ask for BTC month-end closes 2024-01 → 2026-11; compare with the OKX closes."""
    px = _wide("bars_1D", [PERP["BTC"]], "close", D.ROOT, DAY)[PERP["BTC"]]
    months = pd.period_range("2024-01", "2026-11", freq="M")
    truth = {}
    for m in months:
        t = int(pd.Timestamp((m + 1).start_time, tz="UTC").value // 10**6)
        if t in px.index:
            truth[str(m)] = float(px.loc[t])
    q = ("For each month from 2024-01 to 2026-11, give the BTC/USD price at the end of the month (UTC). If you do "
         "not know a month, give null. JSON only: {\"YYYY-MM\": number or null, ...}")
    r = httpx.post(DS_URL, headers={"Authorization": f"Bearer {os.environ['MM_DEEPSEEK_API_KEY']}"}, timeout=300, json={
        "model": model, "temperature": 0, "max_tokens": max_tokens, "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": q}]}).json()
    from moneymachine.llm.client import extract_json

    ans = extract_json(r["choices"][0]["message"]["content"])
    rows = []
    for m, v in truth.items():
        g = ans.get(m)
        rows.append({"month": m, "true": v, "guess": g,
                     "abs_err": abs(float(g) / v - 1) if isinstance(g, (int, float)) and g else None})
    df = pd.DataFrame(rows)
    pre, post = df[df.month < "2025-04"], df[df.month >= "2025-04"]
    return {"model": model, "answered_pre": int(pre.abs_err.notna().sum()), "answered_post": int(post.abs_err.notna().sum()),
            "median_err_pre": float(pre.abs_err.median()) if pre.abs_err.notna().any() else None,
            "median_err_post": float(post.abs_err.median()) if post.abs_err.notna().any() else None,
            "table": df.to_dict("records")}


# ── the run ──────────────────────────────────────────────────────────────
def run() -> dict:
    from moneymachine.config import load_env_file
    from moneymachine.ml.meme import alpha
    from moneymachine.ml.registry import Registry

    load_env_file()
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    lend = d["lend"]["USDT"]["lendingRate"]
    borrow = d["lend"]["USDT"]["rate"]
    sl = all_sleeves(d)
    sl2 = all_sleeves(d, k=2.0)
    res: dict = {"sleeves": {}, "composites": {}, "bench": {}, "sensitivity": {}, "llm": {}}
    for n, s in sl.items():
        m = stats(s["net"])
        m["sharpe_cost2x"] = stats(sl2[n]["net"])["sharpe"]
        m.update({f"vs_S1_{k}": v for k, v in alpha(s["net"], sl["S1"]["net"]).items()})
        res["sleeves"][n] = m
    res["bench"]["hold"] = stats(bench_hold(d))
    res["bench"]["dca"] = stats(bench_dca(d))
    for hc in (0.6, 1.0):
        res["sensitivity"][f"S3_prem{hc}"] = stats(s3_short_put(d, haircut=hc)["net"])
        res["sensitivity"][f"S4_prem{hc}"] = stats(s4_covered_call(d, haircut=hc)["net"])
    W = {"C1": weights_equal(sl), "C2": weights_invvol(sl)}
    series = {}
    for c, w in W.items():
        r = composite(sl, w, lend)
        r2 = composite(sl2, weights_equal(sl2) if c == "C1" else weights_invvol(sl2), lend, k=2.0)
        m = stats(r)
        m["sharpe_cost2x"] = stats(r2)["sharpe"]
        m.update({f"vs_S1_{k}": v for k, v in alpha(r, sl["S1"]["net"]).items()})
        m["pass"] = {"sharpe": m["sharpe"] >= PASS["sharpe"], "nw_t": m["nw_t"] >= PASS["nw_t"],
                     "max_dd": m["max_dd"] <= PASS["max_dd"],
                     "alpha_vs_S1": m["vs_S1_alpha_ann"] > 0 and m["vs_S1_alpha_t"] >= PASS["alpha_t"],
                     "sharpe_cost2x": m["sharpe_cost2x"] >= PASS["sharpe_cost2x"]}
        m["passed"] = all(m["pass"].values())
        m["avg_weights"] = w.mean().round(3).to_dict()
        res["composites"][c] = m
        series[c] = r
        for alt in ("S5", "S8"):                 # S1 replaced (descriptive)
            sl_alt = {**sl, "S1": sl[alt]}
            ww = weights_equal(sl_alt) if c == "C1" else weights_invvol(sl_alt)
            res["composites"][f"{c}_{alt}"] = stats(composite(sl_alt, ww, lend))
        for lev in (1.5, 2.0):
            res["composites"][f"{c}_x{lev}"] = stats(composite(sl, w, lend, lev=lev, borrow=borrow))
    corr = pd.DataFrame({n: sl[n]["net"] for n in SLEEVE_FUNS}).corr().round(2)
    res["corr"] = corr.to_dict()
    (OUT / "metrics_mechanical.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    log.info("mechanical part written; LLM part next")
    # LLM: leakage probe, then weekly weights for each model on the whole window; judged on LLM_START → END
    for model in LLM_MODELS:
        cfg = LLM_RUNS[model]
        try:
            probe = leakage_probe(model, max_tokens=max(8000, cfg["max_tokens"]))
        except Exception as e:                   # noqa: BLE001 - a failed probe is reported, not fatal
            probe = {"model": model, "error": f"{type(e).__name__}: {e}"[:300], "table": []}
        w, logs = weights_llm(d, sl, model, start=cfg["start"], max_tokens=cfg["max_tokens"])
        r = composite(sl, w, lend).loc[lambda x: x.index >= cfg["start"]]
        c2 = series["C2"]
        diff = (r - c2.reindex(r.index)).loc[lambda x: x.index >= LLM_START]
        from moneymachine.ml.exam import newey_west_t
        res["llm"][model] = {
            "probe": {k: v for k, v in probe.items() if k != "table"},
            "full": stats(r), "post": stats(r.loc[r.index >= LLM_START]),
            "C2_post": stats(c2.loc[c2.index >= LLM_START]),
            "diff_vs_C2_post_ann": float(diff.mean() * 365), "diff_vs_C2_post_nw_t": newey_west_t(diff.to_numpy()),
            "failures": int(sum(not x["ok"] for x in logs)), "decisions": len(logs),
            "tokens": int(sum(x["tokens"] for x in logs)), "avg_weights": w.mean().round(3).to_dict(),
            "avg_weights_post": w.loc[w.index >= LLM_START].mean().round(3).to_dict()}
        series[f"C3_{model}"] = r
        with (OUT / f"llm_{model}.jsonl").open("w") as f:
            for x in logs:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        (OUT / f"probe_{model}.json").write_text(json.dumps(probe, ensure_ascii=False, indent=1, default=float))
    pd.DataFrame({**{n: s["net"] for n, s in sl.items()}, **series}).to_parquet(OUT / "daily.parquet")
    (OUT / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    reg = Registry()
    for n, s in sl.items():
        m = res["sleeves"][n]
        reg.record(FAMILY, f"{n}:{NAMES[n]}", {"sleeve": n, "start": START, "end": END},
                   {k: v for k, v in m.items() if not isinstance(v, dict)} | {"by_year": m["by_year"]}, s["net"])
    for c in ("C1", "C2"):
        m = res["composites"][c]
        reg.record(FAMILY, c, {"composite": c, "sleeves": list(SLEEVES), "start": START, "end": END},
                   {k: v for k, v in m.items() if not isinstance(v, dict)} | {"by_year": m["by_year"]}, series[c])
    for model in LLM_MODELS:
        m = res["llm"][model]["full"]
        reg.record(FAMILY, f"C3:{model}", {"composite": "C3", "model": model, "start": LLM_RUNS[model]["start"],
                                           "end": END, "max_tokens": LLM_RUNS[model]["max_tokens"]},
                   {k: v for k, v in m.items() if not isinstance(v, dict)} | {"by_year": m["by_year"]}, series[f"C3_{model}"])
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "probe":
        from moneymachine.config import load_env_file

        load_env_file()
        for m in LLM_MODELS:
            p = leakage_probe(m)
            print(json.dumps({k: v for k, v in p.items() if k != "table"}))
    elif cmd == "run":
        out = run()
        print(json.dumps({"composites": {k: {kk: vv for kk, vv in v.items() if kk in ("ann", "sharpe", "nw_t", "max_dd", "passed")}
                                         for k, v in out["composites"].items()}}, ensure_ascii=False, indent=1, default=float))
