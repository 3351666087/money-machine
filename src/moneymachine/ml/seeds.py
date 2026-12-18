"""Seed pool research (2026-12-19, research/2026-12-19_种子资金池登记.md).

A "seed" is a small isolated position with its own exchange-side stop, sized so that hitting the stop costs a fixed
fraction of the pool. Leverage is not a free choice: given the stop distance d, the margin is set so that liquidation
sits beyond the stop (margin = notional x max(1%, d + 0.67%)), so the exchange never liquidates us and a stop that
fails to fill (gap) loses at most the margin.

Two layers:
1. Engines (numba, 1-minute OKX perp bars) turn a design into a list of units: entry and exit minute, side, entry
   price, risk fraction rho (stop distance + both fees), and the outcome in R (profit / risk at entry).
   Families: T (trend entries at 00:00, optional 24 h breakout re-entry), B (20-day breakout), W (resting limit
   orders that catch wicks). Exits: stop, trailing stop, take profit, signal, time.
   Within a minute the order of high and low is unknown: the adverse event is assumed first, except where the
   order is implied (a resting buy limit fills on the way down to the minute's low).
2. Pool (numba): 10 U, each new unit risks r x current cash (fixed fraction: grows after wins, shrinks after losses),
   lot sizes and margin checked, a share h of every new high-water profit moved to a stash that is never risked.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from moneymachine.ml import data as D
from moneymachine.ml import okx_archive as A

MIN = 60_000
DAY = 86_400_000
TK = 0.0007            # taker fee 5 bp + 2 bp slippage, per side
MK = 0.0002            # maker fee, per side (resting limit orders)
THROUGH = 0.0002       # a resting limit fills only when price trades 2 bp through it
MMR_BUF = 0.0067       # maintenance 0.4% + 0.2% buffer + liquidation-side fee
LOT_COIN = {"BTC": 0.0001, "ETH": 0.001}     # 0.01 contract x ctVal (BTC 0.01, ETH 0.1)
M1 = D.ROOT / "m1"


# ── data ─────────────────────────────────────────────────────────────────
def minutes(coin: str, start: str = "2022-02-01", end: str = "2026-11-30") -> pd.DataFrame:
    """Full 1-minute grid of OKX <coin>-USDT-SWAP from the public archive: t (open time, ms), o, h, l, c.
    Missing minutes take the previous close as o/h/l/c."""
    M1.mkdir(parents=True, exist_ok=True)
    cache = M1 / f"{coin}.parquet"
    if cache.exists():
        df = pd.read_parquet(cache)
    else:
        frames = []
        for f in sorted(glob.glob(str(A.ROOT / "candles_1m" / f"{coin}-USDT-SWAP" / "*.zip"))):
            rows = A._read_csv(Path(f))
            head = [x.strip().lower() for x in rows[0]]
            frames.append(pd.DataFrame(rows[1:], columns=head))
        m = pd.concat(frames, ignore_index=True)
        df = pd.DataFrame({"t": pd.to_numeric(m["open_time"]).astype("int64"),
                           **{k: pd.to_numeric(m[v]) for k, v in (("o", "open"), ("h", "high"), ("l", "low"), ("c", "close"))}})
        df = df.drop_duplicates("t").sort_values("t").reset_index(drop=True)
        D.save_parquet(df, cache)
    t0 = int(pd.Timestamp(start, tz="UTC").value // 10**6)
    t1 = int(pd.Timestamp(end, tz="UTC").value // 10**6)
    grid = np.arange(t0, t1, MIN, dtype=np.int64)
    df = df.set_index("t").reindex(grid)
    df["c"] = df["c"].ffill()
    for k in ("o", "h", "l"):
        df[k] = df[k].fillna(df["c"])
    return df.rename_axis("t").reset_index()


def daily_inputs(coin: str, m: pd.DataFrame, px: pd.Series, fund: pd.Series) -> dict:
    """Per-minute arrays the engines need. px: daily close stamped at the end of its day (value at 00:00, as in
    multi.load); fund: daily funding rate of the day starting at the stamp."""
    from moneymachine.ml import trend as T
    t = m["t"].to_numpy()
    day = (t // DAY) * DAY
    days = np.unique(day)
    sig = T.signal(px.to_frame("x"))["x"].reindex(days).to_numpy()
    lr = np.log(px)
    sigma = (lr - lr.shift(1)).rolling(60, min_periods=40).std().reindex(days).to_numpy()
    dhi = m.groupby(day)["h"].max().reindex(days)
    dlo = m.groupby(day)["l"].min().reindex(days)
    dh20 = dhi.shift(1).rolling(20).max().to_numpy()            # prior 20 complete days
    dl20 = dlo.shift(1).rolling(20).min().to_numpy()
    di = np.searchsorted(days, day)
    hh24 = m["h"].shift(1).rolling(1440).max().to_numpy()        # 24 h before this minute
    ll24 = m["l"].shift(1).rolling(1440).min().to_numpy()
    fmin = fund.reindex(days).fillna(0.0).to_numpy()[di] / 1440.0
    F = np.cumsum(fmin * m["c"].to_numpy())                      # funding paid per unit of coin, cumulated
    return {"t": t, "o": m["o"].to_numpy(), "h": m["h"].to_numpy(), "l": m["l"].to_numpy(), "c": m["c"].to_numpy(),
            "midnight": (t % DAY == 0), "di": di, "sig": np.nan_to_num(sig), "sigma": sigma, "dh20": dh20,
            "dl20": dl20, "hh24": hh24, "ll24": ll24, "F": F}


# ── engines ──────────────────────────────────────────────────────────────
# unit record columns
ENTRY, EXIT, SIDE, EPX, XPX, RHO, R, POS, UIDX, MARGIN = range(10)
NCOL = 10


@njit(cache=True)
def _close_units(buf, n, first, last, exit_i, xpx, fee_out, F):
    for u in range(first, last):
        side = buf[u, SIDE]
        e = buf[u, EPX]
        fund = side * (F[exit_i] - F[int(buf[u, ENTRY])]) / e
        fee_in = buf[u, XPX]                      # entry fee parked in XPX until the exit
        pnl = side * (xpx / e - 1.0) - fee_in - fee_out - fund
        if pnl < -buf[u, MARGIN]:                 # isolated margin caps the loss of a gapped stop
            pnl = -buf[u, MARGIN]
        buf[u, EXIT] = exit_i
        buf[u, XPX] = xpx
        buf[u, R] = pnl / buf[u, RHO]
    return n


@njit(cache=True)
def run_directional(o, h, l, c, midnight, di, sig, sigma, dh20, dl20, hh24, ll24, F,
                    entry_mode, k, exit_mode, pyr, tk, mk, i_start, i_end):
    """entry_mode 0 trend at 00:00 (all three look-backs agree), 1 = 0 plus intraday re-entry on a 24 h breakout,
    2 20-day breakout in the trend's direction, 3 20-day breakout either way.
    exit_mode 0 signal only (modes 0-2), 1 trailing 2 sigma, 2 trailing 4 sigma, 3 take profit 5 R, 4 take profit 20 R.
    Trend entries (0, 1) leave when the signal is no longer +-1 in their direction, mode 2 when its sign turns.
    pyr 1: add a unit every further 1 d in favour (max 4 units); all stops move to the last add - d."""
    buf = np.zeros((200000, NCOL))
    n = 0
    side = 0.0
    first = 0
    nunits = 0
    stop = 0.0
    tp = 0.0
    peak = 0.0
    dabs = 0.0
    next_add = 0.0
    pos = 0
    s = 0.0
    sg = np.nan
    DH = np.nan
    DL = np.nan
    blocked_day = -1
    trail = 0.0
    if exit_mode == 1:
        trail = 2.0
    elif exit_mode == 2:
        trail = 4.0
    tpR = 0.0
    if exit_mode == 3:
        tpR = 5.0
    elif exit_mode == 4:
        tpR = 20.0
    for i in range(i_start, i_end):
        if n >= buf.shape[0] - 8:
            break
        if midnight[i]:
            dd = di[i]
            s = sig[dd]
            sg = sigma[dd]
            DH = dh20[dd]
            DL = dl20[dd]
            if side != 0.0:
                leave = False
                if entry_mode <= 1 and s != side:
                    leave = True
                if entry_mode == 2 and s * side <= 0.0:
                    leave = True
                if leave:
                    n = _close_units(buf, n, first, n, i, o[i], tk, F)
                    side = 0.0
            if side == 0.0 and entry_mode <= 1 and (s == 1.0 or s == -1.0) and sg == sg and sg > 0:
                side = s
                e = o[i]
                dabs = k * sg * e
                stop = e - side * dabs
                first = n
                rho = dabs / e + 2 * tk
                buf[n, ENTRY] = i
                buf[n, SIDE] = side
                buf[n, EPX] = e
                buf[n, XPX] = tk
                buf[n, RHO] = rho
                buf[n, POS] = pos
                buf[n, UIDX] = 0
                buf[n, MARGIN] = max(0.01, dabs / e + 0.0067)
                n += 1
                nunits = 1
                pos += 1
                peak = e
                next_add = e + side * dabs
                tp = e + side * tpR * dabs if tpR > 0 else 0.0
        # intraday entries when flat
        if side == 0.0 and sg == sg and sg > 0:
            ent = 0.0
            e = 0.0
            if entry_mode == 1 and (s == 1.0 or s == -1.0):
                if s > 0 and hh24[i] == hh24[i] and h[i] > hh24[i]:
                    ent = 1.0
                    e = max(hh24[i], o[i])
                elif s < 0 and ll24[i] == ll24[i] and l[i] < ll24[i]:
                    ent = -1.0
                    e = min(ll24[i], o[i])
            elif entry_mode >= 2 and di[i] != blocked_day and DH == DH:
                if h[i] >= DH and (entry_mode == 3 or s > 0):
                    ent = 1.0
                    e = max(DH, o[i])
                elif l[i] <= DL and (entry_mode == 3 or s < 0):
                    ent = -1.0
                    e = min(DL, o[i])
            if ent != 0.0:
                side = ent
                dabs = k * sg * e
                stop = e - side * dabs
                first = n
                buf[n, ENTRY] = i
                buf[n, SIDE] = side
                buf[n, EPX] = e
                buf[n, XPX] = tk
                buf[n, RHO] = dabs / e + 2 * tk
                buf[n, POS] = pos
                buf[n, UIDX] = 0
                buf[n, MARGIN] = max(0.01, dabs / e + 0.0067)
                n += 1
                nunits = 1
                pos += 1
                peak = e
                next_add = e + side * dabs
                tp = e + side * tpR * dabs if tpR > 0 else 0.0
        if side == 0.0:
            continue
        # adverse first: stop
        adverse = l[i] if side > 0 else h[i]
        if (side > 0 and adverse <= stop) or (side < 0 and adverse >= stop):
            fill = min(stop, o[i]) if side > 0 else max(stop, o[i])
            n = _close_units(buf, n, first, n, i, fill, tk, F)
            side = 0.0
            if entry_mode >= 2:
                blocked_day = di[i]
            continue
        fav = h[i] if side > 0 else l[i]
        if tpR > 0 and ((side > 0 and fav >= tp * (1 + THROUGH)) or (side < 0 and fav <= tp * (1 - THROUGH))):
            n = _close_units(buf, n, first, n, i, tp, mk, F)
            side = 0.0
            if entry_mode >= 2:
                blocked_day = di[i]
            continue
        if pyr == 1:
            while nunits < 4 and ((side > 0 and fav >= next_add) or (side < 0 and fav <= next_add)):
                e = next_add
                buf[n, ENTRY] = i
                buf[n, SIDE] = side
                buf[n, EPX] = e
                buf[n, XPX] = tk
                buf[n, RHO] = dabs / e + 2 * tk
                buf[n, POS] = pos - 1
                buf[n, UIDX] = nunits
                buf[n, MARGIN] = max(0.01, dabs / e + 0.0067)
                n += 1
                nunits += 1
                ns = e - side * dabs
                if (side > 0 and ns > stop) or (side < 0 and ns < stop):
                    stop = ns
                next_add = e + side * dabs
            if (side > 0 and adverse <= stop) or (side < 0 and adverse >= stop):   # pessimistic: drop after the add
                n = _close_units(buf, n, first, n, i, stop, tk, F)
                side = 0.0
                if entry_mode >= 2:
                    blocked_day = di[i]
                continue
        if trail > 0:
            if (side > 0 and h[i] > peak) or (side < 0 and l[i] < peak):
                peak = h[i] if side > 0 else l[i]
            ns = peak * (1 - side * trail * sg)
            if (side > 0 and ns > stop) or (side < 0 and ns < stop):
                stop = ns
    if side != 0.0:                                   # still open at the end: close at the last close
        n = _close_units(buf, n, first, n, i_end - 1, c[i_end - 1], tk, F)
    return buf[:n]


@njit(cache=True)
def run_wick(o, h, l, c, F, x, ref_lag, tp_frac, z, max_hold, tk, mk, i_start, i_end):
    """Resting limit orders x below (buy) and above (sell) a reference: ref_lag 1 = the previous minute's close,
    60 = the highest (for buys) / lowest (for sells) close of the previous 60 minutes. A fill (price trades 2 bp
    through the limit) opens a unit with a stop z beyond the fill and a resting take profit tp_frac of the way back
    to the reference; time exit after max_hold minutes."""
    buf = np.zeros((200000, NCOL))
    n = 0
    side = 0.0
    stop = 0.0
    tp = 0.0
    t_in = 0
    pos = 0
    e = 0.0
    ref = 0.0
    for i in range(max(i_start, ref_lag), i_end):
        if n >= buf.shape[0] - 8:
            break
        if side == 0.0:
            rb = c[i - 1]
            rs = c[i - 1]
            if ref_lag > 1:
                for j in range(i - ref_lag, i):
                    if c[j] > rb:
                        rb = c[j]
                    if c[j] < rs:
                        rs = c[j]
            lb = rb * (1 - x)
            ls = rs * (1 + x)
            ent = 0.0
            if l[i] <= lb * (1 - THROUGH):
                ent = 1.0
                e = min(lb, o[i])
                ref = rb
            elif h[i] >= ls * (1 + THROUGH):
                ent = -1.0
                e = max(ls, o[i])
                ref = rs
            if ent == 0.0:
                continue
            side = ent
            stop = e * (1 - side * z)
            tp = e + tp_frac * (ref - e)
            t_in = i
            buf[n, ENTRY] = i
            buf[n, SIDE] = side
            buf[n, EPX] = e
            buf[n, XPX] = mk
            buf[n, RHO] = z + mk + tk
            buf[n, POS] = pos
            buf[n, UIDX] = 0
            buf[n, MARGIN] = max(0.01, z + 0.0067)
            pos += 1
            n += 1
            # fill minute: the extreme comes after the fill, the close after both
            if (side > 0 and l[i] <= stop) or (side < 0 and h[i] >= stop):
                n = _close_units(buf, n, n - 1, n, i, stop, tk, F)
                side = 0.0
            elif (side > 0 and c[i] >= tp * (1 + THROUGH)) or (side < 0 and c[i] <= tp * (1 - THROUGH)):
                n = _close_units(buf, n, n - 1, n, i, tp, mk, F)
                side = 0.0
            continue
        if (side > 0 and l[i] <= stop) or (side < 0 and h[i] >= stop):
            fill = min(stop, o[i]) if side > 0 else max(stop, o[i])
            n = _close_units(buf, n, n - 1, n, i, fill, tk, F)
            side = 0.0
        elif (side > 0 and h[i] >= tp * (1 + THROUGH)) or (side < 0 and l[i] <= tp * (1 - THROUGH)):
            n = _close_units(buf, n, n - 1, n, i, tp, mk, F)
            side = 0.0
        elif i - t_in >= max_hold:
            n = _close_units(buf, n, n - 1, n, i, c[i], tk, F)
            side = 0.0
    if side != 0.0:
        n = _close_units(buf, n, n - 1, n, i_end - 1, c[i_end - 1], tk, F)
    return buf[:n]


# ── pool ─────────────────────────────────────────────────────────────────
@njit(cache=True)
def _mtm(units, coin, closes, ids, notional, n_open, at):
    v = 0.0
    for j in range(n_open):
        u = ids[j]
        side = units[u, SIDE]
        e = units[u, EPX]
        x = side * (closes[coin[u], at] / e - 1.0) - 2 * 0.0007
        if x < -units[u, MARGIN]:
            x = -units[u, MARGIN]
        v += notional[j] * x
    return v


@njit(cache=True)
def run_pool(units, coin, lot, closes, r, harvest, w0, s_i, e_i, record_every):
    """units sorted by entry minute; coin 0/1 per unit; lot: coin amount per lot per coin; closes: (2, T) minute
    closes. Each unit risks r x cash at its entry, rounded down to whole lots and to the free margin; a position
    whose first unit is skipped is skipped whole. After each realised exit, harvest x (cash - high water) moves to
    the stash. Dead = cash at or below 10% of w0 after an exit (the stash is kept).
    Returns total, stash, death minute (-1 alive), peak total, units taken, totals every record_every minutes
    (marked to market)."""
    nu = units.shape[0]
    cash = w0
    stash = 0.0
    hwm = w0
    oexit = np.zeros(nu)
    opnl = np.zeros(nu)
    omargin = np.zeros(nu)
    onot = np.zeros(nu)
    oid = np.zeros(nu, dtype=np.int64)
    n_open = 0
    maxpos = 1
    for q in range(nu):
        if units[q, POS] + 1 > maxpos:
            maxpos = int(units[q, POS]) + 1
    skipped = np.full(maxpos, False)
    taken = 0
    death = -1
    peak = w0
    nrec = (e_i - s_i) // record_every + 1
    rec = np.full(nrec, np.nan)
    rk = 0
    u = 0
    while u < nu and units[u, ENTRY] < s_i:
        u += 1
    while True:
        nxt_ent = e_i
        if u < nu and units[u, ENTRY] < e_i:
            nxt_ent = int(units[u, ENTRY])
        # earliest open exit
        best = -1
        bt = 1e18
        for j in range(n_open):
            if oexit[j] < bt:
                bt = oexit[j]
                best = j
        # record checkpoints before the next event
        ev = nxt_ent if (best < 0 or bt > nxt_ent) else int(bt)
        while rk < nrec and s_i + rk * record_every < ev:
            at = s_i + rk * record_every
            rec[rk] = cash + stash + _mtm(units, coin, closes, oid, onot, n_open, at)
            rk += 1
        if best >= 0 and bt <= nxt_ent and bt < e_i:
            cash += opnl[best]
            if cash > hwm:
                take = harvest * (cash - hwm)
                stash += take
                cash -= take
                hwm = cash
            if cash + stash > peak:
                peak = cash + stash
            if death < 0 and cash <= 0.1 * w0:
                death = int(bt)
            n_open -= 1
            oexit[best] = oexit[n_open]
            opnl[best] = opnl[n_open]
            omargin[best] = omargin[n_open]
            onot[best] = onot[n_open]
            oid[best] = oid[n_open]
            continue
        if nxt_ent >= e_i:
            break
        # open unit u
        pid = int(units[u, POS])
        if units[u, UIDX] > 0 and skipped[pid]:
            u += 1
            continue
        k = coin[u]
        e = units[u, EPX]
        lotn = lot[k] * e
        used = 0.0
        for j in range(n_open):
            used += omargin[j]
        free = cash - used
        mfrac = units[u, MARGIN]
        lots = np.floor(r * cash / units[u, RHO] / lotn)
        if lots * lotn * mfrac > free:
            lots = np.floor(free / (lotn * mfrac))
        if lots < 1 or death >= 0:
            if units[u, UIDX] == 0:
                skipped[pid] = True
            u += 1
            continue
        nt = lots * lotn
        oexit[n_open] = units[u, EXIT]
        opnl[n_open] = nt * units[u, R] * units[u, RHO]
        omargin[n_open] = nt * mfrac
        onot[n_open] = nt
        oid[n_open] = u
        n_open += 1
        taken += 1
        u += 1
    total = cash + stash + _mtm(units, coin, closes, oid, onot, n_open, e_i - 1)
    while rk < nrec:
        rec[rk] = total
        rk += 1
    if total > peak:
        peak = total
    return total, stash, death, peak, taken, rec
