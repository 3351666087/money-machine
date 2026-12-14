"""Checks on the multi-strategy trial's building blocks (registered 2026-12-14)."""
import math

import numpy as np
import pandas as pd

from moneymachine.ml import multi as M

DAY = M.DAY


def test_black_scholes_put_call_parity_and_payoff():
    S, K, tau, sig = 100.0, 95.0, 7 / 365, 0.6
    c, p = M.bs(S, K, tau, sig, "call"), M.bs(S, K, tau, sig, "put")
    assert abs((c - p) - (S - K)) < 1e-9                       # zero rate
    assert M.bs(90, 95, 0, sig, "put") == 5 and M.bs(90, 95, 0, sig, "call") == 0
    assert 0 < p < c                                             # in-the-money call worth more


def _hours(prices, start):
    """Hourly bars whose open/high/low/close are the given path, one value per hour."""
    ts = start - 3_600_000 + 3_600_000 * np.arange(len(prices))
    p = np.asarray(prices, float)
    return pd.DataFrame({"ts": ts, "o": p, "h": p, "l": p, "c": p})


def test_grid_buys_low_sells_high_and_counts_fees():
    start = 10 * DAY
    path = [100.0] + [100.0] * 23 + [99.0, 101.0] * 12            # a full day of zigzag across one grid line
    path += [100.0] * 24
    g = M.grid_coin(_hours(path, start), start, start + 2 * DAY, width=0.20, n=40, k=1.0)
    assert len(g) == 2                                           # day 1 ends at 99 (a loss on the coin held)
    assert (1 + g["net"]).prod() - 1 > 0                         # day 2's round trips earn it back, net of fees
    flat = M.grid_coin(_hours([100.0] * 49, start), start, start + 2 * DAY, width=0.20, n=40, k=1.0)
    taker = M.SPOT_TAKER + M.HALF_SPREAD + M.SLIP
    assert abs(flat["net"].iloc[0] + 0.5 * taker) < 1e-9          # only the opening purchase of the upper half
    assert flat["net"].iloc[1] == 0                              # no movement: no trade


def test_parse_weights_rejects_out_of_bounds_and_unknown():
    ok = M.parse_weights('{"weights": {"S1": 0.5, "S2": 0.3}, "reason": "x"}')
    assert ok["ok"] and ok["weights"]["S1"] == 0.5 and ok["weights"]["S9"] == 0.0
    assert not M.parse_weights('{"weights": {"S1": 0.6}}')["ok"]
    assert not M.parse_weights('{"weights": {"S1": 0.5, "S2": 0.5, "S3": 0.2}}')["ok"]
    assert not M.parse_weights('{"weights": {"S5": 0.1}}')["ok"]
    assert not M.parse_weights("no json here")["ok"]


def _toy(days=60, vol=0.6, drift=0.0):
    idx = pd.Index(M.START + DAY * np.arange(-200, days + 2), dtype="int64")
    rng = np.random.default_rng(0)
    r = rng.normal(drift, vol / math.sqrt(365), size=(len(idx), 2))
    px = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=idx, columns=list(M.COINS))
    iv = pd.DataFrame(vol, index=idx, columns=list(M.COINS))
    return {"days": idx, "px": px, "dvol": iv}


def test_short_put_at_fair_price_has_no_edge_and_ruin_is_final(monkeypatch):
    d = _toy(days=7 * 60)
    monkeypatch.setattr(M, "END", int(d["days"][-3]))
    monkeypatch.setattr(M, "OPT_FEE", 0.0)
    out = M._short_options(d, kinds=("put",), hold_coin=False, haircut=1.0, k=0.0, assign_cost=False)
    assert abs(out["net"].mean() * 365) < 0.25                   # no volatility premium in the toy: ~0 on average
    crash = _toy(days=30)
    monkeypatch.setattr(M, "END", int(crash["days"][-3]))
    crash["px"].loc[M.START + 3 * DAY:, :] *= 3.0                 # +200% overnight: the short calls lose 2x equity
    out = M._short_options(crash, kinds=("put", "call"), hold_coin=False, haircut=1.0, k=1.0)
    hit = out["net"][out["net"] <= -1.0]
    assert len(hit) == 1 and (out["net"].loc[hit.index[0] + DAY:] == 0).all()


def test_composite_equal_weights_is_the_average_on_day_one():
    idx = pd.Index(M.START + DAY * np.arange(3), dtype="int64")
    sl = {n: pd.DataFrame({"net": [0.01 * (i + 1)] * 3, "idle": 0.0}, index=idx) for i, n in enumerate(("S1", "S2"))}
    w = pd.DataFrame({"S1": [0.5], "S2": [0.5]}, index=idx[:1])
    r = M.composite(sl, w, pd.Series(0.0, index=idx), k=0.0)
    assert abs(r.iloc[0] - 0.015) < 1e-12


def test_llm_inputs_do_not_use_the_decision_day_funding_or_lending():
    idx = pd.Index(M.START + DAY * np.arange(-400, 10), dtype="int64")
    px = pd.DataFrame(100.0, index=idx, columns=list(M.COINS)) * np.exp(np.linspace(0, 1, len(idx)))[:, None]
    fund = pd.DataFrame(0.0, index=idx, columns=list(M.COINS))
    t = int(idx[-5])
    fund.loc[t:, :] = 1.0                                        # only known after t
    lend = pd.DataFrame({"rate": 0.0, "lendingRate": 0.0}, index=idx)
    lend.loc[t:, "lendingRate"] = 9.0
    d = {"px": px, "dvol": pd.DataFrame(0.5, index=idx, columns=list(M.COINS)), "fund": fund, "lend": {"USDT": lend}}
    sl = {n: pd.DataFrame({"net": 0.0, "idle": 0.0}, index=idx) for n in M.SLEEVES}
    st = M.llm_state(d, sl, t, {n: 0.1 for n in M.SLEEVES})
    assert st["market"]["coin_A"]["funding_30d_annualised_pct"] == 0.0
    assert st["market"]["usdt_lending_rate_pct"] == 0.0
    assert "BTC" not in str(st) and "ETH" not in str(st) and "20" not in str(st.get("date", ""))
