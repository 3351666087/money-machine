import numpy as np
import pandas as pd

from moneymachine.ml import dynreb as P
from moneymachine.ml import trend as T


def test_target_matches_live_sizing():
    px = pd.DataFrame({"BTC": np.exp(np.cumsum(np.r_[0, np.full(199, 0.01)])),
                       "ETH": np.exp(np.cumsum(np.r_[0, np.full(199, -0.02) + 0.03 * (-1) ** np.arange(199)]))})
    live = T.target_weights(px, n=2 / P.LEV, long_only=False).iloc[-1]
    lr = np.log(px)
    vol = ((lr - lr.shift(1)).rolling(60, min_periods=40).std() * np.sqrt(365)).iloc[-1]
    sig = T.signal(px).iloc[-1]
    for c in ("BTC", "ETH"):
        assert abs(P.target(sig[c], vol[c]) - live[c]) < 1e-12


def test_band_matches_live():
    for tgt, cur in ((0.5, 0.45), (0.5, 0.3), (-0.2, 0.3), (0.0, 0.2), (0.4, 0.0)):
        want = T.apply_band(pd.Series({"x": tgt}), pd.Series({"x": cur}))["x"]
        assert P.band(tgt, cur) == want


def _synthetic(hours: int, crash_at: int | None = None) -> dict:
    t = P.START + np.arange(hours) * P.HR
    lp = np.zeros((hours, 2)) + np.linspace(0, 0.2, hours)[:, None]
    if crash_at is not None:
        lp[crash_at:, 0] -= 0.2
    R1 = np.vstack([np.exp(np.diff(lp, axis=0)) - 1, np.zeros((1, 2))])
    return {"t": t, "lp": lp, "sig": np.ones((hours, 2)), "vol": np.full((hours, 2), 0.5),
            "vol_short": np.full((hours, 2), 0.5), "FH": np.zeros((hours, 2)), "R1": R1}


def test_v0_trades_only_at_midnight_and_v4_stops(monkeypatch):
    monkeypatch.setattr(P, "END", P.START + 72 * P.HR)
    h = _synthetic(72, crash_at=30)
    v0 = P.path(h, "V0")
    assert set((v0.index[v0.turnover > 0] % P.DAY).tolist()) == {0}
    v4 = P.path(h, "V4")
    stop_hours = v4.index[(v4.turnover > 0) & (v4.index % P.DAY != 0)]
    assert len(stop_hours) == 1 and (stop_hours[0] - P.START) // P.HR == 30


def test_tranches_combine_equity():
    a = pd.DataFrame({"eq0": [1.0, 1.1], "eq1": [1.1, 1.2], "funding": 0.0, "cost": 0.0, "turnover": 0.0, "gross_exp": 1.0})
    b = pd.DataFrame({"eq0": [1.0, 0.9], "eq1": [0.9, 0.9], "funding": 0.0, "cost": 0.0, "turnover": 0.0, "gross_exp": 1.0})
    c = P.combine([a, b])
    assert np.allclose(c["eq1"], [1.0, 1.05])
