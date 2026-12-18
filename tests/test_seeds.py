import numpy as np
import pytest

from moneymachine.ml import seeds as S

DAYM = 1440


def make(n_days=4, px=100.0):
    n = n_days * DAYM
    o = np.full(n, px)
    h = np.full(n, px)
    l = np.full(n, px)
    c = np.full(n, px)
    midnight = np.zeros(n, dtype=np.bool_)
    midnight[::DAYM] = True
    di = np.arange(n) // DAYM
    sig = np.ones(n_days)
    sigma = np.full(n_days, 0.01)
    dh = np.full(n_days, 1e9)
    dl = np.full(n_days, -1e9)
    hh = np.full(n, 1e9)
    ll = np.full(n, -1e9)
    F = np.zeros(n)
    return dict(o=o, h=h, l=l, c=c, midnight=midnight, di=di, sig=sig, sigma=sigma, dh20=dh, dl20=dl, hh24=hh,
                ll24=ll, F=F)


def run_dir(d, entry_mode=0, k=1.0, exit_mode=0, pyr=0):
    return S.run_directional(d["o"], d["h"], d["l"], d["c"], d["midnight"], d["di"], d["sig"], d["sigma"], d["dh20"],
                             d["dl20"], d["hh24"], d["ll24"], d["F"], entry_mode, k, exit_mode, pyr, S.TK, S.MK,
                             0, len(d["o"]))


def test_stop_costs_one_R():
    d = make()
    d["l"][100] = 98.5                               # stop at 99
    u = run_dir(d)
    assert u[0, S.ENTRY] == 0 and u[0, S.EXIT] == 100
    assert u[0, S.R] == pytest.approx(-1.0)


def test_gap_through_stop_fills_at_open_and_is_capped_by_margin():
    d = make()
    d["o"][100] = d["l"][100] = 90.0
    u = run_dir(d)
    assert u[0, S.XPX] == 90.0
    rho = 0.01 + 2 * S.TK
    assert u[0, S.R] == pytest.approx(-max(0.01, 0.01 + 0.0067) / rho)    # loss capped at the margin


def test_take_profit_5R_at_the_level_with_maker_fee():
    d = make()
    d["h"][200] = 105.2                              # tp at 105, needs 2 bp through
    u = run_dir(d, exit_mode=3)
    rho = 0.01 + 2 * S.TK
    assert u[0, S.XPX] == pytest.approx(105.0)
    assert u[0, S.R] == pytest.approx((0.05 - S.TK - S.MK) / rho)


def test_adverse_first_when_a_minute_touches_stop_and_target():
    d = make()
    d["h"][200], d["l"][200] = 106.0, 98.0
    u = run_dir(d, exit_mode=3)
    assert u[0, S.R] == pytest.approx(-1.0)


def test_signal_exit_at_next_midnight_open():
    d = make()
    d["sig"][1:] = 1 / 3
    d["o"][DAYM:] = 102.0
    u = run_dir(d)
    assert u[0, S.EXIT] == DAYM and u[0, S.XPX] == 102.0
    assert len(u) == 1                                # no re-entry while the signal is not +-1


def test_pyramid_adds_and_moves_the_stop():
    d = make()
    for k in ("o", "h", "l", "c"):
        d[k][11:20] = 101.0
        d[k][21:DAYM] = 102.0
    d["h"][10], d["l"][10] = 101.0, 100.5            # add at 101 -> stop 100
    d["h"][20], d["l"][20] = 102.0, 101.5            # add at 102 -> stop 101
    d["l"][30] = 100.5                               # hits 101
    u = run_dir(d, pyr=1)[:3]
    assert list(u[:, S.EPX]) == [100.0, 101.0, 102.0]
    assert np.all(u[:, S.EXIT] == 30) and np.all(u[:, S.XPX] == 101.0)
    assert u[0, S.R] > 0 and u[2, S.R] == pytest.approx(-1.0, abs=0.02)


def test_trailing_stop_follows_the_peak_from_the_next_minute():
    d = make()
    for k in ("o", "h", "l", "c"):
        d[k][51:DAYM] = 109.0
    d["h"][50] = 110.0                               # trailing 2 sigma: stop 110 * 0.98 = 107.8
    d["l"][50] = 107.0                               # same minute: not yet active
    d["l"][60] = 107.5
    u = run_dir(d, exit_mode=1)
    assert u[0, S.EXIT] == 60 and u[0, S.XPX] == pytest.approx(107.8)


def test_breakout_entry_fills_at_the_level_and_blocks_the_rest_of_the_day():
    d = make()
    d["dh20"][:] = 101.0
    d["h"][100] = 101.5
    d["l"][300] = 99.0                               # stop at 101 * 0.99 = 99.99
    d["h"][400] = 102.0                              # same day: blocked
    u = run_dir(d, entry_mode=2)
    assert len(u) >= 1 and u[0, S.EPX] == 101.0 and u[0, S.EXIT] == 300
    assert not np.any((u[:, S.ENTRY] > 300) & (u[:, S.ENTRY] < DAYM))


def test_wick_fill_then_take_profit():
    d = make(1)
    d["l"][10], d["c"][10] = 96.9, 97.2              # buy limit at 97 (3% below 100), close below tp
    d["h"][11] = 98.6                                # tp halfway back: 98.5
    u = S.run_wick(d["o"], d["h"], d["l"], d["c"], d["F"], 0.03, 1, 0.5, 0.03, 360, S.TK, S.MK, 0, DAYM)
    assert u[0, S.SIDE] == 1 and u[0, S.EPX] == 97.0 and u[0, S.XPX] == pytest.approx(98.5)
    assert u[0, S.R] == pytest.approx((98.5 / 97 - 1 - 2 * S.MK) / (0.03 + S.MK + S.TK))


def test_wick_stop_inside_the_fill_minute():
    d = make(1)
    d["l"][10] = 94.0                                # fill at 97, stop at 97 * 0.97 = 94.09
    u = S.run_wick(d["o"], d["h"], d["l"], d["c"], d["F"], 0.03, 1, 0.5, 0.03, 360, S.TK, S.MK, 0, DAYM)
    assert u[0, S.EXIT] == 10 and u[0, S.R] == pytest.approx(-1.0)


def _unit(entry, exit_, r_mult, rho=0.02, epx=100.0, pos=0, uidx=0):
    u = np.zeros(S.NCOL)
    u[S.ENTRY], u[S.EXIT], u[S.R], u[S.RHO], u[S.EPX], u[S.SIDE] = entry, exit_, r_mult, rho, epx, 1.0
    u[S.POS], u[S.UIDX], u[S.MARGIN] = pos, uidx, 0.03
    return u


def test_pool_fixed_fraction_and_harvest():
    units = np.array([_unit(10, 20, 2.0)])
    closes = np.full((2, 100), 100.0)
    lot = np.array([0.0001, 0.001])
    tot, stash, death, peak, taken, rec = S.run_pool(units, np.array([0]), lot, closes, 0.1, 0.5, 10.0, 0, 100, 50)
    # risk 1 U -> notional 50 U (5000 lots of 0.01 U) -> +2 U; half of the new profit to the stash
    assert taken == 1 and tot == pytest.approx(12.0) and stash == pytest.approx(1.0)


def test_pool_skips_units_below_one_lot_and_their_adds():
    units = np.array([_unit(10, 20, 2.0, pos=0, uidx=0), _unit(12, 20, 2.0, pos=0, uidx=1)])
    closes = np.full((2, 100), 100.0)
    lot = np.array([10.0, 10.0])                      # one lot = 1000 U notional
    tot, stash, death, peak, taken, rec = S.run_pool(units, np.array([0, 0]), lot, closes, 0.1, 0.0, 10.0, 0, 100, 50)
    assert taken == 0 and tot == pytest.approx(10.0)


def test_pool_death_at_ten_percent():
    units = np.array([_unit(10, 20, -1.0, rho=0.03), _unit(30, 40, 3.0, pos=1)])
    closes = np.full((2, 100), 100.0)
    lot = np.array([0.0001, 0.001])
    tot, stash, death, peak, taken, rec = S.run_pool(units, np.array([0, 0]), lot, closes, 0.95, 0.0, 10.0, 0, 100, 50)
    assert death == 20 and taken == 1
