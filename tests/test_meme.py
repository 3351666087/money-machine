"""Exchange archive parsing and the meme-perp trial's inputs (research/2026-12-13_meme合约趋势试验登记.md)."""
from __future__ import annotations

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from moneymachine.ml import data as D
from moneymachine.ml import meme as M
from moneymachine.ml import okx_archive as A

DAY, MIN = 86_400_000, 60_000


def _zip(path, name, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(name, text)


@pytest.fixture
def roots(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "ROOT", tmp_path / "ml")
    monkeypatch.setattr(A, "ROOT", tmp_path / "ml" / "okx_archive")
    monkeypatch.setattr(M, "LIST", tmp_path / "meme_perps.json")
    return tmp_path


def test_funding_table_keeps_usdt_perps_and_survives_missing_rates(roots):
    d0 = int(pd.Timestamp("2024-06-01").value // 10**6)
    _zip(A.ROOT / "swaprates" / "allswap-fundingrates-2024-06-01.zip", "a.csv",
         "instrument_name,funding_rate,funding_time\n"
         f"AAA-USDT-SWAP,0.0001,{d0}\nAAA-USD-SWAP,0.0009,{d0}\nBBB-USDT-SWAP,None,{d0}\n")
    _zip(A.ROOT / "swaprates" / "allswap-fundingrates-2024-06-02.zip", "b.csv",
         "instrument_name,funding_rate,funding_time\n"
         f"AAA-USDT-SWAP,-0.0002,{d0 + DAY}\n")
    f = A.funding_table()
    assert set(f["inst"]) == {"AAA-USDT-SWAP", "BBB-USDT-SWAP"}          # coin-margined contract dropped
    assert f[f["inst"] == "AAA-USDT-SWAP"]["rate"].tolist() == [0.0001, -0.0002]
    assert f[f["inst"] == "BBB-USDT-SWAP"]["rate"].isna().all()
    c = A.census(f).set_index("inst")
    assert c.loc["AAA-USDT-SWAP", "first"] == d0 and c.loc["AAA-USDT-SWAP", "last"] == d0 + DAY
    assert c.loc["BBB-USDT-SWAP", "base"] == "BBB"


def test_daily_bars_drop_the_cut_first_day_and_keep_the_last_trading_day(roots):
    """Monthly files start at 16:00 UTC of the day before: that first day is partial and must go.
    The last day is partial because the contract stopped: it is the exit price and must stay."""
    inst = "ZZZ-USDT-SWAP"
    t0 = int(pd.Timestamp("2024-05-31 16:00").value // 10**6)
    stop = int(pd.Timestamp("2024-06-03 08:00").value // 10**6)
    rows = ["instrument_name,open,high,low,close,vol,vol_ccy,vol_quote,open_time,confirm"]
    for k, t in enumerate(range(t0, stop, MIN)):
        p = 100 + k * 0.01
        rows.append(f"{inst},{p},{p + 1},{p - 1},{p + 0.5},1,10,{2.0},{t},1")
    _zip(A.ROOT / "candles_1m" / inst / f"{inst}-candlesticks-2024-06.zip", "c.csv", "\n".join(rows) + "\n")
    b = A.daily_bars(inst)
    days = [str(pd.Timestamp(t, unit="ms").date()) for t in b["time"]]
    assert days == ["2024-06-01", "2024-06-02", "2024-06-03"]
    full = b.iloc[0]
    assert full["vol_quote"] == pytest.approx(1440 * 2.0)
    first_k = (int(pd.Timestamp("2024-06-01").value // 10**6) - t0) // MIN
    assert full["open"] == pytest.approx(100 + first_k * 0.01)
    assert full["close"] == pytest.approx(100 + (first_k + 1439) * 0.01 + 0.5)
    last_k = (stop - t0) // MIN - 1
    assert b.iloc[-1]["close"] == pytest.approx(100 + last_k * 0.01 + 0.5)      # last traded price
    assert list(b.columns) == D.BAR_COLS


def _write_bars(path, start, closes, vol):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = start + DAY * np.arange(len(closes))
    pd.DataFrame({"time": t, "open": closes, "high": closes, "low": closes, "close": closes,
                  "vol_ccy": vol, "vol_quote": vol}).to_parquet(path, index=False)


def test_inputs_rank_by_volume_among_contracts_old_enough_and_stop_at_delisting(roots, monkeypatch):
    monkeypatch.setattr(M, "TOP", 2)
    first_bar = M.START - 260 * DAY
    n = (M.START - first_bar) // DAY + 40
    up = 100 * np.exp(0.002 * np.arange(n))
    contracts = [
        {"inst": "OLD1-USDT-SWAP", "bars": "rest", "first": first_bar, "last": None},
        {"inst": "OLD2-USDT-SWAP", "bars": "rest", "first": first_bar, "last": None},
        {"inst": "BIGNEW-USDT-SWAP", "bars": "rest", "first": M.START - 170 * DAY, "last": None},   # 180 days on START+10
        {"inst": "GONE-USDT-SWAP", "bars": "archive", "first": first_bar, "last": M.START + 19 * DAY},
    ]
    M.LIST.write_text(json.dumps({"contracts": contracts}))
    _write_bars(D.ROOT / "bars_1D" / "OLD1-USDT-SWAP.parquet", first_bar, up, 1e6)
    _write_bars(D.ROOT / "bars_1D" / "OLD2-USDT-SWAP.parquet", first_bar, up, 2e6)
    k_new = (M.START - 170 * DAY - first_bar) // DAY
    _write_bars(D.ROOT / "bars_1D" / "BIGNEW-USDT-SWAP.parquet", first_bar + k_new * DAY, up[k_new:], 9e6)
    k_gone = (M.START + 20 * DAY - first_bar) // DAY                    # last bar: the day ending START+20
    _write_bars(A.ROOT / "bars_1D" / "GONE-USDT-SWAP.parquet", first_bar, up[:k_gone], 5e6)
    t = np.arange(first_bar, M.START + 40 * DAY, 8 * 3_600_000)
    fund = pd.DataFrame([(c["inst"], int(x), 0.0001) for c in contracts for x in t], columns=["inst", "time", "rate"])
    monkeypatch.setattr(A, "funding_table", lambda refresh=False: fund)

    inp = M.inputs()
    u = inp["universe"]
    assert inp["n"] == 2
    # before BIGNEW is 180 days old the two largest old contracts are in: GONE (5e6) and OLD2 (2e6)
    assert list(u.columns[u.loc[M.START + 5 * DAY]]) == ["OLD2-USDT-SWAP", "GONE-USDT-SWAP"]
    assert not u.loc[M.START + 9 * DAY, "BIGNEW-USDT-SWAP"] and u.loc[M.START + 10 * DAY, "BIGNEW-USDT-SWAP"]
    assert u.loc[M.START + 12 * DAY].sum() == 2 and u.loc[M.START + 12 * DAY, "GONE-USDT-SWAP"]
    # after its last bar the delisted contract is out and the next one takes its place
    assert u.loc[M.START + 20 * DAY, "GONE-USDT-SWAP"] and not u.loc[M.START + 21 * DAY, "GONE-USDT-SWAP"]
    assert list(u.columns[u.loc[M.START + 25 * DAY]]) == ["OLD2-USDT-SWAP", "BIGNEW-USDT-SWAP"]
    # funding: three settlements of 1 bp in each day
    assert inp["fund"].loc[M.START + 3 * DAY, "OLD2-USDT-SWAP"] == pytest.approx(0.0003)
    # the universe on a day uses nothing after that day
    px2 = pd.read_parquet(D.ROOT / "bars_1D" / "OLD1-USDT-SWAP.parquet")
    px2.loc[px2["time"] >= M.START + 15 * DAY, ["close", "vol_quote"]] *= 50
    px2.to_parquet(D.ROOT / "bars_1D" / "OLD1-USDT-SWAP.parquet", index=False)
    u2 = M.inputs()["universe"]
    assert u2.loc[M.START + 30 * DAY, "OLD1-USDT-SWAP"]                  # the change does show up later
    assert u2.loc[:M.START + 15 * DAY, list(u.columns)].equals(u.loc[:M.START + 15 * DAY])
    assert not u2.loc[:M.START + 15 * DAY, "OLD1-USDT-SWAP"].any()


def test_alpha_recovers_beta_and_intercept():
    rng = np.random.default_rng(3)
    idx = pd.RangeIndex(1500)
    x = pd.Series(rng.normal(0.0005, 0.02, 1500), index=idx)
    y = 0.6 * x + 0.001 + pd.Series(rng.normal(0, 0.004, 1500), index=idx)
    a = M.alpha(y, x)
    assert a["beta"] == pytest.approx(0.6, abs=0.03)
    assert a["alpha_ann"] == pytest.approx(0.365, abs=0.08)
    assert a["alpha_t"] > 5 and 0.9 < a["corr"] < 1.0


def test_verdict_needs_every_mark():
    good = {"sharpe": 0.9, "nw_t": 2.4, "alpha_ann": 0.1, "alpha_t": 2.2, "max_dd": 0.2, "sharpe_cost2x": 0.7,
            "worst_without_one": 0.02}
    assert all(M.verdict(good).values()) and len(M.verdict(good)) == 6
    for k, bad in (("sharpe", 0.69), ("nw_t", 1.99), ("alpha_t", 1.5), ("alpha_ann", -0.01), ("max_dd", 0.31),
                   ("sharpe_cost2x", 0.49), ("worst_without_one", -0.001)):
        assert not all(M.verdict({**good, k: bad}).values()), k
