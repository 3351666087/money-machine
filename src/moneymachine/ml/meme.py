"""Meme perps: T2b's trend rule restricted to OKX USDT perps whose base coin is in CoinGecko's
`meme-token` category. One registered trial; plan and results in
research/2026-12-13_meme合约趋势试验登记.md and research/2026-12-13_meme合约趋势试验结果.md.

Everything that decides the outcome is fixed before the backtest is run: the list of contracts
(configs/meme_perps.json, built by `classify` from the exchange archive and CoinGecko, no prices
involved), the rule (trend.py, unchanged since 2026-10-15) and the pass marks (`verdict`).
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from moneymachine.ml import data as D
from moneymachine.ml import okx_archive as A

log = logging.getLogger(__name__)
DAY = 86_400_000
CG = "https://api.coingecko.com/api/v3/coins/markets"
CG_DIR = A.ROOT / "coingecko"
CATEGORY = "meme-token"
LIST = Path("configs/meme_perps.json")


# ── which contracts are meme contracts (no prices involved) ──────────────
def _cg(c: httpx.Client, params: dict) -> list:
    for attempt in range(8):
        r = c.get(CG, params={"vs_currency": "usd", "per_page": 250, **params})
        if r.status_code == 429:
            time.sleep(65)
            continue
        r.raise_for_status()
        time.sleep(7)                                   # the keyless tier allows a few calls a minute
        return r.json()
    raise RuntimeError("CoinGecko kept answering 429")


def fetch_category(refresh: bool = False) -> pd.DataFrame:
    """Every coin CoinGecko files under the meme category today (id, symbol, name, market cap)."""
    p = CG_DIR / f"category_{CATEGORY}.json"
    if p.exists() and not refresh:
        return pd.DataFrame(json.loads(p.read_text())["coins"])
    c = httpx.Client(timeout=40, headers={"User-Agent": "Mozilla/5.0"})
    coins, page = [], 1
    while True:
        j = _cg(c, {"category": CATEGORY, "order": "market_cap_desc", "page": page})
        coins += [{"id": x["id"], "symbol": x["symbol"], "name": x["name"], "market_cap": x.get("market_cap")} for x in j]
        log.info("category page %d: %d coins", page, len(j))
        if len(j) < 250:
            break
        page += 1
    CG_DIR.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"category": CATEGORY, "fetched": pd.Timestamp.now("UTC").isoformat(), "coins": coins}))
    return pd.DataFrame(coins)


def fetch_by_symbol(bases: list[str], refresh: bool = False) -> pd.DataFrame:
    """All CoinGecko coins whose ticker equals one of the bases (several coins can share a ticker)."""
    p = CG_DIR / "by_symbol.json"
    have = json.loads(p.read_text()) if p.exists() and not refresh else {"coins": [], "asked": []}
    todo = [b for b in bases if b not in set(have["asked"])]
    c = httpx.Client(timeout=40, headers={"User-Agent": "Mozilla/5.0"})
    for i in range(0, len(todo), 25):
        chunk = todo[i:i + 25]
        page = 1
        while True:
            j = _cg(c, {"symbols": ",".join(s.lower() for s in chunk), "include_tokens": "all", "page": page})
            have["coins"] += [{"id": x["id"], "symbol": x["symbol"], "name": x["name"], "market_cap": x.get("market_cap"),
                               "rank": x.get("market_cap_rank"), "price": x.get("current_price")} for x in j]
            if len(j) < 250:
                break
            page += 1
        have["asked"] += chunk
        have["fetched"] = pd.Timestamp.now("UTC").isoformat()
        CG_DIR.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(have))
        log.info("symbols %d/%d", min(i + 25, len(todo)), len(todo))
    return pd.DataFrame(have["coins"]).drop_duplicates("id")


def okx_last() -> dict[str, float]:
    """Last traded price of every live OKX swap."""
    r = httpx.get("https://www.okx.com/api/v5/market/tickers", params={"instType": "SWAP"}, timeout=30,
                  headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    return {d["instId"]: float(d["last"]) for d in r.json()["data"] if d.get("last")}


PRICE_TOL = 0.05                                        # |ln(OKX price / CoinGecko price)| below this = same coin


def classify(last: dict[str, float] | None = None) -> pd.DataFrame:
    """One row per USDT perp in the exchange archive, with the CoinGecko coin it tracks and whether
    that coin is in the meme category.

    Several coins can share a ticker, so the ticker alone does not say which coin a contract
    tracks. For a live contract the coin is the one whose CoinGecko price equals the contract's
    price (`how` = 'price'); when no price matches, the contract tracks something CoinGecko does not
    list under that ticker (a stock, a commodity) and it has no coin (`how` = 'none'). A stopped
    contract has no price to compare: it gets the largest coin with its ticker (`how` = 'ticker')
    and is checked by hand (configs/meme_perps.json records every correction)."""
    cen = A.census()
    cat = fetch_category()
    sym = fetch_by_symbol(sorted(cen["base"].unique()))
    last = okx_last() if last is None else last
    memes = set(cat["id"])
    sym = sym.assign(S=sym["symbol"].str.upper(), mc=sym["market_cap"].fillna(0.0))
    sym = sym.sort_values(["S", "mc"], ascending=[True, False])
    by = {k: g for k, g in sym.groupby("S")}
    end = cen["last"].max()
    rows = []
    for r in cen.itertuples():
        g = by.get(r.base)
        live = r.last >= end - 2 * DAY and r.inst in last
        cg_id = cg_name = None
        how, gap = "none", float("nan")
        if g is not None and live:
            p = g[g["price"].notna() & (g["price"] > 0)]
            if len(p):
                d = np.abs(np.log(last[r.inst] / p["price"].to_numpy(dtype=float)))
                ok = np.flatnonzero(d < PRICE_TOL)       # p is sorted by market cap: wrapped copies come later
                if len(ok):
                    k = int(ok[0])
                    cg_id, cg_name, how, gap = p.iloc[k]["id"], p.iloc[k]["name"], "price", float(d[k])
        elif g is not None:
            cg_id, cg_name, how = g.iloc[0]["id"], g.iloc[0]["name"], "ticker"
        same = [] if g is None else [i for i in g["id"] if i in memes and i != cg_id]
        rows.append({"inst": r.inst, "base": r.base, "first": int(r.first), "last": int(r.last), "live": bool(live),
                     "cg_id": cg_id, "cg_name": cg_name, "how": how, "price_gap": gap,
                     "meme": cg_id in memes, "other_meme": ",".join(same[:4]) or None})
    return pd.DataFrame(rows)


# Stopped contracts have no live price to settle which coin they tracked; these are the corrections
# made by hand after reading CoinGecko's own description of each candidate (2026-12-13).
MANUAL = {
    "DORA-USDT-SWAP": ("drop", None, "合约跟踪的是 Dora Factory（CoinGecko 条目 dora-factory-2，不在 meme 分类）；按代码匹配到的是另一个同名币"),
    "GF-USDT-SWAP": ("drop", None, "合约跟踪的是 GuildFi（2024-04 更名 Zentry，合约随之换成 ZENT）；匹配到的 GongFu 是另一个币"),
    "ULTI-USDT-SWAP": ("drop", None, "合约跟踪的是 Ultiverse（CoinGecko 已无条目）；匹配到的 Ulti 是 Cronos 链上的另一个币"),
    "MAJOR-USDT-SWAP": ("drop", None, "合约跟踪的是 Telegram 游戏币 Major（CoinGecko 条目 major，分类是游戏）；匹配到的 Major Frog 是另一个币"),
    "AVAAI-USDT-SWAP": ("add", "ava-ai", "CoinGecko 上的代码是 AVA，和 OKX 的 AVAAI 对不上；该币在 meme 分类里"),
    "LAUNCHCOIN-USDT-SWAP": ("add", "ben-pasternak", "该币后来改名 Believe（代码 BELIEVE）；在 meme 分类里"),
    "NEIROETH-USDT-SWAP": ("add", None, "以太坊上另一个叫 Neiro 的狗狗币，OKX 用 NEIROETH 区分；CoinGecko 已删除它的条目，"
                                        "无法用外部分类验证。为了不只留下活下来的币，按 meme 纳入（唯一一个靠判断纳入的合约）"),
}
RELIST_GAP = 30 * DAY                                   # no funding for this long = delisted and listed again


def build_list() -> dict:
    """Write configs/meme_perps.json from the saved classification. No prices of the past are used."""
    df = pd.read_parquet(CG_DIR / "classified.parquet").set_index("inst")
    cat = json.loads((CG_DIR / f"category_{CATEGORY}.json").read_text())
    names = {c["id"]: c["name"] for c in cat["coins"]}
    fund = A.funding_table()
    keep = set(df.index[df["meme"]])
    for inst, (what, cg_id, _) in MANUAL.items():
        assert not df.loc[inst, "live"], f"{inst} is live: its coin is settled by price, not by hand"
        if what == "drop":
            assert inst in keep
            keep.discard(inst)
        else:
            assert inst not in keep and (cg_id is None or cg_id in names)
            keep.add(inst)
    contracts = []
    for inst in sorted(keep, key=lambda i: (int(df.loc[i, "first"]), i)):
        r = df.loc[inst]
        t = np.sort(fund.loc[fund["inst"] == inst, "time"].to_numpy())
        gaps = np.flatnonzero((np.diff(t) > RELIST_GAP) & (t[:-1] > int(pd.Timestamp("2022-01-17").value // 10**6)))
        first, note = int(r["first"]), None
        if len(gaps):                                   # keep the current listing; say what came before
            k = int(gaps[-1])
            note = (f"曾在 {pd.Timestamp(int(t[0]), unit='ms').date()} 上市、{pd.Timestamp(int(t[k]), unit='ms').date()} 下架"
                    f"（{(t[k] - t[0]) / DAY:.0f} 天），{pd.Timestamp(int(t[k + 1]), unit='ms').date()} 重新上市；按重新上市的日期算")
            first = int(t[k + 1])
        man = MANUAL.get(inst)
        contracts.append({
            "inst": inst, "base": r["base"], "first": first, "last": None if r["live"] else int(r["last"]),
            "bars": "rest" if r["live"] else "archive",
            "cg_id": man[1] if man else r["cg_id"], "cg_name": names.get(man[1]) if man else r["cg_name"],
            "how": "manual" if man else r["how"], "note": man[2] if man else note,
        })
    out = {
        "rule": "OKX USDT perp whose coin is in CoinGecko's category 'meme-token'. Live contract: the coin is the "
                "CoinGecko coin with the contract's ticker and price (within 5%). Stopped contract: the largest "
                "CoinGecko coin with its ticker, checked by hand.",
        "category_fetched": cat["fetched"], "category_coins": len(cat["coins"]),
        "perps_in_archive": int(len(df)), "archive_through": str(pd.Timestamp(int(df["last"].max()), unit="ms").date()),
        "dropped_by_hand": {k: v[2] for k, v in MANUAL.items() if v[0] == "drop"},
        "added_by_hand": {k: v[2] for k, v in MANUAL.items() if v[0] == "add"},
        "contracts": contracts,
    }
    LIST.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    return out


# ── the trial (registered before it was run) ─────────────────────────────
FAMILY = "dev-v7-meme"
NAME = "M1:meme_top10_long_flat"
START = int(pd.Timestamp("2024-01-01").value // 10**6)     # first decision
END = int(pd.Timestamp("2026-12-13").value // 10**6)       # exclusive: last decision 2026-12-12 00:00 UTC
CANDLES_FROM = int(pd.Timestamp("2023-09-01").value // 10**6)  # the archive is complete from here
TOP, MIN_AGE = 10, 180                                     # as T2b
BENCH = ["BTC-USDT-SWAP", "ETH-USDT-SWAP"]
PASS = {"sharpe": 0.7, "nw_t": 2.0, "alpha_t": 2.0, "max_dd": 0.30, "sharpe_cost2x": 0.5}


def load_list() -> pd.DataFrame:
    """The listed contracts that traded at any time the archive has candles for (two stopped in 2022)."""
    lst = pd.DataFrame(json.loads(LIST.read_text())["contracts"])
    return lst[lst["last"].isna() | (lst["last"] >= CANDLES_FROM)].reset_index(drop=True)


def _bars_path(inst: str, bars: str) -> Path:
    return (D.ROOT if bars == "rest" else A.ROOT) / "bars_1D" / f"{inst}.parquet"


def sync_data() -> dict:
    """Prices and funding of the listed contracts (and BTC, ETH) up to the last full UTC day."""
    from moneymachine.market.okx_rest import OkxRest

    rest, lst, notes = OkxRest(), load_list(), {}
    for inst in BENCH + [r.inst for r in lst.itertuples() if r.bars == "rest"]:
        D.sync_candles(rest, inst, "1Dutc", "bars_1D")
    (A.ROOT / "bars_1D").mkdir(parents=True, exist_ok=True)
    for r in lst.itertuples():
        if r.bars == "archive":
            res = A.sync_month_candles(r.inst, max(int(r.first), CANDLES_FROM), int(r.last))
            D.save_parquet(A.daily_bars(r.inst), _bars_path(r.inst, "archive"))
            notes[r.inst] = res["missing"]
    A.sync_funding_days(end=str(pd.Timestamp(END - DAY, unit="ms").date()))
    A.funding_table(refresh=True)
    return notes


def _frames(insts: list[str], bars: dict[str, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    px, vq = {}, {}
    for i in insts:
        d = pd.read_parquet(_bars_path(i, bars[i]))
        t = d["time"].astype("int64") + DAY                # close of the day ending at t
        px[i], vq[i] = pd.Series(d["close"].to_numpy(), index=t), pd.Series(d["vol_quote"].to_numpy(), index=t)
    return pd.DataFrame(px), pd.DataFrame(vq)


def _funding(insts: list[str], days: pd.Index) -> pd.DataFrame:
    from moneymachine.ml.trend import _daily_funding

    f = A.funding_table()
    f = f[f["inst"].isin(insts)]
    return _daily_funding(f.pivot(index="time", columns="inst", values="rate").reindex(columns=insts), days)


def inputs() -> dict:
    """T2b's construction (trend.inputs_t2) on the listed contracts: each day the 10 with the
    largest 30-day median volume among those listed for at least 180 days."""
    lst = load_list()
    insts = list(lst["inst"])
    px, vq = _frames(insts, dict(zip(lst["inst"], lst["bars"])))
    days = pd.Index(np.arange(START - 200 * DAY, END + DAY, DAY), dtype="int64")
    px, vq = px.reindex(index=days, columns=insts), vq.reindex(index=days, columns=insts)
    adv = vq.rolling(30, min_periods=20).median()
    listed = dict(zip(lst["inst"], lst["first"].astype("int64")))
    age_ok = pd.DataFrame({c: days >= listed[c] + MIN_AGE * DAY for c in insts}, index=days)
    ranked = adv.where(age_ok & px.notna()).rank(axis=1, ascending=False, method="first")
    uni = ranked <= TOP
    used = list(uni.columns[uni.loc[START:END].any()])
    return {"px": px[used], "adv": adv[used], "fund": _funding(used, days), "universe": uni[used], "n": TOP,
            "eligible": (age_ok & px.notna() & adv.notna()).loc[START:END - DAY].sum(axis=1)}


def bench_inputs() -> dict:
    """T1b on OKX's BTC and ETH perps over the same days (the reference for the alpha test)."""
    px, vq = _frames(BENCH, {i: "rest" for i in BENCH})
    days = pd.Index(np.arange(START - 200 * DAY, END + DAY, DAY), dtype="int64")
    px, vq = px.reindex(days), vq.reindex(days)
    return {"px": px, "adv": vq.rolling(30, min_periods=20).median(), "fund": _funding(BENCH, days),
            "universe": px.notna(), "n": 2}


def alpha(y: pd.Series, x: pd.Series) -> dict:
    """y on x: beta, annualised intercept and its Newey-West t (as in the 2026-12-13 review of T1b)."""
    from moneymachine.ml.exam import newey_west_t

    both = pd.concat([y, x], axis=1, join="inner").dropna()
    yv, xv = both.iloc[:, 0].to_numpy(), both.iloc[:, 1].to_numpy()
    beta = float(np.cov(yv, xv)[0, 1] / xv.var(ddof=1)) if xv.var() > 0 else 0.0
    a = yv - beta * xv
    return {"beta": beta, "alpha_ann": float(a.mean() * 365), "alpha_t": newey_west_t(a),
            "corr": float(np.corrcoef(yv, xv)[0, 1]) if xv.std() > 0 and yv.std() > 0 else float("nan")}


def verdict(m: dict) -> dict:
    """The six pass marks of the registration (section 5). All must hold."""
    return {
        "净 Sharpe ≥ 0.7": bool(m["sharpe"] >= PASS["sharpe"]),
        "净收益的 Newey-West t ≥ 2.0": bool(m["nw_t"] >= PASS["nw_t"]),
        "扣掉 T1b 能解释的部分后，超额收益 > 0 且 t ≥ 2.0": bool(m["alpha_ann"] > 0 and m["alpha_t"] >= PASS["alpha_t"]),
        "最大回撤 ≤ 30%": bool(m["max_dd"] <= PASS["max_dd"]),
        "交易成本翻倍后 Sharpe ≥ 0.5": bool(m["sharpe_cost2x"] >= PASS["sharpe_cost2x"]),
        "去掉任何一个币后，年化净收益仍 > 0": bool(m["worst_without_one"] > 0),
    }


def run() -> dict:
    """The one run. Records the trial and returns every number the result note reports."""
    from dataclasses import asdict, replace

    from moneymachine.ml import trend as T
    from moneymachine.ml.exam import newey_west_t
    from moneymachine.ml.portfolio import CostModel
    from moneymachine.ml.registry import Registry

    inp, bench = inputs(), bench_inputs()
    res = T.backtest(inp, long_only=True, start=START, end=END)
    d = res["daily"]
    m = T.metrics(res, bench["px"]["BTC-USDT-SWAP"])
    m["nw_t"] = newey_west_t(d["net"].to_numpy())
    m["sharpe_cost2x"] = T.metrics(T.backtest(inp, long_only=True, start=START, end=END,
                                              costs=replace(CostModel(), multiplier=2.0)), bench["px"]["BTC-USDT-SWAP"])["sharpe"]
    t1b = T.backtest(bench, long_only=True, start=START, end=END)["daily"]["net"]
    m.update(alpha(d["net"], t1b))
    m["t1b"] = {k: v for k, v in T.metrics({"daily": T.backtest(bench, long_only=True, start=START, end=END)["daily"],
                                             "missing_funding_days": 0}, bench["px"]["BTC-USDT-SWAP"]).items()
                if k in ("sharpe", "ann_return", "ann_vol", "max_dd")}
    # each coin's share: the same portfolio with that coin's target forced to zero
    without = {}
    for c in inp["px"].columns:
        u = inp["universe"].copy()
        u[c] = False
        without[c] = float(T.backtest({**inp, "universe": u}, long_only=True, start=START, end=END)["daily"]["net"].mean() * 365)
    m["without_one"] = without
    m["worst_without_one"] = min(without.values())
    m["worst_without_one_coin"] = min(without, key=without.get)
    # description only: holding the same 10 contracts at 1/10 each, funding paid, no trading cost
    uni = inp["universe"].reindex(d.index).fillna(False).astype(float)
    r = (inp["px"].shift(-1) / inp["px"] - 1).reindex(d.index).fillna(0.0)
    f = inp["fund"].reindex(index=d.index, columns=inp["px"].columns).fillna(0.0)
    hold = ((uni * (r - f)).sum(axis=1) / TOP)
    m["hold"] = {"ann_return": float(hold.mean() * 365), "ann_vol": float(hold.std(ddof=1) * np.sqrt(365)),
                 "sharpe": float(hold.mean() / hold.std(ddof=1) * np.sqrt(365)) if hold.std() > 0 else float("nan"),
                 "max_dd": float((1 - (1 + hold).cumprod() / (1 + hold).cumprod().cummax()).max())}
    m["eligible_min"], m["eligible_max"] = int(inp["eligible"].min()), int(inp["eligible"].max())
    m["contracts_used"] = list(inp["px"].columns)
    m["days_in_universe"] = {c: int(inp["universe"][c].loc[START:END - DAY].sum()) for c in inp["px"].columns}
    m["checks"] = verdict(m)
    m["passed"] = bool(all(m["checks"].values()))
    cfg = {"name": NAME, "strategy": "trend", "universe": "okx meme perps (configs/meme_perps.json), top 10 by volume",
           "long_only": True, "lookbacks": T.LOOKBACKS, "vol_target": T.VOL_TARGET, "band": T.BAND, "top": TOP,
           "min_age_days": MIN_AGE, "costs": asdict(CostModel()), "fee": T.FEE, "slippage": T.SLIP, "start": START,
           "end": END, "pass": PASS}
    flat = {k: v for k, v in m.items() if not isinstance(v, (dict, list)) or k == "by_year"}   # as other trials
    Registry().record(FAMILY, NAME, cfg, flat, d["net"])
    out = Path("runs/ml/meme_trial")
    out.mkdir(parents=True, exist_ok=True)
    d.to_parquet(out / "daily.parquet")
    (out / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=1, default=float))
    return m
