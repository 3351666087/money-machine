"""LLM daily trading trial (registered 2026-12-15, research/2026-12-15_LLM每日决策试验登记.md).

DeepSeek flash decides BTC and ETH perpetual positions once a day at 00:00 UTC, 2025-04-01 → 2026-12-12 (after
the model's knowledge cutoff). Two arms with identical prompts except the news:
  L1 news     market numbers + its own last 7 decisions and their results + the previous UTC day's headlines
  L0 numbers  the same without headlines
Benchmarks on the same days and the same cost model: the trend rule long/short on perps (T1a's rule), the trend
rule long-only, holding half BTC half ETH.

    python -m moneymachine.ml.llm_daily run
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import threading
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from moneymachine.ml import multi as M
from moneymachine.ml import trend as T

log = logging.getLogger(__name__)

FAMILY = "dev-v9-llm-daily"
START = M.LLM_START                                   # 2025-04-01
END = M.END                                           # exclusive: last decision 2026-12-12
DAY = M.DAY
MODEL = "deepseek-flash"
MAX_TOKENS = 6000
ARMS = ("L1_news", "L0_numbers")
MAX_W = 0.5
N_HEAD = 40
N_REFLECT = 7
OUT = Path("runs/ml/llm_daily")
CACHE = OUT / "cache.jsonl"
MIN_BALANCE_CNY = 10.0
PASS = {"sharpe": 0.7, "nw_t": 2.0, "max_dd": 0.30, "vs_trend_t": 2.0}

SYSTEM = ("You trade a BTC and ETH perpetual-futures book once a day at 00:00 UTC and set the target positions "
          "for the next 24 hours. Answer with JSON only: {\"BTC\": number, \"ETH\": number, \"reason\": \"one "
          "sentence\"}. Each position is a fraction of equity from -0.5 (short) to 0.5 (long); |BTC| + |ETH| at most "
          "1; 0 means flat (the money stays in USDT). Trading costs about 0.08% of the amount traded; longs pay and "
          "shorts receive the funding rate. Aim for the highest long-run growth of capital, judged by realised "
          "risk-adjusted return after costs.")

_lock = threading.Lock()


# ── inputs ───────────────────────────────────────────────────────────────
def load_news() -> pd.DataFrame:
    # registration §7 (2026-12-15): headlines from archived RSS feeds; GDELT refused almost every request
    from moneymachine.ml.news_wayback import PATH

    n = pd.read_parquet(PATH)
    n = n[n["title"].str.len() > 0].drop_duplicates(["day", "title"])
    return n.sort_values(["day", "seendate"], ascending=[True, False])


def headlines(news: pd.DataFrame, t: int) -> list[str]:
    """Headlines published during the UTC day before the decision (all strictly before t), newest first."""
    day = pd.Timestamp(t - DAY, unit="ms", tz="UTC").strftime("%Y%m%d")
    x = news[news["day"] == day].head(N_HEAD)
    return [f"[{dom}] {title}" for dom, title in zip(x["domain"], x["title"])]


def state(d: dict, t: int, pos: dict, history: list[dict], news: pd.DataFrame | None) -> dict:
    """Everything known at t (00:00 UTC): closes up to t, funding settled before t, own decisions before t."""
    px, iv = d["px"], d["dvol"]
    out = {"date_utc": pd.Timestamp(t, unit="ms", tz="UTC").strftime("%Y-%m-%d"), "market": {},
           "position_now": {k: round(v, 3) for k, v in pos.items()}}
    for c in M.COINS:
        p = px[c].loc[:t]
        lr = np.log(p).diff()
        out["market"][c] = {
            "price": round(float(p.iloc[-1]), 2),
            **{f"return_{k}d_pct": round(100 * (p.iloc[-1] / p.iloc[-1 - k] - 1), 2) for k in (1, 7, 30, 60, 120)},
            "realised_vol_30d_pct": round(100 * float(lr.tail(30).std() * np.sqrt(365)), 1),
            "implied_vol_pct": round(100 * float(iv[c].loc[:t].iloc[-1]), 1),
            "funding_7d_annualised_pct": round(100 * float(d["fund"][c].loc[:t - DAY].tail(7).mean() * 365), 1),
        }
    out["your_recent_decisions"] = history[-N_REFLECT:]
    if news is not None:
        out["headlines_previous_day"] = headlines(news, t)
    return out


# ── the model ────────────────────────────────────────────────────────────
def parse(text: str) -> dict:
    from moneymachine.llm.client import extract_json

    try:
        j = extract_json(text)
        w = {c: float(j.get(c, 0.0)) for c in M.COINS}
        if any(not np.isfinite(v) or abs(v) > MAX_W + 1e-9 for v in w.values()) or sum(abs(v) for v in w.values()) > 1 + 1e-6:
            return {"ok": False, "error": f"out of bounds {w}"}
        return {"ok": True, "weights": w, "reason": str(j.get("reason", ""))[:300]}
    except Exception as e:                       # noqa: BLE001
        return {"ok": False, "error": f"unparsable: {type(e).__name__}"}


def _cache() -> dict[str, dict]:
    if not CACHE.exists():
        return {}
    out = {}
    with CACHE.open() as f:
        for line in f:
            j = json.loads(line)
            out[j["key"]] = j
    return out


def ask(st: dict, http: httpx.Client, cache: dict) -> dict:
    prompt = json.dumps(st, separators=(",", ":"), ensure_ascii=False)
    key = hashlib.sha256(f"{MODEL}|{SYSTEM}|{prompt}|{MAX_TOKENS}".encode()).hexdigest()
    if key in cache:
        return cache[key]
    rec = {"key": key, "ok": False, "weights": None, "reason": "", "error": "", "tokens": 0}
    try:
        r = http.post(M.DS_URL, headers={"Authorization": f"Bearer {os.environ['MM_DEEPSEEK_API_KEY']}"}, json={
            "model": MODEL, "temperature": 0, "max_tokens": MAX_TOKENS, "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]})
        j = r.json()
        rec["tokens"] = int(j.get("usage", {}).get("total_tokens", 0))
        rec["finish"] = j["choices"][0].get("finish_reason", "")
        rec.update(parse(j["choices"][0]["message"]["content"] or ""))
    except Exception as e:                       # noqa: BLE001 - a failure keeps yesterday's positions
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
    with _lock:
        OUT.mkdir(parents=True, exist_ok=True)
        with CACHE.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    cache[key] = rec
    return rec


def balance_cny() -> float:
    r = httpx.get("https://api.deepseek.com/user/balance", timeout=30,
                  headers={"Authorization": f"Bearer {os.environ['MM_DEEPSEEK_API_KEY']}"}).json()
    return float(next(x["total_balance"] for x in r["balance_infos"] if x["currency"] == "CNY"))


# ── execution (same loop and costs as multi.trend_path, perps with funding) ──
def execute(d: dict, W: pd.DataFrame, k: float = 1.0) -> pd.DataFrame:
    """W: target weights per decision day (rows t, columns coins). Positions drift between decisions."""
    from moneymachine.ml.portfolio import CostModel

    px, costs = d["px"], CostModel(multiplier=k)
    r_fwd = (px.shift(-1) / px - 1).fillna(0.0)
    fund = d["fund"].reindex(index=px.index, columns=px.columns).fillna(0.0)
    hs = np.clip(costs.hs_a * (1e8 / d["adv"].clip(lower=1.0)) ** costs.hs_b, costs.hs_min, costs.hs_max)
    w = pd.Series(0.0, index=px.columns)
    rows = []
    for t in W.index:
        new = W.loc[t].reindex(px.columns).fillna(0.0)
        cost = float(((new - w).abs() * (M.PERP_TAKER + hs.loc[t].fillna(costs.hs_max) + T.SLIP)).sum()) * costs.multiplier
        gross, fpay = float((new * r_fwd.loc[t]).sum()), float(-(new * fund.loc[t]).sum())
        net = gross + fpay - cost
        rows.append((int(t), net, float(new.abs().sum()), cost, fpay))
        w = new * (1 + r_fwd.loc[t]) / (1 + net) if 1 + net > 0 else new * 0
    return pd.DataFrame(rows, columns=["t", "net", "gross_exp", "cost", "funding"]).set_index("t")


def run_arm(d: dict, arm: str, news: pd.DataFrame, http: httpx.Client, cache: dict) -> tuple[pd.DataFrame, list[dict]]:
    days = M.window(d["days"], START, END)
    r_fwd = (d["px"].shift(-1) / d["px"] - 1).fillna(0.0)
    pos = {c: 0.0 for c in M.COINS}
    history, logs, W = [], [], []
    for i, t in enumerate(days):
        st = state(d, int(t), pos, history, news if arm == "L1_news" else None)
        rec = ask(st, http, cache)
        if rec["ok"]:
            pos = dict(rec["weights"])
        W.append(pd.Series(pos, name=int(t)))
        book = float(sum(pos[c] * r_fwd.loc[t, c] for c in M.COINS))          # known only after t+1
        logs.append({"t": int(t), "ok": rec["ok"], "weights": dict(pos), "reason": rec.get("reason", ""),
                     "error": rec.get("error", ""), "tokens": rec.get("tokens", 0), "n_news": len(st.get("headlines_previous_day", []))})
        history.append({"date_utc": st["date_utc"], "BTC": round(pos["BTC"], 3), "ETH": round(pos["ETH"], 3),
                        "next_day_book_return_pct": round(100 * book, 2)})
        if (i + 1) % 50 == 0:
            log.info("%s: %d/%d decisions, %d failed", arm, i + 1, len(days), sum(not x["ok"] for x in logs))
    return pd.DataFrame(W), logs


def run() -> dict:
    from moneymachine.config import load_env_file
    from moneymachine.ml.exam import newey_west_t
    from moneymachine.ml.registry import Registry

    load_env_file()
    OUT.mkdir(parents=True, exist_ok=True)
    d, news = M.load(), load_news()
    bal0 = balance_cny()
    if bal0 < MIN_BALANCE_CNY:
        raise SystemExit(f"DeepSeek balance {bal0} CNY is below {MIN_BALANCE_CNY}")
    cache = _cache()
    res: dict = {"balance_before_cny": bal0, "arms": {}, "bench": {}}
    series, Ws = {}, {}

    def one(arm):
        with httpx.Client(timeout=300) as http:
            Ws[arm], logs = run_arm(d, arm, news, http, cache)
        with (OUT / f"{arm}.jsonl").open("w") as f:
            for x in logs:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        res["arms"][arm] = {"decisions": len(logs), "failures": sum(not x["ok"] for x in logs),
                            "tokens": sum(x["tokens"] for x in logs),
                            "mean_news": float(np.mean([x["n_news"] for x in logs]))}

    th = [threading.Thread(target=one, args=(a,)) for a in ARMS]
    for x in th:
        x.start()
    for x in th:
        x.join()
    days = M.window(d["days"], START, END)
    trend_ls, _ = M.trend_path(d, start=START, end=END, long_only=False, fee=M.PERP_TAKER, funding=True)
    trend_lo, _ = M.trend_path(d, start=START, end=END, long_only=True, fee=M.PERP_TAKER, funding=True)
    hold = execute(d, pd.DataFrame({c: 0.5 for c in M.COINS}, index=days))
    bench = {"trend_long_short": trend_ls["net"], "trend_long_only": trend_lo["net"], "hold": hold["net"]}
    for n, r in bench.items():
        res["bench"][n] = M.stats(r)
    for arm in ARMS:
        ex = execute(d, Ws[arm])
        r = ex["net"]
        m = M.stats(r)
        m["cost_ann"] = float(ex["cost"].mean() * 365)
        m["avg_gross"] = float(ex["gross_exp"].mean())
        m["turnover_ann"] = float(Ws[arm].diff().abs().sum(axis=1).mean() * 365)
        m["sharpe_cost2x"] = M.stats(execute(d, Ws[arm], k=2.0)["net"])["sharpe"]
        diff = r - bench["trend_long_short"].reindex(r.index)
        m["vs_trend_ann"], m["vs_trend_t"] = float(diff.mean() * 365), newey_west_t(diff.to_numpy())
        m["pass"] = {"sharpe": m["sharpe"] >= PASS["sharpe"], "nw_t": m["nw_t"] >= PASS["nw_t"],
                     "max_dd": m["max_dd"] <= PASS["max_dd"],
                     "vs_trend": m["vs_trend_ann"] > 0 and m["vs_trend_t"] >= PASS["vs_trend_t"]}
        m["passed"] = all(m["pass"].values())
        res["arms"][arm].update(m)
        series[arm] = r
    nv = series["L1_news"] - series["L0_numbers"]
    res["news_value_ann"], res["news_value_t"] = float(nv.mean() * 365), newey_west_t(nv.to_numpy())
    res["balance_after_cny"] = balance_cny()
    pd.DataFrame({**series, **bench}).to_parquet(OUT / "daily.parquet")
    (OUT / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    reg = Registry()
    for arm in ARMS:
        m = res["arms"][arm]
        # the arm is part of the config: the registry keys trials by config hash, and without it L0 replaced L1
        reg.record(FAMILY, arm, {"arm": arm, "model": MODEL, "start": START, "end": END, "max_tokens": MAX_TOKENS},
                   {k: v for k, v in m.items() if not isinstance(v, dict)} | {"by_year": m["by_year"]}, series[arm])
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if (sys.argv[1] if len(sys.argv) > 1 else "") == "prefill" and len(sys.argv) > 2 and sys.argv[2] in ARMS:
        # one arm's answers go into the cache (on another machine if need be); 'run' replays them unchanged
        from moneymachine.config import load_env_file

        load_env_file()
        if balance_cny() < MIN_BALANCE_CNY:
            raise SystemExit("DeepSeek balance too low")
        arm = sys.argv[2]
        with httpx.Client(timeout=300) as http:
            _, logs = run_arm(M.load(), arm, load_news() if arm == "L1_news" else None, http, _cache())
        print(len(logs), "decisions,", sum(not x["ok"] for x in logs), "failed")
    elif (sys.argv[1] if len(sys.argv) > 1 else "") == "run":
        out = run()
        print(json.dumps({a: {k: out["arms"][a].get(k) for k in ("ann", "sharpe", "nw_t", "max_dd", "vs_trend_t", "passed")}
                          for a in ARMS} | {"news_value_t": out["news_value_t"]}, indent=1, default=float))
    else:
        print(__doc__)
