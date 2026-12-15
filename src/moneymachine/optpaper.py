"""Conditional short puts, forward paper book at live OKX quotes (research/2026-12-15_有条件卖看跌前向登记.md).

Public data only, no keys, no orders. Run hourly:
  - every Friday after the 08:00 UTC expiry: settle expired puts at OKX's delivery price, log the 1-sd put's
    quotes for both coins, and sell next Friday's put per coin when trend is long AND DVOL >= its 90-day mean;
  - once a day after 00:00 UTC: mark the book at OKX mark prices and write one row.

    python -m moneymachine.optpaper run-once | status
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import math
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from moneymachine.ml import trend as T

log = logging.getLogger(__name__)

OKX = "https://www.okx.com"
DERIBIT = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
DIR = Path("runs/paper/optput")
COINS = {"BTC": {"fam": "BTC-USD", "perp": "BTC-USDT-SWAP"}, "ETH": {"fam": "ETH-USD", "perp": "ETH-USDT-SWAP"}}
CAPITAL = 10_000.0
DAY = 86_400_000
LOOKBACK = 90
FEE, FEE_CAP, EX_FEE, CONV = 0.0003, 0.125, 0.0002, 0.0010
ROLL_DELAY_MIN = 10                      # minutes after 08:00 UTC Friday before settling and selling


# ── public data ──────────────────────────────────────────────────────────
def _get(http: httpx.Client, url: str, params: dict | None = None) -> dict:
    for k in range(4):
        try:
            r = http.get(url, params=params, timeout=30)
            j = r.json()
            if r.status_code == 200:
                return j
        except (httpx.HTTPError, ValueError):
            pass
        time.sleep(2 * (k + 1))
    raise RuntimeError(f"public data unavailable: {url}")


def okx(http, path, **params) -> list:
    j = _get(http, OKX + path, params)
    if str(j.get("code")) != "0":
        raise RuntimeError(f"OKX {path}: {j.get('code')} {j.get('msg')}")
    return j["data"]


def daily_closes(http, now_ms: int) -> pd.DataFrame:
    """Perp daily closes indexed like the backtest: value at t = close of the UTC day ending at t."""
    out = {}
    for c, m in COINS.items():
        rows, after = [], None
        for _ in range(3):
            p = {"instId": m["perp"], "bar": "1Dutc", "limit": 100}
            if after:
                p["after"] = after
            d = okx(http, "/api/v5/market/history-candles", **p)
            if not d:
                break
            rows += d
            after = d[-1][0]
        s = pd.Series({int(r[0]) + DAY: float(r[4]) for r in rows if r[8] == "1"}).sort_index()
        out[c] = s[s.index <= now_ms]
    return pd.DataFrame(out).dropna()


def dvol(http, coin: str, now_ms: int) -> pd.Series:
    j = _get(http, DERIBIT, {"currency": coin, "start_timestamp": now_ms - 200 * DAY, "end_timestamp": now_ms,
                             "resolution": "1D"})
    s = pd.Series({int(r[0]) + DAY: float(r[4]) / 100 for r in j["result"]["data"]}).sort_index()
    return s[s.index <= now_ms]


def conditions(px: pd.DataFrame, iv: dict[str, pd.Series]) -> dict:
    tgt = T.target_weights(px, 2, True, px.notna())
    t = int(px.index[-1])
    out = {"t_close": t}
    for c in COINS:
        s = iv[c]
        cur, mean = float(s.iloc[-1]), float(s.iloc[:-1].tail(LOOKBACK).mean())
        out[c] = {"trend_w": round(float(tgt.loc[t, c]), 4), "dvol": cur, "dvol_mean90": mean,
                  "sell": bool(tgt.loc[t, c] > 0 and cur >= mean)}
    return out


def chain(http, coin: str) -> pd.DataFrame:
    fam = COINS[coin]["fam"]
    ins = pd.DataFrame(okx(http, "/api/v5/public/instruments", instType="OPTION", instFamily=fam))
    ins = ins[~ins["instId"].str.contains("_UM") & (ins["optType"] == "P")]
    tk = pd.DataFrame(okx(http, "/api/v5/market/tickers", instType="OPTION", instFamily=fam))[["instId", "bidPx", "askPx"]]
    mk = pd.DataFrame(okx(http, "/api/v5/public/mark-price", instType="OPTION", instFamily=fam))[["instId", "markPx"]]
    df = ins.merge(tk, on="instId", how="left").merge(mk, on="instId", how="left")
    for col in ("stk", "ctMult", "bidPx", "askPx", "markPx"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["expTime"] = df["expTime"].astype("int64")
    return df


def index_px(http, coin: str) -> float:
    return float(okx(http, "/api/v5/market/index-tickers", instId=COINS[coin]["fam"])[0]["idxPx"])


def settlement(http, coin: str, inst: str) -> float | None:
    for row in okx(http, "/api/v5/public/delivery-exercise-history", instType="OPTION", instFamily=COINS[coin]["fam"]):
        for d in row.get("details", []):
            if d.get("insId") == inst and d.get("px"):
                return float(d["px"])
    return None


def lender_rate(http) -> float:
    try:
        return float(okx(http, "/api/v5/finance/savings/lending-rate-history", ccy="USDT", limit=1)[0]["rate"])
    except Exception:                        # noqa: BLE001 - ledger-only extra, never blocks the book
        return 0.0


# ── the book ─────────────────────────────────────────────────────────────
def fridays_0800(now: dt.datetime) -> int:
    """Most recent Friday 08:00 UTC at or before now, in ms."""
    d = now - dt.timedelta(days=(now.weekday() - 4) % 7)
    f = d.replace(hour=8, minute=0, second=0, microsecond=0)
    if f > now:
        f -= dt.timedelta(days=7)
    return int(f.timestamp() * 1000)


def bs_put(S, K, tau, sig):
    if tau <= 0 or sig <= 0:
        return max(K - S, 0.0)
    d1 = (math.log(S / K) + 0.5 * sig * sig * tau) / (sig * math.sqrt(tau))
    n = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))  # noqa: E731
    return K * n(-(d1 - sig * math.sqrt(tau))) - S * n(-d1)


class Book:
    def __init__(self, root: Path | None = None):
        self.root = root or DIR
        self.f = self.root / "state.json"
        self.s = json.loads(self.f.read_text()) if self.f.exists() else {
            "cash": CAPITAL, "positions": [], "last_roll": 0, "last_mark_day": 0, "lend_accrued": 0.0,
            "started": int(time.time() * 1000)}

    def save(self):
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.f.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.s, indent=1))
        tmp.replace(self.f)

    def event(self, kind: str, **kw):
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / "events.jsonl").open("a") as f:
            f.write(json.dumps({"ts": int(time.time() * 1000), "kind": kind, **kw}) + "\n")

    def settle(self, http, now_ms: int):
        keep = []
        for p in self.s["positions"]:
            if p["expiry"] > now_ms:
                keep.append(p)
                continue
            S = settlement(http, p["coin"], p["instId"])
            src = "delivery"
            if S is None:
                S, src = index_px(http, p["coin"]), "index_fallback"
            pay = p["q"] * max(p["K"] - S, 0.0)
            fee = min(EX_FEE * p["q"] * S, FEE_CAP * pay) if pay > 0 else 0.0
            self.s["cash"] -= pay + fee + CONV * pay
            self.event("settled", instId=p["instId"], settle_px=S, source=src, payout=pay, fee=fee)
        self.s["positions"] = keep

    def roll(self, http, now: dt.datetime) -> dict:
        now_ms = int(now.timestamp() * 1000)
        self.settle(http, now_ms)
        px = daily_closes(http, now_ms)
        iv = {c: dvol(http, c, now_ms) for c in COINS}
        cond = conditions(px, iv)
        eq = self.s["cash"]
        out = {"conditions": cond, "quotes": {}, "sold": []}
        target_exp = fridays_0800(now) + 7 * DAY
        for c in COINS:
            ch = chain(http, c)
            ch = ch[ch["expTime"] == target_exp]
            S = index_px(http, c)
            sig = cond[c]["dvol"]
            Kt = S * (1 - sig * math.sqrt(7 / 365))
            below = ch[ch["stk"] <= Kt].sort_values("stk")
            if below.empty:
                self.event("no_strike", coin=c, target_strike=Kt)
                continue
            o = below.iloc[-1]
            q_bt = (eq / 2) / Kt
            quote = {"instId": o["instId"], "K": float(o["stk"]), "K_target": Kt, "index": S,
                     "bid_btc": None if pd.isna(o["bidPx"]) else float(o["bidPx"]),
                     "ask_btc": None if pd.isna(o["askPx"]) else float(o["askPx"]),
                     "mark_btc": None if pd.isna(o["markPx"]) else float(o["markPx"]),
                     "backtest_premium_usd": q_bt * 0.95 * bs_put(S, Kt, 7 / 365, sig)}
            if quote["bid_btc"] and quote["mark_btc"]:
                quote["bid_over_mark"] = quote["bid_btc"] / quote["mark_btc"]
            out["quotes"][c] = quote
            if not cond[c]["sell"]:
                continue
            if not quote["bid_btc"]:
                self.event("no_bid", coin=c, instId=o["instId"])
                continue
            unit = float(o["ctMult"])
            q = math.floor((eq / 2) / float(o["stk"]) / unit) * unit
            if q <= 0:
                continue
            prem = q * quote["bid_btc"] * S
            fee = min(FEE * q * S, FEE_CAP * prem)
            self.s["cash"] += prem - fee - CONV * prem
            pos = {"coin": c, "instId": o["instId"], "K": float(o["stk"]), "q": q, "expiry": int(o["expTime"]),
                   "premium_usd": prem, "fee": fee, "sold_at": now_ms, "index_at_sale": S}
            self.s["positions"].append(pos)
            out["sold"].append(pos)
        self.s["last_roll"] = fridays_0800(now)
        self.event("roll", **out)
        return out

    def mark(self, http, now: dt.datetime) -> dict:
        now_ms = int(now.timestamp() * 1000)
        liab = 0.0
        for p in self.s["positions"]:
            mk = okx(http, "/api/v5/public/mark-price", instType="OPTION", instId=p["instId"])
            S = index_px(http, p["coin"])
            liab += p["q"] * float(mk[0]["markPx"]) * S if mk else p["q"] * max(p["K"] - S, 0.0)
        used = sum(p["q"] * p["K"] for p in self.s["positions"])
        idle = max(0.0, self.s["cash"] - used)
        self.s["lend_accrued"] += idle * lender_rate(http) / 365
        row = {"day": now.strftime("%Y-%m-%d"), "equity": self.s["cash"] - liab, "cash": self.s["cash"],
               "liability": liab, "open": len(self.s["positions"]), "lend_accrued": self.s["lend_accrued"]}
        f = self.root / "daily.csv"
        new = not f.exists()
        with f.open("a") as fh:
            if new:
                fh.write(",".join(row) + "\n")
            fh.write(",".join(str(v) for v in row.values()) + "\n")
        self.s["last_mark_day"] = int(now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000)
        return row


def run_once(now: dt.datetime | None = None) -> str:
    now = now or dt.datetime.now(dt.timezone.utc)
    b = Book()
    did = []
    with httpx.Client(headers={"User-Agent": "research-client/1.0"}) as http:
        fri = fridays_0800(now)
        if now.timestamp() * 1000 >= fri + ROLL_DELAY_MIN * 60_000 and b.s["last_roll"] < fri and fri >= b.s["started"]:
            b.roll(http, now)
            did.append("roll")
        today = int(now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000)
        if b.s["last_mark_day"] < today:
            b.mark(http, now)
            did.append("mark")
    b.save()
    return ",".join(did) or "idle"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "run-once":
        print(run_once())
    elif cmd == "status":
        print(json.dumps(Book().s, indent=1))
    else:
        print(__doc__)
