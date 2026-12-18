"""Which positions does OKX charge funding on? A probe on the DEMO account around one settlement.

OKX's help pages disagree: "hold a position at the settlement timestamp" (FAQ, 2026-12-16) versus "the point of
fee assessment ... may take up to a minute; a position opened at 00:00:20 could still be subject to the fee"
(mechanism page, 2026-10-28). Demo bills show funding booked 0.25-0.9 s after T, contract by contract. This probe
opens and closes ~$10 positions around T and reads which ones got a funding bill:

  HOLD          open T-60 s, close T+90 s       control: always billed; the bill time = when the contract ran
  CLOSE_BEFORE  open T-60 s, close T-5 s        control: never billed
  CLOSE_AFTER   open T-60 s, close T+50 ms      billed -> the snapshot is at T; not billed -> at processing time
  OPEN_AFTER    open T+50 ms, close T+90 s      billed -> the snapshot is at processing time; not billed -> at T
  OPEN_LATE     open T+1.5 s, close T+90 s

Every request carries x-simulated-trading: 1, so a real-money key would be refused: this cannot trade real money.
Uses the demo key in the server's .env (MM_REAL_*), never BTC or ETH (the combination trial's instruments).

  python -m moneymachine.mslab.probe_settlement_demo --t 2026-12-18T20:00 --out DIR [--test]
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import hmac
import json
import os
import statistics
import time
from urllib.parse import urlencode

import httpx

BASE = "https://www.okx.com"
ENV = "/opt/money-machine/app/.env"
MAX_USD = 15.0
PLAN = [  # group, instrument, size in contracts, open (ms vs T), close (ms vs T)
    ("HOLD", "ETC-USDT-SWAP", "0.2", -60_000, 90_000),
    ("HOLD", "AVAX-USDT-SWAP", "1.5", -60_000, 90_000),
    ("CLOSE_BEFORE", "FIL-USDT-SWAP", "200", -60_000, -5_000),
    ("CLOSE_AFTER", "ARB-USDT-SWAP", "10", -60_000, 50),
    ("CLOSE_AFTER", "CL-USDT-SWAP", "1", -60_000, 50),
    ("OPEN_AFTER", "AI16Z-USDT-SWAP", "15", 50, 90_000),
    ("OPEN_AFTER", "NOT-USDT-SWAP", "300", 50, 90_000),
    ("OPEN_LATE", "SHIB-USDT-SWAP", "3", 1_500, 90_000),
]
TEST_PLAN = [("HOLD", "ETC-USDT-SWAP", "0.2", -8_000, 50), ("OPEN_AFTER", "AVAX-USDT-SWAP", "1.5", 50, 4_000)]


def load_env(path: str) -> dict[str, str]:
    env = {}
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


class Demo:
    def __init__(self, env: dict[str, str]):
        self._k, self._s, self._p = env["MM_REAL_API_KEY"], env["MM_REAL_SECRET_KEY"], env["MM_REAL_PASSPHRASE"]
        self.c = httpx.Client(timeout=10, transport=httpx.HTTPTransport(local_address="0.0.0.0"))

    def __repr__(self) -> str:
        return "Demo(<credentials hidden>)"

    def req(self, method: str, path: str, params: dict | None = None, body=None) -> dict:
        q = ("?" + urlencode(params)) if params else ""
        payload = json.dumps(body, separators=(",", ":")) if body is not None else ""
        ts = dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        sig = base64.b64encode(hmac.new(self._s.encode(), f"{ts}{method}{path}{q}{payload}".encode(),
                                        hashlib.sha256).digest()).decode()
        h = {"OK-ACCESS-KEY": self._k, "OK-ACCESS-SIGN": sig, "OK-ACCESS-TIMESTAMP": ts,
             "OK-ACCESS-PASSPHRASE": self._p, "Content-Type": "application/json", "x-simulated-trading": "1"}
        j = self.c.request(method, BASE + path + q, headers=h, content=payload or None).json()
        if isinstance(j.get("msg"), str):
            j["msg"] = j["msg"].replace(self._k, "<key>")
        return j

    def pub(self, path: str, params: dict) -> dict:
        return self.c.get(BASE + path, params=params, headers={"x-simulated-trading": "1"}).json()


def now_ms() -> float:
    return time.time() * 1000


def offset_ms(d: Demo) -> float:
    """OKX clock minus ours, from the fastest of 10 round trips."""
    best = None
    for _ in range(10):
        t0 = now_ms()
        s = int(d.pub("/api/v5/public/time", {})["data"][0]["ts"])
        t1 = now_ms()
        if best is None or t1 - t0 < best[0]:
            best = (t1 - t0, s - (t0 + t1) / 2)
        time.sleep(0.1)
    return best[1]


def wait_okx(t_okx: float, off: float, d: Demo | None = None) -> None:
    target = t_okx - off                      # our clock
    if d is not None and target - now_ms() > 2500:
        time.sleep(max(0.0, (target - now_ms() - 2000) / 1000))
        d.pub("/api/v5/public/time", {})      # keep the connection warm
    while target - now_ms() > 30:
        time.sleep(0.01)
    while now_ms() < target:
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t", help="settlement time UTC, e.g. 2026-12-18T20:00")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", action="store_true", help="dry run of the order path 20 s from now, no settlement")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log_path = os.path.join(a.out, f"probe_{'test' if a.test else a.t.replace(':', '')}.jsonl")
    logf = open(log_path, "a")

    def log(kind: str, **kw):
        rec = {"kind": kind, "t_local": round(now_ms(), 1), **kw}
        logf.write(json.dumps(rec) + "\n"); logf.flush()
        print(json.dumps(rec)[:400], flush=True)

    d = Demo(load_env(ENV))
    plan = TEST_PLAN if a.test else PLAN
    off = offset_ms(d)
    T = (int(now_ms() + off) // 1000 + 20) * 1000 if a.test else int(dt.datetime.fromisoformat(a.t).replace(
        tzinfo=dt.timezone.utc).timestamp() * 1000)
    log("start", T=T, okx_minus_local_ms=round(off, 2), test=a.test)
    cfg = d.req("GET", "/api/v5/account/config")["data"][0]
    if cfg.get("posMode") != "net_mode":
        log("abort", why=f"posMode {cfg.get('posMode')}")
        return
    held = {p["instId"]: p["pos"] for p in d.req("GET", "/api/v5/account/positions", {"instType": "SWAP"})["data"]
            if float(p.get("pos") or 0) != 0}
    legs = []
    for grp, inst, sz, t_open, t_close in plan:
        assert not inst.startswith(("BTC-", "ETH-"))
        if inst in held:
            log("skip", inst=inst, why=f"already holds {held[inst]}")
            continue
        ins = d.pub("/api/v5/public/instruments", {"instType": "SWAP", "instId": inst})["data"][0]
        tk = d.pub("/api/v5/market/ticker", {"instId": inst})["data"][0]
        fr = d.pub("/api/v5/public/funding-rate", {"instId": inst})["data"][0]
        usd = float(sz) * float(ins["ctVal"]) * float(tk["last"])
        rate = float(fr["fundingRate"])
        if usd > MAX_USD or rate == 0 or not (tk.get("bidPx") and tk.get("askPx")):
            log("skip", inst=inst, why=f"usd {usd:.2f} rate {rate} bid {tk.get('bidPx')} ask {tk.get('askPx')}")
            continue
        if not a.test and int(fr["fundingTime"]) != T:
            log("skip", inst=inst, why=f"funding time {fr['fundingTime']} is not T")
            continue
        recv = "sell" if rate > 0 else "buy"
        side = recv if grp in ("HOLD", "CLOSE_BEFORE", "CLOSE_AFTER") else ("buy" if recv == "sell" else "sell")
        legs.append({"grp": grp, "inst": inst, "sz": sz, "side": side, "rate": rate, "usd": round(usd, 2),
                     "t_open": T + t_open, "t_close": T + t_close, "filled": None})
    log("plan", legs=legs)
    acts = sorted({x["t_open"] for x in legs} | {x["t_close"] for x in legs})
    n = 0
    for t_act in acts:
        orders, who = [], []
        for x in legs:
            if x["t_open"] == t_act:
                n += 1
                orders.append({"instId": x["inst"], "tdMode": "cross", "side": x["side"], "ordType": "market",
                               "sz": x["sz"], "clOrdId": f"fxo{n}{T // 1000 % 100000}"})
                who.append((x, "open"))
            if x["t_close"] == t_act and x["filled"]:
                n += 1
                orders.append({"instId": x["inst"], "tdMode": "cross", "side": "buy" if x["side"] == "sell" else "sell",
                               "ordType": "market", "sz": x["filled"], "reduceOnly": True,
                               "clOrdId": f"fxc{n}{T // 1000 % 100000}"})
                who.append((x, "close"))
        if not orders:
            continue
        wait_okx(t_act, off, d)
        t0 = now_ms()
        r = d.req("POST", "/api/v5/trade/batch-orders", body=orders)
        t1 = now_ms()
        log("batch", t_rel_ms=t_act - T, sent_okx_rel_ms=round(t0 + off - T, 1), rtt_ms=round(t1 - t0, 1),
            code=r.get("code"), msg=r.get("msg"),
            res=[{"inst": o["instId"], "ordId": z.get("ordId"), "sCode": z.get("sCode"), "sMsg": z.get("sMsg")}
                 for o, z in zip(orders, r.get("data") or [{}] * len(orders))])
        for (x, what), z in zip(who, r.get("data") or []):
            x[f"{what}_ordId"] = z.get("ordId") if z.get("sCode") == "0" else None
        if any(w == "open" for _, w in who):
            time.sleep(0.3)
            for x, what in who:
                if what == "open" and x.get("open_ordId"):
                    o = d.req("GET", "/api/v5/trade/order", {"instId": x["inst"], "ordId": x["open_ordId"]})["data"][0]
                    x["filled"] = o["accFillSz"] if float(o.get("accFillSz") or 0) > 0 else None
    time.sleep(5 if a.test else 45)
    rows = []
    for x in legs:
        rec = {"grp": x["grp"], "inst": x["inst"], "side": x["side"], "rate_%": round(x["rate"] * 100, 4), "usd": x["usd"]}
        for what in ("open", "close"):
            oid = x.get(f"{what}_ordId")
            if oid:
                o = d.req("GET", "/api/v5/trade/order", {"instId": x["inst"], "ordId": oid})["data"][0]
                ft = int(o.get("fillTime") or 0)
                rec[f"{what}_fill_ms_vs_T"] = ft - T if ft else None
                rec[f"{what}_px"] = o.get("avgPx")
                rec[f"{what}_state"] = o.get("state")
        rows.append(rec)
    bills = d.req("GET", "/api/v5/account/bills", {"instType": "SWAP", "type": "8", "limit": "100"}).get("data") or []
    for rec in rows:
        b = [z for z in bills if z["instId"] == rec["inst"] and abs(int(z["ts"]) - T) < 120_000]
        rec["funding_bill"] = bool(b)
        rec["bill_ms_vs_T"] = (int(b[0]["ts"]) - T) if b else None
        rec["bill_usdt"] = b[0].get("balChg") if b else None
    other = [(z["instId"], int(z["ts"]) - T) for z in bills if abs(int(z["ts"]) - T) < 120_000]
    left = {p["instId"]: p["pos"] for p in d.req("GET", "/api/v5/account/positions", {"instType": "SWAP"})["data"]
            if float(p.get("pos") or 0) != 0 and p["instId"] in {x["inst"] for x in legs}}
    for inst, pos in left.items():          # a close that did not go through: flatten it now
        r = d.req("POST", "/api/v5/trade/order", body={"instId": inst, "tdMode": "cross", "ordType": "market",
                  "side": "sell" if float(pos) > 0 else "buy", "sz": str(abs(float(pos))), "reduceOnly": True})
        log("flatten", inst=inst, pos=pos, code=r.get("code"), data=r.get("data"))
    log("result", rows=rows, all_bills_near_T=sorted(other, key=lambda z: z[1]), positions_left=left)
    print("\n" + "\n".join(json.dumps(r) for r in rows))


if __name__ == "__main__":
    main()
