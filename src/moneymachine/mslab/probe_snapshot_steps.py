"""When does OKX take the position it charges funding on? A stepped probe on the DEMO account.

The funding bill carries the position size it charged (field sz). So step one position through the settlement and read
which size was charged:

  BTC-USD-SWAP  +3 contracts from T-20 s, +9 at T+30 ms, +18 at T+1.5 s, flat at T+60 s
  ETH-USD-SWAP  -30 contracts from T-20 s, -10 at T+30 ms, -3 at T+1.5 s, flat at T+60 s

  charged 3 / 30   -> the snapshot is at T (before our T+30 ms step)
  charged 9 / 10   -> it is taken when OKX processes the contract, between T+30 ms and T+1.5 s
  charged 18 / 3   -> processing is slower than 1.5 s
The bill time says when the contract was processed; the order fill times say when each step really happened.

Coin-margined perps because the demo key may only trade BTC and ETH, and the combination trial (same demo account)
trades BTC-USDT-SWAP and ETH-USDT-SWAP only: these are other instruments, a few hundred USD, closed after a minute.
Every request carries x-simulated-trading: 1 (a real-money key would be refused).

  python -m moneymachine.mslab.probe_snapshot_steps --t 2026-12-19T08:00 --out DIR [--test]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time

from moneymachine.mslab.probe_settlement_demo import ENV, Demo, load_env, now_ms, offset_ms, wait_okx

ALLOWED = {"BTC-USD-SWAP", "ETH-USD-SWAP"}
COMBO = {"BTC-USDT-SWAP", "ETH-USDT-SWAP", "BTC-USDT", "ETH-USDT"}
MAX_USD = 2500.0
STEPS = {  # instrument -> [(ms vs T, target position in contracts)]
    "BTC-USD-SWAP": [(-20_000, 3), (30, 9), (1_500, 18), (60_000, 0)],
    "ETH-USD-SWAP": [(-20_000, -30), (30, -10), (1_500, -3), (60_000, 0)],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t", help="settlement time UTC, e.g. 2026-12-19T08:00")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", action="store_true", help="dry run of the steps 25 s from now, no settlement")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tag = "test" if a.test else a.t.replace(":", "")
    logf = open(os.path.join(a.out, f"steps_{tag}.jsonl"), "a")

    def log(kind: str, **kw):
        rec = {"kind": kind, "t_local": round(now_ms(), 1), **kw}
        logf.write(json.dumps(rec) + "\n"); logf.flush()
        print(json.dumps(rec)[:600], flush=True)

    d = Demo(load_env(ENV))
    off = offset_ms(d)
    T = (int(now_ms() + off) // 1000 + 25) * 1000 if a.test else int(dt.datetime.fromisoformat(a.t).replace(
        tzinfo=dt.timezone.utc).timestamp() * 1000)
    log("start", T=T, okx_minus_local_ms=round(off, 2), test=a.test)
    cfg = d.req("GET", "/api/v5/account/config")["data"][0]
    if cfg.get("posMode") != "net_mode":
        log("abort", why=f"posMode {cfg.get('posMode')}")
        return
    held = {p["instId"]: p["pos"] for p in d.req("GET", "/api/v5/account/positions", {"instType": "SWAP"})["data"]
            if float(p.get("pos") or 0) != 0}
    info = {}
    for inst, steps in STEPS.items():
        assert inst in ALLOWED and inst not in COMBO
        if inst in held:
            log("abort", why=f"{inst} already holds {held[inst]}")
            return
        ins = d.pub("/api/v5/public/instruments", {"instType": "SWAP", "instId": inst})["data"][0]
        fr = d.pub("/api/v5/public/funding-rate", {"instId": inst})["data"][0]
        usd = max(abs(p) for _, p in steps) * float(ins["ctVal"])          # ctVal is in USD for these
        if ins["ctValCcy"] != "USD" or usd > MAX_USD:
            log("abort", why=f"{inst} ctVal {ins['ctVal']} {ins['ctValCcy']}, max {usd} USD")
            return
        if not a.test and int(fr["fundingTime"]) != T:
            log("abort", why=f"{inst} funding time {fr['fundingTime']} is not T {T}")
            return
        info[inst] = {"ctVal": ins["ctVal"], "rate": fr["fundingRate"], "max_usd": usd}
    log("plan", T=T, steps=STEPS, info=info)
    pos = {inst: 0 for inst in STEPS}                     # filled position as we know it
    times = sorted({t for s in STEPS.values() for t, _ in s})
    fills = []
    n = 0
    for t_rel in times:
        orders = []
        for inst, steps in STEPS.items():
            tgt = dict(steps).get(t_rel)
            if tgt is None or tgt == pos[inst]:
                continue
            delta = tgt - pos[inst]
            reduce = abs(tgt) < abs(pos[inst]) and (tgt == 0 or (tgt > 0) == (pos[inst] > 0))
            n += 1
            o = {"instId": inst, "tdMode": "cross", "side": "buy" if delta > 0 else "sell", "ordType": "market",
                 "sz": str(abs(delta)), "clOrdId": f"fxs{n}{T // 1000 % 100000}"}
            if reduce:
                o["reduceOnly"] = True
            orders.append(o)
        if not orders:
            continue
        wait_okx(T + t_rel, off, d)
        t0 = now_ms()
        r = d.req("POST", "/api/v5/trade/batch-orders", body=orders)
        t1 = now_ms()
        res = [{"inst": o["instId"], "side": o["side"], "sz": o["sz"], "ordId": z.get("ordId"), "sCode": z.get("sCode"),
                "sMsg": z.get("sMsg")} for o, z in zip(orders, r.get("data") or [{}] * len(orders))]
        log("step", t_rel_ms=t_rel, sent_okx_rel_ms=round(t0 + off - T, 1), rtt_ms=round(t1 - t0, 1),
            code=r.get("code"), msg=r.get("msg"), res=res)
        time.sleep(0.15)
        for x in res:
            if x["sCode"] == "0" and x["ordId"]:
                o = d.req("GET", "/api/v5/trade/order", {"instId": x["inst"], "ordId": x["ordId"]})["data"][0]
                f = float(o.get("accFillSz") or 0)
                pos[x["inst"]] += f if x["side"] == "buy" else -f
                fills.append({"t_rel_ms": t_rel, "inst": x["inst"], "side": x["side"], "filled": f, "px": o.get("avgPx"),
                              "fill_ms_vs_T": int(o["fillTime"]) - T if o.get("fillTime") else None, "state": o.get("state"),
                              "pos_after": pos[x["inst"]]})
                log("fill", **fills[-1])
    time.sleep(5 if a.test else 15)
    bills = d.req("GET", "/api/v5/account/bills", {"instType": "SWAP", "type": "8", "limit": "100"}).get("data") or []
    near = [{"inst": z["instId"], "ms_vs_T": int(z["ts"]) - T, "sz_charged": z.get("sz"), "px": z.get("px"),
             "balChg": z.get("balChg"), "ccy": z.get("ccy"), "subType": z.get("subType")}
            for z in bills if abs(int(z["ts"]) - T) < 120_000]
    left = {p["instId"]: p["pos"] for p in d.req("GET", "/api/v5/account/positions", {"instType": "SWAP"})["data"]
            if float(p.get("pos") or 0) != 0 and p["instId"] in STEPS}
    for inst, p in left.items():                          # a step that did not go through: flatten now
        r = d.req("POST", "/api/v5/trade/order", body={"instId": inst, "tdMode": "cross", "ordType": "market",
                  "side": "sell" if float(p) > 0 else "buy", "sz": str(abs(float(p))), "reduceOnly": True})
        log("flatten", inst=inst, pos=p, code=r.get("code"), data=r.get("data"))
    verdict = {}
    for inst, steps in STEPS.items():
        b = [z for z in near if z["inst"] == inst]
        held_at = {t: p for t, p in steps}
        if not b:
            verdict[inst] = "no funding bill"
            continue
        sz = abs(float(b[0]["sz_charged"] or 0))
        at_T, after_30, after_1500 = abs(held_at[-20_000]), abs(held_at[30]), abs(held_at[1_500])
        verdict[inst] = {at_T: "snapshot at T (before T+30 ms)", after_30: "snapshot at processing, T+30 ms..T+1.5 s",
                         after_1500: "snapshot later than T+1.5 s"}.get(sz, f"charged {sz}: matches no step")
        verdict[inst] += f"; bill booked {b[0]['ms_vs_T']} ms after T"
    log("result", fills=fills, bills_near_T=sorted(near, key=lambda z: z["ms_vs_T"]), positions_left=left, verdict=verdict)


if __name__ == "__main__":
    main()
