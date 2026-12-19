"""When does OKX take the position it charges funding on, for alt perps at hours other than 00/08/16 UTC?
A stepped probe on the DEMO account, the same method as probe_snapshot_steps.py (BTC/ETH coin-margined).

One position per instrument is stepped through the settlement. The funding bill's sz field is the charged size, so
the step whose size was charged shows when OKX took the snapshot:

  instrument A (long)   3 -> 9 -> 18 -> 36 units at T-20 s, T+30 ms, T+400 ms, T+1.5 s; flat at T+60 s
  instrument B (short) -40 -> -20 -> -10 -> -5 units at the same times

A unit is about --usd-unit USDT of notional, rounded up to the contract lot. The bill time shows when the contract
was processed; the fill times show when each step really happened.

The demo key may trade every currency since 2026-12-19. Instruments of the combination trial (same demo account) are
refused, as is anything already held. Every request carries x-simulated-trading: 1 (a real-money key is refused).

  python -m moneymachine.mslab.probe_snapshot_alts --t 2026-12-19T04:00 --insts NOT-USDT-SWAP,AI16Z-USDT-SWAP --out DIR
  python -m moneymachine.mslab.probe_snapshot_alts --test --insts NOT-USDT-SWAP,AI16Z-USDT-SWAP --out DIR
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import time

from moneymachine.mslab.probe_settlement_demo import ENV, Demo, load_env, now_ms, offset_ms, wait_okx

COMBO = {"BTC-USDT-SWAP", "ETH-USDT-SWAP", "BTC-USDT", "ETH-USDT"}
MAX_USD = 600.0                                        # per instrument, demo money
TIMES = [-20_000, 30, 400, 1_500, 60_000]
UNITS = [[3, 9, 18, 36, 0], [-40, -20, -10, -5, 0]]   # instrument A, instrument B
WINDOWS = ["before T+30 ms (snapshot at T)", "T+30 ms .. T+400 ms", "T+400 ms .. T+1.5 s", "later than T+1.5 s"]


def lot_ceil(x: float, lot: float) -> float:
    return round(math.ceil(x / lot - 1e-9) * lot, 10)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t", help="settlement time UTC, e.g. 2026-12-19T04:00")
    ap.add_argument("--insts", required=True, help="two USDT-margined perps settling at T: long one, short one")
    ap.add_argument("--usd-unit", type=float, default=8.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", action="store_true", help="dry run of the steps 25 s from now, no settlement")
    a = ap.parse_args()
    insts = a.insts.split(",")
    assert len(insts) == 2
    os.makedirs(a.out, exist_ok=True)
    tag = "test" if a.test else a.t.replace(":", "")
    logf = open(os.path.join(a.out, f"alts_{tag}.jsonl"), "a")

    def log(kind: str, **kw):
        rec = {"kind": kind, "t_local": round(now_ms(), 1), **kw}
        logf.write(json.dumps(rec) + "\n"); logf.flush()
        print(json.dumps(rec)[:700], flush=True)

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
    steps, info = {}, {}
    for inst, units in zip(insts, UNITS):
        if inst in COMBO or not inst.endswith("-USDT-SWAP"):
            log("abort", why=f"{inst} is not an allowed instrument")
            return
        if inst in held:
            log("abort", why=f"{inst} already holds {held[inst]}")
            return
        ins = d.pub("/api/v5/public/instruments", {"instType": "SWAP", "instId": inst})["data"][0]
        fr = d.pub("/api/v5/public/funding-rate", {"instId": inst})["data"][0]
        mark = float(d.pub("/api/v5/public/mark-price", {"instType": "SWAP", "instId": inst})["data"][0]["markPx"])
        ct_usd = float(ins["ctVal"]) * mark                                # linear: ctVal is in the coin
        lot, mn = float(ins["lotSz"]), float(ins["minSz"])
        u = max(lot_ceil(a.usd_unit / ct_usd, lot), mn)
        tg = [round(k * u, 10) for k in units]
        usd = max(abs(x) for x in tg) * ct_usd
        if usd > MAX_USD:
            log("abort", why=f"{inst}: {usd:.0f} USDT above the {MAX_USD:.0f} cap (unit {u} contracts)")
            return
        if not a.test and int(fr["fundingTime"]) != T:
            log("abort", why=f"{inst} funding time {fr['fundingTime']} is not T {T}")
            return
        steps[inst] = list(zip(TIMES, tg))
        info[inst] = {"ctVal": ins["ctVal"], "mark": mark, "unit_ct": u, "max_usd": round(usd, 1), "rate": fr["fundingRate"],
                      "interval_h": (int(fr["nextFundingTime"]) - int(fr["fundingTime"])) / 3.6e6
                      if fr.get("nextFundingTime") else None}
    log("plan", T=T, steps=steps, info=info)
    pos = {inst: 0.0 for inst in steps}
    fills, n = [], 0
    for t_rel in TIMES:
        orders = []
        for inst, st in steps.items():
            tgt = dict(st)[t_rel]
            if abs(tgt - pos[inst]) < 1e-12:
                continue
            delta = round(tgt - pos[inst], 10)
            reduce = abs(tgt) < abs(pos[inst]) and (tgt == 0 or (tgt > 0) == (pos[inst] > 0))
            n += 1
            o = {"instId": inst, "tdMode": "cross", "side": "buy" if delta > 0 else "sell", "ordType": "market",
                 "sz": f"{abs(delta):g}", "clOrdId": f"fxa{n}{T // 1000 % 100000}"}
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
        for x in res:                 # market orders on accepted sends: assume filled; checked from history below
            if x["sCode"] == "0":
                pos[x["inst"]] = dict(steps[x["inst"]])[t_rel]
    # read every order's fill once the steps are done (keeps the T+30 / T+400 / T+1.5 s timing tight)
    time.sleep(1.0)
    for x in d.req("GET", "/api/v5/trade/orders-history", {"instType": "SWAP", "limit": "50"}).get("data") or []:
        if x.get("clOrdId", "").startswith("fxa") and x["clOrdId"].endswith(str(T // 1000 % 100000)) and x["instId"] in steps:
            f = float(x.get("accFillSz") or 0)
            fills.append({"inst": x["instId"], "side": x["side"], "filled": f, "px": x.get("avgPx"), "state": x.get("state"),
                          "fill_ms_vs_T": int(x["fillTime"]) - T if x.get("fillTime") else None, "clOrdId": x["clOrdId"]})
    fills.sort(key=lambda z: (z["fill_ms_vs_T"] is None, z["fill_ms_vs_T"]))
    for f in fills:
        log("fill", **f)
    time.sleep(5 if a.test else 15)
    bills = d.req("GET", "/api/v5/account/bills", {"instType": "SWAP", "type": "8", "limit": "100"}).get("data") or []
    near = [{"inst": z["instId"], "ms_vs_T": int(z["ts"]) - T, "sz_charged": z.get("sz"), "px": z.get("px"),
             "balChg": z.get("balChg"), "ccy": z.get("ccy"), "subType": z.get("subType")}
            for z in bills if abs(int(z["ts"]) - T) < 120_000 and z["instId"] in steps]
    left = {p["instId"]: p["pos"] for p in d.req("GET", "/api/v5/account/positions", {"instType": "SWAP"})["data"]
            if float(p.get("pos") or 0) != 0 and p["instId"] in steps}
    for inst, p in left.items():                          # a step that did not go through: flatten now
        r = d.req("POST", "/api/v5/trade/order", body={"instId": inst, "tdMode": "cross", "ordType": "market",
                  "side": "sell" if float(p) > 0 else "buy", "sz": str(abs(float(p))), "reduceOnly": True})
        log("flatten", inst=inst, pos=p, code=r.get("code"), data=r.get("data"))
    verdict = {}
    for inst, st in steps.items():
        b = [z for z in near if z["inst"] == inst]
        if not b:
            verdict[inst] = "no funding bill"
            continue
        sz = abs(float(b[0]["sz_charged"] or 0))
        sizes = [abs(x) for _, x in st[:4]]
        hit = [WINDOWS[i] for i, s in enumerate(sizes) if abs(s - sz) < 1e-9]
        verdict[inst] = (hit[0] if hit else f"charged {sz}: matches no step") + f"; bill booked {b[0]['ms_vs_T']} ms after T"
    log("result", fills=fills, bills_near_T=sorted(near, key=lambda z: z["ms_vs_T"]), positions_left=left, verdict=verdict)


if __name__ == "__main__":
    main()
