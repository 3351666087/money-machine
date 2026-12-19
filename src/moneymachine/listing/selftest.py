"""Live check of the listing follower's order path with the smallest position (the user runs it: real orders, about
0.01 USDT in fees).

On a liquid USDT perp the follower never trades (its coin is on Upbit KRW, so it is outside the follower's universe;
never BTC/ETH), with the exchange client the follower uses and in the follower's order:
  1. account config; refuse if the perp already has a position or a pending algo order;
  2. buy the minimum size (optimal_limit_ioc, isolated) and read the order until it is final;
  3. at once, the exchange backstop (move_order_stop, reduce-only, 5 %), as the follower places it; then see it pending;
  4. close-position (autoCxl), note whether OKX removed the backstop itself, cancel what is left, check flat;
  5. print each step's time, the fills, fees and PnL; append the result to runs/real/listing/selftest.jsonl.
A failure after the buy closes the position and cancels the backstop before it exits.

  python -m moneymachine.listing.selftest              # the plan; nothing is sent
  python -m moneymachine.listing.selftest --yes        # real orders on the main account (MM_PERP_* key)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from decimal import Decimal
from pathlib import Path

from moneymachine.config import load_env_file
from moneymachine.listing.exchange import OkxListing, PublicData
from moneymachine.listing.rules import build_universe
from moneymachine.realtrade.exchange import TradeError

PREFER = ("DOGE-USDT-SWAP", "XRP-USDT-SWAP", "ADA-USDT-SWAP", "TRX-USDT-SWAP", "SOL-USDT-SWAP")
MAX_NOTIONAL = 6.0           # USDT: the test position is the perp's minimum size, refused if that is worth more
RATIO = 0.05                 # the follower's backstop: trail 3 % + 2 %
WAITS = (0.0, 0.03, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5)    # the follower's order reads after a send


def _ms(t0: float) -> float:
    return round((time.time() - t0) * 1000, 1)


async def pick(pub, want: str | None) -> dict:
    ins = await pub.swap_instruments()
    uni = {s.inst for s in build_universe(ins, await pub.upbit_markets()).values()}
    by = {i["instId"]: i for i in ins}
    for inst in ([want] if want else PREFER):
        i = by.get(inst)
        if not i or i.get("state") != "live" or inst in uni or inst.split("-")[0] in ("BTC", "ETH"):
            continue
        t = await pub.ticker(inst)
        ct, mn = Decimal(i["ctVal"]), Decimal(i["minSz"])
        notional = float(mn * ct) * t["ask"]
        if 0 < notional <= MAX_NOTIONAL:
            return {"inst": inst, "sz": mn, "ct": ct, "ask": t["ask"], "bid": t["bid"], "notional": notional}
    raise SystemExit(f"no perp among {want or PREFER} outside the follower's universe with a minimum order "
                     f"≤ {MAX_NOTIONAL} USDT")


async def final(x, inst: str, cl: str):
    f = None
    for w in WAITS:
        if w:
            await asyncio.sleep(w)
        try:
            f = await x.order(inst, cl)
        except TradeError:
            continue
        if f is not None and f.final:
            return f
    return f


async def held(x, inst: str) -> Decimal:
    return sum((r["pos"] for r in await x.positions(inst) if r["inst"] == inst), Decimal(0))


async def run(x, pub, yes: bool, want: str | None, out: Path | None) -> int:
    steps: list[dict] = []

    def step(name: str, ok: bool, **kw) -> None:
        steps.append({"step": name, "ok": ok, **kw})
        extra = ", ".join(f"{k} {v}" for k, v in kw.items())
        print(f"  {'✓' if ok else '✗'} {name}{': ' + extra if extra else ''}", flush=True)

    t0 = time.time()
    acct = await x.check()
    step("account", True, acctLv=acct.get("acct_level"), mode=acct.get("pos_mode"), ms=_ms(t0))
    p = await pick(pub, want)
    inst, sz = p["inst"], p["sz"]
    if await held(x, inst) != 0 or await x.backstops(inst):
        print(f"{inst} already has a position or a pending algo order: not testing on it")
        return 1
    print(f"plan: buy {sz} contract(s) of {inst} (~{p['notional']:.2f} USDT at {p['ask']:g}), isolated, at market; "
          f"backstop {RATIO:.0%}; close at once. The follower never trades {inst.split('-')[0]} (on Upbit KRW).")
    if not yes:
        print("nothing sent; run again with --yes to place the real orders")
        return 0

    tag = str(int(time.time() * 1000))
    cl_e, cl_b, cl_x = f"STE{tag}", f"STB{tag}", f"STX{tag}"
    entry = exit_ = None
    rc = 1
    try:
        t0 = time.time()
        await x.buy(inst, sz, cl_e)
        ack = _ms(t0)
        entry = await final(x, inst, cl_e)
        if entry is None or entry.fill_sz <= 0:
            step("entry", False, ack_ms=ack, state=getattr(entry, "state", None))
            return 1
        step("entry", True, ack_ms=ack, final_ms=_ms(t0), state=entry.state, filled=str(entry.fill_sz),
             avg_px=str(entry.avg_px), fee=str(entry.fee),
             send_to_fill_ms=round(entry.fill_ms - t0 * 1000, 1) if entry.fill_ms else None)

        t1 = time.time()                                   # the backstop right after the fill, as the follower does
        algo = None
        try:
            algo = await x.backstop(inst, entry.fill_sz, RATIO, cl_b)
            step("backstop at once", True, ms=_ms(t1), algo_id=algo)
        except (TradeError, PermissionError, ValueError) as e:
            step("backstop at once", False, ms=_ms(t1), error=str(e)[:200])
            for k in range(10):                            # is it the position list lagging the fill?
                await asyncio.sleep(0.2)
                if await held(x, inst) > 0:
                    break
            try:
                algo = await x.backstop(inst, entry.fill_sz, RATIO, cl_b + "R")
                step("backstop after the position showed", True, ms=_ms(t1), algo_id=algo)
            except (TradeError, PermissionError, ValueError) as e2:
                step("backstop after the position showed", False, ms=_ms(t1), error=str(e2)[:200])
        pend = await x.backstops(inst)
        mine = [a for a in pend if a["algo_id"] == algo]
        step("backstop pending", bool(mine), n=len(pend),
             reduce_only=mine[0]["reduce_only"] if mine else None, ratio=mine[0]["ratio"] if mine else None)

        t2 = time.time()
        await x.close(inst, cl_x)
        step("close-position sent", True, ms=_ms(t2))
        exit_ = await final(x, inst, cl_x)
        left = [a["algo_id"] for a in await x.backstops(inst)]
        step("backstop after close-position", True, removed_by_okx=not left, still_pending=len(left))
        if left:
            await x.cancel_backstops(inst, left)
        for k in range(6):
            if k:
                await asyncio.sleep(0.15 * k)
            h = await held(x, inst)
            if h == 0:
                break
        algos_now = await x.backstops(inst)
        ok = h == 0 and not algos_now and exit_ is not None and exit_.fill_sz > 0
        step("flat, no algo left", ok, position=str(h), algos=len(algos_now), close_ms=_ms(t2),
             exit_px=str(exit_.avg_px) if exit_ else None, exit_fee=str(exit_.fee) if exit_ else None)
        rc = 0 if ok and all(s["ok"] for s in steps if s["step"] != "backstop at once") else 1
    finally:
        if entry is not None and entry.fill_sz > 0:        # whatever happened: leave nothing behind
            try:
                if await held(x, inst) != 0:
                    await x.close(inst, cl_x + "F")
                    print(f"  ! closed {inst} in cleanup")
                left = [a["algo_id"] for a in await x.backstops(inst)]
                if left:
                    await x.cancel_backstops(inst, left)
                    print(f"  ! cancelled {len(left)} algo order(s) in cleanup")
            except Exception as e:                         # noqa: BLE001
                print(f"  !! cleanup failed: {type(e).__name__}: {str(e)[:200]} — check {inst} in the OKX app")
                rc = 1
    pnl = None
    if entry is not None and exit_ is not None and exit_.fill_sz > 0:
        pnl = float((exit_.avg_px - entry.avg_px) * exit_.fill_sz * p["ct"] + entry.fee + exit_.fee)
        print(f"result: {'OK' if rc == 0 else 'PROBLEM'}; PnL {pnl:+.4f} USDT incl. fees "
              f"{float(entry.fee + exit_.fee):+.4f}")
    else:
        print(f"result: {'OK' if rc == 0 else 'PROBLEM'}")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "a") as f:
            f.write(json.dumps({"ts": round(time.time(), 3), "inst": inst, "sz": str(sz), "rc": rc, "pnl": pnl,
                                "steps": steps}, ensure_ascii=False, default=str) + "\n")
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m moneymachine.listing.selftest", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yes", action="store_true", help="place the real orders")
    ap.add_argument("--inst", help="the perp to test on (default: the first liquid one of " + ", ".join(PREFER) + ")")
    ap.add_argument("--out", default="runs/real/listing/selftest.jsonl")
    a = ap.parse_args(argv)
    load_env_file()

    async def go() -> int:
        x, pub = OkxListing(demo=False), PublicData()
        return await run(x, pub, a.yes, a.inst, Path(a.out) if a.out else None)
    try:
        return asyncio.run(go())
    except (TradeError, PermissionError, RuntimeError) as e:
        print(f"stopped: {type(e).__name__}: {str(e)[:300]}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
