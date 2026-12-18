"""Top-5 order book around every full hour (when funding settles): how much a settlement trade can take. Public data.

OKX books5 (5 levels per side, pushed every 100 ms when the book changes) for the lab's universe, from H-90 s to
H+90 s around every full hour H. One gz TSV per hour, a row per push: t_ns (local receive time), inst, exch_ms, then
5 bid (px, sz) and 5 ask (px, sz) pairs; sizes in contracts. Files older than KEEP_DAYS are deleted. Separate from the
lab's recorder, so it can be deployed or restarted without touching the running simulation.

  python -m moneymachine.mslab.depth_rec --out DIR [--now 20]    (--now N: one test window of +-N s around now)
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import gzip
import json
import logging
import os
import time

import websockets

from moneymachine.mslab.feed import OKX_WS

log = logging.getLogger("mslab.depth")
PRE_S, POST_S, KEEP_DAYS = 90, 90, 14


def now_ms() -> float:
    return time.time() * 1000


async def window(insts: list[str], start_ms: float, end_ms: float, path: str) -> int:
    args = [{"channel": "books5", "instId": i} for i in insts]
    while now_ms() < start_ms - 3000:
        await asyncio.sleep(min(60.0, (start_ms - 3000 - now_ms()) / 1000))
    n = 0
    f = gzip.open(path, "at", compresslevel=3)
    try:
        while now_ms() < end_ms:
            try:
                async with websockets.connect(OKX_WS, ping_interval=15, max_queue=None, max_size=2**22) as ws:
                    for k in range(0, len(args), 50):
                        await ws.send(json.dumps({"op": "subscribe", "args": args[k:k + 50]}))
                    while now_ms() < end_ms:
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=max(0.05, (end_ms - now_ms()) / 1000))
                        except asyncio.TimeoutError:
                            break
                        t = time.time_ns()
                        if t / 1e6 < start_ms:
                            continue
                        m = json.loads(raw)
                        arg, data = m.get("arg"), m.get("data")
                        if not arg or not data:
                            if m.get("event") == "error":
                                log.error("okx error %s", m)
                            continue
                        inst = arg.get("instId", "")
                        for d in data:
                            row = [str(t), inst, str(d.get("ts", "0"))]
                            for side in (d.get("bids") or [], d.get("asks") or []):
                                for j in range(5):
                                    row += [side[j][0], side[j][1]] if j < len(side) else ["", ""]
                            f.write("\t".join(row) + "\n")
                            n += 1
            except Exception as e:      # noqa: BLE001 - reconnect on anything until the window ends
                log.warning("depth reconnect after %s: %s", type(e).__name__, e)
                await asyncio.sleep(1)
    finally:
        f.close()
    return n


def prune(d: str) -> None:
    cut = time.time() - KEEP_DAYS * 86400
    for fn in os.listdir(d):
        p = os.path.join(d, fn)
        if fn.startswith("depth_") and os.path.getmtime(p) < cut:
            os.remove(p)


async def run(a) -> None:
    insts = [u["inst"] for u in json.load(open(os.path.join(a.out, "universe.json")))]
    d = os.path.join(a.out, "depth")
    os.makedirs(d, exist_ok=True)
    if a.now:
        t = now_ms()
        n = await window(insts, t, t + 2 * a.now * 1000, os.path.join(d, "depth_test.tsv.gz"))
        log.info("test window: %d rows", n)
        return
    while True:
        H = (int(now_ms() // 3_600_000) + 1) * 3_600_000          # next full hour ...
        if now_ms() < H - 3_600_000 + POST_S * 1000 - 5000:        # ... unless the last one's window is still open
            H -= 3_600_000
        name = dt.datetime.fromtimestamp(H / 1000, dt.timezone.utc).strftime("depth_%Y%m%d_%H.tsv.gz")
        n = await window(insts, max(H - PRE_S * 1000, now_ms()), H + POST_S * 1000, os.path.join(d, name))
        log.info("%s: %d rows", name, n)
        prune(d)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--now", type=int, default=0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(run(a))


if __name__ == "__main__":
    main()
