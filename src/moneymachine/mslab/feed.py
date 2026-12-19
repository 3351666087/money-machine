"""Live public feeds for the millisecond lab: OKX bbo-tbt + trades + liquidation orders, Binance USDT-M bookTicker.

Events are tuples (t_ns, kind, inst, a, b, c, d, exch_ms); see core.py. Binance funding: (t, "Y", inst, rate,
settlement ms, mark, 0, E). Funding: (t, "F", inst, rate, fundingTime ms,
nextFundingTime ms, 0, ts), pushed by OKX every 30-90 s. Local receive time comes from
time.time_ns() as each websocket message is read. Read-only public data, no keys.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time

import httpx
import websockets

log = logging.getLogger("mslab.feed")
OKX_WS = "wss://ws.okx.com:8443/ws/v5/public"
BN_WS = "wss://fstream.binance.com/stream?streams="
BN_MARKET_WS = "wss://fstream.binance.com/market/stream?streams="   # markPrice is only served here (checked 2026-12-19)


def universe(min_vol_usd: float = 3e6, exclude=("BTC", "ETH")) -> list[dict]:
    """OKX USDT perps with 24h volume >= min_vol_usd that Binance USDT-M also lists (same base name)."""
    c = httpx.Client(timeout=30)
    tk = {d["instId"]: d for d in c.get("https://www.okx.com/api/v5/market/tickers", params={"instType": "SWAP"}).json()["data"]}
    ins = c.get("https://www.okx.com/api/v5/public/instruments", params={"instType": "SWAP"}).json()["data"]
    bn = c.get("https://fapi.binance.com/fapi/v1/exchangeInfo").json()
    bsyms = {s["symbol"] for s in bn["symbols"] if s.get("contractType") == "PERPETUAL" and s.get("status") == "TRADING"}
    out = []
    for i in ins:
        iid = i["instId"]
        if not iid.endswith("-USDT-SWAP") or i.get("state") != "live" or iid not in tk:
            continue
        base = iid.split("-")[0]
        if base in exclude or base + "USDT" not in bsyms:
            continue
        t = tk[iid]
        try:
            last = float(t["last"])
            vol = float(t["volCcy24h"]) * last
        except (TypeError, ValueError):
            continue
        if vol < min_vol_usd:
            continue
        out.append({"inst": iid, "bn": base + "USDT", "ct": float(i["ctVal"]), "tick": float(i["tickSz"]),
                    "lot": float(i["lotSz"]), "minsz": float(i["minSz"]), "vol_usd": vol})
    out.sort(key=lambda x: -x["vol_usd"])
    return out


async def okx_feed(insts: list[str], emit, stop: asyncio.Event) -> None:
    args = [{"channel": "bbo-tbt", "instId": i} for i in insts] + [{"channel": "trades", "instId": i} for i in insts]
    args += [{"channel": "funding-rate", "instId": i} for i in insts]
    args.append({"channel": "liquidation-orders", "instType": "SWAP"})
    want = set(insts)
    while not stop.is_set():
        try:
            async with websockets.connect(OKX_WS, ping_interval=15, max_queue=None, max_size=2**22) as ws:
                for k in range(0, len(args), 50):
                    await ws.send(json.dumps({"op": "subscribe", "args": args[k:k + 50]}))
                while not stop.is_set():
                    raw = await asyncio.wait_for(ws.recv(), timeout=30)
                    t = time.time_ns()
                    m = json.loads(raw)
                    arg, data = m.get("arg"), m.get("data")
                    if not arg or not data:
                        if m.get("event") == "error":
                            log.error("okx error %s", m)
                        continue
                    ch = arg.get("channel")
                    if ch == "bbo-tbt":
                        inst = arg["instId"]
                        for d in data:
                            if d["bids"] and d["asks"]:
                                emit((t, "B", inst, float(d["bids"][0][0]), float(d["bids"][0][1]),
                                      float(d["asks"][0][0]), float(d["asks"][0][1]), int(d["ts"])))
                    elif ch == "trades":
                        for d in data:
                            emit((t, "T", d["instId"], float(d["px"]), float(d["sz"]),
                                  1 if d["side"] == "buy" else -1, 0.0, int(d["ts"])))
                    elif ch == "funding-rate":
                        for d in data:
                            emit((t, "F", d["instId"], float(d["fundingRate"]), float(d["fundingTime"]),
                                  float(d.get("nextFundingTime") or 0), 0.0, int(d.get("ts") or 0)))
                    elif ch == "liquidation-orders":
                        for d in data:
                            if d.get("instId") not in want:
                                continue
                            for x in d.get("details", ()):
                                emit((t, "L", d["instId"], float(x["bkPx"]), float(x["sz"]),
                                      1 if x["side"] == "buy" else -1, 0.0, int(x["ts"])))
        except Exception as e:      # noqa: BLE001 - reconnect on anything
            log.warning("okx reconnect after %s: %s", type(e).__name__, e)
            emit((time.time_ns(), "G", "okx", 0.0, 0.0, 0.0, 0.0, 0))
            await asyncio.sleep(1)


async def binance_feed(bn_to_inst: dict[str, str], emit, stop: asyncio.Event) -> None:
    url = BN_WS + "/".join(f"{s.lower()}@bookTicker" for s in bn_to_inst)
    last: dict[str, tuple[float, float]] = {}
    while not stop.is_set():
        try:
            async with websockets.connect(url, ping_interval=15, max_queue=None, max_size=2**22) as ws:
                while not stop.is_set():
                    raw = await asyncio.wait_for(ws.recv(), timeout=30)
                    t = time.time_ns()
                    d = json.loads(raw).get("data")
                    if not d:
                        continue
                    inst = bn_to_inst.get(d["s"])
                    if inst is None:
                        continue
                    bid, ask = float(d["b"]), float(d["a"])
                    if last.get(inst) == (bid, ask):          # prices only: size-only updates are not used
                        continue
                    last[inst] = (bid, ask)
                    emit((t, "X", inst, bid, float(d["B"]), ask, float(d["A"]), int(d.get("T") or d.get("E") or 0)))
        except Exception as e:      # noqa: BLE001
            log.warning("binance reconnect after %s: %s", type(e).__name__, e)
            emit((time.time_ns(), "G", "binance", 0.0, 0.0, 0.0, 0.0, 0))
            await asyncio.sleep(1)


async def binance_funding_feed(bn_to_inst: dict[str, str], emit, stop: asyncio.Event) -> None:
    """Binance USDT-M funding from markPrice@1s: r = the rate for the next settlement, T = its time. Event "Y"
    (rate, settlement ms, mark price) when the rate moves >= 0.2 bp, the settlement time rolls, or 60 s passed."""
    url = BN_MARKET_WS + "/".join(f"{s.lower()}@markPrice@1s" for s in bn_to_inst)
    last: dict[str, tuple[float, int, int]] = {}
    while not stop.is_set():
        try:
            async with websockets.connect(url, ping_interval=15, max_queue=None, max_size=2**22) as ws:
                while not stop.is_set():
                    raw = await asyncio.wait_for(ws.recv(), timeout=30)
                    t = time.time_ns()
                    d = json.loads(raw).get("data")
                    if not d or d.get("r") in (None, ""):
                        continue
                    inst = bn_to_inst.get(d.get("s"))
                    if inst is None:
                        continue
                    r, nt = float(d["r"]), int(d["T"])
                    lr = last.get(inst)
                    if lr and lr[1] == nt and abs(lr[0] - r) < 2e-5 and t - lr[2] < 60_000_000_000:
                        continue
                    last[inst] = (r, nt, t)
                    emit((t, "Y", inst, r, float(nt), float(d["p"]), 0.0, int(d.get("E") or 0)))
        except Exception as e:      # noqa: BLE001
            log.warning("binance funding reconnect after %s: %s", type(e).__name__, e)
            emit((time.time_ns(), "G", "binance_funding", 0.0, 0.0, 0.0, 0.0, 0))
            await asyncio.sleep(1)


def universe_ext(core: list[dict], min_vol_usd: float = 1e6, exclude=("BTC", "ETH")) -> list[dict]:
    """OKX USDT perps outside `core` whose coin Binance USDT-M lists under the same base name, last prices within 3%
    (a few tickers are different assets on the two venues), OKX 24h volume >= min_vol_usd. Marked ext=True."""
    c = httpx.Client(timeout=30)
    tk = {d["instId"]: d for d in c.get("https://www.okx.com/api/v5/market/tickers", params={"instType": "SWAP"}).json()["data"]}
    ins = c.get("https://www.okx.com/api/v5/public/instruments", params={"instType": "SWAP"}).json()["data"]
    bn = c.get("https://fapi.binance.com/fapi/v1/exchangeInfo").json()
    bsyms = {s["symbol"] for s in bn["symbols"] if s.get("contractType") == "PERPETUAL" and s.get("status") == "TRADING"
             and s.get("quoteAsset") == "USDT"}
    bpx = {d["symbol"]: float(d["price"]) for d in c.get("https://fapi.binance.com/fapi/v1/ticker/price").json()}
    have = {x["inst"] for x in core}
    out = []
    for i in ins:
        iid = i["instId"]
        if not iid.endswith("-USDT-SWAP") or i.get("state") != "live" or iid not in tk or iid in have:
            continue
        base = iid.split("-")[0]
        sym = base + "USDT"
        if base in exclude or sym not in bsyms or sym not in bpx:
            continue
        try:
            last = float(tk[iid]["last"])
            vol = float(tk[iid]["volCcy24h"]) * last
        except (TypeError, ValueError):
            continue
        if vol < min_vol_usd or last <= 0 or abs(bpx[sym] / last - 1) > 0.03:
            continue
        out.append({"inst": iid, "bn": sym, "ct": float(i["ctVal"]), "tick": float(i["tickSz"]), "lot": float(i["lotSz"]),
                    "minsz": float(i["minSz"]), "vol_usd": vol, "ext": True})
    out.sort(key=lambda x: -x["vol_usd"])
    return out


def fmt(ev: tuple) -> str:
    return "\t".join(str(x) for x in ev) + "\n"


def lines(path: str):
    """Lines of a gzip event file; stops quietly at the end of a file that is still being written."""
    import gzip
    import zlib
    try:
        with gzip.open(path, "rt") as f:
            for line in f:
                if line.endswith("\n"):
                    yield line
    except (EOFError, zlib.error, OSError):
        return


def parse(line: str) -> tuple:
    p = line.rstrip("\n").split("\t")
    return (int(p[0]), p[1], p[2], float(p[3]), float(p[4]), float(p[5]), float(p[6]), int(p[7]))
