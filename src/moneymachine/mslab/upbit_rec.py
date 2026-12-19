"""Upbit listing events -> OKX recordings for the registered forward simulation (mslab, public data, no orders).

Candidates: OKX USDT perps whose coin has no Upbit KRW market (refreshed hourly from api.upbit.com/v1/market/all).
For all of them it keeps OKX trades and tickers (last, best bid/ask; pushed on every trade or top-of-book change, at
most every 100 ms) in a RING_S ring buffer, so every event file starts before the event.
Events, read from the watcher's files (ann_watch: OUT/seen.jsonl, OUT/markets.jsonl, tailed every 50 ms):
  notice   a listing notice (up_list_krw / up_list_other / up_list_tg = Telegram channel, market not yet known)
           naming candidate coins, from whichever source reports it first: the ring buffer is written out and
           trades + tickers + books5 are recorded until +NOTICE_S -> REC/n{id}_{inst}.tsv.gz
           The notice body (pub-info, one request) gives each coin's trading start time on Upbit; it is read again when
           the watcher logs an update of the notice and 10 min before the start. Each stated start S is recorded from
           S - 5 min to S + 130 min -> REC/o{id}_{coin}_{S}_{inst}.tsv.gz (recent notices block Upbit buy orders for
           ~5 min after S, so the first Upbit trade comes at S + 5 min: 9 of 9 KRW listings, 2026-10..12).
  market   a new KRW market for a candidate coin in the market list (before or after the notice?) -> REC/m{seen}_{inst}
Rows (tab separated): t_ns (local receive), kind, inst, exch_ms, then
  T  px sz side(+1 buy / -1 sell)       K  last bid bid_sz ask ask_sz       D  5 x (bid px, sz), 5 x (ask px, sz)
REC/events.jsonl: one line per event and per parsed start time.
  python -m moneymachine.mslab.upbit_rec --ann DIR --out REC
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import datetime as dt
import gzip
import json
import logging
import os
import re
import time

import httpx
import websockets

from moneymachine.mslab.feed import OKX_WS
from moneymachine.mslab.study_announce import STABLE

log = logging.getLogger("mslab.upbit_rec")
RING_S, NOTICE_S, PRE_OPEN_S, POST_OPEN_S, CHUNK = 180, 900, 300, 7800, 100
BODY = "https://pub-info.upbit.com/api/v1/announcements/{}"
KST = dt.timezone(dt.timedelta(hours=9))


def parse_when(s: str, notice_ms: int) -> int | None:
    """'12월 15일 13시 30분 예정' or '2026-12-17 15:00 KST' -> epoch ms; None for '추후 안내' or anything else."""
    m = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})\s+(\d{1,2}):(\d{2})", s)
    if m:
        y, mo, d, h, mi = map(int, m.groups())
    else:
        m = re.search(r"(\d{1,2})월\s*(\d{1,2})일\s*(\d{1,2})시(?:\s*(\d{1,2})분)?", s)
        if not m:
            return None
        nt = dt.datetime.fromtimestamp(notice_ms / 1000, KST)
        mo, d, h = int(m.group(1)), int(m.group(2)), int(m.group(3))
        mi = int(m.group(4) or 0)
        y = nt.year + (1 if mo < nt.month else 0)
    return int(dt.datetime(y, mo, d, h, mi, tzinfo=KST).timestamp() * 1000)


def open_times(body: str, coins: list[str], notice_ms: int) -> dict[str, dict]:
    """Each coin's latest trading start time and markets. Update blocks (newest first, '---' separated) override the
    original table."""
    out: dict[str, dict] = {}
    blocks = re.split(r"\n\s*---+\s*\n", body)
    for b in blocks[:-1] if len(blocks) > 1 else []:
        for sec in re.split(r"\n(?=##\s)", b):
            head = sec.split("\n", 1)[0]
            m = re.search(r"변경(?:된)?\s*거래\s*지원\s*개시\s*시점\s*:?\s*([^\n]+)", sec)
            if not m:
                continue
            for c in coins:
                if c not in out and re.search(rf"(?<![A-Z0-9]){re.escape(c)}(?![A-Z0-9])", head):
                    out[c] = {"t_o": parse_when(m.group(1), notice_ms), "src": "update", "text": m.group(1).strip()[:40]}
    for table in re.findall(r"<table>(.*?)</table>", body, re.S):
        heads = [re.sub(r"<[^>]+>", "", x).strip() for x in re.findall(r"<th[^>]*>(.*?)</th>", table.split("</thead>")[0], re.S)]
        if not any("거래지원개시" in h.replace(" ", "") for h in heads):
            continue                                # e.g. the price-limit table
        i_open = next(i for i, h in enumerate(heads) if "거래지원개시" in h.replace(" ", ""))
        i_mkt = next((i for i, h in enumerate(heads) if h.replace(" ", "") == "마켓"), 1)
        for row in re.findall(r"<tr>(.*?)</tr>", table.split("</thead>")[-1], re.S):
            cells = [re.sub(r"<[^>]+>", "", x).strip() for x in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S)]
            if len(cells) <= i_open:
                continue
            m = re.search(r"\(([A-Z0-9]+)\)", cells[0])
            if not m or m.group(1) not in coins:
                continue
            c = m.group(1)
            rec = out.get(c) or {"t_o": parse_when(cells[i_open], notice_ms), "src": "table", "text": cells[i_open][:40]}
            rec["markets"] = cells[i_mkt] if len(cells) > i_mkt else None
            out[c] = rec
    return out


class Rec:
    def __init__(self, ann: str, out: str):
        self.ann, self.out = ann, out
        os.makedirs(out, exist_ok=True)
        self.ring: dict[str, collections.deque] = {}
        self.active: dict[str, list] = {}            # inst -> [[gzip file, end_ns], ...]
        self.cands: dict[str, str] = {}              # coin -> inst
        self.http = httpx.AsyncClient(timeout=10, headers={"Accept": "application/json"})
        self.scheduled: dict[tuple, asyncio.Task] = {}
        self.notices: dict[int, dict] = {}
        self.subscribed: set[str] = set()

    def event_log(self, rec: dict) -> None:
        with open(os.path.join(self.out, "events.jsonl"), "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    async def refresh_candidates(self) -> list[str]:
        ins = (await self.http.get("https://www.okx.com/api/v5/public/instruments", params={"instType": "SWAP"})).json()["data"]
        krw = {m["market"][4:] for m in (await self.http.get("https://api.upbit.com/v1/market/all")).json()
               if m["market"].startswith("KRW-")}
        self.cands = {i["instId"].split("-")[0]: i["instId"] for i in ins
                      if i["instId"].endswith("-USDT-SWAP") and i.get("state") == "live"
                      and str(i.get("instCategory", "1")) == "1"          # crypto only: no stock / commodity perps
                      and i["instId"].split("-")[0] not in krw and i["instId"].split("-")[0] not in STABLE}
        return sorted(self.cands.values())

    def emit(self, inst: str, t_ns: int, row: str) -> None:
        q = self.ring.setdefault(inst, collections.deque())
        q.append((t_ns, row))
        cut = t_ns - RING_S * 1_000_000_000
        while q and q[0][0] < cut:
            q.popleft()
        for fe in self.active.get(inst, ()):
            if t_ns <= fe[1] and not fe[0].closed:
                fe[0].write(row)

    def start(self, inst: str, path: str, end_ns: int, with_ring: bool) -> None:
        if inst not in self.subscribed:             # listed on OKX after start-up: trades and tickers on demand
            self.subscribed.add(inst)
            asyncio.get_running_loop().create_task(self.feed([inst]))
        f = gzip.open(path, "at", compresslevel=3)
        if with_ring:
            for _, row in self.ring.get(inst, ()):
                f.write(row)
        f.flush()
        self.active.setdefault(inst, []).append([f, end_ns])
        asyncio.get_running_loop().create_task(self.books5(inst, end_ns))

    async def books5(self, inst: str, end_ns: int) -> None:
        while time.time_ns() < end_ns:
            try:
                async with websockets.connect(OKX_WS, ping_interval=15, max_size=2**22) as ws:
                    await ws.send(json.dumps({"op": "subscribe", "args": [{"channel": "books5", "instId": inst}]}))
                    while time.time_ns() < end_ns:
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=max(0.05, (end_ns - time.time_ns()) / 1e9))
                        except asyncio.TimeoutError:
                            break
                        t = time.time_ns()
                        m = json.loads(raw)
                        for d in m.get("data") or ():
                            row = [str(t), "D", inst, str(d.get("ts", 0))]
                            for side in (d.get("bids") or [], d.get("asks") or []):
                                for j in range(5):
                                    row += [side[j][0], side[j][1]] if j < len(side) else ["", ""]
                            self.emit_only_files(inst, t, "\t".join(row) + "\n")
            except Exception as e:      # noqa: BLE001 - reconnect until the window ends
                log.warning("books5 %s reconnect after %s: %s", inst, type(e).__name__, e)
                await asyncio.sleep(1)

    def emit_only_files(self, inst: str, t_ns: int, row: str) -> None:
        for fe in self.active.get(inst, ()):
            if t_ns <= fe[1] and not fe[0].closed:
                fe[0].write(row)

    async def janitor(self) -> None:
        """Every 5 s: flush open recordings, close the ones whose window has ended."""
        while True:
            await asyncio.sleep(5)
            now = time.time_ns()
            for inst, files in list(self.active.items()):
                keep = []
                for fe in files:
                    if now > fe[1] + 5_000_000_000:
                        fe[0].close()
                    else:
                        fe[0].flush()
                        keep.append(fe)
                self.active[inst] = keep

    async def feed(self, insts: list[str]) -> None:
        self.subscribed |= set(insts)
        args = [{"channel": "trades", "instId": i} for i in insts] + [{"channel": "tickers", "instId": i} for i in insts]
        while True:
            try:
                async with websockets.connect(OKX_WS, ping_interval=15, max_queue=None, max_size=2**22) as ws:
                    for k in range(0, len(args), 50):
                        await ws.send(json.dumps({"op": "subscribe", "args": args[k:k + 50]}))
                    while True:
                        raw = await asyncio.wait_for(ws.recv(), timeout=60)
                        t = time.time_ns()
                        m = json.loads(raw)
                        arg, data = m.get("arg"), m.get("data")
                        if not arg or not data:
                            if m.get("event") == "error":
                                log.error("okx error %s", m)
                            continue
                        if arg["channel"] == "trades":
                            for d in data:
                                self.emit(d["instId"], t, f"{t}\tT\t{d['instId']}\t{d['ts']}\t{d['px']}\t{d['sz']}\t{1 if d['side'] == 'buy' else -1}\n")
                        else:
                            for d in data:
                                self.emit(d["instId"], t, f"{t}\tK\t{d['instId']}\t{d['ts']}\t{d['last']}\t{d['bidPx']}\t{d['bidSz']}\t{d['askPx']}\t{d['askSz']}\n")
            except Exception as e:      # noqa: BLE001 - reconnect on anything
                log.warning("feed reconnect after %s: %s", type(e).__name__, e)
                await asyncio.sleep(1)

    def insts_for(self, coins: list[str]) -> list[str]:
        return [self.cands[c] for c in dict.fromkeys(coins or []) if c in self.cands]

    async def on_notice(self, rec: dict) -> None:
        nid, coins = rec["id"], rec.get("coins") or []
        insts = self.insts_for(coins)
        now = time.time_ns()
        self.notices[nid] = {"coins": coins, "kind": rec.get("kind"), "stated_ms": rec.get("stated_ms")}
        for i in insts:
            self.start(i, os.path.join(self.out, f"n{nid}_{i}.tsv.gz"), now + NOTICE_S * 1_000_000_000, True)
        self.event_log({"type": "notice", "id": nid, "kind": rec.get("kind"), "coins": coins, "insts": insts,
                        "stated_ms": rec.get("stated_ms"), "seen_ms": rec.get("seen_ms"), "rec_start_ms": now // 1_000_000,
                        "title": rec.get("title")})
        log.info("notice %s %s -> recording %s", nid, coins, insts)
        if isinstance(nid, int):
            await self.read_body(nid)

    async def read_body(self, nid: int) -> None:
        n = self.notices.get(nid)
        if not n or not n.get("stated_ms"):
            return
        try:
            d = (await self.http.get(BODY.format(nid), params={"os": "web"})).json()["data"]
        except (httpx.HTTPError, ValueError, KeyError) as e:
            log.warning("notice body %s: %s", nid, e)
            return
        ot = open_times(d.get("body") or "", n["coins"], n["stated_ms"])
        self.event_log({"type": "open_times", "id": nid, "listed_at": d.get("listed_at"), "times": ot,
                        "read_ms": int(time.time() * 1000)})
        log.info("notice %s start times %s", nid, {c: v.get("text") for c, v in ot.items()})
        for c, v in ot.items():
            if v.get("t_o") and c in self.cands:
                self.schedule(nid, c, v["t_o"])

    def schedule(self, nid: int, coin: str, t_o: int) -> None:
        for key, task in list(self.scheduled.items()):
            if key[0] == nid and key[1] == coin and key[2] != t_o and not task.done():
                task.cancel()                       # the start time moved
        key = (nid, coin, t_o)
        if key not in self.scheduled and t_o > time.time() * 1000 - 60_000:
            self.scheduled[key] = asyncio.get_running_loop().create_task(self.open_window(nid, coin, t_o))

    async def open_window(self, nid: int, coin: str, t_o: int) -> None:
        wait = (t_o - 600_000) / 1000 - time.time()
        if wait > 0:
            await asyncio.sleep(wait)
            await self.read_body(nid)               # a last check 10 min before; a moved time cancels this task
        wait = (t_o - PRE_OPEN_S * 1000) / 1000 - time.time()
        if wait > 0:
            await asyncio.sleep(wait)
        inst = self.cands.get(coin)
        if not inst:
            return
        self.start(inst, os.path.join(self.out, f"o{nid}_{coin}_{t_o}_{inst}.tsv.gz"), (t_o + POST_OPEN_S * 1000) * 1_000_000, True)
        self.event_log({"type": "open_window", "id": nid, "coin": coin, "inst": inst, "t_o": t_o, "rec_start_ms": int(time.time() * 1000)})
        log.info("open window %s %s %s from %s", nid, coin, inst, dt.datetime.fromtimestamp(t_o / 1000, dt.UTC))

    async def on_market(self, rec: dict) -> None:
        coins = [m[4:] for m in rec.get("markets", []) if m.startswith("KRW-")]
        insts = self.insts_for(coins)
        now = time.time_ns()
        for i in insts:
            self.start(i, os.path.join(self.out, f"m{now // 1_000_000}_{i}.tsv.gz"), now + NOTICE_S * 1_000_000_000, True)
        self.event_log({"type": "new_krw_market", "markets": rec.get("markets"), "insts": insts, "seen_ms": rec.get("seen_ms"),
                        "rec_start_ms": now // 1_000_000})
        if insts:
            log.info("new KRW market %s -> recording %s", coins, insts)

    async def tail(self) -> None:
        pos = {}
        for name in ("seen.jsonl", "markets.jsonl"):
            p = os.path.join(self.ann, name)
            pos[name] = os.path.getsize(p) if os.path.exists(p) else 0
        while True:
            for name in ("seen.jsonl", "markets.jsonl"):
                p = os.path.join(self.ann, name)
                if not os.path.exists(p) or os.path.getsize(p) <= pos[name]:
                    continue
                with open(p, "rb") as f:
                    f.seek(pos[name])
                    chunk = f.read()
                done = chunk.rfind(b"\n") + 1
                pos[name] += done
                for line in chunk[:done].decode("utf-8", "replace").splitlines():
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if name == "seen.jsonl" and r.get("type") == "update" and r.get("id") in self.notices:
                        asyncio.get_running_loop().create_task(self.read_body(r["id"]))
                    elif name == "seen.jsonl" and r.get("kind") in ("up_list_krw", "up_list_other", "up_list_tg") and r.get("first_of_keys"):
                        asyncio.get_running_loop().create_task(self.on_notice(r))
                    elif (name == "seen.jsonl" and r.get("kind") in ("up_list_krw", "up_list_other") and isinstance(r.get("id"), int)
                          and r["id"] not in self.notices and r.get("stated_ms")):
                        # a relay reported it first (recording already started under the relay's id); the polling
                        # record brings Upbit's notice id and stated time: read the body for the start times
                        self.notices[r["id"]] = {"coins": r.get("coins") or [], "kind": r.get("kind"), "stated_ms": r["stated_ms"]}
                        self.event_log({"type": "notice_id", "id": r["id"], "coins": r.get("coins"), "stated_ms": r["stated_ms"],
                                        "seen_ms": r.get("seen_ms"), "key": r.get("key"), "kind": r.get("kind")})
                        asyncio.get_running_loop().create_task(self.read_body(r["id"]))
                    elif name == "markets.jsonl" and r.get("type") == "new_markets":
                        asyncio.get_running_loop().create_task(self.on_market(r))
            await asyncio.sleep(0.05)

    async def refresher(self) -> None:
        while True:
            await asyncio.sleep(3600)
            try:
                before = set(self.cands.values())
                after = set(await self.refresh_candidates())
                if after - before:
                    log.info("new candidates %s (subscribed at the next restart; events still record them on demand)", sorted(after - before))
            except (httpx.HTTPError, ValueError, KeyError) as e:
                log.warning("candidates: %s", e)


async def amain(a: argparse.Namespace) -> None:
    r = Rec(a.ann, a.out)
    insts = await r.refresh_candidates()
    log.info("candidates: %d OKX perps whose coin has no Upbit KRW market", len(insts))
    feeds = [r.feed(insts[k:k + CHUNK]) for k in range(0, len(insts), CHUNK)]
    await asyncio.gather(r.tail(), r.refresher(), r.janitor(), *feeds)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    asyncio.run(amain(a))


if __name__ == "__main__":
    main()
