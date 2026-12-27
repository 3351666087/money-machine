"""Live Upbit watcher (mslab, no orders): how soon after publication do we see a listing / delisting / caution, and
what does OKX show at that moment?

Two sources, each inside Upbit's own limits:
  up_markets  the quotation API market list (api.upbit.com/v1/market/all?isDetails=true; documented limit 10/s and
              600/min per IP, shown in the Remaining-Req header; not cached; ETag -> 304 with no body when unchanged),
              every MARKETS_S. Logs new and removed markets and official warning changes at once (with OKX prices),
              and KRW markets' automatic caution flags once two polls in a row agree (they flap between polls).
              Open question it answers: does a new market appear here when the notice is published, or only when
              trading opens?
  up_trade    the notice list the Upbit web page uses (pub-info.upbit.com, category=trade, Cloudflare cache max-age 1 s),
              every TRADE_S. Upbit allows one IP about 10-13 requests a minute on its notice hosts (measured
              2026-12-19: 13/30 OK at one request per 2 s, 12/40 at 1.2 s, then HTTP 429), so the default is one per 8 s.
  up_trade2   the same list from Upbit's other notice host (api-manager.upbit.com; measured 10/40 OK at 1.2 s), every
              TRADE2_S, offset by half a period, off unless --trade2-s > 0. If the two hosts count requests separately,
              the pair sees a notice twice as often; if they share one counter, the 429s show it and both slow down.
              A notice whose listed_at changes (Upbit updates the same notice, e.g. a new trading start time) is
              logged again with type "update".
  (up_all     category=all, off unless --all-s > 0)
Third-party relays (keys in FEEDS_ENV, one per line: CLW_KEY=..., CLW_FAST_KEY=..., PK_KEY=...; each key is bound to this server's IPv4,
so connections go out over IPv4). Every message is logged raw with its local receive time (OUT/feeds.jsonl); a listing
the follower trades becomes a 'seen' record like the polling ones (key clw / pk), with first_of_keys for whichever
source reports the coin set first within 10 minutes; a minute line per relay goes to polls.jsonl (state, seconds down,
heartbeat latency, the key's tier and days left):
  clw   CryptoListing.ws FreeDelayed key (wss://jp.cryptolisting.ws, X-API-Key header; title, ticker, publisher,
        listingType, markets, detectedTimestampUs, dispatchTimestampUs; +240 ms after their detection; Upbit, Bithumb
        and Binance listings through clw_parse, the same population as the channel's posts)
  clwf  CryptoListing.ws SpeedTrial key (+1 ms, title and ticker redacted): raw timing only, never a 'seen' record
  pk    PKCryptolisting (wss://tokyo.pkcryptolisting.com, auth message; title, symbol - '***' on the free key -,
        category, detectedTime KST, url)
  clwtg CryptoListing's public Telegram channel @CLWfeed (no key), read from its web preview
        https://t.me/s/CLWfeed?after=<last post> every TG_S (default 2 s; ~20 KB). Each post: "UPBIT Listing Notice –
        $A, $B" plus "Detected (UTC): <µs time>"; the channel posts 150 ms after their own detection. It names no
        market, so an Upbit listing from it is kind up_list_tg (market unknown) until the polling record brings the
        title. Measured 2026-12-19 on five Upbit notices (12-17..12-18): their detection - Upbit listed_at (whole
        seconds) = +0.5..+1.8 s, against ~+4.5 s on average for one poll every 8 s.
Listing records from all sources are deduplicated by coin set (any listing kind) within 10 minutes: the first source
to report the coins gets first_of_keys and starts the recorder.
Requests come from this one server. On HTTP 429 the notice lists go quiet (2, 4, 8, then 10 min between probes,
PAUSE_S); the market list and the channel are polled 4x slower for 10 minutes. A notice that shows up more than
OLD_S after its stated time (an older page of the list) is logged as OLD, never as new.
A notice / market change is 'seen' at the local receive time of the first response that shows it (what exists at
start-up is known, not new). For one with an OKX USDT perp it immediately reads the OKX ticker (last, bid, ask): the
prices a taker order sent at that moment would have met.

Writes OUT/seen.jsonl (new notices), OUT/markets.jsonl (market list changes) and OUT/polls.jsonl (one line per source
per minute: polls, 304s, errors, 429s, round trip p50/p90 ms, cache status, lowest Remaining-Req). Clock: chrony/NTP.
  python -m moneymachine.mslab.ann_watch --out DIR [--markets-s 0.5] [--trade-s 8] [--trade2-s 0] [--all-s 0] [--tg-s 1] [--tgweb FILE]
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import logging
import os
import html
import re
import socket
import time
import traceback

import httpx
import websockets

from moneymachine.mslab.study_announce import STABLE, classify

LIST = "https://pub-info.upbit.com/api/v1/announcements"
LIST2 = "https://api-manager.upbit.com/api/v1/announcements"
FEEDS_ENV = "/opt/money-machine/mslab/feeds.env"
CLW_WS = "wss://jp.cryptolisting.ws"
PK_WS = "wss://tokyo.pkcryptolisting.com"
SILENCE_S = 65          # no frame for this long = a dead relay connection (CryptoListing: heartbeat every 30 s)
KEY_RETRY_S = 1800      # a refused / expired relay key: one try every 30 min
PAUSE_S = (120, 240, 480, 600)  # Upbit notice list after HTTP 429: silence before the 1st, 2nd, 3rd, later probes
OLD_S = 1800            # a notice first seen this long after its stated time is an older page of the list, not new
# listing kinds -> the exchange family whose notices count as one event (first_coinset): a Bithumb or Binance notice
# about a coin never makes an Upbit listing of the same coin "not first" (the live follower enters only on first)
FAMILY = {"up_list_krw": "upbit", "up_list_other": "upbit", "up_list_tg": "upbit", "bt_list_tg": "bithumb",
          "bn_list_spot_tg": "binance_spot", "bn_list_perp_tg": "binance_perp"}
LISTING = tuple(FAMILY)
TG_URL = "https://t.me/s/{}"
TG_POST = re.compile(r'data-post="[^"/]+/(\d+)"(.*?)(?=data-post="|\Z)', re.S)
TG_TEXT = re.compile(r'<div class="tgme_widget_message_text[^>]*>(.*?)</div>', re.S)
TG_KIND = {"listing notice": "up_list_tg", "delisting notice": "up_delist", "caution designated": "up_caution",
           "caution released": "up_caution_off"}
MARKETS = "https://api.upbit.com/v1/market/all"
OKX = "https://www.okx.com"
log = logging.getLogger("ann_watch")


def unit_strip(c: str) -> str:
    """Binance's multiplier contracts (1000CATUSDT, 1MBABYDOGEUSDT) -> the coin (CAT, BABYDOGE), as OKX names it."""
    for pre in ("1000000", "1000", "1M"):
        if c.startswith(pre) and len(c) > len(pre) + 1:
            return c[len(pre):]
    return c


def other_listing(ex: str, typ: str, rest: str, text: str, coins: list[str]) -> tuple[str | None, list[str]]:
    """A Bithumb or Binance post of the channel -> (kind, coins) when it is a listing the follower can test
    (research/2026-12-19_其他交易所上币跟随_探索.md), else (None, []).
      BITHUMB Listing Notice – $X[, $Y]                        -> bt_list_tg (KRW; a stated non-KRW market: skipped)
      BINANCE Listing Announcement – $X + "Binance Will List …" -> bn_list_spot_tg
      … + "Binance Futures Will Launch USDⓈ-Margined XUSDT Perpetual …" -> bn_list_perp_tg, the coins with a USDT
        contract only (USDC-only launches of existing coins and TradFi contracts are not listings)"""
    if ex == "BITHUMB" and typ == "listing notice":
        mk = re.search(r"\(([A-Z, ]+)\)\s*$", rest)
        if mk and "KRW" not in mk.group(1):
            return None, []
        return ("bt_list_tg", coins) if coins else (None, [])
    if ex == "BINANCE" and typ == "listing announcement":
        lines = [x.strip() for x in text.strip().split("\n")[1:] if x.strip() and not x.startswith("Detected")]
        title = lines[0] if lines else ""
        if re.match(r"Binance Will List\b", title):
            return ("bn_list_spot_tg", coins) if coins else (None, [])
        if title.startswith("Binance Futures Will Launch") and "TradFi" not in title:
            usdt = [unit_strip(c) for c in coins if f"{c}USDT" in title]
            return ("bn_list_perp_tg", usdt) if usdt else (None, [])
    return None, []


def _named(c: str, title: str) -> bool:
    return re.search(rf"(?<![A-Z0-9]){re.escape(c)}(?![A-Z0-9])", title) is not None


def clw_parse(m: dict) -> tuple[str, list[str], dict] | None:
    """A CryptoListing.ws message -> (title, coins, extra) for on_feed when it is a listing the follower trades, else
    None: welcome, heartbeat, changelog, renewal_notice, error, test_announcement and types not known yet, delistings,
    cautions, tags, airdrops, Robinhood, Binance 'Will Add' / Alpha / TradFi, and SpeedTrial's redacted announcements
    (ticker ""). All of them stay in feeds.jsonl raw. The population is the channel's (other_listing), read from the
    exchange's own title:
      upbit   spot_listing                                 -> kind from the title in on_feed (its coins must equal
                                                              the relay's ticker), else from markets: KRW ->
                                                              up_list_krw, no KRW -> up_list_other, absent -> up_list_tg
      bithumb spot_listing, unless the title names only a BTC market        -> bt_list_tg
      binance spot_listing "Binance Will List ..."                          -> bn_list_spot_tg
              futures_listing "Binance Futures Will Launch ..." (no TradFi) -> bn_list_perp_tg, USDT contracts only
    Bithumb / Binance coins are kept only if the title names them."""
    if not isinstance(m, dict) or m.get("type") != "announcement":
        return None
    pub, lt = str(m.get("publisher") or "").lower(), str(m.get("listingType") or "")
    title = str(m.get("title") or "")
    tickers = list(dict.fromkeys(t.strip().upper() for t in str(m.get("ticker") or "").split(",") if t.strip()))
    if not title or not tickers:
        return None
    extra = {"listingType": lt, "detected_us": m.get("detectedTimestampUs"), "dispatch_us": m.get("dispatchTimestampUs"),
             "abnormal": bool(m.get("abnormalDetectionLatency"))}
    if pub == "upbit" and lt == "spot_listing":
        mk = m.get("markets")
        hint = "up_list_tg" if not mk else ("up_list_krw" if "KRW" in str(mk).split(",") else "up_list_other")
        return title, tickers, {**extra, "kind_hint": hint, "markets": mk}
    if pub == "bithumb" and lt == "spot_listing":
        if re.search(r"BTC\s*마켓", title) and not re.search(r"원화|KRW", title):
            return None
        kind, coins = "bt_list_tg", [c for c in tickers if _named(c, title)]
    elif pub == "binance" and lt == "spot_listing" and re.match(r"Binance Will List\b", title):
        kind, coins = "bn_list_spot_tg", [c for c in tickers if _named(c, title)]
    elif (pub == "binance" and lt == "futures_listing" and title.startswith("Binance Futures Will Launch")
          and "TradFi" not in title):
        kind, coins = "bn_list_perp_tg", list(dict.fromkeys(unit_strip(c) for c in tickers if f"{c}USDT" in title))
    else:
        return None
    return (title, coins, {**extra, "kind_hint": kind}) if coins else None


def new_stats() -> dict:
    return {"polls": 0, "n304": 0, "err": 0, "r429": 0, "rtt": [], "cache": {}, "min_sec": None}


class Watch:
    def __init__(self, out: str):
        self.out = out
        os.makedirs(out, exist_ok=True)
        self.known: dict[str, set[int]] = {}
        self.first_seen: dict[int, float] = {}
        self.listed_at: dict[int, str] = {}
        self.coinsets: dict[tuple, float] = {}       # (kind, coins) -> first time any source reported it
        self.okx_perps: set[str] = set()
        self.okx_at = 0.0
        self.caution_ok: dict[str, dict] = {}
        self.caution_pending: dict[str, tuple] = {}
        self.anomaly_at: dict[tuple, float] = {}
        self.okx = httpx.AsyncClient(base_url=OKX, timeout=5)

    def write(self, name: str, rec: dict) -> None:
        with open(os.path.join(self.out, name), "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def anomaly(self, key: str, e: Exception, resp: httpx.Response | None = None) -> None:
        """An answer the code did not expect: logged with its first 600 characters to anomalies.jsonl (the journal keeps
        only ~3 days), at most once a minute per source and error; the caller goes on with its next request.
        2026-12-23/24 the watcher died 7 times, 16-65 s blind each time, within a minute of Upbit publishing or editing
        a notice; the traces were gone from the journal. An HTTP 200 with "data": null did kill it (reproduced)."""
        k, now = (key, type(e).__name__, str(e)[:80]), time.time()
        if now - self.anomaly_at.get(k, 0.0) < 60:
            return
        self.anomaly_at[k] = now
        self.write("anomalies.jsonl", {
            "t": round(now, 3), "key": key, "error": f"{type(e).__name__}: {e}"[:300],
            "status": resp.status_code if resp is not None else None,
            "cf_cache": resp.headers.get("cf-cache-status") if resp is not None else None,
            "body": resp.text[:600] if resp is not None else None,
            "where": [f"{f.name}:{f.lineno}" for f in traceback.extract_tb(e.__traceback__)][-4:]})
        log.warning("%s: unexpected answer, %s: %s", key, type(e).__name__, str(e)[:200])

    async def keep(self, name: str, start) -> None:
        """Run a source for ever: if it fails in a way its own loop does not handle, note it and start it again, so one
        source never takes the others down."""
        while True:
            try:
                await start()
                return
            except Exception as e:      # noqa: BLE001 - noted, then restarted
                self.anomaly(name, e)
                await asyncio.sleep(1.0)

    def flush_stats(self, key: str, minute: int, st: dict) -> None:
        rt = sorted(st["rtt"])
        self.write("polls.jsonl", {"key": key, "minute": minute * 60, "polls": st["polls"], "n304": st["n304"], "err": st["err"],
                                   "r429": st["r429"], "rtt_p50": round(rt[len(rt) // 2], 1) if rt else None,
                                   "rtt_p90": round(rt[int(len(rt) * 0.9)], 1) if rt else None, "cache": st["cache"],
                                   "min_remaining_sec": st["min_sec"], **({"paused": st["paused"]} if st.get("paused") else {})})

    async def refresh_okx(self) -> None:
        if time.time() - self.okx_at < 3600:
            return
        try:
            r = await self.okx.get("/api/v5/public/instruments", params={"instType": "SWAP"})
            # crypto perps only (instCategory "1"): OKX also lists stock ("3") and commodity ("4") USDT perps, and a
            # coin's ticker can equal a stock's (2026-12-19: 288 crypto, 259 stock, 9 commodity)
            self.okx_perps = {x["instId"] for x in r.json()["data"]
                              if x["instId"].endswith("-USDT-SWAP") and str(x.get("instCategory", "1")) == "1"}
            self.okx_at = time.time()
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
            log.warning("okx instruments: %s", e)

    async def ticker(self, inst: str) -> dict:
        t0 = time.time()
        try:
            d = (await self.okx.get("/api/v5/market/ticker", params={"instId": inst})).json()["data"][0]
            return {"inst": inst, "sent_ms": round(t0 * 1000, 1), "recv_ms": round(time.time() * 1000, 1),
                    "last": d["last"], "bid": d["bidPx"], "ask": d["askPx"], "okx_ts": int(d["ts"])}
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as e:
            return {"inst": inst, "error": str(e)}

    def insts_for(self, coins: list[str]) -> list[str]:
        return [f"{s}-USDT-SWAP" for s in dict.fromkeys(coins) if s not in STABLE and f"{s}-USDT-SWAP" in self.okx_perps]

    async def tickers_after(self, key: str, rid, insts: list[str]) -> None:
        """OKX tickers at the moment of a listing, written after the seen record (which the executor trades on) as
        {"type": "tickers"}: no seen_ms, so readers of listing records skip it, and not "update" (upbit_rec reads a
        notice body on those)."""
        tick = list(await asyncio.gather(*(self.ticker(i) for i in insts)))
        self.write("seen.jsonl", {"type": "tickers", "key": key, "id": rid, "t_ms": round(time.time() * 1000, 1),
                                  "okx": insts, "tickers": tick})

    def first_coinset(self, kind: str | None, coins: list[str], seen: float) -> bool:
        """True if no source has reported this coin set as a listing (any listing kind) in the last 10 minutes."""
        if kind not in LISTING or not coins:
            return True
        k = (FAMILY.get(kind, "listing"), tuple(sorted(set(coins))))
        t = self.coinsets.get(k)
        if t is not None and seen - t < 600:
            return False
        self.coinsets[k] = seen
        return True

    def is_old(self, key: str, n: dict, seen: float) -> bool:
        """A notice missing from the list at start whose stated time is more than OLD_S back is an older page of the
        list, not a new notice: logged, never a 'seen' record. 2026-12-20 19:02:56 UTC one answer (Cloudflare
        REVALIDATED) held ten trade notices from 11-19..11-27, which reached the follower as new (it skipped them as
        late) and the daily report as the latest notice."""
        try:
            age = seen - dt.datetime.fromisoformat(n["first_listed_at"]).timestamp()
        except (KeyError, TypeError, ValueError):
            return False
        if age <= OLD_S:
            return False
        log.info("OLD %s %s stated %.1f h before it showed up, not new: %s", key, n["id"], age / 3600, n["title"][:50])
        return True

    async def on_new(self, key: str, n: dict, seen: float, resp: httpx.Response, sent: float) -> None:
        stated = int(dt.datetime.fromisoformat(n["first_listed_at"]).timestamp() * 1000)
        k0 = classify("upbit", n["title"])
        first = n["id"] not in self.first_seen and self.first_coinset(k0[0] if k0 else None, k0[2] if k0 else [], seen)
        if n["id"] not in self.first_seen:
            self.first_seen[n["id"]] = seen
        rec = {"key": key, "id": n["id"], "title": n["title"], "category": n.get("category"),
               "stated_ms": stated, "listed_at": n.get("listed_at"), "seen_ms": round(seen * 1000, 1),
               "seen_minus_stated_ms": round(seen * 1000 - stated), "first_of_keys": first,
               "poll_sent_ms": round(sent * 1000, 1), "cf_cache": resp.headers.get("cf-cache-status"),
               "age": resp.headers.get("age"), "cf_ray": resp.headers.get("cf-ray")}
        k = classify("upbit", n["title"])
        if k:
            kind, side, syms = k
            # kind and coins also when another source reported the coins first: upbit_rec links that source's record
            # to this one (notice id, stated time, market kind) through them, and the listing executor reads the kind
            rec.update(kind=kind, side=side, coins=syms)
            if first:
                rec["okx"] = self.insts_for(syms)
        self.write("seen.jsonl", rec)
        log.info("NEW %s %s +%d ms %s %s", key, n["id"], rec["seen_minus_stated_ms"], n["title"][:50], rec.get("okx", ""))
        if k and first and rec.get("okx"):
            await self.tickers_after(key, n["id"], rec["okx"])

    async def on_feed(self, key: str, title: str, tickers: list[str], seen: float, extra: dict) -> None:
        """A relay's Upbit message. kind from the title if readable, else from the relay's own fields."""
        other = str(extra.get("kind_hint") or "").startswith(("bt_", "bn_"))     # Bithumb / Binance via the channel
        k = classify("upbit", title) if title and "*" not in title and not other else None
        coins = [c.strip() for c in tickers if c and c.strip() and "*" not in c] or (k[2] if k else [])
        kind = k[0] if k else extra.get("kind_hint")
        # the relay's own ticker list must name the coins of the exchange's title: if not, this record enters nothing
        # (and claims no coin set: the polling record or the channel's post, which come later, still can)
        mismatch = bool(k and k[2] and set(coins) != set(k[2]))
        m = re.search(r"[?&]id=(\d+)", extra.get("url") or "")
        nid = int(m.group(1)) if m else None
        first = self.first_coinset(kind, coins, seen) if kind in LISTING and not mismatch else False
        if nid is not None and first:
            self.first_seen.setdefault(nid, seen)
        rid = nid if nid is not None else (f"{key}-{extra['post']}" if extra.get("post") else f"{key}{int(seen * 1000)}")
        rec = {"key": key, "id": rid, "title": title, "seen_ms": round(seen * 1000, 1),
               "first_of_keys": first, "kind": kind, "coins": coins, **{f"feed_{a}": b for a, b in extra.items()}}
        if mismatch:
            rec["coin_mismatch"] = sorted(set(k[2]))
            log.warning("FEED %s: relay coins %s != title coins %s, no entry from this record", key, coins, k[2])
        if kind in LISTING and first:
            rec["okx"] = self.insts_for(coins)
        self.write("seen.jsonl", rec)
        log.info("FEED %s %s first=%s %s %s", key, kind, first, coins, title[:50])
        if kind in LISTING and first and rec.get("okx"):
            await self.tickers_after(key, rid, rec["okx"])

    async def relay(self, key: str, url: str, headers: dict, auth: dict | None, parse, ping: float | None = 15) -> None:
        """A WebSocket relay, reconnecting. Every message goes raw to feeds.jsonl with its receive time; parse(msg) ->
        (title, coins, extra) or None decides what reaches on_feed (parse None: timing only, nothing reaches it).
        A minute line in polls.jsonl: messages (polls), failed connections (err), state (connecting / connected /
        retrying / limited / expired), seconds down, heartbeat latency as rtt_p50/p90 (our receive - the server's
        stamp), the key's tier and seconds left (from welcome). SILENCE_S without a frame = a dead connection. A
        refused key (HTTP 401 / 403, or a close with key_expired / key_invalidated): state expired, one try per
        KEY_RETRY_S. Other failures: retry after 3 s, doubling to 120 s; back to 3 s after a connection that lasted
        a minute."""
        st = {"msgs": 0, "err": 0, "r429": 0, "lat": [], "state": "connecting", "down_since": time.time(),
              "tier": None, "expires_at": None}

        async def minutes() -> None:
            while True:
                await asyncio.sleep(60.05 - time.time() % 60)
                now = time.time()
                lat = sorted(st["lat"])
                self.write("polls.jsonl", {
                    "key": key, "minute": (int(now // 60) - 1) * 60, "polls": st["msgs"], "n304": 0, "err": st["err"],
                    "r429": st["r429"], "rtt_p50": round(lat[len(lat) // 2], 1) if lat else None,
                    "rtt_p90": round(lat[int(len(lat) * 0.9)], 1) if lat else None, "state": st["state"],
                    "down_s": round(now - st["down_since"]) if st["down_since"] else 0, "tier": st["tier"],
                    "expires_in_s": round(st["expires_at"] - now) if st["expires_at"] else None})
                st.update(msgs=0, err=0, r429=0, lat=[])

        flush = asyncio.create_task(minutes())
        wait, since = 3.0, time.time()
        try:
            while True:
                try:
                    async with websockets.connect(url, additional_headers=headers, family=socket.AF_INET,
                                                  ping_interval=ping, max_size=2**22, open_timeout=10) as ws:
                        if auth:
                            await ws.send(json.dumps(auth))
                        log.info("%s: connected to %s", key, url)
                        st.update(state="connected", down_since=None)
                        since = time.time()
                        while True:
                            raw = await asyncio.wait_for(ws.recv(), timeout=SILENCE_S)
                            seen = time.time()
                            st["msgs"] += 1
                            txt = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
                            self.write("feeds.jsonl", {"src": key, "recv_ms": round(seen * 1000, 1), "raw": txt[:4000]})
                            try:
                                m = json.loads(txt)
                            except ValueError:
                                continue
                            for msg in (m if isinstance(m, list) else [m]):
                                if not isinstance(msg, dict):
                                    continue
                                typ = str(msg.get("type", ""))
                                if typ == "heartbeat" and msg.get("timestampNs"):
                                    st["lat"].append(seen * 1000 - float(msg["timestampNs"]) / 1e6)
                                elif typ == "welcome":
                                    exp = msg.get("expiresInSecs")
                                    st.update(tier=msg.get("tier"), expires_at=seen + float(exp) if exp is not None else None)
                                    log.info("%s: welcome, tier %s, key expires in %s", key, msg.get("tier"),
                                             f"{float(exp) / 86400:.1f} days" if exp is not None else "never")
                                elif typ == "renewal_notice":
                                    log.warning("%s: %s", key, str(msg.get("title"))[:200])
                                if parse is None or "test" in typ.lower():
                                    continue        # timing-only relays; relays' test announcements are never events
                                got = parse(msg)
                                if got:
                                    title, coins, extra = got
                                    await self.on_feed(key, title, coins, seen, extra)
                except Exception as e:      # noqa: BLE001 - reconnect on anything
                    now = time.time()
                    if st["down_since"] is None:
                        st["down_since"] = now
                    st["err"] += 1
                    status = getattr(getattr(e, "response", None), "status_code", None)
                    reason = str(getattr(getattr(e, "rcvd", None), "reason", "") or "")
                    if status in (401, 403) or reason in ("key_expired", "key_invalidated"):
                        st["state"], delay = "expired", KEY_RETRY_S
                    elif status == 429:
                        st["state"], delay = "limited", 120.0
                        st["r429"] += 1
                    else:
                        wait = 3.0 if now - since > 60 else min(wait * 2, 120.0)
                        st["state"], delay = "retrying", wait
                    since = now
                    log.warning("%s: %s %s; reconnecting in %.0f s", key, type(e).__name__, str(e)[:200], delay)
                    await asyncio.sleep(delay)
        finally:
            flush.cancel()

    def on_update(self, key: str, n: dict, seen: float) -> None:
        la = n.get("listed_at")
        if la is None or self.listed_at.get(n["id"]) in (None, la):
            self.listed_at.setdefault(n["id"], la)
            return
        self.listed_at[n["id"]] = la
        k = classify("upbit", n["title"])
        self.write("seen.jsonl", {"type": "update", "key": key, "id": n["id"], "title": n["title"], "listed_at": la,
                                  "seen_ms": round(seen * 1000, 1), "kind": k[0] if k else None, "coins": k[2] if k else None})
        log.info("UPDATED %s %s %s %s", key, n["id"], la, n["title"][:50])

    async def poll(self, key: str, url: str, params: dict, period: float, offset: float = 0.0) -> None:
        """Upbit's notice list every period s. HTTP 429: no request at all for PAUSE_S[n] (2, 4, 8, then 10 min
        between probes) until one is answered; minute lines go on (polls 0, 'paused' = the polls skipped).
        Measured 2026-12-19/20: Upbit blocks this IP now and then for ~30 min while our rate is unchanged (450 an hour,
        ~92 % answered from Cloudflare's cache), and probing every 32 s did not shorten a block."""
        c = httpx.AsyncClient(timeout=5, headers={"Accept": "application/json"})
        st, minute, nxt = new_stats(), int(time.time() // 60), time.time() + offset - period
        pause_until, strikes = 0.0, 0
        await asyncio.sleep(offset)
        while True:
            nxt = max(nxt + period, time.time())
            if time.time() < pause_until:
                st["paused"] = st.get("paused", 0) + 1
                m = int(time.time() // 60)
                if m != minute:
                    self.flush_stats(key, minute, st)
                    st, minute = new_stats(), m
                await asyncio.sleep(max(0.0, nxt - time.time()))
                continue
            sent, r = time.time(), None
            try:
                r = await c.get(url, params=params)
                recv = time.time()
                st["polls"] += 1
                st["rtt"].append((recv - sent) * 1000)
                cs = r.headers.get("cf-cache-status", "-")
                st["cache"][cs] = st["cache"].get(cs, 0) + 1
                if r.status_code == 429:
                    st["r429"] += 1
                    pause = PAUSE_S[min(strikes, len(PAUSE_S) - 1)]
                    strikes += 1
                    pause_until = time.time() + pause
                    log.warning("%s: 429, no requests for %.0f min", key, pause / 60)
                elif r.status_code == 200:
                    if strikes:
                        log.info("%s: answered again after %d x 429", key, strikes)
                    strikes = 0
                    ns = r.json()["data"]["notices"]
                    if key not in self.known:
                        self.known[key] = {n["id"] for n in ns}
                        log.info("%s: %d notices known at start", key, len(ns))
                    else:
                        for n in ns:
                            if n["id"] not in self.known[key]:
                                self.known[key].add(n["id"])
                                try:
                                    if self.is_old(key, n, recv):
                                        continue
                                    await self.on_new(key, n, recv, r, sent)
                                except Exception as e:      # noqa: BLE001
                                    self.known[key].discard(n["id"])    # incomplete now: read again on the next poll
                                    st["err"] += 1
                                    self.anomaly(key, e, r)
                    for n in ns:
                        if n.get("title"):
                            self.on_update(key, n, recv)
                else:
                    st["err"] += 1
            except httpx.HTTPError as e:
                st["err"] += 1
                log.warning("%s: %s %s", key, type(e).__name__, e)
            except Exception as e:      # noqa: BLE001 - an odd answer costs one poll, not the watcher
                st["err"] += 1
                self.anomaly(key, e, r)
            m = int(time.time() // 60)
            if m != minute:
                self.flush_stats(key, minute, st)
                st, minute = new_stats(), m
            await asyncio.sleep(max(0.0, nxt - time.time()))

    async def poll_tg(self, key: str, channel: str, period: float) -> None:
        """A public Telegram channel through its web preview; new posts -> feeds.jsonl, Upbit ones -> on_feed."""
        c = httpx.AsyncClient(timeout=8, transport=httpx.AsyncHTTPTransport(local_address="0.0.0.0"),
                              headers={"Accept": "text/html", "Accept-Encoding": "gzip"})
        last, st, minute, slow_until, nxt = None, new_stats(), int(time.time() // 60), 0.0, time.time()
        while True:
            nxt = max(nxt + period * (4 if time.time() < slow_until else 1), time.time())
            sent = time.time()
            try:
                r = await c.get(TG_URL.format(channel), params={"after": last} if last else None)
                recv = time.time()
                st["polls"] += 1
                st["rtt"].append((recv - sent) * 1000)
                if r.status_code == 200:
                    posts = sorted((int(pid), blk) for pid, blk in TG_POST.findall(r.text))
                    if last is None:
                        last = posts[-1][0] if posts else None
                        log.info("%s: @%s, last post %s at start", key, channel, last)
                    else:
                        for pid, blk in posts:
                            if pid > last:
                                last = pid
                                await self.on_tg_post(key, channel, pid, blk, recv, sent)
                elif r.status_code == 429:
                    st["r429"] += 1
                    slow_until = time.time() + 600
                    log.warning("%s: 429, slowing down for 10 min", key)
                else:
                    st["err"] += 1
            except httpx.HTTPError as e:
                st["err"] += 1
                log.warning("%s: %s %s", key, type(e).__name__, e)
            except Exception as e:      # noqa: BLE001
                st["err"] += 1
                self.anomaly(key, e)
            m = int(time.time() // 60)
            if m != minute:
                self.flush_stats(key, minute, st)
                st, minute = new_stats(), m
            await asyncio.sleep(max(0.0, nxt - time.time()))

    async def on_tg_post(self, key: str, channel: str, pid: int, blk: str, seen: float, sent: float) -> None:
        m = TG_TEXT.search(blk)
        text = html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"<br\s*/?>", "\n", m.group(1)))) if m else ""
        tm = re.search(r'datetime="([^"]+)"', blk)
        await self.on_tg_text(key, channel, pid, text, tm.group(1) if tm else None, seen, {"poll_sent_ms": round(sent * 1000, 1)})

    async def on_tg_text(self, key: str, channel: str, pid, text: str, post_time, seen: float, more: dict) -> None:
        det = re.search(r"Detected \(UTC\):\s*([0-9T:.\-]+)Z?", text)
        det_ms = (dt.datetime.fromisoformat(det.group(1)).replace(tzinfo=dt.timezone.utc).timestamp() * 1000) if det else None
        self.write("feeds.jsonl", {"src": key, "recv_ms": round(seen * 1000, 1), **more,
                                   "post": f"{channel}/{pid}", "post_time": post_time,
                                   "detected_ms": det_ms, "raw": text[:2000]})
        head = text.strip().split("\n", 1)[0]
        h = re.match(r"(\w+)\s+(.+?)\s+[\u2013\-]\s+(.*)", head)
        if not h:
            return
        ex, typ = h.group(1).upper(), h.group(2).strip().lower()
        coins = re.findall(r"\$([A-Z0-9]+)", h.group(3))
        if ex == "UPBIT":
            hint = TG_KIND.get(typ, typ.replace(" ", "_"))
        else:
            hint, coins = other_listing(ex, typ, h.group(3), text, coins)
            if hint is None:
                return                                  # delistings, tags, Will Add, Alpha, TradFi: feeds.jsonl only
        await self.on_feed(key, head, coins, seen, {"kind_hint": hint, "post": pid, "detected_ms": det_ms, **more})

    async def tail_tgweb(self, key: str, channel: str, path: str) -> None:
        """Posts pushed to the official Telegram web client (tg_web.py run) -> the same handling as the t.me preview.
        seen = the browser's receive time; the tail adds at most ~20 ms (logged as tail_lag_ms)."""
        try:
            pos = os.path.getsize(path)                 # there at start: only what comes after
        except OSError:
            pos = 0                                     # appears later: all of it
        log.info("%s: tailing %s from byte %d", key, path, pos)
        last_hb = 0.0
        while True:
            try:
                size = os.path.getsize(path)
            except OSError:
                await asyncio.sleep(0.2)
                continue
            if size < pos:                              # truncated or replaced
                pos = 0
                log.info("%s: %s was replaced; reading it from the start", key, path)
            if size == pos:
                await asyncio.sleep(0.02)
                continue
            with open(path, "rb") as f:
                f.seek(pos)
                chunk = f.read(size - pos)
            end = chunk.rfind(b"\n")
            if end < 0:
                await asyncio.sleep(0.02)
                continue
            pos += end + 1
            for line in chunk[:end].decode("utf-8", "replace").splitlines():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("type") == "hb" and time.time() - last_hb > 600:
                    last_hb = time.time()
                    log.info("%s: alive, %s posts since start, state %s", key, r.get("posts"), r.get("state"))
                if r.get("type") != "post":
                    continue
                recv = float(r.get("recv_ms") or time.time() * 1000) / 1000
                pid = r.get("post")
                if pid is None:                         # Web K's data-mid is 2**32 + the channel's post id
                    try:
                        pid = int(r.get("mid")) % 2**32
                    except (TypeError, ValueError):
                        pid = r.get("mid")
                try:
                    await self.on_tg_text(key, channel, pid, str(r.get("text") or ""), r.get("date"), recv,
                                          {"tail_lag_ms": round(time.time() * 1000 - recv * 1000, 1), "web_mid": r.get("mid")})
                except Exception as e:      # noqa: BLE001 - one odd post never stops the push
                    self.anomaly(key, e)

    async def poll_markets(self, period: float) -> None:
        key = "up_markets"
        c = httpx.AsyncClient(timeout=5, headers={"Accept": "application/json", "Accept-Encoding": "gzip"})
        etag, prev = None, None
        st, minute, slow_until, nxt = new_stats(), int(time.time() // 60), 0.0, time.time()
        while True:
            nxt = max(nxt + period * (4 if time.time() < slow_until else 1), time.time())
            sent, r = time.time(), None
            try:
                r = await c.get(MARKETS, params={"isDetails": "true"}, headers={"If-None-Match": etag} if etag else {})
                recv = time.time()
                st["polls"] += 1
                st["rtt"].append((recv - sent) * 1000)
                m_ = re.search(r"sec=(\d+)", r.headers.get("remaining-req", ""))
                sec = int(m_.group(1)) if m_ else None
                if sec is not None:
                    st["min_sec"] = sec if st["min_sec"] is None else min(st["min_sec"], sec)
                if r.status_code == 304:
                    st["n304"] += 1
                elif r.status_code == 200:
                    etag = r.headers.get("etag")
                    cur = {x["market"]: x for x in r.json()}
                    if prev is None:
                        log.info("%s: %d markets known at start (%d KRW)", key, len(cur), sum(k.startswith("KRW-") for k in cur))
                    else:
                        await self.market_diff(prev, cur, recv, sent)
                    prev = cur
                elif r.status_code == 429:
                    st["r429"] += 1
                    slow_until = time.time() + 600
                    log.warning("%s: 429, slowing down for 10 min", key)
                else:
                    st["err"] += 1
                if sec is not None and sec <= 2:
                    nxt = max(nxt, time.time() + 1.0)
            except httpx.HTTPError as e:
                st["err"] += 1
                log.warning("%s: %s %s", key, type(e).__name__, e)
            except Exception as e:      # noqa: BLE001
                st["err"] += 1
                self.anomaly(key, e, r)
            m = int(time.time() // 60)
            if m != minute:
                self.flush_stats(key, minute, st)
                st, minute = new_stats(), m
            await asyncio.sleep(max(0.0, nxt - time.time()))

    async def market_diff(self, prev: dict, cur: dict, seen: float, sent: float) -> None:
        base = {"seen_ms": round(seen * 1000, 1), "poll_sent_ms": round(sent * 1000, 1)}
        added = sorted(set(cur) - set(prev))
        if added:
            coins = sorted({k.split("-", 1)[1] for k in added})
            insts, tick = await self.tickers_for(coins)
            rec = {"type": "new_markets", **base, "markets": added, "coins": coins, "okx": insts, "tickers": tick,
                   "names": {k: cur[k].get("english_name") for k in added}}
            self.write("markets.jsonl", rec)
            log.info("NEW MARKETS %s okx %s", added, insts)
        removed = sorted(set(prev) - set(cur))
        if removed:
            self.write("markets.jsonl", {"type": "removed_markets", **base, "markets": removed})
            log.info("REMOVED MARKETS %s", removed)
        common = set(cur) & set(prev)
        warn = sorted(k for k in common if (cur[k].get("market_event") or {}).get("warning") != (prev[k].get("market_event") or {}).get("warning"))
        if warn:                                     # the official investment warning: log at once, with OKX prices
            coins = sorted({k.split("-", 1)[1] for k in warn})
            insts, tick = await self.tickers_for(coins)
            self.write("markets.jsonl", {"type": "warning_changes", **base, "okx": insts, "tickers": tick,
                                         "changes": {k: [(prev[k].get("market_event") or {}).get("warning"),
                                                         (cur[k].get("market_event") or {}).get("warning")] for k in warn}})
            log.info("WARNING CHANGES %s okx %s", warn, insts)
        # Automatic caution flags flap between polls (thin BTC/USDT markets, maybe out-of-sync backends): KRW markets
        # only, logged once the new state has been returned by two polls in a row.
        for k in common:
            if not k.startswith("KRW-"):
                continue
            new = (cur[k].get("market_event") or {}).get("caution")
            if new == self.caution_ok.get(k, (prev[k].get("market_event") or {}).get("caution")):
                self.caution_pending.pop(k, None)
                continue
            p = self.caution_pending.get(k)
            if p and p[0] == new:
                old = self.caution_ok.get(k, (prev[k].get("market_event") or {}).get("caution"))
                self.caution_ok[k] = new
                self.caution_pending.pop(k, None)
                self.write("markets.jsonl", {"type": "krw_caution", "market": k, "first_seen_ms": p[1], **base,
                                             "on": sorted(f for f, v in (new or {}).items() if v and not (old or {}).get(f)),
                                             "off": sorted(f for f, v in (old or {}).items() if v and not (new or {}).get(f))})
            else:
                self.caution_pending[k] = (new, base["seen_ms"])


async def okx_loop(w: Watch) -> None:
    while True:
        await asyncio.sleep(600)
        await w.refresh_okx()


async def amain(a: argparse.Namespace) -> None:
    w = Watch(a.out)
    w.write("anomalies.jsonl", {"t": round(time.time(), 3), "key": "start"})      # the monitor counts the restarts
    await w.refresh_okx()
    log.info("watching Upbit: market list every %.2f s, trade notices every %.2f s, all notices every %s s; %d OKX perps",
             a.markets_s, a.trade_s, a.all_s or "-", len(w.okx_perps))
    trade = {"os": "web", "page": 1, "per_page": 20, "category": "trade"}
    tasks = [w.keep("okx_loop", lambda: okx_loop(w)), w.keep("up_markets", lambda: w.poll_markets(a.markets_s)),
             w.keep("up_trade", lambda: w.poll("up_trade", LIST, trade, a.trade_s))]
    if a.trade2_s > 0:
        tasks.append(w.keep("up_trade2", lambda: w.poll("up_trade2", LIST2, trade, a.trade2_s, offset=a.trade2_s / 2)))
    if a.all_s > 0:
        tasks.append(w.keep("up_all", lambda: w.poll("up_all", LIST, {**trade, "category": "all"}, a.all_s)))
    if a.tg_s > 0:
        tasks.append(w.keep("clwtg", lambda: w.poll_tg("clwtg", "CLWfeed", a.tg_s)))
    if a.tgweb:
        tasks.append(w.keep("clwweb", lambda: w.tail_tgweb("clwweb", "CLWfeed", a.tgweb)))
    keys = {}
    if os.path.exists(a.feeds_env):
        for line in open(a.feeds_env):
            k_, _, v = line.strip().partition("=")
            if k_ and v and not k_.startswith("#"):
                keys[k_.strip()] = v.strip().strip('"').strip("'")
    # CryptoListing: the server pings every 15 s and sends a heartbeat every 30 s; we send nothing (client messages
    # are capped at 3 a minute), and SILENCE_S catches a dead connection
    if keys.get("CLW_KEY"):
        tasks.append(w.keep("clw", lambda: w.relay("clw", CLW_WS, {"X-API-Key": keys["CLW_KEY"]}, None, clw_parse, ping=None)))
    if keys.get("CLW_FAST_KEY"):                    # SpeedTrial key: +1 ms but title/ticker redacted -> timing only
        tasks.append(w.keep("clwf", lambda: w.relay("clwf", CLW_WS, {"X-API-Key": keys["CLW_FAST_KEY"]}, None, None, ping=None)))
    if keys.get("PK_KEY"):
        def pk(m: dict):
            if str(m.get("exchange", "")).lower() != "upbit" or not m.get("title"):
                return None
            return (m.get("title") or "", [str(m.get("symbol") or "")],
                    {"kind_hint": None, "category": m.get("category"), "detected": m.get("detectedTime"), "url": m.get("url"),
                     "type": m.get("type")})
        tasks.append(w.keep("pk", lambda: w.relay("pk", PK_WS, {}, {"type": "auth", "key": keys["PK_KEY"], "exchange": "Upbit"}, pk)))
    log.info("relays: %s", [k_ for k_ in ("CLW_KEY", "CLW_FAST_KEY", "PK_KEY") if keys.get(k_)] or "none (no keys in %s)" % a.feeds_env)
    await asyncio.gather(*tasks)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--markets-s", type=float, default=0.5)
    ap.add_argument("--trade-s", type=float, default=8.0)
    ap.add_argument("--trade2-s", type=float, default=0.0)
    ap.add_argument("--all-s", type=float, default=0.0)
    ap.add_argument("--tg-s", type=float, default=1.0)
    ap.add_argument("--tgweb", default="/opt/money-machine/mslab/ann/tgweb.jsonl",
                    help="tg_web.py run's output to tail as feed clwweb ('' = off)")
    ap.add_argument("--feeds-env", default=FEEDS_ENV)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    asyncio.run(amain(a))


if __name__ == "__main__":
    main()
