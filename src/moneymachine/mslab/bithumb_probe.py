"""How soon does Bithumb's own notice API show a new notice? (mslab, public data, no orders)

Why: CryptoListing's free WebSocket key ends about 2027-01-18; this is the free first-hand candidate for the follower's
Bithumb source (gate: 0.6 s after the relay's detection). The documented endpoint api.bithumb.com/v1/notices (one
request a second per IP) redirects to feed-api.bithumb.com, where Cloudflare may keep an answer for up to 4 hours. On
2026-12-22 the cached copy was dated 13:57:28 UTC, 4 h to the second after 09:57:28 and so 8 s after the newest notice
(published 09:57:20): the cache seems to be cleared at publication. Any notice measures that, listing or not.

Polls every PERIOD_S (half the documented rate); HTTP 429 or 403: silence for PAUSE_S[n].
OUT/notices.jsonl  each notice missing at start: published_at (KST, whole seconds), seen_ms, delay_ms, cache status, age
OUT/polls.jsonl    one line per ten minutes: polls, errors, refusals, median round trip
  python -m moneymachine.mslab.bithumb_probe --out DIR [--seconds N]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import time

import httpx

URL = "https://feed-api.bithumb.com/v1/notices"
PERIOD_S = 2.0
PAUSE_S = (120, 480, 1800)
KST = dt.timezone(dt.timedelta(hours=9))
log = logging.getLogger("bithumb_probe")


def new_notices(rows: list[dict], known: set[str], recv: float) -> list[dict]:
    """The notices not in ``known`` (updated in place), with their delay after the stated second."""
    out = []
    for n in rows:
        u = n.get("pc_url") or n.get("title")
        if u in known:
            continue
        known.add(u)
        pub = dt.datetime.strptime(n["published_at"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=KST).timestamp()
        out.append({"url": u, "title": n.get("title"), "categories": n.get("categories"), "published_at": n["published_at"],
                    "modified_at": n.get("modified_at"), "seen_ms": round(recv * 1000, 1),
                    "delay_ms": round((recv - pub) * 1000)})
    return out


def run(out: str, seconds: float | None = None, client: httpx.Client | None = None, period: float = PERIOD_S) -> dict:
    os.makedirs(out, exist_ok=True)
    c = client or httpx.Client(timeout=5, headers={"Accept": "application/json"})

    def write(name: str, rec: dict) -> None:
        with open(os.path.join(out, name), "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    known: set[str] | None = None
    end = time.time() + seconds if seconds else float("inf")
    tot, st, t_st, strikes = {"polls": 0, "err": 0, "refused": 0, "new": 0}, [], time.time(), 0
    while time.time() < end:
        t, wait = time.time(), period
        try:
            r = c.get(URL)
            recv = time.time()
            tot["polls"] += 1
            st.append((recv - t) * 1000)
            if r.status_code in (403, 429):
                tot["refused"] += 1
                wait = PAUSE_S[min(strikes, len(PAUSE_S) - 1)]
                strikes += 1
                log.warning("HTTP %d: silent for %d s", r.status_code, wait)
            else:
                rows = r.raise_for_status().json()
                strikes = 0
                if known is None:
                    known = set()
                    new_notices(rows, known, recv)
                    log.info("%d notices known at start", len(known))
                else:
                    for n in new_notices(rows, known, recv):
                        tot["new"] += 1
                        write("notices.jsonl", n | {"cf_cache": r.headers.get("cf-cache-status"), "age": r.headers.get("age"),
                                                    "last_modified": r.headers.get("last-modified")})
                        log.info("NEW +%d ms %s", n["delay_ms"], str(n["title"])[:60])
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
            tot["err"] += 1
            log.warning("%s", type(e).__name__)
        if time.time() - t_st >= 600:
            write("polls.jsonl", tot | {"t": round(time.time()), "rtt_p50": round(sorted(st)[len(st) // 2], 1) if st else None})
            st, t_st = [], time.time()
        time.sleep(max(0.0, min(t + wait, end) - time.time()))
    return tot


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--seconds", type=float)
    a = p.parse_args()
    print(run(a.out, a.seconds))
