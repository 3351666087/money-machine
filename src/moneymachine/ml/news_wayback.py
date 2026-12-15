"""Daily crypto headlines from the Internet Archive's saved copies of four outlets' RSS feeds (no key).

GDELT's DOC API refuses most requests (2026-12-15) and CoinDesk retired its free API tier (2026-05-21), so this
reads the RSS feeds of CoinDesk, Cointelegraph, The Block and Decrypt as the Wayback Machine saved them. Every
item carries its publication time (pubDate); the union of all saved copies, deduplicated by link, gives each UTC
day's headlines. Saved copies are picked at least ``SPACING_H`` hours apart per feed (one copy holds ~15–25 hours
of items; Decrypt's holds weeks). Days that no saved copy covers simply have no headlines.

Same row format as ml/news.py: day (UTC, YYYYMMDD, from pubDate), seendate (pubDate, YYYYMMDDTHHMMSSZ),
domain, title, url; newest first within a day. Resumable: fetched copies are remembered.

    python -m moneymachine.ml.news_wayback fetch 2025-03-24 2026-12-12 [domain]   # one feed per process, in parallel
    python -m moneymachine.ml.news_wayback build                                  # union into the parquet
"""
from __future__ import annotations

import datetime as dt
import email.utils
import html
import json
import logging
import re
import sys
import time
from pathlib import Path

import httpx
import pandas as pd

from moneymachine.ml import data as D

log = logging.getLogger(__name__)

FEEDS = {"coindesk.com": "www.coindesk.com/arc/outboundfeeds/rss/", "cointelegraph.com": "cointelegraph.com/rss",
         "theblock.co": "www.theblock.co/rss.xml", "decrypt.co": "decrypt.co/feed"}
CDX = "https://web.archive.org/cdx/search/cdx"
RAW = "https://web.archive.org/web/{ts}id_/https://{feed}"
PATH = D.ROOT / "multi" / "news_wayback.parquet"
SPACING_H = 12
SPACING = {"decrypt.co": 72}       # one saved Decrypt feed holds weeks of items
WAIT = 2.5

_ITEM = re.compile(r"<item\b.*?</item>", re.S)
_TAG = {k: re.compile(rf"<{k}\b[^>]*>(.*?)</{k}>", re.S) for k in ("title", "link", "pubDate", "guid")}


def _text(x: str) -> str:
    x = re.sub(r"^\s*<!\[CDATA\[(.*?)\]\]>\s*$", r"\1", x, flags=re.S)
    return " ".join(html.unescape(html.unescape(x)).split())


def parse_rss(raw: str, domain: str) -> list[dict]:
    out = []
    for it in _ITEM.findall(raw):
        f = {k: (m.group(1) if (m := p.search(it)) else "") for k, p in _TAG.items()}
        title, url = _text(f["title"]), _text(f["link"]) or _text(f["guid"])
        try:
            ts = email.utils.parsedate_to_datetime(_text(f["pubDate"])).astimezone(dt.timezone.utc)
        except (TypeError, ValueError):
            continue
        if title:
            out.append({"day": ts.strftime("%Y%m%d"), "seendate": ts.strftime("%Y%m%dT%H%M%SZ"), "domain": domain,
                        "title": title, "url": url})
    return out


def pick(stamps: list[str], spacing_h: float = SPACING_H) -> list[str]:
    """Saved copies at least ``spacing_h`` hours apart (earliest first)."""
    out, last = [], None
    for s in sorted(stamps):
        t = dt.datetime.strptime(s, "%Y%m%d%H%M%S")
        if last is None or (t - last).total_seconds() >= spacing_h * 3600:
            out.append(s)
            last = t
    return out


def _get(http: httpx.Client, url: str, params: dict | None = None, sleep=time.sleep) -> httpx.Response | None:
    for k in range(6):
        try:
            r = http.get(url, params=params, timeout=120, follow_redirects=True)
            if r.status_code == 200:
                return r
            if r.status_code == 404:
                return None
        except httpx.HTTPError:
            pass
        sleep(min(30 * (k + 1), 300))
    return None


def _files(path: Path, domain: str) -> tuple[Path, Path]:
    return path.with_suffix(f".{domain}.items.jsonl"), path.with_suffix(f".{domain}.done.json")


def fetch(start: str, end: str, path: Path = PATH, sleep=time.sleep, http: httpx.Client | None = None,
          feeds: list[str] | None = None) -> pd.DataFrame | None:
    """Fetch the picked saved copies of each feed (default: all, one after another; ``feeds``: only those, so that
    several processes can run side by side, each with its own files). Builds the parquet only for a full run."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    old_done = path.with_suffix(".done.json")                # the first, single-process version kept one list
    done = set(json.loads(old_done.read_text())) if old_done.exists() else set()
    a, b = pd.Timestamp(start).strftime("%Y%m%d"), pd.Timestamp(end).strftime("%Y%m%d")
    own = http is None
    http = http or httpx.Client(headers={"User-Agent": "research-client/1.0 (academic backtest)"})
    try:
        for domain, feed in FEEDS.items():
            if feeds and domain not in feeds:
                continue
            items_f, done_f = _files(path, domain)
            if done_f.exists():
                done |= set(json.loads(done_f.read_text()))
            r = _get(http, CDX, {"url": feed, "from": a, "to": b, "output": "json", "fl": "timestamp",
                                 "filter": "statuscode:200"}, sleep)
            stamps = [x[0] for x in (r.json()[1:] if r is not None and r.text.strip() else [])]
            picked = pick(stamps, SPACING.get(domain, SPACING_H))
            todo = [s for s in picked if f"{domain}|{s}" not in done]
            log.info("%s: %d saved copies, %d picked, %d to fetch", domain, len(stamps), len(picked), len(todo))
            sleep(WAIT)
            for i, s in enumerate(todo):
                r = _get(http, RAW.format(ts=s, feed=feed), None, sleep)
                rows = parse_rss(r.text, domain) if r is not None else []
                with items_f.open("a") as f:
                    for x in rows:
                        f.write(json.dumps(x, ensure_ascii=False) + "\n")
                done.add(f"{domain}|{s}")
                if (i + 1) % 25 == 0 or i + 1 == len(todo):
                    done_f.write_text(json.dumps(sorted(x for x in done if x.startswith(domain + "|"))))
                    log.info("%s: %d/%d copies", domain, i + 1, len(todo))
                sleep(WAIT)
    finally:
        if own:
            http.close()
    return None if feeds else build(path)


def build(path: Path = PATH) -> pd.DataFrame:
    """Union of all fetched items, one row per link (or title), newest first within each day."""
    path = Path(path)
    rows = []
    for f in [path.with_suffix(".items.jsonl"), *sorted(path.parent.glob(path.stem + ".*.items.jsonl"))]:
        if f.exists():
            rows += [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    df = pd.DataFrame(rows, columns=["day", "seendate", "domain", "title", "url"])
    if df.empty:
        return df
    df["k"] = df["url"].where(df["url"] != "", df["domain"] + "|" + df["title"])
    df = df.sort_values("seendate").drop_duplicates("k", keep="first").drop(columns="k")
    df = df.sort_values(["day", "seendate"], ascending=[True, False]).reset_index(drop=True)
    df.to_parquet(path)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if len(sys.argv) >= 4 and sys.argv[1] == "fetch":
        df = fetch(sys.argv[2], sys.argv[3], feeds=sys.argv[4:] or None)
        if df is not None:
            print(len(df), "headlines,", df["day"].nunique() if len(df) else 0, "days")
    elif len(sys.argv) >= 2 and sys.argv[1] == "build":
        df = build()
        print(len(df), "headlines,", df["day"].nunique() if len(df) else 0, "days")
    else:
        print(__doc__)
