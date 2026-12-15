"""Daily crypto headlines from the GDELT DOC 2.0 API (free, dated by when GDELT saw the article).

One query per UTC day, English, limited to crypto and financial outlets. GDELT allows one request every
5 seconds; the fetcher waits 6 s between requests and retries on the rate-limit text. Results are appended
to a parquet file so an interrupted fetch resumes where it stopped.

    python -m moneymachine.ml.news fetch 2025-03-25 2026-12-12
    python -m moneymachine.ml.news fetch-windows 2025-03-25 2026-12-12 [days] [path]

GDELT throttles far beyond its documented limit (2026-12-15: an address is refused for long stretches after a
single success). ``fetch-windows`` asks for several days per request (same query, same articles: a window that
reaches GDELT's 250-article cap is split in half until it does not), waits long after a refusal instead of
retrying quickly, and stores rows exactly as the per-day fetch does (one row per article, ``day`` = the UTC day
GDELT saw it, newest first within a day).
"""
from __future__ import annotations

import json
import logging
import sys
import time
import urllib.parse
from pathlib import Path

import httpx
import pandas as pd

from moneymachine.ml import data as D

log = logging.getLogger(__name__)

URL = "https://api.gdeltproject.org/api/v2/doc/doc"
OUTLETS = ("coindesk.com", "cointelegraph.com", "theblock.co", "decrypt.co", "bitcoinmagazine.com",
           "reuters.com", "cnbc.com")          # GDELT refuses longer queries ("too short or too long")
QUERY = "(bitcoin OR ethereum OR crypto) (" + " OR ".join(f"domain:{d}" for d in OUTLETS) + ") sourcelang:english"
PATH = D.ROOT / "multi" / "news_gdelt.parquet"
WAIT = 8.0


def fetch_day(day: pd.Timestamp, http: httpx.Client, tries: int = 20) -> list[dict]:
    s = day.strftime("%Y%m%d")
    q = urllib.parse.urlencode({"query": QUERY, "mode": "artlist", "maxrecords": 250, "format": "json",
                                "sort": "datedesc", "startdatetime": f"{s}000000", "enddatetime": f"{s}235959"})
    for k in range(tries):
        r = http.get(f"{URL}?{q}", timeout=60)
        txt = r.text
        if txt.startswith("Please limit requests"):
            time.sleep(min(60 * (k + 1), 600))   # GDELT throttles well beyond its documented 1 request / 5 s
            continue
        try:
            arts = json.loads(txt).get("articles", []) if txt.strip() else []
        except ValueError:
            time.sleep(WAIT * (k + 2))
            continue
        return [{"day": s, "seendate": a.get("seendate", ""), "domain": a.get("domain", ""),
                 "title": " ".join(str(a.get("title", "")).split()), "url": a.get("url", "")} for a in arts]
    raise RuntimeError(f"GDELT kept refusing {s}")


CAP = 250


def _query(a: pd.Timestamp, b: pd.Timestamp, http: httpx.Client) -> list[dict] | None:
    """Articles seen in the UTC days a..b (inclusive), newest first; None = refused by the rate limiter."""
    q = urllib.parse.urlencode({"query": QUERY, "mode": "artlist", "maxrecords": CAP, "format": "json", "sort": "datedesc",
                                "startdatetime": a.strftime("%Y%m%d") + "000000", "enddatetime": b.strftime("%Y%m%d") + "235959"})
    try:
        r = http.get(f"{URL}?{q}", timeout=120)
    except httpx.HTTPError:
        return None
    txt = r.text
    if txt.startswith("Please limit requests") or r.status_code == 429:
        return None
    try:
        arts = json.loads(txt).get("articles", []) if txt.strip() else []
    except ValueError:
        return None
    return [{"day": str(x.get("seendate", ""))[:8], "seendate": x.get("seendate", ""), "domain": x.get("domain", ""),
             "title": " ".join(str(x.get("title", "")).split()), "url": x.get("url", "")} for x in arts]


def fetch_windows(start: str, end: str, days: int = 6, path: Path = PATH, wait_ok: float = 600.0,
                  wait_refused: float = 1200.0, sleep=time.sleep, http: httpx.Client | None = None) -> pd.DataFrame:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["day", "seendate", "domain", "title", "url"])
    empty_path = path.with_suffix(".empty.json")
    empty = set(json.loads(empty_path.read_text())) if empty_path.exists() else set()
    done = set(old["day"]) | empty
    todo = [d for d in pd.date_range(start, end, freq="D") if d.strftime("%Y%m%d") not in done]
    rows = [old]
    queue: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    i = 0
    while i < len(todo):                                     # windows of consecutive missing days, at most ``days`` long
        j = i
        while j + 1 < len(todo) and j + 1 - i < days and todo[j + 1] - todo[j] == pd.Timedelta(days=1):
            j += 1
        queue.append((todo[i], todo[j]))
        i = j + 1
    own = http is None
    http = http or httpx.Client(headers={"User-Agent": "research-client/1.0"})
    try:
        while queue:
            a, b = queue.pop(0)
            got = _query(a, b, http)
            if got is None:
                log.info("%s..%s: refused, waiting %.0f s", a.date(), b.date(), wait_refused)
                queue.insert(0, (a, b))
                sleep(wait_refused)
                continue
            if len(got) >= CAP and a < b:                    # the cap may have cut the window's oldest articles
                mid = a + pd.Timedelta(days=(b - a).days // 2)
                queue[:0] = [(a, mid), (mid + pd.Timedelta(days=1), b)]
                log.info("%s..%s: %d articles (cap), splitting", a.date(), b.date(), len(got))
                sleep(wait_ok)
                continue
            span = {d.strftime("%Y%m%d") for d in pd.date_range(a, b, freq="D")}
            got = [g for g in got if g["day"] in span]
            if got:
                rows.append(pd.DataFrame(got))
                pd.concat(rows, ignore_index=True).to_parquet(path)
            have = {g["day"] for g in got}
            empty |= span - have
            empty_path.write_text(json.dumps(sorted(empty)))
            log.info("%s..%s: %d headlines, %d days without any", a.date(), b.date(), len(got), len(span - have))
            if queue:
                sleep(wait_ok)
    finally:
        if own:
            http.close()
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def fetch(start: str, end: str, wait: float = WAIT) -> pd.DataFrame:
    old = pd.read_parquet(PATH) if PATH.exists() else pd.DataFrame(columns=["day", "seendate", "domain", "title", "url"])
    done = set(old["day"]) | set(old.attrs.get("empty_days", []))
    empty_path = PATH.with_suffix(".empty.json")
    empty = set(json.loads(empty_path.read_text())) if empty_path.exists() else set()
    rows = [old]
    with httpx.Client(headers={"User-Agent": "research-client/1.0"}) as http:
        for day in pd.date_range(start, end, freq="D"):
            s = day.strftime("%Y%m%d")
            if s in done or s in empty:
                continue
            got = fetch_day(day, http)
            if got:
                rows.append(pd.DataFrame(got))
                pd.concat(rows, ignore_index=True).to_parquet(PATH)
            else:
                empty.add(s)
                empty_path.write_text(json.dumps(sorted(empty)))
            log.info("%s: %d headlines", s, len(got))
            time.sleep(wait)
    return pd.read_parquet(PATH)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if len(sys.argv) >= 4 and sys.argv[1] == "fetch":
        df = fetch(sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else WAIT)
        print(len(df), "headlines,", df["day"].nunique(), "days")
    elif len(sys.argv) >= 4 and sys.argv[1] == "fetch-windows":
        df = fetch_windows(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 6,
                           Path(sys.argv[5]) if len(sys.argv) > 5 else PATH)
        print(len(df), "headlines,", df["day"].nunique() if len(df) else 0, "days")
    else:
        print(__doc__)
