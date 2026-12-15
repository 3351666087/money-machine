"""Daily crypto headlines from the GDELT DOC 2.0 API (free, dated by when GDELT saw the article).

One query per UTC day, English, limited to crypto and financial outlets. GDELT allows one request every
5 seconds; the fetcher waits 6 s between requests and retries on the rate-limit text. Results are appended
to a parquet file so an interrupted fetch resumes where it stopped.

    python -m moneymachine.ml.news fetch 2025-03-25 2026-12-12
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
    else:
        print(__doc__)
