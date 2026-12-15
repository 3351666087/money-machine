"""OKX public data archive (static.okx.com).

Unlike the REST API, which answers 51001 for a delisted contract, the archive keeps every contract
that traded since 2021-09: one file per day with the funding settlements of all swaps, and one
file per contract and month with its 1-minute candles. Used to rebuild a universe that includes
delisted contracts (research/2026-12-13_meme合约趋势试验登记.md).
"""
from __future__ import annotations

import csv
import io
import logging
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pandas as pd

from moneymachine.ml import data as D

log = logging.getLogger(__name__)
DAY = 86_400_000
ROOT = D.ROOT / "okx_archive"
CDN = "https://static.okx.com/cdn/okex/traderecords"
FIRST_DAY = "2021-09-01"                 # the archive has nothing earlier (probed 2026-12-13)


def _day(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%d")


def _fetch(c: httpx.Client, url: str, dest: Path) -> str:
    """'ok', 'have' or 'missing' (the archive answers 404/403 for a file it does not hold)."""
    if dest.exists() and dest.stat().st_size > 0:
        return "have"
    for attempt in range(5):
        try:
            r = c.get(url)
            if r.status_code in (403, 404):
                return "missing"
            r.raise_for_status()
            zipfile.ZipFile(io.BytesIO(r.content)).namelist()      # refuse a truncated download
            tmp = dest.with_name(f".{dest.name}.tmp")
            tmp.write_bytes(r.content)
            tmp.replace(dest)
            return "ok"
        except (httpx.HTTPError, zipfile.BadZipFile) as e:
            if attempt == 4:
                raise
            log.warning("%s: %s, retrying", dest.name, type(e).__name__)
            time.sleep(2 ** attempt)
    return "missing"


def _read_csv(zpath: Path) -> list[list[str]]:
    z = zipfile.ZipFile(zpath)
    raw = z.read(z.namelist()[0])
    try:
        txt = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        txt = raw.decode("gbk", "replace")     # older files carry Chinese headers in GBK
    return list(csv.reader(io.StringIO(txt)))


# ── funding: one file per day, all swaps ─────────────────────────────────
def sync_funding_days(start: str = FIRST_DAY, end: str | None = None, workers: int = 8) -> dict:
    out = ROOT / "swaprates"
    out.mkdir(parents=True, exist_ok=True)
    last = pd.Timestamp(end) if end else pd.Timestamp.now("UTC").tz_localize(None).normalize() - pd.Timedelta(days=1)
    days = [_day(d) for d in pd.date_range(start, last, freq="D")]
    c = httpx.Client(timeout=40, headers={"User-Agent": "Mozilla/5.0"})

    def one(d: str) -> tuple[str, str]:
        url = f"{CDN}/swaprates/daily/{d.replace('-', '')}/allswap-fundingrates-{d}.zip"
        return d, _fetch(c, url, out / f"allswap-fundingrates-{d}.zip")

    with ThreadPoolExecutor(workers) as ex:
        res = dict(ex.map(one, days))
    missing = sorted(d for d, s in res.items() if s == "missing")
    log.info("funding days: %d asked, %d new, %d missing", len(days), sum(s == "ok" for s in res.values()), len(missing))
    return {"days": len(days), "missing": missing}


def funding_table(refresh: bool = False) -> pd.DataFrame:
    """Every settlement of every USDT-margined perp in the archive: inst, time (ms), rate."""
    cache = ROOT / "funding_all.parquet"
    files = sorted((ROOT / "swaprates").glob("allswap-fundingrates-*.zip"))
    # a copy that carries only the cache (no raw archive) uses the cache
    if cache.exists() and not refresh and cache.stat().st_mtime >= max((f.stat().st_mtime for f in files), default=0):
        return pd.read_parquet(cache)
    rows = []
    for f in files:
        for r in _read_csv(f)[1:]:
            if len(r) >= 3 and r[0].endswith("-USDT-SWAP"):
                try:                                   # a few rows carry 'None' as the rate: no settlement
                    rows.append((r[0], int(r[2]), float(r[1])))
                except ValueError:
                    rows.append((r[0], int(r[2]), float("nan")))
    df = pd.DataFrame(rows, columns=["inst", "time", "rate"]).drop_duplicates(["inst", "time"])
    df = df.sort_values(["inst", "time"]).reset_index(drop=True)
    D.save_parquet(df, cache)
    return df


def census(fund: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per USDT perp seen in the archive: first and last settlement, number of settlements."""
    fund = funding_table() if fund is None else fund
    g = fund.groupby("inst")["time"].agg(first="min", last="max", n="size").reset_index()
    g["base"] = g["inst"].str.split("-").str[0]
    return g.sort_values("first").reset_index(drop=True)


# ── candles: one file per contract and month, 1-minute bars ──────────────
def sync_month_candles(inst: str, first_ms: int, last_ms: int, workers: int = 6) -> dict:
    out = ROOT / "candles_1m" / inst
    out.mkdir(parents=True, exist_ok=True)
    # files are cut at 16:00 UTC, so the last hours of a month sit in the next month's file
    months = pd.period_range(pd.Timestamp(first_ms, unit="ms"), pd.Timestamp(last_ms, unit="ms") + pd.offsets.MonthBegin(1),
                             freq="M")
    c = httpx.Client(timeout=120, headers={"User-Agent": "Mozilla/5.0"})

    def one(m) -> tuple[str, str]:
        tag = f"{m.year}-{m.month:02d}"
        url = f"{CDN}/candlesticks/monthly/{tag.replace('-', '')}/{inst}-candlesticks-{tag}.zip"
        return tag, _fetch(c, url, out / f"{inst}-candlesticks-{tag}.zip")

    with ThreadPoolExecutor(workers) as ex:
        res = dict(ex.map(one, months))
    extra = f"{months[-1].year}-{months[-1].month:02d}"            # often absent: nothing traded after `last`
    return {"months": len(months), "missing": sorted(t for t, s in res.items() if s == "missing" and t != extra)}


def daily_bars(inst: str) -> pd.DataFrame:
    """UTC daily bars from the archived 1-minute candles, in the store's bars_1D layout. The
    monthly files are cut at 16:00 UTC (midnight in Hong Kong), so the first and last day of a
    download can be partial: a day is kept only when its minutes reach from the first hour to the
    last, or it is the last day overall (the day the contract stopped trading)."""
    frames = []
    for f in sorted((ROOT / "candles_1m" / inst).glob("*.zip")):
        rows = _read_csv(f)
        head = [h.strip().lower() for h in rows[0]]
        df = pd.DataFrame(rows[1:], columns=head[: len(rows[1])] if len(rows) > 1 else head)
        if df.empty:
            continue
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=D.BAR_COLS)
    m = pd.concat(frames, ignore_index=True)
    for col in ("open", "high", "low", "close", "vol_ccy", "vol_quote"):
        m[col] = pd.to_numeric(m[col], errors="coerce")
    m["open_time"] = pd.to_numeric(m["open_time"], errors="coerce").astype("int64")
    m = m.dropna(subset=["close"]).drop_duplicates("open_time").sort_values("open_time")
    m["day"] = m["open_time"] - m["open_time"] % DAY
    g = m.groupby("day").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                             vol_ccy=("vol_ccy", "sum"), vol_quote=("vol_quote", "sum"),
                             first=("open_time", "min"), last=("open_time", "max"))
    full = (g["first"] < g.index + 3_600_000) & (g["last"] >= g.index + DAY - 3_600_000)
    g = g[full | (g.index == g.index.max())].drop(columns=["first", "last"]).reset_index().rename(columns={"day": "time"})
    return g[D.BAR_COLS]
