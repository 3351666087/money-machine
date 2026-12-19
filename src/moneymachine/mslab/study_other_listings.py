"""Listing notices from exchanges other than Upbit KRW: would the live follower F (rule F, trail 3 %) earn on them?
Exploration on history, measured on OKX USDT perps (the venue F trades) from OKX's public tick archive.

Events (each source on its own):
  bn_list_spot   Binance "Will List X" (CMS catalog 48; releaseDate in ms)
  bn_list_perp   Binance Futures "Will Launch ... X Perpetual" (same catalog)
  bn_add         Binance "Will Add X on Earn / Convert / Margin ..." (same catalog)
  bn_alpha_fut   Binance "X (X) Will Be Available on Binance Alpha and Binance Futures" (same catalog; all in 2025)
  bt_list        Bithumb KRW listing ("BITHUMB Listing Notice" in @CLWfeed; anchor = CryptoListing's detection, µs)
  rh_list / rh_live   Robinhood listing / trading live (@CLWfeed; anchor = detection)
  up_list_krw    Upbit KRW listing, as the reference on the same pipeline (notice second, and @CLWfeed detection
                 where the channel has the post)
Only (notice, coin) pairs whose coin had an OKX crypto USDT perp trading in the 10 minutes before the anchor count;
stablecoins are left out. Bithumb and Binance events are split by whether the coin was already on Upbit KRW.

Per pair, OKX trades t-600 s .. t+900 s (daily files run 16:00 -> 16:00 UTC): entry = the first taker buy at or after
t + D; exit = trail 3 % from the highest trade since entry, 600 s at most, at the first taker sell at or after the
trigger; net of 10 bp. Per notice the coins share the stake equally. The report adds 1 % friction per unit notional
and gives E[log] x100 per notice at 3x, as the Upbit decay study did.

  python -m moneymachine.mslab.study_other_listings events  --dir DIR --upbit fund_all/upbit_hist/notices.json --clw clw_posts.json
  python -m moneymachine.mslab.study_other_listings measure --dir DIR [--kinds bt_list,bn_list_spot] [--since 2022-01-01]
  python -m moneymachine.mslab.study_other_listings report  --dir DIR
  python -m moneymachine.mslab.study_other_listings reanchor --dir DIR      # the tables in the research note
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import re
import time
import zipfile

import httpx
import numpy as np
import pandas as pd

from moneymachine.mslab.study_announce import STABLE, classify

CMS = "https://www.binance.com/bapi/composite/v1/public/cms/article/list/query"
OKX_TRADES = "https://static.okx.com/cdn/okex/traderecords/trades/daily/{d}/{inst}-trades-{day}.zip"
D_S = (0.25, 0.5, 1, 1.5, 2, 3, 5)
TRAIL = 0.03
MAX_HOLD_MS = 600_000
FEE_BP = 10
FRICTION = 0.01
HEAD = re.compile(r"(\w+)\s+(.+?)\s+[\u2013\-]\s+(.*)")
DET = re.compile(r"Detected \(UTC\):\s*([0-9T:.\-]+)Z?")
CLW_KIND = {("BITHUMB", "Listing Notice"): "bt_list", ("ROBINHOOD", "Listing"): "rh_list",
            ("ROBINHOOD", "Live"): "rh_live", ("UPBIT", "Listing Notice"): "up_list_clw",
            ("BINANCE", "Listing Announcement"): "bn_clw"}


# ── events ───────────────────────────────────────────────────────────────
ALPHA_FUT = re.compile(r"\(([A-Z0-9]{1,15})\)\s+Will Be Available on Binance Alpha and Binance Futures")


def fetch_cms(c: httpx.Client, catalog: int = 48) -> list[dict]:
    out, page = [], 1
    while True:
        r = c.get(CMS, params={"type": 1, "catalogId": catalog, "pageNo": page, "pageSize": 50})
        arts = ((r.json().get("data") or {}).get("catalogs") or [{}])[0].get("articles") or []
        if not arts:
            return out
        out += [{"t": int(a["releaseDate"]), "title": a["title"], "code": a.get("code")} for a in arts]
        page += 1
        time.sleep(0.6)


def clw_events(posts: list[dict]) -> list[dict]:
    out = []
    for p in posts:
        lines = p["text"].strip().split("\n")
        m = HEAD.match(lines[0]) if lines else None
        det = DET.search(p["text"])
        if not m or not det:
            continue
        kind = CLW_KIND.get((m.group(1), m.group(2)))
        if not kind:
            continue
        coins = re.findall(r"\$([A-Z0-9]+)", m.group(3))
        mk = re.search(r"\(([A-Z, ]+)\)\s*$", m.group(3))
        t = dt.datetime.fromisoformat(det.group(1)).replace(tzinfo=dt.timezone.utc).timestamp() * 1000
        title = next((x.strip() for x in lines[1:] if x.strip() and not x.startswith("Detected")), "")
        out.append({"kind": kind, "t": round(t, 3), "coins": coins, "markets": mk.group(1) if mk else None,
                    "post": p["post"], "title": title})
    return out


def upbit_krw_since(notices: list[dict]) -> dict[str, list[tuple[int, int]]]:
    """coin -> [(listed_ms, delisted_ms or inf)] for Upbit KRW, from the notice history (approximate)."""
    spans: dict[str, list[list[float]]] = {}
    for n in sorted(notices, key=lambda x: x["t"]):
        k = classify("upbit", n["title"])
        if not k:
            continue
        for coin in k[2]:
            if k[0] == "up_list_krw":
                spans.setdefault(coin, []).append([n["t"], float("inf")])
            elif k[0] == "up_delist" and spans.get(coin) and spans[coin][-1][1] == float("inf"):
                spans[coin][-1][1] = n["t"]
    return {c: [tuple(s) for s in v] for c, v in spans.items()}


def on_upbit_krw(spans: dict, coin: str, t: float) -> bool:
    return any(a < t - 60_000 and t < b for a, b in spans.get(coin, ()))


def cmd_events(a) -> None:
    c = httpx.Client(timeout=30, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
    os.makedirs(a.dir, exist_ok=True)
    pc = os.path.join(a.dir, "cms48.json")
    if not os.path.exists(pc):
        json.dump(fetch_cms(c), open(pc, "w"), ensure_ascii=False)
    cms = json.load(open(pc))
    notices = json.load(open(a.upbit))
    spans = upbit_krw_since(notices)
    ins = c.get("https://www.okx.com/api/v5/public/instruments", params={"instType": "SWAP"}).json()["data"]
    noncrypto = {x["instId"].split("-")[0] for x in ins if str(x.get("instCategory", "1")) != "1"}
    ev = []
    for x in cms:
        k = classify("binance48", x["title"])
        if k:
            ev.append({"src": "binance", "kind": k[0], "t": x["t"], "coins": k[2], "title": x["title"][:140], "anchor": "release"})
        elif m := ALPHA_FUT.search(x["title"]):        # classify() leaves every Alpha title out
            ev.append({"src": "binance", "kind": "bn_alpha_fut", "t": x["t"], "coins": [m.group(1)], "title": x["title"][:140],
                       "anchor": "release"})
    for n in notices:
        k = classify("upbit", n["title"])
        if k and k[0] == "up_list_krw":
            ev.append({"src": "upbit", "kind": "up_list_krw", "t": n["t"], "coins": k[2], "title": n["title"][:140],
                       "anchor": "stated second", "nid": n.get("id")})
    clw = clw_events(json.load(open(a.clw)))
    for e in clw:
        if e["kind"] == "bn_clw":                         # the channel's time for a Binance article: D through push
            hit = [x for x in cms if abs(x["t"] - e["t"]) < 120_000 and x["title"][:40] == e["title"][:40]]
            e["release_t"] = hit[0]["t"] if hit else None
        if e["kind"] == "up_list_clw" and e.get("markets") and "KRW" not in e["markets"]:
            e["kind"] = "up_list_clw_other"
        ev.append({"src": "clw", "anchor": "clw detection", **e})
    rows = []
    for e in ev:
        for coin in dict.fromkeys(e["coins"]):
            if coin in STABLE or coin in noncrypto:
                continue
            rows.append({**{k: v for k, v in e.items() if k != "coins"}, "coin": coin, "n_coins": len(e["coins"]),
                         "on_upbit_krw": on_upbit_krw(spans, coin, e["t"]),
                         "eid": f"{e['kind']}-{int(e['t'])}"})
    E = pd.DataFrame(rows)
    E["year"] = pd.to_datetime(E.t, unit="ms").dt.year
    E.to_parquet(os.path.join(a.dir, "events.parquet"))
    print(E.groupby(["kind", "year"]).eid.nunique().unstack(fill_value=0).to_string())
    m = E[E.kind == "bn_clw"].drop_duplicates("eid")
    print("\nchannel detection minus Binance releaseDate (ms):",
          (m.t - m.release_t).describe().round(0).to_dict() if "release_t" in m else None)


# ── OKX ticks ────────────────────────────────────────────────────────────
def okx_file_day(ms: float) -> str:
    return (dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc) + dt.timedelta(hours=8)).strftime("%Y-%m-%d")


def okx_window(c: httpx.Client, inst: str, t0: float, t1: float, tmp: str) -> pd.DataFrame | None:
    """OKX trades of inst in [t0, t1] (ms) from the daily archive; None if the archive has no file."""
    parts, any_file = [], False
    for day in sorted({okx_file_day(t0), okx_file_day(t1)}):
        url = OKX_TRADES.format(d=day.replace("-", ""), inst=inst, day=day)
        zp = os.path.join(tmp, f"{inst}-{day}.zip")
        try:
            with c.stream("GET", url) as r:
                if r.status_code != 200:
                    continue
                with open(zp, "wb") as fh:
                    for chunk in r.iter_bytes(1 << 20):
                        fh.write(chunk)
            any_file = True
            with zipfile.ZipFile(zp) as z:
                with z.open(z.namelist()[0]) as fh:
                    for ch in pd.read_csv(io.TextIOWrapper(fh), chunksize=400_000,
                                          usecols=["side", "price", "created_time"]):
                        ts = ch.created_time.to_numpy(np.int64)
                        m = (ts >= t0) & (ts <= t1)
                        if m.any():
                            parts.append(pd.DataFrame({"ts": ts[m], "px": ch.price.to_numpy(float)[m],
                                                       "buy": (ch.side.astype(str).str.lower().to_numpy() == "buy")[m]}))
        finally:
            if os.path.exists(zp):
                os.remove(zp)
    if not any_file:
        return None
    if not parts:
        return pd.DataFrame(columns=["ts", "px", "buy"])
    return pd.concat(parts).sort_values("ts", kind="stable").reset_index(drop=True)


def measure_pair(W: pd.DataFrame, t: float) -> dict | None:
    ts, px, buy = W.ts.to_numpy(np.int64), W.px.to_numpy(float), W.buy.to_numpy(bool)
    pre = ts < t
    if pre.sum() < 3 or (t - ts[pre][-1]) > 600_000:
        return None                                       # not trading before the notice
    p0 = px[pre][-1]
    p60 = px[ts <= t - 60_000][-1] if (ts <= t - 60_000).any() else np.nan
    bi, si = np.where(buy)[0], np.where(~buy)[0]
    rec = {"pre60_bp": (p0 / p60 - 1) * 1e4 if p60 == p60 else np.nan}
    k2 = np.where((ts >= t - 5_000) & (px >= p0 * 1.02))[0]
    rec["first2pct_ms"] = float(ts[k2[0]] - t) if len(k2) else np.nan
    for x in (1, 2, 5, 10, 60, 300):
        j = np.searchsorted(ts, t + x * 1000, side="right") - 1
        rec[f"p{x}"] = (px[j] / p0 - 1) * 1e4 if j >= 0 else np.nan
    rec["max600_bp"] = (px[(ts >= t) & (ts <= t + 600_000)].max() / p0 - 1) * 1e4 if ((ts >= t) & (ts <= t + 600_000)).any() else np.nan
    for D in D_S:
        kb = np.searchsorted(ts[bi], t + D * 1000, side="left")
        if kb >= len(bi) or ts[bi[kb]] > t + D * 1000 + 60_000:
            continue
        j = bi[kb]
        e, te = px[j], ts[j]
        rec[f"e{D}_bp"] = (e / p0 - 1) * 1e4
        end = np.searchsorted(ts, te + MAX_HOLD_MS, side="right")
        seg_ts, seg_px = ts[j:end], px[j:end]
        hit = np.where(seg_px <= np.maximum.accumulate(seg_px) * (1 - TRAIL))[0]
        xt = seg_ts[hit[0]] if len(hit) else te + MAX_HOLD_MS
        ks = np.searchsorted(ts[si], xt, side="left")
        if ks >= len(si):
            continue
        rec[f"trail3_d{D}"] = (px[si[ks]] / e - 1) * 1e4 - FEE_BP
        rec[f"held_d{D}"] = (xt - te) / 1000
        k60 = np.searchsorted(ts[si], te + 60_000, side="left")
        if k60 < len(si):
            rec[f"hold60_d{D}"] = (px[si[k60]] / e - 1) * 1e4 - FEE_BP
    rec["trades_10m"] = int(((ts >= t) & (ts <= t + 600_000)).sum())
    return rec


def cmd_measure(a) -> None:
    E = pd.read_parquet(os.path.join(a.dir, "events.parquet"))
    since = dt.datetime.fromisoformat(a.since).replace(tzinfo=dt.timezone.utc).timestamp() * 1000
    kinds = a.kinds.split(",") if a.kinds else sorted(E.kind.unique())
    E = E[E.kind.isin(kinds) & (E.t >= since)]
    cdir = os.path.join(a.dir, "okx")
    os.makedirs(cdir, exist_ok=True)
    c = httpx.Client(timeout=300, follow_redirects=True)
    done = pd.read_parquet(os.path.join(a.dir, "measured.parquet")).to_dict("records") \
        if os.path.exists(os.path.join(a.dir, "measured.parquet")) else []
    have = {(r["eid"], r["coin"]) for r in done}
    n = 0
    for r in E.sort_values("t", ascending=False).itertuples(index=False):
        if (r.eid, r.coin) in have:
            continue
        inst = f"{r.coin}-USDT-SWAP"
        cp = os.path.join(cdir, f"{inst}_{int(r.t)}.parquet")
        if os.path.exists(cp):
            W = pd.read_parquet(cp)
        else:
            try:
                W = okx_window(c, inst, r.t - 600_000, r.t + 900_000, cdir)
            except (httpx.HTTPError, zipfile.BadZipFile, ValueError, KeyError) as e:
                print("skip", inst, r.eid, type(e).__name__, flush=True)
                continue
            if W is None:
                W = pd.DataFrame(columns=["ts", "px", "buy"])
            W.to_parquet(cp)
        rec = measure_pair(W, r.t) if len(W) else None
        done.append({**r._asdict(), "inst": inst, "ok": rec is not None, **(rec or {})})
        have.add((r.eid, r.coin))
        n += 1
        if rec:
            print(f"{r.kind:12s} {inst:20s} {pd.Timestamp(r.t, unit='ms'):%Y-%m-%d %H:%M:%S} first+2% {rec['first2pct_ms']:>8.0f} ms"
                  f"  trail3 D1 {rec.get('trail3_d1', np.nan):+6.0f} D2 {rec.get('trail3_d2', np.nan):+6.0f}", flush=True)
        if n % 20 == 0:
            pd.DataFrame(done).to_parquet(os.path.join(a.dir, "measured.parquet"))
    pd.DataFrame(done).to_parquet(os.path.join(a.dir, "measured.parquet"))
    print("measured pairs:", len(done), flush=True)


# ── report ───────────────────────────────────────────────────────────────
def elog(r: np.ndarray, L: float = 3.0) -> float:
    x = 1 + L * (r - FRICTION)
    return float("-inf") if (x <= 0).any() else 100 * float(np.log(x).mean())


def summary(M: pd.DataFrame, label: str, D_list=(1, 2, 3)) -> list[dict]:
    rows = []
    g = M[M.ok]
    for D in D_list:
        col = f"trail3_d{D}"
        if col not in g:
            continue
        N = g.dropna(subset=[col]).groupby("eid").agg(r=(col, "mean"), year=("year", "first"))
        if len(N) < 3:
            continue
        r = N.r.to_numpy() / 1e4
        pc = g.dropna(subset=[col])[col].to_numpy()
        rows.append({"set": label, "D": D, "notices": len(N), "pairs": len(pc), "mean_pair_bp": round(pc.mean()),
                     "median_pair_bp": round(float(np.median(pc))), "t": round(pc.mean() / (pc.std(ddof=1) / np.sqrt(len(pc))), 1) if len(pc) > 2 else np.nan,
                     "elog3_x100": round(elog(r), 2), "worst_notice": round(100 * (r.min() - FRICTION), 1),
                     "by_year": {int(y): (len(x), round(float(x.r.mean()))) for y, x in N.groupby("year")}})
    return rows


def cmd_report(a) -> None:
    M = pd.read_parquet(os.path.join(a.dir, "measured.parquet"))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 80)
    print("pairs measured by kind (ok = OKX perp trading before the anchor):")
    print(M.groupby(["kind", "ok"]).size().unstack(fill_value=0).to_string())
    out = []
    for kind, g in M.groupby("kind"):
        out += summary(g, kind, D_S)
        if kind in ("bt_list", "bn_list_spot", "bn_list_perp", "bn_add", "bn_alpha_fut"):
            out += summary(g[~g.on_upbit_krw], f"{kind} not on Upbit KRW", (1, 2, 3))
            out += summary(g[g.on_upbit_krw], f"{kind} on Upbit KRW", (1, 2, 3))
        if kind.startswith("bn_"):
            out += summary(g[g.year >= 2025], f"{kind} 2025-26", (1, 2, 3))
    R = pd.DataFrame(out)
    print(R.to_string(index=False))
    g = M[M.ok]
    print("\nfirst trade >= +2% above P(anchor), ms after the anchor (median, p25, p75, share within 0..5 s):")
    for kind, x in g.groupby("kind"):
        f = x.groupby("eid").first2pct_ms.min().dropna()
        if len(f):
            print(f"  {kind:22s} n {len(f):3d}  median {f.median():7.0f}  p25 {f.quantile(.25):7.0f}  p75 {f.quantile(.75):7.0f}"
                  f"  hit within 5 s {((f >= -5000) & (f <= 5000)).mean():.2f} of {x.eid.nunique()} notices")
    print("\nnotices with an OKX perp trading before the anchor, by year:")
    print(g.drop_duplicates("eid").groupby(["kind", "year"]).size().unstack(fill_value=0).to_string())
    print("\nalready moved before the anchor: p(anchor) / p(anchor - 60 s) - 1, per pair (median bp; share >= +2 %):")
    for kind, x in g.groupby("kind"):
        v = x.pre60_bp.dropna()
        print(f"  {kind:22s} n {len(v):3d}  median {v.median():+6.0f}  share >= +200 bp {(v >= 200).mean():.2f}")
    print("\npath after the anchor, median bp over pairs (p1 p2 p5 p10 p60 p300 max600):")
    for kind, x in g.groupby("kind"):
        print(f"  {kind:22s}", {c: round(float(x[c].median())) for c in ("p1", "p2", "p5", "p10", "p60", "p300", "max600_bp") if c in x})
    R.to_json(os.path.join(a.dir, "summary.json"), orient="records", force_ascii=False)


# @CLWfeed detection - releaseDate, s: spot articles 2.2-3.0 (6 seen), perp launches 0.87-1.07 (16 seen); the channel
# began in 2026-06 and saw no Alpha + Futures article (all were in 2025), so both lags are tried for those
CHANNEL_LAG_S = {"bn_list_spot": (2.4,), "bn_add": (2.4,), "bn_list_perp": (0.9,), "bn_alpha_fut": (0.9, 2.4)}


def trail_at(W: pd.DataFrame, t: float, D: float) -> float:
    global D_S
    keep, D_S = D_S, (D,)
    try:
        rec = measure_pair(W, t)
    finally:
        D_S = keep
    return np.nan if rec is None else rec.get(f"trail3_d{D}", np.nan)


def anchored_table(rows: list[dict], label: str) -> list[dict]:
    X = pd.DataFrame(rows)
    out = []
    for col in [c for c in X.columns if c.startswith("r_")]:
        N = X.dropna(subset=[col]).groupby("eid").agg(r=(col, "mean"), year=("year", "first"))
        if len(N) < 3:
            continue
        r, r25 = N.r.to_numpy() / 1e4, N[N.year >= 2025].r.to_numpy() / 1e4
        out.append({"set": label, "entry": col[2:], "notices": len(N), "mean_bp": round(N.r.mean()),
                    "median_bp": round(N.r.median()), "t": round(N.r.mean() / N.r.sem(), 1), "elog3": round(elog(r), 2),
                    "elog3_2025_26": round(elog(r25), 2) if len(r25) >= 3 else None, "n_2025_26": len(r25),
                    "worst_pct": round(100 * (r.min() - FRICTION), 1)})
    return out


def cmd_reanchor(a) -> None:
    """Anchors without look-ahead. Binance's releaseDate comes before an article is visible (the channel saw spot
    articles 2.2-3.0 s and perp articles 0.87-1.07 s after it, and on OKX the first +2 % trade follows releaseDate by
    a median 2.3 s / 1.6 s), so entries are timed from release + the channel's lag, or from the first +2 % trade;
    channel sources are timed from the channel's detection."""
    M = pd.read_parquet(os.path.join(a.dir, "measured.parquet"))
    cdir = os.path.join(a.dir, "okx")
    out = []
    for kind, lags in CHANNEL_LAG_S.items():
        g = M[(M.kind == kind) & M.ok]
        for lab, h in ((kind, g), (kind + " not on Upbit KRW", g[~g.on_upbit_krw]), (kind + " on Upbit KRW", g[g.on_upbit_krw])):
            rows = []
            for r in h.itertuples(index=False):
                W = pd.read_parquet(os.path.join(cdir, f"{r.inst}_{int(r.t)}.parquet"))
                rec = {"eid": r.eid, "year": r.year}
                for lag in lags:
                    for d in (0.35, 0.5, 1.0):
                        rec[f"r_release+{lag}+{d}"] = trail_at(W, r.t, round(lag + d, 2))
                j = r.first2pct_ms
                if j == j and -5000 <= j <= 10000:
                    for d in (0.35, 0.5):
                        rec[f"r_jump+{d}"] = trail_at(W, r.t, round(max(j, 0) / 1000 + d, 3))
                rows.append(rec)
            out += anchored_table(rows, lab)
    for kind, Ds in (("up_list_krw", (1, 2, 3)), ("up_list_clw", (0.25, 0.5, 1)), ("bt_list", (0.25, 0.5, 1))):
        g = M[(M.kind == kind) & M.ok]
        for lab, h in ((kind, g),) + (((kind + " not on Upbit KRW", g[~g.on_upbit_krw]), (kind + " on Upbit KRW", g[g.on_upbit_krw]))
                                      if kind == "bt_list" else ()):
            rows = [{"eid": r["eid"], "year": r["year"], **{f"r_{'detection' if kind != 'up_list_krw' else 'stated'}+{D}":
                                                             r.get(f"trail3_d{D}", np.nan) for D in Ds}}
                    for r in h.to_dict("records")]
            out += anchored_table(rows, lab)
    R = pd.DataFrame(out)
    pd.set_option("display.width", 250)
    print(R.to_string(index=False))
    R.to_json(os.path.join(a.dir, "reanchored.json"), orient="records", force_ascii=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["events", "measure", "report", "reanchor"])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--upbit", default="fund_all/upbit_hist/notices.json")
    ap.add_argument("--clw", default="clw_posts.json")
    ap.add_argument("--kinds", default="")
    ap.add_argument("--since", default="2022-01-01")
    a = ap.parse_args()
    {"events": cmd_events, "measure": cmd_measure, "report": cmd_report, "reanchor": cmd_reanchor}[a.cmd](a)


if __name__ == "__main__":
    main()
