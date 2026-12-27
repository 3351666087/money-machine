"""Read-only views of the listing follower and the feeds it reads, for the monitor's alerts and the daily report.

Standard library only (the monitor imports this every few minutes). Nothing here talks to the exchange or writes.
  - the follower's ledger: runs/real/listing/{events,trades}.jsonl (paper and demo runs live in sub-folders)
  - the watcher's files: <ann>/polls.jsonl (one line per source per minute), <ann>/tgweb.jsonl (the Telegram web
    client's heartbeat every 30 s), <ann>/seen.jsonl (every notice / post seen)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

DAY = 86_400
LISTING_KINDS = ("up_list_krw", "up_list_other", "up_list_tg", "bt_list_tg", "bn_list_spot_tg", "bn_list_perp_tg")
SOURCE = {"up_list_krw": "Upbit", "up_list_other": "Upbit", "up_list_tg": "Upbit", "bt_list_tg": "Bithumb",
          "bn_list_spot_tg": "币安现货", "bn_list_perp_tg": "币安永续"}
FEEDS = (("up_trade", "Upbit 公告轮询", 300, "crit"), ("clwtg", "频道每秒轮询", 300, "warn"))
# a source that is up but rate limited (HTTP 429) is a backup the follower does not wait for: worth a message only
# when nothing has been answered for an hour (Upbit blocks the notice list now and then for ~30 min, 2026-12-19/20)
BLOCKED_S = 3600
OLD_MS = 3_600_000   # a notice record this long after its stated time is an old notice the list showed again (12-20)
BACKUP_NOTE = {"up_trade": "接口推送、网页推送和频道轮询照常，这条只是备份", "clwtg": "接口推送和网页推送照常"}
TGWEB_STALE_S = 180
STARTS_DAY, ODD_DAY = 3, 5      # watcher starts / unexpected answers in 24 h worth a line in the daily report
CLW_DOWN_S = 300        # the CryptoListing relay (optional: only while a key is set; its minute lines carry a state)


def _rows(path: Path, tail_bytes: int | None = None) -> list[dict]:
    try:
        with open(path, "rb") as f:
            if tail_bytes:
                size = os.fstat(f.fileno()).st_size
                f.seek(max(0, size - tail_bytes))
                if size > tail_bytes:
                    f.readline()                       # drop the cut first line
            raw = f.read().decode("utf-8", "replace")
    except OSError:
        return []
    out = []
    for line in raw.splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if isinstance(r, dict):
            out.append(r)
    return out


def feeds(ann: Path, *, now: float) -> dict:
    """Per source: seconds since its last per-minute line, and that minute's polls / errors / 429s; the web push's
    last heartbeat; the last listing record."""
    ann = Path(ann)
    out: dict = {}
    rows = _rows(ann / "polls.jsonl", 200_000)                 # ~2 hours of minute lines from all sources
    t0 = min((float(r.get("minute") or 0) for r in rows), default=now)
    answered: dict = {}
    for r in rows:
        k = r.get("key")
        if k:
            out[k] = {"age_s": now - float(r.get("minute") or 0) - 60, "polls": r.get("polls"), "err": r.get("err"),
                      "r429": r.get("r429"), "rtt_p50": r.get("rtt_p50"),
                      **{a: r[a] for a in ("state", "down_s", "tier", "expires_in_s") if a in r}}
            if (r.get("polls") or 0) - (r.get("r429") or 0) - (r.get("err") or 0) > 0:
                answered[k] = float(r.get("minute") or 0)
    for k, x in out.items():                                   # seconds since a minute with an answered request
        x["ok_age_s"] = now - answered.get(k, t0) - 60
    hb = [r for r in _rows(ann / "tgweb.jsonl", 16_000) if r.get("type") == "hb"]
    if hb:
        out["clwweb"] = {"age_s": now - float(hb[-1].get("t_ms") or 0) / 1000, "state": hb[-1].get("state"),
                         "posts": hb[-1].get("posts")}
    seen = [r for r in _rows(ann / "seen.jsonl", 256_000) if r.get("kind") in LISTING_KINDS and r.get("seen_ms")
            and float(r.get("seen_minus_stated_ms") or 0) <= OLD_MS]            # not an older page of Upbit's list
    if seen:
        s = seen[-1]
        out["last_listing"] = {"ts": float(s["seen_ms"]) / 1000, "coins": s.get("coins") or [], "kind": s.get("kind"),
                               "key": s.get("key"), "source": SOURCE.get(s.get("kind"), "?")}
    return out


def snapshot(root: Path, ann: Path, *, now: float) -> dict:
    """The follower's state for the daily report."""
    root = Path(root)
    ev = _rows(root / "events.jsonl")
    tr = _rows(root / "trades.jsonl")
    starts = [e for e in ev if e.get("kind") == "account"]
    start_ts = float(starts[-1]["ts"]) if starts else None
    halts = [e for e in ev if e.get("kind") == "halt" and start_ts is not None and float(e.get("ts", 0)) > start_ts]
    enters = [e for e in ev if e.get("kind") == "enter"]
    closes = [t for t in tr if t.get("type") == "close"]
    opened = {t.get("tid") for t in tr if t.get("type") == "open"}
    open_now = sorted(opened - {t.get("tid") for t in closes} - {None})
    skips = [e for e in ev if e.get("kind") == "skip" and float(e.get("ts", 0)) >= now - 7 * DAY]
    day_starts = [e for e in ev if e.get("kind") == "day_start"]
    last = closes[-1] if closes else None
    src = [e for e in ev if e.get("kind") == "sources"]
    kinds = (src[-1].get("entry_kinds") or []) if src else ["up_list_krw", "up_list_tg"]
    sources = list(dict.fromkeys(SOURCE.get(k, k) for k in kinds))
    return {
        "installed": root.exists(),
        "started": start_ts,
        "stopped": (root / "STOP").exists(),
        "halted": halts[-1].get("reason") if halts else None,
        "events_24h": sum(float(e.get("ts", 0)) >= now - DAY for e in enters),
        "events_7d": sum(float(e.get("ts", 0)) >= now - 7 * DAY for e in enters),
        "events_total": len(enters),
        "trades_total": len(closes),
        "pnl_total": sum(float(t.get("pnl") or 0) for t in closes),
        "pnl_24h": sum(float(t.get("pnl") or 0) for t in closes if float(t.get("ts", 0)) >= now - DAY),
        "wins": sum(float(t.get("pnl") or 0) > 0 for t in closes),
        "open": open_now,
        "skips_7d": len(skips),
        "last_skip": skips[-1].get("reason") if skips else None,
        "day_start_equity": float(day_starts[-1]["equity"]) if day_starts else None,
        "last": None if last is None else {
            "inst": last.get("inst"), "reason": last.get("reason"), "pnl": float(last.get("pnl") or 0),
            "ret_on_margin": last.get("ret_on_margin"), "held_s": last.get("held_s"), "ts": float(last.get("ts", 0))},
        "feeds": feeds(ann, now=now),
        "selftest": _selftest(root),
        "sources": sources,
    }


def _selftest(root: Path) -> dict | None:
    """The last live self-test of the order path (listing/selftest.py, run by the user)."""
    rows = _rows(Path(root) / "selftest.jsonl")
    if not rows:
        return None
    r = rows[-1]
    steps = {s.get("step"): s for s in r.get("steps") or []}
    entry = steps.get("entry") or {}
    flat = steps.get("flat, no algo left") or {}
    return {"ts": float(r.get("ts", 0)), "ok": r.get("rc") == 0 and all(s.get("ok") for s in steps.values()),
            "fill_ms": entry.get("send_to_fill_ms"), "ack_ms": entry.get("ack_ms"), "close_ms": flat.get("close_ms")}


def problems(root: Path, ann: Path, *, now: float, since: float) -> list[tuple[str, str, str]]:
    """(key, level, message) for the monitor: crit pushes at once, warn waits for the daily report."""
    root = Path(root)
    if not (root / "events.jsonl").exists():
        return []
    out: list[tuple[str, str, str]] = []
    s = snapshot(root, ann, now=now)
    if s["stopped"]:
        out.append(("listing:stop", "warn", "上币跟随已暂停（STOP 文件）：不会开新仓，持仓照常管理"))
    if s["halted"]:
        out.append(("listing:halt", "crit", f"上币跟随停止开新仓：{s['halted']}"))
    for e in _rows(root / "events.jsonl", 512_000):
        if float(e.get("ts", 0)) <= since:
            continue
        kind = e.get("kind")
        if kind == "error":
            out.append((f"event:listing:error:{e.get('where', '')}:{int(float(e['ts']))}", "crit",
                        f"上币跟随出错（{e.get('where', '')}）：{str(e.get('error', ''))[:160]}"))
        elif kind == "backstop_failed":
            out.append((f"event:listing:backstop:{e.get('inst')}:{int(float(e['ts']))}", "crit",
                        f"上币跟随：{e.get('inst')} 的交易所止损没挂上：{str(e.get('error', ''))[:160]}"))
        elif kind == "alert" and str(e.get("key", "")).startswith("exitfail:"):
            out.append((f"event:listing:{e['key']}:{int(float(e['ts']))}", "crit",
                        f"上币跟随：{e.get('title')}：{str(e.get('text', ''))[:200]}"))
        elif kind == "daily_stop":
            out.append(("listing:daily_stop", "warn", "上币跟随触发当日止损：今天不再开新仓"))
    odd = [r for r in _rows(Path(ann) / "anomalies.jsonl", 256_000) if float(r.get("t") or 0) >= now - DAY]
    starts = sum(r.get("key") == "start" for r in odd)
    if starts >= STARTS_DAY:
        out.append(("listing:watcher:restarts", "warn", f"公告监听程序 24 小时内启动了 {starts} 次（每次约有 15 秒看不到公告）"))
    if len(odd) - starts >= ODD_DAY:
        last = [r for r in odd if r.get("key") != "start"][-1]
        out.append(("listing:watcher:odd", "warn", f"公告监听程序 24 小时内收到 {len(odd) - starts} 次异常内容（已跳过，监听没停）："
                    f"{last.get('key')} {str(last.get('error', ''))[:100]}"))
    f = s["feeds"]
    for key, name, stale, level in FEEDS:
        x = f.get(key)
        if x is None or x["age_s"] > stale:
            out.append((f"listing:feed:{key}", level, f"信号源「{name}」超过 {stale // 60} 分钟没有动静"))
        elif x.get("ok_age_s", 0) > BLOCKED_S:
            out.append((f"listing:429:{key}", "warn", f"信号源「{name}」超过 {x['ok_age_s'] / 3600:.0f} 小时没有拿到回应"
                        f"（被限流或出错），{BACKUP_NOTE.get(key, '其他信号源照常')}"))
    c = f.get("clw")
    if c is not None:
        if c.get("state") == "expired":
            out.append(("listing:feed:clw:expired", "warn",
                        "CryptoListing 接口推送的 key 已到期或被拒：上币跟随回到频道推送和每秒轮询"))
        elif max(float(c.get("down_s") or 0), c["age_s"]) > CLW_DOWN_S:
            down = max(float(c.get("down_s") or 0), c["age_s"])
            out.append(("listing:feed:clw", "warn", f"CryptoListing 接口推送断开 {down / 60:.0f} 分钟（频道推送和每秒轮询照常）"))
    w = f.get("clwweb")
    if w is not None:
        if w.get("state") != "logged_in":
            out.append(("listing:feed:clwweb:login", "warn",
                        "网页版 Telegram 已退出登录：推送停了（每秒轮询照常），需要重新扫码"))
        elif w["age_s"] > TGWEB_STALE_S:
            out.append(("listing:feed:clwweb", "warn", f"网页版推送 {w['age_s'] / 60:.0f} 分钟没有心跳（每秒轮询照常）"))
    return out
