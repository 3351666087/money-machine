"""刷钱机日报（第二版，2026-12-19 起）：黑金版式，真钱在前、放大，一屏看完。

One model, two renderings: HTML (e-mail, PushPlus) and plain text (journal, other channels). Each part is read on
its own; a part that fails shows "读取失败" instead of costing the report. Times are Beijing time (UTC+8).

Order: a one-sentence lede, the OKX main account's equity (hero), the real-money lines (perp 2x trend, Upbit listing
follower: large cards), then in small type the experiments that cost nothing, system health and alerts.
Palette: #101014 ground, #D4AF37 gold; gains jade, losses coral; negative numbers with a true minus sign.

E-mail clients: layout in tables, styles inline, a solid colour under every gradient (Gmail drops gradients),
system fonts only, no SVG or canvas (Gmail drops them): the equity curve is table cells.
"""
from __future__ import annotations

import calendar
import html
import json
import os
import re
import shutil
import time
from pathlib import Path

DAY = 86_400
BJ = 8 * 3600
DAY1 = calendar.timegm((2026, 10, 13, 0, 0, 0))        # 第 1 天 of the project (the old report's count)
RETIRED = "机器学习纸面盘（8 个账户）、期权卖 put 纸面盘、组合模拟盘、数据采集、影子挂单"
RETIRED_UNTIL = calendar.timegm((2026, 12, 27, 0, 0, 0))
WEEK = "一二三四五六日"
PERPS = ("BTC-USDT-SWAP", "ETH-USDT-SWAP")
# (group, label, unit): the report's system line; a timer counts when enabled, a service when active
REPORT_UNITS = (("真钱", "永续趋势", "money-machine-perp.timer"), ("真钱", "上币跟随", "money-machine-listing"),
                ("信号", "公告监听", "mm-mslab-ann"), ("信号", "网页推送", "mm-mslab-tgweb"),
                ("信号", "上币录制", "mm-mslab-urec"), ("实验", "资金费实验", "mm-mslab"),
                ("实验", "盘口录制", "mm-mslab-depth"), ("监控", "监控与日报", "money-machine-monitor.timer"))

# palette
BG, CARD, HERO, CHIP, HAIR, HAIR_GOLD = "#101014", "#17171D", "#1A1913", "#1F1F27", "#25252E", "#3B3420"
GOLD, GOLD_BG, GOLD_RULE = "#D4AF37", "#29241A", "#554820"
TEXT, TEXT2, MUTED, FAINT = "#F2EEE3", "#BDB7AA", "#86817A", "#5B5852"
UP, DOWN, AMBER = "#5CCB95", "#EE6E6A", "#E9B44C"
PILL = {"ok": (GOLD, GOLD_BG, "#4A3F1F"), "warn": (AMBER, "#2B2414", "#4A3B18"),
        "bad": (DOWN, "#2E1A1A", "#4D2626"), "off": (MUTED, "#1F1F26", HAIR)}
SERIF = "'Songti SC','STSong','Noto Serif SC','Source Han Serif SC','Noto Serif CJK SC',Georgia,'Times New Roman',serif"
SANS = ("-apple-system,BlinkMacSystemFont,'PingFang SC','Hiragino Sans GB','Microsoft YaHei','Helvetica Neue',"
        "Arial,sans-serif")
NUM = "font-variant-numeric:tabular-nums;"
MINUS = "\u2212"


# ── reading ───────────────────────────────────────────────────────────────
def _bj(ts: float, fmt: str = "%m-%d %H:%M") -> str:
    return time.strftime(fmt, time.gmtime(ts + BJ))


def _safe(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except Exception as e:  # noqa: BLE001 — one part failing must not cost the report
        return {"error": f"{type(e).__name__}: {str(e)[:120]}"}


def account_view() -> dict:
    """The OKX main account through the read-only key."""
    if not os.environ.get("MM_OKX_API_KEY"):
        return {"error": "没有只读密钥"}
    from moneymachine.okx_private import ReadOnlyOkx

    s = ReadOnlyOkx().snapshot()
    return {"equity": s["total_equity_usd"], "positions": s["positions"], "orders": s["open_orders"]}


def perp_view(root: Path, *, now: float) -> dict | None:
    from moneymachine.combo import watch as cw
    from moneymachine.realtrade import watch as rw

    db = rw.open_ro(root)
    if db is None:
        return None
    try:
        last = db.execute("SELECT ts, equity, nav, detail FROM equity ORDER BY ts DESC LIMIT 1").fetchone()
        if last is None:
            return {"empty": True}
        first = db.execute("SELECT ts, equity FROM equity ORDER BY ts LIMIT 1").fetchone()
        ago = db.execute("SELECT equity FROM equity WHERE ts <= ? ORDER BY ts DESC LIMIT 1", (now - DAY,)).fetchone()
        hours: dict[int, float] = {}
        for r in db.execute("SELECT ts, equity FROM equity WHERE ts >= ? ORDER BY ts", (now - DAY,)):
            hours[int(r["ts"] // 3600)] = float(r["equity"])
        det = json.loads(last["detail"] or "{}")
        dec = db.execute("SELECT t, status, signal FROM decisions ORDER BY t DESC LIMIT 1").fetchone()
        fills = cw.combo_fill_costs(db.execute("SELECT * FROM orders WHERE CAST(fill_sz AS REAL) > 0"),
                                    rw._kv(db, "ct", {}) or {})
        peak = float(rw._kv(db, "peak", 1.0) or 1.0)
        halted = bool(rw._kv(db, "halted", False))
    finally:
        db.close()
    d = None if dec is None else {"t": dec["t"] / 1000, "status": dec["status"], "signal": json.loads(dec["signal"] or "{}")}
    return {"equity": float(last["equity"]), "nav": float(last["nav"]), "ts": float(last["ts"]),
            "start_ts": float(first["ts"]), "start_equity": float(first["equity"]),
            "equity_24h": float(ago["equity"]) if ago else None, "peak": max(peak, float(last["nav"])),
            "w": det.get("w_perp") or {}, "decision": d, "fills": len(fills), "halted": halted,
            "stopped": (Path(root) / "STOP").exists(), "curve": [hours[k] for k in sorted(hours)]}


def services_view(probe=None) -> list[dict]:
    from moneymachine import monitor as m

    state = (probe or {}).get("state", m.service_state)
    enabled = (probe or {}).get("timer_enabled", m.timer_enabled)
    return [{"group": g, "label": label, "unit": u, "ok": bool(enabled(u) if u.endswith(".timer") else state(u) == "active")}
            for g, label, u in REPORT_UNITS]


def system_view() -> dict:
    out: dict = {"disk_free_gb": shutil.disk_usage("/").free / 2**30}
    try:
        mem = {k: int(v.split()[0]) for k, v in (ln.split(":", 1) for ln in Path("/proc/meminfo").read_text().splitlines())}
        out["mem_avail_gb"] = mem["MemAvailable"] / 2**20
    except (OSError, KeyError, ValueError):
        pass
    try:
        out["load"] = os.getloadavg()[1]
    except OSError:
        pass
    return out


def build_model(*, now: float, perp_root: Path, listing_root: Path, ann: Path, digest: list[str], unresolved: list[str],
                account=account_view, funding=None, probe=None) -> dict:
    from moneymachine.listing import watch as lw

    return {
        "now": now,
        "day_n": int((now - DAY1) // DAY) + 1,
        "account": _safe(account),
        "perp": _safe(perp_view, perp_root, now=now),
        "listing": _safe(lw.snapshot, listing_root, ann, now=now),
        "services": _safe(services_view, probe),
        "system": _safe(system_view),
        "funding": _safe(funding, int(now * 1000)) if funding else None,
        "digest": list(digest),
        "unresolved": list(unresolved),
    }


# ── small helpers ─────────────────────────────────────────────────────────
def _e(x) -> str:
    return html.escape(str(x), quote=False)


def _ok(x) -> bool:
    return isinstance(x, dict) and "error" not in x


def _signed(x: float, nd: int = 2) -> str:
    """+1.23 / −1.23 / 0.00 (no sign on zero, a true minus)."""
    if round(x, nd) == 0:
        return f"{0:.{nd}f}"
    return f"{x:+.{nd}f}".replace("-", MINUS)


def _col(x: float | None, nd: int = 2) -> str:
    return MUTED if x is None or round(x, nd) == 0 else UP if x > 0 else DOWN


def _move(ch: float, frac: float) -> str:
    """▲ 0.56 U（1.18%） / 持平."""
    if round(ch, 2) == 0:
        return "持平"
    return f"{'▲' if ch > 0 else '▼'} {abs(ch):.2f} U（{abs(frac):.2%}）"


def _spark(vals: list[float]) -> str:
    """Plain-text curve (journal, text channels)."""
    if len(vals) < 4:
        return ""
    lo, hi = min(vals), max(vals)
    bars = "▁▂▃▄▅▆▇█"
    return "".join(bars[int((v - lo) / (hi - lo) * 7) if hi > lo else 3] for v in vals[-24:])


def _mix(a: str, b: str, t: float) -> str:
    x, y = int(a[1:], 16), int(b[1:], 16)
    return "#" + "".join(f"{round(((x >> s) & 255) * (1 - t) + ((y >> s) & 255) * t):02X}" for s in (16, 8, 0))


def _bar_heights(vals: list[float], height: int, min_span: float) -> list[tuple[int, str]]:
    """(height px, colour) per hourly bar, dim to bright gold; the scale spans at least ``min_span`` of the level,
    so a quiet day looks quiet."""
    lo, hi = min(vals), max(vals)
    span = max(hi - lo, min_span * sum(vals) / len(vals))
    base = (hi + lo) / 2 - span / 2
    n = len(vals)
    return [(4 + round((v - base) / span * (height - 4)),
             GOLD if i == n - 1 else _mix("#4A3E1C", "#B8962E", i / max(1, n - 2))) for i, v in enumerate(vals)]


def _bars_push(vals: list[float], height: int = 46, min_span: float = 0.03) -> str:
    """The same bars for PushPlus, a web page rather than e-mail: flex boxes, under half the characters (its limit is
    20,000 characters a message). Rendered inside an HTML comment in the e-mail, so it never contains '--'."""
    if len(vals) < 4:
        return ""
    cells = "".join(f'<i style="flex:1;height:{h}px;background:{col};border-radius:2px 2px 0 0;"></i>'
                    for h, col in _bar_heights(vals, height, min_span))
    out = (f'<div style="display:flex;align-items:flex-end;gap:2px;height:{height}px;">{cells}</div>'
           f'<div style="display:flex;justify-content:space-between;font-size:10px;color:{FAINT};padding-top:7px;'
           f'letter-spacing:1px;"><span>近 {len(vals)} 小时权益</span><span style="{NUM}">'
           f'高 {max(vals):,.2f}　低 {min(vals):,.2f}</span></div>')
    return "" if "--" in out else out


def _bars(vals: list[float], height: int = 46, min_span: float = 0.03) -> str:
    """The equity curve as table cells (e-mail clients drop SVG and canvas): one bar per hour, dim to bright gold.
    The scale spans at least ``min_span`` of the level, so a quiet day looks quiet."""
    if len(vals) < 4:
        return ""
    lo, hi = min(vals), max(vals)
    n = len(vals)
    cells = []
    for h, col in _bar_heights(vals, height, min_span):
        cells.append(f'<td valign="bottom" style="padding:0 1px;vertical-align:bottom;height:{height}px;">'
                     f'<div style="height:{h}px;line-height:{h}px;font-size:0;background:{col};border-radius:2px 2px 0 0;">'
                     f'&nbsp;</div></td>')
    return (f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="table-layout:fixed;">'
            f'<tr>{"".join(cells)}</tr></table>'
            f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0"><tr>'
            f'<td style="font-size:10px;color:{FAINT};padding-top:7px;letter-spacing:1px;">近 {n} 小时权益</td>'
            f'<td align="right" style="font-size:10px;color:{FAINT};padding-top:7px;{NUM}">'
            f'高 {hi:,.2f}　低 {lo:,.2f}</td></tr></table>')


def _when(ts: float, now: float) -> str:
    d = int((ts + BJ) // DAY) - int((now + BJ) // DAY)
    day = {0: "今天", 1: "明天", -1: "昨天"}.get(d, _bj(ts, "%m-%d"))
    return f"{day} {_bj(ts, '%H:%M')}"


def _held(w: dict) -> str:
    parts = []
    for c in ("BTC", "ETH"):
        x = float(w.get(c) or 0)
        parts.append(f"{c} 空仓" if abs(x) < 0.005 else f"{'空' if x < 0 else '多'} {c} {abs(x):.0%}")
    return " · ".join(parts)


def _digest_bj(line: str, now: float) -> str:
    """Digest lines start with a UTC 'MM-DD HH:MM' stamp: show Beijing time."""
    try:
        t = calendar.timegm(time.strptime(f"{time.gmtime(now).tm_year}-{line[:11]}", "%Y-%m-%d %H:%M"))
        if t > now + DAY:                              # a December stamp read in January
            t = calendar.timegm(time.strptime(f"{time.gmtime(now).tm_year - 1}-{line[:11]}", "%Y-%m-%d %H:%M"))
        return _bj(t) + line[11:]
    except ValueError:
        return line


def _perp_upl(account) -> float | None:
    if not (_ok(account) and "positions" in account):
        return None
    return sum(float(x.get("upl") or 0) for x in account["positions"] if x.get("inst") in PERPS)


# ── the parts (one model for both renderings) ─────────────────────────────
def _perp_card(p, now: float, account=None) -> dict:
    card = {"title": "永续趋势 2×", "sub": "BTC / ETH · 全仓 2 倍 · 多空双向 · 每天 08:00 调仓",
            "status": "ok", "pill": "运行中", "metrics": [], "lines": [], "note": ""}
    if p is None:
        return {**card, "status": "off", "pill": "未安装"}
    if not _ok(p) or p.get("empty"):
        return {**card, "status": "bad", "pill": "读取失败", "lines": [("原因", (p or {}).get("error", "还没有成功运行过"))]}
    if p["halted"]:
        card.update(status="bad", pill="已停机")
    elif p["stopped"]:
        card.update(status="warn", pill="已暂停")
    elif now - p["ts"] > 20 * 60:
        card.update(status="warn", pill=f"{(now - p['ts']) / 60:.0f} 分钟没更新")
    dd = p["nav"] / p["peak"] - 1
    gross = sum(abs(float(v or 0)) for v in p["w"].values())
    upl = _perp_upl(account)
    card["metrics"] = [("浮动盈亏", "—" if upl is None else _signed(upl), "" if upl is None else "U", _col(upl)),
                       ("实际杠杆", f"{gross:.2f}", "×", TEXT),
                       ("距最高", _signed(dd * 100, 1), "%", _col(dd * 100, 1))]
    card["lines"].append(("持仓", _held(p["w"])))
    d = p["decision"]
    if d and int((d["t"] + BJ) // DAY) == int((now + BJ) // DAY):
        st = {"done": "已完成", "executing": "执行中", "partial": "没有全部完成", "missed": "错过"}.get(d["status"], d["status"])
        sig = " · ".join(f"{c} {'看空' if float(v) < 0 else '看多' if float(v) > 0 else '中性'}"
                         for c, v in d["signal"].items() if c in ("BTC", "ETH"))
        card["lines"].append(("今日调仓", f"{st}（{sig}）" if sig else st))
    else:
        card["lines"].append(("今日调仓", "还没有记录"))
    card["note"] = (f"下次调仓 {_when((now // DAY + 1) * DAY, now)} · {_bj(p['start_ts'], '%m-%d')} 上线 · "  # 00:00 UTC
                    f"累计成交 {p['fills']} 笔")
    return card


def _feed_marks(f: dict) -> list[tuple[str, str, bool]]:
    def mark(key: str, stale: float) -> tuple[str, bool]:
        x = f.get(key)
        if x is None:
            return "无数据", False
        if key == "clwweb" and x.get("state") != "logged_in":
            return "已退出登录", False
        return ("正常", True) if x["age_s"] <= stale else (f"{x['age_s'] / 60:.0f} 分钟无动静", False)
    marks = [("网页推送", *mark("clwweb", 180)), ("频道轮询", *mark("clwtg", 300)), ("Upbit 轮询", *mark("up_trade", 300))]
    c = f.get("clw")                                    # CryptoListing's API feed: shown while its key is valid
    if c is not None and c.get("state") != "expired":
        down = max(float(c.get("down_s") or 0), c["age_s"])
        left = c.get("expires_in_s")
        if c.get("state") == "connected" and down <= 180:
            marks.insert(0, ("接口推送", "正常" + (f" · 剩 {left / 86400:.0f} 天" if left else ""), True))
        else:
            marks.insert(0, ("接口推送", f"断开 {down / 60:.0f} 分钟", False))
    return marks


def _listing_card(s, now: float) -> dict:
    srcs = (s.get("sources") if isinstance(s, dict) else None) or ["Upbit"]
    card = {"title": "上币跟随" if len(srcs) > 1 else "Upbit 上币跟随",
            "sub": (" · ".join(srcs) + " 上币公告 → 秒级做多欧易永续") if len(srcs) > 1 else "韩元区上币公告 → 秒级做多欧易永续",
            "status": "ok", "pill": "待命中", "metrics": [], "lines": [], "note": ""}
    if not _ok(s):
        return {**card, "status": "bad", "pill": "读取失败", "lines": [("原因", (s or {}).get("error", "?"))]}
    if not s.get("installed"):
        return {**card, "status": "off", "pill": "未安装"}
    if s["halted"]:
        card.update(status="bad", pill="停止开仓")
    elif s["stopped"]:
        card.update(status="warn", pill="已暂停")
    elif s["open"]:
        card.update(pill="持仓中")
    card["metrics"] = [("近 24 小时", str(s["events_24h"]), "次", TEXT if s["events_24h"] else MUTED),
                       ("累计成交", str(s["trades_total"]), "笔", TEXT if s["trades_total"] else MUTED),
                       ("已实现", _signed(s["pnl_total"]), "U", _col(s["pnl_total"]))]
    if s["open"]:
        card["lines"].append(("持仓中", "、".join(str(t).replace("-USDT-SWAP", "") for t in s["open"])))
    last = s.get("last")
    if last:
        why = {"trail": "追踪止损", "max_hold": "到时间", "not_krw": "非韩元区", "no_krw_market": "非韩元区",
               "flatten": "手动清仓", "backstop": "交易所止损"}.get(last["reason"], last["reason"])
        card["lines"].append(("最近一笔", f"{str(last['inst']).replace('-USDT-SWAP', '')} {_signed(last['pnl'])} U"
                                       f"（{why}，{_when(last['ts'], now)}）"))
    if s["trades_total"]:
        card["lines"].append(("胜率", f"{s['wins']} / {s['trades_total']}"))
    st = s.get("selftest")
    if st:
        bits = [f"{_when(st['ts'], now)} {'通过' if st['ok'] else '没通过'}"]
        if st.get("fill_ms") is not None:
            bits.append(f"成交 {st['fill_ms']:.0f}ms")
        if st.get("close_ms") is not None:
            bits.append(f"清场 {st['close_ms']:.0f}ms")
        card["lines"].append(("下单自检", " · ".join(bits)))
    ll = (s.get("feeds") or {}).get("last_listing")
    if ll:
        card["lines"].append(("最近公告", f"{ll.get('source', 'Upbit')} {'、'.join(ll['coins'][:4]) or '?'}"
                                          f"（{_when(ll['ts'], now)}）"))
    if s["skips_7d"]:
        card["lines"].append(("7 天没跟", f"{s['skips_7d']} 次 · 最近一次：{_skip_zh(s['last_skip'])}"))
    card["feeds"] = _feed_marks(s.get("feeds") or {})
    card["note"] = "每次 3× 权益 · 逐仓 10× · 回撤 3% 平仓 · 交易所 5% 兜底 · 最长 10 分钟 · 非韩元区即走"
    return card


SKIP_ZH = (("no tradable perp", "欧易没有能做的永续"), ("this coin set was entered", "24 小时内跟过同一批币"),
           ("events today already", "今天的次数用完了"), ("daily stop", "当日止损"), ("STOP file", "手动暂停中"),
           ("halted", "已停止开仓"), ("sizing:", "仓位算不出来"), ("after the watcher saw it", "信号读得太晚"))


def _skip_zh(reason) -> str:
    """The follower's skip reason (English, from its ledger) in a few Chinese words."""
    r = str(reason or "")
    m = re.match(r"seen ([\d.]+) s after (the relay detected it|Upbit's stated time) \(limit ([\d.]+) s", r)
    if m:
        late = float(m.group(1))
        if late >= DAY:
            return f"旧公告重新出现（晚了 {late / DAY:.0f} 天）"
        if late >= 3600:
            return f"晚了 {late / 3600:.0f} 小时"
        ref = "推送" if m.group(2).startswith("the relay") else "公告时间"
        return f"比{ref}晚 {late:.1f} 秒（上限 {m.group(3)} 秒）"
    for k, v in SKIP_ZH:
        if k in r:
            return v
    return r[:36]


def _lab_lines(m: dict) -> list[tuple[str, str]]:
    sv = {x["unit"]: x["ok"] for x in m["services"]} if isinstance(m["services"], list) else {}
    out = [("资金费结算", ("运行中" if sv.get("mm-mslab") else "没在运行") + " · 第 2–4 批模拟单 · 按登记攒满 20–30 笔再判")]
    f = m.get("funding")
    if isinstance(f, dict) and "ann" in f:
        state = ("已满足，该重评了" if f["run"] >= f["need_days"] else
                 f"已连续 {f['run']} 天达到" if f["run"] else "未达到")
        out.append(("资金费套利", f"30 天年化 BTC {_signed(f['ann']['BTC'][30] * 100, 1)}% · "
                                 f"ETH {_signed(f['ann']['ETH'][30] * 100, 1)}% · 门槛 {f['level']:.0%}，{state}"))
    elif isinstance(f, dict) and "missing" in f:
        out.append(("资金费套利", f"{f['missing']} 的数据不完整，今天不计算"))
    elif isinstance(f, dict) and "error" in f:
        out.append(("资金费套利", f"查询失败：{f['error']}"))
    return out


def _change(m: dict) -> tuple[float, float] | None:
    """(USDT, fraction) the account moved in 24 h: live equity against the perp ledger's record."""
    a, p = m["account"], m["perp"]
    if _ok(a) and "equity" in a and _ok(p) and p and p.get("equity_24h"):
        ch = a["equity"] - p["equity_24h"]
        return ch, ch / p["equity_24h"]
    return None


def _since(m: dict) -> tuple[float, float, float] | None:
    """(USDT, fraction, start ts) since the perp line went live."""
    a, p = m["account"], m["perp"]
    if _ok(a) and "equity" in a and _ok(p) and p and p.get("start_equity"):
        ch = a["equity"] - p["start_equity"]
        return ch, ch / p["start_equity"], p["start_ts"]
    return None


def _trouble(m: dict) -> list[str]:
    sv = m["services"]
    bad = [x["label"] for x in sv if not x["ok"]] if isinstance(sv, list) else ["服务状态读不出来"]
    return bad + list(m["unresolved"])


def _lede(m: dict) -> str:
    """One sentence: the day in plain words."""
    parts = []
    p, s = m["perp"], m["listing"]
    if _ok(p) and p and not p.get("empty"):
        gross = sum(abs(float(v or 0)) for v in p["w"].values())
        upl = _perp_upl(m["account"])
        if gross < 0.005:
            parts.append("永续空仓等信号")
        else:
            side = {(True, False): "空单", (False, True): "多单"}.get(
                (any(float(v) < 0 for v in p["w"].values()), any(float(v) > 0 for v in p["w"].values())), "多空单")
            parts.append(f"永续{side}" + ("" if upl is None or round(upl, 2) == 0 else
                                         f"浮{'盈' if upl > 0 else '亏'} {abs(upl):.2f}U"))
    else:
        parts.append("永续趋势读不出来")
    if _ok(s) and s.get("installed"):
        n = s["events_24h"]
        parts.append("上币跟随 24 小时内没有出手" if not n else
                     f"上币跟随 24 小时内出手 {n} 次、已实现 {_signed(s['pnl_24h'])}U")
    t = _trouble(m)
    parts.append("系统一切正常" if not t else f"有 {len(t)} 件事要处理")
    return "，".join(parts) + "。"


def _title(m: dict) -> str:
    tm = time.gmtime(m["now"] + BJ)
    head = f"【刷钱机日报】{tm.tm_mon}月{tm.tm_mday}日"
    a, ch = m["account"], _change(m)
    if _ok(a) and "equity" in a:
        if ch is not None:
            return f"{head} · 权益 {a['equity']:.2f}U（24h {_signed(ch[1] * 100)}%）"
        return f"{head} · 权益 {a['equity']:.2f}U"
    return head


# ── HTML ─────────────────────────────────────────────────────────────────
def _row(inner: str, pad: str = "0 16px") -> str:
    return f'<tr><td style="padding:{pad};">{inner}</td></tr>'


def _table(inner: str, style: str = "") -> str:
    return f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="{style}">{inner}</table>'


def _pill(status: str, text: str) -> str:
    fg, bg, bd = PILL.get(status, PILL["off"])
    return (f'<span style="display:inline-block;padding:3px 10px;border-radius:999px;background:{bg};color:{fg};'
            f'border:1px solid {bd};font-size:11px;font-weight:600;letter-spacing:1px;white-space:nowrap;">● {_e(text)}</span>')


def _section(zh: str, en: str, *, gold: bool) -> str:
    col = GOLD if gold else MUTED
    return _row(_table(f'<tr><td style="font-family:{SERIF};font-size:{17 if gold else 14}px;color:{col};'
                       f'letter-spacing:3px;">{_e(zh)}</td><td align="right" style="font-size:10px;color:{FAINT};'
                       f'letter-spacing:3px;">{_e(en)}</td></tr>'), "28px 24px 12px")


def _rule() -> str:
    return _row(f'<div style="height:1px;line-height:1px;font-size:0;background:{GOLD_RULE};'
                f'background-image:linear-gradient(90deg,{BG},{GOLD} 50%,{BG});">&nbsp;</div>', "0 24px")


def _kv_table(lines: list[tuple[str, str]], *, size: int = 13, color: str = TEXT, key_w: int = 72) -> str:
    return _table("".join(f'<tr><td width="{key_w}" style="padding:5px 0;font-size:12px;color:{MUTED};vertical-align:top;'
                          f'white-space:nowrap;">{_e(k)}</td><td style="padding:5px 0;font-size:{size}px;color:{color};'
                          f'line-height:1.55;">{_e(v)}</td></tr>' for k, v in lines))


def _metrics(ms: list[tuple[str, str, str, str]]) -> str:
    w = 100 // len(ms)
    return _table("<tr>" + "".join(
        f'<td width="{w}%" style="padding:18px 0 4px;vertical-align:top;">'
        f'<div style="font-size:11px;color:{MUTED};letter-spacing:1px;">{_e(k)}</div>'
        f'<div style="margin-top:5px;{NUM}white-space:nowrap;"><span style="font-size:25px;font-weight:600;color:{col};'
        f'letter-spacing:-.5px;">{_e(v)}</span>'
        + (f'<span style="font-size:12px;color:{MUTED};font-weight:600;margin-left:3px;">{_e(u)}</span>' if u else "")
        + '</div></td>' for k, v, u, col in ms) + "</tr>")


def _feeds(feeds: list[tuple[str, str, bool]]) -> str:
    n = len(feeds)
    cells = []
    for i, (name, txt, ok) in enumerate(feeds):
        pad = "0 4px 0 0" if i == 0 else "0 0 0 4px" if i == n - 1 else "0 2px"
        cells.append(f'<td width="{100 // n}%" style="padding:{pad};vertical-align:top;">'
                     f'<div style="background:{CHIP};border-radius:8px;padding:8px 4px;text-align:center;'
                     f'font-size:12px;color:{TEXT2};white-space:nowrap;">'
                     f'<span style="color:{UP if ok else DOWN};">●</span> {_e(name)}'
                     + ("" if ok else f'<div style="font-size:11px;color:{DOWN};margin-top:3px;">{_e(txt)}</div>')
                     + '</div></td>')
    return (f'<div style="font-size:12px;color:{MUTED};margin:10px 0 7px;">信号源</div>'
            + _table(f'<tr>{"".join(cells)}</tr>', "table-layout:fixed;"))


def _card(c: dict) -> str:
    parts = [_table(f'<tr><td style="font-size:18px;font-weight:700;color:{TEXT};letter-spacing:.5px;">'
                    f'<span style="display:inline-block;width:3px;height:17px;background:{GOLD};border-radius:2px;'
                    f'vertical-align:-2px;margin-right:9px;"></span>{_e(c["title"])}</td>'
                    f'<td align="right" style="vertical-align:middle;">{_pill(c["status"], c["pill"])}</td></tr>'),
             f'<div style="font-size:12px;color:{MUTED};margin:6px 0 0 12px;line-height:1.5;">{_e(c["sub"])}</div>']
    if c["metrics"]:
        parts.append(_metrics(c["metrics"]))
    if c["lines"] or c.get("feeds"):
        parts.append(f'<div style="height:1px;line-height:1px;font-size:0;background:{HAIR};margin:14px 0 6px;">&nbsp;</div>')
    if c["lines"]:
        parts.append(_kv_table(c["lines"]))
    if c.get("feeds"):
        parts.append(_feeds(c["feeds"]))
    if c["note"]:
        parts.append(f'<div style="font-size:11px;color:{FAINT};margin-top:12px;line-height:1.6;">{_e(c["note"])}</div>')
    return _row(_table(f'<tr><td style="padding:18px 18px 16px;">{"".join(parts)}</td></tr>',
                       f"background:{CARD};border:1px solid {HAIR};border-radius:16px;border-collapse:separate;"),
                "0 16px 14px")


def _hero(m: dict) -> str:
    a, p = m["account"], m["perp"]
    if not (_ok(a) and "equity" in a):
        body = (f'<div style="font-size:12px;color:{TEXT2};letter-spacing:2px;">账户总权益</div>'
                f'<div style="font-size:14px;color:{DOWN};margin-top:10px;">读取失败：{_e((a or {}).get("error", "?"))}</div>')
    else:
        moves = []
        ch, since = _change(m), _since(m)
        if ch:
            moves.append((ch, "近 24 小时"))
        if since:
            moves.append((since, f"{_bj(since[2], '%m-%d')} 上线以来"))
        rows = "".join(f'<div style="font-size:13px;margin-top:6px;{NUM}"><span style="color:{_col(x[0])};font-weight:600;">'
                       f'{_e(_move(x[0], x[1]))}</span><span style="color:{MUTED};">　{_e(label)}</span></div>'
                       for x, label in moves)
        chart = _bars(p.get("curve") or []) if _ok(p) and p else ""
        chart_push = _bars_push(p.get("curve") or []) if chart else ""
        n_pos = len([x for x in a["positions"] if abs(float(x.get("pos") or 0)) > 0])
        body = (_table(f'<tr><td style="font-size:12px;color:{TEXT2};letter-spacing:2px;">账户总权益</td>'
                       f'<td align="right" style="font-size:10px;color:{FAINT};letter-spacing:2px;">OKX 主账户</td></tr>')
                + f'<div style="margin-top:10px;{NUM}white-space:nowrap;"><span style="font-size:46px;font-weight:300;'
                  f'color:{TEXT};letter-spacing:-1px;">{a["equity"]:,.2f}</span><span style="font-size:14px;color:{GOLD};'
                  f'font-weight:600;letter-spacing:2px;"> USDT</span></div>'
                + rows
                + (f'<!--opt--><div style="margin-top:20px;">{chart}</div><!--/opt-->' if chart else "")
                + (f'<!--push:<div style="margin-top:20px;">{chart_push}</div>:push-->' if chart_push else "")
                + f'<div style="font-size:11px;color:{FAINT};margin-top:14px;letter-spacing:1px;">'
                  f'持仓 {n_pos} 个 · 挂单 {a["orders"]} 个</div>')
    return _row(_table(f'<tr><td style="padding:22px 22px 20px;">{body}</td></tr>',
                       f"background:{HERO};background-image:linear-gradient(140deg,#231F14 0%,{HERO} 45%,#141418 100%);"
                       f"border:1px solid {HAIR_GOLD};border-radius:20px;border-collapse:separate;"), "22px 16px 4px")


def render_html(m: dict) -> str:
    now = m["now"]
    lede = _lede(m)
    out = [f'<!--pre--><div style="display:none;max-height:0;overflow:hidden;opacity:0;color:{BG};">{_e(lede)}</div><!--/pre-->',
           f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0" bgcolor="{BG}" '
           f'style="background:{BG};font-family:{SANS};"><tr><td align="center" style="padding:8px 0 24px;">',
           '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="max-width:600px;">']
    # masthead
    out.append(_row(f'<div style="font-size:11px;letter-spacing:5px;color:{GOLD};font-weight:600;">◆ MONEY MACHINE</div>'
                    f'<div style="font-family:{SERIF};font-size:30px;color:{TEXT};margin-top:10px;letter-spacing:4px;">刷钱机日报</div>'
                    f'<div style="font-size:12px;color:{MUTED};margin-top:8px;letter-spacing:1px;{NUM}">'
                    f'{_bj(now, "%Y.%m.%d")} · 周{WEEK[time.gmtime(now + BJ).tm_wday]} · 第 {m["day_n"]} 天'
                    f'<span style="color:{FAINT};"> · 北京 {_bj(now, "%H:%M")}</span></div>'
                    f'<div style="font-family:{SERIF};font-size:15px;color:{TEXT2};margin-top:16px;line-height:1.75;">'
                    f'{_e(lede)}</div>', "28px 24px 20px"))
    out.append(_rule())
    out.append(_hero(m))
    # real money, large
    out.append(_section("真金白银", "REAL MONEY", gold=True))
    out.append(_card(_perp_card(m["perp"], now, m["account"])))
    out.append(_card(_listing_card(m["listing"], now)))
    # experiments, small
    out.append(_section("沙盘推演", "NO MONEY AT RISK", gold=False))
    out.append(_row(_kv_table(_lab_lines(m), size=12, color=TEXT2), "0 24px"))
    # system
    out.append(_section("系统", "SYSTEM", gold=False))
    sv, sy = m["services"], m["system"]
    if isinstance(sv, list):
        bad = [x for x in sv if not x["ok"]]
        head = (f'<span style="color:{UP};font-weight:600;">● 全部 {len(sv)} 项正常</span>' if not bad else
                f'<span style="color:{DOWN};font-weight:600;">● {len(bad)} 项不正常：{_e("、".join(x["label"] for x in bad))}</span>')
        units = "".join(f'<span style="display:inline-block;white-space:nowrap;margin:0 14px 6px 0;">'
                        f'<span style="color:{UP if x["ok"] else DOWN};">●</span> {_e(x["label"])}</span>' for x in sv)
        out.append(_row(f'<div style="font-size:13px;">{head}</div>'
                        f'<div style="font-size:12px;color:{MUTED};margin-top:10px;line-height:1.6;">{units}</div>', "0 24px"))
    else:
        out.append(_row(f'<div style="font-size:13px;color:{DOWN};">服务状态读不出来：{_e(sv.get("error", "?"))}</div>', "0 24px"))
    if _ok(sy) and "disk_free_gb" in sy:
        bits = [f"磁盘剩 {sy['disk_free_gb']:.1f} GB"]
        if "mem_avail_gb" in sy:
            bits.append(f"内存剩 {sy['mem_avail_gb']:.1f} GB")
        if "load" in sy:
            bits.append(f"负载 {sy['load']:.2f}")
        out.append(_row(f'<div style="font-size:11px;color:{FAINT};margin-top:4px;{NUM}">{"　·　".join(bits)}</div>', "0 24px"))
    # alerts
    dg, un = m["digest"], m["unresolved"]
    out.append(_section("告警", f"ALERTS · {len(dg)}" if dg else "ALERTS", gold=False))
    items = []
    if not dg and not un:
        items.append(f'<div style="font-size:13px;color:{UP};">● 一切正常，没有新告警</div>')
    for line in dg[-30:]:
        line = _digest_bj(line, now)
        col = DOWN if "告警" in line[:20] else UP if "已恢复" in line[:20] else TEXT2
        items.append(f'<div style="font-size:12px;color:{col};line-height:1.6;padding:3px 0 3px 10px;'
                     f'border-left:2px solid {HAIR};margin-bottom:5px;">{_e(line)}</div>')
    if len(dg) > 30:
        items.append(f'<div style="font-size:12px;color:{FAINT};">（较早的 {len(dg) - 30} 条省略）</div>')
    if un:
        items.append(f'<div style="font-size:12px;color:{DOWN};font-weight:600;margin-top:10px;letter-spacing:1px;">仍未解决</div>')
        items += [f'<div style="font-size:12px;color:{TEXT2};line-height:1.6;padding:3px 0 3px 10px;'
                  f'border-left:2px solid {DOWN};margin-top:5px;">{_e(u)}</div>' for u in un]
    out.append(_row("".join(items), "0 24px"))
    # footer
    foot = ["要暂停上币跟随、清仓或改参数，直接跟我说。"]
    if now < RETIRED_UNTIL:
        foot.insert(0, f"12 月 19 日起停用：{RETIRED}。结论已出或用不上，数据都留在服务器上。")
    out.append(_row(f'<div style="height:1px;line-height:1px;font-size:0;background:{HAIR};">&nbsp;</div>'
                    f'<div style="font-size:11px;color:{FAINT};line-height:1.8;margin-top:14px;">'
                    f'{"<br>".join(_e(x) for x in foot)}</div>'
                    f'<div style="font-size:10px;color:{GOLD_RULE};letter-spacing:4px;margin-top:16px;">◆ MONEY MACHINE</div>',
                    "28px 24px 8px"))
    out.append("</table></td></tr></table>")
    return "".join(out)


def html_document(title: str, fragment: str) -> str:
    """The full document for e-mail (PushPlus takes the fragment)."""
    return ('<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<meta name="color-scheme" content="dark"><meta name="supported-color-schemes" content="dark">'
            f'<title>{_e(title)}</title></head><body style="margin:0;padding:0;background:{BG};">{fragment}</body></html>')


def message_html(title: str, text: str) -> str:
    """Any plain message (alerts, trade notices) in the same black and gold."""
    lines = "".join(f'<div style="font-size:14px;color:{TEXT};line-height:1.7;margin-top:6px;">{_e(x)}</div>'
                    for x in text.splitlines() if x.strip())
    head = title.strip("【】 ")
    return (f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0" bgcolor="{BG}" '
            f'style="background:{BG};font-family:{SANS};"><tr><td align="center" style="padding:20px 12px;">'
            f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="max-width:560px;">'
            f'<tr><td style="padding:0 8px 12px;font-size:11px;letter-spacing:5px;color:{GOLD};font-weight:600;">◆ MONEY MACHINE</td></tr>'
            f'<tr><td>' + _table(f'<tr><td style="padding:18px 18px 16px;"><div style="font-family:{SERIF};font-size:19px;'
                                f'color:{GOLD};letter-spacing:2px;">{_e(head)}</div>{lines}</td></tr>',
                                f"background:{CARD};border:1px solid {HAIR_GOLD};border-radius:16px;border-collapse:separate;")
            + f'</td></tr><tr><td style="padding:12px 8px 0;font-size:11px;color:{FAINT};">北京时间 {_bj(time.time())}</td></tr>'
            f'</table></td></tr></table>')


# ── plain text ───────────────────────────────────────────────────────────
def render_text(m: dict) -> str:
    now = m["now"]
    out = [f"刷钱机日报 · {_bj(now, '%Y.%m.%d')} 周{WEEK[time.gmtime(now + BJ).tm_wday]} · 第 {m['day_n']} 天"
           f"（北京 {_bj(now, '%H:%M')}）", _lede(m), ""]
    a, ch, since = m["account"], _change(m), _since(m)
    if _ok(a) and "equity" in a:
        out.append(f"账户总权益 {a['equity']:,.2f} USDT" + (f"，近 24 小时 {_move(*ch)}" if ch else "")
                   + (f"，上线以来 {_move(since[0], since[1])}" if since else ""))
    else:
        out.append(f"账户读取失败：{(a or {}).get('error', '?')}")
    out += ["", "【真金白银】"]
    for c in (_perp_card(m["perp"], now, a), _listing_card(m["listing"], now)):
        out.append(f"■ {c['title']}（{c['pill']}）")
        if c["metrics"]:
            out.append("  " + " · ".join(f"{k} {v}{(' ' + u) if u and u != '%' and u != '×' else u}"
                                         for k, v, u, _ in c["metrics"]))
        out += [f"  {k}：{v}" for k, v in c["lines"]]
        if c.get("feeds"):
            out.append("  信号源：" + " · ".join(f"{n} {t}" for n, t, _ in c["feeds"]))
        if c["note"]:
            out.append(f"  {c['note']}")
    out += ["", "【沙盘推演】"] + [f"  {k}：{v}" for k, v in _lab_lines(m)]
    sv = m["services"]
    if isinstance(sv, list):
        bad = [x["label"] for x in sv if not x["ok"]]
        out += ["", f"【系统】{'全部 ' + str(len(sv)) + ' 项正常' if not bad else '不正常：' + '、'.join(bad)}"]
    if m["digest"]:
        out += ["", f"【告警】自上次日报 {len(m['digest'])} 条"] + [f"  - {_digest_bj(x, now)}" for x in m["digest"][-30:]]
    if m["unresolved"]:
        out += ["", "【仍未解决】"] + [f"  - {x}" for x in m["unresolved"]]
    return "\n".join(out)


def build(**kw) -> tuple[str, str, str]:
    """(title, text, html fragment) of the daily report."""
    m = build_model(**kw)
    return _title(m), render_text(m), render_html(m)
