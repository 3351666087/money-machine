"""Server watchdog: run every few minutes (systemd timer); push alerts + a daily summary.

What gets sent (quiet by design: one report a day, push only what needs action now):
  - a crit problem pushes once, when it first appears; at most MAX_PUSH_PER_DAY pushes a UTC day,
    the rest wait for the daily report
  - warnings, recoveries and over-the-cap problems go into the next daily report, never on their own
  - a problem that stays open is not re-sent; the daily report lists it under "still unresolved"

Checks (each yields an alert key, so the same problem is not re-sent every run):
  - systemd services active
  - market data fresh (last processed 1m bar per symbol)
  - today's portfolio decisions executed (after 00:30 UTC), no strategy errors
  - errors / liquidations in the ledger since the last run
  - service memory vs its MemoryMax, free disk
  - drawdown of each strategy from its peak
  - forward-collector files still growing
  - candidates OKX no longer lists (hourly)
  - the trend account on OKX spot (demo or real money), when installed: problems its own ledger recorded,
    runs that stopped coming, a halt. Its lines and a funding-rate watch line go into the daily report
  - the combination trial on the demo account (combo), the same way, when installed
  - the perp trend account on the OKX main account (perp, real money), the same way, when installed

Channels (set in the server's .env; none set → journal only):
  MM_ALERT_FEISHU_WEBHOOK   Feishu custom bot webhook URL
  MM_ALERT_PUSHPLUS_TOKEN   PushPlus token (WeChat; pushplus.plus is unreachable from some overseas servers)
  MM_ALERT_WEBHOOK          any URL that accepts a plain-text POST (e.g. an ntfy topic)
  MM_ALERT_SMTP_USER        e-mail via SMTP over SSL (default smtp.gmail.com:465); with Gmail use an
  MM_ALERT_SMTP_PASSWORD    app password (myaccount.google.com/apppasswords), not the account password
  MM_ALERT_EMAIL_TO         recipient (default: MM_ALERT_SMTP_USER); MM_ALERT_SMTP_HOST overrides the host
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import smtplib
import sqlite3
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

log = logging.getLogger(__name__)
DAY = 86_400_000
MAX_PUSH_PER_DAY = 3        # immediate alerts a UTC day; anything beyond waits for the daily report
PUSHPLUS_MAX = 18_000       # characters of HTML per PushPlus message: it took the 19,465-character daily report and
                            # refused 19,590 ("发送内容过大，不能超过2万字", 2026-12-21; refused 12-20 and 12-21 too)
DIGEST_MAX = 200            # lines kept for the next report if delivery keeps failing
EVENT_LOOKBACK_MS = 10 * 60_000
REAL_ROOT = Path("runs/real/t1c")            # the trend account's own folder (realtrade), relative to the app
REAL_TIMER = "money-machine-real.timer"
COMBO_ROOT = Path("runs/real/combo")         # the combination trial on the demo account (combo), relative to the app
COMBO_TIMER = "money-machine-combo.timer"
PERP_ROOT = Path("runs/real/perp2x")         # the perp trend account on the OKX main account (real money)
PERP_TIMER = "money-machine-perp.timer"
LISTING_ROOT = Path("runs/real/listing")     # the Upbit listing follower (real money), relative to the app
ANN_DIR = Path("/opt/money-machine/mslab/ann")
# What runs since 2026-12-19 (the paper / ML / options / combo lines were retired that day), with the level a stopped
# unit alerts at: the real-money program and the notice watcher push at once, the rest waits for the daily report.
LIVE_UNITS = (("money-machine-listing", "crit"), ("mm-mslab-ann", "crit"), ("mm-mslab-tgweb", "warn"),
              ("mm-mslab-urec", "warn"), ("mm-mslab", "warn"), ("mm-mslab-depth", "warn"))
NAMES = {"ML_v2": "机器学习策略", "S0_hold_btc": "买入持有BTC", "P0_placebo": "随机对照组",
         "A1a_smoothed": "探索组·信号平滑", "P2_placebo_smoothed": "随机对照·平滑",
         "B1b_concentrated": "探索组·小资金集中", "P1_placebo_concentrated": "随机对照·小资金集中",
         "T1b_trend": "趋势跟踪 BTC+ETH"}
PORTFOLIO_IDS = ("ML_v2", "P0_placebo", "A1a_smoothed", "P2_placebo_smoothed", "B1b_concentrated",
                 "P1_placebo_concentrated", "T1b_trend")
CANDIDATES = Path("store/ml/candidates.txt")  # the paper config's symbols_file, relative to the app


@dataclass(frozen=True)
class Alert:
    key: str
    level: str  # warn | crit
    message: str


# ── probes (thin wrappers so tests can replace them) ─────────────────────
def _systemctl(*args: str) -> str:
    try:
        return subprocess.run(["systemctl", *args], capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def service_state(name: str) -> str:
    return _systemctl("is-active", name) or "unknown"


def timer_enabled(name: str) -> bool:
    return _systemctl("is-enabled", name) == "enabled"


def service_memory(name: str) -> tuple[int, int]:
    """(memory the process really uses, MemoryMax). systemd's MemoryCurrent also counts the page cache
    of files the service wrote or read (e.g. 518 of the paper process's 936 MB on 2026-10-21), which the
    kernel reclaims under pressure, so it over-states the risk; the cgroup's ``anon`` memory does not."""
    out = _systemctl("show", name, "-p", "MemoryCurrent", "-p", "MemoryMax", "--value").split()
    try:
        cur, mx = int(out[0]), int(out[1])
    except (IndexError, ValueError):
        return 0, 0
    try:
        stat = Path(f"/sys/fs/cgroup/system.slice/{name}.service/memory.stat").read_text().split("\n")
        cur = next(int(line.split()[1]) for line in stat if line.startswith("anon "))
    except (OSError, StopIteration, ValueError, IndexError):
        pass
    return cur, mx


# ── checks ───────────────────────────────────────────────────────────────
def check(db_path: Path, *, now_ms: int, since_ms: int,
          services=("money-machine-paper", "money-machine-collect", "money-machine-execlab"),
          collect_dir: Path | None = None, portfolio_strategies=PORTFOLIO_IDS,
          lag_min: float = 10, mem_frac: float = 0.85, mem_clear: float = 0.75, disk_min_gb: float = 2.0,
          dd_warn: float = 0.10, probe=None, open_keys=()) -> list[Alert]:
    probe = probe or {"state": service_state, "memory": service_memory,
                      "disk_free": lambda p: shutil.disk_usage(p).free}
    alerts: list[Alert] = []
    for s in services:
        st = probe["state"](s)
        if st != "active":
            alerts.append(Alert(f"svc:{s}", "crit", f"服务 {s} 状态是 {st}"))
        cur, mx = probe["memory"](s)
        # hysteresis: raise above mem_frac, clear only below mem_clear (no flapping around the line)
        if mx and cur / mx > (mem_clear if f"mem:{s}" in open_keys else mem_frac):
            alerts.append(Alert(f"mem:{s}", "warn", f"{s} 实际内存 {cur / 2**20:.0f}MB（不含文件缓存），已到上限的 {cur / mx:.0%}"))
    free = probe["disk_free"](str(db_path.parent))
    if free < disk_min_gb * 2**30:
        alerts.append(Alert("disk", "warn", f"磁盘只剩 {free / 2**30:.1f}GB"))

    if not db_path.exists():
        return alerts + [Alert("ledger", "crit", f"找不到账本 {db_path}")]
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    row = db.execute("SELECT run_id FROM runs WHERE mode='paper' ORDER BY created_at DESC LIMIT 1").fetchone()
    if not row:
        return alerts + [Alert("ledger", "crit", "账本里没有模拟盘记录")]
    run_id = row[0]
    st = db.execute("SELECT blob FROM state WHERE run_id=?", (run_id,)).fetchone()
    if st:
        last = json.loads(st[0])["broker"]["last_bar_ts"]
        if last:
            lag = (now_ms - max(last.values())) / 60_000
            stale = sum((now_ms - v) / 60_000 > lag_min for v in last.values())
            if lag > lag_min:
                alerts.append(Alert("data:stale", "crit", f"行情停止更新 {lag:.0f} 分钟"))
            elif stale > len(last) * 0.2:
                alerts.append(Alert("data:partial", "warn", f"{stale}/{len(last)} 个币的行情超过 {lag_min:.0f} 分钟没更新"))

    today = now_ms - now_ms % DAY
    if now_ms - today > 30 * 60_000:
        done = {s for (s,) in db.execute(
            "SELECT DISTINCT strategy FROM events WHERE run_id=? AND kind='ml_targets' AND ts>=?", (run_id, today))}
        known = {s for (s,) in db.execute("SELECT DISTINCT strategy FROM equity WHERE run_id=?", (run_id,))}
        for s in portfolio_strategies:
            if s in known and s not in done:
                alerts.append(Alert(f"decision:{s}", "crit", f"{NAMES.get(s, s)} 今天的决策没有执行"))
    for ts, s, kind, msg in db.execute(
            "SELECT ts, strategy, kind, message FROM events WHERE run_id=? AND ts>? AND (level='error' OR kind "
            "IN ('liquidation','risk_halt','ml_skip','missed_decision','decision_dropped')) ORDER BY ts", (run_id, since_ms)):
        lvl = "crit" if kind in ("liquidation", "strategy_error", "handler_error", "task_died") else "warn"
        # key on the message, not ts: a recurring error (e.g. polling a delisted instrument every few
        # minutes) is one problem — alert once, remind every 6h — not a fresh alert on every run.
        # Distinct events (different messages) still alert individually.
        digest = hashlib.sha1(msg.encode()).hexdigest()[:12]
        alerts.append(Alert(f"event:{kind}:{s}:{digest}", lvl, f"{NAMES.get(s, s or '-')} {kind}: {msg[:200]}"))

    for s, in db.execute("SELECT DISTINCT strategy FROM equity WHERE run_id=?", (run_id,)):
        eq = [e for (e,) in db.execute("SELECT equity FROM equity WHERE run_id=? AND strategy=? ORDER BY ts",
                                       (run_id, s))]
        if len(eq) >= 2:
            peak = max(eq)
            dd = 1 - eq[-1] / peak
            if dd > dd_warn and s != "S0_hold_btc":
                alerts.append(Alert(f"dd:{s}", "warn", f"{NAMES.get(s, s)} 从高点回撤 {dd:.1%}"))
    db.close()

    if collect_dir is not None and collect_dir.exists():
        files = list(collect_dir.glob("**/*.parquet"))
        if not files or time.time() - max(f.stat().st_mtime for f in files) > 20 * 60:
            alerts.append(Alert("collect:stale", "warn", "数据采集超过 20 分钟没有新快照"))
    return alerts


def live_checks(*, now_ms: int, since_ms: int, open_keys=(), probe=None, listing_root: Path = LISTING_ROOT,
                ann: Path = ANN_DIR, mem_frac: float = 0.85, mem_clear: float = 0.75, disk_min_gb: float = 2.0,
                disk_path: str = "/") -> list[Alert]:
    """The checks since 2026-12-19: the live units, the perp timer, disk, and the listing follower with its feeds
    (the perp account's own checks are added by run_once)."""
    probe = probe or {}
    state = probe.get("state", service_state)
    memory = probe.get("memory", service_memory)
    alerts: list[Alert] = []
    for unit, level in LIVE_UNITS:
        st = state(unit)
        if st != "active":
            alerts.append(Alert(f"svc:{unit}", level, f"服务 {unit} 状态是 {st}"))
        cur, mx = memory(unit)
        if mx and cur / mx > (mem_clear if f"mem:{unit}" in open_keys else mem_frac):
            alerts.append(Alert(f"mem:{unit}", "warn", f"{unit} 实际内存 {cur / 2**20:.0f}MB（不含文件缓存），已到上限的 {cur / mx:.0%}"))
    if not probe.get("timer_enabled", timer_enabled)(PERP_TIMER):
        alerts.append(Alert("timer:perp", "crit", "永续趋势的定时器没有启用：不会再调仓"))
    free = probe.get("disk_free", lambda p: shutil.disk_usage(p).free)(disk_path)
    if free < disk_min_gb * 2**30:
        alerts.append(Alert("disk", "warn", f"磁盘只剩 {free / 2**30:.1f}GB"))
    try:
        from moneymachine.listing import watch as lw

        alerts += [Alert(*x) for x in lw.problems(listing_root, ann, now=now_ms / 1000, since=since_ms / 1000)]
    except Exception as e:  # noqa: BLE001 — being unable to read it is itself the alert
        alerts.append(Alert("listing:watch", "crit", f"上币跟随的账本读不出来：{type(e).__name__}: {str(e)[:120]}"))
    return alerts


def real_alerts(root: Path, *, now_ms: int, since_ms: int, enabled: bool) -> list[Alert]:
    """The trend account's ledger (its own file and clock in seconds); silent when it is not installed."""
    from moneymachine.realtrade import watch

    return [Alert(*p) for p in watch.problems(root, now=now_ms / 1000, since=since_ms / 1000, enabled=enabled)]


def funding_stats(now_ms: int, fetch=None, *, level: float = 0.10, need_days: int = 14) -> dict:
    """Funding actually settled on the BTC and ETH perps, annualised: the gross yield of a spot-long /
    perp-short carry before costs. The re-evaluation trigger is fixed in
    research/2026-10-15_刷钱机v4_结果.md §5: the two coins' 30-day average at or above ``level`` on each of
    the last ``need_days`` days. ``{"missing": coin}`` when a coin's history has gaps."""
    if fetch is None:
        from moneymachine.market.okx_rest import OkxRest

        fetch = OkxRest().funding_recent
    span = 30 + need_days
    rates = {c: fetch(f"{c}-USDT-SWAP", now_ms - (span + 1) * DAY) for c in ("BTC", "ETH")}
    for c, rows in rates.items():
        if not rows or min(t for t, _ in rows) > now_ms - span * DAY + DAY or max(t for t, _ in rows) < now_ms - DAY:
            return {"missing": c}

    def ann(c: str, end: int, days: int) -> float:
        return sum(r for t, r in rates[c] if end - days * DAY <= t < end) / days * 365

    def both(end: int) -> float:
        return (ann("BTC", end, 30) + ann("ETH", end, 30)) / 2

    run = 0
    while run < need_days and both(now_ms - run * DAY) >= level:
        run += 1
    return {"ann": {c: {7: ann(c, now_ms, 7), 30: ann(c, now_ms, 30)} for c in ("BTC", "ETH")},
            "both": both(now_ms), "run": run, "level": level, "need_days": need_days}


def funding_line(now_ms: int, fetch=None, *, level: float = 0.10, need_days: int = 14) -> str:
    """funding_stats as one line of the old daily summary."""
    try:
        st = funding_stats(now_ms, fetch, level=level, need_days=need_days)
        if "missing" in st:
            return f"资金费观察：{st['missing']} 的数据不完整，今天不计算"
        head = "；".join(f"{c} 7 天 {st['ann'][c][7]:+.1%}、30 天 {st['ann'][c][30]:+.1%}" for c in ("BTC", "ETH"))
        rule = f"两者 30 天平均 ≥ {level:.0%}，连续 {need_days} 天"
        if st["run"] >= need_days:
            return (f"【需要处理】资金费重评条件已满足（{rule}），现在 {st['both']:+.1%}："
                    f"按 v4 结果第 5 节重评资金费套利。{head}（年化）")
        tail = f"已连续 {st['run']} 天达到" if st["run"] else "未达到"
        return f"资金费观察（年化）：{head}。重评条件（{rule}）：{tail}，现在 {st['both']:+.1%}"
    except Exception as e:  # noqa: BLE001 — a failed lookup must not cost the daily report
        return f"资金费观察：查询失败 — {type(e).__name__}: {str(e)[:120]}"


def daily_summary(db_path: Path, *, real_root: Path | None = None, funding=None, combo_root: Path | None = None,
                  perp_root: Path | None = None) -> str:
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    run_id, created = db.execute(
        "SELECT run_id, created_at FROM runs WHERE mode='paper' ORDER BY created_at DESC LIMIT 1").fetchone()
    st = json.loads(db.execute("SELECT blob FROM state WHERE run_id=?", (run_id,)).fetchone()[0])["broker"]
    marks = st["marks"]
    lines = [f"刷钱机日报（第 {int((time.time() * 1000 - created) // DAY) + 1} 天）"]
    for sid, a in st["accounts"].items():
        upnl = sum(p["qty"] * (marks.get(k, p["avg_px"]) - p["avg_px"]) for k, p in a["positions"].items())
        eq = a["balance"] + upnl
        first = db.execute("SELECT equity FROM equity WHERE run_id=? AND strategy=? ORDER BY ts LIMIT 1",
                           (run_id, sid)).fetchone()
        start = first[0] if first and first[0] else eq
        lines.append(f"{NAMES.get(sid, sid)}：{eq:,.0f}（{eq / start - 1:+.2%}），持仓 {len(a['positions'])} 个，"
                     f"手续费 {a['fees_total']:,.1f}，资金费 {a['funding_total']:+,.1f}")
    today = int(time.time() * 1000) // DAY * DAY
    decided = dict(db.execute("SELECT strategy, message FROM events WHERE run_id=? AND kind='ml_targets' AND ts>=? "
                              "ORDER BY ts", (run_id, today)))
    for s in PORTFOLIO_IDS:
        if s in st["accounts"]:
            lines.append(f"今日决策 {NAMES.get(s, s)}：{decided.get(s, '今日没有决策')}")
    db.close()
    okx = okx_line()
    if okx:
        lines.append(okx)
    if real_root is not None:
        try:
            from moneymachine.realtrade import watch

            lines += watch.summary(real_root, now=time.time())
        except Exception as e:  # noqa: BLE001 — the rest of the report still goes out
            lines.append(f"趋势账户（OKX 现货）：读取账本失败 — {type(e).__name__}: {str(e)[:120]}")
    if combo_root is not None:
        try:
            from moneymachine.combo import watch as combo_watch

            lines += combo_watch.summary(combo_root, now=time.time())
        except Exception as e:  # noqa: BLE001 — the rest of the report still goes out
            lines.append(f"组合模拟账户：读取账本失败 — {type(e).__name__}: {str(e)[:120]}")
    if perp_root is not None:
        try:
            from moneymachine.perp import watch as perp_watch

            lines += perp_watch.summary(perp_root, now=time.time())
        except Exception as e:  # noqa: BLE001 — the rest of the report still goes out
            lines.append(f"永续趋势真钱账户：读取账本失败 — {type(e).__name__}: {str(e)[:120]}")
    if funding is not None:
        lines.append(funding(int(time.time() * 1000)))
    return "\n".join(lines)


def okx_line() -> str | None:
    """Real OKX account, read-only (stage 1 of real trading); None when no key is configured."""
    if not os.environ.get("MM_OKX_API_KEY"):
        return None
    try:
        from moneymachine.okx_private import ReadOnlyOkx

        s = ReadOnlyOkx().snapshot()
        return (f"OKX 实盘账户（只读）：权益 {s['total_equity_usd']:,.2f} USD，持仓 {len(s['positions'])} 个，"
                f"挂单 {s['open_orders']} 个，密钥权限 {s['perm']}")
    except Exception as e:  # noqa: BLE001 — message never contains the credentials
        return f"OKX 实盘账户（只读）：查询失败 — {type(e).__name__}: {str(e)[:120]}"


# ── delivery ─────────────────────────────────────────────────────────────
class Rejected(RuntimeError):
    """The service answered but refused the message; ``code`` is its own result code."""

    def __init__(self, code, text: str):
        super().__init__(text)
        self.code = code


def _post(url: str, **kw) -> None:
    """POST and check the service's own result code: Feishu and PushPlus answer HTTP 200
    even when they reject the message (bad token, wrong webhook), with code ≠ 0/200. PushPlus puts the reason in
    ``data`` (999: "发送内容过大，不能超过2万字"); it is logged with long tokens masked."""
    r = httpx.post(url, timeout=10, **kw)
    r.raise_for_status()
    try:
        j = r.json()
    except ValueError:
        return
    code = j.get("code", 0) if isinstance(j, dict) else 0
    if code not in (0, 200):
        why = re.sub(r"[A-Za-z0-9_-]{20,}", "…", str(j.get("data") or ""))[:160]
        raise Rejected(code, f"rejected: code {code} {j.get('msg', '')}" + (f" ({why})" if why else ""))


def _email(title: str, text: str, html: str | None = None) -> None:
    from email.message import EmailMessage

    user = os.environ["MM_ALERT_SMTP_USER"]
    msg = EmailMessage()
    msg["Subject"], msg["From"] = title, user
    msg["To"] = os.environ.get("MM_ALERT_EMAIL_TO") or user
    msg.set_content(text)
    if html:
        from moneymachine.dailyreport import html_document

        msg.add_alternative(html_document(title, html), subtype="html")
    with smtplib.SMTP_SSL(os.environ.get("MM_ALERT_SMTP_HOST", "smtp.gmail.com"), 465, timeout=20) as s:
        s.login(user, os.environ["MM_ALERT_SMTP_PASSWORD"].replace(" ", ""))  # Gmail shows it in groups of 4
        s.send_message(msg)


def _rich(title: str, text: str, html: str | None) -> str | None:
    """The HTML for e-mail and PushPlus: the daily report's own, else the message in the report's black and gold."""
    if html:
        return html
    try:
        from moneymachine.dailyreport import message_html

        return message_html(title, text)
    except Exception:  # noqa: BLE001 — plain text still goes out
        return None


def _push_html(title: str, text: str, rich: str | None) -> str | None:
    """The HTML PushPlus gets, at most PUSHPLUS_MAX characters: the rich message without the e-mail preheader
    (<!--pre-->) and with each optional part (<!--opt-->, the hourly equity bars) in its push form when it has one
    (<!--push:...:push-->, hidden in e-mail); over the limit without the optional parts; then the text in the compact
    frame; None = plain text."""
    for cand in (rich, _rich(title, text, None) if rich else None):
        if not cand:
            continue
        p = re.sub(r"<!--pre-->.*?<!--/pre-->", "", cand, flags=re.S)
        p = re.sub(r"<!--opt-->.*?<!--/opt--><!--push:(.*?):push-->", r"<!--opt-->\1<!--/opt-->", p, flags=re.S)
        if len(p) > PUSHPLUS_MAX:
            p = re.sub(r"<!--opt-->.*?<!--/opt-->", "", p, flags=re.S)
        if len(p) <= PUSHPLUS_MAX:
            return p
    return None


def _pushplus(tok: str, title: str, text: str, push: str | None) -> None:
    """HTML when there is some; if PushPlus refuses it (999, e.g. too long), the plain text once more."""
    url = "https://www.pushplus.plus/send"
    try:
        _post(url, json={"token": tok, "title": title, "content": push or text, "template": "html" if push else "txt"})
    except Rejected as e:
        if not push or e.code != 999:
            raise
        log.warning("pushplus refused the HTML (%s); sending the plain text", e)
        _post(url, json={"token": tok, "title": title, "content": text, "template": "txt"})


def send(title: str, text: str, html: str | None = None) -> list[str] | None:
    """Channels that delivered: [] = every configured channel failed (run_once retries);
    None = nothing configured (journal only, nothing to retry). ``html`` (a fragment) goes to e-mail and PushPlus;
    without it they get the text in the same black-and-gold frame."""
    body = f"{title}\n{text}"
    rich = _rich(title, text, html)
    push = _push_html(title, text, rich)
    channels = []
    if url := os.environ.get("MM_ALERT_FEISHU_WEBHOOK"):
        channels.append(("feishu", lambda u=url: _post(u, json={"msg_type": "text", "content": {"text": body}})))
    if tok := os.environ.get("MM_ALERT_PUSHPLUS_TOKEN"):
        channels.append(("pushplus", lambda: _pushplus(tok, title, text, push)))
    if url := os.environ.get("MM_ALERT_WEBHOOK"):
        channels.append(("webhook", lambda u=url: _post(u, content=body.encode(), headers={
            "Title": title.encode("utf-8").decode("latin-1", "ignore")})))
    if os.environ.get("MM_ALERT_SMTP_USER") and os.environ.get("MM_ALERT_SMTP_PASSWORD"):
        channels.append(("email", lambda: _email(title, text, rich)))
    sent = []
    for name, deliver in channels:
        try:
            deliver()
            sent.append(name)
        except (httpx.HTTPError, RuntimeError, smtplib.SMTPException, OSError) as e:
            # log the error type only: URLs and SMTP replies may contain secrets
            log.warning("alert delivery via %s failed: %s", name, e if isinstance(e, RuntimeError)
                        else type(e).__name__)
    log.info("[%s] %s\n%s", ",".join(sent) or "journal-only", title, text)
    return sent if channels else None


def run_once(db_path: Path, state_path: Path, *, collect_dir: Path | None = None, summary_after_min: int = 40,
             now_ms: int | None = None, probe=None, sender=send, real_root: Path | None = None, funding=None,
             combo_root: Path | None = None, perp_root: Path | None = None, checks=None, report=None) -> dict:
    """One monitor pass. ``checks(now_ms=, since_ms=, open_keys=)`` replaces the paper-ledger checks and
    ``report(digest=, unresolved=, now_ms=) -> (title, text, html)`` the text-only daily summary (both since
    2026-12-19; db_path may then be None)."""
    now_ms = now_ms or int(time.time() * 1000)
    state = _load_state(state_path, now_ms)
    # look back: event rows carry their own ts but become visible only when the ledger commits, up to
    # minutes later. Re-reading is harmless, event keys stay in "open" while they are in the window.
    since_ms = state.get("last_run", now_ms - 600_000) - EVENT_LOOKBACK_MS
    if checks is not None:
        alerts = checks(now_ms=now_ms, since_ms=since_ms, open_keys=tuple(state["open"]))
        if state.get("checks") != "live":
            # first pass of the 2026-12-19 checks: what only the retired checks (paper, ML, combo, T1c) kept open
            # is dropped without a "recovered" line, and so is their part of the digest
            keep = {a.key for a in alerts}
            state["open"] = {k: v for k, v in state["open"].items() if k in keep}
            state["digest"] = []
            state["checks"] = "live"
    else:
        alerts = check(db_path, now_ms=now_ms, since_ms=since_ms,
                       collect_dir=collect_dir, probe=probe, open_keys=tuple(state["open"]))
    if real_root is not None:
        try:
            alerts += real_alerts(real_root, now_ms=now_ms, since_ms=since_ms,
                                  enabled=(probe or {}).get("timer_enabled", timer_enabled)(REAL_TIMER))
        except Exception as e:  # noqa: BLE001 — being unable to read it is itself the alert
            alerts.append(Alert("real:watch", "crit", f"趋势账户（OKX 现货）的账本读不出来：{type(e).__name__}: {str(e)[:120]}"))
    if combo_root is not None:
        try:
            from moneymachine.combo import watch as combo_watch

            alerts += [Alert(*p) for p in combo_watch.problems(
                combo_root, now=now_ms / 1000, since=since_ms / 1000,
                enabled=(probe or {}).get("timer_enabled", timer_enabled)(COMBO_TIMER))]
        except Exception as e:  # noqa: BLE001 — being unable to read it is itself the alert
            alerts.append(Alert("combo:watch", "crit", f"组合模拟账户的账本读不出来：{type(e).__name__}: {str(e)[:120]}"))
    if perp_root is not None:
        try:
            from moneymachine.perp import watch as perp_watch

            alerts += [Alert(*p) for p in perp_watch.problems(
                perp_root, now=now_ms / 1000, since=since_ms / 1000,
                enabled=(probe or {}).get("timer_enabled", timer_enabled)(PERP_TIMER))]
        except Exception as e:  # noqa: BLE001 — being unable to read it is itself the alert
            alerts.append(Alert("perp:watch", "crit", f"永续趋势真钱账户的账本读不出来：{type(e).__name__}: {str(e)[:120]}"))
    if probe is None and now_ms - state.get("okx_checked", 0) > 3_600_000:   # real account: hourly, read-only
        state["okx_checked"] = now_ms
        line = okx_line()
        state["okx_alert"] = line if line and ("查询失败" in line or "read_only" not in line) else None
        paper = db_path is not None              # the candidate list belongs to the paper process
        state["delisted"] = delisted_candidates() if paper else []
        state["candidates_n"] = len(_candidates()) if paper else 0
    if state.get("okx_alert"):
        alerts.append(Alert("okx:api", "warn", state["okx_alert"]))
    alerts += candidate_alerts(state.get("delisted") or [], state.get("candidates_n") or 0)
    current = {a.key: a for a in alerts}
    day = time.strftime("%Y-%m-%d", time.gmtime(now_ms / 1000))
    stamp = time.strftime("%m-%d %H:%M", time.gmtime(now_ms / 1000))
    pushed = state.get("pushed") if (state.get("pushed") or {}).get("day") == day else {"day": day, "n": 0}
    msgs = state.get("msgs", {})
    digest = list(state.get("digest", []))
    # an open problem is never re-sent: it shows up in the daily report until it clears
    fresh = [a for a in current.values() if a.key not in state["open"]]
    # the decision check only starts at 00:30: before that a missed decision is not "recovered", just old
    keep_decision = now_ms % DAY <= 30 * 60_000
    recovered = [k for k in state["open"] if k not in current and not k.startswith("event:")
                 and not (k.startswith("decision:") and keep_decision)]
    # the cap counts e-mails, not problems: everything new and urgent in one run goes in one e-mail
    push = [a for a in fresh if a.level == "crit"] if pushed["n"] < MAX_PUSH_PER_DAY else []
    push_ok = True                          # [] from the sender = delivery failed: retry on the next run
    if push:
        text = "\n".join(f"- {a.message}" for a in push)
        if pushed["n"] + 1 == MAX_PUSH_PER_DAY:
            text += f"\n（今天第 {MAX_PUSH_PER_DAY} 封即时告警，已到上限：今天之后的新告警放进明天的日报）"
        push_ok = sender("【刷钱机告警】", text) != []
        pushed["n"] += push_ok
    open_ = {k: v for k, v in state["open"].items() if k in current or (k.startswith("decision:") and keep_decision)}
    for a in fresh:
        if a in push and not push_ok:
            continue                        # not marked: sent again on the next run
        open_[a.key] = now_ms / 1000
        msgs[a.key] = a.message
        if a not in push:
            digest.append(f"{stamp} {'告警' if a.level == 'crit' else '提醒'}：{a.message}")
    digest += [f"{stamp} 已恢复：{msgs.get(k, k)}" for k in recovered]
    digest = digest[-DIGEST_MAX:]
    msgs = {k: v for k, v in msgs.items() if k in open_}
    if now_ms % DAY > summary_after_min * 60_000 and state.get("summary_day") != day:
        try:
            if report is not None:
                title, text, html = report(digest=digest, unresolved=unresolved(open_, msgs), now_ms=now_ms)
                ok = sender(title, text, html=html) != []
            else:
                text = daily_summary(db_path, real_root=real_root, funding=funding, combo_root=combo_root,
                                     perp_root=perp_root)
                ok = sender("【刷钱机日报】", text + _report_tail(digest, open_, msgs)) != []
            if ok:
                state["summary_day"] = day
                digest = []
        except Exception as e:  # noqa: BLE001
            log.warning("daily summary failed: %s", e)
    state.update(open=open_, msgs=msgs, digest=digest, pushed=pushed,
                 last_run=now_ms if push_ok else state.get("last_run", now_ms))
    tmp = state_path.with_name(state_path.name + ".tmp")
    tmp.write_text(json.dumps(state))
    os.replace(tmp, state_path)
    return {"alerts": len(alerts), "sent": len(fresh), "recovered": len(recovered)}


def unresolved(open_: dict, msgs: dict) -> list[str]:
    """Problems still open, for the report (one-off events are in the digest already)."""
    return sorted({msgs.get(k, k) for k in open_ if not k.startswith("event:")})


def _report_tail(digest: list[str], open_: dict, msgs: dict, show: int = 40) -> str:
    """The daily report's alert part: what happened since the last report, and what is still wrong."""
    lines = []
    if digest:
        lines += ["", f"自上次日报以来的告警、提醒和恢复（{len(digest)} 条）："]
        if len(digest) > show:
            lines.append(f"- （较早的 {len(digest) - show} 条省略）")
        lines += [f"- {x}" for x in digest[-show:]]
    unresolved = sorted({msgs.get(k, k) for k in open_})
    if unresolved:
        lines += ["", "仍未解决："] + [f"- {m}" for m in unresolved]
    return "\n".join(lines)


def _load_state(path: Path, now_ms: int) -> dict:
    empty = {"open": {}, "last_run": now_ms - 600_000}
    if not path.exists():
        return empty
    try:
        return json.loads(path.read_text())
    except ValueError:      # a damaged state file must not stop the monitor for good
        log.warning("monitor state unreadable, starting afresh")
        return empty


def _candidates(path: Path = CANDIDATES) -> list[str]:
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip()] if path.exists() else []


def delisted_candidates(path: Path = CANDIDATES) -> list[str]:
    """Candidates OKX no longer lists. The paper process stops using such a symbol by itself (while
    running and at start-up, see live.run_paper), but the line stays in the file until someone removes
    it: scripts/drop_candidate.sh."""
    wanted = _candidates(path)
    if not wanted:
        return []
    try:
        from moneymachine.market.okx_rest import OkxRest

        listed = {d["instId"] for d in OkxRest().get("/api/v5/public/instruments", {"instType": "SWAP"})}
    except Exception as e:  # noqa: BLE001
        log.warning("instrument list unavailable: %s", e)
        return []
    return [c for c in wanted if listed and c not in listed]


def startup_refuses(missing: int, wanted: int) -> bool:
    """The rule in live.run_paper: the paper process starts without up to max(2, 10%) of its symbols
    (it drops them and settles their positions) and refuses beyond that, taking OKX's instrument list
    for incomplete. Repeated here because this module is also uploaded on its own (scripts/push_env.sh,
    scripts/install_real.sh); tests/test_delisting.py holds the two together."""
    return missing > max(2, wanted // 10)


def candidate_alerts(delisted: list[str], wanted: int) -> list[Alert]:
    """One alert per delisted candidate, so one left in the file does not hide the next delisting."""
    if startup_refuses(len(delisted), wanted):
        return [Alert("candidates:missing", "crit",
                      f"候选名单里有 {len(delisted)} 个合约不在 OKX 的合约列表里（{', '.join(delisted[:5])} 等），"
                      f"超过模拟盘启动时能容忍的 {max(2, wanted // 10)} 个：现在重启会启动失败。"
                      "也可能是 OKX 返回的合约列表不完整，先核实，不要急着删名单")]
    return [Alert(f"candidates:delisted:{s}", "crit",
                  f"候选币 {s} 已在 OKX 下架。模拟盘会自己停用它（有持仓按最后价格了结），重启不受影响。"
                  f"请把它从候选名单里删掉：scripts/server.sh root@服务器IP drop-candidate {s}")
            for s in delisted]
