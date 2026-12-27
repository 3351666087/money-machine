"""The daily report since 2026-12-19 (dailyreport.py), the listing follower's watch (listing/watch.py) and the
monitor's live checks and HTML delivery. No network, no keys: the perp ledger comes from the perp trader against
its fake exchange."""
from __future__ import annotations

import json

from test_combo import T0, closes
from test_perp import make

from moneymachine import dailyreport as R
from moneymachine import monitor
from moneymachine.listing import watch as LW

DAY = 86_400
ALL_UP = {"state": lambda u: "active", "timer_enabled": lambda u: True, "memory": lambda u: (0, 0),
          "disk_free": lambda p: 20 * 2**30}


def perp_ledger(tmp_path):
    """A real perp ledger: the downtrend day (two short legs), then a second pass for the equity row."""
    tr, ex, clock, _ = make(tmp_path, closes(-1.0, start_px=(44_850, 1_466)))
    tr.run_once()
    clock.t += 5 * 60_000
    tr.run_once()
    return tmp_path / "perp", clock.t / 1000


def feeds(ann, now: float, *, tg_state="logged_in", up_age=30.0):
    ann.mkdir(parents=True, exist_ok=True)
    rows = [{"key": "up_trade", "minute": now - 60 - up_age, "polls": 7, "err": 0, "r429": 0},
            {"key": "clwtg", "minute": now - 90, "polls": 60, "err": 0, "r429": 0}]
    (ann / "polls.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (ann / "tgweb.jsonl").write_text(json.dumps({"type": "hb", "t_ms": (now - 20) * 1000, "state": tg_state}) + "\n")


def listing(root, now: float, *, trades=(), halt=False):
    root.mkdir(parents=True, exist_ok=True)
    ev = [{"ts": now - 3600, "kind": "account"}, {"ts": now - 3600, "kind": "day_start", "equity": 47.0}]
    if halt:
        ev.append({"ts": now - 60, "kind": "halt", "reason": "error while entering: boom"})
    tr = []
    for i, (inst, pnl) in enumerate(trades):
        ev.append({"ts": now - 600 + i, "kind": "enter", "inst": inst})
        tr += [{"ts": now - 600 + i, "type": "open", "tid": f"t{i}", "inst": inst},
               {"ts": now - 300 + i, "type": "close", "tid": f"t{i}", "inst": inst, "pnl": pnl, "reason": "trail"}]
    (root / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev))
    (root / "trades.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tr))
    (root / "selftest.jsonl").write_text(json.dumps({"ts": now - 7200, "rc": 0, "steps": [
        {"step": "entry", "ok": True, "send_to_fill_ms": 17.4, "ack_ms": 38.1},
        {"step": "flat, no algo left", "ok": True, "close_ms": 246.4}]}) + "\n")


def model_kw(tmp_path, now, root, **kw):
    acct = {"equity": 47.5, "positions": [{"inst": "BTC-USDT-SWAP", "pos": -0.06, "upl": -0.2},
                                          {"inst": "ETH-USDT-SWAP", "pos": -0.18, "upl": -0.3}], "orders": 0}
    return dict(now=now, perp_root=root, listing_root=tmp_path / "listing", ann=tmp_path / "ann", digest=[],
                unresolved=[], account=lambda: acct, probe=ALL_UP) | kw


def test_report_puts_real_money_first_in_black_and_gold(tmp_path):
    root, now = perp_ledger(tmp_path)
    feeds(tmp_path / "ann", now)
    listing(tmp_path / "listing", now, trades=[("MOVE-USDT-SWAP", 1.25), ("ABC-USDT-SWAP", -0.4)])
    title, text, html = R.build(**model_kw(tmp_path, now, root))
    assert title.startswith("【刷钱机日报】") and "权益 47.50U" in title
    assert "#101014" in html and "#D4AF37" in html and "<svg" not in html and "<script" not in html
    # order: the account, the two real-money cards, then the experiments, system and alerts
    order = [html.index(x) for x in (">账户总权益</td>", ">真金白银</td>", "永续趋势 2×</td>", "Upbit 上币跟随</td>",
                                      ">沙盘推演</td>", ">系统</td>", ">告警</td>")]
    assert order == sorted(order)
    assert "永续空单浮亏 0.50U" in text and "上币跟随 24 小时内出手 2 次、已实现 +0.85U" in text
    assert "浮动盈亏 \u22120.50 U" in text and "空 BTC" in text and "今日调仓：" in text
    assert "累计成交 2 笔" in text and "胜率：1 / 2" in text and "成交 17ms · 清场 246ms" in text
    assert "网页推送 正常 · 频道轮询 正常 · Upbit 轮询 正常" in text and "系统一切正常" in text
    assert "一切正常，没有新告警" in html


def test_report_survives_missing_parts_and_shows_trouble(tmp_path):
    now = T0 / 1000 + 3600

    def boom():
        raise RuntimeError("no network")
    down = ALL_UP | {"state": lambda u: "failed" if u == "mm-mslab-tgweb" else "active"}
    kw = model_kw(tmp_path, now, tmp_path / "no-perp", account=boom, probe=down,
                  digest=["12-19 09:12 告警：上币跟随出错（enter）：x"], unresolved=["网页版 Telegram 已退出登录"])
    title, text, html = R.build(**kw)
    assert title == f"【刷钱机日报】{R._bj(now, '%-m月%-d日')}"
    assert "账户读取失败：RuntimeError: no network" in text
    assert "永续趋势 2×（未安装）" in text and "Upbit 上币跟随（未安装）" in text
    assert "不正常：网页推送" in text and "有 2 件事要处理" in text
    assert "12-19 17:12 告警" in text                       # UTC stamps shown in Beijing time
    assert "仍未解决" in html and "网页版 Telegram 已退出登录" in html


def test_bars_keep_a_quiet_day_quiet():
    flat = R._bars([100.0, 100.1, 99.9, 100.05, 100.0])
    heights = [int(x.split("px")[0]) for x in flat.split('<div style="height:')[1:]]
    assert max(heights) - min(heights) < 15                 # 0.2 % of range drawn on a 3 % scale
    assert R._bars([1.0, 2.0]) == ""


def test_signed_numbers_use_a_true_minus_and_no_sign_on_zero():
    assert (R._signed(-0.511), R._signed(0.004), R._signed(1.2)) == ("\u22120.51", "0.00", "+1.20")
    assert R._move(-0.56, -0.0118) == "▼ 0.56 U（1.18%）" and R._move(0.001, 0.0) == "持平"


def test_listing_watch_reads_the_ledger_and_the_feeds(tmp_path):
    now = T0 / 1000
    feeds(tmp_path / "ann", now)
    listing(tmp_path / "listing", now, trades=[("MOVE-USDT-SWAP", 1.25)])
    s = LW.snapshot(tmp_path / "listing", tmp_path / "ann", now=now)
    assert (s["events_24h"], s["trades_total"], s["wins"], round(s["pnl_total"], 2)) == (1, 1, 1, 1.25)
    assert s["halted"] is None and s["open"] == [] and s["selftest"]["ok"] and s["selftest"]["fill_ms"] == 17.4
    assert set(s["feeds"]) == {"up_trade", "clwtg", "clwweb"}
    assert LW.problems(tmp_path / "listing", tmp_path / "ann", now=now, since=now - 600) == []


def test_listing_watch_problems(tmp_path):
    now = T0 / 1000
    feeds(tmp_path / "ann", now, tg_state="logged_out", up_age=400)
    listing(tmp_path / "listing", now, halt=True)
    with open(tmp_path / "listing" / "events.jsonl", "a") as f:
        f.write(json.dumps({"ts": now - 30, "kind": "error", "where": "enter", "error": "51000"}) + "\n")
        f.write(json.dumps({"ts": now - 20, "kind": "backstop_failed", "inst": "MOVE-USDT-SWAP", "error": "x"}) + "\n")
    (tmp_path / "listing" / "STOP").write_text("")
    got = {k: lvl for k, lvl, _ in LW.problems(tmp_path / "listing", tmp_path / "ann", now=now, since=now - 600)}
    assert got["listing:halt"] == "crit" and got["listing:stop"] == "warn"
    assert got["listing:feed:up_trade"] == "crit" and got["listing:feed:clwweb:login"] == "warn"
    assert [k for k in got if k.startswith("event:")] == [
        f"event:listing:error:enter:{int(now - 30)}", f"event:listing:backstop:MOVE-USDT-SWAP:{int(now - 20)}"]
    assert LW.problems(tmp_path / "nothing", tmp_path / "ann", now=now, since=0) == []   # not installed: silent


def test_listing_watch_reports_watcher_restarts_and_odd_answers(tmp_path):
    now = T0 / 1000
    feeds(tmp_path / "ann", now)
    listing(tmp_path / "listing", now)
    p = tmp_path / "ann" / "anomalies.jsonl"
    old = [{"t": now - 2 * 86400, "key": "start"}] * 5
    rows = old + [{"t": now - 60 * i, "key": "start"} for i in (30, 20)] + [{"t": now - 50, "key": "up_trade", "error": "TypeError: x"}] * 4
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    get = lambda: {k: m for k, _, m in LW.problems(tmp_path / "listing", tmp_path / "ann", now=now, since=now - 600)}
    assert get() == {}                                      # two starts and four odd answers in 24 h: nothing to say
    with open(p, "a") as f:
        f.write(json.dumps({"t": now - 40, "key": "start"}) + "\n" + json.dumps({"t": now - 30, "key": "clw", "error": "KeyError: y"}) + "\n")
    got = get()
    assert "启动了 3 次" in got["listing:watcher:restarts"] and "5 次异常内容" in got["listing:watcher:odd"] and "KeyError: y" in got["listing:watcher:odd"]


def test_live_checks_watch_the_live_units_only(tmp_path):
    now = T0 / 1000
    feeds(tmp_path / "ann", now)
    listing(tmp_path / "listing", now)
    kw = dict(now_ms=now * 1000, since_ms=(now - 600) * 1000, listing_root=tmp_path / "listing", ann=tmp_path / "ann")
    assert monitor.live_checks(probe=ALL_UP, **kw) == []
    probe = ALL_UP | {"state": lambda u: "inactive" if u in ("money-machine-listing", "mm-mslab-depth",
                                                             "money-machine-paper") else "active",
                      "timer_enabled": lambda u: False, "disk_free": lambda p: 2**30}
    got = {a.key: a.level for a in monitor.live_checks(probe=probe, **kw)}
    assert got == {"svc:money-machine-listing": "crit", "svc:mm-mslab-depth": "warn", "timer:perp": "crit",
                   "disk": "warn"}                       # the retired paper service is not watched any more


def test_run_once_with_live_checks_drops_retired_alerts_and_sends_the_html_report(tmp_path):
    state = tmp_path / "m.json"
    state.write_text(json.dumps({"open": {"dd:P2_placebo_smoothed": 1.0, "svc:mm-mslab": 2.0},
                                 "msgs": {"svc:mm-mslab": "服务 mm-mslab 状态是 failed"},
                                 "digest": ["12-19 04:01 提醒：组合模拟账户 账户里有不是本程序开的合约仓位"],
                                 "last_run": T0 - 60_000}))
    sent = []

    def checks(**kw):
        return [monitor.Alert("svc:mm-mslab", "warn", "服务 mm-mslab 状态是 failed")]

    def report(*, digest, unresolved, now_ms):
        return "【刷钱机日报】", f"{digest}|{unresolved}", "<b>html</b>"
    now = T0 + 41 * 60_000
    r = monitor.run_once(None, state, now_ms=now, probe=ALL_UP, checks=checks, report=report,
                         sender=lambda t, x, html=None: sent.append((t, x, html)) or ["email"])
    assert r == {"alerts": 1, "sent": 0, "recovered": 0}    # the placebo alert vanished without a "recovered" line
    assert sent == [("【刷钱机日报】", "[]|['服务 mm-mslab 状态是 failed']", "<b>html</b>")]
    st = json.loads(state.read_text())
    assert st["checks"] == "live" and set(st["open"]) == {"svc:mm-mslab"} and st["summary_day"]


def test_send_delivers_html_to_email_and_pushplus(monkeypatch):
    import httpx

    posts, mails = [], []

    def fake_post(url, timeout=10, **kw):
        posts.append(kw["json"])
        return httpx.Response(200, json={"code": 200}, request=httpx.Request("POST", url))

    monkeypatch.setattr(monitor.httpx, "post", fake_post)
    monkeypatch.setattr(monitor, "_email", lambda title, text, html=None: mails.append((title, text, html)))
    for k in ("MM_ALERT_FEISHU_WEBHOOK", "MM_ALERT_WEBHOOK"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("MM_ALERT_PUSHPLUS_TOKEN", "t")
    monkeypatch.setenv("MM_ALERT_SMTP_USER", "me@example.com")
    monkeypatch.setenv("MM_ALERT_SMTP_PASSWORD", "x")
    frag = '<!--pre--><div style="display:none">lede</div><!--/pre--><table>report</table>'
    assert monitor.send("【刷钱机日报】", "plain", html=frag) == ["pushplus", "email"]
    assert posts[0]["template"] == "html" and posts[0]["content"] == "<table>report</table>"
    assert mails == [("【刷钱机日报】", "plain", frag)]
    posts.clear()
    monitor.send("【刷钱机告警】", "- 出事了")                 # alerts get the same frame
    assert posts[0]["template"] == "html" and "#101014" in posts[0]["content"] and "出事了" in posts[0]["content"]


def test_listing_card_names_the_sources_the_follower_runs_with(tmp_path):
    """The follower logs its entry kinds at start ("sources"); the card shows them and the last notice's exchange."""
    from moneymachine import dailyreport as R
    now = T0 / 1000
    feeds(tmp_path / "ann", now)
    listing(tmp_path / "listing", now)
    s = LW.snapshot(tmp_path / "listing", tmp_path / "ann", now=now)
    assert s["sources"] == ["Upbit"] and R._listing_card(s, now)["title"] == "Upbit 上币跟随"
    with open(tmp_path / "listing" / "events.jsonl", "a") as f:
        f.write(json.dumps({"ts": now - 60, "kind": "sources", "entry_kinds": [
            "up_list_krw", "up_list_tg", "bt_list_tg", "bn_list_spot_tg", "bn_list_perp_tg"]}) + "\n")
    with open(tmp_path / "ann" / "seen.jsonl", "a") as f:
        f.write(json.dumps({"key": "clwweb", "id": "clwweb-9", "kind": "bt_list_tg", "coins": ["GEN"],
                            "seen_ms": (now - 120) * 1000, "first_of_keys": True}) + "\n")
    s = LW.snapshot(tmp_path / "listing", tmp_path / "ann", now=now)
    card = R._listing_card(s, now)
    assert s["sources"] == ["Upbit", "Bithumb", "币安现货", "币安永续"]
    assert card["title"] == "上币跟随" and card["sub"].startswith("Upbit · Bithumb · 币安现货 · 币安永续")
    assert dict(card["lines"])["最近公告"].startswith("Bithumb GEN")


def test_cryptolisting_relay_is_watched_while_its_key_is_valid(tmp_path):
    """The relay's minute lines: connected -> the report shows it with the days left, no alert; down > 5 min -> a
    warning and a red mark; expired -> one warning that the follower is back on the channel, and no mark."""
    now = T0 / 1000
    listing(tmp_path / "listing", now)

    def with_clw(**kw):
        feeds(tmp_path / "ann", now)
        with open(tmp_path / "ann" / "polls.jsonl", "a") as f:
            f.write(json.dumps({"key": "clw", "minute": now - 70, "polls": 2, "err": 0, "r429": 0, **kw}) + "\n")
        got = {k: lvl for k, lvl, _ in LW.problems(tmp_path / "listing", tmp_path / "ann", now=now, since=now - 600)}
        marks = R._feed_marks(LW.snapshot(tmp_path / "listing", tmp_path / "ann", now=now)["feeds"])
        return got, [(n, t) for n, t, _ in marks if n == "接口推送"]

    got, marks = with_clw(state="connected", down_s=0, tier="FreeDelayed", expires_in_s=29.6 * 86400)
    assert "listing:feed:clw" not in got and marks == [("接口推送", "正常 · 剩 30 天")]
    got, marks = with_clw(state="retrying", down_s=420)
    assert got["listing:feed:clw"] == "warn" and marks == [("接口推送", "断开 7 分钟")]
    got, marks = with_clw(state="expired", down_s=4000)
    assert got["listing:feed:clw:expired"] == "warn" and "listing:feed:clw" not in got and marks == []


def test_a_rate_limited_backup_source_is_reported_only_after_an_hour(tmp_path):
    """Upbit's notice list answering 429 for ~30 min (seen 2026-12-19/20) is no message; an hour with no answered
    request is one warning that says the faster sources carry on. A dead watcher (no lines) stays critical."""
    now = T0 / 1000
    listing(tmp_path / "listing", now)

    def run(minutes_429):
        feeds(tmp_path / "ann", now)
        rows = []
        for i in range(90, 0, -1):                     # 90 minute lines of up_trade, the last minutes_429 of them 429 only
            blocked = i <= minutes_429
            rows.append({"key": "up_trade", "minute": now - 60 * i - 60, "polls": 1 if blocked else 7, "err": 0,
                         "r429": 1 if blocked else 0})
        with open(tmp_path / "ann" / "polls.jsonl", "a") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
        return {k: (lvl, text) for k, lvl, text in LW.problems(tmp_path / "listing", tmp_path / "ann", now=now,
                                                                since=now - 600)}

    assert "listing:429:up_trade" not in run(30)
    got = run(75)
    assert got["listing:429:up_trade"][0] == "warn" and "这条只是备份" in got["listing:429:up_trade"][1]
    assert "listing:feed:up_trade" not in got


def test_pushplus_gets_a_message_it_accepts(monkeypatch):
    """PushPlus refuses long messages (999 "发送内容过大，不能超过2万字": it took the 19,465-character daily report of
    2026-12-21 and refused 19,590). Over PUSHPLUS_MAX the push drops the optional equity bars, then falls back to the
    text in the compact frame; a 999 anyway gets the plain text once more. E-mail always gets the whole report."""
    import httpx

    posts, mails, answers = [], [], []

    def fake_post(url, timeout=10, **kw):
        posts.append(kw["json"])
        return httpx.Response(200, json=answers.pop(0) if answers else {"code": 200}, request=httpx.Request("POST", url))

    monkeypatch.setattr(monitor.httpx, "post", fake_post)
    monkeypatch.setattr(monitor, "_email", lambda title, text, html=None: mails.append(html))
    for k in ("MM_ALERT_FEISHU_WEBHOOK", "MM_ALERT_WEBHOOK"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("MM_ALERT_PUSHPLUS_TOKEN", "t")
    monkeypatch.setenv("MM_ALERT_SMTP_USER", "me@example.com")
    monkeypatch.setenv("MM_ALERT_SMTP_PASSWORD", "x")
    monkeypatch.setattr(monitor, "PUSHPLUS_MAX", 1500)
    bars = "<!--opt-->" + "b" * 600 + "<!--/opt-->"
    frag = "<!--pre-->lede<!--/pre--><table>" + "r" * 1000 + bars + "</table>"
    assert monitor.send("【刷钱机日报】", "plain", html=frag) == ["pushplus", "email"]
    assert posts[-1]["content"] == "<table>" + "r" * 1000 + "</table>" and mails[-1] == frag
    posts.clear()
    monitor.send("【刷钱机日报】", "plain", html="<table>" + "r" * 1600 + bars + "</table>")
    assert posts[-1]["template"] == "html" and "plain" in posts[-1]["content"] and "rrrr" not in posts[-1]["content"]
    posts.clear()
    posts.clear()
    alt = "<table>r<!--opt-->EMAIL BARS<!--/opt--><!--push:PUSH BARS:push--></table>"
    monitor.send("【刷钱机日报】", "plain", html=alt)                       # the push form of an optional part
    assert posts[-1]["content"] == "<table>r<!--opt-->PUSH BARS<!--/opt--></table>" and mails[-1] == alt
    posts.clear()
    answers.append({"code": 999, "msg": "服务端验证错误", "data": "发送内容过大，不能超过2万字"})
    assert monitor.send("【刷钱机日报】", "plain", html=frag) == ["pushplus", "email"]
    assert [p["template"] for p in posts] == ["html", "txt"] and posts[-1]["content"] == "plain"


def test_old_notices_and_skip_reasons_read_plainly(tmp_path):
    """An old Upbit notice the list showed again (2026-12-20 19:02 UTC, stated 24 days earlier) is not the latest
    notice, and the follower's English skip reasons show in a few Chinese words."""
    assert R._skip_zh("seen 2044922.72 s after Upbit's stated time (limit 3 s: later entries lost money in the "
                      "history)") == "旧公告重新出现（晚了 24 天）"
    assert R._skip_zh("seen 1.73 s after the relay detected it (limit 1.5 s: later entries lost money in the "
                      "history)") == "比推送晚 1.7 秒（上限 1.5 秒）"
    assert R._skip_zh("no tradable perp") == "欧易没有能做的永续" and R._skip_zh(None) == ""
    now = T0 / 1000
    ann = tmp_path / "ann"
    feeds(ann, now)
    with open(ann / "seen.jsonl", "a") as f:
        f.write(json.dumps({"key": "clw", "kind": "up_list_tg", "coins": ["NEWC"], "seen_ms": (now - 7200) * 1000}) + "\n")
        f.write(json.dumps({"key": "up_trade", "kind": "up_list_krw", "coins": ["HAEDAL"], "seen_ms": (now - 3600) * 1000,
                            "seen_minus_stated_ms": 2044922719}) + "\n")
    assert LW.feeds(ann, now=now)["last_listing"]["coins"] == ["NEWC"]


def test_pushplus_gets_compact_bars_and_email_the_table_bars(tmp_path):
    """The hourly equity bars cost ~5,100 characters as e-mail table cells; PushPlus (a web page, 20,000 characters a
    message) gets flex boxes instead, carried in an HTML comment that e-mail never shows."""
    import sqlite3
    root, now = perp_ledger(tmp_path)
    with sqlite3.connect(root / "ledger.sqlite") as db:     # six hourly equity rows: enough for the bars
        db.executemany("INSERT INTO equity (ts, equity, nav, usdt, detail) VALUES (?, ?, 1.0, ?, '{}')",
                       [(now - 3600 * h, 47.0 + 0.1 * h, 47.0) for h in range(6, 0, -1)])
    feeds(tmp_path / "ann", now)
    listing(tmp_path / "listing", now)
    title, text, html = R.build(**model_kw(tmp_path, now, root))
    assert 'valign="bottom"' in html
    alt = html.split("<!--push:")[1].split(":push-->")[0]
    assert "--" not in alt and "display:flex;align-items:flex-end" in alt and "小时权益" in alt
    push = monitor._push_html(title, text, html)
    assert "display:flex;align-items:flex-end" in push and 'valign="bottom"' not in push and "<!--push:" not in push
    assert len(push) < len(html) - 1500
