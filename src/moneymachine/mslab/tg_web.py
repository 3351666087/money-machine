"""Telegram push for a public channel through the official web client (Telegram Web K) in headless Chromium.

  python -m moneymachine.mslab.tg_web login --profile DIR [--port 8765]
  python -m moneymachine.mslab.tg_web join  --profile DIR --channel CLWfeed
  python -m moneymachine.mslab.tg_web run   --profile DIR --channel CLWfeed --out FILE

Why: my.telegram.org will not create an api_id for the user, so MTProto libraries (Telethon etc.) are out. The official
web client receives Telegram's updates for the channels the account has joined, about as fast as any client.

login  opens web.telegram.org/k with a persistent browser profile and serves the live login QR code on
       http://127.0.0.1:PORT (reach it through an SSH tunnel). The user scans it in the Telegram app on their phone
       (Settings > Devices > Link Desktop Device). If the account has a cloud password, the page shows a field for it:
       the user types it there and the browser gets it; it is never logged or written anywhere.
join   opens the channel and presses its Join button (push needs a joined channel).
run    keeps the channel open and writes one JSON line per new post to FILE:
         {"type": "post", "recv_ms", "mid", "date", "text"}   recv_ms = when the browser rendered it (server clock)
       plus {"type": "hb", ...} every 30 s. Posts dated more than 120 s before the page loaded are history and skipped.
       The page is reloaded every few hours; the unit restarts the process if it dies.
The ann_watch process tails FILE as feed "clwweb" (see ann_watch.tail_tgweb).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

log = logging.getLogger("tg_web")
URL = "https://web.telegram.org/k/"
ARGS = ["--disable-gpu", "--disable-dev-shm-usage", "--disable-extensions", "--no-first-run",
        "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
        "--disable-backgrounding-occluded-windows"]

QR_SEL = '[class*="_qrContainer_"], .qr-container'
STATE_JS = """() => {
  // Web K (2026) uses hashed CSS-module classes on the auth pages; body has .has-auth-pages while logged out
  const vis = el => !!el && el.getClientRects().length > 0 && getComputedStyle(el).visibility !== 'hidden';
  if (document.body.classList.contains('has-auth-pages')) {
    if (vis(document.querySelector('[class*="_qrContainer_"], [class*="_qrCanvas_"], .qr-container'))) return 'qr';
    if ([...document.querySelectorAll('input[type=password]')].some(vis)) return 'password';
    return 'sign';
  }
  const main = [...document.querySelectorAll('.page-chats, .chatlist-container, ul.chatlist')].some(vis);
  return main ? 'logged_in' : 'loading';
}"""

OBSERVER_JS = """(() => {
  if (window.__mmObs) return;
  window.__mmObs = true;
  const sent = new Set();
  const textOf = b => {
    const m = b.querySelector('.translatable-message') || b.querySelector('.message');
    if (!m) return '';
    const c = m.cloneNode(true);
    c.querySelectorAll('.time, .time-inner, .reactions, .bubble-beside-button').forEach(x => x.remove());
    return (c.innerText || '').trim();
  };
  let pending = false;
  const scan = () => {
    pending = false;
    if (typeof window.__mmPost !== 'function') return;
    for (const b of document.querySelectorAll('.bubble[data-mid]')) {
      if (b.classList.contains('is-sending') || b.classList.contains('service')) continue;
      const mid = b.getAttribute('data-mid');
      if (!mid || sent.has(mid)) continue;
      sent.add(mid);
      window.__mmPost(mid, b.getAttribute('data-timestamp') || '', textOf(b));
    }
  };
  const kick = () => { if (!pending) { pending = true; queueMicrotask(scan); } };
  const start = () => { new MutationObserver(kick).observe(document.documentElement, {childList: true, subtree: true}); kick(); };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start); else start();
  setInterval(kick, 1000);
})();"""

JOIN_JS = """() => {
  const vis = el => !!el && el.getClientRects().length > 0;
  const bs = [...document.querySelectorAll('.chat-input button, .chat-input .btn-primary, button')].filter(vis);
  const b = bs.find(x => /^\\s*(join|subscribe|加入|订阅)/i.test(x.innerText || ''));
  if (!b) return 'no join button';
  b.click();
  return 'clicked: ' + (b.innerText || '').trim();
}"""


async def browser(p, profile: str):
    os.makedirs(profile, exist_ok=True)
    ctx = await p.chromium.launch_persistent_context(profile, headless=True, args=ARGS,
                                                     viewport={"width": 1000, "height": 1300}, locale="en-US")
    page = ctx.pages[0] if ctx.pages else await ctx.new_page()
    return ctx, page


# ── login ────────────────────────────────────────────────────────────────────
class Shared:
    def __init__(self):
        self.lock = threading.Lock()
        self.state, self.png, self.png_ts, self.password = "loading", b"", 0.0, None


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Telegram 登录</title>
<style>body{font-family:system-ui;margin:24px;text-align:center}img{width:340px;border:1px solid #ccc}
input{font-size:18px;padding:6px}</style></head><body><h3 id="h">…</h3><div id="b"></div>
<script>
let last = '';
async function tick() {
  const s = await (await fetch('/state', {cache: 'no-store'})).json();
  const h = document.getElementById('h'), b = document.getElementById('b');
  if (s.state === 'qr') {
    h.textContent = '用手机 Telegram 扫码：设置 → 设备 → 连接桌面设备（二维码每 30 秒左右会自动换一次）';
    if (last !== 'qr') b.innerHTML = '<img id="q">';
    document.getElementById('q').src = '/qr.png?t=' + s.png_ts;
  } else if (s.state === 'password') {
    h.textContent = '这个账号设置了两步验证：在下面输入 Telegram 的云密码（只会填进服务器上的网页版，不记录）';
    if (last !== 'password') b.innerHTML = '<form method="post" action="/password"><input type="password" name="p" autocomplete="off" autofocus> <button>提交</button></form>';
  } else if (s.state === 'logged_in') {
    h.textContent = '已登录，可以关掉这个页面了'; b.innerHTML = '';
  } else { h.textContent = '加载中…'; }
  last = s.state;
}
setInterval(tick, 1000); tick();
</script></body></html>"""


def serve(shared: Shared, port: int) -> ThreadingHTTPServer:
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):            # no request logs: the password POST must leave no trace
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            with shared.lock:
                state, png, ts = shared.state, shared.png, shared.png_ts
            if self.path.startswith("/qr.png"):
                self._send(200, png, "image/png")
            elif self.path.startswith("/state"):
                self._send(200, json.dumps({"state": state, "png_ts": ts}).encode(), "application/json")
            else:
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")

        def do_POST(self):
            if not self.path.startswith("/password"):
                return self._send(404, b"", "text/plain")
            n = int(self.headers.get("Content-Length") or 0)
            from urllib.parse import parse_qs
            val = parse_qs(self.rfile.read(n).decode("utf-8", "replace")).get("p", [""])[0]
            with shared.lock:
                shared.password = val
            del val
            self.send_response(303)
            self.send_header("Location", "/")
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


async def login(profile: str, port: int, timeout_s: float) -> int:
    from playwright.async_api import async_playwright
    shared = Shared()
    srv = serve(shared, port)
    log.info("login page on http://127.0.0.1:%d (tunnel it), profile %s", port, profile)
    async with async_playwright() as p:
        ctx, page = await browser(p, profile)
        await page.goto(URL, wait_until="domcontentloaded", timeout=60000)
        end, state = time.time() + timeout_s, "loading"
        try:
            while time.time() < end:
                state = await page.evaluate(STATE_JS)
                png = b""
                if state == "qr":
                    el = await page.query_selector(QR_SEL)
                    png = await (el.screenshot() if el else page.screenshot())
                with shared.lock:
                    shared.state = state
                    if png:
                        shared.png, shared.png_ts = png, time.time()
                    pw, shared.password = shared.password, None
                if state == "password" and pw:
                    box = page.locator("input[type=password]:visible").first
                    await box.fill(pw)
                    await box.press("Enter")
                    del pw
                    await page.wait_for_timeout(3000)
                if state == "logged_in":
                    log.info("logged in; the session is kept in %s", profile)
                    await page.wait_for_timeout(5000)          # let the client store its keys
                    break
                await page.wait_for_timeout(700)
        finally:
            await ctx.close()
            srv.shutdown()
    return 0 if state == "logged_in" else 1


# ── join ─────────────────────────────────────────────────────────────────────
async def join(profile: str, channel: str) -> int:
    from playwright.async_api import async_playwright
    async with async_playwright() as p:
        ctx, page = await browser(p, profile)
        await page.goto(f"{URL}#@{channel}", wait_until="domcontentloaded", timeout=60000)
        await page.wait_for_timeout(8000)
        if await page.evaluate(STATE_JS) != "logged_in":
            log.error("not logged in: run login first")
            await ctx.close()
            return 1
        res = await page.evaluate(JOIN_JS)
        log.info("join: %s", res)
        await page.wait_for_timeout(4000)
        res2 = await page.evaluate(JOIN_JS)
        log.info("after: %s", "joined (no join button left)" if res2 == "no join button" else res2)
        await ctx.close()
    return 0


# ── run ──────────────────────────────────────────────────────────────────────
def channel_post(mid) -> int | None:
    """Web K numbers a channel's messages 2**32 + the post id (t.me/CHANNEL/<post id>); checked on @CLWfeed 2026-12-19:
    data-mid 4294967528 is post 232."""
    try:
        m = int(mid)
    except (TypeError, ValueError):
        return None
    return m - 2**32 if m >= 2**32 else m


async def run(profile: str, channel: str, out: str, reload_h: float) -> int:
    from playwright.async_api import async_playwright
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    f = open(out, "a", buffering=1, encoding="utf-8")
    st = {"loaded_ms": time.time() * 1000, "posts": 0, "history": 0, "last_mid": None, "samples": 0}

    def emit(rec: dict) -> None:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def on_post(mid: str, date: str, text: str) -> None:
        now = time.time() * 1000
        post = channel_post(mid)
        try:
            date_ms = float(date) * 1000 if date else None
        except ValueError:
            date_ms = None
        old = date_ms is not None and date_ms < st["loaded_ms"] - 120_000
        st["history" if old else "posts"] += 1
        if old and st["samples"] < 30:             # history, written once per process as "sample" (the watcher skips
            st["samples"] += 1                     # them): lets the text and the message id be checked against t.me
            emit({"type": "sample", "recv_ms": round(now, 1), "mid": mid, "post": post, "date": date_ms, "text": text[:4000]})
        if not old:
            st["last_mid"] = mid
            emit({"type": "post", "recv_ms": round(now, 1), "mid": mid, "post": post, "date": date_ms, "text": text[:4000]})

    async with async_playwright() as p:
        ctx, page = await browser(p, profile)
        await ctx.expose_function("__mmPost", on_post)
        await ctx.add_init_script(OBSERVER_JS)
        next_reload = time.time() + reload_h * 3600
        st["loaded_ms"] = time.time() * 1000
        await page.goto(f"{URL}#@{channel}", wait_until="domcontentloaded", timeout=60000)
        emit({"type": "start", "t_ms": round(time.time() * 1000, 1), "channel": channel})
        bad = 0
        while True:
            await page.wait_for_timeout(30_000)
            try:
                state = await page.evaluate(STATE_JS)
                info = await page.evaluate("""() => ({hash: location.hash, bubbles: document.querySelectorAll('.bubble[data-mid]').length,
                    join: [...document.querySelectorAll('button')].some(b => b.getClientRects().length && /^\\s*(join|subscribe)/i.test(b.innerText || ''))})""")
                await page.evaluate("""() => { const s = document.querySelector('.bubbles .scrollable, .bubbles-inner')?.closest('.scrollable');
                    if (s) s.scrollTop = s.scrollHeight; }""")
            except Exception as e:                       # page crashed or navigating: let the unit restart us
                log.warning("page check failed: %s", e)
                bad += 1
                if bad >= 3:
                    return 1
                continue
            bad = 0
            emit({"type": "hb", "t_ms": round(time.time() * 1000, 1), "state": state, **info, "posts": st["posts"],
                  "history": st["history"], "last_mid": st["last_mid"]})
            if state != "logged_in":
                log.error("logged out (state %s): run login again", state)
                return 2
            if info.get("hash", "").lstrip("#") != f"@{channel}" and channel not in info.get("hash", ""):
                await page.goto(f"{URL}#@{channel}", wait_until="domcontentloaded", timeout=60000)
            if time.time() > next_reload:
                st["loaded_ms"] = time.time() * 1000
                await page.reload(wait_until="domcontentloaded", timeout=60000)
                next_reload = time.time() + reload_h * 3600


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("login"); a1.add_argument("--profile", required=True); a1.add_argument("--port", type=int, default=8765)
    a1.add_argument("--timeout-s", type=float, default=900)
    a2 = sub.add_parser("join"); a2.add_argument("--profile", required=True); a2.add_argument("--channel", required=True)
    a3 = sub.add_parser("run"); a3.add_argument("--profile", required=True); a3.add_argument("--channel", required=True)
    a3.add_argument("--out", required=True); a3.add_argument("--reload-h", type=float, default=4.0)
    a = ap.parse_args()
    if a.cmd == "login":
        raise SystemExit(asyncio.run(login(a.profile, a.port, a.timeout_s)))
    if a.cmd == "join":
        raise SystemExit(asyncio.run(join(a.profile, a.channel)))
    raise SystemExit(asyncio.run(run(a.profile, a.channel, a.out, a.reload_h)))


if __name__ == "__main__":
    main()
