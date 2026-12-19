"""The listing follower's service (asyncio): Upbit listing signals in, isolated OKX perp longs out.

1. Start. Load the tradable perps (rules.build_universe) and the ledger. Live / demo: check the key and the account
   (logs ctIsoMode, changes nothing), read the balance, reconcile the exchange with the ledger (ours are adopted and get
   a new exchange-side backstop if they have none, with an alert; anything else on a perp is left alone and that perp
   blocked; ledger positions that are gone are closed in the ledger from OKX's fills), then check isolated leverage.
2. Data. OKX public WebSocket: tickers and trades of every tradable perp (sizing price, trailing high, paper fills).
   If a held perp's prices stop for STALE_PRICE_S, its last price comes from REST once a second.
3. Signals. ann_watch's seen.jsonl is read every 10 ms. The first report of an Upbit listing (up_list_krw, or the
   Telegram channel's up_list_tg whose market is not known yet) naming tradable perps is an entry unless a gate says
   no: STOP file, halted, read more than max_signal_age_s after the watcher saw it, seen more than max_relay_delay_s
   after the relay's detection or max_stated_delay_s after Upbit's stated second (late entries lost money in the
   history), the coin set or a perp traded in the last 24 h, the day's event cap, the daily stop.
4. Entry. rules.size_event on E and availEq from the cached balance (≤ balance_max_age_s old, else read now, minus the
   margin of fills since that read); isolated leverage set first if not yet verified; one optimal_limit_ioc buy per perp,
   all perps at once; a fill below half is topped up once within retry_window_s of 'seen'. Then the backstop: a
   reduce-only move_order_stop on OKX at trail + 2 points (rules.backstop_ratio), so a crash or a lost connection still
   leaves an exit.
5. Exit, whichever comes first: a trade `trail` below the highest trade since the fill; max_hold_s after the fill; the
   polling record says BTC/USDT markets only (up_list_other) or the notice body gives the coin no KRW market; FLATTEN.
   close-position, cancel the backstop, check flat; while not flat: backstop again, retry with back-off, alert.
   A position that disappears without our exit (backstop, liquidation, by hand) is closed in the ledger from fills.
Paper mode runs the same flow with fills from the public trades (the first trade on our side at or after the order
time, else the quote after 1.5 s) and never calls the private API.
"""
from __future__ import annotations

import asyncio
import collections
import json
import logging
import socket
import time
from dataclasses import dataclass, field
from decimal import ROUND_DOWN, Decimal
from pathlib import Path

import websockets

from moneymachine.listing import config as C
from moneymachine.listing.config import ListingConfig
from moneymachine.listing.exchange import Fill
from moneymachine.listing.ledger import Ledger, View
from moneymachine.listing.rules import (LISTING_KINDS, OTHER_KINDS, PROTECTED, UPBIT_MEMORY_S, family, PROTECTED_INSTS, Record, Spec, Trail,
                                        backstop_ratio, build_universe, cl_id, day_of, daily_stopped, lever_for,
                                        parse_seen, size_event)
from moneymachine.realtrade.exchange import TradeError

log = logging.getLogger("listing")
WS_LIVE = "wss://ws.okx.com:443/ws/v5/public"
WS_DEMO = "wss://wspap.okx.com:8443/ws/v5/public"
TAIL_S = 0.01
CONFIRM_WINDOW_MS = 15 * 60_000
STALE_PRICE_S = 5.0
RETRY_EXIT_S = 30.0
REASON_CN = {"trail": "追踪止损", "max_hold": "到最长持有时间", "not_krw": "公告是BTC/USDT市场，不是韩元",
             "no_krw_market": "公告正文里这个币没有韩元市场", "flatten": "手动全部平仓", "gone": "仓位已不在（交易所止损/强平/手动）",
             "closed_while_away": "程序停机期间仓位已平"}


@dataclass
class Position:
    tid: str
    inst: str
    coin: str
    sz: Decimal
    entry_px: float
    fill_ms: float             # exchange time of the first entry fill
    lever: int
    margin: float
    event: str
    ct: Decimal
    trail: Trail
    opened: float              # local clock (s) when the position was recorded
    deadline: float            # local clock (s): exit at the latest
    entry_fee: float = 0.0     # negative = paid
    algo_ids: list = field(default_factory=list)
    exiting: bool = False
    retry_at: float = 0.0
    retry_reason: str = ""
    last_px_t: float = 0.0
    high_logged: float = 0.0


class Follower:
    def __init__(self, cfg: ListingConfig, *, mode: str = "paper", exch=None, public=None, clock=time.time,
                 sleep=asyncio.sleep, notify=None):
        if mode not in ("paper", "demo", "live"):
            raise ValueError(f"mode {mode}")
        if mode != "paper" and exch is None:
            raise ValueError("demo and live need the private client")
        cfg.validate()
        self.cfg, self.mode, self.x, self.pub = cfg, mode, exch, public
        self.trading = mode != "paper"
        self.clock, self.sleep = clock, sleep
        self.root = cfg.root if mode == "live" else cfg.root / mode
        self.stop_file, self.flatten_file = cfg.root / "STOP", cfg.root / "FLATTEN"
        self.L = Ledger(self.root, clock)
        self.view = View()
        self.universe: dict[str, Spec] = {}
        self.by_inst: dict[str, Spec] = {}
        self.quotes: dict[str, dict] = {}
        self.recent: dict[str, collections.deque] = {}
        self.pos: dict[str, Position] = {}
        self.blocked: set[str] = set()
        self.lever_ok: dict[str, int] = {}
        self.events: list[dict] = []
        self.upbit_listed: dict[str, float] = {}       # coin -> last Upbit listing record (s): not traded on others' notices
        self.bal: dict | None = None
        self.fills_after_bal: list[tuple[float, float]] = []
        self.halted: str | None = None
        self._notify = notify
        self._alerted: dict[str, float] = {}
        self._tasks: set[asyncio.Task] = set()
        self._paper_wait: list[tuple[str, str, float, asyncio.Future]] = []
        self._seen_keys: set[tuple[str, str]] = set()
        self._entry_lock = asyncio.Lock()
        self._n = 0
        self._ws = None
        self._stopped_days: set[int] = set()
        self._entering: set[str] = set()                  # perps with an entry in flight (the position poll skips them)

    # ── small helpers ───────────────────────────────────────────────────
    def now_ms(self) -> float:
        return self.clock() * 1000

    def _cl(self, tag: str) -> str:
        self._n += 1
        return cl_id(self.cfg.name, tag, int(self.now_ms()), self._n % 100)

    def spawn(self, coro, name: str) -> asyncio.Task:
        t = asyncio.get_running_loop().create_task(self._guard(coro, name))
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)
        return t

    async def _guard(self, coro, name: str):
        try:
            return await coro
        except asyncio.CancelledError:
            raise
        except Exception as e:      # noqa: BLE001 - logged, alerted; the service goes on
            log.exception("%s failed", name)
            self.L.event("error", where=name, error=f"{type(e).__name__}: {e}"[:300])
            self.alert(f"error:{name}", "上币跟随程序出错", f"{name}: {type(e).__name__}: {str(e)[:200]}")
            if name.startswith("enter"):
                self.halted = f"error while entering: {type(e).__name__}"
                self.L.event("halt", reason=self.halted)

    async def drain(self) -> None:
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    def alert(self, key: str, title: str, text: str, *, force: bool = False) -> None:
        self.L.event("alert", key=key, title=title, text=text)
        log.warning("ALERT %s: %s", title, text)
        if not self.cfg.notify or self._notify is None:
            return
        now = self.clock()
        if not force and now - self._alerted.get(key, -1e18) < 600:
            return
        self._alerted[key] = now
        tag = {"live": "【真钱】", "demo": "【模拟盘】", "paper": "【纸面】"}[self.mode]

        def send():
            try:
                self._notify(f"{tag}上币跟随：{title}", text)
            except Exception as e:      # noqa: BLE001 - a failed push must not break trading
                log.warning("notify failed: %s", type(e).__name__)
        try:
            asyncio.get_running_loop().run_in_executor(None, send)
        except RuntimeError:
            send()

    # ── start-up ────────────────────────────────────────────────────────
    async def start(self) -> None:
        await self.refresh_universe(initial=True)
        self.view = View.of(self.L)
        self._scan_upbit_listed()
        self.L.event("sources", entry_kinds=list(self.cfg.entry_kinds), relay_delays=dict(self.cfg.relay_delays),
                     max_relay_delay_s=self.cfg.max_relay_delay_s, max_stated_delay_s=self.cfg.max_stated_delay_s)
        now = self.clock()
        for e in self.L.rows("events.jsonl"):         # entries of the last 30 min, for later confirmations
            if e.get("kind") == "enter" and now - float(e["ts"]) < 1800:
                self.events.append({"id": e.get("event"), "coins": set(e.get("coinset") or []), "seen_ms": e.get("seen_ms") or 0,
                                    "kind": e.get("rec_kind"), "confirmed": None})
        if self.trading:
            acct = await self.x.check()
            self.L.event("account", **acct)
            log.info("account: acctLv %s, %s, ctIsoMode %s, mgnIsoMode %s, autoLoan %s%s", acct["acct_level"],
                     acct["pos_mode"], acct.get("ct_iso_mode"), acct.get("mgn_iso_mode"), acct.get("auto_loan"),
                     f", {acct['warnings']}" if acct.get("warnings") else "")
            await self.refresh_balance()
            await self.reconcile()
        self._day_tick()
        log.info("listing follower ready (%s): %d tradable perps, %d open, %d blocked", self.mode, len(self.universe),
                 len(self.pos), len(self.blocked))

    async def refresh_universe(self, initial: bool = False) -> list[str]:
        uni = build_universe(await self.pub.swap_instruments(), await self.pub.upbit_markets())
        if not uni:
            if initial:
                raise RuntimeError("no tradable perps: OKX instruments or Upbit markets came back empty")
            log.warning("universe refresh returned nothing; keeping the old one")
            return []
        added = sorted(s.inst for c, s in uni.items() if c not in self.universe)
        self.universe, self.by_inst = uni, {s.inst: s for s in uni.values()}
        self.L.event("universe", n=len(uni), added=added if not initial else None)
        return added

    async def refresh_balance(self) -> None:
        sent = self.clock()
        b = await self.x.balance()
        self.bal = {**b, "t": sent}
        self.fills_after_bal = [(t, m) for t, m in self.fills_after_bal if t > sent]
        self._day_tick(b["eq"])

    def _paper_balance(self) -> dict:
        eq = self.cfg.paper_equity + self.view.realized_total()
        return {"eq": eq, "avail_eq": eq - sum(p.margin for p in self.pos.values()), "t": self.clock()}

    async def equity_now(self) -> tuple[float, float, str]:
        if not self.trading:
            b = self._paper_balance()
            return b["eq"], b["avail_eq"], "paper"
        src = "cache"
        age = self.clock() - self.bal["t"] if self.bal else float("inf")
        if age > self.cfg.balance_max_age_s:
            await self.refresh_balance()
            src = f"read now (cache {age:.0f} s old)"
        used = sum(m for t, m in self.fills_after_bal if t > self.bal["t"])
        return self.bal["eq"], self.bal["avail_eq"] - used, src

    def _day_tick(self, equity: float | None = None) -> None:
        d = day_of(self.now_ms())
        if d in self.view.day_start:
            return
        if equity is None:
            equity = self._paper_balance()["eq"] if not self.trading else (self.bal or {}).get("eq")
        if equity:
            self.view.day_start[d] = float(equity)
            self.L.event("day_start", day=d, equity=float(equity))

    def _position_from_row(self, t: dict, sz: Decimal | None = None) -> Position:
        spec = self.by_inst.get(t["inst"])
        ct = Decimal(str(t.get("ct") or (spec.ct if spec else 1)))
        opened = float(t.get("opened") or t["ts"])
        p = Position(t["tid"], t["inst"], t.get("coin") or t["inst"].split("-")[0], Decimal(str(sz if sz is not None else t["sz"])),
                     float(t["entry_px"]), float(t.get("fill_ms") or opened * 1000), int(t.get("lever") or 1),
                     float(t.get("margin") or 0.0), t.get("event") or "", ct,
                     Trail(self.cfg.trail, float(t["entry_px"]), float(t.get("fill_ms") or 0), float(t.get("high") or 0)),
                     opened, opened + self.cfg.max_hold_s, float(t.get("entry_fee") or 0.0), list(t.get("algo_ids") or []))
        p.high_logged = p.trail.high
        return p

    async def reconcile(self) -> None:
        """The exchange against the ledger (start-up): adopt ours, block the rest, close gone ones in the ledger."""
        rows = await self.x.positions()
        algos = await self.x.backstops()
        mine = [a for a in algos if str(a.get("algo_cl_id") or "").startswith(self.cfg.name + "B")]
        now = self.clock()
        held = set()
        for r in rows:
            inst = r["inst"]
            held.add(inst)
            if inst in PROTECTED_INSTS:
                continue                                    # the trend program's
            t = self.view.open.get(inst)
            pend = self.view.pending.get(inst)
            isolated_long = r.get("mgn_mode") == "isolated" and r["pos"] > 0
            if t is None and pend is not None and isolated_long and now - float(pend["ts"]) < 3600:
                # our entry went out but its result was never recorded (crash between order and ledger): adopt it
                spec = self.by_inst.get(inst)
                t = self.L.trade("open", tid=f"{pend.get('event', 'x')}-{inst}", inst=inst, coin=inst.split("-")[0],
                                 sz=str(r["pos"]), entry_px=float(r["avg_px"]), fill_ms=r.get("c_time") or now * 1000,
                                 lever=int(float(r.get("lever") or 1)), margin=float(r.get("margin") or 0),
                                 event=pend.get("event"), ct=str(spec.ct if spec else 1), entry_fee=0.0,
                                 opened=float(pend["ts"]), adopted=True)
                t["algo_ids"] = []
            if t is not None and isolated_long:
                p = self._position_from_row(t, sz=r["pos"])
                live = [a["algo_id"] for a in mine if a["inst"] == inst]
                p.algo_ids = live
                self.pos[inst] = p
                self.L.event("reconcile", inst=inst, action="adopted", sz=str(p.sz), algo_ids=live)
                if not live:
                    ok = await self._place_backstop(p)
                    self.alert(f"rebackstop:{inst}", "重启后补挂交易所追踪止损",
                               f"{inst} {p.sz} 张：账本里有这个仓位，交易所上没有它的追踪止损，"
                               f"{'已重新挂上' if ok else '重新挂单失败'}（回撤 {backstop_ratio(self.cfg.trail):.0%}）", force=True)
                if now >= p.deadline:
                    self.spawn(self.exit(p, "max_hold"), f"exit {inst}")
            else:
                self.blocked.add(inst)
                self.L.event("reconcile", inst=inst, action="blocked", pos=str(r["pos"]), mgn_mode=r.get("mgn_mode"))
        for inst, t in list(self.view.open.items()):
            if inst not in held:
                await self._closed_without_us(self._position_from_row(t), "closed_while_away")
        for a in mine:                                       # our backstops left on perps we no longer hold
            if a["inst"] not in self.pos:
                try:
                    await self.x.cancel_backstops(a["inst"], [a["algo_id"]])
                    self.L.event("reconcile", inst=a["inst"], action="cancelled leftover backstop", algo_id=a["algo_id"])
                except (TradeError, PermissionError) as e:
                    self.L.event("reconcile", inst=a["inst"], action="leftover backstop not cancelled", error=str(e)[:200])

    async def verify_leverage(self, insts: list[str] | None = None, set_missing: bool = True) -> dict:
        """Isolated leverage of the tradable perps against min(iso_lever, max); sets it where it differs (no position)."""
        insts = sorted(insts if insts is not None else self.by_inst)
        out = {"checked": len(insts), "ok": 0, "set": [], "failed": [], "skipped": []}
        try:
            cur = await self.x.leverage(insts)
        except (TradeError, PermissionError) as e:
            self.L.event("leverage", error=str(e)[:200])
            return out
        for inst in insts:
            want = lever_for(self.by_inst[inst], self.cfg.iso_lever)
            if int(round(cur.get(inst, 0))) == want:
                self.lever_ok[inst] = want
                out["ok"] += 1
                continue
            if inst in self.pos or inst in self.blocked or not set_missing:
                out["skipped"].append(inst)
                continue
            try:
                await self.x.set_leverage(inst, want)
                self.lever_ok[inst] = want
                out["set"].append(f"{inst}:{want}x")
            except (TradeError, PermissionError) as e:
                out["failed"].append(f"{inst}: {str(e)[:80]}")
            await self.sleep(0.12)                          # OKX: 20 set-leverage requests per 2 s
        self.L.event("leverage", **out)
        return out

    # ── signals ─────────────────────────────────────────────────────────
    def on_seen_line(self, line: str) -> None:
        try:
            r = parse_seen(json.loads(line))
        except ValueError:
            return
        if r is None:
            return
        k = (r.key, r.rid)
        if k in self._seen_keys:
            return
        self._seen_keys.add(k)
        if r.kind in LISTING_KINDS:
            for c in r.coins:
                self.upbit_listed[c] = max(self.upbit_listed.get(c, 0.0), r.seen_ms / 1000)
        if r.kind in self.cfg.entry_kinds and r.first:
            self.spawn(self.enter(r), f"enter {'+'.join(r.coinset)}")
        elif r.kind in LISTING_KINDS:
            self.confirm(r)

    def on_rec_line(self, line: str) -> None:
        """upbit_rec's events.jsonl: the notice body's markets per coin (open_times)."""
        try:
            e = json.loads(line)
        except ValueError:
            return
        if not isinstance(e, dict) or e.get("type") != "open_times":
            return
        for coin, v in (e.get("times") or {}).items():
            mk = v.get("markets") if isinstance(v, dict) else None
            if mk is None or "KRW" in str(mk) or "원화" in str(mk):
                continue
            for p in list(self.pos.values()):
                if p.coin == coin and not p.exiting:
                    self.L.event("no_krw_market", inst=p.inst, markets=mk, notice=e.get("id"))
                    self.spawn(self.exit(p, "no_krw_market"), f"exit {p.inst}")

    def confirm(self, r: Record) -> None:
        """A later record about coins we entered on: the polling record brings the market kind."""
        for ev in self.events:
            if ev.get("kind") in OTHER_KINDS:           # Upbit's market says nothing about another exchange's listing
                continue
            if not (0 <= r.seen_ms - float(ev["seen_ms"]) <= CONFIRM_WINDOW_MS) or not (ev["coins"] & set(r.coins)):
                continue
            if r.kind in ("up_list_krw", "up_list_other") and ev["confirmed"] is None:
                ev["confirmed"] = r.kind
                self.L.event("confirm", event=ev["id"], market=r.kind, key=r.key, rid=r.rid,
                             after_ms=round(r.seen_ms - float(ev["seen_ms"])))
            if r.kind == "up_list_other":
                for p in list(self.pos.values()):
                    if p.event == ev["id"] and p.coin in r.coins and not p.exiting:
                        self.spawn(self.exit(p, "not_krw"), f"exit {p.inst}")

    def _gate(self, r: Record, now: float) -> str | None:
        if self.stop_file.exists():
            return "STOP file"
        if self.halted:
            return f"halted: {self.halted}"
        age = now - r.seen_ms / 1000
        if age < -5:                                    # a corrupt or mis-scaled timestamp must not pass the age check
            return f"seen_ms is {-age:.0f} s in the future"
        if age > self.cfg.max_signal_age_s:
            return f"read {age:.1f} s after the watcher saw it (limit {self.cfg.max_signal_age_s:g})"
        dd = r.detect_delay_s
        if dd is not None:
            relay = r.stated_ms is None
            lim = (self.cfg.relay_delays.get(r.kind, self.cfg.max_relay_delay_s) if relay
                   else self.cfg.max_stated_delay_s)
            if dd > lim:
                ref = "the relay detected it" if relay else "Upbit's stated time"
                return f"seen {dd:.2f} s after {ref} (limit {lim:g} s: later entries lost money in the history)"
        if self.view.recent_coinset(r.coinset, now, fam=family(r.kind)):
            return f"this coin set was entered in the last 24 h ({family(r.kind)} notice)"
        day = day_of(now * 1000)
        cap = min(self.cfg.max_events_day, C.MAX_EVENTS_DAY)
        if self.view.events_by_day.get(day, 0) >= cap:
            return f"{cap} events today already"
        start = self.view.day_start.get(day)
        realized = self.view.realized_by_day.get(day, 0.0)
        if start and daily_stopped(realized, start, self.cfg.daily_stop):
            return f"daily stop: realised {realized:+.2f} USDT today ≤ −{min(self.cfg.daily_stop, C.MAX_DAILY_STOP):.0%} of {start:.2f}"
        return None

    def _scan_upbit_listed(self) -> None:
        """Coins of the Upbit listing records of the last 7 days (seen.jsonl's last 4 MB), so a restart keeps them off
        the other exchanges' entries until the hourly universe refresh sees their Upbit KRW market."""
        p = self.cfg.ann / "seen.jsonl"
        try:
            size = p.stat().st_size
        except FileNotFoundError:
            return
        with open(p, "rb") as f:
            f.seek(max(0, size - 4_000_000))
            chunk = f.read()
        cutoff = self.now_ms() - UPBIT_MEMORY_S * 1000
        for line in chunk.decode("utf-8", "replace").splitlines():
            try:
                r = parse_seen(json.loads(line))
            except (ValueError, AttributeError, TypeError):
                continue
            if r is not None and r.kind in LISTING_KINDS and r.seen_ms >= cutoff:
                for c in r.coins:
                    self.upbit_listed[c] = max(self.upbit_listed.get(c, 0.0), r.seen_ms / 1000)

    def _specs(self, coins, now: float, kind: str | None = None) -> tuple[list[Spec], list[str]]:
        out, why = [], []
        fam = family(kind)
        for c in dict.fromkeys(coins):
            s = self.universe.get(c)
            if c in PROTECTED:
                why.append(f"{c}: never traded here")
            elif s is None:
                why.append(f"{c}: no OKX crypto USDT perp (or already on Upbit KRW, or a stablecoin)")
            elif s.inst in self.blocked:
                why.append(f"{s.inst}: holds a position this program did not open")
            elif s.inst in self.pos:
                why.append(f"{s.inst}: already held")
            elif kind in OTHER_KINDS and now - self.upbit_listed.get(c, -1e18) < UPBIT_MEMORY_S:
                why.append(f"{c}: Upbit listed it {(now - self.upbit_listed[c]) / 3600:.1f} h ago (no edge on another "
                           f"exchange's notice then)")
            elif self.view.recent_inst(s.inst, now, fam=fam):
                why.append(f"{s.inst}: traded in the last 24 h ({fam} notice)")
            else:
                out.append(s)
        return out, why

    async def _px(self, inst: str) -> Decimal | None:
        q = self.quotes.get(inst)
        if q and self.clock() - q.get("t", 0) <= STALE_PRICE_S and (q.get("ask") or q.get("last")):
            return Decimal(str(q.get("ask") or q.get("last")))
        try:
            t = await self.pub.ticker(inst)
            px = t.get("ask") or t.get("last")
            return Decimal(str(px)) if px else None
        except Exception as e:      # noqa: BLE001
            log.warning("ticker %s: %s", inst, type(e).__name__)
            return None

    # ── entry ───────────────────────────────────────────────────────────
    async def enter(self, r: Record) -> None:
        async with self._entry_lock:
            now = self.clock()
            read_lag = round(now * 1000 - r.seen_ms, 1)
            self.L.event("signal", rid=r.rid, key=r.key, rec_kind=r.kind, coins=list(r.coins), seen_ms=r.seen_ms,
                         read_lag_ms=read_lag, detect_delay_s=r.detect_delay_s, title=r.title[:160])
            why = self._gate(r, now)
            specs, dropped = self._specs(r.coins, now, r.kind)
            if why is None and not specs:
                why = "no tradable perp"
            if why:
                self.L.event("skip", rid=r.rid, coinset=list(r.coinset), reason=why, dropped=dropped)
                log.info("skip %s %s: %s %s", r.key, r.coinset, why, dropped)
                return
            E, avail, src = await self.equity_now()
            self._day_tick(E)
            pxs = await asyncio.gather(*(self._px(s.inst) for s in specs))
            plan = size_event(specs, {s.inst: p for s, p in zip(specs, pxs) if p is not None}, E, avail,
                              exposure=self.cfg.exposure, iso_lever=self.cfg.iso_lever, margin_buffer=self.cfg.margin_buffer)
            if plan.scale < 1 and plan.legs:
                self.L.event("shrink", rid=r.rid, scale=plan.scale, equity=E, avail_eq=avail, notes=list(plan.notes))
                log.info("shrink %s: %s", r.coinset, plan.notes)
            if not plan.legs:
                self.L.event("skip", rid=r.rid, coinset=list(r.coinset), reason="sizing: " + "; ".join(plan.notes),
                             dropped=dropped, equity=E, avail_eq=avail)
                return
            evid = f"{int(r.seen_ms)}"
            ev = {"id": evid, "coins": set(r.coins), "seen_ms": r.seen_ms, "kind": r.kind, "confirmed": None}
            self.events = [e for e in self.events if now * 1000 - float(e["seen_ms"]) < 2 * CONFIRM_WINDOW_MS] + [ev]
            self.view.coinsets[(family(r.kind), r.coinset)] = now
            day = day_of(now * 1000)
            self.view.events_by_day[day] = self.view.events_by_day.get(day, 0) + 1
            self.L.event("enter", event=evid, rid=r.rid, key=r.key, rec_kind=r.kind, coinset=list(r.coinset),
                         seen_ms=r.seen_ms, read_lag_ms=read_lag, detect_delay_s=r.detect_delay_s, equity=E,
                         avail_eq=avail, balance=src, target=plan.target, scale=plan.scale, dropped=dropped,
                         notes=list(plan.notes), legs=[{"inst": g.spec.inst, "sz": str(g.sz), "px": str(g.px),
                                                        "notional": round(g.notional, 4), "margin": round(g.margin, 4),
                                                        "lever": g.lever} for g in plan.legs])
            log.info("ENTER %s %s via %s: E %.2f, %s", r.coinset, evid, r.key, E,
                     [(g.spec.inst, str(g.sz), round(g.notional, 2)) for g in plan.legs])
            res = await asyncio.gather(*(self._enter_leg(evid, g, r) for g in plan.legs), return_exceptions=True)
            for g, x in zip(plan.legs, res):
                if isinstance(x, Exception):
                    self.L.event("error", where=f"entry {g.spec.inst}", error=f"{type(x).__name__}: {x}"[:300])
                    self.alert(f"entry:{g.spec.inst}", "开仓出错", f"{g.spec.inst}: {type(x).__name__}: {str(x)[:200]}"
                               "；若仓位已成交，每 5 秒一次的持仓检查会接管它")

    async def _enter_leg(self, evid: str, leg, r: Record) -> Position | None:
        self._entering.add(leg.spec.inst)
        try:
            return await self._enter_leg_inner(evid, leg, r)
        finally:
            self._entering.discard(leg.spec.inst)

    async def _enter_leg_inner(self, evid: str, leg, r: Record) -> Position | None:
        spec, inst = leg.spec, leg.spec.inst
        if self.trading and self.lever_ok.get(inst) != leg.lever:
            try:
                await self.x.set_leverage(inst, leg.lever)
                self.lever_ok[inst] = leg.lever
                self.L.event("leverage", inst=inst, lever=leg.lever, when="entry")
            except (TradeError, PermissionError) as e:
                self.L.event("skip_leg", event=evid, inst=inst, reason=f"setting {leg.lever}x isolated failed: {e}"[:300])
                return None
        fills = []
        f = await self._buy(evid, spec, leg.sz, r, 1)
        if f is not None and f.fill_sz > 0:
            fills.append(f)
        got = sum((x.fill_sz for x in fills), Decimal(0))
        if got < leg.sz / 2 and self.now_ms() - r.seen_ms <= self.cfg.retry_window_s * 1000:
            rest = ((leg.sz - got) / spec.lot).to_integral_value(ROUND_DOWN) * spec.lot
            if rest >= spec.min_sz:
                f2 = await self._buy(evid, spec, rest, r, 2)
                if f2 is not None and f2.fill_sz > 0:
                    fills.append(f2)
        got = sum((x.fill_sz for x in fills), Decimal(0))
        if got <= 0:
            self.L.event("entry_unfilled", event=evid, inst=inst, sz=str(leg.sz))
            self.view.pending.pop(inst, None)
            return None
        px = sum((x.fill_sz * x.avg_px for x in fills), Decimal(0)) / got
        fee = float(sum((x.fee for x in fills), Decimal(0)))
        fill_ms = float(min((x.fill_ms for x in fills if x.fill_ms), default=int(self.now_ms())))
        now = self.clock()
        p = Position(f"{evid}-{inst}", inst, spec.coin, got, float(px), fill_ms, leg.lever,
                     float(got * spec.ct * px) / leg.lever, evid, spec.ct, Trail(self.cfg.trail, float(px), fill_ms),
                     now, now + self.cfg.max_hold_s, fee)
        for ts, tpx, _ in list(self.recent.get(inst, ())):      # trades since the fill that came in meanwhile
            p.trail.on_trade(tpx, ts)
        p.high_logged, p.last_px_t = p.trail.high, now
        self.pos[inst] = p
        self.fills_after_bal.append((now, p.margin))
        self.L.trade("open", tid=p.tid, inst=inst, coin=p.coin, sz=str(got), entry_px=p.entry_px, fill_ms=fill_ms,
                     lever=p.lever, margin=round(p.margin, 6), event=evid, ct=str(spec.ct), entry_fee=fee,
                     opened=now, high=p.trail.high, cl_ids=[x.cl_id for x in fills], seen_ms=r.seen_ms,
                     seen_to_fill_ms=round(fill_ms - r.seen_ms, 1) if fills[0].fill_ms else None)
        self.view.pending.pop(inst, None)
        if self.trading:
            await self._place_backstop(p)
        notional = float(got * spec.ct * px)
        self.alert(f"open:{p.tid}", f"开仓 {inst}",
                   f"{got} 张，均价 {float(px):g}，名义 {notional:.2f} USDT，{p.lever}x 逐仓，保证金 {p.margin:.2f}；"
                   f"来源 {r.key}，公告发出后约 {r.detect_delay_s if r.detect_delay_s is not None else float('nan'):.1f} 秒看到，"
                   f"看到后 {fill_ms - r.seen_ms:.0f} ms 成交；追踪止损 {self.cfg.trail:.0%}，交易所备份 "
                   f"{backstop_ratio(self.cfg.trail):.0%}，最长 {self.cfg.max_hold_s:.0f} 秒")
        last = self.recent.get(inst)
        if last and last[-1][0] >= fill_ms and last[-1][1] <= p.trail.stop:
            self.spawn(self.exit(p, "trail"), f"exit {inst}")
        return p

    async def _buy(self, evid: str, spec: Spec, sz: Decimal, r: Record, attempt: int) -> Fill | None:
        inst = spec.inst
        cl = self._cl("E")
        sent = self.clock()
        fam = family(r.kind)
        row = self.L.order("entry_sent", cl=cl, inst=inst, sz=str(sz), event=evid, attempt=attempt, seen_ms=r.seen_ms,
                           sent_ms=round(sent * 1000, 1), mode=self.mode, fam=fam)
        self.view.traded[inst], self.view.pending[inst] = sent, row
        self.view.traded_fam[(inst, fam)] = sent
        ack = None
        if not self.trading:
            px, ts = await self._paper_fill(inst, "buy", sent * 1000)
            f = Fill(cl, "filled", sz, Decimal(str(px)), Decimal(str(-self.cfg.taker_fee * float(sz * spec.ct) * px)),
                     int(ts), int(ts))
        else:
            try:
                await self.x.buy(inst, sz, cl)
            except TradeError as e:
                if e.code != "net":
                    self.L.order("entry_fill", cl=cl, inst=inst, state="rejected", fill_sz="0", error=str(e)[:300])
                    log.warning("entry %s rejected: %s", inst, e)
                    return None
            ack = self.clock()
            f = await self._final(inst, cl)
            if f is None:
                self.L.order("entry_fill", cl=cl, inst=inst, state="unknown", fill_sz="0")
                return None
        done = self.clock()
        self.L.order("entry_fill", cl=cl, inst=inst, state=f.state, fill_sz=str(f.fill_sz), avg_px=str(f.avg_px),
                     fee=str(f.fee), fill_ms=f.fill_ms, sent_ms=round(sent * 1000, 1),
                     ack_ms=round(ack * 1000, 1) if ack else None, final_ms=round(done * 1000, 1),
                     seen_to_sent_ms=round(sent * 1000 - r.seen_ms, 1),
                     sent_to_fill_ms=round(f.fill_ms - sent * 1000, 1) if f.fill_ms else None)
        return f

    async def _final(self, inst: str, cl: str) -> Fill | None:
        f = None
        for wait in (0.0, 0.03, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5):
            if wait:
                await self.sleep(wait)
            try:
                f = await self.x.order(inst, cl)
            except TradeError as e:
                log.warning("order %s %s: %s", inst, cl, e)
                continue
            if f is not None and f.final:
                return f
        return f

    async def _paper_fill(self, inst: str, side: str, after_ms: float) -> tuple[float, float]:
        """The first public trade on our side at or after the order time; the quote after 1.5 s if none comes."""
        for ts, px, sd in list(self.recent.get(inst, ())):
            if ts >= after_ms and sd == side:
                return px, ts
        fut = asyncio.get_running_loop().create_future()
        self._paper_wait.append((inst, side, after_ms, fut))
        try:
            return await asyncio.wait_for(fut, 1.5)
        except asyncio.TimeoutError:
            q = self.quotes.get(inst) or {}
            px = (q.get("ask") if side == "buy" else q.get("bid")) or q.get("last")
            if not px:
                px = (await self.pub.ticker(inst))["ask" if side == "buy" else "bid"]
            return float(px), self.now_ms()
        finally:
            self._paper_wait = [w for w in self._paper_wait if w[3] is not fut]

    # ── the exchange-side backstop ──────────────────────────────────────
    async def _place_backstop(self, p: Position, sz: Decimal | None = None) -> bool:
        sz = sz if sz is not None else p.sz
        acl = self._cl("B")
        ratio = backstop_ratio(self.cfg.trail)
        try:
            algo = await self.x.backstop(p.inst, sz, ratio, acl)
        except (TradeError, PermissionError, ValueError) as e:
            self.L.event("backstop_failed", tid=p.tid, inst=p.inst, error=str(e)[:300])
            self.alert(f"backstop:{p.inst}", "交易所追踪止损没挂上",
                       f"{p.inst} {sz} 张：{str(e)[:160]}；程序内的追踪止损和最长持有时间照常生效")
            return False
        p.algo_ids.append(algo)
        self.L.trade("backstop", tid=p.tid, inst=p.inst, algo_id=algo, algo_cl=acl, sz=str(sz), ratio=ratio)
        return True

    async def _cancel_backstops(self, p: Position) -> None:
        if not p.algo_ids:
            return
        ids = list(p.algo_ids)
        try:
            await self.x.cancel_backstops(p.inst, ids)
        except (TradeError, PermissionError) as e:
            self.L.event("backstop_cancel_error", tid=p.tid, inst=p.inst, error=str(e)[:300])
        try:
            still = {a["algo_id"] for a in await self.x.backstops(p.inst)}
        except (TradeError, PermissionError):
            still = set()
        p.algo_ids = [a for a in ids if a in still]
        self.L.trade("backstop_cancelled", tid=p.tid, inst=p.inst, algo_ids=[a for a in ids if a not in still],
                     still_pending=p.algo_ids)

    # ── exit ────────────────────────────────────────────────────────────
    async def exit(self, p: Position, reason: str) -> None:
        if p.exiting or self.pos.get(p.inst) is not p:
            return
        p.exiting = True
        t0 = self.clock()
        self.L.event("exit", tid=p.tid, inst=p.inst, reason=reason, high=p.trail.high, stop=p.trail.stop,
                     held_s=round(t0 - p.opened, 2))
        res = await (self._close_live(p, reason) if self.trading else self._close_paper(p))
        if res is None:                                       # still open: retry later, keep it managed
            p.exiting, p.retry_at, p.retry_reason = False, self.clock() + RETRY_EXIT_S, reason
            return
        self._book_close(p, reason, res, t0)

    async def _close_paper(self, p: Position) -> dict:
        px, ts = await self._paper_fill(p.inst, "sell", self.now_ms())
        return {"exit_px": px, "exit_fee": -self.cfg.taker_fee * float(p.sz * p.ct) * px, "sold": p.sz, "how": "paper",
                "exit_ms": ts, "closes": []}

    async def _held(self, inst: str) -> Decimal | None:
        try:
            rows = await self.x.positions(inst)
        except (TradeError, PermissionError):
            return None
        return sum((r["pos"] for r in rows if r["inst"] == inst), Decimal(0))

    async def _flat(self, inst: str) -> bool:
        for k in range(4):
            if k:
                await self.sleep(0.15 * k)
            h = await self._held(inst)
            if h is not None and h == 0:
                return True
        return False

    async def _close_live(self, p: Position, reason: str) -> dict | None:
        """close-position, cancel the backstop, check flat; while not flat: backstop again and retry."""
        closes: list[str] = []
        for attempt in range(1, 6):
            cl = self._cl("X")
            self.L.order("exit_sent", cl=cl, inst=p.inst, tid=p.tid, attempt=attempt, reason=reason,
                         sent_ms=round(self.now_ms(), 1))
            try:
                await self.x.close(p.inst, cl)
                closes.append(cl)
            except TradeError as e:
                self.L.order("exit_error", cl=cl, inst=p.inst, tid=p.tid, error=str(e)[:300])
                if e.code == "net":
                    closes.append(cl)                        # may have gone through
            await self._cancel_backstops(p)
            if await self._flat(p.inst):
                return await self._exit_fills(p, closes)
            rest = await self._held(p.inst)
            if rest and rest > 0 and not p.algo_ids:
                await self._place_backstop(p, rest)           # protected again while we retry
            await self.sleep(min(8.0, 0.5 * 2 ** attempt))
        self.alert(f"exitfail:{p.inst}", "平仓失败，仓位还在",
                   f"{p.inst}：close-position 试了 5 次仍有仓位；交易所追踪止损{'已挂' if p.algo_ids else '没有挂上'}。"
                   f"程序每 {RETRY_EXIT_S:.0f} 秒再试；可在欧易 App 手动平仓", force=True)
        return None

    async def _exit_fills(self, p: Position, closes: list[str]) -> dict:
        """Exit price and fees: our close orders; OKX's fills if part was sold otherwise (backstop, liquidation)."""
        sold, value, fee, last_ms, how = Decimal(0), Decimal(0), Decimal(0), 0, "close orders"
        for cl in closes:
            try:
                f = await self.x.order(p.inst, cl)
            except (TradeError, PermissionError):
                f = None
            if f is not None and f.fill_sz > 0:
                sold, value, fee = sold + f.fill_sz, value + f.fill_sz * f.avg_px, fee + f.fee
                last_ms = max(last_ms, f.fill_ms)
        if sold < p.sz:
            got = await self._sells_since(p)
            if got and got[0] >= sold:
                sold, value, fee, last_ms = got
                how = "fills"
        if sold <= 0:
            q = self.quotes.get(p.inst) or {}
            px = q.get("bid") or q.get("last") or p.entry_px
            return {"exit_px": float(px), "exit_fee": -self.cfg.taker_fee * float(p.sz * p.ct) * float(px), "sold": p.sz,
                    "how": "estimated (no fill found)", "exit_ms": self.now_ms(), "closes": closes}
        return {"exit_px": float(value / sold), "exit_fee": float(fee), "sold": sold, "how": how, "exit_ms": last_ms,
                "closes": closes}

    async def _sells_since(self, p: Position) -> tuple[Decimal, Decimal, Decimal, int] | None:
        try:
            rows = await self.x.fills(p.inst, int(p.fill_ms) - 1000)
        except (TradeError, PermissionError):
            return None
        sells = [x for x in rows if x["side"] == "sell" and x["ts"] >= p.fill_ms - 1000]
        if not sells:
            return None
        sold = sum((x["sz"] for x in sells), Decimal(0))
        return (sold, sum((x["sz"] * x["px"] for x in sells), Decimal(0)), sum((x["fee"] for x in sells), Decimal(0)),
                max(x["ts"] for x in sells))

    async def _closed_without_us(self, p: Position, reason: str) -> None:
        """A position that is no longer on the exchange although we did not close it."""
        res = None
        if self.trading:
            got = await self._sells_since(p)
            if got and got[0] > 0:
                res = {"exit_px": float(got[1] / got[0]), "exit_fee": float(got[2]), "sold": got[0], "how": "fills",
                       "exit_ms": got[3], "closes": []}
            try:                                              # a backstop of ours that is still there
                left = [a["algo_id"] for a in await self.x.backstops(p.inst)]
                if left:
                    await self.x.cancel_backstops(p.inst, left)
            except (TradeError, PermissionError):
                pass
        if res is None:
            res = {"exit_px": p.entry_px, "exit_fee": 0.0, "sold": p.sz, "how": "unknown (no fill found; PnL booked as 0)",
                   "exit_ms": self.now_ms(), "closes": []}
        self.pos[p.inst] = p
        self._book_close(p, reason, res, self.clock())
        self.alert(f"gone:{p.tid}", "仓位不是本程序平的",
                   f"{p.inst}：{REASON_CN.get(reason, reason)}；按成交记录结算 {res['how']}")

    def _book_close(self, p: Position, reason: str, res: dict, t0: float) -> None:
        exit_px = float(res["exit_px"])
        gross = (exit_px - p.entry_px) * float(p.sz * p.ct)
        pnl = gross + p.entry_fee + float(res["exit_fee"])
        now = self.clock()
        day = day_of(now * 1000)
        self.L.trade("close", tid=p.tid, inst=p.inst, reason=reason, sz=str(p.sz), entry_px=p.entry_px, exit_px=exit_px,
                     high=p.trail.high, gross=round(gross, 6), fees=round(p.entry_fee + float(res["exit_fee"]), 6),
                     pnl=round(pnl, 6), ret_on_margin=round(pnl / p.margin, 6) if p.margin else None,
                     held_s=round(now - p.opened, 2), exit_ms=res.get("exit_ms"), how=res["how"],
                     closes=res.get("closes"), exit_latency_ms=round((now - t0) * 1000, 1))
        self.view.realized_by_day[day] = self.view.realized_by_day.get(day, 0.0) + pnl
        self.view.pending.pop(p.inst, None)
        if self.pos.get(p.inst) is p:
            del self.pos[p.inst]
        log.info("CLOSE %s %s: %.6g -> %.6g, PnL %+.4f USDT", p.inst, reason, p.entry_px, exit_px, pnl)
        self.alert(f"close:{p.tid}", f"平仓 {p.inst}（{REASON_CN.get(reason, reason)}）",
                   f"均价 {p.entry_px:g} → {exit_px:g}，最高 {p.trail.high:g}，盈亏 {pnl:+.2f} USDT"
                   f"（保证金的 {pnl / p.margin:+.0%}），持有 {now - p.opened:.0f} 秒" if p.margin else f"盈亏 {pnl:+.2f} USDT")
        start = self.view.day_start.get(day)
        if start and day not in self._stopped_days and daily_stopped(self.view.realized_by_day[day], start, self.cfg.daily_stop):
            self._stopped_days.add(day)
            self.L.event("daily_stop", day=day, realized=self.view.realized_by_day[day], day_start=start)
            self.alert(f"daystop:{day}", "今日停止开新仓",
                       f"今天已实现 {self.view.realized_by_day[day]:+.2f} USDT，达到当日起始权益 {start:.2f} 的 "
                       f"{min(self.cfg.daily_stop, C.MAX_DAILY_STOP):.0%}；UTC 明天恢复", force=True)

    # ── market data ─────────────────────────────────────────────────────
    def on_trade(self, inst: str, px: float, ts_ms: float, side: str | None) -> None:
        now = self.clock()
        q = self.recent.setdefault(inst, collections.deque())
        q.append((ts_ms, px, side))
        while q and q[0][0] < ts_ms - 10_000:
            q.popleft()
        if self._paper_wait:
            for w in list(self._paper_wait):
                if w[0] == inst and w[1] == side and ts_ms >= w[2] and not w[3].done():
                    w[3].set_result((px, ts_ms))
        p = self.pos.get(inst)
        if p is None or p.exiting:
            return
        p.last_px_t = now
        if now < p.retry_at:
            return
        if p.trail.on_trade(px, ts_ms):
            self.spawn(self.exit(p, "trail"), f"exit {inst}")

    def on_ws(self, raw) -> None:
        if raw == "pong":
            return
        try:
            m = json.loads(raw)
        except ValueError:
            return
        data, arg = m.get("data"), m.get("arg") or {}
        if not data:
            if m.get("event") == "error":
                log.error("okx ws error: %s", m)
            return
        ch, now = arg.get("channel"), self.clock()
        if ch == "tickers":
            for d in data:
                self.quotes[d["instId"]] = {"bid": float(d.get("bidPx") or 0), "ask": float(d.get("askPx") or 0),
                                            "last": float(d.get("last") or 0), "t": now}
                p = self.pos.get(d["instId"])
                if p is not None:
                    p.last_px_t = now
        elif ch == "trades":
            for d in data:
                self.on_trade(d["instId"], float(d["px"]), float(d["ts"]), d.get("side"))

    async def _subscribe(self, ws, insts: list[str]) -> None:
        args = [{"channel": c, "instId": i} for i in insts for c in ("tickers", "trades")]
        for k in range(0, len(args), 100):
            await ws.send(json.dumps({"op": "subscribe", "args": args[k:k + 100]}))

    async def ws_loop(self) -> None:
        url = WS_DEMO if self.mode == "demo" else WS_LIVE
        while True:
            try:
                async with websockets.connect(url, family=socket.AF_INET, ping_interval=15, ping_timeout=15,
                                              max_size=2**22, max_queue=None, open_timeout=10) as ws:
                    self._ws = ws
                    await self._subscribe(ws, sorted(self.by_inst))
                    log.info("okx ws: subscribed tickers + trades of %d perps", len(self.by_inst))
                    while True:
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=20)
                        except asyncio.TimeoutError:
                            await ws.send("ping")
                            raw = await asyncio.wait_for(ws.recv(), timeout=10)
                        self.on_ws(raw)
            except asyncio.CancelledError:
                raise
            except Exception as e:      # noqa: BLE001 - reconnect on anything
                self._ws = None
                log.warning("okx ws: %s %s; reconnecting in 2 s", type(e).__name__, str(e)[:160])
                await asyncio.sleep(2)

    # ── loops ───────────────────────────────────────────────────────────
    def _start_offset(self, path: Path, replay: bool) -> int:
        """End of the file; with replay, the last 64 KB's records are handled first (their age gate decides), so a
        signal that came during a restart is not lost."""
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            return 0
        if replay and size:
            with open(path, "rb") as f:
                f.seek(max(0, size - 65536))
                chunk = f.read()
            lines = chunk.decode("utf-8", "replace").splitlines()[1 if size > 65536 else 0:]
            cutoff = self.now_ms() - self.cfg.max_signal_age_s * 1000
            for line in lines:
                try:
                    if float(json.loads(line).get("seen_ms") or 0) >= cutoff:
                        self.on_seen_line(line)
                except (ValueError, AttributeError, TypeError):
                    continue
        return size

    async def tail_loop(self) -> None:
        files = [(self.cfg.ann / "seen.jsonl", self.on_seen_line, True)]
        if self.cfg.rec:
            files.append((Path(self.cfg.rec) / "events.jsonl", self.on_rec_line, False))
        pos = {p: self._start_offset(p, replay) for p, _, replay in files}
        log.info("tailing %s", [str(p) for p, _, _ in files])
        while True:
            for p, handle, _ in files:
                try:
                    size = p.stat().st_size
                except FileNotFoundError:
                    continue
                if size < pos[p]:
                    pos[p] = 0                                # truncated or replaced
                if size == pos[p]:
                    continue
                with open(p, "rb") as f:
                    f.seek(pos[p])
                    chunk = f.read(size - pos[p])
                done = chunk.rfind(b"\n") + 1
                pos[p] += done
                for line in chunk[:done].decode("utf-8", "replace").splitlines():
                    handle(line)
            await asyncio.sleep(TAIL_S)

    async def tick(self) -> None:
        """Deadlines, retries, FLATTEN, the day's start equity, and the trailing high kept in the ledger."""
        now = self.clock()
        if self.flatten_file.exists():
            self.flatten_file.replace(self.cfg.root / "FLATTEN.done")
            if not self.stop_file.exists():
                self.stop_file.write_text("set by FLATTEN: no new entries until 'resume --yes'\n")
            self.L.event("flatten", n=len(self.pos))
            for p in list(self.pos.values()):
                self.spawn(self.exit(p, "flatten"), f"exit {p.inst}")
        for p in list(self.pos.values()):
            if p.exiting:
                continue
            waiting = now < p.retry_at                    # a failed exit backs off RETRY_EXIT_S before the next try
            if now >= p.deadline and not waiting:
                self.spawn(self.exit(p, "max_hold"), f"exit {p.inst}")
            elif p.retry_at and not waiting:
                self.spawn(self.exit(p, p.retry_reason or "retry"), f"exit {p.inst}")
            elif p.trail.high > p.high_logged * 1.005:
                p.high_logged = p.trail.high
                self.L.trade("high", tid=p.tid, inst=p.inst, high=p.trail.high)
        self._day_tick()

    async def tick_loop(self) -> None:
        while True:
            await self.tick()
            await asyncio.sleep(0.1)

    async def price_watch_loop(self) -> None:
        """A held perp whose WebSocket prices stopped: its last price from REST once a second."""
        while True:
            await asyncio.sleep(1.0)
            now = self.clock()
            for p in list(self.pos.values()):
                if p.exiting or now - p.last_px_t < STALE_PRICE_S:
                    continue
                try:
                    t = await self.pub.ticker(p.inst)
                except Exception as e:      # noqa: BLE001
                    log.warning("ticker %s: %s", p.inst, type(e).__name__)
                    continue
                if t.get("last"):
                    self.on_trade(p.inst, float(t["last"]), float(t.get("ts") or self.now_ms()), None)

    async def poll_positions(self) -> None:
        sent, before = self.clock(), dict(self.pos)
        rows = await self.x.positions()
        held = {r["inst"]: r for r in rows}
        for inst, p in before.items():
            # only positions recorded well before the request: OKX's position list can lag a fresh fill
            if self.pos.get(inst) is not p or p.exiting or p.opened > sent - 2:
                continue
            if inst not in held:
                del self.pos[inst]
                await self._closed_without_us(p, "gone")
            elif held[inst]["pos"] != p.sz:
                self.L.event("size_changed", tid=p.tid, inst=inst, ledger=str(p.sz), exchange=str(held[inst]["pos"]))
                p.sz = held[inst]["pos"]
        now = self.clock()
        for inst in list(self.blocked):
            if inst not in held:
                self.blocked.discard(inst)
                self.L.event("unblocked", inst=inst)
        for inst, r in held.items():
            if inst in PROTECTED_INSTS or inst in self.pos or inst in self.blocked or inst in self._entering:
                continue
            pend = self.view.pending.get(inst)
            if pend is not None and now - float(pend["ts"]) < 600 and r.get("mgn_mode") == "isolated" and r["pos"] > 0:
                spec = self.by_inst.get(inst)
                t = self.L.trade("open", tid=f"{pend.get('event', 'x')}-{inst}", inst=inst, coin=inst.split("-")[0],
                                 sz=str(r["pos"]), entry_px=float(r["avg_px"]), fill_ms=r.get("c_time") or now * 1000,
                                 lever=int(float(r.get("lever") or 1)), margin=float(r.get("margin") or 0),
                                 event=pend.get("event"), ct=str(spec.ct if spec else 1), entry_fee=0.0, opened=now,
                                 adopted=True)
                p = self._position_from_row({**t, "algo_ids": []})
                self.pos[inst] = p
                await self._place_backstop(p)
                self.alert(f"adopt:{inst}", "接管了一个结果没记下的开仓", f"{inst} {r['pos']} 张，均价 {r['avg_px']}")
            else:
                self.blocked.add(inst)
                self.L.event("blocked", inst=inst, pos=str(r["pos"]), mgn_mode=r.get("mgn_mode"))

    async def account_loop(self) -> None:
        """Live / demo: balance every 20 s, positions every 5 s while holding (60 s otherwise), warm connections."""
        last_bal = last_pos = last_ping = 0.0
        while True:
            await asyncio.sleep(1.0)
            now = self.clock()
            try:
                if now - last_bal >= 20:
                    last_bal = now
                    await self.refresh_balance()
                if now - last_pos >= (5 if self.pos else 60):
                    last_pos = now
                    await self.poll_positions()
                if now - last_ping >= 15:
                    last_ping = now
                    await asyncio.gather(*(self.x.ping() for _ in range(3)), return_exceptions=True)
            except (TradeError, PermissionError) as e:
                log.warning("account loop: %s", e)
            except Exception as e:      # noqa: BLE001
                log.warning("account loop: %s %s", type(e).__name__, str(e)[:160])

    async def refresh_loop(self) -> None:
        while True:
            await asyncio.sleep(3600)
            try:
                added = await self.refresh_universe()
            except Exception as e:      # noqa: BLE001
                log.warning("universe refresh: %s %s", type(e).__name__, str(e)[:160])
                continue
            if added and self._ws is not None:
                try:
                    await self._subscribe(self._ws, added)
                except Exception as e:      # noqa: BLE001
                    log.warning("subscribe %s: %s", added, type(e).__name__)
            if added and self.trading:
                await self.verify_leverage(added)

    async def run(self) -> None:
        await self.start()
        loops = [self.tail_loop(), self.ws_loop(), self.tick_loop(), self.price_watch_loop(), self.refresh_loop()]
        if self.trading:
            loops.append(self.account_loop())
            self.spawn(self.verify_leverage(), "verify leverage")
        await asyncio.gather(*loops)
