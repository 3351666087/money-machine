"""Real-money trend account T1c: T1b's rule (ml/trend.py, unchanged) traded on OKX spot.

Rules and safety rails: research/2026-12-13_趋势策略上真钱评审规则.md.

Design
- One short run every few minutes (systemd timer → ``run_once``); all state lives in its own SQLite
  ledger under ``cfg.root``. No long-lived process, no files shared with the paper service.
- The exchange's balances are the truth. The ledger says what should have changed them (our fills);
  any other change is an external flow (deposit / withdrawal) and is logged, never traded on.
- The day's decision is stored before the first order goes out, so an interrupted run resumes
  towards the same targets instead of deciding again.
- Orders: post-only at the touch, repriced until ``maker_wait_s`` is over, then IOC limit orders
  within ``taker_cap_bp`` of the quote. Sells go first. Never a market order, never more than the
  account holds, never above the per-order and per-day caps.
- Stops: a ``STOP`` file or the halted flag means no new orders. A fall of ``dd_stop`` from the
  NAV peak sells everything and sets the flag; only ``resume`` clears it.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import json
import logging
import sqlite3
import time
import tomllib
from dataclasses import dataclass, field, fields
from decimal import Decimal
from pathlib import Path

import httpx
import pandas as pd

from moneymachine.ml import trend as T
from moneymachine.realtrade.exchange import INSUFFICIENT, OrderState, TradeError, ceil_to, floor_to
from moneymachine.realtrade.watch import fill_costs

DAY = 86_400_000
MAX_ORDERS_PER_LEG = 40
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RealConfig:
    max_order_usdt: float                      # refuse any single trade above this notional
    max_day_usdt: float                        # refuse once the day's filled notional would pass this
    name: str = "T1c"
    root: Path = Path("runs/real/t1c")
    signal_inst: dict = field(default_factory=lambda: {"BTC-USDT": "BTC-USDT-SWAP", "ETH-USDT": "ETH-USDT-SWAP"})
    maker_wait_s: float = 600.0
    reprice_s: float = 60.0
    poll_s: float = 5.0
    taker_cap_bp: float = 20.0
    taker_tries: int = 3
    max_delay_h: float = 6.0                   # a decision later than this is recorded as missed
    dd_stop: float = 0.35
    dust_usdt: float = 2.0                     # holdings worth less count as no position
    fee_buffer: float = 0.002                  # USDT kept back when buying

    @property
    def insts(self) -> tuple[str, ...]:
        return tuple(self.signal_inst)

    @classmethod
    def load(cls, path: str | Path) -> "RealConfig":
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown keys in {path}: {sorted(unknown)}")
        if "root" in data:
            data["root"] = Path(data["root"])
        cfg = cls(**data)
        if not cfg.name.isalnum() or len(cfg.name) > 8:
            raise ValueError("name must be alphanumeric, at most 8 characters")
        if not (0 < cfg.max_order_usdt <= cfg.max_day_usdt):
            raise ValueError("caps must satisfy 0 < max_order_usdt <= max_day_usdt")
        return cfg


@dataclass
class Snap:
    bal: dict            # ccy -> {'total', 'avail'} (Decimal)
    quote: dict          # inst -> {'bid', 'ask'} (Decimal)
    mid: dict            # inst -> Decimal
    value: dict          # inst -> USDT value of the coin held
    equity: float
    w: dict              # inst -> weight, dust counted as 0


class Ledger:
    def __init__(self, path: Path):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS decisions (t INTEGER PRIMARY KEY, status TEXT, created REAL, signal TEXT,
                target TEXT, new TEXT, current TEXT, equity REAL, mids TEXT);
            CREATE TABLE IF NOT EXISTS orders (cl_id TEXT PRIMARY KEY, t INTEGER, inst TEXT, side TEXT, kind TEXT,
                sz TEXT, px TEXT, decision_mid TEXT, state TEXT, fill_sz TEXT DEFAULT '0', avg_px TEXT DEFAULT '0',
                fee TEXT DEFAULT '0', fee_ccy TEXT DEFAULT '', created REAL, updated REAL);
            CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, level TEXT, kind TEXT,
                msg TEXT, data TEXT);
            CREATE TABLE IF NOT EXISTS equity (ts REAL, equity REAL, nav REAL, usdt REAL, detail TEXT);
            CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT);
        """)
        self.db.commit()

    def get(self, k: str, default=None):
        r = self.db.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
        return json.loads(r["v"]) if r else default

    def set(self, k: str, v) -> None:
        self.db.execute("INSERT OR REPLACE INTO kv VALUES (?,?)", (k, json.dumps(v)))
        self.db.commit()

    def event(self, level: str, kind: str, msg: str, data: dict | None = None, ts: float | None = None) -> None:
        getattr(log, {"crit": "error", "warn": "warning"}.get(level, "info"))("%s: %s", kind, msg)
        self.db.execute("INSERT INTO events (ts, level, kind, msg, data) VALUES (?,?,?,?,?)",
                        (ts if ts is not None else time.time(), level, kind, msg, json.dumps(data or {}, default=str)))
        self.db.commit()

    def events(self, level: str | None = None) -> list[sqlite3.Row]:
        q = "SELECT * FROM events" + (" WHERE level=?" if level else "") + " ORDER BY id"
        return self.db.execute(q, (level,) if level else ()).fetchall()

    def decision(self, t: int) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM decisions WHERE t=?", (t,)).fetchone()

    def decision_put(self, t: int, status: str, **cols) -> None:
        row = {"signal": {}, "target": {}, "new": {}, "current": {}, "equity": 0.0, "mids": {}} | cols
        self.db.execute("INSERT OR REPLACE INTO decisions VALUES (?,?,?,?,?,?,?,?,?)",
                        (t, status, time.time(), json.dumps(row["signal"]), json.dumps(row["target"]),
                         json.dumps(row["new"]), json.dumps(row["current"]), row["equity"],
                         json.dumps(row["mids"], default=str)))
        self.db.commit()

    def decision_status(self, t: int, status: str) -> None:
        self.db.execute("UPDATE decisions SET status=? WHERE t=?", (status, t))
        self.db.commit()

    def order_new(self, cl_id: str, t: int, inst: str, side: str, kind: str, sz, px, mid) -> None:
        self.db.execute("INSERT INTO orders (cl_id, t, inst, side, kind, sz, px, decision_mid, state, created, updated)"
                        " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (cl_id, t, inst, side, kind, str(sz), str(px), str(mid), "sending", time.time(), time.time()))
        self.db.commit()

    def order_update(self, st: OrderState | None, cl_id: str | None = None) -> None:
        if st is None:
            self.db.execute("UPDATE orders SET state='void', updated=? WHERE cl_id=?", (time.time(), cl_id))
        else:
            self.db.execute("UPDATE orders SET state=?, fill_sz=?, avg_px=?, fee=?, fee_ccy=?, updated=? WHERE cl_id=?",
                            (st.state, str(st.fill_sz), str(st.avg_px), str(st.fee), st.fee_ccy, time.time(), st.cl_id))
        self.db.commit()

    def orders(self, where: str = "1", args: tuple = ()) -> list[sqlite3.Row]:
        return self.db.execute(f"SELECT * FROM orders WHERE {where} ORDER BY created, cl_id", args).fetchall()


class Trader:
    def __init__(self, cfg: RealConfig, exch, closes, *, now=lambda: int(time.time() * 1000), sleep=time.sleep):
        self.cfg, self.x, self.closes, self.now, self.sleep = cfg, exch, closes, now, sleep
        cfg.root.mkdir(parents=True, exist_ok=True)
        self.L = Ledger(cfg.root / "ledger.sqlite")
        self._specs: dict[str, dict] = {}
        self.nav = self.peak = 1.0

    # ── small helpers ────────────────────────────────────────────────────
    @contextlib.contextmanager
    def _lock(self):
        f = open(self.cfg.root / "lock", "w")
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.close()
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
            f.close()

    @property
    def stop_file(self) -> Path:
        return self.cfg.root / "STOP"

    @property
    def stopped(self) -> bool:
        return self.stop_file.exists() or bool(self.L.get("halted", False))

    def spec(self, inst: str) -> dict:
        if inst not in self._specs:
            self._specs[inst] = self.x.instrument(inst)
        return self._specs[inst]

    def snapshot(self) -> Snap:
        bal = self.x.balances()
        quote = {i: self.x.ticker(i) for i in self.cfg.insts}
        mid = {i: (q["bid"] + q["ask"]) / 2 for i, q in quote.items()}
        value = {i: float(bal[i.split("-")[0]]["total"] * mid[i]) for i in self.cfg.insts}
        equity = float(bal["USDT"]["total"]) + sum(value.values())
        w = {i: (value[i] / equity if equity > 0 and value[i] >= self.cfg.dust_usdt else 0.0) for i in self.cfg.insts}
        return Snap(bal, quote, mid, value, equity, w)

    # ── one run ──────────────────────────────────────────────────────────
    def run_once(self) -> str:
        with self._lock() as ok:
            if not ok:
                return "busy"
            try:
                return self._run()
            except Exception as e:
                self.L.event("crit", "run_failed", f"{type(e).__name__}: {e}")
                raise

    def _run(self) -> str:
        for w in (self.x.check() or {}).get("warnings", []):
            log.debug(w)                                 # journal only (DEBUG): not an alert, not every 5 minutes
        self._settle_open_orders()
        snap = self.snapshot()
        self._account(snap)
        if self.stopped:
            out = "stopped"
        elif 1 - self.nav / self.peak >= self.cfg.dd_stop:
            self.L.event("crit", "drawdown_stop", f"NAV {self.nav:.4f} is {1 - self.nav / self.peak:.1%} below its peak "
                         f"{self.peak:.4f}: selling everything and halting")
            self.L.set("halted", True)
            self._flatten()
            snap, out = self.snapshot(), "halted"
        else:
            out, snap = self._decide(snap)
        self._remember(snap)
        return out

    def _remember(self, snap: Snap) -> None:
        self.L.set("last_bal", {"ts": time.time(), "bal": {c: str(v["total"]) for c, v in snap.bal.items()}})

    # ── reconciliation ───────────────────────────────────────────────────
    def _final_state(self, inst: str, cl_id: str, tries: int = 10) -> OrderState:
        for _ in range(tries):
            st = self.x.order(inst, cl_id)
            if st is not None and st.final:
                return st
            self.sleep(1)
        raise TradeError(f"order {cl_id} did not reach a final state")

    def _settle_open_orders(self) -> None:
        """Orders an interrupted run left behind: cancel what is still open, record what filled."""
        for o in self.L.orders("state NOT IN ('filled','canceled','mmp_canceled','void')"):
            st = self.x.order(o["inst"], o["cl_id"])
            if st is None:
                self.L.order_update(None, o["cl_id"])           # never reached the exchange
                continue
            if not st.final:
                self.x.cancel(o["inst"], o["cl_id"])
                st = self._final_state(o["inst"], o["cl_id"])
            self.L.order_update(st)
            self.L.event("warn", "order_recovered", f"{o['cl_id']} from an interrupted run: {st.state}, "
                         f"filled {st.fill_sz}")
        seen = set(self.L.get("foreign_orders", []))
        for inst, cid in self.x.pending():
            if cid.startswith(self.cfg.name) and inst in self.cfg.insts:
                self.x.cancel(inst, cid)
                self.L.event("warn", "order_cancelled", f"open order {cid} on {inst} was not in the ledger's open set")
            elif f"{inst}:{cid}" not in seen:
                seen.add(f"{inst}:{cid}")
                self.L.event("warn", "foreign_order", f"an open order on {inst} was not placed by this program")
        self.L.set("foreign_orders", sorted(seen))

    def _fill_effects(self, since: float) -> dict[str, Decimal]:
        """Balance changes our own fills explain, for orders created after ``since``."""
        eff: dict[str, Decimal] = {}
        for o in self.L.orders("created > ?", (since,)):
            fill, px = Decimal(o["fill_sz"]), Decimal(o["avg_px"])
            if fill == 0:
                continue
            base, quote = o["inst"].split("-")
            sign = 1 if o["side"] == "buy" else -1
            eff[base] = eff.get(base, Decimal(0)) + sign * fill
            eff[quote] = eff.get(quote, Decimal(0)) - sign * fill * px
            if o["fee_ccy"]:
                eff[o["fee_ccy"]] = eff.get(o["fee_ccy"], Decimal(0)) + Decimal(o["fee"])
        return eff

    def _account(self, snap: Snap) -> None:
        """NAV per unit, with deposits and withdrawals taken out; peak; one equity row."""
        price = {"USDT": 1.0} | {i.split("-")[0]: float(snap.mid[i]) for i in self.cfg.insts}
        last, units = self.L.get("last_bal"), self.L.get("units")
        ext = 0.0
        if last is not None:
            eff = self._fill_effects(last["ts"])
            for c, v in snap.bal.items():
                expected = Decimal(last["bal"].get(c, "0")) + eff.get(c, Decimal(0))
                ext += float(v["total"] - expected) * price[c]
        before = snap.equity - ext
        if units is None or units <= 0 or before < 1.0:
            units, self.peak = (snap.equity if snap.equity > 0 else 1.0), 1.0        # (re)start at NAV 1
            if last is not None and abs(ext) > 0.5:
                self.L.event("warn", "external_flow", f"{ext:+.2f} USDT moved in or out of the account; NAV restarted at 1")
        else:
            self.peak = float(self.L.get("peak", 1.0))
            if abs(ext) > max(0.5, 0.001 * snap.equity):
                units += ext / (before / units)
                self.L.event("warn", "external_flow", f"{ext:+.2f} USDT moved in or out of the account "
                             "(not explained by this program's fills); NAV adjusted, nothing traded")
        self.nav = snap.equity / units if snap.equity > 0 else 1.0
        self.peak = max(self.peak, self.nav)
        self.L.set("units", units)
        self.L.set("peak", self.peak)
        self.L.db.execute("INSERT INTO equity VALUES (?,?,?,?,?)",
                          (time.time(), snap.equity, self.nav, float(snap.bal["USDT"]["total"]),
                           json.dumps({"w": snap.w, "mid": {i: str(m) for i, m in snap.mid.items()}})))
        self.L.db.commit()

    # ── decision ─────────────────────────────────────────────────────────
    def targets(self, t: int, current: dict[str, float]) -> dict | None:
        """The rule's weights for decision time t — the same functions the backtest uses."""
        hist = self.closes(t)
        if hist is None:
            return None
        sig = list(self.cfg.signal_inst.values())
        raw = T.target_weights(hist[sig], len(sig), True).loc[t]
        s = T.signal(hist[sig]).loc[t]
        tgt = pd.Series({spot: float(raw[perp]) for spot, perp in self.cfg.signal_inst.items()})
        new = T.apply_band(tgt, pd.Series(current, dtype=float))
        out = {"signal": {spot: (float(s[perp]) if pd.notna(s[perp]) else None) for spot, perp in self.cfg.signal_inst.items()},
               "target": {i: float(tgt[i]) for i in self.cfg.insts}, "new": {i: float(new[i]) for i in self.cfg.insts}}
        # long only, no leverage: the rule never asks for more than 1/n per coin; a holding kept inside the
        # band may have drifted above 1/n, but weights are shares of equity, so together they stay ≤ 1
        cap = 1 / len(sig) + 1e-9
        if any(not (0 <= v <= cap) for v in out["target"].values()) or min(out["new"].values()) < 0 \
                or sum(out["new"].values()) > 1 + 1e-6:
            raise RuntimeError(f"weights outside the rule's bounds: target {out['target']}, new {out['new']}")
        return out

    def _decide(self, snap: Snap) -> tuple[str, Snap]:
        now = self.now()
        t = now - now % DAY
        row = self.L.decision(t)
        if row is not None and row["status"] != "executing":
            return "idle", snap
        if now - t > self.cfg.max_delay_h * 3_600_000:
            if row is None:
                self.L.decision_put(t, "missed")
                self.L.event("crit", "decision_missed", f"no decision within {self.cfg.max_delay_h:g} h of 00:00 UTC; "
                             "positions left unchanged")
            else:
                self.L.decision_status(t, "partial")
                self.L.event("crit", "decision_incomplete", "the day's orders were not finished in time")
            return "missed", snap
        if row is None:
            d = self.targets(t, snap.w)
            if d is None:
                return "waiting", snap                            # the daily close is not published yet
            self.L.decision_put(t, "executing", signal=d["signal"], target=d["target"], new=d["new"], current=snap.w,
                                equity=snap.equity, mids=snap.mid)
            new = d["new"]
        else:
            new = json.loads(row["new"])                          # interrupted: finish towards the same targets
        status, snap = self._execute(t, new, snap)
        self.L.decision_status(t, status)
        self.L.event("info" if status == "done" else "crit", f"decision_{status}",
                     "weights after trading: " + ", ".join(f"{i} {snap.w[i]:.3f} (rule {new[i]:.3f})" for i in self.cfg.insts))
        return status, snap

    # ── execution ────────────────────────────────────────────────────────
    def _day_notional(self, t: int) -> float:
        return sum(float(Decimal(o["fill_sz"]) * Decimal(o["avg_px"])) for o in self.L.orders("t=?", (t,)))

    def _execute(self, t: int, new: dict[str, float], snap: Snap) -> tuple[str, Snap]:
        clean = True
        wanted = [i for i in self.cfg.insts
                  if abs(new[i] - snap.w[i]) > 1e-12
                  and abs(new[i] * snap.equity - snap.value[i]) >= self.cfg.dust_usdt]
        for side in ("sell", "buy"):                               # sells first: they fund the buys
            for i in wanted:
                delta = new[i] * snap.equity - snap.value[i]
                if (delta < 0) != (side == "sell") or abs(delta) < self.cfg.dust_usdt:
                    continue
                sp, coin = self.spec(i), i.split("-")[0]
                if side == "sell":
                    have = floor_to(snap.bal[coin]["avail"], sp["lot"])
                    qty = have if new[i] == 0 else min(have, floor_to(-delta / float(snap.quote[i]["bid"]), sp["lot"]))
                else:
                    spend = min(delta, float(snap.bal["USDT"]["avail"]) * (1 - self.cfg.fee_buffer))
                    qty = floor_to(max(spend, 0.0) / float(snap.quote[i]["ask"]), sp["lot"])
                if qty < sp["min"]:
                    self.L.event("info", "below_minimum", f"{i}: {side} {qty} is below the exchange minimum {sp['min']}")
                    continue
                notional = float(qty * snap.mid[i])
                if notional > self.cfg.max_order_usdt or self._day_notional(t) + notional > self.cfg.max_day_usdt:
                    self.L.event("crit", "cap_refused", f"{i}: {side} of {notional:.2f} USDT is above the configured caps "
                                 f"(order {self.cfg.max_order_usdt:g}, day {self.cfg.max_day_usdt:g}); not traded")
                    clean = False
                    continue
                if self._work(i, side, qty, t, snap.mid[i]) >= sp["min"]:
                    clean = False
                snap = self.snapshot()                             # balances after this leg
        for i in wanted:
            miss = abs(new[i] * snap.equity - snap.value[i])
            tol = max(self.cfg.dust_usdt, 0.01 * snap.equity, 2 * float(self.spec(i)["min"] * snap.mid[i]))
            if miss > tol:
                self.L.event("crit", "target_miss", f"{i}: holding is {miss:.2f} USDT away from the rule's target")
                clean = False
        return ("done" if clean else "partial"), snap

    def _cid(self, t: int, inst: str) -> str:
        day = dt.datetime.fromtimestamp(t / 1000, dt.timezone.utc).strftime("%Y%m%d")
        n = len(self.L.orders("cl_id LIKE ?", (f"{self.cfg.name}{day}{inst[:3]}%",)))
        return f"{self.cfg.name}{day}{inst[:3]}{n:04d}"

    def _send(self, inst: str, side: str, sz: Decimal, px: Decimal, kind: str, t: int, mid: Decimal) -> OrderState:
        cid = self._cid(t, inst)
        self.L.order_new(cid, t, inst, side, kind, sz, px, mid)    # on record before it leaves
        try:
            self.x.place(inst, side, sz, px, kind, cid)
        except httpx.HTTPError:                                    # outcome unknown: ask, then send once more
            if self.x.order(inst, cid) is None:
                self.x.place(inst, side, sz, px, kind, cid)        # a duplicate id is accepted as "already placed"
        except TradeError:
            self.L.order_update(None, cid)
            raise
        for _ in range(10):
            st = self.x.order(inst, cid)
            if st is not None:
                self.L.order_update(st)
                return st
            self.sleep(1)
        raise TradeError(f"order {cid} was sent but the exchange does not show it")

    def _work(self, inst: str, side: str, qty: Decimal, t: int, mid: Decimal, maker: bool = True,
              wait_s: float | None = None) -> Decimal:
        """Trade ``qty``: post-only at the touch until the maker window ends, then capped IOC. Returns what is left."""
        sp, left, sent = self.spec(inst), qty, 0
        cap = Decimal(str(self.cfg.taker_cap_bp)) / Decimal(10_000)
        deadline = self.now() + ((self.cfg.maker_wait_s if wait_s is None else wait_s) * 1000 if maker else 0)
        tries_left = self.cfg.taker_tries
        while left >= sp["min"] and sent < MAX_ORDERS_PER_LEG:
            making = self.now() < deadline
            if not making and tries_left <= 0:
                break
            q = self.x.ticker(inst)
            if making:
                px = floor_to(q["bid"], sp["tick"]) if side == "buy" else ceil_to(q["ask"], sp["tick"])
            else:
                tries_left -= 1
                px = ceil_to(q["ask"] * (1 + cap), sp["tick"]) if side == "buy" else floor_to(q["bid"] * (1 - cap), sp["tick"])
            try:
                st = self._send(inst, side, left, px, "post_only" if making else "ioc", t, mid)
            except TradeError as e:
                if e.scode in INSUFFICIENT and side == "buy":      # price moved up: buy what the cash covers
                    cash = float(self.x.balances()["USDT"]["avail"]) * (1 - self.cfg.fee_buffer)
                    smaller = floor_to(cash / float(px), sp["lot"])
                    if smaller < left:
                        left, sent = smaller, sent + 1
                        continue
                raise
            sent += 1
            if making:
                until = min(deadline, self.now() + self.cfg.reprice_s * 1000)
                while not st.final and self.now() < until:
                    self.sleep(self.cfg.poll_s)
                    st = self.x.order(inst, st.cl_id) or st
                if not st.final:
                    self.x.cancel(inst, st.cl_id)
                elif st.fill_sz == 0:
                    self.sleep(self.cfg.poll_s)                    # rejected as crossing: wait before re-quoting
            st = self._final_state(inst, st.cl_id)
            self.L.order_update(st)
            left -= st.fill_sz
        if left >= sp["min"]:
            self.L.event("crit", "unfilled", f"{inst}: {side} {left} of {qty} could not be filled within "
                         f"{self.cfg.taker_cap_bp:g} bp of the quote")
        return left

    # ── manual operations ────────────────────────────────────────────────
    def _flatten(self) -> None:
        for inst, cid in self.x.pending():
            if inst in self.cfg.insts and cid.startswith(self.cfg.name):
                self.x.cancel(inst, cid)
        now = self.now()
        snap = self.snapshot()
        for i in self.cfg.insts:
            sp = self.spec(i)
            qty = floor_to(snap.bal[i.split("-")[0]]["avail"], sp["lot"])
            if qty >= sp["min"]:
                self._work(i, "sell", qty, now - now % DAY, snap.mid[i], maker=False)

    def flatten(self) -> str:
        """Sell every coin for USDT and halt (manual emergency exit)."""
        with self._lock() as ok:
            if not ok:
                return "busy"
            self.x.check()
            self.L.set("halted", True)
            self.L.event("crit", "manual_flatten", "everything sold on request; halted until 'resume'")
            self._flatten()
            self._remember(self.snapshot())
            return "flat"

    def resume(self) -> None:
        self.L.set("halted", False)
        self.L.set("peak", self.nav_now())
        self.stop_file.unlink(missing_ok=True)
        self.L.event("warn", "resumed", "halt cleared by hand; the drawdown peak restarts from the current NAV")

    def nav_now(self) -> float:
        r = self.L.db.execute("SELECT nav FROM equity ORDER BY ts DESC LIMIT 1").fetchone()
        return float(r["nav"]) if r else 1.0

    def smoke(self, usdt: float = 3.0) -> dict:
        """Day-one link check: buy the smallest sensible amount of BTC and sell it again."""
        with self._lock() as ok:
            if not ok:
                return {"status": "busy"}
            self.x.check()
            inst = self.cfg.insts[0]
            sp, q = self.spec(inst), self.x.ticker(inst)
            qty = max(sp["min"], ceil_to(usdt / float(q["ask"]), sp["lot"]))
            if float(qty * q["ask"]) > min(self.cfg.max_order_usdt, 20.0):
                raise TradeError("smoke test size is above the caps")
            now = self.now()
            t, mid = now - now % DAY, (q["bid"] + q["ask"]) / 2
            before = self.x.balances()
            left = self._work(inst, "buy", qty, t, mid, maker=False)
            got = floor_to(self.x.balances()[inst.split("-")[0]]["avail"] - before[inst.split("-")[0]]["avail"], sp["lot"])
            if got >= sp["min"]:
                self._work(inst, "sell", got, t, mid, maker=False)
            after = self.x.balances()
            cost = float(before["USDT"]["total"] - after["USDT"]["total"])
            self.L.event("info", "smoke_test", f"bought {qty - left} {inst}, sold {got}; round trip cost {cost:.4f} USDT")
            self._remember(self.snapshot())
            return {"status": "ok", "bought": str(qty - left), "sold": str(got), "cost_usdt": cost}

    def drill(self, usdt: float = 15.0, wait_s: float = 90.0) -> dict:
        """Demo trading only: buy a small amount of each coin and sell it again through the full order path
        (post-only, reprice, capped IOC), so the path can be exercised on days when the rule holds nothing.
        Refused on a real account: there the rule is the only thing that trades."""
        if getattr(self.x, "demo", False) is not True:
            raise TradeError("drill runs on demo trading only (MM_REAL_DEMO=1 with demo-trading keys)")
        with self._lock() as ok:
            if not ok:
                return {"status": "busy"}
            self.x.check()
            now = self.now()
            t, out = now - now % DAY, {}
            for inst in self.cfg.insts:
                sp, q, coin = self.spec(inst), self.x.ticker(inst), inst.split("-")[0]
                qty = max(sp["min"], ceil_to(usdt / float(q["ask"]), sp["lot"]))
                if float(qty * q["ask"]) > self.cfg.max_order_usdt:   # the day cap is the rule's: a drill never runs for real
                    raise TradeError("drill size is above the per-order cap")
                before = self.x.balances()[coin]["avail"]
                left = self._work(inst, "buy", qty, t, (q["bid"] + q["ask"]) / 2, wait_s=wait_s)
                got = floor_to(self.x.balances()[coin]["avail"] - before, sp["lot"])
                unsold = got
                if got >= sp["min"]:
                    q = self.x.ticker(inst)
                    unsold = self._work(inst, "sell", got, t, (q["bid"] + q["ask"]) / 2, wait_s=wait_s)
                out[inst] = {"bought": str(qty - left), "unsold": str(unsold)}
            self.L.event("info", "drill", json.dumps(out))
            self._remember(self.snapshot())
            return {"status": "ok"} | out

    # ── reporting ────────────────────────────────────────────────────────
    def tally(self) -> dict:
        """Counts for the stage reviews: orders by kind, side and final state; problems by kind."""
        orders = [dict(r) for r in self.L.db.execute(
            "SELECT kind, side, state, CAST(fill_sz AS REAL) > 0 AS filled, CAST(fill_sz AS REAL) < CAST(sz AS REAL) AS short, "
            "COUNT(*) AS n FROM orders GROUP BY 1, 2, 3, 4, 5 ORDER BY 1, 2, 3")]
        events = {f"{r['level']}:{r['kind']}": r["n"] for r in self.L.db.execute(
            "SELECT level, kind, COUNT(*) AS n FROM events WHERE level IN ('crit','warn') GROUP BY 1, 2 ORDER BY 1, 2")}
        return {"orders": sum(o["n"] for o in orders),
                "filled_in_full": sum(o["n"] for o in orders if o["filled"] and not o["short"]),
                "filled_in_part": sum(o["n"] for o in orders if o["filled"] and o["short"]),
                "cancelled_unfilled": sum(o["n"] for o in orders if not o["filled"] and o["state"] != "void"),
                "never_reached_exchange": sum(o["n"] for o in orders if o["state"] == "void"),
                "by_kind_side_state": [f"{o['kind']} {o['side']} {o['state']}: {o['n']}" for o in orders],
                "problems": events}

    def fills(self) -> pd.DataFrame:
        """One row per order that filled, with its all-in cost against the decision-time mid in bp."""
        return pd.DataFrame(fill_costs(self.L.orders("CAST(fill_sz AS REAL) > 0")))


def okx_closes(cfg: RealConfig):
    """Daily closes of the rule's instruments from OKX public data, kept in the account's own folder."""
    def closes(t: int) -> pd.DataFrame | None:
        from moneymachine.market.okx_rest import OkxRest
        from moneymachine.ml import data as D
        from moneymachine.ml.features import _wide

        rest, sig = OkxRest(), list(cfg.signal_inst.values())
        for i in sig:
            D.sync_candles(rest, i, "1Dutc", "bars_1D", root=cfg.root)
        px = _wide("bars_1D", sig, "close", cfg.root, DAY).sort_index()
        if t not in px.index or px.loc[t].isna().any():
            return None
        return px.loc[:t]
    return closes
