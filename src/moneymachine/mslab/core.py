"""Millisecond lab core: a simulated OKX for many strategies at once, fed by live or recorded events.

Events (tuples, local receive time first):
    (t_ns, "B", inst, bid, bsz, ask, asz, exch_ms)    OKX best bid/ask (bbo-tbt), sizes in contracts
    (t_ns, "T", inst, px, sz, side, 0.0, exch_ms)     OKX trade, side +1 taker buy / -1 taker sell
    (t_ns, "X", inst, bid, bsz, ask, asz, exch_ms)    Binance USDT-M best bid/ask of the same coin
    (t_ns, "L", inst, px, sz, side, 0.0, exch_ms)     OKX liquidation order, side +1 buy / -1 sell
    (t_ns, "F", inst, rate, fundingTime_ms, nextFundingTime_ms, 0.0, exch_ms)   OKX funding rate for the next settlement

Funding: when local time passes fundingTime, every position open in that instrument pays (long, rate > 0) or receives
qty x ctVal x mid x rate, using the last rate pushed before the settlement.

Execution model (conservative where the data cannot tell):
- What we see is the exchange LAT_IN late; what we send arrives LAT_OUT later. An action sent at local t takes
  effect against the book we see at local t + LAT_OUT + LAT_IN (= the exchange's state when it arrives).
- Post-only limit: rejected if it would cross. Joining the best level puts the whole displayed size ahead of us;
  improving the price puts nobody ahead; a deeper level has an unknown queue and fills only on a trade through it.
  Only trades at our price eat the queue ahead (cancels ahead of us are ignored: conservative). A trade through our
  price, or the opposite best reaching our price, fills the rest.
- IOC / market: fills against the opposite best at arrival up to its size, the rest 3 bp worse (market) or not
  at all (IOC with a limit).
- Cancels take effect at arrival too; fills before that count.
- Fees VIP0: maker 2 bp, taker 5 bp of notional. At most RATE actions per second per instrument per strategy.
"""
from __future__ import annotations

import logging
import math
import traceback
from dataclasses import dataclass

MAKER, TAKER = 0.0002, 0.0005
LAT_OUT_MS, LAT_IN_MS = 20.0, 15.0
RATE = 20
_TOL = 1e-9


def _eq(a: float, b: float) -> bool:
    return abs(a - b) <= _TOL * abs(b)


def _gt(a: float, b: float) -> bool:
    return a - b > _TOL * abs(b)


def _ge(a: float, b: float) -> bool:
    return a - b >= -_TOL * abs(b)


@dataclass
class Order:
    oid: int
    inst: str
    side: int            # +1 buy, -1 sell
    px: float | None     # None = market
    sz: float            # contracts
    kind: str            # "post" | "ioc"
    t_sent: int
    t_act: int
    tag: str = ""
    state: str = "pending"          # pending, live, done
    queue: float | None = 0.0       # contracts ahead; None = unknown (deep level)
    filled: float = 0.0
    t_cancel: int | None = None


@dataclass
class Book:
    bid: float = math.nan
    bsz: float = 0.0
    ask: float = math.nan
    asz: float = 0.0
    t: int = 0

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2


@dataclass
class Pos:
    qty: float = 0.0          # contracts, signed
    cash: float = 0.0         # USDT from trading, fees included
    fees: float = 0.0
    funding: float = 0.0      # USDT received (+) or paid (-) at settlements
    volume: float = 0.0       # USDT notional traded
    maker_fills: int = 0
    taker_fills: int = 0
    rejects: int = 0
    rate_limited: int = 0


class SimExchange:
    """One per strategy: its own orders and positions against the shared market state."""

    def __init__(self, ct_val: dict[str, float], lat_out_ms: float = LAT_OUT_MS, lat_in_ms: float = LAT_IN_MS,
                 maker: float = MAKER, taker: float = TAKER, tick: dict[str, float] | None = None):
        self.ct = ct_val
        self.tick = tick or {}
        self.lat_ns = int((lat_out_ms + lat_in_ms) * 1e6)
        self.maker, self.taker = maker, taker
        self.book: dict[str, dict[int, Order]] = {}     # open orders (pending or live) per instrument
        self.pos: dict[str, Pos] = {}
        self.fills: list[tuple] = []          # (t, inst, side, px, sz, maker, tag)
        self._oid = 0
        self._recent: dict[str, list[int]] = {}
        self._where: dict[int, str] = {}
        self.strategy = None                  # set by the Lab

    # ── actions from the strategy ──
    def _rate_ok(self, inst: str, t: int) -> bool:
        q = self._recent.setdefault(inst, [])
        while q and q[0] <= t - 1_000_000_000:
            q.pop(0)
        if len(q) >= RATE:
            self.p(inst).rate_limited += 1
            return False
        q.append(t)
        return True

    def place(self, t: int, inst: str, side: int, sz: float, px: float | None, kind: str, tag: str = "") -> int | None:
        if sz <= 0 or not self._rate_ok(inst, t):
            return None
        tk = self.tick.get(inst)
        if px is not None and tk:
            px = round(round(px / tk) * tk, 12)
        self._oid += 1
        o = Order(self._oid, inst, side, px, sz, kind, t, t + self.lat_ns, tag)
        self.book.setdefault(inst, {})[o.oid] = o
        self._where[o.oid] = inst
        return o.oid

    def cancel(self, t: int, oid: int) -> None:
        inst = self._where.get(oid)
        o = self.book.get(inst, {}).get(oid) if inst else None
        if o is None or o.state == "done" or o.t_cancel is not None:
            return
        if not self._rate_ok(o.inst, t):
            return
        o.t_cancel = t + self.lat_ns

    def open_orders(self, inst: str) -> list[Order]:
        return [o for o in self.book.get(inst, {}).values() if o.state != "done"]

    def _done(self, o: Order) -> None:
        o.state = "done"
        self.book.get(o.inst, {}).pop(o.oid, None)
        self._where.pop(o.oid, None)

    def p(self, inst: str) -> Pos:
        if inst not in self.pos:
            self.pos[inst] = Pos()
        return self.pos[inst]

    # ── market side ──
    def _fill(self, t: int, o: Order, px: float, sz: float, maker: bool) -> None:
        sz = min(sz, o.sz - o.filled)
        if sz <= 0:
            return
        o.filled += sz
        p = self.p(o.inst)
        notional = px * sz * self.ct[o.inst]
        fee = notional * (self.maker if maker else self.taker)
        p.qty += o.side * sz
        p.cash -= o.side * notional + fee
        p.fees += fee
        p.volume += notional
        if maker:
            p.maker_fills += 1
        else:
            p.taker_fills += 1
        self.fills.append((t, o.inst, o.side, px, sz, maker, o.tag))
        if o.filled >= o.sz - 1e-12:
            self._done(o)
        if self.strategy is not None:
            self.strategy.on_fill(t, o, px, sz, maker)

    def advance(self, t: int, books: dict[str, Book], only: str | None = None) -> None:
        """Apply actions whose arrival time has come, against the book as it is now (one instrument if `only`)."""
        items = ((only, self.book.get(only)),) if only is not None else tuple(self.book.items())
        for inst, m in items:
            if not m:
                continue
            b = books.get(inst)
            for o in list(m.values()):
                if o.state == "pending" and o.t_act <= t:
                    if o.t_cancel is not None and o.t_cancel <= o.t_act:
                        self._done(o)
                        continue
                    if b is None or math.isnan(b.bid):
                        self._done(o)
                        self.p(inst).rejects += 1
                        continue
                    if o.kind == "ioc":
                        best, size = (b.ask, b.asz) if o.side > 0 else (b.bid, b.bsz)
                        if o.px is None or (o.side > 0 and _ge(o.px, best)) or (o.side < 0 and _ge(best, o.px)):
                            self._fill(o.t_act, o, best, size, False)
                            if o.state != "done" and o.px is None:
                                self._fill(o.t_act, o, best * (1 + 0.0003 * o.side), o.sz, False)
                        if o.state != "done":
                            self._done(o)
                        continue
                    if (o.side > 0 and _ge(o.px, b.ask)) or (o.side < 0 and _ge(b.bid, o.px)):
                        self._done(o)
                        self.p(inst).rejects += 1
                        if self.strategy is not None:
                            self.strategy.on_reject(t, o)
                        continue
                    same = b.bid if o.side > 0 else b.ask
                    if _eq(o.px, same):
                        o.queue = b.bsz if o.side > 0 else b.asz
                    elif (o.side > 0 and _gt(o.px, b.bid)) or (o.side < 0 and _gt(b.ask, o.px)):
                        o.queue = 0.0
                    else:
                        o.queue = None
                    o.state = "live"
                if o.state == "live" and o.t_cancel is not None and o.t_cancel <= t:
                    self._done(o)
                    if self.strategy is not None:
                        self.strategy.on_cancel(t, o)

    def on_trade(self, t: int, inst: str, px: float, sz: float, side: int) -> None:
        for o in list(self.book.get(inst, {}).values()):
            if o.state != "live" or o.side == side:      # a taker buy hits asks (our sells)
                continue
            through = (o.side > 0 and _gt(o.px, px)) or (o.side < 0 and _gt(px, o.px))
            if through:
                self._fill(t, o, o.px, o.sz, True)
            elif _eq(px, o.px) and o.queue is not None:
                if o.queue >= sz:
                    o.queue -= sz
                else:
                    left = sz - o.queue
                    o.queue = 0.0
                    self._fill(t, o, o.px, left, True)

    def on_book(self, t: int, inst: str, b: Book) -> None:
        for o in list(self.book.get(inst, {}).values()):
            if o.state != "live":
                continue
            if (o.side > 0 and _ge(o.px, b.ask)) or (o.side < 0 and _ge(b.bid, o.px)):
                self._fill(t, o, o.px, o.sz, True)

    def settle_funding(self, inst: str, rate: float, mark: float) -> None:
        p = self.pos.get(inst)
        if p is None or abs(p.qty) < 1e-12:
            return
        amt = -p.qty * self.ct[inst] * mark * rate
        p.cash += amt
        p.funding += amt

    def equity(self, books: dict[str, Book]) -> dict[str, float]:
        out = {}
        for inst, p in self.pos.items():
            b = books.get(inst)
            mark = b.mid if b is not None and not math.isnan(b.bid) else 0.0
            out[inst] = p.cash + p.qty * self.ct[inst] * mark
        return out


class Strategy:
    """Base class. name must be unique; insts: instruments it trades. sx: its SimExchange (set by the Lab)."""
    name = "base"

    def __init__(self, insts: list[str]):
        self.insts = list(insts)
        self.sx: SimExchange | None = None
        self.lab: Lab | None = None

    def on_book(self, t: int, inst: str, b: Book) -> None: ...
    def on_trade(self, t: int, inst: str, px: float, sz: float, side: int) -> None: ...
    def on_xbook(self, t: int, inst: str, b: Book) -> None: ...
    def on_liq(self, t: int, inst: str, px: float, sz: float, side: int) -> None: ...
    def on_fill(self, t: int, o: Order, px: float, sz: float, maker: bool) -> None: ...
    def on_reject(self, t: int, o: Order) -> None: ...
    def on_cancel(self, t: int, o: Order) -> None: ...
    def on_timer(self, t: int) -> None: ...
    def on_funding(self, t: int, inst: str, rate: float, t_settle_ms: int, t_next_ms: int) -> None: ...
    def on_settled(self, t: int, inst: str, rate: float, t_settle_ms: int) -> None: ...


class Lab:
    """Feeds events, in local-time order, to the simulated exchanges and the strategies."""

    def __init__(self, ct_val: dict[str, float], tick: dict[str, float], lot: dict[str, float],
                 strategies: list[Strategy], timer_ms: int = 100, **sx_kw):
        self.ct, self.tick, self.lot = ct_val, tick, lot
        self.books: dict[str, Book] = {}
        self.xbooks: dict[str, Book] = {}
        self.strategies = strategies
        for s in strategies:
            s.sx = SimExchange(ct_val, tick=tick, **sx_kw)
            s.sx.strategy = s
            s.lab = self
        self.by_inst: dict[str, list[Strategy]] = {}
        for s in strategies:
            for i in s.insts:
                self.by_inst.setdefault(i, []).append(s)
        self.timer_ns = timer_ms * 1_000_000
        self.next_timer = 0
        self.dead: dict[str, str] = {}
        self.live = list(strategies)
        self.funding: dict[str, tuple[float, int]] = {}       # inst -> (rate, settlement time ns)
        self.settled: dict[str, int] = {}
        self.t = 0
        self.events = 0

    def _kill(self, s: Strategy) -> None:
        self.dead[s.name] = traceback.format_exc(limit=6)
        logging.getLogger("mslab").error("strategy %s disabled:\n%s", s.name, self.dead[s.name])
        for i in s.insts:
            if s in self.by_inst.get(i, []):
                self.by_inst[i].remove(s)
        if s in self.live:
            self.live.remove(s)

    def feed(self, ev: tuple) -> None:
        t, kind, inst = ev[0], ev[1], ev[2]
        self.t = t
        self.events += 1
        fs = self.funding.get(inst)                          # settle first: positions as they were at the settlement
        if fs is not None and t >= fs[1] and self.settled.get(inst) != fs[1]:
            self._settle(t, inst, fs[0], fs[1])
        if kind == "B":
            b = self.books.get(inst)
            if b is None:
                b = self.books[inst] = Book()
            b.bid, b.bsz, b.ask, b.asz, b.t = ev[3], ev[4], ev[5], ev[6], t
        elif kind == "X":
            b = self.xbooks.get(inst)
            if b is None:
                b = self.xbooks[inst] = Book()
            b.bid, b.bsz, b.ask, b.asz, b.t = ev[3], ev[4], ev[5], ev[6], t
        elif kind == "F":
            ts_ns = int(ev[4]) * 1_000_000
            if self.settled.get(inst) != ts_ns:
                self.funding[inst] = (ev[3], ts_ns)
        for s in tuple(self.by_inst.get(inst, ())):
            try:
                sx = s.sx
                if kind == "B":
                    sx.advance(t, self.books, inst)
                    sx.on_book(t, inst, b)
                    s.on_book(t, inst, b)
                elif kind == "T":
                    sx.advance(t, self.books, inst)
                    side = int(ev[5])
                    sx.on_trade(t, inst, ev[3], ev[4], side)
                    s.on_trade(t, inst, ev[3], ev[4], side)
                elif kind == "X":
                    sx.advance(t, self.books, inst)
                    s.on_xbook(t, inst, b)
                elif kind == "L":
                    s.on_liq(t, inst, ev[3], ev[4], int(ev[5]))
                elif kind == "F":
                    s.on_funding(t, inst, ev[3], int(ev[4]), int(ev[5]))
            except Exception:       # noqa: BLE001 - one bad strategy must not stop the others or the recorder
                self._kill(s)
        if t >= self.next_timer:
            for i, (rate, ts_ns) in list(self.funding.items()):
                if t >= ts_ns and self.settled.get(i) != ts_ns:
                    self._settle(t, i, rate, ts_ns)
            self.next_timer = t + self.timer_ns
            for s in tuple(self.live):
                try:
                    s.sx.advance(t, self.books)
                    s.on_timer(t)
                except Exception:   # noqa: BLE001
                    self._kill(s)

    def _settle(self, t: int, inst: str, rate: float, ts_ns: int) -> None:
        self.settled[inst] = ts_ns
        b = self.books.get(inst)
        if b is None or math.isnan(b.bid):
            return
        for s in tuple(self.by_inst.get(inst, ())):
            try:
                s.sx.advance(ts_ns, self.books, inst)        # orders that reached the exchange before the settlement
                s.sx.settle_funding(inst, rate, b.mid)
                s.on_settled(t, inst, rate, ts_ns // 1_000_000)
            except Exception:       # noqa: BLE001
                self._kill(s)

    def summary(self) -> dict:
        out = {}
        for s in self.strategies:
            eq = s.sx.equity(self.books)
            per = {}
            for inst, p in s.sx.pos.items():
                per[inst] = {"pnl": eq[inst], "qty": p.qty, "fees": p.fees, "funding": p.funding, "volume": p.volume,
                             "maker_fills": p.maker_fills, "taker_fills": p.taker_fills, "rejects": p.rejects,
                             "rate_limited": p.rate_limited}
            out[s.name] = {"pnl": sum(eq.values()), "fees": sum(p.fees for p in s.sx.pos.values()),
                           "funding": sum(p.funding for p in s.sx.pos.values()),
                           "volume": sum(p.volume for p in s.sx.pos.values()),
                           "fills": sum(p.maker_fills + p.taker_fills for p in s.sx.pos.values()), "per_inst": per}
        return out
