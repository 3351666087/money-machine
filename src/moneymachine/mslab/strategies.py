"""First strategy batch for the millisecond lab (2026-12-19). Each idea and why it might work:

MM   passive market making. A maker earns half the spread minus the 2 bp maker fee per fill and loses the adverse
     move after the fill. BTC's spread (0.02 bp) can never pay the fee; many OKX alt perps quote 3-13 bp, so the
     spread alone can. Small size is an advantage: we never move the queue. "join" sits at the best price (queue
     behind everyone shown), "improve" steps one tick inside when the spread is at least 3 ticks (first in line).
     Inventory is capped and flattened by IOC after max_hold seconds.
MMX  MM guarded by Binance. Binance is the price leader for most alts; when its price moves, OKX follows a few to
     a few hundred ms later. Quotes on the side Binance has just moved through are what informed takers hit, so
     cancel them (and do not post them) when the Binance-implied fair price is past our quote by `edge` bp.
LL   lead-lag taker. When Binance has moved and OKX has not (gap >= X bp), buy/sell OKX at the touch with an IOC
     that will not chase, exit at the fair price with a resting order (or IOC after a timeout). Pays 5 bp + spread
     on entry, needs the gap to close by more than that.
LIQ  liquidation wick catcher. A forced liquidation is an uninformed market order; a burst of them empties the book
     briefly. After a liquidation print of notional >= N, rest an order x below (for long liquidations) the best,
     take profit y above the fill with a resting order, stop at z, time exit.
Sizes: about 10 USDT notional per order (at least the instrument's minimum).
"""
from __future__ import annotations

import math

from moneymachine.mslab.core import Book, Order, Strategy

NOTIONAL = 10.0
S = 1_000_000_000


def fl(x: float, tick: float) -> float:
    """Largest tick multiple <= x, safe against float error (100.01 / 0.01 = 10000.999...)."""
    return round(math.floor(x / tick + 1e-9) * tick, 12)


def ce(x: float, tick: float) -> float:
    return round(math.ceil(x / tick - 1e-9) * tick, 12)


class Meta:
    def __init__(self, ct: dict, tick: dict, lot: dict, minsz: dict):
        self.ct, self.tick, self.lot, self.minsz = ct, tick, lot, minsz

    def size(self, inst: str, px: float) -> float:
        raw = NOTIONAL / (px * self.ct[inst])
        lots = max(self.minsz[inst], fl(raw, self.lot[inst]))
        return round(lots, 10)


class FairValue:
    """Binance-implied OKX price: Binance mid x exp(EMA of the log basis), half-life hl seconds."""

    def __init__(self, hl_s: float = 30.0):
        self.hl_ns = hl_s * S
        self.basis: dict[str, float] = {}
        self.t: dict[str, int] = {}
        self.n: dict[str, int] = {}

    def update(self, t: int, inst: str, okx: Book | None, bnb: Book | None) -> None:
        if okx is None or bnb is None or math.isnan(okx.bid) or math.isnan(bnb.bid):
            return
        x = math.log(okx.mid) - math.log(bnb.mid)
        if inst not in self.basis:
            self.basis[inst], self.t[inst], self.n[inst] = x, t, 1
            return
        dt = max(0, t - self.t[inst])
        a = 1 - 0.5 ** (dt / self.hl_ns) if self.hl_ns > 0 else 1.0
        self.basis[inst] += a * (x - self.basis[inst])
        self.t[inst] = t
        self.n[inst] += 1

    def fair(self, inst: str, bnb: Book | None) -> float | None:
        if inst not in self.basis or self.n[inst] < 200 or bnb is None or math.isnan(bnb.bid):
            return None
        return bnb.mid * math.exp(self.basis[inst])


class MM(Strategy):
    def __init__(self, name, insts, meta: Meta, mode="join", min_spread_bp=0.0, max_lots=2, max_hold_s=30.0,
                 guard_edge_bp: float | None = None, min_gap_ms=20):
        super().__init__(insts)
        self.name, self.meta, self.mode = name, meta, mode
        self.min_spread, self.max_lots, self.max_hold = min_spread_bp, max_lots, max_hold_s * S
        self.guard = guard_edge_bp
        self.fv = FairValue() if guard_edge_bp is not None else None
        self.q: dict[str, dict[int, int | None]] = {i: {1: None, -1: None} for i in insts}
        self.last: dict[str, int] = {}
        self.inv_since: dict[str, int] = {}
        self.min_gap = min_gap_ms * 1_000_000

    def _live(self, inst, side):
        oid = self.q[inst][side]
        if oid is None:
            return None
        o = self.sx.book.get(inst, {}).get(oid)
        if o is None or o.t_cancel is not None:
            self.q[inst][side] = None
            return None
        return o

    def _quote(self, t, inst):
        b = self.lab.books.get(inst)
        if b is None or math.isnan(b.bid) or b.ask <= b.bid:
            return
        if t - self.last.get(inst, 0) < self.min_gap:
            return
        tick = self.meta.tick[inst]
        sz = self.meta.size(inst, b.mid)
        qty = self.sx.p(inst).qty
        # inventory: flatten after max_hold
        if abs(qty) > 1e-12:
            since = self.inv_since.setdefault(inst, t)
            if t - since > self.max_hold:
                for side in (1, -1):
                    o = self._live(inst, side)
                    if o is not None:
                        self.sx.cancel(t, o.oid)
                self.sx.place(t, inst, -1 if qty > 0 else 1, abs(qty), None, "ioc", "flatten")
                self.inv_since[inst] = t
                self.last[inst] = t
                return
        else:
            self.inv_since.pop(inst, None)
        spread_bp = (b.ask - b.bid) / b.mid * 1e4
        want = {1: None, -1: None}
        if spread_bp >= self.min_spread:
            ticks = round((b.ask - b.bid) / tick)
            if self.mode == "improve" and ticks >= 3:
                want = {1: b.bid + tick, -1: b.ask - tick}
            else:
                want = {1: b.bid, -1: b.ask}
        lots = qty / sz if sz > 0 else 0
        if lots >= self.max_lots:
            want[1] = None
        if lots <= -self.max_lots:
            want[-1] = None
        if qty > 0 and want[-1] is None and spread_bp >= self.min_spread:
            want[-1] = b.ask
        if qty < 0 and want[1] is None and spread_bp >= self.min_spread:
            want[1] = b.bid
        if self.fv is not None:
            fair = self.fv.fair(inst, self.lab.xbooks.get(inst))
            if fair is None:
                want = {1: None, -1: None} if abs(qty) < 1e-12 else want
            else:
                e = self.guard / 1e4
                if want[1] is not None and want[1] > fair * (1 - e):
                    want[1] = None
                if want[-1] is not None and want[-1] < fair * (1 + e):
                    want[-1] = None
        acted = False
        for side in (1, -1):
            o = self._live(inst, side)
            px = want[side]
            if o is not None and (px is None or abs(o.px - px) > tick / 2):
                self.sx.cancel(t, o.oid)
                self.q[inst][side] = None
                o = None
                acted = True
            if o is None and px is not None:
                osz = sz if not ((side < 0 and qty > 0) or (side > 0 and qty < 0)) else min(sz, abs(qty))
                self.q[inst][side] = self.sx.place(t, inst, side, osz, px, "post", self.name)
                acted = True
        if acted:
            self.last[inst] = t

    def on_book(self, t, inst, b):
        if self.fv is not None:
            self.fv.update(t, inst, b, self.lab.xbooks.get(inst))
        self._quote(t, inst)

    def on_xbook(self, t, inst, b):
        if self.fv is not None:
            self.fv.update(t, inst, self.lab.books.get(inst), b)
            self._quote(t, inst)

    def on_fill(self, t, o, px, sz, maker):
        if o.inst in self.q and self.q[o.inst].get(o.side) == o.oid and o.filled >= o.sz - 1e-12:
            self.q[o.inst][o.side] = None

    def on_timer(self, t):
        for inst in self.insts:
            if abs(self.sx.p(inst).qty) > 1e-12:
                self._quote(t, inst)


class LeadLag(Strategy):
    def __init__(self, name, insts, meta: Meta, gap_bp=15.0, exit="maker", hold_ms=2000, cooldown_ms=1000):
        super().__init__(insts)
        self.name, self.meta, self.gap, self.exit = name, meta, gap_bp, exit
        self.hold, self.cool = hold_ms * 1_000_000, cooldown_ms * 1_000_000
        self.fv = FairValue()
        self.entry_t: dict[str, int] = {}
        self.exit_oid: dict[str, int | None] = {}
        self.next_ok: dict[str, int] = {}

    def _check(self, t, inst):
        b, x = self.lab.books.get(inst), self.lab.xbooks.get(inst)
        fair = self.fv.fair(inst, x)
        if fair is None or b is None or math.isnan(b.bid):
            return
        qty = self.sx.p(inst).qty
        pend = self.sx.open_orders(inst)
        if abs(qty) < 1e-12 and not pend and t >= self.next_ok.get(inst, 0):
            up = (fair / b.ask - 1) * 1e4
            dn = (b.bid / fair - 1) * 1e4
            sz = self.meta.size(inst, b.mid)
            if up >= self.gap:
                self.sx.place(t, inst, 1, sz, b.ask, "ioc", "ll_in")
                self.entry_t[inst] = t
                self.next_ok[inst] = t + self.cool
            elif dn >= self.gap:
                self.sx.place(t, inst, -1, sz, b.bid, "ioc", "ll_in")
                self.entry_t[inst] = t
                self.next_ok[inst] = t + self.cool

    def on_book(self, t, inst, b):
        self.fv.update(t, inst, b, self.lab.xbooks.get(inst))
        self._check(t, inst)

    def on_xbook(self, t, inst, b):
        self.fv.update(t, inst, self.lab.books.get(inst), b)
        self._check(t, inst)

    def on_fill(self, t, o, px, sz, maker):
        inst = o.inst
        if o.tag == "ll_in":
            qty = self.sx.p(inst).qty
            fair = self.fv.fair(inst, self.lab.xbooks.get(inst))
            if self.exit == "maker" and fair is not None:
                tick = self.meta.tick[inst]
                target = fl(fair, tick) if qty > 0 else ce(fair, tick)
                self.exit_oid[inst] = self.sx.place(t, inst, -1 if qty > 0 else 1, abs(qty), target, "post", "ll_out")

    def on_reject(self, t, o):
        if o.tag == "ll_out":
            self.exit_oid[o.inst] = None

    def on_timer(self, t):
        for inst in self.insts:
            qty = self.sx.p(inst).qty
            if abs(qty) > 1e-12 and t - self.entry_t.get(inst, t) > self.hold:
                for o in self.sx.open_orders(inst):
                    self.sx.cancel(t, o.oid)
                if not any(o.tag == "ll_flat" for o in self.sx.open_orders(inst)):
                    self.sx.place(t, inst, -1 if qty > 0 else 1, abs(qty), None, "ioc", "ll_flat")
                self.entry_t[inst] = t


class LiqCatch(Strategy):
    def __init__(self, name, insts, meta: Meta, min_usd=2000.0, x=0.003, y=0.003, z=0.006, wait_s=10, hold_s=120,
                 big_min_usd=50000.0, big=("BTC-USDT-SWAP", "ETH-USDT-SWAP")):
        super().__init__(insts)
        self.name, self.meta = name, meta
        self.min_usd, self.big_min, self.big = min_usd, big_min_usd, set(big)
        self.x, self.y, self.z = x, y, z
        self.wait, self.hold = wait_s * S, hold_s * S
        self.bait: dict[str, tuple[int, int]] = {}
        self.fill_px: dict[str, float] = {}
        self.fill_t: dict[str, int] = {}

    def on_liq(self, t, inst, px, sz, side):
        b = self.lab.books.get(inst)
        if b is None or math.isnan(b.bid) or inst in self.bait or abs(self.sx.p(inst).qty) > 1e-12:
            return
        usd = px * sz * self.meta.ct[inst]
        if usd < (self.big_min if inst in self.big else self.min_usd):
            return
        tick = self.meta.tick[inst]
        q = self.meta.size(inst, b.mid)
        if side < 0:      # longs liquidated by sell orders: catch below
            p = fl(b.bid * (1 - self.x), tick)
            oid = self.sx.place(t, inst, 1, q, p, "post", "liq_in")
        else:
            p = ce(b.ask * (1 + self.x), tick)
            oid = self.sx.place(t, inst, -1, q, p, "post", "liq_in")
        if oid is not None:
            self.bait[inst] = (oid, t)

    def on_fill(self, t, o, px, sz, maker):
        inst = o.inst
        if o.tag == "liq_in":
            self.bait.pop(inst, None)
            self.fill_px[inst], self.fill_t[inst] = px, t
            tick = self.meta.tick[inst]
            tp = ce(px * (1 + self.y), tick) if o.side > 0 else fl(px * (1 - self.y), tick)
            self.sx.place(t, inst, -o.side, abs(self.sx.p(inst).qty), tp, "post", "liq_tp")

    def on_reject(self, t, o):
        if o.tag == "liq_in":
            self.bait.pop(o.inst, None)

    def on_timer(self, t):
        for inst, (oid, t0) in list(self.bait.items()):
            if t - t0 > self.wait:
                self.sx.cancel(t, oid)
                self.bait.pop(inst, None)
        for inst in self.insts:
            qty = self.sx.p(inst).qty
            if abs(qty) < 1e-12:
                continue
            b = self.lab.books.get(inst)
            fp = self.fill_px.get(inst)
            stop = fp is not None and b is not None and (
                (qty > 0 and b.mid <= fp * (1 - self.z)) or (qty < 0 and b.mid >= fp * (1 + self.z)))
            if stop or t - self.fill_t.get(inst, t) > self.hold:
                if any(o.tag == "liq_flat" for o in self.sx.open_orders(inst)):
                    continue
                for o in self.sx.open_orders(inst):
                    self.sx.cancel(t, o.oid)
                self.sx.place(t, inst, -1 if qty > 0 else 1, abs(qty), None, "ioc", "liq_flat")


class WickNet(Strategy):
    """Standing net of small post-only orders `level` below (and above) a slow reference price on every instrument.

    A slow decline drags the reference (EMA, half-life ref_hl_s) and the orders with it, so only fast moves fill
    them: flash wicks and liquidation cascades, which are mostly forced or uninformed and often snap back. After a
    fill a resting take-profit sits at fill + tp_frac x (reference - fill); stop if the mid moves another `level`
    against; time exit after hold_s. Orders are re-placed when the reference drifts more than level/4.
    """

    def __init__(self, name, insts, meta: Meta, level=0.03, tp_frac=0.5, ref_hl_s=30.0, hold_s=600, notional=5.0):
        super().__init__(insts)
        self.name, self.meta, self.level, self.tp_frac = name, meta, level, tp_frac
        self.hl, self.hold, self.notional = ref_hl_s * S, hold_s * S, notional
        self.ref: dict[str, float] = {}
        self.ref_t: dict[str, int] = {}
        self.net: dict[str, dict[int, int | None]] = {i: {1: None, -1: None} for i in insts}
        self.net_ref: dict[str, float] = {}
        self.entry: dict[str, tuple[float, int, float]] = {}      # inst -> (fill px, t, ref at fill)
        self.warm: dict[str, int] = {}

    def _size(self, inst, px):
        raw = self.notional / (px * self.meta.ct[inst])
        lot = self.meta.lot[inst]
        return round(max(self.meta.minsz[inst], fl(raw, lot)), 10)

    def on_book(self, t, inst, b):
        m = b.mid
        if inst not in self.ref:
            self.ref[inst], self.ref_t[inst], self.warm[inst] = m, t, t + 60 * S
            return
        dt = t - self.ref_t[inst]
        a = 1 - 0.5 ** (dt / self.hl)
        self.ref[inst] += a * (m - self.ref[inst])
        self.ref_t[inst] = t
        if t < self.warm[inst]:
            return
        if inst in self.entry:
            fp, t0, r0 = self.entry[inst]
            qty = self.sx.p(inst).qty
            if abs(qty) < 1e-12:
                self.entry.pop(inst)
            else:
                stop = (qty > 0 and m <= fp * (1 - self.level)) or (qty < 0 and m >= fp * (1 + self.level))
                if (stop or t - t0 > self.hold) and not any(o.tag == "wn_flat" for o in self.sx.open_orders(inst)):
                    for o in self.sx.open_orders(inst):
                        self.sx.cancel(t, o.oid)
                    self.sx.place(t, inst, -1 if qty > 0 else 1, abs(qty), None, "ioc", "wn_flat")
                return
        r = self.ref[inst]
        nr = self.net_ref.get(inst)
        if nr is None or abs(r / nr - 1) > self.level / 4:
            tick = self.meta.tick[inst]
            for side in (1, -1):
                oid = self.net[inst][side]
                if oid is not None:
                    self.sx.cancel(t, oid)
                px = fl(r * (1 - self.level), tick) if side > 0 else ce(r * (1 + self.level), tick)
                self.net[inst][side] = self.sx.place(t, inst, side, self._size(inst, px), px, "post", "wn_in")
            self.net_ref[inst] = r

    def on_fill(self, t, o, px, sz, maker):
        inst = o.inst
        if o.tag != "wn_in":
            return
        other = self.net[inst][-o.side]
        if other is not None:
            self.sx.cancel(t, other)
        self.net[inst] = {1: None, -1: None}
        self.net_ref.pop(inst, None)
        r = self.ref[inst]
        self.entry[inst] = (px, t, r)
        tick = self.meta.tick[inst]
        tp = px + self.tp_frac * (r - px)
        tp = ce(tp, tick) if o.side > 0 else fl(tp, tick)
        self.sx.place(t, inst, -o.side, abs(self.sx.p(inst).qty), tp, "post", "wn_tp")

    def on_reject(self, t, o):
        if o.tag == "wn_in" and self.net[o.inst].get(o.side) == o.oid:
            self.net[o.inst][o.side] = None
            self.net_ref.pop(o.inst, None)
        elif o.tag == "wn_tp":
            qty = self.sx.p(o.inst).qty
            if abs(qty) > 1e-12:            # price already past the target: take it now
                self.sx.place(t, o.inst, -1 if qty > 0 else 1, abs(qty), None, "ioc", "wn_flat")


class DeepQuote(Strategy):
    """Post-only orders d bp either side of the Binance-implied fair price; fills only when OKX alone is pushed that far.

    A print far from a Binance price that has not moved is a local liquidity hole (forced or clumsy flow) that should
    close; a print that follows Binance is information. After a fill: resting exit at the fair price (post-only; if it
    would cross, the market is already there, so IOC), IOC after hold_s, stop if fair moves 2d against.
    Instruments with a median spread below min_spread_bp (measured live, EMA) are skipped.
    """

    def __init__(self, name, insts, meta: Meta, d_bp=10.0, hold_s=30.0, min_spread_bp=0.0, notional=10.0):
        super().__init__(insts)
        self.name, self.meta, self.d, self.hold, self.min_sp = name, meta, d_bp / 1e4, hold_s * S, min_spread_bp
        self.notional = notional
        self.fv = FairValue()
        self.q: dict[str, dict[int, int | None]] = {i: {1: None, -1: None} for i in insts}
        self.qpx: dict[str, dict[int, float]] = {i: {} for i in insts}
        self.pos_t: dict[str, int] = {}
        self.pos_fair: dict[str, float] = {}
        self.sp: dict[str, float] = {}
        self.exiting: set[str] = set()

    def _size(self, inst, px):
        raw = self.notional / (px * self.meta.ct[inst])
        lot = self.meta.lot[inst]
        return round(max(self.meta.minsz[inst], fl(raw, lot)), 10)

    def _flat(self, t, inst, qty):
        if inst in self.exiting:
            return
        for o in self.sx.open_orders(inst):
            self.sx.cancel(t, o.oid)
        self.sx.place(t, inst, -1 if qty > 0 else 1, abs(qty), None, "ioc", "dq_flat")
        self.exiting.add(inst)

    def _update(self, t, inst):
        b, x = self.lab.books.get(inst), self.lab.xbooks.get(inst)
        fair = self.fv.fair(inst, x)
        if fair is None or b is None or math.isnan(b.bid):
            return
        qty = self.sx.p(inst).qty
        if abs(qty) > 1e-12:
            f0 = self.pos_fair.get(inst, fair)
            adverse = (qty > 0 and fair < f0 * (1 - 2 * self.d)) or (qty < 0 and fair > f0 * (1 + 2 * self.d))
            if adverse or t - self.pos_t.get(inst, t) > self.hold:
                self._flat(t, inst, qty)
            return
        self.exiting.discard(inst)
        if self.sp.get(inst, 0.0) < self.min_sp:
            for side in (1, -1):
                oid = self.q[inst][side]
                if oid is not None:
                    self.sx.cancel(t, oid)
                    self.q[inst][side] = None
            return
        tick = self.meta.tick[inst]
        for side in (1, -1):
            want = fl(fair * (1 - self.d), tick) if side > 0 else ce(fair * (1 + self.d), tick)
            if side > 0:
                want = min(want, b.ask - tick)          # stay passive
            else:
                want = max(want, b.bid + tick)
            oid = self.q[inst][side]
            live = oid is not None and oid in self.sx.book.get(inst, {})
            cur = self.qpx[inst].get(side)
            if live and cur is not None and abs(want - cur) < max(tick * 0.5, fair * self.d / 4):
                continue
            if live:
                self.sx.cancel(t, oid)
            self.q[inst][side] = self.sx.place(t, inst, side, self._size(inst, want), want, "post", "dq_in")
            self.qpx[inst][side] = want

    def on_book(self, t, inst, b):
        self.fv.update(t, inst, b, self.lab.xbooks.get(inst))
        sp = (b.ask - b.bid) / b.mid * 1e4
        self.sp[inst] = sp if inst not in self.sp else self.sp[inst] + 0.001 * (sp - self.sp[inst])
        self._update(t, inst)

    def on_xbook(self, t, inst, b):
        self.fv.update(t, inst, self.lab.books.get(inst), b)
        self._update(t, inst)

    def on_fill(self, t, o, px, sz, maker):
        inst = o.inst
        if o.tag != "dq_in":
            return
        other = self.q[inst][-o.side]
        if other is not None:
            self.sx.cancel(t, other)
        self.q[inst] = {1: None, -1: None}
        fair = self.fv.fair(inst, self.lab.xbooks.get(inst)) or px
        self.pos_t[inst], self.pos_fair[inst] = t, fair
        tick = self.meta.tick[inst]
        tp = fl(fair, tick) if o.side > 0 else ce(fair, tick)
        self.sx.place(t, inst, -o.side, abs(self.sx.p(inst).qty), tp, "post", "dq_tp")

    def on_reject(self, t, o):
        if o.tag == "dq_in" and self.q[o.inst].get(o.side) == o.oid:
            self.q[o.inst][o.side] = None
        elif o.tag == "dq_tp":
            qty = self.sx.p(o.inst).qty
            if abs(qty) > 1e-12:
                self._flat(t, o.inst, qty)

    def on_timer(self, t):
        for inst in self.insts:
            qty = self.sx.p(inst).qty
            if abs(qty) > 1e-12 and t - self.pos_t.get(inst, t) > self.hold:
                self._flat(t, inst, qty)


class FundingPayer(Strategy):
    """After a settlement with |rate| >= min_abs, take the side that paid funding (rate < 0: short, > 0: long).

    Why: holders of the receiving side stayed through the settlement only to collect, and close right after it; the
    paying side left before it and comes back after. Both push the price against the receiving side in the minutes
    after the settlement (3 months of OKX history: about -55 bp in the first minute when |rate| >= 0.3%). Entering
    after the settlement pays no funding. Entry: IOC at the touch with a cap of cap_bp; exit: IOC after hold_s.
    """

    def __init__(self, name, insts, meta: Meta, min_abs=0.001, delay_s=0.2, hold_s=60.0, cap_bp=30.0, notional=10.0):
        super().__init__(insts)
        self.name, self.meta, self.min_abs = name, meta, min_abs
        self.delay, self.hold, self.cap, self.notional = int(delay_s * S), int(hold_s * S), cap_bp / 1e4, notional
        self.todo: dict[str, tuple[int, int]] = {}         # inst -> (entry time ns, side)
        self.exit_at: dict[str, int] = {}

    def _size(self, inst, px):
        raw = self.notional / (px * self.meta.ct[inst])
        return round(max(self.meta.minsz[inst], fl(raw, self.meta.lot[inst])), 10)

    def on_settled(self, t, inst, rate, t_settle_ms):
        if abs(rate) >= self.min_abs and abs(self.sx.p(inst).qty) < 1e-12:
            self.todo[inst] = (t_settle_ms * 1_000_000 + self.delay, 1 if rate > 0 else -1)
            if self.delay == 0:                              # flow-mode settlement: act on the burst itself
                self._act(t, inst)

    def _act(self, t, inst):
        job = self.todo.get(inst)
        if job is not None and t >= job[0]:
            del self.todo[inst]
            b = self.lab.books.get(inst)
            if b is None or math.isnan(b.bid):
                return
            side = job[1]
            px = b.ask * (1 + self.cap) if side > 0 else b.bid * (1 - self.cap)
            self.sx.place(t, inst, side, self._size(inst, b.mid), px, "ioc", "fp_in")
        ex = self.exit_at.get(inst)
        if ex is not None and t >= ex:
            del self.exit_at[inst]
            qty = self.sx.p(inst).qty
            if abs(qty) > 1e-12:
                self.sx.place(t, inst, -1 if qty > 0 else 1, abs(qty), None, "ioc", "fp_out")

    def on_fill(self, t, o, px, sz, maker):
        if o.tag == "fp_in" and o.inst not in self.exit_at:
            self.exit_at[o.inst] = t + self.hold
        elif o.tag == "fp_out":
            qty = self.sx.p(o.inst).qty
            if abs(qty) > 1e-12:                           # partial: try again next tick
                self.exit_at[o.inst] = t

    def on_book(self, t, inst, b):
        if inst in self.todo or inst in self.exit_at:
            self._act(t, inst)

    def on_timer(self, t):
        for inst in list(self.todo) + list(self.exit_at):
            self._act(t, inst)


class FundingReceiver(Strategy):
    """Take the side that RECEIVES funding lead_s before a settlement with |rate| >= min_abs, collect it, and close
    exit_s after the settlement. Why: the history shows the price drifting toward the receiving side in the minutes
    before (payers leaving) and funding of 0.1-1% per settlement on these coins; the risk is the drop right after.
    """

    def __init__(self, name, insts, meta: Meta, min_abs=0.001, lead_s=300.0, exit_s=0.5, cap_bp=30.0, notional=10.0):
        super().__init__(insts)
        self.name, self.meta, self.min_abs = name, meta, min_abs
        self.lead, self.exit, self.cap, self.notional = int(lead_s * S), int(exit_s * S), cap_bp / 1e4, notional
        self.next: dict[str, tuple[float, int]] = {}        # inst -> (rate, settlement ns)
        self.done: dict[str, int] = {}                       # inst -> settlement ns already entered for
        self.exit_at: dict[str, int] = {}

    def _size(self, inst, px):
        raw = self.notional / (px * self.meta.ct[inst])
        return round(max(self.meta.minsz[inst], fl(raw, self.meta.lot[inst])), 10)

    def on_funding(self, t, inst, rate, t_settle_ms, t_next_ms):
        self.next[inst] = (rate, t_settle_ms * 1_000_000)

    def on_settled(self, t, inst, rate, t_settle_ms):
        if abs(self.sx.p(inst).qty) > 1e-12:
            self.exit_at[inst] = t_settle_ms * 1_000_000 + self.exit
            if self.exit == 0:                               # flow-mode settlement: leave on the burst itself
                qty = self.sx.p(inst).qty
                self.sx.place(t, inst, -1 if qty > 0 else 1, abs(qty), None, "ioc", "fr_out")
                self.exit_at[inst] = t + S

    def on_timer(self, t):
        for inst, (rate, ts) in self.next.items():
            if (abs(rate) >= self.min_abs and ts - self.lead <= t < min(ts - self.lead + 30 * S, ts)
                    and self.done.get(inst) != ts and abs(self.sx.p(inst).qty) < 1e-12):
                b = self.lab.books.get(inst)
                if b is None or math.isnan(b.bid):
                    continue
                side = -1 if rate > 0 else 1                 # rate > 0: longs pay, shorts receive
                px = b.ask * (1 + self.cap) if side > 0 else b.bid * (1 - self.cap)
                self.sx.place(t, inst, side, self._size(inst, b.mid), px, "ioc", "fr_in")
                self.done[inst] = ts
        for inst, ex in list(self.exit_at.items()):
            if t >= ex:
                qty = self.sx.p(inst).qty
                if abs(qty) > 1e-12:
                    self.sx.place(t, inst, -1 if qty > 0 else 1, abs(qty), None, "ioc", "fr_out")
                    self.exit_at[inst] = t + S              # re-check in a second (partial fills)
                else:
                    del self.exit_at[inst]


class FundingWindow(Strategy):
    """Hold one side only inside a window BEFORE a settlement with |rate| >= min_abs, flat before it: no funding
    either way, whatever OKX's snapshot rule. side="recv": the receiving side (rate > 0: short); "pay": the paying side.
    Why (3 months, 77 perps, |rate| >= 0.3%, receiver-signed minute returns): T-5..T-1 min +27.1 +- 7.4 bp (median
    +10.8, halves +33 / +21); T-1 min..T -19.8 +- 3.3 bp (win 36%, halves -14 / -26, without the top 3 coins -29.5).
    Entry IOC capped cap_bp through the touch at T + start_s; exit IOC at T + end_s (< 0), retried until flat.
    """

    def __init__(self, name, insts, meta: Meta, side="pay", min_abs=0.003, start_s=-60.0, end_s=-1.0, cap_bp=30.0,
                 notional=10.0):
        super().__init__(insts)
        assert side in ("pay", "recv") and start_s < end_s < 0
        self.name, self.meta, self.side, self.min_abs = name, meta, side, min_abs
        self.start, self.end, self.cap, self.notional = int(start_s * S), int(end_s * S), cap_bp / 1e4, notional
        self.next: dict[str, tuple[float, int]] = {}
        self.done: dict[str, int] = {}
        self.exit_at: dict[str, int] = {}

    def _size(self, inst, px):
        raw = self.notional / (px * self.meta.ct[inst])
        return round(max(self.meta.minsz[inst], fl(raw, self.meta.lot[inst])), 10)

    def on_funding(self, t, inst, rate, t_settle_ms, t_next_ms):
        self.next[inst] = (rate, t_settle_ms * 1_000_000)

    def on_timer(self, t):
        for inst, (rate, ts) in self.next.items():
            if (abs(rate) >= self.min_abs and ts + self.start <= t < min(ts + self.start + 30 * S, ts + self.end)
                    and self.done.get(inst) != ts and abs(self.sx.p(inst).qty) < 1e-12):
                b = self.lab.books.get(inst)
                if b is None or math.isnan(b.bid):
                    continue
                pay = 1 if rate > 0 else -1                  # rate > 0: longs pay
                side = pay if self.side == "pay" else -pay
                px = b.ask * (1 + self.cap) if side > 0 else b.bid * (1 - self.cap)
                self.sx.place(t, inst, side, self._size(inst, b.mid), px, "ioc", "fw_in")
                self.done[inst] = ts
                self.exit_at[inst] = ts + self.end
        for inst, ex in list(self.exit_at.items()):
            if t >= ex:
                qty = self.sx.p(inst).qty
                if abs(qty) > 1e-12:
                    if not any(o.tag == "fw_out" for o in self.sx.open_orders(inst)):
                        self.sx.place(t, inst, -1 if qty > 0 else 1, abs(qty), None, "ioc", "fw_out")
                elif not self.sx.open_orders(inst):
                    del self.exit_at[inst]


class BinanceFade(Strategy):
    """A Binance settlement with min_abs <= |Binance rate| < max_abs at a time when OKX does not settle that coin.
    side="recv" (fade): at T + delay_s take on OKX the side that RECEIVED funding on Binance (rate < 0: long);
    side="pay" (follow): the side that paid. IOC capped cap_bp through the touch; exit IOC at T + exit_s, retried
    until flat.
    Why (study_funding_bn_ticks.py, exploration, OKX and Binance ticks 2026-09-20 .. 12-18, |rate| >= 0.3%, 38 events,
    7 coins, 16 coin-days, payer-signed bp): OKX follows Binance's settlement move for about half a second (+37 at
    T+0.5 s, t 7.5; +1 at T+0.1 s), then gives it back. Receiver side T+1 s -> T+60 s: +52.6 gross, t 3.6 (3.35 by
    coin-day), win 79%; lab coins +51.7 (n 26), other coins +54.6 (n 12). 0.2-0.3%: about 0. Payer side T+0.1 s ->
    T+0.5 s: about +26 (lab coins) / +26 (others) from the path, never traded as such.
    """

    def __init__(self, name, insts, meta: Meta, side="recv", min_abs=0.003, max_abs=1.0, delay_s=1.0, exit_s=60.0,
                 cap_bp=30.0, notional=10.0):
        super().__init__(insts)
        assert side in ("recv", "pay") and 0 <= delay_s < exit_s
        self.name, self.meta, self.side, self.min_abs, self.max_abs = name, meta, side, min_abs, max_abs
        self.delay, self.exit, self.cap, self.notional = int(delay_s * S), int(exit_s * S), cap_bp / 1e4, notional
        self.sched: dict[str, dict[int, float]] = {}       # inst -> {Binance settlement ms: last rate pushed for it}
        self.okx_t: dict[str, set[int]] = {}                # inst -> OKX settlement times seen (ms)
        self.done: set[tuple[str, int]] = set()
        self.exit_at: dict[str, int] = {}

    def _size(self, inst, px):
        raw = self.notional / (px * self.meta.ct[inst])
        return round(max(self.meta.minsz[inst], fl(raw, self.meta.lot[inst])), 10)

    def on_bfunding(self, t, inst, rate, t_settle_ms):
        if t < t_settle_ms * 1_000_000:                      # a push after T is for the next settlement already
            self.sched.setdefault(inst, {})[t_settle_ms] = rate

    def on_funding(self, t, inst, rate, t_settle_ms, t_next_ms):
        self.okx_t.setdefault(inst, set()).add(t_settle_ms)

    def on_settled(self, t, inst, rate, t_settle_ms):
        self.okx_t.setdefault(inst, set()).add(t_settle_ms)

    def _check(self, t, inst):
        sch = self.sched.get(inst)
        if sch:
            for T_ms, rate in list(sch.items()):
                T = T_ms * 1_000_000
                if t < T + self.delay:
                    continue
                del sch[T_ms]
                if t >= T + self.delay + 5 * S or (inst, T_ms) in self.done:
                    continue                                 # too late (feed gap) or already handled
                self.done.add((inst, T_ms))
                if not (self.min_abs <= abs(rate) < self.max_abs):
                    continue
                if any(abs(o - T_ms) < 5_000 for o in self.okx_t.get(inst, ())):
                    continue                                 # OKX settles too: not a Binance-only settlement
                if abs(self.sx.p(inst).qty) > 1e-12 or inst in self.exit_at:
                    continue
                b = self.lab.books.get(inst)
                if b is None or math.isnan(b.bid):
                    continue
                pay = 1 if rate > 0 else -1                  # rate > 0: longs pay
                side = -pay if self.side == "recv" else pay
                px = b.ask * (1 + self.cap) if side > 0 else b.bid * (1 - self.cap)
                self.sx.place(t, inst, side, self._size(inst, b.mid), px, "ioc", "bf_in")
                self.exit_at[inst] = T + self.exit
        ex = self.exit_at.get(inst)
        if ex is not None and t >= ex:
            qty = self.sx.p(inst).qty
            if abs(qty) > 1e-12:
                if not any(o.tag == "bf_out" for o in self.sx.open_orders(inst)):
                    self.sx.place(t, inst, -1 if qty > 0 else 1, abs(qty), None, "ioc", "bf_out")
            elif not self.sx.open_orders(inst):
                del self.exit_at[inst]

    def on_book(self, t, inst, b):
        if inst in self.sched or inst in self.exit_at:
            self._check(t, inst)

    def on_timer(self, t):
        for inst in set(self.sched) | set(self.exit_at):
            self._check(t, inst)


def batch1(meta: Meta, alts: list[str], controls: list[str]) -> list[Strategy]:
    allx = controls + alts
    return [
        MM("mm_join", allx, meta, mode="join"),
        MM("mm_improve4", allx, meta, mode="improve", min_spread_bp=4.0),
        MM("mmx_join", allx, meta, mode="join", guard_edge_bp=0.5),
        MM("mmx_improve4", allx, meta, mode="improve", min_spread_bp=4.0, guard_edge_bp=0.5),
        LeadLag("ll_15_maker", allx, meta, gap_bp=15.0, exit="maker"),
        LeadLag("ll_30_taker", allx, meta, gap_bp=30.0, exit="taker", hold_ms=1000),
        LiqCatch("liq_0.3", allx, meta, x=0.003, y=0.003, z=0.006),
        LiqCatch("liq_1.0", allx, meta, x=0.01, y=0.008, z=0.02),
        WickNet("wn_3", allx, meta, level=0.03),
        WickNet("wn_6", allx, meta, level=0.06),
        WickNet("wn_10", allx, meta, level=0.10),
    ]


def explore_dq(meta: Meta, alts: list[str], controls: list[str]) -> list[Strategy]:
    """Replay-only grid (exploration): depth x hold x spread filter."""
    out = []
    for d in (5, 10, 20, 35):
        for h in (5, 30):
            for sp in (0, 5):
                out.append(DeepQuote(f"dq_d{d}_h{h}_s{sp}", alts, meta, d_bp=d, hold_s=h, min_spread_bp=sp))
    return out


def batch2(meta: Meta, alts: list[str], controls: list[str]) -> list[Strategy]:
    """Registered 2026-12-18 before the 20:00 UTC settlements (research/2026-12-19_毫秒实验室_第二批登记.md)."""
    allx = controls + alts
    keep = [s for s in batch1(meta, alts, controls) if not s.name.startswith(("mm_", "mmx_"))]
    return keep + [
        FundingPayer("fp_030_d0.2_h60", allx, meta, min_abs=0.003, delay_s=0.2, hold_s=60),
        FundingPayer("fp_010_d0.2_h60", allx, meta, min_abs=0.001, delay_s=0.2, hold_s=60),
        FundingPayer("fp_010_d0.2_h180", allx, meta, min_abs=0.001, delay_s=0.2, hold_s=180),
        FundingPayer("fp_010_d2_h60", allx, meta, min_abs=0.001, delay_s=2.0, hold_s=60),
        FundingReceiver("fr_030_l300", allx, meta, min_abs=0.003, lead_s=300),
        FundingReceiver("fr_010_l300", allx, meta, min_abs=0.001, lead_s=300),
        FundingReceiver("fr_010_l60", allx, meta, min_abs=0.001, lead_s=60),
        # added after the 1-second study (most of the first-minute move happens in the first second): be early
        FundingPayer("fp_030_d0.05_h60", allx, meta, min_abs=0.003, delay_s=0.05, hold_s=60),
        FundingPayer("fp_010_d0.05_h60", allx, meta, min_abs=0.001, delay_s=0.05, hold_s=60),
        FundingPayer("fp_030_d0.05_h300", allx, meta, min_abs=0.003, delay_s=0.05, hold_s=300),
        FundingReceiver("fr_030_l300_x0.05", allx, meta, min_abs=0.003, lead_s=300, exit_s=0.05),
        FundingReceiver("fr_010_l300_x0.05", allx, meta, min_abs=0.001, lead_s=300, exit_s=0.05),
    ]


def batch3(meta: Meta, alts: list[str], controls: list[str]) -> list[Strategy]:
    """Funding flows without depending on OKX's snapshot instant: run in a lab whose settlements charge positions when
    the contract was evidently processed (snapshot="flow"), so a payer entering before that pays and a receiver
    leaving before that forfeits."""
    allx = controls + alts
    return [
        FundingPayer("fs_030_h60", allx, meta, min_abs=0.003, delay_s=0.0, hold_s=60),
        FundingPayer("fs_030_h300", allx, meta, min_abs=0.003, delay_s=0.0, hold_s=300),
        FundingPayer("fs_010_h60", allx, meta, min_abs=0.001, delay_s=0.0, hold_s=60),
        FundingPayer("fs2_030_h60", allx, meta, min_abs=0.003, delay_s=2.0, hold_s=60),
        FundingReceiver("frs_030_l300", allx, meta, min_abs=0.003, lead_s=300, exit_s=0.0),
        FundingReceiver("frs_030_l10", allx, meta, min_abs=0.003, lead_s=10, exit_s=0.0),
        FundingWindow("fw_recv_030_300_60", allx, meta, side="recv", min_abs=0.003, start_s=-300, end_s=-60),
        FundingWindow("fw_pay_030_60_1", allx, meta, side="pay", min_abs=0.003, start_s=-60, end_s=-1),
    ]


def batch4(meta: Meta, alts: list[str], controls: list[str]) -> list[Strategy]:
    """Binance-only settlements (research/2026-12-19_毫秒实验室_第四批登记.md). Runs on the extended universe: the 77
    lab coins plus every other OKX USDT perp with a Binance USDT-M perp of the same coin (universe_ext.json)."""
    allx = controls + alts
    return [
        BinanceFade("bf_030_d1_x60", allx, meta, side="recv", min_abs=0.003, delay_s=1.0, exit_s=60.0),
        BinanceFade("bf_030_d1_x30", allx, meta, side="recv", min_abs=0.003, delay_s=1.0, exit_s=30.0),
        BinanceFade("bf_030_d2_x60", allx, meta, side="recv", min_abs=0.003, delay_s=2.0, exit_s=60.0),
        BinanceFade("bf_020_d1_x60", allx, meta, side="recv", min_abs=0.002, max_abs=0.003, delay_s=1.0, exit_s=60.0),
        BinanceFade("bfp_030_d0.1_x0.5", allx, meta, side="pay", min_abs=0.003, delay_s=0.1, exit_s=0.5),
    ]


SNAPSHOT = {"batch3": "flow"}      # batches not listed settle at T
EXTENDED = {"batch4"}              # batches that trade the extended universe (the others keep the 77 lab coins)

BATCHES = {"batch1": batch1, "batch2": batch2, "batch3": batch3, "batch4": batch4, "explore_dq": explore_dq}
