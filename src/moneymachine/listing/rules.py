"""Pure rules of the listing follower (no I/O): which watcher records are entries, which OKX perps qualify, how much
to buy, when the day stops, and the trailing exit. Everything here is unit-tested in tests/test_listing.py.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import ROUND_DOWN, Decimal

from moneymachine.listing import config as C

PROTECTED = frozenset({"BTC", "ETH"})                 # the trend program's coins: never traded here
PROTECTED_INSTS = frozenset({"BTC-USDT-SWAP", "ETH-USDT-SWAP"})
# the same set as mslab.study_announce.STABLE (not imported: that module pulls in pandas and the research code)
STABLE = frozenset({"USDT", "USDC", "FDUSD", "PYUSD", "OUSD", "JPYC", "DAI", "USDE", "USD1", "RLUSD", "USDS", "TUSD",
                    "RWUSD"})
ENTRY_KINDS = ("up_list_krw", "up_list_tg")           # tg = CryptoListing's channel: the market is not known yet
# Other exchanges' listings through the same channel (research/2026-12-19_其他交易所上币跟随_探索.md): Bithumb KRW,
# Binance spot "Will List", Binance Futures "Will Launch ... USDT Perpetual". Entries only when a config names them.
OTHER_KINDS = ("bt_list_tg", "bn_list_spot_tg", "bn_list_perp_tg")
# The exchange a record kind belongs to. The 24 h re-entry block counts within one exchange only: Upbit listing a coin
# hours after Bithumb did still moved it (2026: BSB +9.5 % 16 min after, DOS +5.0 % 1.2 h after, RE +13.4 % 6 h after).
FAMILY = {"up_list_krw": "upbit", "up_list_other": "upbit", "up_list_tg": "upbit", "bt_list_tg": "bithumb",
          "bn_list_spot_tg": "binance_spot", "bn_list_perp_tg": "binance_perp"}
UPBIT_MEMORY_S = 7 * 86_400     # an Upbit listing notice keeps its coins off the other exchanges' entries this long


def family(kind: str | None) -> str:
    return FAMILY.get(kind or "", "upbit")
LISTING_KINDS = ("up_list_krw", "up_list_other", "up_list_tg")
PAREN = re.compile(r"\(([A-Z0-9]{2,15})\)")
DAY_MS = 86_400_000
BACKSTOP_EXTRA = 0.02                                 # the exchange-side trailing stop sits this much wider
# Sizing assumes the market-IOC entry may fill up to 3% above the quote it was sized on (OKX's price-limit band on the
# candidate perps was 1.0-2.6% above the last price on 2026-12-19), so the caps hold on what actually fills.
PX_CUSHION = Decimal("0.03")


def classify_upbit(title: str) -> tuple[str, list[str]] | None:
    """The listing kinds of mslab.study_announce.classify('upbit', title), with the same precedence (a delisting or
    caution title is never a listing). tests/test_listing.py checks that the two agree."""
    if "거래지원 종료" in title or "유의 종목" in title or "유의 촉구" in title:
        return None
    if "신규 거래지원" not in title and "디지털 자산 추가" not in title:
        return None
    other = ("BTC" in title or "USDT 마켓" in title) and "KRW" not in title and "원화" not in title
    return ("up_list_other" if other else "up_list_krw"), PAREN.findall(title)


@dataclass(frozen=True)
class Record:
    """One line of the watcher's seen.jsonl, as the follower reads it."""
    rid: str
    key: str                 # source: up_trade (Upbit's notice list), clwtg (Telegram channel), clw, pk, ...
    kind: str | None
    coins: tuple[str, ...]
    seen_ms: float           # the watcher's local receive time
    first: bool              # first source to report this coin set (the watcher's first_of_keys)
    title: str
    stated_ms: float | None  # Upbit's own publication time (polling records)
    detected_ms: float | None  # the relay's detection time (relay / channel records)

    @property
    def coinset(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.coins)))

    @property
    def detect_delay_s(self) -> float | None:
        ref = self.stated_ms if self.stated_ms is not None else self.detected_ms
        return None if ref is None else (self.seen_ms - ref) / 1000


def parse_seen(r: dict) -> Record | None:
    if not isinstance(r, dict) or r.get("type") == "update":
        return None
    try:
        seen = float(r["seen_ms"])
    except (KeyError, TypeError, ValueError):
        return None
    title = str(r.get("title") or "")
    kind, coins = r.get("kind"), list(r.get("coins") or [])
    if kind is None:
        # a polling record that another source beat had no kind / coins before the watcher fix of 2026-12-19
        k = classify_upbit(title)
        if k:
            kind, coins = k[0], coins or k[1]
    clean = tuple(dict.fromkeys(c.strip().upper() for c in coins if isinstance(c, str) and c.strip() and "*" not in c))
    det = r.get("feed_detected_ms")
    if det is None and r.get("feed_detected_us"):
        det = float(r["feed_detected_us"]) / 1000
    try:
        stated = float(r["stated_ms"]) if r.get("stated_ms") is not None else None
        det = float(det) if det is not None else None
    except (TypeError, ValueError):
        stated, det = None, None
    return Record(str(r.get("id")), str(r.get("key") or ""), kind, clean, seen, bool(r.get("first_of_keys")), title,
                  stated, det)


# ── the tradable perps ──────────────────────────────────────────────────────
@dataclass(frozen=True)
class Spec:
    inst: str
    coin: str
    ct: Decimal              # coins per contract
    lot: Decimal
    min_sz: Decimal
    max_lever: int
    max_mkt_sz: Decimal      # largest market order in contracts (0 = unknown)


def build_universe(instruments: list[dict], upbit_markets: list[dict]) -> dict[str, Spec]:
    """coin -> Spec for OKX USDT-margined crypto perps whose coin has no Upbit KRW market yet.

    Left out: BTC / ETH, stablecoins, coins already on Upbit KRW, perps that are not live, pre-market perps, and every
    non-crypto perp (OKX instCategory 3 = stocks, 4 = commodities: 266 of the 378 candidates on 2026-12-19, and their
    tickers can collide with a coin's)."""
    krw = {str(m.get("market", ""))[4:] for m in upbit_markets if str(m.get("market", "")).startswith("KRW-")}
    out: dict[str, Spec] = {}
    for d in instruments:
        inst = str(d.get("instId", ""))
        coin = inst.split("-")[0]
        if not inst.endswith("-USDT-SWAP") or d.get("state") != "live" or str(d.get("instCategory")) != "1":
            continue
        if (d.get("ruleType") or "normal") != "normal":
            continue
        if d.get("ctType") != "linear" or d.get("settleCcy") != "USDT" or d.get("ctValCcy") != coin:
            continue
        if coin in PROTECTED or coin in STABLE or coin in krw:
            continue
        try:
            if Decimal(str(d.get("ctMult") or "1")) != 1:
                continue
            spec = Spec(inst, coin, Decimal(str(d["ctVal"])), Decimal(str(d["lotSz"])), Decimal(str(d["minSz"])),
                        int(float(d.get("lever") or 0)), Decimal(str(d.get("maxMktSz") or "0")))
        except (KeyError, ArithmeticError, ValueError, TypeError):
            continue
        if spec.ct > 0 and spec.lot > 0 and spec.min_sz > 0 and spec.max_lever >= 1:
            out[coin] = spec
    return out


# ── sizing ─────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Leg:
    spec: Spec
    lever: int
    px: Decimal              # the quote it was sized on
    sz: Decimal              # contracts
    notional: float          # sz × ct × px, USDT (expected)
    margin: float            # notional / lever (expected)
    notional_max: float      # at px × (1 + PX_CUSHION): what the caps are checked on
    margin_max: float


@dataclass(frozen=True)
class Plan:
    legs: tuple[Leg, ...]
    target: float            # exposure × E after the notional cap, USDT
    scale: float             # 1 = not shrunk
    notes: tuple[str, ...]

    @property
    def notional(self) -> float:
        return sum(x.notional for x in self.legs)

    @property
    def margin(self) -> float:
        return sum(x.margin for x in self.legs)

    @property
    def notional_max(self) -> float:
        return sum(x.notional_max for x in self.legs)

    @property
    def margin_max(self) -> float:
        return sum(x.margin_max for x in self.legs)


def lever_for(spec: Spec, iso_lever: int) -> int:
    return max(1, min(int(iso_lever), C.MAX_ISO_LEVER, spec.max_lever))


def size_event(specs: list[Spec], prices: dict[str, Decimal], equity: float, avail_eq: float, *, exposure: float,
               iso_lever: int, margin_buffer: float) -> Plan:
    """Notional exposure × E (≤ MAX_EVENT_NOTIONAL) split equally over the perps; isolated leverage per perp
    min(iso_lever, its maximum); if the margin does not fit in min(MAX_EVENT_MARGIN, availEq − margin_buffer) every
    leg shrinks by the same factor. Contracts are sized at the quote × (1 + PX_CUSHION) and round down to the lot, so
    the caps hold for fills up to 3% above the quote; a leg below the minimum order is dropped."""
    if not specs:
        return Plan((), 0.0, 0.0, ("no tradable perp",))
    target = min(min(float(exposure), C.MAX_EXPOSURE) * max(float(equity), 0.0), C.MAX_EVENT_NOTIONAL)
    if target <= 0:
        return Plan((), 0.0, 0.0, (f"equity {equity:.2f}: nothing to size",))
    per = target / len(specs)
    levers = {s.inst: lever_for(s, iso_lever) for s in specs}
    margin = sum(per / levers[s.inst] for s in specs)
    room = min(C.MAX_EVENT_MARGIN, float(avail_eq) - float(margin_buffer))
    if room <= 0:
        return Plan((), target, 0.0, (f"no free margin: availEq {avail_eq:.2f} − buffer {margin_buffer:g} ≤ 0",))
    notes: list[str] = []
    scale = 1.0
    if margin > room:
        scale = room / margin
        notes.append(f"shrunk to {scale:.1%}: margin {margin:.2f} USDT > room {room:.2f} "
                     f"(availEq {avail_eq:.2f} − {margin_buffer:g}, cap {C.MAX_EVENT_MARGIN:g})")
    legs: list[Leg] = []
    for s in specs:
        px = prices.get(s.inst)
        if px is None or px <= 0:
            notes.append(f"{s.inst}: no price")
            continue
        want = Decimal(str(per * scale))
        top_px = px * (1 + PX_CUSHION)
        sz = (want / (s.ct * top_px) / s.lot).to_integral_value(ROUND_DOWN) * s.lot
        if s.max_mkt_sz > 0 and sz > s.max_mkt_sz:
            sz = (s.max_mkt_sz / s.lot).to_integral_value(ROUND_DOWN) * s.lot
            notes.append(f"{s.inst}: capped at OKX's largest market order, {s.max_mkt_sz} contracts")
        if sz < s.min_sz:
            notes.append(f"{s.inst}: {float(want):.2f} USDT is below one minimum order "
                         f"({float(s.min_sz * s.ct * top_px):.2f} USDT)")
            continue
        lv = levers[s.inst]
        notional, top = float(sz * s.ct * px), float(sz * s.ct * top_px)
        legs.append(Leg(s, lv, px, sz, notional, notional / lv, top, top / lv))
    plan = Plan(tuple(legs), target, scale, tuple(notes))
    # the hard caps once more, on the upper bound of what will fill (rounding only ever goes down, so this never fires
    # unless the code above is broken; not an assert, which python -O would drop)
    if plan.notional_max > C.MAX_EVENT_NOTIONAL + 1e-6 or plan.margin_max > C.MAX_EVENT_MARGIN + 1e-6 \
            or plan.margin_max > float(avail_eq) - float(margin_buffer) + 1e-6:
        raise RuntimeError(f"sizing broke a hard cap: notional {plan.notional_max:.2f}, margin {plan.margin_max:.2f}")
    return plan


# ── daily stop, trailing exit ───────────────────────────────────────────────
def day_of(ms: float) -> int:
    return int(ms // DAY_MS)


def daily_stopped(realized_today: float, day_start_equity: float, frac: float) -> bool:
    """True once the UTC day's realised loss reaches frac (≤ MAX_DAILY_STOP) of the day's starting equity."""
    f = min(float(frac), C.MAX_DAILY_STOP)
    return day_start_equity > 0 and realized_today <= -f * day_start_equity


def backstop_ratio(trail: float) -> float:
    """callbackRatio of the exchange-side trailing stop: trail + 2 points (0.05 for the default 0.03)."""
    return round(min(max(float(trail), C.TRAIL_RANGE[0]), C.TRAIL_RANGE[1]) + BACKSTOP_EXTRA, 4)


class Trail:
    """Exit once a trade prints ``width`` below the highest trade since the entry fill (exchange time)."""

    def __init__(self, width: float, entry_px: float, since_ms: float, high: float | None = None):
        if not C.TRAIL_RANGE[0] <= width <= C.TRAIL_RANGE[1]:
            raise ValueError(f"trail width {width} outside {C.TRAIL_RANGE}")
        self.width, self.since_ms = float(width), float(since_ms)
        self.high = max(float(entry_px), float(high or 0.0))

    @property
    def stop(self) -> float:
        return self.high * (1 - self.width)

    def on_trade(self, px: float, ts_ms: float) -> bool:
        if ts_ms < self.since_ms:
            return False
        if px > self.high:
            self.high = px
        return px <= self.stop


_B36 = "0123456789abcdefghijklmnopqrstuvwxyz"


def cl_id(prefix: str, tag: str, now_ms: int, n: int) -> str:
    """Client order id: letters and digits only, at most 32 (OKX's rule)."""
    x, s = int(now_ms), ""
    while x:
        x, r = divmod(x, 36)
        s = _B36[r] + s
    out = f"{prefix}{tag}{s or '0'}{n}"
    if not (out.isalnum() and len(out) <= 32):
        raise ValueError(f"bad client order id {out!r}")
    return out
