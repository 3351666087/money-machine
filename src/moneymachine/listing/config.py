"""Settings of the listing follower and the hard limits the code enforces whatever the config file says.

A config value beyond a hard limit is refused at load time (ValueError), and the sizing code applies the same limits
again at the point of use, so a wrong file or a code path that skips ``load`` cannot raise them.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

# ── hard limits (the config can lower these, never raise them) ──────────────
MAX_EXPOSURE = 5.0          # event notional ≤ 5 × E
MAX_ISO_LEVER = 10          # isolated leverage per instrument
MAX_EVENT_NOTIONAL = 300.0  # USDT per event, all instruments together
MAX_EVENT_MARGIN = 60.0     # USDT of isolated margin per event
MAX_EVENTS_DAY = 6          # entries (events) per UTC day
MAX_DAILY_STOP = 0.30       # no new entries once the day's realised loss reaches this share of the day's starting E
TRAIL_RANGE = (0.02, 0.08)  # trailing stop width
MAX_HOLD_S = 600.0          # latest exit after the entry fill


@dataclass(frozen=True)
class ListingConfig:
    name: str = "LST"                       # client order id prefix (letters and digits)
    root: Path = Path("runs/real/listing")  # ledger; paper and demo runs write to root/paper and root/demo
    ann: Path = Path("/opt/money-machine/mslab/ann")      # ann_watch output (seen.jsonl)
    rec: str = "/opt/money-machine/mslab/urec"            # upbit_rec output (events.jsonl: each coin's markets); "" = off
    exposure: float = 3.0                   # notional per event = exposure × E, split equally over the event's perps
    iso_lever: int = 10                     # isolated leverage = min(iso_lever, the instrument's maximum)
    trail: float = 0.03                     # exit after this fall from the highest trade since the entry fill
    max_hold_s: float = 600.0               # exit at the latest this long after the entry fill
    margin_buffer: float = 5.0              # the event's margin must fit in availEq − margin_buffer (else shrink)
    max_events_day: int = 6
    daily_stop: float = 0.30
    max_signal_age_s: float = 10.0          # a record read this long after the watcher saw it is not traded
    # Lateness limits (2026-12-19, research/2026-12-19_其他交易所上币跟随_探索.md): in the history the jump is mostly gone
    # soon after the notice. Via the channel, E[log] at 3x was 11.6 one second after its detection, 1.2 at 1.5 s and
    # negative from 2 s. From Upbit's stated second it was 4.2 at 3 s and −1.4 at 5 s.
    max_relay_delay_s: float = 1.5          # seen − the relay's (channel's) detection time above this: not traded
    max_stated_delay_s: float = 3.0         # seen − Upbit's stated publication second above this: not traded
    # Which record kinds open a position (rules.ENTRY_KINDS = Upbit; rules.OTHER_KINDS = other exchanges via the
    # channel), and per-kind relay lateness limits that replace max_relay_delay_s for those kinds.
    entry_kinds: tuple = ("up_list_krw", "up_list_tg")
    relay_delays: dict = field(default_factory=dict)
    retry_window_s: float = 1.5             # an entry filled below half is topped up once if still within this of 'seen'
    balance_max_age_s: float = 60.0         # sizing reads the cached balance if it is at most this old, else reads it now
    paper_equity: float = 50.0              # dry run: starting equity (plus the paper ledger's realised PnL)
    taker_fee: float = 0.0005               # dry run fills: OKX VIP0 taker
    notify: bool = True                     # push entries, exits and failures (live / demo) through the monitor's channels

    @classmethod
    def load(cls, path: str | Path) -> "ListingConfig":
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(raw) - names)
        if unknown:
            raise ValueError(f"unknown settings in {path}: {unknown}")
        kw = dict(raw)
        for k in ("root", "ann"):
            if k in kw:
                kw[k] = Path(kw[k])
        if "entry_kinds" in kw:
            kw["entry_kinds"] = tuple(kw["entry_kinds"])
        cfg = cls(**kw)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if not (self.name.isalnum() and 1 <= len(self.name) <= 6):
            raise ValueError("name must be 1-6 letters or digits (it starts every client order id)")
        if not 0 < self.exposure <= MAX_EXPOSURE:
            raise ValueError(f"exposure must be in (0, {MAX_EXPOSURE}]")
        if not (isinstance(self.iso_lever, int) and 1 <= self.iso_lever <= MAX_ISO_LEVER):
            raise ValueError(f"iso_lever must be a whole number in [1, {MAX_ISO_LEVER}]")
        if not TRAIL_RANGE[0] <= self.trail <= TRAIL_RANGE[1]:
            raise ValueError(f"trail must be in [{TRAIL_RANGE[0]}, {TRAIL_RANGE[1]}]")
        if not 10 <= self.max_hold_s <= MAX_HOLD_S:
            raise ValueError(f"max_hold_s must be in [10, {MAX_HOLD_S:g}]")
        if not (isinstance(self.max_events_day, int) and 0 <= self.max_events_day <= MAX_EVENTS_DAY):
            raise ValueError(f"max_events_day must be a whole number in [0, {MAX_EVENTS_DAY}]")
        if not 0 < self.daily_stop <= MAX_DAILY_STOP:
            raise ValueError(f"daily_stop must be in (0, {MAX_DAILY_STOP}]")
        if self.margin_buffer < 0:
            raise ValueError("margin_buffer must be ≥ 0")
        for k in ("max_signal_age_s", "max_relay_delay_s", "max_stated_delay_s", "retry_window_s", "balance_max_age_s",
                  "paper_equity"):
            if getattr(self, k) <= 0:
                raise ValueError(f"{k} must be > 0")
        if self.balance_max_age_s > 60:
            raise ValueError("balance_max_age_s must be ≤ 60")
        from moneymachine.listing.rules import ENTRY_KINDS, OTHER_KINDS

        known = set(ENTRY_KINDS) | set(OTHER_KINDS)
        if not self.entry_kinds or not set(self.entry_kinds) <= known:
            raise ValueError(f"entry_kinds must be a non-empty subset of {sorted(known)}")
        for k, v in self.relay_delays.items():
            if k not in known or not 0 < float(v) <= self.max_relay_delay_s:
                raise ValueError(f"relay_delays[{k!r}] must be a known kind and in (0, max_relay_delay_s]")
        if not 0 <= self.taker_fee < 0.01:
            raise ValueError("taker_fee must be in [0, 0.01)")
