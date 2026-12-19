"""The listing follower's ledger: three append-only JSON-lines files under the run's root.

  events.jsonl  decisions and everything noteworthy: signal, enter, skip (with the reason), shrink, confirm,
                day_start, account, leverage, reconcile, backstop_*, alert, halt
  orders.jsonl  every order request and its result: entry_sent / entry_fill, exit_sent / exit_error, with client ids,
                sizes, prices, fees and the timings (watcher seen -> read -> sent -> acknowledged -> final)
  trades.jsonl  one line when a position opens ("open"), when its exchange-side backstop is placed ("backstop"),
                and when it closes ("close", with the realised PnL in USDT after fees)

The state the follower needs after a restart (open positions, coin sets already traded, today's events and realised
PnL, the day's starting equity) is rebuilt from these files by ``View``.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from moneymachine.listing.rules import DAY_MS, day_of, family


class Ledger:
    def __init__(self, root: Path | str, clock=time.time):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.clock = clock

    def _write(self, name: str, rec: dict, sync: bool) -> dict:
        rec = {"ts": round(self.clock(), 3), **rec}
        with open(self.root / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            if sync:                        # orders and trades must survive a crash right after they are written
                f.flush()
                os.fsync(f.fileno())
        return rec

    def event(self, kind: str, **kw) -> dict:
        return self._write("events.jsonl", {"kind": kind, **kw}, False)

    def order(self, kind: str, **kw) -> dict:
        return self._write("orders.jsonl", {"kind": kind, **kw}, True)

    def trade(self, type_: str, **kw) -> dict:
        return self._write("trades.jsonl", {"type": type_, **kw}, True)

    def rows(self, name: str) -> list[dict]:
        p = self.root / name
        if not p.exists():
            return []
        out = []
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue                    # a line cut by a crash
        return out


@dataclass
class View:
    """What the ledger says now."""
    open: dict[str, dict] = field(default_factory=dict)          # inst -> the "open" row (+ "algo_ids", "high")
    closed: list[dict] = field(default_factory=list)              # "close" rows
    coinsets: dict[tuple, float] = field(default_factory=dict)    # (exchange family, coin set) -> last enter time (s)
    traded: dict[str, float] = field(default_factory=dict)        # inst -> last entry order time (s)
    traded_fam: dict[tuple, float] = field(default_factory=dict)  # (inst, exchange family) -> last entry order time
    pending: dict[str, dict] = field(default_factory=dict)        # inst -> entry_sent row with no open/close after it
    events_by_day: dict[int, int] = field(default_factory=dict)   # UTC day -> events entered
    realized_by_day: dict[int, float] = field(default_factory=dict)
    day_start: dict[int, float] = field(default_factory=dict)     # UTC day -> starting equity

    @classmethod
    def of(cls, L: Ledger) -> "View":
        v = cls()
        for e in L.rows("events.jsonl"):
            if e.get("kind") == "enter":
                v.coinsets[(family(e.get("rec_kind")), tuple(e.get("coinset") or ()))] = float(e["ts"])
                d = day_of(float(e["ts"]) * 1000)
                v.events_by_day[d] = v.events_by_day.get(d, 0) + 1
            elif e.get("kind") == "day_start" and e.get("day") is not None:
                v.day_start.setdefault(int(e["day"]), float(e.get("equity") or 0.0))
        for o in L.rows("orders.jsonl"):
            if o.get("kind") == "entry_sent":
                v.traded[o["inst"]] = float(o["ts"])
                v.traded_fam[(o["inst"], o.get("fam") or "upbit")] = float(o["ts"])     # rows before 12-19: Upbit
                v.pending[o["inst"]] = o
            elif o.get("kind") == "entry_fill" and float(o.get("fill_sz") or 0) == 0 \
                    and v.pending.get(o.get("inst"), {}).get("cl") == o.get("cl"):
                v.pending.pop(o["inst"], None)          # nothing filled: no position can come from it
        for t in L.rows("trades.jsonl"):
            inst = t.get("inst")
            if t.get("type") == "open":
                v.open[inst] = {**t, "algo_ids": list(t.get("algo_ids") or [])}
                v.pending.pop(inst, None)
            elif t.get("type") == "backstop" and inst in v.open and t.get("tid") == v.open[inst].get("tid"):
                v.open[inst]["algo_ids"].append(t.get("algo_id"))
            elif t.get("type") == "backstop_cancelled" and inst in v.open and t.get("tid") == v.open[inst].get("tid"):
                gone = set(t.get("algo_ids") or [])
                v.open[inst]["algo_ids"] = [a for a in v.open[inst]["algo_ids"] if a not in gone]
            elif t.get("type") == "high" and inst in v.open and t.get("tid") == v.open[inst].get("tid"):
                v.open[inst]["high"] = max(float(v.open[inst].get("high") or 0.0), float(t.get("high") or 0.0))
            elif t.get("type") == "close":
                if inst in v.open and t.get("tid") == v.open[inst].get("tid"):
                    del v.open[inst]
                v.pending.pop(inst, None)
                v.closed.append(t)
                d = day_of(float(t["ts"]) * 1000)
                v.realized_by_day[d] = v.realized_by_day.get(d, 0.0) + float(t.get("pnl") or 0.0)
        return v

    def realized_total(self) -> float:
        return sum(self.realized_by_day.values())

    def recent_coinset(self, coinset: tuple, now_s: float, within_s: float = DAY_MS / 1000, fam: str = "upbit") -> bool:
        t = self.coinsets.get((fam, tuple(coinset)))
        return t is not None and now_s - t < within_s

    def recent_inst(self, inst: str, now_s: float, within_s: float = DAY_MS / 1000, fam: str | None = None) -> bool:
        """Entered in the last 24 h (on a notice of exchange family `fam`; None = any)."""
        t = self.traded.get(inst) if fam is None else self.traded_fam.get((inst, fam))
        return t is not None and now_s - t < within_s
