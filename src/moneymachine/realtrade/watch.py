"""Read-only views of the trend account's ledger, for the monitor and the daily report.

Standard library only: the monitor imports this every few minutes and has to stay small. Nothing here
talks to the exchange or writes to the ledger.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from pathlib import Path

# A run writes one equity row right after it has read the account, then may work the day's orders for
# up to the service's 25-minute limit; the next run starts within 5 minutes of that. Longer than this
# without a row means runs are failing or not starting.
STALE_MIN = 40.0
KINDS = {  # ledger event kind → what the alert calls it
    "run_failed": "运行失败", "drawdown_stop": "回撤止损：已全部卖出并停机", "manual_flatten": "已按指令全部卖出并停机",
    "decision_missed": "错过了今天的决策，持仓没有变", "decision_incomplete": "今天的订单没有按时做完",
    "decision_partial": "今天的调仓没有全部完成", "cap_refused": "订单超过设定的上限，没有下单",
    "target_miss": "持仓和规则要求的不一致", "unfilled": "订单没有成交",
    "external_flow": "发现转入或转出", "foreign_order": "账户里有不是本程序下的挂单",
    "order_recovered": "补记了上次中断时的订单", "order_cancelled": "撤掉了一张来历不明的挂单", "resumed": "已手动恢复运行",
}


def label() -> str:
    """Never call a demo account real money: the same program runs both, told apart by the environment."""
    return "T1c 模拟交易账户" if os.environ.get("MM_REAL_DEMO", "") == "1" else "T1c 真钱账户"


def open_ro(root: Path) -> sqlite3.Connection | None:
    path = Path(root) / "ledger.sqlite"
    if not path.exists():
        return None
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10)
    db.row_factory = sqlite3.Row
    return db


def _kv(db: sqlite3.Connection, k: str, default=None):
    r = db.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
    return json.loads(r["v"]) if r else default


def fill_costs(orders) -> list[dict]:
    """One row per order that filled: notional in USDT and the all-in cost against the decision-time mid, in bp."""
    rows = []
    for o in orders:
        fill, px, mid = float(o["fill_sz"]), float(o["avg_px"]), float(o["decision_mid"])
        if fill <= 0:
            continue
        sign = 1 if o["side"] == "buy" else -1
        fee = -float(o["fee"]) * (px if o["fee_ccy"] == o["inst"].split("-")[0] else 1.0)
        slip, fee_bp = sign * (px / mid - 1) * 1e4, fee / (fill * px) * 1e4
        rows.append({"cl_id": o["cl_id"], "inst": o["inst"], "side": o["side"], "kind": o["kind"],
                     "notional": fill * px, "slip_bp": slip, "fee_bp": fee_bp, "cost_bp": slip + fee_bp})
    return rows


def problems(root: Path, *, now: float, since: float, enabled: bool, stale_min: float = STALE_MIN,
             name: str | None = None, key: str = "real", kinds: dict | None = None) -> list[tuple[str, str, str]]:
    """(key, level, message) for the monitor. ``enabled`` = the run timer is switched on; an account that is
    installed but not switched on is silent. ``name`` / ``key`` / ``kinds``: another account's label, alert-key
    prefix and event names (the combination trial, combo/watch.py); the defaults are this account's."""
    name = name or label()
    kinds = kinds or KINDS
    db = open_ro(root)
    if db is None:
        return [(f"{key}:ledger", "crit", f"{name} 的定时器开着，但账本 {Path(root) / 'ledger.sqlite'} 不存在")] if enabled else []
    out = []
    try:
        for r in db.execute("SELECT kind, level, msg FROM events WHERE ts>? AND level IN ('crit','warn') ORDER BY id", (since,)):
            # numbers out of the key: the same failure with a new order id or amount is the same problem
            digest = hashlib.sha1(re.sub(r"\d+", "#", r["msg"]).encode()).hexdigest()[:12]
            out.append((f"event:{key}:{r['kind']}:{digest}", r["level"],
                        f"{name} {kinds.get(r['kind'], r['kind'])}：{r['msg'][:200]}"))
        last = db.execute("SELECT MAX(ts) FROM equity").fetchone()[0]
        if enabled and (last is None or now - last > stale_min * 60):
            age = "还没有成功运行过" if last is None else f"已经 {(now - last) / 60:.0f} 分钟没有成功运行"
            out.append((f"{key}:stale", "crit", f"{name} {age}（正常每 5 分钟一次）"))
        if _kv(db, "halted", False):
            out.append((f"{key}:halted", "warn", f"{name} 处于停机状态，不会下单。查清原因后用 resume 恢复"))
        elif (Path(root) / "STOP").exists():
            out.append((f"{key}:halted", "warn", f"{name} 有 STOP 文件，不会下单。用 resume 恢复"))
    finally:
        db.close()
    return out


def summary(root: Path, *, now: float) -> list[str]:
    """The account's lines in the daily report; [] when it is not installed."""
    db = open_ro(root)
    if db is None:
        return []
    name = label()
    try:
        eq = db.execute("SELECT ts, equity, nav, detail FROM equity ORDER BY ts DESC LIMIT 1").fetchone()
        if eq is None:
            return [f"{name}：已安装，还没有成功运行过"]
        peak = float(_kv(db, "peak", 1.0) or 1.0)
        w = json.loads(eq["detail"] or "{}").get("w", {})
        held = "、".join(f"{i.split('-')[0]} {v:.0%}" for i, v in w.items() if v > 0) or "空仓"
        state = "停机" if _kv(db, "halted", False) else "STOP 文件" if (Path(root) / "STOP").exists() else "正常"
        lines = [f"{name}：权益 {eq['equity']:,.2f} USDT，净值 {eq['nav']:.4f}（距最高 {eq['nav'] / peak - 1:+.1%}），"
                 f"持仓 {held}，状态 {state}，{(now - eq['ts']) / 60:.0f} 分钟前更新"]
        today = int(now // 86_400) * 86_400_000
        d = db.execute("SELECT t, status, signal, new FROM decisions ORDER BY t DESC LIMIT 1").fetchone()
        if d is None or d["t"] < today:
            lines.append(f"{name} 今日决策：还没有")
        else:
            status = {"done": "已完成", "executing": "执行中", "partial": "没有全部完成", "missed": "错过"}.get(d["status"], d["status"])
            sig, new = json.loads(d["signal"] or "{}"), json.loads(d["new"] or "{}")
            parts = [f"{i.split('-')[0]} 信号 {sig[i]:+.2f} → 仓位 {new.get(i, 0):.0%}" if sig.get(i) is not None
                     else f"{i.split('-')[0]} 仓位 {new.get(i, 0):.0%}" for i in new]
            lines.append(f"{name} 今日决策（{status}）：" + ("；".join(parts) or "没有记录目标"))
        fills = fill_costs(db.execute("SELECT * FROM orders WHERE CAST(fill_sz AS REAL) > 0"))
        if fills:
            total = sum(f["notional"] for f in fills)
            lines.append(f"{name} 累计成交 {len(fills)} 笔，共 {total:,.2f} USDT，"
                         f"平均全部成本 {sum(f['cost_bp'] * f['notional'] for f in fills) / total:.1f} bp")
        return lines
    finally:
        db.close()


if __name__ == "__main__":      # quick look by hand: python -m moneymachine.realtrade.watch [root]
    import sys

    print("\n".join(summary(Path(sys.argv[1] if len(sys.argv) > 1 else "runs/real/t1c"), now=time.time())) or "not installed")
