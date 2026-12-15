"""Read-only views of the combination trial's ledger, for the monitor's alerts and the daily report.

Standard library only (the monitor imports this every few minutes). Alerts reuse the trend account's
``realtrade.watch.problems`` with this account's name, alert-key prefix and event names. Nothing here talks to the
exchange or writes to the ledger.
"""
from __future__ import annotations

import json
import time
from decimal import Decimal
from pathlib import Path

from moneymachine.realtrade import watch as rw

NAME = "组合模拟账户"
KEY = "combo"
KINDS = {
    **rw.KINDS,
    "manual_flatten": "已按指令全部平仓并停机", "drawdown_stop": "回撤止损：已全部平仓并停机",
    "margin_low": "账户保证金率低于 500%", "margin_stop": "账户保证金率低于 200%：已全部平仓并停机",
    "margin_stop_blocked": "账户保证金率低于 200%，但 STOP 文件或停机状态挡住了平仓",
    "flatten_incomplete": "平仓后还有剩余仓位", "foreign_position": "账户里有不是本程序开的合约仓位",
    "other_assets": "账户里有 USDT、BTC、ETH 以外的资产（不计入 E）", "shadow_failed": "影子回测这一行没有写成",
    "target_miss": "仓位和规则要求的不一致", "cap_refused": "当天成交额超过上限，没有下单",
}


def problems(root: Path, *, now: float, since: float, enabled: bool) -> list[tuple[str, str, str]]:
    """(key, level, message) for the monitor; silent while the trial is not installed and its timer is off."""
    return rw.problems(root, now=now, since=since, enabled=enabled, name=NAME, key=KEY, kinds=KINDS)


def combo_fill_costs(orders, ct: dict) -> list[dict]:
    """realtrade.watch.fill_costs with perp fills converted from contracts to coin (``ct``: inst -> coin per contract)."""
    rows = []
    for o in orders:
        r = dict(o)
        if r["inst"] in ct:
            r["fill_sz"] = str(Decimal(str(r["fill_sz"])) * Decimal(str(ct[r["inst"]])))
        rows.append(r)
    return rw.fill_costs(rows)


def _pct(x: float) -> str:
    return f"{x:+.0%}" if abs(x) >= 0.005 else "0%"


def summary(root: Path, *, now: float) -> list[str]:
    """The trial's lines in the daily report; [] when it is not installed."""
    db = rw.open_ro(root)
    if db is None:
        return []
    try:
        eq = db.execute("SELECT ts, equity, nav, detail FROM equity ORDER BY ts DESC LIMIT 1").fetchone()
        if eq is None:
            return [f"{NAME}：已安装，还没有成功运行过"]
        peak = float(rw._kv(db, "peak", 1.0) or 1.0)
        det = json.loads(eq["detail"] or "{}")
        mr = det.get("mgn_ratio")
        held = "；".join(f"{c} 现货 {_pct(det.get('w', {}).get(c, 0.0))}、永续 {_pct(det.get('w_perp', {}).get(c, 0.0))}"
                        for c in ("BTC", "ETH"))
        state = "停机" if rw._kv(db, "halted", False) else "STOP 文件" if (Path(root) / "STOP").exists() else "正常"
        lines = [f"{NAME}：权益 {eq['equity']:,.2f} USDT，净值 {eq['nav']:.4f}（距最高 {eq['nav'] / peak - 1:+.1%}），"
                 f"保证金率 {'无借币/合约' if mr is None else f'{mr:.0%}'}，持仓（占权益）{held}，状态 {state}，"
                 f"{(now - eq['ts']) / 60:.0f} 分钟前更新"]
        today = int(now // 86_400) * 86_400_000
        d = db.execute("SELECT t, status, new FROM decisions ORDER BY t DESC LIMIT 1").fetchone()
        if d is None or d["t"] < today:
            lines.append(f"{NAME} 今日决策：还没有")
        else:
            status = {"done": "已完成", "executing": "执行中", "partial": "没有全部完成", "missed": "错过"}.get(d["status"], d["status"])
            p = json.loads(d["new"] or "{}")
            if p.get("new"):
                parts = [f"{c} 趋势 信号 {p['signal'][c]:+.2f} → {p['new'][c]:+.2f}" if p["signal"].get(c) is not None
                         else f"{c} 趋势 {p['new'][c]:+.2f}" for c in ("BTC", "ETH")]
                parts.append("套利腿今天按权益重设" if p.get("carry_reset") else "套利腿数量不变")
                lines.append(f"{NAME} 今日决策（{status}）：" + "；".join(parts))
            else:
                lines.append(f"{NAME} 今日决策（{status}）")
        rows = db.execute("SELECT t, status, actual, shadow, gap, lending_usdt FROM shadow ORDER BY t").fetchall()
        if rows:
            last = rows[-1]
            gaps = [r["gap"] for r in rows if r["gap"] is not None]
            day = time.strftime("%m-%d", time.gmtime(last["t"] / 1000))
            sh = "—" if last["shadow"] is None else f"{last['shadow']:+.2%}"
            lines.append(f"{NAME} 影子回测：{day} 实际 {last['actual']:+.2%}，回测 {sh}；累计差 {sum(gaps):+.2%}"
                         f"（{len(gaps)} 天）；闲置 USDT 出借记账累计 {sum(r['lending_usdt'] or 0 for r in rows):,.2f} USDT")
        fills = combo_fill_costs(db.execute("SELECT * FROM orders WHERE CAST(fill_sz AS REAL) > 0"), rw._kv(db, "ct", {}) or {})
        if fills:
            total = sum(f["notional"] for f in fills)
            lines.append(f"{NAME} 累计成交 {len(fills)} 笔，共 {total:,.2f} USDT，"
                         f"平均全部成本 {sum(f['cost_bp'] * f['notional'] for f in fills) / total:.1f} bp")
        return lines
    finally:
        db.close()


if __name__ == "__main__":      # quick look by hand: python -m moneymachine.combo.watch [root]
    import sys

    print("\n".join(summary(Path(sys.argv[1] if len(sys.argv) > 1 else "runs/real/combo"), now=time.time())) or "not installed")
