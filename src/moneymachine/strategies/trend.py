"""v5 trend following (research/2026-10-15_刷钱机v5_趋势跟踪研究计划.md, trial T1b passed Gate):
BTC + ETH, 20/60/120-day time-series momentum, vol-scaled, long or flat, no leverage.
The paper account checks that live execution follows the backtest rule; performance needs ≥ 6 months."""
from __future__ import annotations

import time

from moneymachine.strategies.base import PortfolioContext, Strategy

# Live only (sync=True): waits before fetching again when the sync failed (OKX error, rate limit,
# network) or the day's close was not there yet. Same t, same rule; the last try is ~8 minutes after
# the decision was released, well inside live.PORTFOLIO_STALE_MS and before the monitor's 00:30 check.
RETRY_WAITS_S = (60, 120, 300)


class TrendTSMOM(Strategy):
    kind = "trend_tsmom"
    slow = True          # syncs two daily bars over REST at decision time
    portfolio = True

    def warmup(self) -> int:
        return 1

    def on_portfolio(self, ctx: PortfolioContext):
        if ctx.catchup:
            ctx.log("ml_skip", "stale decision (catch-up) — positions left unchanged")
            return None
        import httpx

        from moneymachine.market.okx_rest import OkxError
        from moneymachine.ml.trend import live_targets

        # runs beside the ML arms, which rewrite the same daily-bar files: data.save_parquet makes that
        # safe. Deliberately no _DECISION_LOCK, it would tie this arm to their Kronos runs and timeouts.
        sync = bool(self.params.get("sync", True))
        waits = list(RETRY_WAITS_S) if sync else []
        while True:
            try:
                targets, info = live_targets(self.symbols, ctx.now, ctx.weights(),
                                             long_only=bool(self.params.get("long_only", True)), sync=sync)
            except (OkxError, httpx.HTTPError) as e:  # network / exchange only; a code bug raises at once
                if not waits:
                    raise
                targets, info = None, {"reason": f"{type(e).__name__}: {e}"}
            if targets is not None or not waits:
                break
            ctx.log("ml_retry", f"{info['reason']}; trying again in {waits[0]}s")
            time.sleep(waits.pop(0))
        if targets is None:
            ctx.log("ml_skip", info["reason"])
            return None
        sig = ", ".join(f"{s.split('-')[0]} {v:+.2f}" for s, v in info["signal"].items())
        ctx.log("ml_targets", f"trend signal {sig}; gross {info['gross']:.2f}, turnover {info['turnover']:.2f}",
                {"targets": targets, **info})
        return targets
