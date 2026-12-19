"""Upbit listing follower (rule F, research/2026-12-19_毫秒实验室_Upbit上币登记.md) on the OKX main account.

A long-running service that reads the mslab watcher's records (ann_watch: OUT/seen.jsonl) and, for the first report of
an Upbit listing naming coins with an OKX USDT perp, buys those perps in isolated margin at once, then exits on a
trailing stop from the highest trade, at the latest after max_hold_s. Dry run (paper fills from OKX's public trades)
unless started with --live. See listing/engine.py for the flow and listing/config.py for the limits.
"""
