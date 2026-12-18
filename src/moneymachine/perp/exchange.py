"""OKX private REST for the perp trend account (P3 at 2x, research/2026-12-18_三倍永续多空趋势登记.md): the
user's main account, real money, two perps, by construction.

Safety properties:
- Endpoint allow-list: account config, balance, positions, leverage info, one order, pending orders, instruments,
  ticker; place order, cancel order, and ``set-leverage`` (used only by ``setup``: cross margin, 5x, the two perps).
  Nothing here can transfer, withdraw, borrow, change the account or position mode, or touch spot.
- Instrument allow-list: BTC-USDT-SWAP and ETH-USDT-SWAP.
- Orders: ``post_only`` and ``ioc`` limit orders only (never a market order), ``tdMode: cross``, in contracts,
  one-way (net) position mode.
- ``check()`` refuses a key that can withdraw or cannot trade, a live key that is not bound to an IP, an account
  that is not in single-currency margin (``acctLv`` 2, OKX's 合约模式; demo also accepts 3), a position mode other
  than net, and leverage below 3x on either perp (the rule holds up to about 2.7x of equity; run ``setup``).
- Credentials: MM_PERP_API_KEY / MM_PERP_SECRET_KEY / MM_PERP_PASSPHRASE, separate from the trend account's
  MM_REAL_* (the combination trial's demo keys) and from the read-only monitoring key; never logged or printed.
  MM_PERP_DEMO=1 sends ``x-simulated-trading: 1`` (demo keys); unset = live.
"""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import hmac
import json
import os
import time
from decimal import Decimal
from urllib.parse import urlencode

import httpx

from moneymachine.combo.exchange import _d, parse_spec
from moneymachine.realtrade.exchange import (BASE, BUSY, DUPLICATE_ID, ORDER_KINDS, READ_TRIES, OkxSpot, TradeError,
                                             _plain)

COINS = ("BTC", "ETH")
PERP = {c: f"{c}-USDT-SWAP" for c in COINS}
SWAPS = tuple(PERP.values())
GET_ALLOWED = ("/api/v5/account/config", "/api/v5/account/balance", "/api/v5/account/positions",
               "/api/v5/account/leverage-info", "/api/v5/trade/order", "/api/v5/trade/orders-pending",
               "/api/v5/public/instruments", "/api/v5/market/ticker")
POST_ALLOWED = ("/api/v5/trade/order", "/api/v5/trade/cancel-order", "/api/v5/account/set-leverage")
SETUP_LEVER = 5
MIN_LEVER = 3
ENV = ("MM_PERP_API_KEY", "MM_PERP_SECRET_KEY", "MM_PERP_PASSPHRASE")


class OkxPerp(OkxSpot):
    """OkxSpot's signing, retries and order queries with this account's allow-lists and keys."""

    def __init__(self, key: str | None = None, secret: str | None = None, passphrase: str | None = None,
                 demo: bool | None = None, http: httpx.Client | None = None, sleep=time.sleep):
        vals = [v if v is not None else os.environ.get(n, "") for v, n in zip((key, secret, passphrase), ENV)]
        missing = [n for v, n in zip(vals, ENV) if not v]
        if missing:
            raise TradeError(f"perp account credentials missing in .env: {', '.join(missing)}")
        demo = (os.environ.get("MM_PERP_DEMO", "") == "1") if demo is None else demo
        super().__init__(*vals, demo=bool(demo), http=http, sleep=sleep)
        self._acct_level = "2"

    def __repr__(self) -> str:  # never show credentials
        return f"OkxPerp(<credentials hidden>, demo={self.demo})"

    # ── transport: OkxSpot._request with this client's allow-lists ──
    def _request(self, method: str, path: str, params: dict | None = None, body: dict | None = None) -> list:
        if (method == "GET" and path not in GET_ALLOWED) or (method == "POST" and path not in POST_ALLOWED) \
                or method not in ("GET", "POST"):
            raise PermissionError(f"perp client: {method} {path} is not allowed")
        query = ("?" + urlencode(params)) if params else ""
        payload = json.dumps(body, separators=(",", ":")) if body is not None else ""
        for attempt in range(READ_TRIES):
            again = method == "GET" and attempt < READ_TRIES - 1        # orders and cancels are never re-sent here
            ts = dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
            mac = hmac.new(self._secret.encode(), f"{ts}{method}{path}{query}{payload}".encode(), hashlib.sha256)
            headers = {"OK-ACCESS-KEY": self._key, "OK-ACCESS-SIGN": base64.b64encode(mac.digest()).decode(),
                       "OK-ACCESS-TIMESTAMP": ts, "OK-ACCESS-PASSPHRASE": self._pass,
                       "Content-Type": "application/json"}
            if self.demo:
                headers["x-simulated-trading"] = "1"
            r = self.http.request(method, BASE + path + query, headers=headers, content=payload or None)
            try:
                j = r.json()
            except ValueError:
                if again and r.status_code in (429, 503):
                    self._sleep(0.5 * 2 ** attempt)
                    continue
                raise TradeError(f"HTTP {r.status_code} from OKX (not JSON)") from None
            data = j.get("data") or []
            code = str(j.get("code"))
            if again and code in BUSY:
                self._sleep(0.5 * 2 ** attempt)
                continue
            if code != "0":
                d0 = data[0] if data and isinstance(data[0], dict) else {}
                scode = str(d0.get("sCode", ""))
                why = str(d0.get("sMsg") or j.get("msg")).replace(self._key, "<api key>")
                raise TradeError(f"OKX error {code}/{scode}: {why}", code, scode or code)
            return data
        raise TradeError("unreachable")

    @staticmethod
    def _inst(inst: str) -> str:
        if inst not in SWAPS:
            raise PermissionError(f"perp client: {inst} is not on the instrument allow-list")
        return inst

    # ── account ──────────────────────────────────────────────────────────
    def leverage(self) -> dict[str, float]:
        out = {}
        for i in SWAPS:
            rows = self._request("GET", "/api/v5/account/leverage-info", {"instId": i, "mgnMode": "cross"})
            out[i] = min((float(r.get("lever") or 0) for r in rows), default=0.0)
        return out

    def check(self, require_auto_loan: bool = False, require_lever: bool = True) -> dict:
        """Refuse unsafe keys and account modes. Called at the start of every run (``require_auto_loan`` is the
        combination trader's argument and means nothing here)."""
        cfg = self._request("GET", "/api/v5/account/config")[0]
        perm = str(cfg.get("perm", ""))
        if "withdraw" in perm:
            raise TradeError("this key can withdraw: create a key with read and trade permission only")
        if "trade" not in perm:
            raise TradeError(f"this key has permission '{perm}': it cannot trade")
        if not self.demo and not cfg.get("ip"):
            raise TradeError("this key is not bound to an IP address: bind it to the server's IP")
        level, pos_mode = str(cfg.get("acctLv", "")), str(cfg.get("posMode", ""))
        if level not in (("2", "3") if self.demo else ("2",)):
            raise TradeError(f"account mode acctLv={level}: the perp account needs single-currency margin "
                             "(acctLv 2, OKX 合约模式)")
        if pos_mode != "net_mode":
            raise TradeError(f"position mode {pos_mode or '?'}: the perp account needs one-way (net) mode (买卖模式)")
        lev = self.leverage()
        low = {i: v for i, v in lev.items() if v < MIN_LEVER}
        if require_lever and low:
            raise TradeError(f"cross leverage below {MIN_LEVER}x on {low}: run 'setup --yes' (sets {SETUP_LEVER}x)")
        self._acct_level = level
        return {"perm": perm, "acct_level": level, "pos_mode": pos_mode, "ip_bound": bool(cfg.get("ip")),
                "leverage": lev, "demo": self.demo, "warnings": []}

    def set_leverage(self) -> None:
        """One-time setting (``setup`` only): cross margin, 5x, on the two perps."""
        for i in SWAPS:
            self._request("POST", "/api/v5/account/set-leverage",
                          body={"instId": i, "lever": str(SETUP_LEVER), "mgnMode": "cross"})

    def account(self) -> dict:
        """The combination trader's shape. USDT: cash, eq (includes the perps' unrealised PnL), avail; BTC / ETH are
        reported as 0 (the account's coin dust is not part of E). mgn_ratio: USDT's cross margin ratio (None = no
        position)."""
        d = self._request("GET", "/api/v5/account/balance", {"ccy": "USDT"})[0]
        z = {"cash": Decimal(0), "eq": Decimal(0), "avail": Decimal(0), "liab": Decimal(0), "interest": Decimal(0)}
        bal = {c: dict(z) for c in ("USDT", *COINS)}
        mr = None
        for x in d.get("details", []):
            if x.get("ccy") == "USDT":
                cash = _d(x.get("cashBal"))
                bal["USDT"] = {"cash": cash, "eq": _d(x.get("eq")) if x.get("eq") not in (None, "") else cash,
                               "avail": _d(x.get("availBal")), "liab": _d(x.get("liab")), "interest": _d(x.get("interest"))}
                mr = x.get("mgnRatio")
        if mr in (None, ""):
            mr = d.get("mgnRatio")
        return {"bal": bal, "mgn_ratio": float(mr) if mr not in (None, "") else None,
                "total_eq": float(_d(d.get("totalEq"))), "adj_eq": float(_d(d.get("adjEq"))),
                "imr": float(_d(d.get("imr"))), "mmr": float(_d(d.get("mmr")))}

    def balances(self) -> dict[str, dict[str, Decimal]]:
        return {c: {"total": v["cash"], "avail": v["avail"]} for c, v in self.account()["bal"].items()}

    def positions(self) -> dict:
        """{'perp': {inst: {'pos' (contracts, signed), 'mark', 'upl', 'avg'}}, 'foreign': [other instruments held]}."""
        rows = self._request("GET", "/api/v5/account/positions")
        out = {i: {"pos": Decimal(0), "mark": Decimal(0), "upl": Decimal(0), "avg": Decimal(0)} for i in SWAPS}
        foreign = []
        for r in rows:
            i, pos = r.get("instId"), _d(r.get("pos"))
            if i in out:
                if pos != 0 and (r.get("mgnMode") != "cross" or r.get("posSide", "net") != "net"):
                    raise TradeError(f"{i}: a {r.get('mgnMode')}/{r.get('posSide')} position is open; this program "
                                     "trades cross margin in net mode only: close it by hand")
                out[i] = {"pos": out[i]["pos"] + pos, "mark": _d(r.get("markPx")), "upl": out[i]["upl"] + _d(r.get("upl")),
                          "avg": _d(r.get("avgPx"))}
            elif pos != 0:
                foreign.append(str(i))
        return {"perp": out, "foreign": foreign}

    # ── market ───────────────────────────────────────────────────────────
    def instrument(self, inst: str) -> dict[str, Decimal]:
        d = self._request("GET", "/api/v5/public/instruments", {"instType": "SWAP", "instId": self._inst(inst)})[0]
        return parse_spec(inst, d)

    # ticker(), order() and cancel() are OkxSpot's: they go through this class's _request and _inst

    # ── orders ───────────────────────────────────────────────────────────
    def place(self, inst: str, side: str, sz: Decimal, px: Decimal, kind: str, cl_id: str) -> None:
        if side not in ("buy", "sell") or kind not in ORDER_KINDS:
            raise PermissionError(f"perp client: side={side} kind={kind} is not allowed")
        if not (Decimal(sz) > 0 and Decimal(px) > 0) or not (cl_id.isalnum() and len(cl_id) <= 32):
            raise ValueError(f"bad order: sz={sz} px={px} cl_id={cl_id}")
        body = {"instId": self._inst(inst), "tdMode": "cross", "side": side, "ordType": kind,
                "sz": _plain(sz), "px": _plain(px), "clOrdId": cl_id}
        try:
            self._request("POST", "/api/v5/trade/order", body=body)
        except TradeError as e:
            if e.scode not in DUPLICATE_ID:      # the same client id twice = the first one went through
                raise

    def pending(self) -> list[tuple[str, str]]:
        """(instrument, client order id) of every open order in the account, any instrument type."""
        rows = self._request("GET", "/api/v5/trade/orders-pending")
        return [(r["instId"], r.get("clOrdId") or "") for r in rows]
