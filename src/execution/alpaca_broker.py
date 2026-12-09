"""Alpaca broker implementation for paper and live trading via alpaca-trade-api SDK."""

import asyncio
import logging
import os
import random
import uuid
from datetime import datetime

import alpaca_trade_api as tradeapi
import pandas as pd

from src.execution.broker import Broker, Order, OrderSide, OrderType, OrderStatus, AccountInfo
from src.analytics.composition_benchmark import is_usable_price

logger = logging.getLogger(__name__)

ALPACA_STATUS_MAP = {
    "new": OrderStatus.SUBMITTED,
    "accepted": OrderStatus.SUBMITTED,
    "partially_filled": OrderStatus.PARTIAL,
    "filled": OrderStatus.FILLED,
    "canceled": OrderStatus.CANCELLED,
    "cancelled": OrderStatus.CANCELLED,
    "rejected": OrderStatus.REJECTED,
    "expired": OrderStatus.EXPIRED,
    "pending_new": OrderStatus.PENDING,
    "pending_cancel": OrderStatus.SUBMITTED,
    "pending_replace": OrderStatus.SUBMITTED,
    # Six more real, documented statuses (per Alpaca's own order-lifecycle docs,
    # confirmed 2026-08-08) that used to fall through to this function's own
    # OrderStatus.PENDING default undocumented -- that default happened to be safe
    # for all six (every one of them is genuinely non-terminal), but "safe by
    # accident of a fallback" isn't the same as verified and explicit. Mapped
    # deliberately rather than left implicit, per the reference-alpaca-api-expertise
    # memory's own standard: every status this system might ever see should be a
    # conscious choice, not an unlabeled default.
    "done_for_day": OrderStatus.SUBMITTED,  # "stops executing until the next trading session" -- still a live order, just paused for today
    "replaced": OrderStatus.SUBMITTED,      # this order's own id is superseded by a new one; a caller polling the OLD id should see it as still "in flight" rather than failed
    "accepted_for_bidding": OrderStatus.SUBMITTED,  # at the exchange, under pricing evaluation -- non-terminal
    "stopped": OrderStatus.SUBMITTED,       # "trade guaranteed but not executed" -- still working
    "suspended": OrderStatus.PENDING,       # "not eligible for trading" -- paused/blocked, not actively working
    "calculated": OrderStatus.PENDING,      # rare, under-documented even by Alpaca itself -- kept conservative (never assumed terminal/filled) rather than guessed
}

# Exponential backoff delays (seconds) for the rate-limit retry below, plus a small random
# jitter added at call time -- overridable in tests via monkeypatch to avoid real sleeps.
_RATE_LIMIT_RETRY_DELAYS = [0.5, 1.0, 2.0]


def format_qty(quantity: float) -> str:
    """Format a share quantity as the literal string Alpaca's REST API receives as `qty`.

    Fixed-point formatting, never str(float) (fixed 2026-08-31, GitHub #114) -- Python's
    str() switches a float to exponential notation once its magnitude drops below 1e-4
    (str(round(0.000036, 9)) -> '3.6e-05'), and that literal string was being sent to
    Alpaca as the order quantity. Not hypothetical: OrderManager._resolve_retry_quantity
    (GitHub #89/#93) parses Alpaca's own "available: N" residual out of an insufficient-qty
    rejection and feeds it straight back into a retry submission -- a mechanism that exists
    specifically for tiny float-drift/settlement-lag residuals, exactly the magnitudes where
    str() flips to exponential. A malformed qty is rejected again, defeating the retry the
    code was built for and potentially leaving a real residual position unprotected.

    Whole numbers keep the plain str(int(...)) form ("12", not "12.0") -- Alpaca uses a
    non-fractional qty to decide GTC eligibility, and this codebase's own callers pair that
    with their own `quantity % 1` time_in_force checks.

    Shared by submit_order and replace_order (they carried byte-identical copies of this
    logic before this fix), per this project's standing "one helper so it can't drift"
    pattern -- see GitHub #88/#89.
    """
    if quantity % 1:
        qty_str = f"{quantity:.9f}".rstrip("0").rstrip(".")
    else:
        qty_str = str(int(quantity))
    return qty_str or "0"


class PositionReadError(RuntimeError):
    """get_position couldn't ask Alpaca (network error, 429 past the retry budget, 5xx) -- NOT "no position".
    GitHub #170: callers used to read every failure as "already flat" and booked closes / skipped stops on it."""


def _is_not_found(e: Exception) -> bool:
    """Alpaca's "doesn't exist" answer. Probed live 2026-12-02 (read-only): a position the account doesn't hold
    -> HTTP 404, code 40410000, "position does not exist"; an unknown client_order_id -> 404, 40410000, "order not
    found for ...". The docs list only the 200 responses for both endpoints."""
    return getattr(e, "status_code", None) == 404 or getattr(e, "code", None) == 40410000


class AlpacaBroker(Broker):
    def __init__(self, config: dict):
        self.config = config
        self.paper = config["trading"]["paper_trading"]
        self.api: tradeapi.REST | None = None
        # Alpaca's own reason for the last refused replace_order (None after one that worked), so a caller can
        # report the real cause (2026-12-02: "stop price must be greater than current price" was logged as an
        # after-hours refusal). Read it right after the call, before the next await.
        self.last_replace_error: str | None = None

    async def _call_with_rate_limit_retry(self, func, *args, **kwargs):
        """Runs a blocking Alpaca SDK call via asyncio.to_thread, with bounded
        exponential-backoff retry specifically on HTTP 429 (Alpaca's trading API rate
        limit: 200 requests/minute) -- 2026-07-24. Any other exception, or a 429 that
        persists past the retry budget, propagates unchanged -- every existing caller's
        error handling is preserved exactly."""
        from alpaca_trade_api.rest import APIError

        attempt = 0
        while True:
            try:
                return await asyncio.to_thread(func, *args, **kwargs)
            except APIError as e:
                if e.status_code != 429 or attempt >= len(_RATE_LIMIT_RETRY_DELAYS):
                    raise
                delay = _RATE_LIMIT_RETRY_DELAYS[attempt] + random.uniform(0, 0.25)
                logger.warning(
                    "Alpaca rate limit hit (429) — retrying in %.2fs (attempt %d/%d)",
                    delay, attempt + 1, len(_RATE_LIMIT_RETRY_DELAYS),
                )
                await asyncio.sleep(delay)
                attempt += 1

    async def connect(self):
        api_key = os.getenv("ALPACA_API_KEY", "")
        secret_key = os.getenv("ALPACA_SECRET_KEY", "")
        base_url = os.getenv("ALPACA_BASE_URL", "")

        if not api_key or not secret_key:
            raise RuntimeError("ALPACA_API_KEY and ALPACA_SECRET_KEY must be set in .env (copy config/credentials.env to .env at the repo root, then add your real keys)")

        if not base_url:
            base_url = "https://paper-api.alpaca.markets" if self.paper else "https://api.alpaca.markets"

        # self.paper follows the endpoint ACTUALLY in use, not the config flag
        # alone (fixed 2026-08-31, full-codebase review) -- ALPACA_BASE_URL from
        # the env wins the URL choice above, so a live URL in .env with
        # trading.paper_trading still true traded the LIVE account while this
        # flag stayed True: every real-money trade got stamped is_paper=True at
        # all 13 log_trade sites and was unconditionally EXCLUDED from the Form
        # 8949 tax report (inverting the tax feature's load-bearing
        # paper-exclusion guarantee), with the dashboard still showing the PAPER
        # badge. The endpoint is the ground truth for which account gets traded,
        # so it is the ground truth for this flag too.
        effective_paper = "paper-api.alpaca.markets" in base_url
        if effective_paper != self.paper:
            logger.warning(
                "trading.paper_trading=%s contradicts ALPACA_BASE_URL (%s) — trusting "
                "the endpoint actually in use: paper=%s. Fix whichever of the two is "
                "wrong; is_paper trade stamping follows the endpoint.",
                self.paper, base_url, effective_paper,
            )
            self.paper = effective_paper

        self.api = tradeapi.REST(api_key, secret_key, base_url, api_version="v2")

        # _call_with_rate_limit_retry, not asyncio.to_thread directly (fixed 2026-08-08,
        # GitHub #56) -- this was the one Alpaca call in the whole class bypassing the
        # same 429 retry every other real call gets. Low real-world severity (connect()
        # fires once per process start, a low-volume moment), but a real, easy-to-close
        # inconsistency.
        account = await self._call_with_rate_limit_retry(self.api.get_account)
        mode = "PAPER" if self.paper else "LIVE"
        logger.info("Connected to Alpaca (%s) — Account: %s, Equity: $%s",
                     mode, account.account_number, account.equity)

    async def disconnect(self):
        self.api = None
        logger.info("Disconnected from Alpaca")

    def create_trade_updates_stream(self):
        """Returns a real-time Alpaca trade_updates WebSocket Stream, or None if
        credentials aren't available. Not part of the abstract Broker interface (same
        precedent as get_closed_orders) -- OrderManager accesses this defensively via
        getattr, so a future broker implementation without stream support needs no
        changes.

        Sourced from this project's own ALPACA_API_KEY/ALPACA_SECRET_KEY/ALPACA_BASE_URL
        env vars (2026-07-24) -- NOT the alpaca-trade-api SDK's own default env var
        names, which differ from this project's."""
        from alpaca_trade_api.stream import Stream

        api_key = os.getenv("ALPACA_API_KEY", "")
        secret_key = os.getenv("ALPACA_SECRET_KEY", "")
        base_url = os.getenv("ALPACA_BASE_URL", "")
        if not api_key or not secret_key:
            return None
        if not base_url:
            base_url = "https://paper-api.alpaca.markets" if self.paper else "https://api.alpaca.markets"
        return Stream(key_id=api_key, secret_key=secret_key, base_url=base_url)

    async def get_account(self) -> AccountInfo:
        account = await self._call_with_rate_limit_retry(self.api.get_account)
        return AccountInfo(
            cash=float(account.cash),
            portfolio_value=float(account.portfolio_value),
            buying_power=float(account.buying_power),
            equity=float(account.equity),
            last_equity=float(account.last_equity),
            balance_asof=str(getattr(account, "balance_asof", "") or "")[:10] or None,
        )

    async def submit_order(self, order: Order) -> Order:
        side = "buy" if order.side == OrderSide.BUY else "sell"

        # Use notional (dollar amount) for fractional market buys; qty for everything else.
        # Computed once and reused below (fixed 2026-08-31, GitHub #138) -- the second and
        # third checks used to test bare `order.notional_value` truthiness with no
        # side/type condition, so an Order carrying a truthy notional_value alongside a
        # non-market or non-buy order_type would build qty kwargs here but then have the
        # whole type/stop_price/limit_price elif chain swallowed below, submitting as a
        # bare market order. Unreachable via today's one live call site (_execute_buy
        # always builds BUY/MARKET), but a real landmine for any future caller.
        use_notional = (
            bool(order.notional_value)
            and order.side == OrderSide.BUY
            and order.order_type == OrderType.MARKET
        )

        if use_notional:
            kwargs = {
                "symbol": order.ticker,
                "notional": str(round(order.notional_value, 2)),
                "side": side,
                "type": "market",
                "time_in_force": "day",
            }
        else:
            kwargs = {
                "symbol": order.ticker,
                "qty": format_qty(order.quantity),
                "side": side,
            }

        if use_notional:
            pass  # kwargs already complete (notional market buy built above)

        elif order.order_type == OrderType.MARKET:
            kwargs["type"] = "market"
            kwargs["time_in_force"] = "day"

        elif order.order_type == OrderType.LIMIT:
            kwargs["type"] = "limit"
            # Alpaca requires DAY (not GTC) for fractional quantities
            kwargs["time_in_force"] = "day" if order.quantity % 1 != 0 else "gtc"
            kwargs["limit_price"] = str(round(order.limit_price, 2))
            if order.extended_hours:
                # Outside regular hours Alpaca takes only limit orders, DAY (or GTC), with extended_hours=true; one
                # flag covers pre-market, after-hours and the overnight session (paper-tested 2026-12-08).
                kwargs["time_in_force"] = "day"
                kwargs["extended_hours"] = True

        elif order.order_type == OrderType.STOP:
            kwargs["type"] = "stop"
            # Alpaca requires DAY (not GTC) for fractional quantities
            kwargs["time_in_force"] = "day" if order.quantity % 1 != 0 else "gtc"
            kwargs["stop_price"] = str(round(order.stop_price, 2))

        elif order.order_type == OrderType.STOP_LIMIT:
            kwargs["type"] = "stop_limit"
            kwargs["time_in_force"] = "day" if order.quantity % 1 != 0 else "gtc"
            kwargs["stop_price"] = str(round(order.stop_price, 2))
            kwargs["limit_price"] = str(round(order.limit_price, 2))

        elif order.order_type == OrderType.TRAILING_STOP:
            kwargs["type"] = "trailing_stop"
            kwargs["time_in_force"] = "day" if order.quantity % 1 != 0 else "gtc"
            kwargs["trail_percent"] = str(order.trail_pct)

        else:
            raise ValueError(f"Unsupported order type: {order.order_type}")

        if not order.client_order_id:
            order.client_order_id = (
                f"{order.ticker}-{order.side.value}-{order.order_type.value}-{uuid.uuid4().hex[:8]}"
            )
        kwargs["client_order_id"] = order.client_order_id

        result = await self._call_with_rate_limit_retry(lambda: self.api.submit_order(**kwargs))

        order.broker_order_id = result.id
        order.status = ALPACA_STATUS_MAP.get(result.status, OrderStatus.PENDING)
        order.submitted_at = datetime.now()

        if result.filled_avg_price is not None:
            order.filled_price = float(result.filled_avg_price)
        if result.filled_qty is not None:
            order.filled_quantity = float(result.filled_qty)
        if hasattr(result, "filled_at") and result.filled_at:
            try:
                order.filled_at = datetime.fromisoformat(str(result.filled_at).replace("Z", "+00:00")).replace(tzinfo=None)
            except (ValueError, TypeError):
                pass

        if use_notional:
            logger.info("Alpaca order submitted: %s %s $%.2f notional — ID: %s, Status: %s",
                        order.side.value, order.ticker, order.notional_value,
                        order.broker_order_id, order.status.value)
        else:
            logger.info("Alpaca order submitted: %s %s %.4g shares %s — ID: %s, Status: %s",
                        order.side.value, order.ticker, order.quantity, order.order_type.value,
                        order.broker_order_id, order.status.value)
        return order

    async def cancel_order(self, broker_order_id: str) -> bool:
        try:
            await self._call_with_rate_limit_retry(self.api.cancel_order, broker_order_id)
            logger.info("Alpaca order cancelled: %s", broker_order_id)
            return True
        except Exception as e:
            logger.error("Failed to cancel Alpaca order %s: %s", broker_order_id, e)
            return False

    async def replace_order(self, broker_order_id: str, qty: float | None = None,
                             stop_price: float | None = None, limit_price: float | None = None) -> str | None:
        """Replace an existing order's qty/stop_price/limit_price in place via Alpaca's
        PATCH /v2/orders/{id} (2026-07-28, MET incident follow-up) -- confirmed against
        Alpaca's own docs as the intended way to adjust an already-resting order's price/
        qty, unlike this codebase's existing cancel-then-resubmit pattern, which releases
        the order's reserved shares and re-reserves them, exposing a real settlement-lag
        race (a fresh placement can see qty_available == 0 for a few seconds after the
        cancel is accepted but before Alpaca actually frees the shares -- confirmed live,
        see CLAUDE.md). A same-order replace never releases the shares in between.

        Per Alpaca's docs, replace itself is rejected outright while the order's status
        is accepted/pending_new/pending_cancel/pending_replace -- so this does NOT bypass
        that specific stuck state if an order is already mid-cancel; it only helps avoid
        entering a cancel in the first place for the routine "same order, new price"
        case (see OrderManager._try_replace_stale_stop).

        Returns the NEW order's broker_order_id on success -- Alpaca always creates a new
        order ID on replace; the original transitions to status 'replaced'. Returns None
        on any failure (including a rejected replace) -- callers MUST treat None as
        "fall back to cancel+place", not a fatal error; this method never raises."""
        kwargs: dict = {}
        if qty is not None:
            kwargs["qty"] = format_qty(qty)
        if stop_price is not None:
            kwargs["stop_price"] = str(round(stop_price, 2))
        if limit_price is not None:
            kwargs["limit_price"] = str(round(limit_price, 2))
        try:
            result = await self._call_with_rate_limit_retry(
                lambda: self.api.replace_order(broker_order_id, **kwargs))
            logger.info("Alpaca order replaced: %s -> %s", broker_order_id, result.id)
            self.last_replace_error = None
            return result.id
        except Exception as e:
            logger.warning("Failed to replace Alpaca order %s: %s", broker_order_id, e)
            self.last_replace_error = str(e) or type(e).__name__
            return None

    async def get_order_by_client_id(self, client_order_id: str) -> Order | None:
        """GET /v2/orders:by_client_order_id (GitHub #175): find an order whose submit call raised after Alpaca may
        have accepted it. None only on Alpaca's 404 "order not found" (probed live 2026-12-02); any other failure
        raises, so a caller never mistakes "couldn't ask" for "no order"."""
        try:
            result = await self._call_with_rate_limit_retry(self.api.get_order_by_client_order_id, client_order_id)
        except Exception as e:
            if _is_not_found(e):
                return None
            raise
        side = OrderSide.BUY if result.side == "buy" else OrderSide.SELL
        try:
            order_type = OrderType(str(result.type))
        except ValueError:
            order_type = OrderType.MARKET
        return Order(
            ticker=result.symbol, side=side, order_type=order_type,
            quantity=float(result.qty) if result.qty else 0.0,
            notional_value=float(result.notional) if getattr(result, "notional", None) else None,
            status=ALPACA_STATUS_MAP.get(result.status, OrderStatus.PENDING),
            filled_price=float(result.filled_avg_price) if result.filled_avg_price is not None else None,
            filled_quantity=float(result.filled_qty) if result.filled_qty is not None else 0.0,
            broker_order_id=result.id,
            client_order_id=client_order_id,
        )

    async def get_calendar(self, start: str, end: str):
        """Alpaca's market calendar through the 429 retry wrapper (GitHub #184: two callers called
        api.get_calendar directly)."""
        return await self._call_with_rate_limit_retry(self.api.get_calendar, start, end)

    async def get_asset_flags(self, ticker: str) -> dict:
        """Short Mirror (2026-11-27): GET /v2/assets/{symbol} -- tradable / shortable /
        easy_to_borrow (Alpaca docs: ETB shorts follow the standard path with $0 borrow fees;
        hard-to-borrow needs a locate, which paper accounts can't get). Read-only; raises on
        a failed lookup (the caller treats that as 'don't short')."""
        a = await self._call_with_rate_limit_retry(self.api.get_asset, ticker)
        return {
            "tradable": bool(getattr(a, "tradable", False)),
            "shortable": bool(getattr(a, "shortable", False)),
            "easy_to_borrow": bool(getattr(a, "easy_to_borrow", False)),
        }

    async def get_shorting_enabled(self) -> bool:
        """Short Mirror: the account's shorting_enabled flag (False when the account is in
        long-only mode, Alpaca's no_shorting configuration). Read-only."""
        a = await self._call_with_rate_limit_retry(self.api.get_account)
        return bool(getattr(a, "shorting_enabled", False))

    async def get_order_status(self, broker_order_id: str) -> Order:
        result = await self._call_with_rate_limit_retry(self.api.get_order, broker_order_id)

        side = OrderSide.BUY if result.side == "buy" else OrderSide.SELL
        try:
            order_type = OrderType(str(result.type))
        except ValueError:
            order_type = OrderType.MARKET

        return Order(
            ticker=result.symbol,
            side=side,
            order_type=order_type,
            quantity=float(result.qty) if result.qty else 0.0,
            status=ALPACA_STATUS_MAP.get(result.status, OrderStatus.PENDING),
            filled_price=float(result.filled_avg_price) if result.filled_avg_price is not None else None,
            filled_quantity=float(result.filled_qty) if result.filled_qty is not None else 0.0,
            broker_order_id=result.id,
        )

    async def get_positions(self) -> list[dict]:
        positions = await self._call_with_rate_limit_retry(self.api.list_positions)
        return [
            {
                "ticker": p.symbol,
                "shares": float(p.qty),
                "entry_price": float(p.avg_entry_price),
                "current_price": float(p.current_price),
                "market_value": float(p.market_value),
                "unrealized_pnl": float(p.unrealized_pl),
                "unrealized_pnl_pct": float(p.unrealized_plpc) * 100,
                # previous close (Alpaca's lastday_price) -- the short mirror's day P/L
                "lastday_price": float(getattr(p, "lastday_price", 0) or 0),
            }
            for p in positions
        ]

    async def get_position(self, ticker: str) -> dict | None:
        """Single-ticker real-time position lookup (2026-07-29, BAC exit-order race) --
        GET /v2/positions/{symbol}, confirmed via Alpaca's own docs (docs.alpaca.markets):
        `qty` is the true current total; `qty_available` is "total number of shares
        available minus open orders" -- i.e. it already accounts for any resting order
        (stop, TP, or a market sell still settling) placed by ANY code path, not just the
        caller's own bookkeeping. Used to verify a fresh, trustworthy share count
        immediately before computing a new exit-order split, closing the exact gap that
        caused the BAC incident: sync_exit_orders' per-pass open_orders snapshot (fetched
        once, before its per-ticker loop) can't see an order a concurrent _execute_sell
        call placed moments later, so a subsequent placement attempt computed its split
        against a share count that was already partially or fully spoken for.
        Returns None only when Alpaca says there is no position (HTTP 404 "position does not
        exist", probed live 2026-12-02). Any other failure raises PositionReadError
        (GitHub #170): "couldn't ask" is never "flat"."""
        try:
            p = await self._call_with_rate_limit_retry(self.api.get_position, ticker)
        except Exception as e:
            # GitHub #170 (2026-12-02): only Alpaca's "position does not exist" (404) means flat. Any other failure
            # raises PositionReadError so callers keep (or restore) the stop instead of assuming the position closed.
            if _is_not_found(e):
                return None
            raise PositionReadError(f"couldn't read the {ticker} position: {e}") from e
        return {
            "ticker": p.symbol,
            "shares": float(p.qty),
            "qty_available": float(getattr(p, "qty_available", p.qty)),
        }

    async def get_open_orders(self) -> list[dict]:
        orders = await self._call_with_rate_limit_retry(lambda: self.api.list_orders(status="open"))
        return [
            {
                "order_id": o.id,
                "ticker": o.symbol,
                "side": o.side,
                "type": o.type,
                # Notional (dollar-amount) orders have qty=None until filled -- fall back to
                # notional so a still-open notional order isn't misread as qty=0/nonexistent.
                # "notional" (GitHub #184) says when "qty" is really dollars: share-count readers check it.
                "qty": float(o.qty) if o.qty else (float(o.notional) if getattr(o, "notional", None) else 0.0),
                "notional": float(o.notional) if not o.qty and getattr(o, "notional", None) else None,
                "limit_price": float(o.limit_price) if o.limit_price else None,
                "stop_price": float(o.stop_price) if o.stop_price else None,
            }
            for o in orders
        ]

    async def get_closed_orders(self, symbols: list[str] | None = None, limit: int = 100) -> list[dict]:
        """Return filled/closed sell orders — used to verify apparent position closes.

        symbols (2026-07-24, INSW incident) -- when provided, scopes the query to just
        those tickers instead of the account-wide "most recent 100 orders" window.
        Alpaca sorts that window by submission time, not fill time, so a stop order
        placed early in the day that only fills later can get pushed out of a shared,
        unscoped window by unrelated order churn on OTHER tickers (this system
        cancels/replaces exit orders hourly across every held position) even though it
        filled recently. Callers verifying a specific ticker's apparent close should
        always pass symbols=[ticker, ...] so unrelated account-wide volume can never
        hide the one order that actually matters.

        limit (2026-08-04, NDAQ entry-time incident) -- defaults to the original 100,
        unchanged for every existing caller. A ticker with heavy cancel/replace churn
        (dozens of superseded stop-order replacements from before the 2026-07-28
        in-place-replace fix) can have well over 100 closed orders of its own, pushing
        a much older real fill (e.g. the original buy) out of even a single-ticker-
        scoped window. _infer_real_entry_time passes a larger limit explicitly when it
        needs to look further back than routine close-verification ever does."""
        orders = await self._call_with_rate_limit_retry(
            # status="all" (fixed 2026-08-20, ALLY incident), was "closed" -- Alpaca's own
            # docs list exactly 4 terminal states (filled, canceled, expired, replaced);
            # partially_filled is explicitly documented as an active, interim state, not
            # one of them. Live-caught: a real ALLY market-sell order took 3+ minutes to
            # fully fill (15.05 shares in three increments), and every poll that landed
            # while it was still partially_filled queried status="closed" and got back
            # NOTHING for that order -- not even as a partially_filled entry -- so the
            # FillStillSettlingError guard just below (which depends on seeing a
            # partially_filled order in this list) could never fire. Each of those polls
            # fell through to the "no real order found" unreconciled fallback instead of
            # correctly deferring, producing two fabricated-looking $0-P&L rows for a
            # single order that was simply still executing. status="all" includes
            # partially_filled orders too; the existing status-in-("filled",
            # "partially_filled") filter below already discards every other still-open
            # status (new, accepted, pending_new, ...), so this can't leak an order that
            # hasn't started filling at all into anything downstream.
            lambda: self.api.list_orders(
                status="all", limit=limit, direction="desc",
                symbols=symbols if symbols else None,
            )
        )
        return [
            {
                "order_id": o.id, "symbol": o.symbol, "side": o.side, "status": o.status,
                # Added 2026-07-24 (untracked-TP-fill accuracy fix) -- lets a caller
                # reconstruct the REAL fill (price, quantity, order type, timing) instead
                # of guessing from popped target prices alone.
                "order_type": o.type,
                "qty": float(o.qty) if o.qty else 0.0,
                "filled_qty": float(o.filled_qty) if o.filled_qty else 0.0,
                "filled_avg_price": float(o.filled_avg_price) if o.filled_avg_price else None,
                "filled_at": o.filled_at.isoformat() if o.filled_at else None,
            }
            for o in orders
            if o.status in ("filled", "partially_filled")
        ]

    async def get_portfolio_history(self) -> list[dict]:
        """Real account equity over time, via Alpaca's own portfolio-history endpoint —
        used by the dashboard's portfolio summary modal for the value-history chart.
        Confirmed live against the real account (2026-07-20): period="3M" was originally
        chosen but Alpaca rejects any intraday timeframe once period exceeds 30 days
        ("invalid timeframe provided: 1H. Valid timeframe for days > 30 is 1D"). Since the
        account is still under a month old, period="30D"/timeframe="1H" comfortably covers
        its full life so far with good resolution (confirmed: 147 real points, though the
        raw response pads roughly half of them with equity=0.0 for timestamps before the
        account existed / outside market hours — filtered out below, since a real active
        account never legitimately reports exactly $0 equity) and stays valid without
        changes until the account itself is older than 30 days — at that point this
        degrades to only the most recent 30 days of history rather than since-inception,
        which is an accepted, explicitly-deferred limitation (see CLAUDE.md), not a silent
        bug. Returns [] on any error — this is display-only, never allowed to affect
        trading."""
        try:
            history = await self._call_with_rate_limit_retry(
                lambda: self.api.get_portfolio_history(period="30D", timeframe="1H")
            )
            timestamps = history.timestamp or []
            equities = history.equity or []
            return [
                {"t": float(t), "equity": float(e)}
                for t, e in zip(timestamps, equities)
                if e is not None and float(e) != 0.0
            ]
        except Exception as e:
            logger.warning("get_portfolio_history failed: %s", e)
            return []

    async def get_latest_trades(self, tickers: list[str], feed: str = "delayed_sip") -> dict[str, tuple[float, datetime]]:
        """The latest trade's price and time (tz-aware) per ticker, in ONE data-API call. Default feed: Alpaca's free
        15-minute-delayed full-market (SIP) trades, which this plan can read outside regular hours (the free IEX
        feed shows the 4 pm quotes all night; real-time SIP is refused: 2026-12-08 probes). A ticker with no trade
        or an unusable price is left out. Errors propagate (a failed read must never look like a price)."""
        if not tickers:
            return {}
        raw = await self._call_with_rate_limit_retry(self.api.get_latest_trades, list(tickers), feed=feed)
        out: dict[str, tuple[float, datetime]] = {}
        for t, tr in (raw or {}).items():
            price = getattr(tr, "price", None)
            ts = getattr(tr, "timestamp", None)
            if tr is None or ts is None or not is_usable_price(price) or float(price) <= 0:
                continue
            when = pd.Timestamp(ts).floor("us").to_pydatetime()   # no nanosecond-drop warning
            if when.tzinfo is None:
                continue
            out[t] = (float(price), when)
        return out

    async def get_quote(self, ticker: str) -> float | None:
        """Latest Alpaca quote price (ask, falling back to bid), or None if neither is
        available -- callers must handle None; see Broker.get_quote's own note.

        REAL, LOAD-BEARING CALL SITES (docstring corrected 2026-08-31, GitHub #140 -- it
        previously claimed, wrongly, that nothing called this live; that claim was written
        during the 2026-08-08 audit and both call sites below either postdate it or were
        missed by it). Most routine quote fetching in this codebase does go through
        MarketDataFetcher.get_quote() (yfinance), but not these two:

          - OrderManager._log_unreconciled_fill (src/execution/order_manager.py) -- the
            2026-08-20 BEN-incident path. Supplies the honest "roughly where this traded"
            price recorded to trade_history for a real share-count delta whose actual
            Alpaca order couldn't be matched. That is a real-money reconciliation record.
          - web/app.py's _rebuy_legacy_positions -- sources the current price used to
            compute the rebought position's stop-loss and take-profit levels.

        Treat this as live code: it keeps the same rate-limit retry every other real
        AlpacaBroker call uses, and a behavior change here reaches both paths above."""
        quote = await self._call_with_rate_limit_retry(self.api.get_latest_quote, ticker)
        # A non-positive or non-finite ask is NOT a usable quote (fixed 2026-09-01,
        # full-codebase review) -- this used to None-check only, so Alpaca's documented
        # ask=$0 reading near a session boundary (the BEN incident, quoted in
        # web/app.py's _exit_order_maintenance_window_open) was returned as a real price
        # of 0.0. _rebuy_legacy_positions checks only `is None`, so 0.0 flowed through
        # into `stop_loss = round(price * (1 - sl), 2)` = 0.0; the notional buy has no
        # division by price so it executed fine, and the resulting position then failed
        # sync_exit_orders' `pos.stop_loss <= 0` guard forever -- a live position that
        # could never get a stop placed, against this project's mandatory-stop rule.
        # Falling through ask -> bid -> None lets every caller's existing None handling
        # do the right thing instead.
        for candidate in (quote.ap, quote.bp):
            if candidate is None:
                continue
            try:
                value = float(candidate)
            except (TypeError, ValueError):
                continue
            if is_usable_price(value) and value > 0:
                return value
        return None
