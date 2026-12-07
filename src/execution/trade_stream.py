"""Runs Alpaca's trade_updates stream with a reconnect backoff (2026-12-07).

alpaca-trade-api 3.2.0's own `TradingStream._run_forever` retries a dropped connection after 0.01 s,
forever, with no backoff. On 2026-12-04 (16:03-16:11 ET) the stream dropped, Alpaca answered
"HTTP 429 too many requests", and the bot tried again about every 0.4 s: 1,247 attempts in 8 minutes.
Alpaca's rate-limit guidance is exponential backoff with jitter. The library's loop also never
reconnects after `_consume` raises anything but a websockets error (its `_running` flag stays True
and the loop spins without reading the socket), and it leaves the socket open after a failed login.

`run_trade_stream` replaces `_run_forever` and drives the library's own pieces (`_start_ws`,
`_consume`, `close`, `_should_run`/`_running`/`_loop`; tests/test_trade_stream_backoff.py runs the
real 3.2.0 class through it, so a library upgrade that renames them fails there):
- after a failure it waits 1, 2, 4, ... up to 60 s, plus up to 25% at random;
- the wait goes back to 1 s only after a connection that stayed up STABLE_SECONDS;
- one WARNING when the stream goes down, a reminder every REMINDER_SECONDS while it stays down,
  and one WARNING when it's back, with how long it was down.
No fill is lost while it's down: OrderManager's REST polling keeps reading order status.
"""
import asyncio
import logging
import random
import time

logger = logging.getLogger(__name__)

FIRST_DELAY_S = 1.0
MAX_DELAY_S = 60.0
JITTER = 0.25             # up to this fraction added at random, so retries don't land in lockstep
STABLE_SECONDS = 60.0     # a connection must hold this long before the wait resets to FIRST_DELAY_S
REMINDER_SECONDS = 600.0  # while down, a reminder line this often
CONNECT_TIMEOUT_S = 30.0  # connect + login + listen; the library's login read has no timeout of its own
_MAX_DOUBLINGS = 16       # 2**16 s is far past the cap: keeps a days-long outage from overflowing a float


class _StreamEnded(Exception):
    """_consume returned without a stop request (it shouldn't): treated like a drop."""

    def __str__(self):
        return "stream ended without a stop request"


def backoff_delay(failures: int, rand: float) -> float:
    """The wait before the next attempt after `failures` failures in a row (1 = the first);
    `rand` in [0, 1) adds up to JITTER of it."""
    doublings = min(max(failures - 1, 0), _MAX_DOUBLINGS)
    base = min(MAX_DELAY_S, FIRST_DELAY_S * (2 ** doublings))
    return base * (1.0 + JITTER * rand)


def _describe(e: BaseException) -> str:
    text = str(e).strip()
    return f"{type(e).__name__}: {text}" if text else type(e).__name__


def _fmt_duration(seconds: float) -> str:
    s = int(round(max(seconds, 0)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{sec:02d}s"
    return f"{sec}s"


async def run_trade_stream(ws, *, sleep=asyncio.sleep, clock=time.monotonic, rand=random.random) -> None:
    """Keeps `ws` (an alpaca_trade_api TradingStream with its handler already subscribed) connected
    until its stop() is asked for. `sleep`, `clock` and `rand` are injectable for tests."""
    # The library's _run_forever sets these on start; subscribe_trade_updates/stop() rely on them.
    ws._loop = asyncio.get_running_loop()
    ws._should_run = True
    ws._running = False
    logger.info("trade_updates stream loop started (reconnects back off %g-%g s)", FIRST_DELAY_S, MAX_DELAY_S)

    failures = 0            # in a row, for the wait; reset only after a stable connection
    down_since = None       # clock() when the current outage began
    last_reminder = None
    failed_connects = 0     # connect attempts that failed during the current outage
    last_error = ""
    while True:
        if not getattr(ws, "_should_run", True):
            logger.info("trade_updates stream stopped")
            return
        connected_at = None
        try:
            await asyncio.wait_for(ws._start_ws(), CONNECT_TIMEOUT_S)
            ws._running = True
            connected_at = clock()
            if down_since is not None:
                logger.warning("trade_updates stream back after %s (%d failed reconnect attempt(s); last error: %s)",
                               _fmt_duration(connected_at - down_since), failed_connects, last_error)
                down_since = None
            await ws._consume()
            if not getattr(ws, "_should_run", True):
                logger.info("trade_updates stream stopped")
                return
            raise _StreamEnded()
        except Exception as e:  # noqa: BLE001 -- every failure reconnects; CancelledError still propagates
            last_error = _describe(e)
            try:
                await ws.close()
            except Exception as close_err:  # noqa: BLE001
                logger.debug("trade_updates stream close failed: %s", _describe(close_err))
                ws._ws = None
            ws._running = False
            now = clock()
            if connected_at is not None and now - connected_at >= STABLE_SECONDS:
                failures = 0
            failures += 1
            if connected_at is None:
                failed_connects += 1
            if down_since is None:
                down_since = now
                last_reminder = now
                failed_connects = 1 if connected_at is None else 0
                logger.warning("trade_updates stream down (%s) -- reconnecting with backoff; "
                               "fills still reach the bot through order-status polling", last_error)
            elif now - last_reminder >= REMINDER_SECONDS:
                last_reminder = now
                logger.warning("trade_updates stream still down after %s (%d failed reconnect attempt(s); "
                               "last error: %s)", _fmt_duration(now - down_since), failed_connects, last_error)
            else:
                logger.debug("trade_updates stream reconnect failed (%s)", last_error)
            await sleep(backoff_delay(failures, rand()))
