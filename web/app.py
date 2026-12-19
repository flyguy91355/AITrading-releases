"""Web dashboard server for AITrading system."""

import asyncio
import json
import logging
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from datetime import datetime, timedelta, time as dtime, date, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import requests

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import HTMLResponse, Response, RedirectResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config
from src.data.market_data import MarketDataFetcher
from src.data.insider_tracker import InsiderTracker
from src.data.news_feed import NewsFeed
from src.research.engine import ResearchEngine, _clamp_ai_stop_loss
from src.research.market_cap import market_cap_tier_label as _market_cap_tier_label
from src.research.quick_screen import quick_screen

# quick_screen() makes several yfinance calls with no timeout of their own (2026-08-03,
# live incident: a Full Scan run stalled indefinitely on a single ticker, no exception,
# no log line -- the try/except around each call site only catches a raised error, not a
# hang). asyncio.wait_for bounds the await itself; the underlying thread may linger a bit
# longer until the network call eventually gives up on its own, but the scan LOOP is no
# longer blocked waiting on it.
_QUICK_SCREEN_TIMEOUT_SECS = 15

# SQLite busy-retry window (2026-08-19, live incident: _run_pre_open_batch crashed with
# sqlite3.OperationalError: database is locked ~19 minutes into a live pre-open batch
# run, silently killing that morning's On Deck refresh -- the crashing write was a plain
# sqlite3 connection with no explicit `timeout=`, so it only internally retried for the
# module's implicit 5.0s default before giving up. This app has several independent
# async loops touching the same data/aitrading.db file (position updates, ai_log
# persistence, trade history, the watchlist cursor write that actually crashed) with no
# coordination between them, so a 5s window can genuinely be too short under real
# concurrent load. 20s gives real headroom without risking a hung request feeling stuck
# to a human waiting on it. Applied everywhere this app opens a sqlite3/aiosqlite
# connection to that shared file -- see also _ensure_wal_mode below, the other half of
# this same fix.
_SQLITE_TIMEOUT_SECS = 20.0

# How many ai_log inserts to let through before running the row-count prune (GitHub
# #154). Pruning on every single insert added a full "DELETE ... NOT IN (SELECT ...)"
# subquery to every log line -- hundreds per pre-open scan -- against the same shared
# database above. See _persist_log_entry.
_LOG_PRUNE_EVERY = 50

# How long cash stays committed to an accepted-but-unreconciled buy order before the
# commitment is dropped (2026-09-01, full-codebase review -- see
# DashboardState._pending_buy_reservations). Generous enough to cover a slow fill and
# the 10s reconciliation poll behind it, short enough that an order which never fills
# can't strand buying power for the rest of the session.
_PENDING_BUY_RESERVATION_TTL_SECONDS = 600.0

# Bounded wait for a just-submitted buy to report its real fill before the JSONL trade
# record is written (see DashboardState._log_buy_trade). A market order to a liquid
# name normally fills well inside this; if it doesn't, the record is still written from
# the pre-trade estimate exactly as before, so nothing is ever lost.
_BUY_FILL_CONFIRM_ATTEMPTS = 6
_BUY_FILL_CONFIRM_INTERVAL_SECONDS = 1.0
from src.research.rr_curve import dip_summary, price_sparkline, rr_at_price, rr_points, rr_sparkline


async def _quick_screen_with_timeout(ticker: str) -> tuple[bool, str, float | None, float | None] | None:
    """Shared wrapper for quick_screen() with the 15s hang-protection timeout above --
    extracted (2026-08-03) after the identical try/except block was independently
    copy-pasted into both _run_pre_open_batch's and _run_midday_rescan's inner chunk
    generators, including the same comment -- the exact "duplicated logic drifts"
    failure class this project has hit before (population floor, composite score,
    admission gates). Returns None on any error or timeout (caller should `continue`
    to the next ticker); returns quick_screen()'s real (passes, reason, sma_50, sma_200)
    tuple otherwise."""
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(quick_screen, ticker), timeout=_QUICK_SCREEN_TIMEOUT_SECS)
    except Exception as _qs_err:
        # Exception already covers asyncio.TimeoutError (an alias for the builtin
        # TimeoutError, itself an OSError subclass) -- no separate branch needed.
        logger.debug("Quick screen error/timeout for %s: %s", ticker, _qs_err)
        return None
from src.decision.signal_generator import SignalGenerator
from src.decision.risk_manager import RiskManager
from src.decision.portfolio import Portfolio
from src.decision.risk_tier import (
    apply_risk_tier_to_settings,
    compute_risk_tier_settings,
    restore_anchors_to_settings,
    risk_tier_label,
    RISK_TIER_DOTKEYS,
)
from src.decision.market_pause import (
    EVENING_CHECK_TIME,
    HISTORY_PERIOD,
    MARKET_PAUSE_DEFAULTS,
    NEVER_EVALUATED,
    MarketPauseConfig,
    MarketPauseState,
    MarketReadings,
    close_check_slot,
    chart_series,
    close_readings,
    coerce_sma_days,
    coerce_vix_level,
    current_readings,
    evaluate_close,
    evaluate_live,
    finished_closes,
    from_dict as _market_pause_from_dict,
    is_usable_quote,
    is_stale as _market_pause_is_stale,
    live_readings,
    market_pause_config,
    readings_to_dict,
    rejudge,
    status_text,
    to_dict as _market_pause_to_dict,
)
import src.strategy.stress_dip as sdip
import src.strategy.short_mirror as smir
import src.strategy.after_hours_stop as ahs
import src.strategy.volume_profile as vprof
import src.execution.broker_match as bmatch
from src.execution.order_manager import OrderManager, _is_regular_trading_hours
from src.execution.broker import OrderStatus
from src.execution.broker import Order as _BrokerOrder, OrderSide as _OrderSide, OrderType as _OrderType
from src.reporting.trade_logger import TradeLogger
from src.reporting import daily_report as dreport
from src.utils.watchlist_manager import WatchlistManager
from src.data.stock_universe import get_universe
from src.analytics.composition_benchmark import weighted_daily_return, is_usable_price
from src.analytics.trade_log_signal import classify_trade_signal
from src.update.version import read_local_version, write_local_version, is_newer
from src.update.release_client import fetch_latest_release, fetch_recent_releases
from src.update.apply import extract_release_archive, copy_updatable_files, requirements_changed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

# Real go-live date for THIS install, self-initializing rather than hardcoded
# (2026-08-20, closed at the source after a real incident on the AIShortTrading
# fork — see that project's CLAUDE_HISTORY.md 2026-08-20 entry). This constant used
# to be a literal date string; when AIShortTrading forked this file, that literal
# copied over verbatim and silently named AITrading's own 2026-07-12 inception
# instead of AIShortTrading's real one, distorting its annualized-P&L display AND
# its trade-history/win-rate filtering for a full day before anyone noticed. This
# file's own value (2026-07-12) is still correct for THIS install — the fix below
# doesn't change today's behavior here at all — but it closes the landmine at its
# source: the *next* fork of this file (whichever sibling it becomes) now inherits
# a self-initializing mechanism instead of a copy-pasted literal to forget to
# update. `_ACCOUNT_GENESIS_PATH` is a marker file (same presence-only-marker idea
# as `_FIRST_SCAN_MARKER` below): on a fresh clone's very first startup, no such
# file exists yet, so `_get_or_init_account_genesis()` writes TODAY's date and that
# becomes that install's own permanent genesis from then on. Both
# /api/portfolio-summary and /api/portfolio-health filter trade data to this
# cutoff — everything before it is leftover local-machine dev/test data that got
# rsync'd over during the initial deploy (both data/trade_history/*.jsonl and
# data/aitrading.db itself), never cleaned up, and would otherwise wildly distort
# both endpoints' numbers.
_ACCOUNT_GENESIS_PATH = Path("data/.account_genesis")


def _get_or_init_account_genesis(today_str: str) -> str:
    """Pure apart from the one file read/write: returns the persisted genesis date if
    `_ACCOUNT_GENESIS_PATH` already holds one, else writes `today_str` there and
    returns it -- so a fresh clone's very first startup permanently stamps its own
    real go-live date with zero manual configuration. `today_str` is passed in
    (rather than computed here) so this stays testable without mocking the clock."""
    try:
        existing = _ACCOUNT_GENESIS_PATH.read_text(encoding="utf-8").strip()
        if existing:
            return existing
    except FileNotFoundError:
        pass
    _ACCOUNT_GENESIS_PATH.parent.mkdir(parents=True, exist_ok=True)
    _ACCOUNT_GENESIS_PATH.write_text(today_str, encoding="utf-8")
    return today_str

# The Watchlist-removal redesign (2026-07-17, see CLAUDE.md) completely replaced the
# buy/sell decision mechanism — On Deck's continuous near-miss monitoring became the sole
# buy path, superseding the old scheduled-scan Watchlist logic entirely. /api/portfolio-
# health uses this to split win-rate into "all trades since go-live" vs "current
# architecture only", since trades before this date were decided by a fundamentally
# different, now-replaced system and blending them into one figure understates how the
# CURRENT logic is actually performing. Confirmed live (2026-07-20): all-time win rate was
# 42.9% (6/14), but trades since this date alone were 80% (4/5) — a large, real difference.
_CURRENT_ARCHITECTURE_START = "2026-07-17"

# Position.trade_id (the column _group_closed_trades groups by) didn't exist until
# 2026-07-27 -- any SELL row from a position that was still open when that column
# shipped has trade_id=NULL for its entire lifetime, and _group_closed_trades correctly
# has no choice but to count each such row as its own standalone trade (there's no id to
# group it by). Confirmed live (2026-07-30, user report): 69 of 105 real SELL rows have
# NULL trade_id, several of them genuinely fragmented tranches of the SAME original
# position (e.g. ONB: 4 separate "Stop loss hit" rows within 5 minutes on 2026-07-21) --
# each counting as its own win/loss instead of one combined trade, meaningfully
# distorting both win-rate figures. The LATEST real NULL-trade_id sell on record is
# 2026-07-27T17:55 -- every sell since has a real trade_id, confirming the migration
# fully self-healed by then. _closed_trades_since floors whatever cutoff it's given to
# this date so win-rate figures only ever include trades that CAN be accurately grouped,
# rather than silently inflating the trade count with known-fragmentable legacy rows.
_TRADE_ID_RELIABLE_SINCE = "2026-07-28"


async def _notify(title: str, message: str, priority: str = "default", tags: str = "") -> None:
    """Fire-and-forget push notification via ntfy.sh."""
    topic = os.getenv("NTFY_TOPIC", "")
    if not topic:
        return
    headers = {"Title": title, "Priority": priority}
    if tags:
        headers["Tags"] = tags
    try:
        async with httpx.AsyncClient(timeout=5.0) as _hc:
            await _hc.post(f"https://ntfy.sh/{topic}", content=message, headers=headers)
    except Exception as _ne:
        logger.debug("ntfy notification failed: %s", _ne)


# Load .env explicitly here (2026-07-22, auth gate) -- load_config() also calls
# load_dotenv() internally, but that only happens later when DashboardState() is
# constructed (after `app = FastAPI()` below), which would be too late for the
# SESSION_SECRET_KEY/DASHBOARD_PASSWORD reads a few lines down. load_dotenv() is
# idempotent, so this early call and the later one inside load_config() don't conflict.
from dotenv import load_dotenv as _load_dotenv
_load_dotenv(Path(__file__).resolve().parent.parent / ".env")

app = FastAPI(title="Hilton's AITrading Dashboard")
_static_dir = Path(__file__).parent / "static"
_static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=_static_dir), name="static")

# ── Auth gate (2026-07-22 -- GitHub issues #13/#14/#15/#16) ──────────────────────
# This dashboard places real Alpaca orders and holds Anthropic/Alpaca/Finnhub/NewsAPI
# credentials with zero authentication anywhere. The Hetzner firewall already restricts
# inbound to SSH + the tailscale0 interface (not exposed to the raw internet), but anything
# on the tailnet previously had full unauthenticated control. Adds a single shared-password
# login gate in front of every route (except /login itself and static assets) plus the
# WebSocket, using a signed session cookie (Starlette's SessionMiddleware, itsdangerous
# under the hood -- no server-side session store needed).
_SESSION_SECRET_KEY = os.environ.get("SESSION_SECRET_KEY", "")
_DASHBOARD_PASSWORD = os.environ.get("DASHBOARD_PASSWORD", "")
if not _SESSION_SECRET_KEY or not _DASHBOARD_PASSWORD:
    raise RuntimeError(
        "SESSION_SECRET_KEY and DASHBOARD_PASSWORD must both be set in .env before the "
        "dashboard can start -- see CLAUDE.md 'Dashboard Login Gate' for how these were "
        "generated and where to change them."
    )

_LOGIN_PAGE_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hilton's AITrading — Login</title>
<style>
  body { background:#0a0e17; color:#e5e7eb; font-family:system-ui,-apple-system,sans-serif;
         display:flex; align-items:center; justify-content:center; height:100vh; margin:0; }
  form { background:#1a2332; border:1px solid #2a3a4e; border-radius:10px; padding:32px;
         width:280px; box-shadow:0 8px 24px rgba(0,0,0,0.4); }
  h1 { font-size:18px; margin:0 0 20px; text-align:center; }
  input { width:100%; box-sizing:border-box; padding:10px 12px; border-radius:6px;
          border:1px solid #2a3a4e; background:#0a0e17; color:#e5e7eb; font-size:14px;
          margin-bottom:14px; }
  button { width:100%; padding:10px; border-radius:6px; border:none; background:#3987e5;
           color:#fff; font-size:14px; font-weight:600; cursor:pointer; }
  button:hover { background:#2a78d6; }
  .error { color:#e66767; font-size:12.5px; margin-bottom:12px; text-align:center; }
</style></head>
<body>
  <form method="post" action="/login">
    <h1>Hilton's AITrading Dashboard</h1>
    __ERROR_HTML__
    <input type="password" name="password" placeholder="Password" autofocus required>
    <button type="submit">Log In</button>
  </form>
</body></html>"""


@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    if request.session.get("authenticated"):
        return RedirectResponse("/")
    return _LOGIN_PAGE_HTML.replace("__ERROR_HTML__", "")


_LOGIN_FAILS: dict[str, list[float]] = {}   # GitHub #183: client IP -> recent failed-login times (monotonic s)
_LOGIN_WINDOW_S, _LOGIN_MAX_FAILS = 300, 5


def _login_locked_out(fails: list[float], now: float) -> bool:
    """5 wrong passwords inside 5 minutes locks that address out until the oldest one ages out."""
    return sum(1 for t in fails if now - t < _LOGIN_WINDOW_S) >= _LOGIN_MAX_FAILS


@app.post("/login")
async def login_submit(request: Request):
    import hmac as _hmac
    import time as _time
    ip = request.client.host if request.client else "?"
    now = _time.monotonic()
    fails = [t for t in _LOGIN_FAILS.get(ip, []) if now - t < _LOGIN_WINDOW_S]
    if _login_locked_out(fails, now):
        error_html = '<div class="error">Too many attempts -- wait a few minutes</div>'
        return HTMLResponse(_LOGIN_PAGE_HTML.replace("__ERROR_HTML__", error_html), status_code=429)
    form = await request.form()
    password = str(form.get("password", "") or "")
    # GitHub #183 (2026-12-02): constant-time compare.
    if password and _hmac.compare_digest(password.encode("utf-8"), _DASHBOARD_PASSWORD.encode("utf-8")):
        _LOGIN_FAILS.pop(ip, None)
        request.session["authenticated"] = True
        return RedirectResponse("/", status_code=303)
    _LOGIN_FAILS[ip] = fails + [now]
    error_html = '<div class="error">Incorrect password</div>'
    return HTMLResponse(_LOGIN_PAGE_HTML.replace("__ERROR_HTML__", error_html), status_code=401)


@app.get("/logout")
async def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/login")


# Paths reachable with no session -- the login page itself (or the redirect loop would
# never terminate) and static assets (PWA manifest/icons; harmless, and gating them would
# break "Add to Home Screen" before a first login on that device).
_AUTH_EXEMPT_PATHS = {"/login"}


@app.middleware("http")
async def _auth_gate(request: Request, call_next):
    path = request.url.path
    if path in _AUTH_EXEMPT_PATHS or path.startswith("/static/"):
        return await call_next(request)
    if not request.session.get("authenticated"):
        if path.startswith("/api/"):
            return JSONResponse({"error": "Not authenticated"}, status_code=401)
        return RedirectResponse("/login")
    return await call_next(request)


# Registered AFTER _auth_gate above so it becomes the OUTER middleware layer (Starlette
# applies middleware in reverse registration order -- the most recently added wraps
# everything registered before it) and therefore runs BEFORE _auth_gate on every request,
# populating request.session in time for _auth_gate to read it. https_only follows the same
# SSL_CERTFILE/SSL_KEYFILE env vars start.py checks (2026-07-23, real Tailscale-issued cert
# now available) -- True only when this process is actually being served over HTTPS by
# uvicorn, since a Secure-flagged cookie is never sent back by the browser over plain HTTP
# (would silently break login for local dev, which has no cert configured).
app.add_middleware(
    SessionMiddleware,
    secret_key=_SESSION_SECRET_KEY,
    https_only=bool(os.environ.get("SSL_CERTFILE") and os.environ.get("SSL_KEYFILE")),
    max_age=30 * 24 * 60 * 60,  # 30 days -- a personal, trusted-tailnet-only dashboard
)

INTER_STOCK_DELAY = 3
_DD_CACHE_PATH = Path("data/deep_dive_cache.json")
_REPORT_CACHE_PATH = Path("data/reports_cache.json")
_PRICE_DIRECTION_CACHE_PATH = Path("data/price_direction_cache.json")
_ON_DECK_CACHE_PATH = Path("data/on_deck_cache.json")
# Marks that a full pre-open/universe scan has completed at least once, ever, for this
# install (2026-07-21) -- presence alone matters, contents are just a human-readable
# timestamp for anyone poking at the filesystem, never read back programmatically.
_FIRST_SCAN_MARKER = Path("data/.first_scan_completed")
_ON_DECK_BLOCKED_CACHE_PATH = Path("data/on_deck_blocked_cache.json")
_ON_DECK_NOTES_CACHE_PATH = Path("data/on_deck_notes_cache.json")
_BUY_REASONING_CACHE_PATH = Path("data/buy_reasoning_cache.json")
_EVENT_MONITOR_COOLDOWN_CACHE_PATH = Path("data/event_monitor_cooldown_cache.json")
_MIDDAY_SCAN_FIRED_CACHE_PATH = Path("data/midday_scan_fired_cache.json")
_ON_DECK_STALE_DIP_LOW_CACHE_PATH = Path("data/on_deck_stale_dip_low_cache.json")
# Track 2 approaching-cross declines (2026-10-30) -- see _track2_decline_cooling.
_TRACK2_DECLINE_CACHE_PATH = Path("data/track2_decline_cache.json")
# Market buy pause state (2026-11-21) -- see src/decision/market_pause.py. Persisted so a restart
# mid-pause stays paused without waiting for a Yahoo fetch.
_MARKET_PAUSE_STATE_PATH = Path("data/market_pause_state.json")
# Log of every real promotion ATTEMPT (2026-07-21) -- repurposes the old "Candidates" tab,
# whose original data source (run_deep_dives -> _collect_buy_candidates) had zero live
# callers left anywhere in this file, a dead leftover from the pre-2026-07-17 Watchlist-era
# pipeline. Answers "why didn't X get bought" without needing to SSH and grep logs -- every
# time _attempt_near_miss_promotion actually fires, win or lose, one entry lands here.
_PROMOTION_ATTEMPTS_CACHE_PATH = Path("data/promotion_attempts_cache.json")
# Recent actionable signals (Signals / Action Items tabs), persisted across restarts
# (2026-07-21, per explicit request) -- previously reset to empty on every restart since
# active_signals was never saved anywhere.
_ACTIVE_SIGNALS_CACHE_PATH = Path("data/active_signals_cache.json")
# Daily portfolio-vs-market performance history (2026-07-21) -- one entry per trading day,
# captured once (piggybacking the existing daily-report trigger) so a single day's
# under/over-performance can be told apart from a genuine multi-week pattern. See
# CLAUDE.md for why this exists (a real day the portfolio badly lagged the market, and no
# way to tell if that was one-off or a trend). Kept forever, not capped -- this is exactly
# the kind of small (~1 row/day), long-lived series worth never trimming.
_PERFORMANCE_HISTORY_PATH = Path("data/performance_history.json")

# Populated in DashboardState.__init__ using configured universe_indexes
STOCK_UNIVERSE: list[str] = []


def _atomic_write_json(path: Path, obj, label: str, *, default=None) -> None:
    """Write `obj` to `path` as JSON so a reader can never see a partial file
    (2026-09-01, full-codebase review). Every one of these caches used to be written
    with a bare write_text, which truncates the real file and then streams into it --
    and several are saved fire-and-forget from asyncio.to_thread, so a single monitor
    tick could have two pool threads writing the same path at once. Measured on this
    dev box, two threads racing realistic ~135KB on-deck snapshots produced an
    unparseable file in 76 of 300 attempts; the loaders catch the parse error and
    return {}, so one bad race at the end of a session silently wipes the entire
    persisted On Deck list on the next restart. A mid-write process kill did the same
    with no concurrency needed.

    Writing to a per-writer temp file and os.replace-ing it into place makes each save
    all-or-nothing (os.replace is atomic on POSIX and on Windows), so concurrent savers
    simply resolve to last-writer-wins with a complete file, and a crash leaves the
    previous good file untouched. Callers keep their own fail-soft contract: a failed
    save warns and moves on, exactly as before."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(obj, default=default)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_text(payload, encoding="utf-8")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    except Exception as e:
        logger.warning("Failed to save %s: %s", label, e)


def _save_dd_cache(reports: dict) -> None:
    _atomic_write_json(_DD_CACHE_PATH, reports, "deep dive cache", default=str)


def _load_dd_cache() -> dict:
    try:
        if _DD_CACHE_PATH.exists():
            return json.loads(_DD_CACHE_PATH.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning("Failed to load deep dive cache: %s", e)
    return {}


def _save_report_cache(reports: dict) -> None:
    _atomic_write_json(_REPORT_CACHE_PATH, reports, "report cache", default=str)


def _load_report_cache() -> dict:
    try:
        if _REPORT_CACHE_PATH.exists():
            return json.loads(_REPORT_CACHE_PATH.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning("Failed to load report cache: %s", e)
    return {}


def _save_price_direction_cache(directions: dict) -> None:
    _atomic_write_json(_PRICE_DIRECTION_CACHE_PATH, directions, "price direction cache")


def _load_price_direction_cache() -> dict:
    try:
        if _PRICE_DIRECTION_CACHE_PATH.exists():
            return json.loads(_PRICE_DIRECTION_CACHE_PATH.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning("Failed to load price direction cache: %s", e)
    return {}


def _derive_stop_pct(entry_price: float, stop_loss: float, default_pct: float) -> float:
    """Each On Deck candidate's own stop-loss %, derived from Claude's real stop_loss
    recommendation at analysis time rather than one flat config value shared by every
    stock — added 2026-07-18 after confirming the real buy order uses report.stop_loss
    directly (TradeSignal(stop_loss=report.stop_loss, ...) in _attempt_near_miss_promotion),
    so the R/R gate that decides WHETHER to buy should reflect the same stop the trade will
    actually place, not an unrelated mechanical percentage. Returns default_pct (the global
    take_profit.stop_loss_pct config, as a whole percentage e.g. 5.0) if entry_price/stop_loss
    aren't usable — same "fall back to the flat rule rather than guess" behavior as before
    this field existed, for a fallback report or any malformed input."""
    if entry_price <= 0 or stop_loss <= 0 or stop_loss >= entry_price:
        return default_pct
    return (entry_price - stop_loss) / entry_price * 100


def _graduated_trail_pct(
    entry_price: float, current_price: float, start_pct: float, final_pct: float,
    t1_price: float | None, t2_price: float | None, t3_price: float | None,
    follow_tp_targets: bool,
) -> float:
    """Trail width (as a whole percentage, e.g. 2.0 = 2%) for the graduated trailing stop
    (2026-07-23), interpolated along a single curve from entry_price (start_pct — the
    stock's own derived stop-loss %) to t3_price (final_pct — final_tranche_trail_pct).
    Replaces the old 5%->4%->final-tranche-only-interpolation step function with one
    continuous curve covering the whole life of the trade, so a fast mover that reaches T1
    quickly no longer gets the same trail width as one that ground there over weeks.

    follow_tp_targets=False draws a straight line with just two anchors (entry, T3).
    follow_tp_targets=True additionally bends the curve through T1/T2 as checkpoints
    (trail width split evenly across the four anchor points) when both are available and
    sit strictly between entry and T3 — falls back to the straight line otherwise (missing
    data, or a corrupted/out-of-order target), same "don't guess" pattern as the rest of
    this file's defensive fallbacks. Returns start_pct (the widest, safest end of the
    range) if t3_price is missing or the entry->T3 range itself isn't valid."""
    if t3_price is None or entry_price <= 0 or t3_price <= entry_price:
        return start_pct

    if (follow_tp_targets and t1_price is not None and t2_price is not None
            and entry_price < t1_price < t2_price < t3_price):
        step = (start_pct - final_pct) / 3
        anchors = [
            (entry_price, start_pct),
            (t1_price, start_pct - step),
            (t2_price, start_pct - 2 * step),
            (t3_price, final_pct),
        ]
    else:
        anchors = [(entry_price, start_pct), (t3_price, final_pct)]

    if current_price <= anchors[0][0]:
        return anchors[0][1]
    if current_price >= anchors[-1][0]:
        return anchors[-1][1]

    for (p_lo, pct_lo), (p_hi, pct_hi) in zip(anchors, anchors[1:]):
        if p_lo <= current_price <= p_hi:
            progress = (current_price - p_lo) / (p_hi - p_lo)
            return pct_lo - progress * (pct_lo - pct_hi)

    return final_pct  # unreachable given the bounds checks above -- safe fallback regardless


def _profit_target_trail_pct(
    profit_target_hit: bool, dollar_target_trail_pct: float, graduated_pct: float,
) -> float:
    """Trail width (whole percentage) for the trailing-stop block (2026-07-24) -- once a
    position's dollar profit target has permanently latched (Position.profit_target_hit),
    this fixed, tighter percentage replaces the graduated entry->T3 curve for the rest of
    that position's life. See docs/superpowers/specs/
    2026-07-24-dollar-profit-target-trailing-stop-design.md."""
    return dollar_target_trail_pct if profit_target_hit else graduated_pct


def _on_deck_cooldown_active(cooldown: dict, ticker: str, now: datetime) -> bool:
    """Whether ticker is still within a stored cooldown-until timestamp (2026-08-18) --
    shared by both the On Deck backfill's generic reject cooldown and the longer
    above-gate-decline cooldown, so the two checks can't drift apart on comparison
    direction/inclusivity. A missing ticker (never cooled down) is never active. An
    expiry exactly equal to `now` is treated as already expired (strict `>`, not `>=`),
    matching the pre-existing `cooldown.get(ticker, now) <= now` check this replaces."""
    return cooldown.get(ticker, now) > now


def _dip_low_changed_meaningfully(old_low: float | None, new_low: float, refresh_pct: float) -> bool:
    """Whether new_low is a genuinely deeper dip low than old_low, worth firing a fresh AI
    dip-entry recommendation for (2026-07-23) -- a plain != comparison treated ANY drift
    (even a few cents of ordinary price noise as the rolling observation window slides) as
    new information, causing a real Claude call (_compute_ai_dip_entry) to re-fire
    repeatedly for what was essentially the same answer. Confirmed live: ALLY fired 4 times
    in under 2 hours with near-identical reasoning each time, its tracked low drifting by
    single-digit cents ($43.59 -> $43.44 -> $43.42 -> $43.40). Returns True only if new_low
    is at least refresh_pct% below old_low -- a genuinely deeper low, not noise. A missing or
    invalid old_low (no recommendation exists yet) always counts as meaningfully different,
    and a new_low that hasn't actually gotten lower never does."""
    if old_low is None or old_low <= 0:
        return True
    if new_low >= old_low:
        return False
    return (old_low - new_low) / old_low * 100 >= refresh_pct


def _stale_low_still_matches(
        remembered_stale_low: float | None, new_low: float, refresh_pct: float) -> bool:
    """Whether new_low is still essentially the SAME reference low Claude already
    judged stale (2026-08-31, full-codebase review) -- True only when it sits
    within refresh_pct% of the remembered stale low in EITHER direction.

    The old check reused _dip_low_changed_meaningfully directly, which is
    one-sided by design (a low only counts as "changed" by being DEEPER) -- correct
    for its own job of deciding when a fresh recommendation is worth paying for,
    but wrong as a staleness matcher: a genuinely NEW dip formed weeks later at
    HIGHER prices (the normal case after the stock rose -- e.g. stale low $50,
    stock recovers to $60, dips to $55) was misclassified as the same dead
    reference and free-evicted before _compute_ai_dip_entry -- the only code that
    can clear on_deck_stale_dip_low -- could ever run again, permanently killing
    the ticker's dip-recovery path until price crashed below the months-old low.
    That contradicted the feature's own documented intent ("only ever blocks a
    repeat ask about the SAME dead reference point, never a real new dip down the
    road" -- see _save_on_deck_stale_dip_low). A deeper-but-within-noise low still
    matches (same behavior as before); a low meaningfully different in either
    direction gets a fresh, real judgment. The memory itself is deliberately NOT
    cleared when a higher new dip stops matching -- if price later falls back to
    the old dead low, it is still the same dead reference and stays remembered."""
    if remembered_stale_low is None or remembered_stale_low <= 0 or new_low <= 0:
        return False
    return abs(new_low - remembered_stale_low) / remembered_stale_low * 100 < refresh_pct


def _ai_entry_initially_armed(price: float, ai_entry_price: float, arm_band_pct: float) -> bool:
    """Whether price counts as "close enough" to ai_entry_price to arm the promotion
    trigger -- shared threshold formula used both for a freshly-computed recommendation's
    starting state and for every later monitoring tick in _ai_entry_trigger below, so the
    two can't drift apart. True the instant price is below ai_entry_price scaled up by
    arm_band_pct% (0 means "must be strictly below the entry itself," matching the
    original 2026-07-28 DV-incident behavior before arm_band_pct existed)."""
    return price < ai_entry_price * (1 + arm_band_pct / 100)


def _ai_entry_trigger(
    price: float, ai_entry_price: float, seen_below: bool, arm_band_pct: float = 0.0,
) -> tuple[bool, bool]:
    """Whether an AI dip-entry promotion should fire this tick, and the updated
    ai_entry_seen_below tracking value to store (2026-07-28, DV incident).

    Claude is asked for a good entry PRICE, not necessarily one above the current price --
    it commonly recommends a support level BELOW where price has already recovered to by the
    time the recommendation is computed. Real incident: DV's AI recommendation reasoned about
    a low from 5.1 days ago and recommended entry $10.65 "near initial support," while price
    had ALREADY recovered to $11.27 by the time that recommendation was made. The old trigger
    (`price >= ai_entry_price`) was already satisfied the instant the recommendation existed,
    so the system bought immediately at the current $11.28 market price -- 6% above the level
    Claude actually reasoned about -- instead of ever waiting for a real pullback there.

    Requires a genuine rise UP THROUGH ai_entry_price: seen_below must have been True at some
    point (price observed close enough to the entry since the recommendation was made) before
    price reaching/crossing the entry counts as a real signal. A recommendation where price is
    already below the entry (or within arm_band_pct of it) at computation time starts
    pre-armed, matching the ordinary "waiting for it to rise" case this feature was designed
    for; a recommendation like DV's, where price is already well above the entry, starts
    unarmed and requires price to genuinely approach the entry first.

    arm_band_pct (2026-08-04, "trading a range" discussion) -- widens what counts as "close
    enough to arm" from requiring a full cross below ai_entry_price to getting within this
    many percent ABOVE it. 0 (default) preserves the original exact DV-incident-fix behavior.
    Real motivation: every dip-entry recommendation observed live in this project's first
    weeks of trading started unarmed (price already above entry when computed, since Claude
    reasons about a support level below wherever price has already recovered to) -- in a
    persistently rising market that never gives back even 1-3%, an unarmed candidate could
    wait indefinitely. This still requires PROOF price got genuinely close to the reasoned
    support level, just not the full round-trip back through it -- and if price is already
    within the band (at/above entry) the moment it arms, it fires that same tick rather than
    requiring an additional future rise past a level it's already sitting above.

    Returns (should_promote, updated_seen_below) — the caller stores the second value back
    onto the candidate regardless of the first, since "price got close enough to the entry"
    is itself worth remembering even on a tick that doesn't yet promote."""
    if _ai_entry_initially_armed(price, ai_entry_price, arm_band_pct):
        seen_below = True
    if price < ai_entry_price:
        return False, seen_below
    return seen_below, seen_below


def _not_yet_analyzed_today(report: dict | None, today_str: str) -> bool:
    """True if `report` (a single research_reports value, or None if the ticker has no
    entry at all) was NOT generated today -- the "genuinely new" filter for the
    mid-day re-scan feature (2026-07-31). A ticker already analyzed today by ANY pass
    (this morning's pre-open batch, the 12:30 re-analysis, an On Deck backfill check,
    a prior mid-day re-scan slot the same day) is skipped, so a mid-day re-scan only
    ever spends a real Claude call on tickers genuinely untouched today -- this is
    what keeps the feature's cost scoped to new opportunities rather than repeating
    analysis already done. See docs/superpowers/specs/2026-07-31-midday-rescan-design.md."""
    if report is None:
        return True
    return not report.get("generated_at", "").startswith(today_str)


def _on_shore_dated_today(report: dict, today_str: str) -> bool:
    """True if this research_reports entry belongs on today's On Shore list -- either it
    was genuinely analyzed today, or an automatic On Deck eviction surfaced it back onto
    On Shore today (`surfaced_at`, set by _mark_universe_reject).

    The single source of truth for that date test (2026-09-01, full-codebase review):
    it was independently spelled out at three sites (_on_shore_tickers, the On Shore
    backfill candidate filter, and the scan-completion count), which is exactly the
    drift _on_shore_tickers' own docstring already warns about. Deliberately NOT the
    same question as _not_yet_analyzed_today above -- that one asks "has a real Claude
    call already been spent on this ticker today" and must keep reading generated_at
    alone, which is why the two fields exist separately at all."""
    return (report.get("generated_at", "").startswith(today_str)
            or report.get("surfaced_at", "").startswith(today_str))


def _on_deck_population_floor(min_conviction: float, conviction_band: float) -> float:
    """The conviction floor for ADDING a candidate to On Deck -- deliberately below the
    real buy gate (min_conviction), so a "close but not quite" stock can be watched for
    a later re-analysis to push it over the line, per research.on_deck_conviction_band
    (2026-07-31, XRAY incident). Extracted into one shared function after this exact
    one-line calculation (min_conviction - conviction_band) was found independently
    duplicated in three separate places -- the pre-open population fill, the 60s
    intraday On-Shore backfill, and _refill_on_deck_from_shore (fired when a Settings
    save raises on_deck_max_size) -- and the third had silently drifted to not applying
    it at all, letting a 5.2-conviction stock (XRAY) onto On Deck with no floor check
    whatsoever. A single shared function means a future fourth call site can't
    independently forget this check the way that one did. Every real buy decision
    (_attempt_near_miss_promotion) still re-checks conviction fresh against the
    UNCHANGED min_conviction, not this floor -- being on On Deck only means "watched,"
    never "cleared to buy."
    """
    return min_conviction - conviction_band


def _on_deck_rr_floor_not_met(rr: float, required_rr: float, floor_margin) -> bool:
    """True if rr falls below THIS CANDIDATE'S OWN real, conviction-scaled buy gate
    (required_rr, from _required_rr) by more than research.on_deck_rr_floor_margin.
    Deliberately still keyed off the per-candidate required_rr rather than the flat
    research.min_risk_reward_ratio base value -- a stock's real gate can sit
    meaningfully above or below that flat base depending on its own conviction
    score. floor_margin of None (the default, unset) means no floor -- existing
    behavior (any R/R, however low, gets tracked as long as conviction and signal
    qualify) is unchanged until this is explicitly configured.

    Additive formula (floor = required_rr + floor_margin), not subtractive -- fixed
    2026-08-05, owner report: the original subtractive formula meant a POSITIVE
    floor_margin was needed to place the floor BELOW the gate, which read backwards.
    A negative floor_margin now means "this far below gate," matching intuition
    directly. There is no separate ceiling on the high side (removed the same
    evening) -- a candidate above its own gate is judged individually, see
    _on_deck_rr_above_gate and _on_deck_ai_gate_above_gate."""
    return floor_margin is not None and rr < required_rr + floor_margin


def _on_deck_rr_above_gate(rr: float, required_rr: float) -> bool:
    """True if rr has risen above THIS CANDIDATE'S OWN real, conviction-scaled buy
    gate (required_rr) -- gates whether a real Claude call
    (recommend_on_deck_retention, via the shared _on_deck_ai_gate_above_gate helper)
    is worth spending to judge whether this is still a good buy, rather than a fixed
    numeric ceiling or a grace-period timer (both tried and explicitly rejected the
    same evening -- owner: "i dont like the timer.. lets do this instead...
    whenever it isnt a good buy any more.. then evict it"). No margin parameter --
    the real gate is the one and only threshold here, unlike the floor check above.

    Used at exactly 2 real call sites: the persist-check retention sweep (any
    already-listed candidate), and _backfill_on_deck_from_on_shore specifically (the
    one admission path where a candidate has a genuine track record of having been
    watched rise past its own gate before getting bumped for an unrelated reason).
    The other 3 admission sites check this too, but mechanically exclude on True
    rather than asking Claude -- a candidate found above its own gate there has no
    such track record (owner: "ai is for a stock that has risen up past the gate,"
    not one simply discovered already above it)."""
    return rr > required_rr


def _on_shore_live_rr(entry_price: float, stop_loss: float, fair_value: float,
                       live_price: float, default_stop_pct: float,
                       atr_pct: float = 0.0, stop_atr_min_mult: float = 1.0,
                       reward_atr_max_mult: float = 6.0) -> float:
    """Same free (no-Claude), live-quote R/R math get_today_scan_rejects already
    computes for the On Shore tab itself (see that endpoint's own docstring) --
    derives this stock's own stop % from Claude's last real entry/stop
    recommendation, then re-applies that % to the CURRENT live price rather than
    trusting the frozen entry_price a stale scan captured this morning. Shared
    here (2026-08-26) so _backfill_on_deck_from_on_shore's new pre-AI-call gate
    (see _on_shore_backfill_worth_ai_check) can't drift from the On Shore tab's
    own already-proven live R/R formula. Returns 0.0 for any missing/malformed
    input rather than raising -- callers treat 0.0 as "not (yet) buyable".

    Volatility-bounded like every other R/R gate (fixed 2026-08-31, full-codebase
    review) -- the 2026-08-28 bounded-R/R migration converted the On Shore
    endpoint itself to compute_bounded_rr but missed this helper, so the free
    backfill pre-gate compared an UNBOUNDED live rr against the BOUNDED rr the
    eviction paths store in _on_deck_backfill_declined_at_rr. Since a bound only
    ever lowers rr, any candidate whose ATR cap binds trivially cleared
    _backfill_rr_changed_meaningfully's "genuine new high past the declined
    level" check with zero real price change -- re-opening the exact evict->
    re-add repeat-spend thrash the MGY fixes closed. atr_pct=0.0 (a candidate
    with no volatility data) falls back to the plain unbounded ratio, same as
    compute_bounded_rr itself."""
    if entry_price <= 0 or stop_loss <= 0 or fair_value <= 0 or live_price <= 0:
        return 0.0
    stop_pct = _derive_stop_pct(entry_price, stop_loss, default_stop_pct)
    live_stop = live_price * (1 - stop_pct / 100)
    risk = live_price - live_stop
    if risk <= 0:
        return 0.0
    return compute_bounded_rr(
        risk, fair_value - live_price, atr_pct,
        stop_atr_min_mult, reward_atr_max_mult, live_price)


def _backfill_rr_changed_meaningfully(
        last_declined_rr: float | None, new_rr: float, refresh_pct: float) -> bool:
    """Whether new_rr is a genuinely higher R/R than last_declined_rr, worth re-asking
    Claude about (2026-08-27, MGY incident) -- mirrors _dip_low_changed_meaningfully's
    exact shape (a real percentage move required, not a bare inequality), applied to a
    RISING R/R instead of a falling dip low. _on_shore_backfill_worth_ai_check's own
    original docstring already claimed to mirror that pattern, but its actual
    implementation was a bare `rr <= last_declined_rr` check -- zero margin, so any
    live-quote noise (a fraction of a cent of price movement) counted as a "new high"
    and re-opened a real Claude call. Confirmed live: MGY's free R/R bounced
    2.67->2.05->2.64->2.60->2.63->2.67->2.71 across one trading day, each swing firing a
    fresh real re-analysis, auto deep-dive, and dip-entry pricing call for what was
    substantively the same "mechanically inflated by price decay, not genuine value"
    situation Claude had already judged minutes or hours earlier. Returns True only if
    new_rr is at least refresh_pct% above last_declined_rr -- a genuinely higher ratio,
    not noise. A missing/invalid last_declined_rr (nothing declined yet) always counts
    as meaningfully different, and an rr that hasn't actually risen never does."""
    if last_declined_rr is None or last_declined_rr <= 0:
        return True
    if new_rr <= last_declined_rr:
        return False
    return (new_rr - last_declined_rr) / last_declined_rr * 100 >= refresh_pct


def _on_shore_backfill_worth_ai_check(
        rr: float, required_rr: float, floor_margin, last_declined_rr, refresh_pct: float = 0.0) -> bool:
    """True only if a FREE, no-Claude R/R check justifies spending a real
    analyze_stock() call on this On Shore backfill candidate (2026-08-26,
    cost-reduction redesign -- see _on_deck_backfill_declined_at_rr's own
    __init__ comment for the full live incident this replaces).

    Two conditions, both required, mirroring the owner's own explicit design:
    "i want it calculated the only time an ai call is made is after its found
    to be buyable. then 1 ai call, if rejected that call is valid until
    something changes in that stock to make it more likely is a buy... with
    the absolute least amount of ai calls possible."

    1. rr must already clear this candidate's own real gate on FREE data (the
       same floor _on_deck_rr_floor_not_met already uses elsewhere in this
       pipeline) -- a candidate that isn't even mechanically buyable yet gets
       zero Claude spend, not a call every few minutes regardless.
    2. If Claude already declined this exact ticker at some past free rr
       level (last_declined_rr), rr must have risen to a genuine NEW HIGH
       past that level by at least refresh_pct% (2026-08-27, MGY incident --
       see _backfill_rr_changed_meaningfully's own docstring for the real
       live incident this margin fixes; a bare `rr <= last_declined_rr`
       check with zero margin let live-quote noise re-trigger a real Claude
       call repeatedly for the same substantive situation). Mirrors this
       codebase's own established _dip_low_changed_meaningfully pattern
       exactly, just applied to a rising R/R instead of a falling dip low.
    """
    if _on_deck_rr_floor_not_met(rr, required_rr, floor_margin):
        return False
    if not _backfill_rr_changed_meaningfully(last_declined_rr, rr, refresh_pct):
        return False
    return True


def _on_deck_rr_ceiling_exceeded(rr: float, required_rr: float, ceiling_margin: float) -> bool:
    """True if rr exceeds required_rr by more than ceiling_margin -- a small tolerance
    band a first-look candidate (no track record) is mechanically admitted within,
    just above its own real gate, before the harder mechanical exclude kicks in
    (2026-08-20, owner request/design). Reintroduces the SHAPE of the flat
    ceiling-margin design removed 2026-08-05 (that one was found broken -- KEY evicted
    for landing exactly on its own gate, EQR/ALLY/SBRA evicted despite their real gates
    being far higher, since it compared against one ABSOLUTE flat number rather than
    each candidate's own conviction-scaled gate) but brought back as a per-candidate
    RELATIVE margin (matching how the floor margin below already works) and
    deliberately much smaller in magnitude (owner-set default 0.15, was 0.3) --
    scoped narrowly to catch genuine "basically at the gate" noise, confirmed against a
    real day's rejections before this was built: only 2 of 20 above-gate first-look
    rejections that day were within 0.10 of their own gate; the rest were 15-120% over
    -- the genuine "price already fell toward the stop, mechanically inflating the
    ratio" pattern this design must keep excluding regardless of the new tolerance.

    Used ONLY at the 3 mechanical-exclude admission sites _on_deck_rr_above_gate's own
    docstring names (the fresh universe-scan result, the startup cache restore, the
    on-demand Settings-triggered refill) -- replaces a bare _on_deck_rr_above_gate
    check as the reject condition at exactly those 3 sites. The AI-judgment sites
    (persist-check retention, On-Shore backfill, the buy trigger, the continuous
    above-gate recheck) are deliberately untouched -- those already ask a real,
    per-candidate judgment call instead of applying a blunt numeric line, so a small
    tolerance band adds nothing there."""
    return rr > required_rr + ceiling_margin


def _on_deck_composite_score(
    conviction: float, margin_of_safety_pct: float, rr: float, required_rr: float,
) -> float:
    """The valuation/R/R-aware composite score used to rank On Deck and On Shore
    candidates against each other (2026-07-31) -- conviction plus a margin-of-safety
    and R/R-vs-gate bonus. Extracted so DashboardState's own ranking helper and
    _backfill_on_deck_from_on_shore's local _shore_score share one formula instead of
    each maintaining their own copy that could drift -- the exact failure class the
    XRAY population-floor incident (above) was caused by, just in the composite-score
    formula instead of the population floor.

    The (rr - required_rr) term is capped at 0 once rr clears required_rr (fixed
    2026-08-12, OKE/BMY incident) -- previously uncapped, so a candidate far above its
    own gate (rr=2.43 vs. required 2.04, say) scored unboundedly higher the further
    above it sat, purely from valuation math, ahead of a candidate still genuinely in
    the qualifying watch range working toward its gate. This contradicted this
    project's own established stance elsewhere that "above the gate" is ambiguous, not
    simply better -- see _on_deck_rr_above_gate and the "AI is for a stock that has
    risen up past the gate" judgment-call design a few sections up in CLAUDE.md's
    On Deck Buy Pipeline section. Reaching the gate is now this score's ceiling for
    the R/R term; a candidate already past it gets no further bonus for having run
    even further, so ranking among already-qualified candidates falls to conviction
    and margin of safety instead of an unbounded R/R blowout. Below the gate, the
    term is unchanged (still a real, uncapped penalty -- further below the gate is
    still genuinely worse)."""
    rr_vs_gate = min(rr - required_rr, 0.0)
    return conviction + margin_of_safety_pct / 10 + rr_vs_gate * 2


def _on_deck_ranking_key(
    conviction: float, margin_of_safety_pct: float, rr: float, required_rr: float,
    min_conviction: float,
) -> tuple[bool, float]:
    """Ranking key for filling/trimming/swapping On Deck (2026-07-31, XRAY-adjacent
    fix) -- a candidate that actually clears the real buy gate (conviction >=
    min_conviction) must always outrank one that doesn't, regardless of composite
    score. Without this, a watch-only candidate (population-floor-eligible per
    _on_deck_population_floor above, but below the real buy gate) with a strong R/R or
    margin of safety could crowd out, or even bump via the weakest-member swap, a
    candidate that would actually clear a real promotion attempt right now -- a real,
    live risk once research.on_deck_conviction_band is widened enough to admit
    watch-only candidates that Claude's own scores actually produce (see the XRAY
    incident above for why a narrow band never triggered this in practice before).
    Returns (is_buy_eligible, composite_score); Python tuple comparison naturally
    ranks every True ahead of every False, falling back to the composite score only to
    break ties within the same tier -- this holds for a plain sort/min() as well as a
    threshold check like `challenger_key < (weakest_tier, weakest_score + margin)`,
    since the tier (first element) is always compared before the score."""
    is_buy_eligible = conviction >= min_conviction
    composite = _on_deck_composite_score(conviction, margin_of_safety_pct, rr, required_rr)
    return (is_buy_eligible, composite)


def _stop_loss_tightened(new_stop: float, current_stop: float) -> bool:
    """True if new_stop is strictly tighter (closer to the market, i.e. higher) than
    current_stop -- 2026-07-31, AI-chosen stop-loss/TP feature. A stop-loss is a price
    floor below the market; raising it means less room before it triggers, i.e. MORE
    protective. This is the tighten-only guardrail for AI re-analysis adjustments on an
    already-held position: a looser (lower) suggestion is never applied, matching the
    same one-way-ratchet invariant the existing graduated trailing stop already
    follows. See docs/superpowers/specs/2026-07-31-ai-chosen-stop-loss-tp-design.md."""
    return new_stop > current_stop


def _reconcile_ai_take_profit_targets(
    current_targets: list[float], fresh_targets: list[float],
) -> list[float]:
    """Applies a fresh AI-recommended take-profit ladder to an already-held position
    without corrupting the tranche-count invariant len(pos.take_profit_targets) encodes
    (fixed 2026-08-08, GitHub #55) -- a fresh analyze_stock() call always returns a
    full-length ladder computed off the current price, with no concept of which
    tranches THIS position has already sold. The old code (`pos.take_profit_targets =
    report.take_profit_targets`, unconditional) reset an already-partially-exited
    position's target list back to full length on every re-analysis (the periodic
    sweep, or either event trigger) -- the next sync_exit_orders pass then treated it
    as an untouched, freshly-bought position and re-split the already-reduced
    remaining shares into thirds again, replacing correctly-sized post-T1/T2 orders
    with wrong-sized ones, and silently un-firing the dashboard's T1/T2 badges for a
    tranche that had genuinely already sold and banked its proceeds. Same class of
    corruption as the RRC/ONB incident (stop-driven closures popping targets
    incorrectly), reintroduced through this different, newer feature.

    Preserves the CURRENT remaining-tranche count, refreshed with the AI's new price
    estimates for however many tranches remain -- mirrors this codebase's own existing
    front-popped-as-tranches-fire convention (targets shrink from the front as each
    tranche fires; the LAST element is always the final-tranche price) by taking the
    fresh ladder's own trailing N entries, so the prices update but the count doesn't.

    A position already down to 0 remaining targets (final tranche, riding the
    graduated trailing stop only per this codebase's own Exit Order System design --
    "After TP2 fires, NO fixed TP order is placed") never gets a target re-injected
    here regardless of what the AI recommends -- that's a deliberate, permanent state
    for that position, not something a routine re-analysis should accidentally
    resurrect a TP order for."""
    remaining = len(current_targets)
    if remaining == 0:
        return []
    if len(fresh_targets) < remaining:
        return current_targets
    return fresh_targets[-remaining:]


def _dip_recovery_dedup_cleared(
    failed_low: float | None, current_low: float,
    failed_at_price: float | None, current_price: float,
    recovery_retry_pct: float,
) -> bool:
    """Whether a dip-recovery promotion attempt should be allowed to re-fire for a candidate
    that already had one fail (2026-07-23) -- replaces a plain equality check
    (failed_low == current_low) that left a recovering candidate stuck indefinitely whenever
    its dip's own low hadn't changed, no matter how far price had since recovered past the
    level where the last attempt failed (confirmed live: DV, conviction and R/R both
    clearing their gates, stuck for hours since its low never printed a new value). Mirrors
    the escape hatch the no-dip trigger already had (no_dip_failed_at_pct_gain/
    no_dip_failed_at_up_count require the tracked measure to grow further, not just stay
    elevated) — the dip-recovery trigger had no equivalent until now.

    Returns True (a fresh attempt IS allowed) if EITHER the low has genuinely moved (a new
    low forming is real new information on its own, regardless of price), OR price has
    recovered at least recovery_retry_pct% further past the price recorded at the moment of
    the last failed attempt. Returns False (stay deduped) if the low is unchanged and either
    there's no recorded failed-attempt price to compare against (a candidate that predates
    this field) or price hasn't recovered far enough past it yet."""
    if failed_low is None or failed_low != current_low:
        return True
    if failed_at_price is None or failed_at_price <= 0:
        return False
    return current_price >= failed_at_price * (1 + recovery_retry_pct / 100)


def _dip_low_too_stale(low_t: float, now_ts: float, max_age_days: float) -> bool:
    """Whether dip_summary's tracked low is too old to represent a genuine, CURRENT dip
    (2026-07-28, RRC/OVV incident) — the mechanical "retracement" on_deck_entry_mode's own
    version of the staleness judgment "ai" mode now gets from Claude (see
    recommend_dip_entry's docstring for the full incident writeup). Mechanical mode has no
    Claude call in its path at all to reason about elapsed time the way the AI mode's prompt
    now does, so there's no way to let it "judge" staleness — a hardcoded recency floor is
    the only fix available here, same idea as this mode's other hardcoded knobs
    (on_deck_retracement_pct, on_deck_no_dip_pct_gain, on_deck_up_ticks_needed). Deliberately
    NOT applied to "ai" mode's own trigger path — that mode's whole point is letting Claude
    judge genuineness dynamically per the user's explicit direction ("it needs to be in an
    uptrend, how many days AI can figure out"), and gating it with a second, hardcoded cutoff
    on top of that judgment would just reintroduce the fixed-cutoff approach already rejected
    there. max_age_days <= 0 disables the check entirely (every low counts as fresh) — same
    "0 means off" convention as wash_sale_cooldown_days."""
    if max_age_days <= 0:
        return False
    return (now_ts - low_t) / 86400 > max_age_days


def _price_clears_block_breakout(
    current_price: float, ref_peak: float | None, breakout_pct: float,
) -> bool:
    """Whether a manually-removed On Deck ticker has demonstrably broken out of its stale
    situation, for free (2026-07-29, FNB discussion) -- user pushback on the removal
    dialog's blunt "N days"/permanent block: "can we use no cost price adjustments to see
    if its out of the long dip?" ref_peak is the resistance level (the dip_summary peak,
    or the ticker's own price if no dip was tracked) captured at removal time -- clearing
    it by a real margin, not just noise, confirms the stock is no longer stuck recovering
    toward that old level. None/zero/negative ref_peak means no reference was ever
    captured (e.g. no price history existed yet at removal time) -- can't auto-clear,
    falls back to the existing time-based block only."""
    if ref_peak is None or ref_peak <= 0:
        return False
    return current_price >= ref_peak * (1 + breakout_pct / 100)


def _normalize_block_entry(raw) -> dict:
    """Normalizes a loaded on_deck_blocked value into the current {"until", "ref_peak"}
    shape (2026-07-29) -- the stored value used to be a bare ISO string (temporary block)
    or None (permanent block) before the price-based breakout check above needed
    somewhere to keep a reference peak. Old cache files on disk still have the legacy
    shape, so this keeps them working without a migration script: a legacy None/string
    becomes a dict with ref_peak=None (no reference ever captured, matching pre-2026-07-29
    behavior exactly -- time-based expiry only), and an already-current dict passes
    through, defaulting a missing ref_peak key to None."""
    if isinstance(raw, dict):
        return {"until": raw.get("until"), "ref_peak": raw.get("ref_peak")}
    return {"until": raw, "ref_peak": None}


def _group_closed_trades(rows: list[tuple]) -> list[dict]:
    """Groups raw trade_history SELL rows into one logical trade per real buy (2026-07-29,
    Win/Loss dashboard stat fix) -- direct user request, stated twice: "no dont do each
    1/3 2/3 trades.. thats not accurate" / "make sure the 1/3 2/3 and full sale all go
    the 1 buy". A single position that banks a profitable T1, a profitable T2, then a
    losing final-tranche close used to count as 2 wins + 1 loss (3 separate "trades")
    instead of being judged by its combined outcome. Position.trade_id (shipped
    2026-07-27) is stamped on every tranche of the same original buy, so this sums pnl
    per trade_id and classifies the GROUP's total as one win or one loss.

    rows: (trade_id, ticker, pnl) tuples, straight from the trade_history table.
    Rows with trade_id is None (pre-migration legacy rows, before this column existed)
    each count as their own standalone trade, same as the original per-row behavior --
    there's no id to group them by. A None pnl contributes nothing to its group's total
    (treated as 0, not as a loss); a standalone (no trade_id) row with no pnl at all has
    nothing usable to judge and is dropped entirely, not silently counted as a loss.

    Order is preserve-first-seen per trade_id -- callers that want most-recent-trade-
    first should query rows already sorted timestamp DESC (see _closed_trades_since),
    so each trade's own most recent tranche is the first row encountered for its id.

    Returns one dict per closed trade: {trade_id, ticker, total_pnl, is_win}. A row may carry
    a 4th element, its timestamp (2026-12-04): the trade then also gets "closed_at", its
    first-seen (latest, under DESC order) tranche's time, so short trades can be merged in by
    time (_merge_closed_trades)."""
    grouped: dict[str, dict] = {}
    trades: list[dict] = []
    for row in rows:
        trade_id, ticker, pnl = row[:3]
        stamp = {"closed_at": row[3]} if len(row) > 3 else {}
        if trade_id is None:
            if pnl is not None:
                trades.append({"trade_id": None, "ticker": ticker,
                                "total_pnl": pnl, "is_win": pnl > 0, **stamp})
            continue
        if trade_id not in grouped:
            grouped[trade_id] = {"trade_id": trade_id, "ticker": ticker, "total_pnl": 0.0, **stamp}
        if pnl is not None:
            grouped[trade_id]["total_pnl"] += pnl
    for trade in grouped.values():
        trade["is_win"] = trade["total_pnl"] > 0
        trades.append(trade)
    return trades


def _loss_retrigger_should_fire(
    pnl_pct: float,
    loss_trigger_pct: float,
    retrigger_step_pct: float,
    worst_pct_since_last_fire: float | None,
    cooldown_active: bool,
) -> bool:
    """Whether an underwater position's event-triggered re-analysis should fire right now
    (2026-07-29, user request following the IVZ incident: "when a stock gets under entry
    by 2-3%... does it do an analysis... to see if it's worth keeping"). cooldown_active
    (position_monitor_event_cooldown_minutes, shared with the existing profitable-side
    event trigger) is the SOLE primary gate — mirrors that profitable-side trigger's own
    design exactly. The only way to fire again before the cooldown elapses is a
    materially deeper loss: at least retrigger_step_pct further past whatever loss level
    last triggered a fire, since that's a genuinely new situation the AI hasn't weighed in
    on yet (explicit user request: "maybe another [check] at 4% if it reaches that.. ai
    might say sell") — never a substitute for the cooldown itself.

    **Fixed same day (IVZ incident)** — an earlier version treated
    worst_pct_since_last_fire=None as an automatic bypass ("never fired before, so always
    fire"), paired with a caller that cleared that tracking to None the instant a
    position recovered even slightly above the raw threshold. Live-caught: IVZ's P&L
    oscillated right around -3.0% (noise between roughly -2.9% and -4.1%) for hours —
    every tiny tick back above -3.0% cleared the tracking, and every dip back below it
    was then treated as a brand-new "first crossing," firing immediately and bypassing an
    ALREADY-ACTIVE cooldown from the previous fire. 17 real Claude calls fired on IVZ
    alone in one day, nearly all of them wasteful repeats of the same unchanged
    situation. None now means only "no deepening reference to compare against" — it can
    no longer bypass an active cooldown by itself.

    pnl_pct: the position's current unrealized P/L % (negative when underwater).
    worst_pct_since_last_fire: the pnl_pct value recorded at the last fire, or None if
    this ticker has never fired yet."""
    if pnl_pct > -loss_trigger_pct:
        return False
    if not cooldown_active:
        return True
    return worst_pct_since_last_fire is not None and pnl_pct <= worst_pct_since_last_fire - retrigger_step_pct


def _in_exit_order_maintenance_window(now, pre_open_batch_time, market_close, is_holiday: bool) -> bool:
    """Pure decision behind DashboardState._exit_order_maintenance_window_open (2026-07-30,
    BEN incident) -- True during real market hours OR the pre-open window leading up to
    it, False on a weekend/holiday or during genuinely dead overnight hours. See the
    method's own docstring for the full incident (a stale/degenerate overnight Alpaca
    quote drove a real, if ultimately mitigated, false stop-loss cascade on BEN with no
    genuine price move behind it at all).

    now: an ET-aware datetime (from DashboardState._now_et()).
    pre_open_batch_time / market_close: plain time objects.
    is_holiday: DashboardState._is_holiday, already resolved by the caller."""
    if now.weekday() >= 5 or is_holiday:
        return False
    return pre_open_batch_time <= now.time() < market_close


def _required_rr(conviction: int, min_conviction: int, base_rr: float, step: float, floor: float) -> float:
    """Conviction-scaled R/R threshold (2026-07-18) — a flat min_risk_reward_ratio applied
    identically to every stock doesn't account for how much more (or less) confident Claude's
    thesis is; a stock right at the conviction minimum still needs the full base_rr margin of
    safety, but each conviction point above that earns a small reduction, since a stronger
    thesis needs less reward-to-risk cushion to be worth taking. Reduction is deliberately
    modest (small step, floored well above 1.0) — this narrows the gap for an
    already-qualified high-conviction stock, it never turns R/R into a rubber-stamp. Never
    adjusts for conviction below min_conviction (that path is already rejected by the
    conviction gate itself before this would ever be evaluated)."""
    extra_conviction = max(0, conviction - min_conviction)
    return max(floor, base_rr - extra_conviction * step)


def compute_bounded_rr(
    risk: float, reward: float, atr_pct: float,
    stop_atr_min_mult: float, reward_atr_max_mult: float,
    price: float,
) -> float:
    """R/R with both sides bounded to this ticker's own recent volatility (2026-08-28,
    volatility-bounded R/R design -- see docs/superpowers/specs/2026-08-28-volatility-
    bounded-rr-design.md for the incident this fixes: a real scan of 1,500+ tickers
    produced zero qualifying candidates because R/R was computed from two fully
    independent numbers with no volatility anchor, scattering it from -4.6 to +6.6
    with almost nothing landing near any gate).

    `risk` is floored at atr_pct * stop_atr_min_mult -- defense in depth alongside
    _volatility_scaled_stop_bounds' own clamp on the REAL stop-placement value (this
    catches a stale cached report from before that fix, or an install with
    ai_chosen_stop_tp_enabled off, where the real stop is a flat, non-volatility-aware
    percentage). `reward` is capped at atr_pct * reward_atr_max_mult -- there is no
    existing bound on the reward side anywhere else, so this is the only place an
    outlier valuation gap gets tamed. A negative reward (a genuinely weak or
    contradictory setup) is left untouched -- the cap only ever lowers an excessive
    positive value, never raises a negative one.

    Falls back to the plain, unbounded ratio when atr_pct <= 0 (matches every other
    market-data-dependent guard in this codebase's fail-toward-prior-behavior
    convention) -- identical to every inline `reward / risk` this function replaces,
    for any candidate this project doesn't yet have volatility data for.

    `price` (added 2026-08-31, full-codebase review) converts atr_pct into the same
    DOLLAR units risk/reward are in before bounding. atr_pct is a percent-of-price
    number (market_data._compute_atr_pct returns `atr / last_close * 100`), but every
    caller passes risk/reward as dollar deltas (entry - stop, fair_value - entry) --
    the original implementation compared the two directly, so the bounds were only
    dimensionally correct for a stock trading near $100/share: a $400 stock with 2%
    ATR had its reward capped at $12 (2.0 x 6.0) instead of the intended 6xATR = $48,
    making it structurally unable to clear any ~2.1 gate, while a $10 stock got its
    risk floored at 40% of price, crushing its ratio ~8x. The engine-side sibling
    (_volatility_scaled_stop_bounds) always worked percent-vs-percent, confirming the
    intended semantics. price <= 0 falls back to the unbounded ratio, same
    fail-toward-prior-behavior convention as atr_pct <= 0.

    risk <= 0 returns 0.0, matching the convention every existing inline call site
    already used before this fix."""
    if risk <= 0:
        return 0.0
    if atr_pct > 0 and price > 0:
        atr_dollars = price * atr_pct / 100.0
        risk = max(risk, atr_dollars * stop_atr_min_mult)
        reward = min(reward, atr_dollars * reward_atr_max_mult)
    return reward / risk


def _rr_bound(atr_pct: float, stop_atr_min_mult: float, reward_atr_max_mult: float):
    """Builds the `(risk, reward, price) -> float` callable `rr_curve` takes as its
    `bound` argument (2026-09-01, full-codebase review), closing over ONE candidate's
    volatility figure and the configured multipliers.

    Exists so the chart/sparkline reconstructions produce the same bounded number every
    live R/R gate already uses, without rr_curve importing web/app.py and without the
    bound formula being re-implemented anywhere. Call it per candidate -- each call
    makes its own closure, so there is no shared-loop-variable capture."""
    return lambda risk, reward, price: compute_bounded_rr(
        risk, reward, atr_pct, stop_atr_min_mult, reward_atr_max_mult, price)


def _sma_golden_cross_qualifies(sma_50: float, sma_200: float) -> bool:
    """Stage 1 mechanical pre-filter for the SMA Trend-Confirmation Track (Track 2,
    2026-08-24 design, ported from AIShortTrading) -- True when the current
    SMA50/SMA200 relationship is a golden cross state (50-day average above 200-day
    average), this program's long-side mirror of AIShortTrading's own death-cross
    check (SMA50 < SMA200). Zero/negative values mean no real data was fetched (e.g.
    a failed get_technicals() call) -- treated as not-qualifying rather than
    raising, matching this codebase's existing fail-open convention for market
    data."""
    return sma_50 > 0 and sma_200 > 0 and sma_50 > sma_200


def _sma_crossover_too_stale(days_since_crossover: int | None, max_age_days: int) -> bool:
    """Mechanical Stage 2 staleness ceiling for Track 2 (2026-08-25, owner request:
    "just becasue the sma crossed more than a month ago.. doesnt work well for this
    program"). Before this, a crossover of ANY age still reached a real Claude call --
    the AI's own judgment (see _build_sma_trend_section) was the only thing standing
    between a genuinely fresh cross and one from months ago, with no hard floor at
    all. Mirrors this project's own established R/R-ceiling pattern (a hard
    mechanical exclude beyond a margin, AI judgment reserved for genuinely close
    calls within the band, not asked to evaluate everything) rather than leaving this
    entirely to AI judgment.

    True (too stale, mechanically exclude -- never even reaches Claude) when a real
    crossover date was found AND it's older than max_age_days. Deliberately does NOT
    cover days_since_crossover=None (get_sma_crossover_info found no crossover at all
    within the whole lookback window, meaning the relationship has been sustained,
    not freshly triggered) -- the owner's own framing was specifically about a KNOWN
    crossover being old ("the sma crossed more than a month ago"), a different
    situation from one that's simply always been this way with no dated event to
    measure staleness against; that case is left to the AI's own existing "sustained,
    longer-standing state" framing, unchanged."""
    return days_since_crossover is not None and days_since_crossover > max_age_days


_SMA_MAX_AGE_TIER_MULTIPLIERS = {
    "mega-cap": 1.3,
    "large-cap": 1.0,
    "mid-cap": 0.8,
    "small-cap": 0.6,
}


def _sma_max_age_days_for_market_cap(market_cap: float, base_max_age_days: float) -> int:
    """Scales the Stage 2 staleness ceiling (_sma_crossover_too_stale's own
    max_age_days) by company size (2026-08-27, owner request: "large cap 21 days is
    fine.. but a small cap that runs faster 21 day may be too long"). A large,
    steady company's support/resistance/trend levels reasonably persist longer than
    a small, volatile one's -- the exact same reasoning
    recommend_dip_entry's own market-cap-aware staleness judgment already applies
    (see market_cap_tier_label's docstring), just as a MECHANICAL scale here rather
    than handed to the AI, matching this ceiling's own existing "hard mechanical
    exclude, no AI call" design (see _sma_crossover_too_stale's docstring) instead
    of turning it into a second AI-judged decision.

    Multipliers are grounded in real historical volatility data, not guessed
    (owner explicitly asked for researched numbers, not intuition -- "i need you
    to research for the best numbers... dont go by my example either"): individual
    small-cap stocks (<$2B) have averaged ~22% annualized volatility against ~13%
    for large-cap (>$10B) -- a ~1.69x ratio -- while the S&P MidCap 400 has run
    roughly 15-25% more volatile than the S&P 500 (~1.15-1.25x) over its history;
    mega-caps are consistently documented as the least volatile tier of the three,
    though without an equally precise ratio available. Staleness should scale
    INVERSELY with volatility (a faster-moving stock invalidates a trend signal
    sooner), so each multiplier is roughly the reciprocal of that tier's volatility
    ratio to large-cap, not a hand-picked round number: mid-cap 0.8x (~1/1.2),
    small-cap 0.6x (~1/1.69, rounded up slightly rather than down, since a hard
    hidden exclusion is a worse failure mode than a slightly generous one), mega-cap
    1.3x (a moderate upweight reflecting the qualitative "least volatile of all
    three tiers" finding, not a precise ratio this search surfaced). See
    docs/CLAUDE_HISTORY.md's 2026-08-27 entry for the full source list.

    Deliberately mechanical, not a second Claude call -- market_cap is already
    fetched for free at this same call site (_fetch_sma_context_if_qualifying, for
    the prompt's own SMA context), so scaling off it costs nothing extra. Uses the
    real `research.sma_crossover_max_age_days` setting as the large-cap anchor
    (multiplier 1.0, so an unchanged Settings value behaves exactly as before this
    feature existed) rather than a second, independent setting that could drift
    from it. Unknown/non-positive market cap (a failed get_financials() lookup)
    falls back to the unscaled base value, matching this codebase's fail-open
    convention for market-data gaps -- never silently tightens or loosens the
    ceiling on missing data. Rounded to the nearest whole day since
    _sma_crossover_too_stale compares against a real, whole-day
    days_since_crossover count."""
    tier = _market_cap_tier_label(market_cap)
    multiplier = _SMA_MAX_AGE_TIER_MULTIPLIERS.get(tier, 1.0)
    return round(base_max_age_days * multiplier)


def _sma_near_crossover(sma_50: float, sma_200: float, price: float, threshold_pct: float) -> bool:
    """True when SMA50 is still below SMA200 (not yet a golden cross -- that's Stage
    1's own `_sma_golden_cross_qualifies` case, not this one) but the gap between
    them, as a percentage of price, is within threshold_pct -- a cheap, zero-extra-
    fetch proxy for "about to cross" (2026-08-25, owner request: "what it needs to
    look for.. is just about to cross, and has already just crossed"). Reuses
    exactly the same quick_screen-cached sma_50/sma_200 data Stage 1's existing
    golden-cross check already has in hand, plus a recently-cached price (see
    _run_sma_trend_scan's own call site) -- no new fetch, consistent with the
    broader On-Shore-scoping cost reduction this whole track went through the same
    day.

    Deliberately does NOT attempt to distinguish a genuinely NARROWING gap from one
    that's simply persistently close (that would need a second historical data
    point per candidate -- a short recent series -- reopening exactly the kind of
    per-ticker fetch cost that rework eliminated). A small gap is treated as a
    real, useful signal on its own regardless of trend direction, since price
    action moving either way from here is close to flipping the relationship --
    the AI prompt this feeds (_build_sma_trend_section's approaching=True branch)
    explicitly asks Claude to judge durability, not just proximity."""
    if sma_50 <= 0 or sma_200 <= 0 or price <= 0:
        return False
    if sma_50 >= sma_200:
        return False
    gap_pct = (sma_200 - sma_50) / price * 100
    return gap_pct <= threshold_pct


def _track2_rr_override_applies(
    is_track2: bool, trend_confirms_entry: bool, rr: float, rr_floor: float,
) -> bool:
    """True when a Track 2 (SMA Trend-Confirmation Track, 2026-08-24 design)
    candidate should be allowed to buy even though its raw R/R fell short of its
    own conviction-scaled gate. Conviction itself is NOT re-checked here --
    _attempt_near_miss_promotion already rejects below min_conviction_score before
    ever reaching the R/R gate this override sits inside, so by the time this runs
    conviction is already guaranteed to clear. The override only ever waives the R/R
    comparison itself -- an absolute floor still applies regardless of conviction or
    trend confirmation (rr >= rr_floor), reusing research.on_deck_rr_floor exactly as
    documented in the design spec rather than adding a new setting."""
    return is_track2 and trend_confirms_entry and rr >= rr_floor


def _yf_interval_and_period_for_days(days: int) -> tuple[str, str]:
    """Picks the finest intraday granularity yfinance actually supports for the requested
    window, falling back to coarser bars once the window exceeds each granularity's own
    lookback cap — verified live against the real API rather than assumed: 15-minute bars
    are capped at 60 days of history, hourly at 730 days, and daily has no practical cap for
    On Deck's purposes. Added 2026-07-18 per explicit request: daily closes gave only ~20-30
    points for a 30-day window; 15-minute bars give ~500+ for the same window, letting the
    chart actually show real recovery shape instead of one dot per day. Intraday intervals
    take an exact "Nd" day-count period string directly (confirmed working live) rather than
    yfinance's coarser named buckets (1mo/3mo/...) that _yf_period_for_days maps to — that
    function is still used here for the daily-fallback case, where day-count strings aren't
    the convention."""
    if days <= 60:
        return f"{days}d", "15m"
    if days <= 730:
        return f"{days}d", "1h"
    return _yf_period_for_days(days), "1d"


def _yf_period_for_days(days: int) -> str:
    """Maps a day count to yfinance's fixed set of supported periods, rounding UP so the
    fetch always covers at least the requested window (yfinance doesn't take an arbitrary
    day count — only 1d/5d/1mo/3mo/6mo/1y/2y/5y/10y/ytd/max)."""
    if days <= 5:
        return "5d"
    if days <= 30:
        return "1mo"
    if days <= 90:
        return "3mo"
    if days <= 180:
        return "6mo"
    if days <= 365:
        return "1y"
    if days <= 730:
        return "2y"
    return "5y"


def _save_on_deck_cache(candidates: dict) -> None:
    """Persists On Deck list membership (ticker, conviction, fair value, thesis, etc.)
    across restarts and calendar days — added 2026-07-17 so a candidate isn't silently
    dropped by a restart or the next morning's pre-open wipe; it now only leaves the list
    when its conviction genuinely falls below on_deck_removal_conviction.

    price_history is INCLUDED here (changed 2026-07-18, was previously excluded and reset
    every day/restart) — per explicit user direction, the retracement check should
    track a candidate's full dip-and-recovery cycle for as long as it's continuously on the
    list, since a large, slower-moving stock can take multiple days or weeks to bottom and
    recover, not just one trading session. Now kept in full forever, never trimmed (a second,
    same-day direction — "we want to keep it all"), backed by 15-minute intraday bars rather
    than daily closes (a third same-day change) — together these mean real, unbounded growth
    per long-lived candidate (~2-3MB/year at 15-minute granularity, not the "few hundred KB"
    this comment originally estimated for daily-only, never-growing history), accepted
    knowingly as trivial at the scale of a handful of On Deck candidates. A candidate's
    fair_value_estimate can drift from what it was when the current low was recorded
    (mitigated by the persist-check phase re-analyzing and refreshing fair_value_estimate
    every pre-open regardless). Resets only
    when a candidate is newly added after being fully removed (see _candidate_entry) — not
    on every restart or every pre-open re-vet."""
    _atomic_write_json(_ON_DECK_CACHE_PATH, candidates, "On Deck cache", default=str)


def _load_on_deck_cache() -> dict:
    try:
        if _ON_DECK_CACHE_PATH.exists():
            data = json.loads(_ON_DECK_CACHE_PATH.read_text(encoding="utf-8"))
            for nm in data.values():
                nm.setdefault("price_history", [])
                nm["direction"] = None
                nm["streak"] = 0
                # ai_entry_pending never survives a restart -- any async recommendation call
                # in flight when the process stopped is simply gone, not resumable. Reset so
                # the next qualifying tick can fire a fresh one rather than staying stuck
                # thinking a call is still pending forever.
                nm["ai_entry_pending"] = False
                nm.setdefault("ai_entry_price", None)
                nm.setdefault("ai_entry_low_ref", None)
                nm.setdefault("ai_entry_reasoning", "")
                nm.setdefault("ai_entry_seen_below", False)
                # recent_directions (2026-07-21) resets same as direction/streak above — a
                # restart can't trust in-memory momentum tracked across the gap.
                nm["recent_directions"] = []
                # _debug_price_history deliberately left untouched if present — see
                # _save_on_deck_cache's docstring.
            return data
    except Exception as e:
        logger.warning("Failed to load On Deck cache: %s", e)
    return {}


def _save_on_deck_blocked(blocked: dict) -> None:
    """Manual On Deck removals (2026-07-18) — ticker -> ISO block-until timestamp, or None
    for a permanent block. Separate cache file from on_deck_cache.json since this is a small,
    independently-updated set (one write per manual removal, not per pre-open run)."""
    _atomic_write_json(_ON_DECK_BLOCKED_CACHE_PATH, blocked, "On Deck blocklist")


def _load_on_deck_blocked() -> dict:
    try:
        if _ON_DECK_BLOCKED_CACHE_PATH.exists():
            return json.loads(_ON_DECK_BLOCKED_CACHE_PATH.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning("Failed to load On Deck blocklist: %s", e)
    return {}


def _save_track2_declines(declines: dict) -> None:
    """ticker -> {"date", "outcome", "signal", "conviction"} for Track 2 approaching-cross
    candidates a fresh analysis rejected (2026-10-30) -- see _track2_decline_cooling."""
    _atomic_write_json(_TRACK2_DECLINE_CACHE_PATH, declines, "Track 2 decline cache")


def _load_track2_declines() -> dict:
    try:
        if _TRACK2_DECLINE_CACHE_PATH.exists():
            return json.loads(_TRACK2_DECLINE_CACHE_PATH.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning("Failed to load Track 2 decline cache: %s", e)
    return {}


def _save_market_pause_state(d: dict) -> None:
    """The market buy pause state (2026-11-21) -- src/decision/market_pause.py's to_dict()."""
    _atomic_write_json(_MARKET_PAUSE_STATE_PATH, d, "market pause state")


def _load_market_pause_state() -> MarketPauseState:
    """The saved state, or NEVER_EVALUATED when missing/corrupt (from_dict validates every field)."""
    try:
        if _MARKET_PAUSE_STATE_PATH.exists():
            return _market_pause_from_dict(
                json.loads(_MARKET_PAUSE_STATE_PATH.read_text(encoding="utf-8")))
    except Exception as e:
        logger.warning("Failed to load market pause state: %s", e)
    return NEVER_EVALUATED


# ── Stress Dip-Buyer persistence + data helpers (2026-11-26) ──────────────────────
# The buy strategy since 2026-11-26 -- rules in src/strategy/stress_dip.py, research in
# docs/research/2026-11-26-swing-strategy-review/. state = the latest evening's ranked
# candidates; book = which held positions belong to this strategy (their own exits replace
# the old take-profit tranches / graduated trailing stop / conviction-drop sell); the veto
# log records every Claude pre-buy check so its value can be measured later.
_STRESS_DIP_STATE_PATH = Path("data/stress_dip_state.json")
_STRESS_DIP_BOOK_PATH = Path("data/stress_dip_book.json")
_STRESS_DIP_VETO_LOG_PATH = Path("data/stress_dip_veto_log.jsonl")


def _save_stress_dip_state(d: dict) -> None:
    _atomic_write_json(_STRESS_DIP_STATE_PATH, d, "stress dip state", default=str)


def _load_stress_dip_state() -> dict:
    try:
        if _STRESS_DIP_STATE_PATH.exists():
            d = json.loads(_STRESS_DIP_STATE_PATH.read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
    except Exception as e:
        logger.warning("Failed to load stress dip state: %s", e)
    return {}


def _save_stress_dip_book(d: dict) -> None:
    _atomic_write_json(_STRESS_DIP_BOOK_PATH, d, "stress dip book", default=str)


def _load_stress_dip_book() -> dict:
    try:
        if _STRESS_DIP_BOOK_PATH.exists():
            d = json.loads(_STRESS_DIP_BOOK_PATH.read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
    except Exception as e:
        logger.warning("Failed to load stress dip book: %s", e)
    return {}


def _append_stress_dip_veto_log(rec: dict) -> None:
    """Append-only JSONL (one small line per check), so no atomic-replace needed."""
    try:
        _STRESS_DIP_VETO_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(_STRESS_DIP_VETO_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
    except Exception as e:
        logger.warning("Failed to append stress dip veto log: %s", e)


_SHORT_MIRROR_STATE_PATH = Path("data/short_mirror_state.json")
_SHORT_MIRROR_BOOK_PATH = Path("data/short_mirror_book.json")
_SHORT_MIRROR_VETO_LOG_PATH = Path("data/short_mirror_veto_log.jsonl")
_SHORT_MIRROR_TRADES_PATH = Path("data/short_mirror_trades.jsonl")


def _save_short_mirror_state(d: dict) -> None:
    _atomic_write_json(_SHORT_MIRROR_STATE_PATH, d, "short mirror state", default=str)


def _save_short_mirror_book(d: dict) -> None:
    _atomic_write_json(_SHORT_MIRROR_BOOK_PATH, d, "short mirror book", default=str)


def _load_short_mirror_json(path: Path, label: str) -> dict:
    try:
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
    except Exception as e:
        logger.warning("Failed to load %s: %s", label, e)
    return {}


def _short_cover_rows(path: Path, since: str) -> list[dict]:
    """Recent Exits (2026-12-02, owner: "many shares got covered, but doesnt show up in the recent sells"): every
    Short Mirror buy-back from its own trade log, shaped like /api/trade-history's sell rows (action "COVER").
    Short trades never reach trade_history. Read-only; a missing log or a bad line gives no rows, never an error."""
    out: list[dict] = []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for line in lines:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if not isinstance(r, dict) or r.get("event") != "cover" or str(r.get("at") or "") < since:
            continue
        out.append({
            "ticker": r.get("ticker"), "action": "COVER", "side": "short",
            "shares": float(r.get("qty") or 0), "price": r.get("price"), "pnl": r.get("pnl"),
            "timestamp": r.get("at"), "reason": r.get("reason") or "Not recorded", "is_estimated": False,
            "trade_id": None, "entry_price": r.get("entry_price"), "entry_date": r.get("entry_date"),
            "partial": bool(r.get("partial")),
        })
    return out


def _short_closed_trades(covers: list[dict]) -> list[dict]:
    """Win Rate (2026-12-04, owner: "fix 1-3"): the card read only trade_history's long sells, so all 19 Short Mirror
    trades closed by then (17 wins, +$166.86) were missing. One short = one trade: its buy-backs (a part-filled one
    and the rest, CELH and XRAY on 12-02) share ticker, entry date and entry price; the trade is a win or loss by its
    total. Covers with no P&L (price unknown) count for nothing; a short with none usable is left out, same as
    _group_closed_trades. Input: _short_cover_rows. Output newest-first, shaped like _group_closed_trades' trades
    plus "closed_at" (its last buy-back) and "side": "short"."""
    grouped: dict[tuple, dict] = {}
    for c in covers:
        key = (c.get("ticker"), c.get("entry_date"), c.get("entry_price"))
        g = grouped.setdefault(key, {"trade_id": f"short-{key[0]}-{key[1]}", "ticker": key[0], "total_pnl": 0.0,
                                     "usable": False, "closed_at": "", "side": "short"})
        if c.get("pnl") is not None:
            g["total_pnl"] += float(c["pnl"])
            g["usable"] = True
        g["closed_at"] = max(g["closed_at"], str(c.get("timestamp") or ""))
    trades = []
    for g in grouped.values():
        if g.pop("usable"):
            g["total_pnl"] = round(g["total_pnl"], 2)
            g["is_win"] = g["total_pnl"] > 0
            trades.append(g)
    trades.sort(key=lambda t: t["closed_at"], reverse=True)
    return trades


def _merge_closed_trades(longs: list[dict], shorts: list[dict]) -> list[dict]:
    """Long and short closed trades in one newest-first list for the Win Rate popup (2026-12-04). Sorted by
    "closed_at"; a trade without one (legacy rows) keeps its place after every dated trade."""
    return sorted(longs + shorts, key=lambda t: str(t.get("closed_at") or ""), reverse=True)


def _append_short_mirror_jsonl(path: Path, rec: dict) -> None:
    """Append-only JSONL (veto checks, and one line per short opened / covered -- kept apart
    from the long trade log, which the tax package and benchmark read)."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
    except Exception as e:
        logger.warning("Failed to append %s: %s", path, e)


# 2026-12-03: one yf.download at a time. yfinance keeps a download's results in ONE module-level dict that every
# call empties first and then waits on (no timeout) until it is full, so two downloads in two threads wreck each
# other: 12-02 16:30 the dip-buyer's evening download hung for 15 h, 12-03 07:17 both refreshes got ~10% of stocks.
# A caller waits at most _YF_DOWNLOAD_LOCK_WAIT_S for the lock (a chunk takes seconds; ~4 min if Yahoo times out every
# stock), then that try fails -- a download that never returned must not freeze the loops' inline trail downloads.
_YF_DOWNLOAD_LOCK = threading.Lock()
_YF_DOWNLOAD_LOCK_WAIT_S = 600


def _sd_download_rows(tickers: list[str], period: str, chunk: int = 100):
    """Yields (ticker, rows) from Yahoo daily bars (split/dividend adjusted, the same basis
    as the research), rows oldest first as {date, open, high, low, close, volume}.
    Synchronous -- run it in a thread. A failed chunk is retried twice, then skipped.
    Each chunk holds `_YF_DOWNLOAD_LOCK` for its download only, so another loop's short
    download can run between two chunks of a long one."""
    import pandas as pd
    import yfinance as yf
    for i in range(0, len(tickers), chunk):
        part = tickers[i:i + chunk]
        ysyms = [t.replace(".", "-") for t in part]
        df = None
        for attempt in range(3):
            try:
                if not _YF_DOWNLOAD_LOCK.acquire(timeout=_YF_DOWNLOAD_LOCK_WAIT_S):
                    raise TimeoutError(f"another Yahoo download still running after {_YF_DOWNLOAD_LOCK_WAIT_S}s")
                try:
                    df = yf.download(ysyms, period=period, interval="1d", auto_adjust=True,
                                     group_by="ticker", threads=True, progress=False)
                finally:
                    _YF_DOWNLOAD_LOCK.release()
                break
            except Exception as e:
                logger.warning("Dip-buyer daily-bar download failed (chunk %d, try %d): %s",
                               i, attempt + 1, e)
                time.sleep(5 * (attempt + 1))
        if df is None or df.empty:
            continue
        multi = isinstance(df.columns, pd.MultiIndex)
        level0 = set(df.columns.get_level_values(0)) if multi else set()
        for t, y in zip(part, ysyms):
            try:
                if multi:
                    if y not in level0:
                        continue
                    sub = df[y]
                else:
                    sub = df
                sub = sub.dropna(subset=["Close"])
                rows = [{"date": idx.strftime("%Y-%m-%d"), "open": float(o), "high": float(h),
                         "low": float(lo), "close": float(c), "volume": float(v)}
                        for idx, o, h, lo, c, v in zip(sub.index, sub["Open"], sub["High"],
                                                       sub["Low"], sub["Close"], sub["Volume"])]
            except Exception:
                continue
            if rows:
                yield t, rows


def _sd_compute_signals(tickers: list[str], session_date: str, vp_cfg: "vprof.VpConfig | None" = None,
                        trend_cfg: "sdip.TrendConfig | None" = None,
                        vix_closes: dict | None = None) -> tuple[dict, float | None]:
    """Thread body for the evening refresh: snapshots as of `session_date` for every ticker
    whose newest bar IS that session (stale/missing data never qualifies), plus that
    session's VIX close (None if Yahoo doesn't have it yet). With vp_cfg, each snapshot also
    carries its volume profile (2026-11-28 pick order) -- from the same bars, no new download.
    With vix_closes, it is filled with VIX's {date: close} up to that session (2026-12-19: the
    short mirror's VIX-drop wait reads the prior session's close)."""
    snaps: dict = {}
    vix_close = None
    # 2026-12-01: long enough for the trend period + its slope window (14 months at the old 200 days)
    for t, rows in _sd_download_rows(list(tickers) + ["^VIX"], f"{sdip.history_months(trend_cfg or sdip.trend_cfg(None))}mo"):
        rows = [r for r in rows if r["date"] <= session_date]
        if not rows or rows[-1]["date"] != session_date:
            continue
        if t == "^VIX":
            vix_close = rows[-1]["close"]
            if vix_closes is not None:
                vix_closes.update({r["date"]: r["close"] for r in rows})
            continue
        snap = sdip.snapshot_from_bars(t, rows, vp_cfg, trend_cfg)
        if snap is not None:
            snaps[t] = snap
    return snaps, vix_close


def _vp_card_fields(vp) -> dict:
    """A candidate card's volume-profile fields (2026-11-28), shared by both evening refreshes:
    point of control, value area, distance in ATRs, the close's zone and the window's dates.
    All None when the stock has no profile."""
    p = vprof.as_dict(vp) or {}
    return {"poc": p.get("poc"), "vah": p.get("vah"), "val": p.get("val"), "poc_atr": p.get("poc_atr"),
            "vp_zone": p.get("zone"), "vp_start": p.get("start"), "vp_end": p.get("end")}


def _sd_recent_closes(tickers: list[str]) -> dict[str, list[tuple[str, float]]]:
    """Thread body for the exit check: about a month of (date, close) per held ticker."""
    return {t: [(r["date"], r["close"]) for r in rows]
            for t, rows in _sd_download_rows(list(tickers), "1mo")}


def _sd_recent_highs(tickers: list[str]) -> dict[str, list[tuple[str, float]]]:
    """Thread body for the nightly trail raise: about two months of (date, high) per held ticker
    (the trail's longest hold is 20 sessions)."""
    return {t: [(r["date"], r["high"]) for r in rows]
            for t, rows in _sd_download_rows(list(tickers), "2mo")}


def _sd_recent_lows(tickers: list[str]) -> dict[str, list[tuple[str, float]]]:
    """Thread body for the short mirror's nightly trail: about two months of (date, low) per held
    short (the trail's longest hold is 20 sessions)."""
    return {t: [(r["date"], r["low"]) for r in rows]
            for t, rows in _sd_download_rows(list(tickers), "2mo")}


def _mask_key(name: str, value: str) -> str:
    """GitHub #172 (2026-12-02): what the Settings page may see of a credential -- "...last4" for a secret, the full
    value only for ALPACA_BASE_URL (an endpoint, not a secret), "" when unset. The page only needs set/not set."""
    value = str(value or "")
    if not value:
        return ""
    return value if name == "ALPACA_BASE_URL" else "..." + value[-4:]


def _key_value_ok(value: str) -> bool:
    """GitHub #183: a credential written into .env as k=v must be one line with no spaces -- a newline would add
    arbitrary extra lines to .env."""
    v = str(value or "")
    return bool(v) and not any(ch.isspace() for ch in v)


def _yahoo_symbol(ticker: str) -> str:
    """Alpaca/Wikipedia symbol -> Yahoo's (BRK.B -> BRK-B). GitHub #179: the one mapper every Yahoo lookup uses."""
    return str(ticker or "").strip().upper().replace(".", "-")


def _next_ex_dividend_estimate(ex_dates: list, today: date) -> str:
    """GitHub #179 (2026-12-02): Yahoo's calendar 'Ex-Dividend Date' is often the LAST one, so a regular payer
    passed the short's ex-dividend block. From the past ex-dates (oldest first): last + the median of the last
    four gaps, rolled forward to today or later. "" when there's too little history (fewer than 2 dates) or the
    last one is over 400 days old (no longer paying)."""
    ds = sorted(d for d in ex_dates if isinstance(d, date))
    if len(ds) < 2 or (today - ds[-1]).days > 400:
        return ""
    last = ds[-5:]
    gaps = sorted((b - a).days for a, b in zip(last, last[1:]) if (b - a).days > 0)
    if not gaps:
        return ""
    step = gaps[len(gaps) // 2]
    nxt = ds[-1] + timedelta(days=step)
    while nxt < today:
        nxt += timedelta(days=step)
    return nxt.isoformat()


def _sd_ticker_facts(ticker: str) -> dict:
    """Sector, company name and next earnings date (YYYY-MM-DD, or "") from Yahoo, for the
    sector-concentration gate and the Claude veto prompt. Never raises. "calendar_ok" False = Yahoo's
    earnings/dividend data couldn't be read (GitHub #179: shorts skip the stock on that)."""
    out = {"sector": "", "company": ticker, "earnings_date": "", "ex_dividend_date": "", "calendar_ok": False}
    try:
        import yfinance as yf
        tk = yf.Ticker(_yahoo_symbol(ticker))
        try:
            info = tk.info or {}
            out["sector"] = info.get("sector") or ""
            out["company"] = info.get("longName") or info.get("shortName") or ticker
        except Exception:
            pass
        try:
            cal = tk.calendar
            dates = cal.get("Earnings Date", []) if isinstance(cal, dict) else []
            today = date.today()
            future = sorted(d for d in (x.date() if hasattr(x, "date") else x for x in dates)
                            if isinstance(d, date) and d >= today)
            if future:
                out["earnings_date"] = future[0].isoformat()
            # Short Mirror: the next (or latest announced) ex-dividend date -- a short owes the
            # dividend, and the owner wants no dividend exposure ("i dont want any dividened stocks").
            exd = cal.get("Ex-Dividend Date") if isinstance(cal, dict) else None
            exd = exd.date() if hasattr(exd, "date") else exd
            if isinstance(exd, date):
                out["ex_dividend_date"] = exd.isoformat()
            out["calendar_ok"] = True
        except Exception:
            pass
        if out["calendar_ok"] and (not out["ex_dividend_date"] or out["ex_dividend_date"] < date.today().isoformat()):
            # The calendar's date is missing or already past: estimate the next one from the payment history.
            try:
                past = [ts.date() for ts in tk.dividends.index]
                est = _next_ex_dividend_estimate(past, date.today())
                if est:
                    out["ex_dividend_date"] = est
                    out["ex_dividend_estimated"] = True
            except Exception:
                out["calendar_ok"] = False
    except Exception:
        pass
    return out


def _manual_short_basis(rows: list[dict], today: str) -> dict:
    """A short opened by hand (2026-12-08): the stock's stop basis for the mirror's 3 x ATR rule, from its completed
    daily bars before today (a session still trading never counts). atr is None under 15 clean bars, and the stop
    then falls back to the widest one (smir.stop_distance_pct's stop_max_pct)."""
    done = [r for r in rows if str(r.get("date", ""))[:10] < today
            and all(is_usable_price(r.get(k)) for k in ("high", "low", "close"))]
    if not done:
        return {"atr": None, "ref_close": None, "signal_date": "", "rsi2": None}
    closes = [float(r["close"]) for r in done]
    atr = sdip.atr_wilder([float(r["high"]) for r in done], [float(r["low"]) for r in done], closes, 14) \
        if len(done) >= 15 else None
    return {"atr": atr, "ref_close": closes[-1], "signal_date": str(done[-1]["date"])[:10],
            "rsi2": sdip.rsi_wilder(closes, 2)}


def _sd_manual_short_rows(ticker: str) -> list[dict]:
    """Thread body: about three months of the stock's Yahoo daily bars, the mirror's own source (one download at a
    time through _sd_download_rows)."""
    for t, rows in _sd_download_rows([ticker], "3mo"):
        if t == ticker:
            return rows
    return []


def _track2_decline_cooling(declined: dict | None, today: date, cooldown_days: int) -> bool:
    """True while a Track 2 approaching-cross candidate whose fresh analysis rejected it
    is still inside its retry cooldown (2026-10-30). _run_sma_trend_scan re-sent the same
    On Shore stocks to a full promotion analysis at the end of every mid-day scan --
    WMB/KMI/KMB/FNB/RF/D/GME/VLY, ~10 real Claude calls a day, every one HOLD/NO ACTION
    at conviction 4.5-5.6 -- because an approaching cross persists for days and nothing
    remembered the verdict. Calendar days from the decline's ET date; 0 disables. A
    missing or malformed record never cools (fail toward re-asking, the old behavior)."""
    if not declined or cooldown_days <= 0:
        return False
    try:
        declined_on = date.fromisoformat(str(declined.get("date")))
    except (TypeError, ValueError):
        return False
    return (today - declined_on).days < cooldown_days


def _save_on_deck_notes(notes: dict) -> None:
    """Persistent per-ticker notes attached to a manual On Deck removal (2026-07-29) --
    deliberately a SEPARATE store from on_deck_blocked: a note is meant to survive even
    after the block itself clears (whether by time-based expiry or the price-based
    breakout check), so a ticker's re-analysis carries the context forward regardless of
    when/how it becomes eligible again. Never auto-purged (no un-note UI built yet, same
    precedent as on_deck_blocked's own "no un-block UI yet" gap)."""
    _atomic_write_json(_ON_DECK_NOTES_CACHE_PATH, notes, "On Deck notes")


def _load_on_deck_notes() -> dict:
    try:
        if _ON_DECK_NOTES_CACHE_PATH.exists():
            return json.loads(_ON_DECK_NOTES_CACHE_PATH.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning("Failed to load On Deck notes: %s", e)
    return {}


def _save_on_deck_stale_dip_low(stale_lows: dict) -> None:
    """Persists the dip low Claude has already judged genuinely stale for a ticker
    (2026-07-31, BRO repeat-decline incident) -- deliberately a SEPARATE store from
    on_deck_blocked, same precedent as on_deck_notes: this memory must survive even
    after the block itself clears (time-based expiry or the price-based breakout
    check), since the underlying reference low doesn't become fresh again just because
    the block lifted or price ticked up a bit. Without this, BRO was declined twice in
    one day (2026-07-29, ~6 minutes apart, identical stale-low reasoning both times) --
    the auto-eviction that fires on a stale verdict deletes the candidate's whole
    near_miss_candidates entry, including ai_entry_low_ref (the in-memory guard that
    already exists to stop exactly this kind of repeat ask), so a restore starts fresh
    with no memory of the low already having been judged dead. Never auto-purged (no
    un-note UI built yet, same precedent as on_deck_blocked/on_deck_notes) -- superseded
    naturally the moment a genuinely different (deeper) low is detected, via the same
    _dip_low_changed_meaningfully threshold already used for the in-memory guard."""
    _atomic_write_json(
        _ON_DECK_STALE_DIP_LOW_CACHE_PATH, stale_lows, "On Deck stale dip low cache")


def _load_on_deck_stale_dip_low() -> dict:
    try:
        if _ON_DECK_STALE_DIP_LOW_CACHE_PATH.exists():
            return json.loads(_ON_DECK_STALE_DIP_LOW_CACHE_PATH.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning("Failed to load On Deck stale dip low cache: %s", e)
    return {}


def _save_event_monitor_cooldown(cooldown: dict, worst_pct: dict) -> None:
    """Persists the event-triggered position re-analysis cooldown (2026-07-30) --
    previously purely in-memory, so ANY restart (even one needed to deploy an urgent,
    unrelated fix) silently reset every ticker's cooldown clock to zero, causing an
    immediate real Claude re-fire for a condition that had just been checked minutes
    earlier and hadn't changed. Live-caught the same day: 3 restarts deploying real
    safety fixes each re-fired ONB's and GEN's event-triggered re-analysis within
    seconds of startup, on top of their normal cooldown-driven fires -- real, avoidable
    spend directly caused by deployment activity, not a genuine new trigger. cooldown's
    datetime values are serialized as ISO strings; worst_pct is saved alongside since
    the loss-retrigger logic depends on both surviving together."""
    try:
        payload = {
            "cooldown": {k: v.isoformat() for k, v in cooldown.items()},
            "worst_pct": worst_pct,
        }
    except Exception as e:
        logger.warning("Failed to save event-monitor cooldown cache: %s", e)
        return
    _atomic_write_json(
        _EVENT_MONITOR_COOLDOWN_CACHE_PATH, payload, "event-monitor cooldown cache")


def _load_event_monitor_cooldown() -> tuple[dict, dict]:
    """Returns (cooldown, worst_pct) -- see _save_event_monitor_cooldown's docstring.
    A cooldown timestamp already in the past (the process was down longer than the
    cooldown window) is kept as-is rather than dropped -- the caller's own
    `datetime.now() >= _cd` check already treats an expired entry as "not on
    cooldown," so restoring it changes nothing except avoiding an unnecessary write."""
    try:
        if _EVENT_MONITOR_COOLDOWN_CACHE_PATH.exists():
            data = json.loads(_EVENT_MONITOR_COOLDOWN_CACHE_PATH.read_text(encoding="utf-8"))
            cooldown = {k: datetime.fromisoformat(v) for k, v in data.get("cooldown", {}).items()}
            worst_pct = data.get("worst_pct", {})
            return cooldown, worst_pct
    except Exception as e:
        logger.warning("Failed to load event-monitor cooldown cache: %s", e)
    return {}, {}


def _save_midday_scan_fired(fired: dict) -> None:
    """Persists the mid-day re-scan per-slot firing tracker (2026-07-31 incident, same
    day the feature shipped) -- previously purely in-memory, so a restart AFTER a
    configured slot's time had already passed for the day made the restart-catch-up
    logic re-fire that slot again, exactly the same "wiped by restart" bug already
    fixed for _event_monitor_cooldown two days earlier. Live-caught deploying this
    very feature: restarting at 3:18 PM ET (past both default 10:30/13:30 slots) fired
    both simultaneously, and a manual verification trigger a minute later added a
    third concurrent scan on top. See docs/CLAUDE_HISTORY.md."""
    _atomic_write_json(_MIDDAY_SCAN_FIRED_CACHE_PATH, fired, "mid-day scan fired cache")


def _load_midday_scan_fired() -> dict:
    try:
        if _MIDDAY_SCAN_FIRED_CACHE_PATH.exists():
            return json.loads(_MIDDAY_SCAN_FIRED_CACHE_PATH.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning("Failed to load mid-day scan fired cache: %s", e)
    return {}


def _save_buy_reasoning(reasoning: dict) -> None:
    """The AI-entry recommendation that triggered a near-miss promotion buy (2026-07-20) —
    see DashboardState.buy_reasoning's docstring for why this exists. Small, independently-
    updated set (one write per promotion buy), same pattern as on_deck_blocked_cache.json."""
    _atomic_write_json(_BUY_REASONING_CACHE_PATH, reasoning, "buy reasoning cache")


def _load_buy_reasoning() -> dict:
    try:
        if _BUY_REASONING_CACHE_PATH.exists():
            return json.loads(_BUY_REASONING_CACHE_PATH.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning("Failed to load buy reasoning cache: %s", e)
    return {}


def _save_promotion_attempts(attempts: list) -> None:
    _atomic_write_json(
        _PROMOTION_ATTEMPTS_CACHE_PATH, attempts, "promotion attempts cache")


def _load_promotion_attempts() -> list:
    try:
        if _PROMOTION_ATTEMPTS_CACHE_PATH.exists():
            return json.loads(_PROMOTION_ATTEMPTS_CACHE_PATH.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning("Failed to load promotion attempts cache: %s", e)
    return []


def _save_active_signals(signals: list) -> None:
    _atomic_write_json(_ACTIVE_SIGNALS_CACHE_PATH, signals, "active signals cache")


def _load_active_signals() -> list:
    try:
        if _ACTIVE_SIGNALS_CACHE_PATH.exists():
            return json.loads(_ACTIVE_SIGNALS_CACHE_PATH.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning("Failed to load active signals cache: %s", e)
    return []


def _save_performance_history(history: list) -> None:
    _atomic_write_json(_PERFORMANCE_HISTORY_PATH, history, "performance history")


def _load_performance_history() -> list:
    try:
        if _PERFORMANCE_HISTORY_PATH.exists():
            return json.loads(_PERFORMANCE_HISTORY_PATH.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning("Failed to load performance history: %s", e)
    return []


def _annualized_pct(pnl_pct: float | None, days: int) -> float | None:
    """Naively compounds a real % gain over `days` out to a full year (2026-07-21, user's
    own request) -- e.g. +2.82% over 9 days compounds to roughly +209%/year. Explicitly a
    small-sample extrapolation, not a projection: a single unusually good or bad stretch
    gets blown up dramatically by this math, which is exactly why the frontend must always
    show the day count alongside it (get_portfolio_snapshot already includes
    total_annualized_days/ytd_annualized_days for this) rather than presenting the bare
    percentage as if it were a real expectation. Returns None if pnl_pct is None (no YTD
    baseline yet) or the gain is <= -100% (mathematically undefined to annualize a total
    wipeout)."""
    if pnl_pct is None or pnl_pct <= -100:
        return None
    daily_rate = (1 + pnl_pct / 100) ** (1 / days) - 1
    return round(((1 + daily_rate) ** 365 - 1) * 100, 1)


class DashboardState:
    def __init__(self):
        self.config = load_config()
        # Build universe from configured indexes (blocks briefly at startup — acceptable)
        enabled_indexes = self.config.get("research", {}).get("universe_indexes")
        STOCK_UNIVERSE[:] = get_universe(enabled_indexes)
        self.market_data = MarketDataFetcher(self.config)
        self.insider_tracker = InsiderTracker(self.config)
        self.news_feed = NewsFeed(self.config)
        self.research_engine = ResearchEngine(
            self.config, self.market_data, self.insider_tracker, self.news_feed
        )
        self.risk_manager = RiskManager(self.config)
        self.portfolio = Portfolio(self.config)
        self.signal_generator = SignalGenerator(
            self.config, self.research_engine, self.risk_manager, self.portfolio
        )
        # fund_analyzer/sent_analyzer/ins_analyzer/comp_analyzer REMOVED 2026-09-01
        # (full-codebase review) -- four analyzer objects constructed here with zero
        # readers anywhere in the repo. ResearchEngine builds and uses its OWN instances
        # (engine.py's __init__), so these were a second, parallel set that nothing
        # consulted: an editor reaching for state.fund_analyzer to tune or stub analyzer
        # behavior would have been mutating an object the engine never looks at -- a
        # silent no-op, and exactly the "two instances drift" trap, with no
        # "confirmed dead" marker to warn them off.

        self.ai_log: list[dict] = []
        self.trade_history: list[dict] = []
        self.active_signals: list[dict] = []
        self.ticker_signals: dict[str, dict] = {}
        # ticker -> "up"/"down" — tracked server-side (not per-browser-tab) so the price
        # direction arrow survives page refreshes and shows correctly on first mobile load,
        # instead of resetting to blank every time a client reconnects.
        self.price_direction: dict[str, str] = {}
        self.deep_dive_reports: dict[str, dict] = {}
        self.research_reports: dict[str, dict] = {}
        self.connected_clients: list[WebSocket] = []

        self.current_ticker: str = ""
        self.cycle_count: int = 0
        self.scan_index: int = 0       # which stock in the 50 we're on
        self.next_cycle_at: str = ""
        # Pause/Stop (2026-08-20, owner request) -- two independent severity levels,
        # both persisted to disk together (an in-memory-only pause silently un-pauses
        # on every restart/Apply Update with no warning -- a real gap this fix closes):
        #   paused=True  -- stops every AI-spend loop (position_monitor_loop,
        #                    position_deep_dive_loop, auto_scan_loop,
        #                    near_miss_monitor_loop, the pre-open/midday batch paths).
        #                    Zero Claude calls. position_update_loop keeps running --
        #                    held positions stay fully protected (stop-loss/
        #                    trailing-stop/protection-gap checks/exit-order sync).
        #   stopped=True -- everything above PLUS position_update_loop itself stops.
        #                    No broker-side management of any kind. Deliberately does
        #                    NOT kill the process -- keeps the dashboard reachable so a
        #                    Start System click brings everything back with no
        #                    SSH/support needed (same reasoning as AICryptoTrading's
        #                    identical feature, built the same day).
        self._run_state_path = "data/run_state.json"
        self.paused: bool
        self.stopped: bool
        self.paused, self.stopped = self._load_run_state()
        # Concurrent On Deck promotion cash-reserve guard (fixed 2026-08-02, GitHub #44)
        # -- near_miss_monitor_loop can fire multiple _attempt_near_miss_promotion tasks
        # in the same tick with no shared lock, so each independently checked
        # self.portfolio.cash (only actually decremented once a buy round-trip completes)
        # and could jointly overspend past the reserve floor. _promotion_cash_lock
        # serializes the check-then-reserve step; _reserved_cash tracks how much is
        # provisionally committed by in-flight promotion attempts, released in each
        # attempt's own finally block regardless of how it exits.
        self._promotion_cash_lock = asyncio.Lock()
        self._reserved_cash: float = 0.0
        # Cash committed to a buy order that was ACCEPTED but whose fill hasn't been
        # reconciled yet (2026-09-01, full-codebase review). _reserved_cash alone only
        # covered the window from the check to execute()'s return, but a notional buy
        # is submitted as PENDING/SUBMITTED far more often than it resolves
        # synchronously (order_manager._execute_buy's own docstring) -- and on that
        # path portfolio.cash isn't debited until the trade_updates stream or the 10s
        # poll reconciles the fill and calls add_position. So the old finally-block
        # release handed the money straight back to the next promotion while the buy
        # was still very much in flight, reopening the exact joint-overspend window
        # GitHub #44 closed. Entries are keyed by ticker and settle the moment the
        # position exists (cash now really debited), with a TTL so an order that never
        # fills can't strand cash forever. Every buy path reads this through
        # _available_cash(), so the manual confirm path and the promotion finally see
        # each other's in-flight spend.
        self._pending_buy_reservations: dict[str, dict] = {}
        # Per-ticker in-flight promotion guard (fixed 2026-08-30, GitHub #100) --
        # _promotion_cash_lock/_reserved_cash above only serialize the DOLLAR
        # amount reserved by concurrent promotion attempts, never per-ticker
        # identity. Track 2 (_run_sma_trend_scan) can be mid-flight on a real
        # analyze_stock() call for an On Shore ticker while _backfill_on_deck_
        # from_on_shore (every near_miss_monitor_loop tick) independently admits
        # that SAME ticker onto near_miss_candidates and fires its own Track 1
        # promotion for it -- neither of _attempt_near_miss_promotion's two
        # `ticker in self.portfolio.positions` checks catches this, since both
        # are only true once a buy has ALREADY completed, not while a second
        # attempt is merely in flight. Checked and marked as the very first
        # action inside _attempt_near_miss_promotion's own try block, so every
        # real caller is protected uniformly without each one having to
        # individually remember to guard itself.
        self._promotion_in_flight: set[str] = set()
        # Fresh-install banner (2026-07-21) -- True until a pre-open/universe scan has
        # completed at least once, ever (see _FIRST_SCAN_MARKER, checked in startup()).
        # Never auto-fires a scan on its own; only true to let the dashboard show a
        # "run your first scan?" banner the user can accept or dismiss on their own terms.
        self.needs_first_scan: bool = False

        self.has_claude = bool(os.getenv("ANTHROPIC_API_KEY", ""))
        self.stock_delay = 15 if self.has_claude else INTER_STOCK_DELAY

        self.order_manager = OrderManager(self.config, self.portfolio)
        self.trade_logger = TradeLogger(self.config)
        # OrderManager mirrors its own internally-executed sells (TP tranches,
        # stop-tranche fills, reconciled/unreconciled untracked fills) into the
        # JSONL trade log through this reference (2026-08-31, full-codebase
        # review) -- see OrderManager._log_sell_to_jsonl. Attribute injection, not
        # a constructor param, to keep OrderManager constructible without a
        # logger (every test does this) and fail-soft if unset.
        self.order_manager.trade_logger = self.trade_logger
        self.broker_connected: bool = False
        self.pending_confirmations: dict[str, dict] = {}
        # Per-ticker guard for the confirm_buy critical section (GitHub issue #26) — two
        # concurrent confirm_buy requests for the same ticker (e.g. two browser tabs) could
        # both pass check_all_rules before either one's execute() actually deducts cash,
        # since a separate confirmation_id from each preview lets both requests reach the
        # order-placement call independently. A plain guard set (not order_manager's own
        # per-ticker asyncio.Lock) is used deliberately: execute() -> _execute_buy() already
        # acquires that lock internally, so reusing it here for the outer confirm_buy section
        # would self-deadlock the moment execute() tried to acquire it a second time.
        self._confirm_in_progress: set[str] = set()
        self._replacement_scan_running: bool = False
        # Per-ticker cooldown for auto-close: once fired, suppress re-trigger for 5 min.
        # Prevents repeated market-sell submissions when a pre-market trailing stop keeps
        # the condition true across multiple 30-second position-monitor cycles.
        self._auto_close_cooldown: dict[str, datetime] = {}
        # Tracks which stop/trailing-stop conditions are CURRENTLY active per ticker
        # (2026-07-23, user request) -- lets the position-monitor loop detect the
        # transition back to "price recovered above the stop" and log a matching
        # recovery message, symmetric to the existing "triggered" one. Without this,
        # a position sitting below its stop pre-market (correctly held back from an
        # actual close by the market-hours gate) could recover before 9:30 with no
        # visible confirmation that the condition had cleared.
        #
        # Also now the ONLY gate on the "triggered" log line itself (fixed 2026-07-29,
        # MET incident -- overnight, MET's price froze at one stale value below its
        # trailing stop for 4+ hours with no new quotes coming in, and the RISK log
        # re-fired the identical message every 5 minutes the whole time, ~48 lines for
        # one unchanged condition). A prior fix (removed) used a time-based 5-minute
        # cooldown to cut this down from every-10-seconds to every-5-minutes, which
        # helped but didn't solve it for a long-lived condition. Membership in this set
        # is a true one-shot: the log line only fires on the tick a condition transitions
        # from absent to present, never again until the matching recovery branch clears
        # it -- exactly one "triggered" + one "recovered" message per episode, regardless
        # of how many hours it persists or whether the market is even open.
        self._risk_condition_active: dict[str, set[str]] = {}
        # Timestamp of the most recent successful connect_broker() (2026-08-27,
        # AIT/CCEP incident) -- lets the stop-loss/trailing-stop checks below know
        # whether a just-detected breach happened in the narrow window right after a
        # fresh broker (re)connection, when Alpaca's own get_positions() snapshot
        # price can be momentarily stale/wrong. See _within_reconnect_confirm_window's
        # docstring for the full incident and design.
        self._broker_connected_at: datetime | None = None
        # Last time _confirm_day_start_from_broker asked Alpaca (2026-12-04): at most once a minute until today's
        # Day P/L baseline is Alpaca's own close. Throttle only -- whether it's done is persisted (day_start_asof).
        self._day_start_check_at: datetime | None = None
        # Per-ticker cooldown for the event-triggered position re-analysis (2026-07-27) --
        # a comfortably profitable position only gets re-analyzed when price nears its
        # trailing stop or next target (see position_monitor_loop's docstring), checked
        # every 10s alongside the trailing-stop calc in position_update_loop. This
        # cooldown stops price lingering near a trigger zone from firing a real Claude
        # call on every single tick.
        self._event_monitor_cooldown: dict[str, datetime] = {}
        # Per-ticker in-progress guard for _reanalyze_held_position (fixed
        # 2026-08-30, GitHub #103) -- its three callers (position_monitor_loop's
        # periodic sweep, and both event triggers in position_update_loop:
        # profitable-position proximity-to-exit, underwater-position loss-
        # crossing) are all independent and can legitimately target the same
        # ticker within the same few seconds. _reanalyze_held_position itself had
        # no lock of its own, so a concurrent duplicate call for the identical
        # ticker could fire a second real Claude call for no benefit while the
        # first was still awaiting its own. Checked and marked as the first
        # action, before any of the three callers' work actually starts.
        self._position_reanalysis_in_flight: set[str] = set()
        # Deepest unrealized_pnl_pct that has already fired the underwater-position event
        # trigger (2026-07-29) -- see _loss_retrigger_should_fire's docstring. Cleared for
        # a ticker once it recovers back above -position_monitor_loss_trigger_pct, so a
        # future new decline starts fresh at the base threshold.
        self._loss_event_worst_pct: dict[str, float] = {}
        # Current graduated trailing-stop trail width (%) per ticker (2026-07-23), purely
        # for display — the Positions table shows this in parens next to the stop figure
        # (e.g. "$17.86 (3%)") so the user can see where on the entry->T3 curve a position
        # currently sits. Recomputed every position_update_loop tick; never read back into
        # any trading decision.
        self._trailing_stop_pct_display: dict[str, float] = {}
        # Edge-triggered alert tracking for check_protection_gaps() (2026-07-21) — first
        # detection of a real stop/TP gap fires immediately; re-alerts every 5 min while it
        # persists (same cooldown window as _auto_close_cooldown above, not batched/silent
        # for up to an hour like EPRT's gap was before this existed). Deliberately still a
        # repeating alert, unlike the stop-loss/trailing-stop RISK log above (2026-07-29) --
        # a real, unresolved missing-order gap stays actionable and worth re-surfacing every
        # few minutes, whereas a stop/trailing-stop breach that's already fully logged once
        # has nothing new to say until it actually changes. Cleared for a ticker the moment
        # it's covered again, so a future recurrence re-alerts.
        self._protection_gap_alerted: dict[str, datetime] = {}
        # First-detection timestamp per ticker (2026-07-23) -- the VISIBLE alert above is
        # now delayed until a gap has been continuously open for
        # risk_management.protection_gap_alert_delay_seconds (default 30s, chosen from
        # live observation: routine DAY-order-renewal gaps self-heal in ~10-20s). Most
        # protection gaps are exactly this kind of routine, near-instant self-heal -- the
        # 10s detection/remediation cadence was never the problem, but showing every one
        # of them as an urgent "⚠️ PROTECTION GAP" alert (with a push notification) made a
        # normal, already-self-correcting event look alarming. Remediation
        # (sync_exit_orders) still fires every single cycle regardless of this delay --
        # only the user-facing alert is deferred.
        self._protection_gap_first_seen: dict[str, datetime] = {}
        # Near-miss candidates: BUY-signal, conviction-qualified stocks rejected at
        # pre-open only for R/R (too expensive relative to fair value right now).
        # Rebuilt fresh every pre-open scan (cleared at the top of _run_pre_open_batch).
        # Monitored for free (yfinance, no Claude) during market hours by
        # near_miss_monitor_loop; promoted straight to a buy (not the watchlist) when
        # R/R recovers past the gate AND a confirmed uptick shows the price has
        # actually stopped falling. See CLAUDE.md "Near-Miss Candidates" for the design.
        self.near_miss_candidates: dict[str, dict] = {}
        # Manual On Deck removals (2026-07-18) — user-initiated, distinct from the automatic
        # conviction-based removal above. ticker -> ISO block-until timestamp, or None for a
        # permanent block. Checked by every candidate-creation site so a manually-removed
        # stock doesn't silently reappear on the very next pre-open scan. Purely additive to
        # the existing removal path — a blocked ticker is never added in the first place, it's
        # not a filter applied after the fact.
        self.on_deck_blocked: dict[str, dict] = {}
        # Persistent per-ticker notes attached to a manual On Deck removal (2026-07-29) --
        # separate from on_deck_blocked above so a note survives even after the block
        # itself clears (time-based or price-based) — see remove_on_deck_candidate and
        # user_note_summary (src/research/engine.py).
        self.on_deck_notes: dict[str, str] = {}
        # ticker -> the dip low Claude has already judged genuinely stale (2026-07-31) --
        # see _save_on_deck_stale_dip_low's docstring. Separate from on_deck_blocked/
        # on_deck_notes: must survive a block clearing, since the underlying low doesn't
        # become fresh again just because the block lifted.
        self.on_deck_stale_dip_low: dict[str, float] = {}
        # Cached AI portfolio health assessment (2026-07-20) — one entry, not per-ticker.
        # In-memory only, no disk persistence — cheap to regenerate, non-critical.
        # 30-minute TTL enforced at the /api/portfolio-health endpoint.
        self.portfolio_health_cache: dict = {}
        # Win/Loss dashboard stat cache (2026-07-29) -- get_portfolio_snapshot() is
        # synchronous and called on every portfolio broadcast (as often as every ~10s),
        # so the real trade_id-grouped DB query (_closed_trades_since) can't run inline
        # there. Refreshed once at startup and every near_miss_monitor_loop tick (60s) --
        # cheap enough for a plain SELECT, and a stat like this doesn't need split-second
        # freshness the way Day P/L does. Empty dict means "not computed yet"; the
        # frontend/get_portfolio_snapshot both treat that the same as zero trades.
        self._win_rate_cache: dict = {}
        # Cheap "has trade_history actually changed since the last refresh" fingerprint
        # (2026-08-24, GitHub #95) -- see _refresh_win_rate_cache's own docstring.
        self._win_rate_cache_last_sell_id: int | None = None
        # The short trade log's (mtime_ns, size) at the last refresh (2026-12-04): Win Rate counts short trades too.
        self._win_rate_cache_last_shorts_sig: tuple | None = None
        # AI-entry recommendation that actually triggered a near-miss promotion buy
        # (2026-07-20) — ticker -> {ai_entry_price, ai_entry_reasoning, recorded_at}.
        # Without this, the specific recommendation/reasoning that led to the buy
        # (visible on the On Deck card right up until the moment of purchase) simply
        # vanished the instant the ticker left near_miss_candidates and became a held
        # position, with nothing in the position detail view explaining why it was
        # bought. Keyed by ticker, not position id -- if the same ticker is later
        # bought again via a different path (manual, a fresh promotion) without this
        # entry being cleared first, the position detail view could show stale
        # reasoning from the earlier buy; accepted as a minor, purely informational
        # limitation rather than plumbing position-instance tracking for it.
        self.buy_reasoning: dict[str, dict] = {}

        # Real-time log of every promotion attempt, win or lose (2026-07-21) -- repurposes
        # the old Candidates tab; see _PROMOTION_ATTEMPTS_CACHE_PATH's comment for why.
        # Capped at 100 entries (most-recent-first) so the cache file and WS payload can't
        # grow unbounded over a long-running install.
        self.promotion_attempts: list[dict] = []

        research_cfg = self.config.get("research", {})
        self.scans_per_day = research_cfg.get("scans_per_day", 3)
        h, m = research_cfg.get("market_open", "09:30").split(":")
        self.market_open = dtime(int(h), int(m))
        h, m = research_cfg.get("market_close", "16:00").split(":")
        self.market_close = dtime(int(h), int(m))
        self.market_tz = ZoneInfo(research_cfg.get("market_timezone", "America/New_York"))
        # This install's own real go-live date -- see _get_or_init_account_genesis's
        # docstring. Computed here (not module-level, unlike the constant it replaces)
        # since it needs a real ET "today," which needs market_tz just set above.
        self.live_account_start = _get_or_init_account_genesis(
            datetime.now(self.market_tz).strftime("%Y-%m-%d"))

        self.explicit_scan_times: list[dtime] = []
        for t_str in research_cfg.get("scan_times", []):
            sh, sm = t_str.split(":")
            self.explicit_scan_times.append(dtime(int(sh), int(sm)))

        self.midday_scan_times: list[dtime] = []
        for t_str in research_cfg.get("midday_scan_times", []):
            sh, sm = t_str.split(":")
            self.midday_scan_times.append(dtime(int(sh), int(sm)))
        # scan-time-string ("10:30") -> ISO date last fired, e.g. {"10:30": "2026-07-31"}.
        # Per-slot (not a single date flag, since there are 2+ configured times/day) --
        # see auto_scan_loop's firing check. Persisted (2026-07-31 incident) -- see
        # _save_midday_scan_fired's docstring.
        self._midday_scan_fired: dict[str, str] = {}
        # Concurrency guard (2026-07-31 incident) -- set by whichever caller (the
        # scheduled auto_scan_loop firing check, or the manual /api/trigger-midday-rescan
        # endpoint) wins the race to start a mid-day scan; _run_midday_rescan itself clears
        # it in a finally block when done. Prevents 2+ mid-day scans running concurrently,
        # which caused real duplicate Claude spend when a restart's catch-up logic fired
        # both configured slots at once and a manual trigger added a third on top.
        self._midday_rescan_in_progress: bool = False

        # Full-scan-on-demand concurrency guard (2026-08-03) -- the dashboard's manual
        # "Full Scan" button now runs the same full universe pipeline as the pre-open batch
        # (_run_pre_open_batch), not just an On Deck re-vet, so it needs the same
        # already-in-progress protection _midday_rescan_in_progress gives that feature.
        # Owned by _run_full_scan_on_demand (see /api/trigger-batch-scan), which wraps
        # _run_pre_open_batch itself unchanged rather than adding a try/finally inside that
        # already-long, already-live function.
        self._full_scan_in_progress: bool = False
        # Set by _run_pre_open_batch itself for its whole duration (2026-08-31,
        # full-codebase review) -- the SCHEDULED pre-open batch previously set no
        # in-progress flag at all, so the mid-day rescan's and manual Full Scan's
        # concurrency guards (both added after a real double-scan incident,
        # 2026-08-03) simply could not see it: a late-running catch-up batch (or a
        # degraded sequential-fallback day, live-observed running 1+ hours) could
        # overlap the 10:30 mid-day slot as two concurrent full universe scans --
        # the exact NewsAPI-exhaustion/duplicate-Claude-spend incident class the
        # pairwise guards were built for, via the one unguarded third path.
        # Covers the manual path too (its wrapper calls _run_pre_open_batch).
        self._pre_open_batch_in_progress: bool = False

        # SMA Trend-Confirmation Track (Track 2, 2026-08-24 design, ported from
        # AIShortTrading) -- own guard so a slow run can't overlap itself;
        # deliberately separate from _full_scan_in_progress/_midday_rescan_in_progress
        # above, since this is a genuinely separate, additive mechanism from Track
        # 1's own scans.
        self._sma_trend_scan_in_progress: bool = False
        # Track 2 approaching-cross candidates a fresh analysis rejected (2026-10-30),
        # persisted (_save_track2_declines) and restored in startup() -- see
        # _track2_decline_cooling.
        self._track2_declines: dict[str, dict] = {}
        # Market buy pause (2026-11-21) -- see src/decision/market_pause.py and market_pause_loop.
        # market_pause is loaded in startup(). _market_pause_slots_done is deliberately in-memory:
        # re-running a close-check after a restart is a harmless no-op (a close counts once).
        self.market_pause: MarketPauseState = NEVER_EVALUATED
        self._market_pause_spy_closes: list[float] = []
        self._market_pause_slots_done: set[str] = set()
        self._market_pause_fetch_failing: bool = False
        # The dashboard market graph's header and live point (2026-11-21): the newest close and the newest live
        # reading, from the same Yahoo fetches. In-memory only -- the loop's first-tick close
        # check refills the close reading within a minute of a restart.
        self._market_close_readings: MarketReadings | None = None
        # Stress Dip-Buyer (2026-11-26) -- src/strategy/stress_dip.py + stress_dip_loop. State and
        # book are persisted and restored in startup(); the calendar is cached per ET day.
        self._stress_dip_state: dict = {}
        self._stress_dip_book: dict[str, dict] = {}
        self._stress_dip_calendar: dict = {}
        self._stress_dip_refresh_in_progress: bool = False
        self._stress_dip_refresh_retry_at: datetime | None = None
        self._stress_dip_exit_closes: dict = {}
        self._stress_dip_trail_retry_at: datetime | None = None
        self._stress_dip_lock_retry_at: datetime | None = None
        # Short Mirror (2026-11-27) -- short mode's own state, book and in-flight sets.
        self._short_state: dict = {}
        self._short_book: dict = {}
        self._short_refresh_in_progress = False
        self._short_refresh_retry_at: datetime | None = None
        self._short_exit_closes: dict = {}
        self._short_opening: set = set()
        self._short_covering: set = set()
        self._manual_short_pending: dict = {}    # + Trade's SHORT quotes, 60 s each (2026-12-08)
        self._short_unknown_seen: dict = {}
        self._short_logged: set = set()
        self._broker_check_logged_hour: str | None = None
        self._short_trail_retry_at: datetime | None = None
        # Long-mode lock (2026-12-01): retry timer for a missing close, and buy-stop moves Alpaca refused outside
        # regular hours (ticker -> "date|price"), so a refused move isn't re-sent every tick before the open.
        self._short_lock_retry_at: datetime | None = None
        self._short_move_refused: dict[str, str] = {}
        # 2026-12-10: Alpaca's reason for the last buy stop _short_place_stop couldn't place (read right after it).
        self._short_place_error: str = ""
        # The bot's own stop outside regular hours (2026-12-08): when the delayed prices were last read (once a minute).
        self._short_ah_read_at: datetime | None = None
        self._stress_dip_logged: set[str] = set()
        self._market_live_readings: MarketReadings | None = None
        # The dashboard market graph's source (2026-11-21): the close check's own finished
        # (date, close) lists for SPY and ^VIX, served by GET /api/market-chart -- no new fetch.
        self._market_chart_closes: tuple[list, list] = ([], [])

        # Shared SMA50/SMA200 cache, ticker -> (sma_50, sma_200) (2026-08-25, owner
        # concern: "why cant it do both track 1 and 2 withe the same scan... does it
        # scan the same stocks again?") -- Track 1's own quick_screen() already fetches
        # both values as part of its existing 50-/200-day trend check (previously
        # discarded); every real _quick_screen_with_timeout call site now stashes them
        # here regardless of pass/fail, so _run_sma_trend_scan (Track 2) can read a
        # ticker's SMA relationship for free instead of independently re-fetching
        # technicals for the entire universe a second time. Deliberately never cleared
        # between runs (not reset per-scan) -- SMA50/200 barely move within a single
        # trading day, so an entry left over from this morning's pre-open pass is still
        # accurate context for an afternoon mid-day-rescan's own Track 2 pass; each
        # entry naturally refreshes itself the next time quick_screen touches that
        # ticker again (which happens for nearly the whole universe once per day, since
        # quick_screen is the very first check every pre-open run applies).
        self._quick_screen_sma_cache: dict[str, tuple[float, float]] = {}

        # Update-available apply guard (2026-08-12, owner concern: "someone would push
        # the button again") -- the frontend already disables the clicked button for
        # the duration of one apply, but closing and reopening the update panel rebuilds
        # a fresh, un-disabled button with no memory of an apply already running. Same
        # in-progress-flag pattern as _full_scan_in_progress above, so a second click
        # can't launch a second concurrent download/extract/copy/restart cycle.
        self._apply_update_in_progress: bool = False

        # Update-status GitHub-fetch cache (2026-08-12, owner report: "if i have to
        # refresh to get it thats a problem" -- the dashboard badge needed to poll
        # periodically, not just check once on page load. Polling this endpoint every
        # ~60s from an open dashboard tab is fine on its own, but calling
        # fetch_latest_release() (a real GitHub API hit) on every single one of those
        # polls, from potentially several open tabs/devices at once, risks GitHub's
        # 60-req/hour-per-IP unauthenticated limit. This caches the real GitHub result
        # for update.check_interval_minutes (default 60) -- the frontend can poll the
        # cheap local endpoint often; the actual GitHub lookup stays rare.
        self._update_status_cache: dict | None = None
        self._update_status_cache_time: datetime | None = None

        # On Deck backfill reject cooldown (2026-08-03, owner request) -- a ticker that just
        # failed a real fresh re-check inside _backfill_on_deck_from_on_shore's _try_add
        # (no longer qualifies, or outside the R/R band) is the top-ranked On Shore
        # candidate by definition, so without this it gets re-tried -- another real Claude
        # call -- on literally every 60s near_miss_monitor_loop tick until it either
        # stabilizes into range or something else outranks it. Confirmed live: APLE was
        # re-checked 7+ times in ~5 minutes while its R/R swung around outside the 1.8-2.5
        # band. In-memory only (deliberately not persisted) -- the cost this protects
        # against is same-session tick-to-tick repetition, not something worth surviving a
        # restart for.
        self._on_deck_backfill_reject_cooldown: dict[str, datetime] = {}

        # On Deck continuous above-gate re-check cooldown (2026-08-18, owner request) --
        # near_miss_monitor_loop's 60s tick already sweep-evicts on the FLOOR side for free
        # (no Claude call, just live-price math -- see the 2026-08-10 to_evict_rr_floor
        # entry below). The ABOVE-gate side never had a continuous equivalent: a candidate
        # that drifts above its own gate only gets AI-rejudged (_on_deck_ai_gate_above_gate)
        # at the twice-daily persist-check, so it can sit visibly above-gate for hours with
        # nothing re-checking it. Unlike the floor side, above-gate judgment is a real,
        # billed Claude call, so making it continuous needs a cooldown -- without one, a
        # candidate that stays above gate would re-fire the same judgment every single 60s
        # tick indefinitely. In-memory only (deliberately not persisted), same precedent as
        # _on_deck_backfill_reject_cooldown just above -- a restart losing a few minutes of
        # this cooldown is a trivial cost, not worth surviving a restart for.
        self._on_deck_above_gate_cooldown: dict[str, datetime] = {}

        # On Deck backfill above-gate DECLINE cooldown (2026-08-18, SNDK incident) --
        # separate from, and much longer than, the generic reject cooldown just above.
        # Confirmed live: SNDK got sent through the real above-gate AI retention judgment
        # (_on_deck_ai_gate_above_gate) inside _backfill_on_deck_from_on_shore's _try_add
        # ~23 times in one afternoon, every ~5-6 minutes, declined the same way every
        # time ("R/R inflated by continued decline, no longer a good buy"). The generic
        # 5-minute reject cooldown was working exactly as designed -- it just isn't a
        # long enough gap for a stock in ongoing decline to stop being a stock in ongoing
        # decline. A value-change threshold (like _dip_low_changed_meaningfully's) doesn't
        # fit here the way it does for dip lows: SNDK's own R/R genuinely moved a fair
        # amount between checks (mechanical inflation as price kept falling), yet the
        # real answer never changed, so gating on "did R/R move enough" wouldn't have
        # caught this. A dedicated longer cooldown, set only on an above-gate decline
        # specifically (not on the other _try_add_inner failure reasons, which already
        # tend to resolve faster), is the more direct fix. In-memory only, same
        # not-worth-persisting-across-a-restart precedent as its two siblings above.
        self._on_deck_backfill_above_gate_cooldown: dict[str, datetime] = {}

        # On Deck backfill free-R/R-gate decline memory (2026-08-26, cost-reduction
        # redesign -- see _on_shore_backfill_worth_ai_check's own docstring for the
        # full incident: SYF/BMY/EOG/BKNG/AR/PGR were each billed a real Claude call
        # every ~5-6 minutes for hours, confirmed via direct ai_log queries, purely
        # because the flat 5-minute _on_deck_backfill_reject_cooldown above has no
        # cap on TOTAL retries across a day -- only on how soon the NEXT one can
        # fire. Owner's explicit design ("i want it calculated the only time an ai
        # call is made is after its found to be buyable. then 1 ai call, if
        # rejected that call is valid until something changes in that stock to
        # make it more likely is a buy"): a real Claude call is now gated behind a
        # FREE (live-quote, no-Claude) R/R pre-check, and once Claude has declined
        # a candidate at a given free R/R level, that level is remembered here so a
        # later attempt is only worth another real call once free R/R has risen to
        # a genuine NEW HIGH past it -- not merely any positive wiggle (owner
        # explicitly rejected a margin-based re-trigger, since an oscillating quote
        # could cross a fixed margin every minute). In-memory only, same
        # not-worth-persisting-across-a-restart precedent as its siblings above --
        # a restart simply re-earns one free "first look" per ticker, which is
        # itself an intentional, harmless leniency.
        self._on_deck_backfill_declined_at_rr: dict[str, float] = {}

        # Auto deep-dive daily cap counter (2026-08-26, cost-reduction request) -- see
        # _maybe_auto_deep_dive's own docstring. In-memory only; a restart simply
        # re-earns a fresh day's worth of budget, same not-worth-persisting precedent
        # as this file's other same-day cooldown dicts -- worst case after a restart
        # is a few extra auto deep-dives, not a real cost risk.
        self._auto_deep_dive_count_today: int = 0
        self._auto_deep_dive_count_date: str = ""

        self.position_monitor_interval = research_cfg.get("position_monitor_interval_minutes", 60)
        self._is_holiday: bool = False
        self._holiday_check_date: str = ""
        # Date of the last LOGGED holiday-check failure -- keeps the retry loop
        # (see _update_holiday_flag) quiet without letting a failure count as an
        # answer, which is what used to freeze a stale flag for a whole session.
        self._holiday_check_failed_date: str = ""
        pre_open_hours = research_cfg.get("pre_open_batch_hours", 2)
        from datetime import datetime as _dt, timedelta as _td
        _open_dt = _dt.combine(_dt.today(), self.market_open)
        self.pre_open_batch_time: dtime = (_open_dt - _td(hours=pre_open_hours)).time()
        # If restarting after the trigger time, mark today as already scanned so we don't re-run
        from zoneinfo import ZoneInfo as _ZI
        _now_et = _dt.now(_ZI("America/New_York"))
        self._pre_open_batch_date: str = (
            _now_et.strftime("%Y-%m-%d") if _now_et.time() >= self.pre_open_batch_time else ""
        )
        # Daily recap — fires once per weekday shortly after market close
        self.daily_report_time: dtime = (
            _dt.combine(_dt.today(), self.market_close) + _td(minutes=5)
        ).time()
        self._daily_report_date: str = (
            _now_et.strftime("%Y-%m-%d") if _now_et.time() >= self.daily_report_time else ""
        )
        # Daily portfolio-vs-market performance snapshot (2026-07-21) -- same once-per-day
        # guard pattern as the daily report right above, fired from the same trigger point.
        self._performance_snapshot_date: str = self._daily_report_date
        self.performance_history: list[dict] = []

        db_path = self.config.get("database", {}).get("path", "data/aitrading.db")
        self.watchlist_manager = WatchlistManager(
            db_path=db_path,
            target_size=research_cfg.get("watchlist_size", 50),
            weak_threshold=research_cfg.get("weak_signal_threshold", 3),
        )

        # Restore last-known signals from DB so badges show immediately after restart
        for ticker, sig in self.watchlist_manager.get_last_signals().items():
            if sig:
                self.ticker_signals[ticker] = {
                    "ticker": ticker, "signal": sig, "conviction": 0, "price": 0, "time": "--",
                }

        # AI log persistence — init table and reload last 300 entries
        self._log_db_path = db_path
        # Counts inserts since the last prune (GitHub #154) -- see _persist_log_entry.
        self._log_inserts_since_prune = 0
        self._init_log_db()
        self.ai_log = self._load_log_from_db()

    def _load_run_state(self) -> tuple[bool, bool]:
        try:
            data = json.loads(Path(self._run_state_path).read_text(encoding="utf-8"))
            return bool(data.get("paused", False)), bool(data.get("stopped", False))
        except Exception:
            return False, False

    def _save_run_state(self):
        try:
            Path(self._run_state_path).write_text(
                json.dumps({"paused": self.paused, "stopped": self.stopped}), encoding="utf-8"
            )
        except Exception as e:
            logger.warning("Could not save run state: %s", e)

    def run_status(self) -> str:
        """Single source of truth for the 3-way UI state -- 'stopped' takes priority
        over 'paused' since it's the stronger condition (see the paused/stopped
        __init__ comment for exactly what each level gates)."""
        if self.stopped:
            return "stopped"
        if self.paused:
            return "paused"
        return "running"

    def _init_log_db(self):
        import sqlite3 as _sqlite3
        with _sqlite3.connect(self._log_db_path, timeout=_SQLITE_TIMEOUT_SECS) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ai_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    ticker TEXT,
                    phase TEXT,
                    content TEXT,
                    level TEXT,
                    created_at TEXT
                )
            """)
            conn.commit()

    def _load_log_from_db(self) -> list[dict]:
        import sqlite3 as _sqlite3
        with _sqlite3.connect(self._log_db_path, timeout=_SQLITE_TIMEOUT_SECS) as conn:
            rows = conn.execute(
                "SELECT timestamp, ticker, phase, content, level FROM ai_log "
                "ORDER BY id DESC LIMIT 300"
            ).fetchall()
        return [
            {"timestamp": r[0], "ticker": r[1], "phase": r[2], "content": r[3], "level": r[4]}
            for r in reversed(rows)
        ]

    def _persist_log_entry(self, entry: dict):
        import sqlite3 as _sqlite3
        try:
            with _sqlite3.connect(self._log_db_path, timeout=_SQLITE_TIMEOUT_SECS) as conn:
                conn.execute(
                    "INSERT INTO ai_log (timestamp, ticker, phase, content, level, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (entry["timestamp"], entry["ticker"], entry["phase"],
                     entry["content"], entry["level"], datetime.now().isoformat()),
                )
                # Keep table from growing forever — prune to 1000 rows, but only every
                # _LOG_PRUNE_EVERY inserts (GitHub #154), not on every single one. This
                # runs hundreds of times per pre-open scan and every 60s from
                # near_miss_monitor_loop; a full "DELETE ... WHERE id NOT IN (SELECT ...
                # ORDER BY id DESC LIMIT 1000)" per insert is real, avoidable write load
                # against the same shared aitrading.db already under documented
                # multi-loop contention (see CLAUDE.md's SQLite Concurrency Hardening).
                # The table simply floats up to ~1000 + _LOG_PRUNE_EVERY rows between
                # prunes, which nothing depends on (readers all use their own LIMIT).
                # The counter is only a cadence hint -- a lost increment from two
                # concurrent to_thread runs just shifts when the next prune lands.
                self._log_inserts_since_prune += 1
                if self._log_inserts_since_prune >= _LOG_PRUNE_EVERY:
                    self._log_inserts_since_prune = 0
                    conn.execute(
                        "DELETE FROM ai_log WHERE id NOT IN "
                        "(SELECT id FROM ai_log ORDER BY id DESC LIMIT 1000)"
                    )
                conn.commit()
        except Exception as e:
            logger.debug("ai_log persist error: %s", e)

    # ── WebSocket helpers ──────────────────────────────────────────────────

    async def broadcast(self, msg: dict):
        dead = []
        # Snapshot the list before iterating -- send_json's await yields control, and a
        # concurrent disconnect handler mutating self.connected_clients mid-loop can shift
        # list indices and silently skip a client (GitHub issue #24).
        for ws in list(self.connected_clients):
            try:
                await ws.send_json(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            if ws in self.connected_clients:
                self.connected_clients.remove(ws)

    def add_ai_log(self, ticker: str, phase: str, content: str, level: str = "info") -> dict:
        entry = {
            "timestamp": self._now_et().strftime("%b %d %H:%M:%S"),
            "ticker": ticker,
            "phase": phase,
            "content": content,
            "level": level,
        }
        self.ai_log.append(entry)
        if len(self.ai_log) > 500:
            self.ai_log = self.ai_log[-500:]
        # Fire-and-forget (2026-07-18) — _persist_log_entry does a synchronous sqlite3
        # connect + INSERT + prune-DELETE + commit, blocking the event loop for its full
        # duration on every single call. add_ai_log is called ~hundreds of times per busy
        # pre-open scan and every 60s from near_miss_monitor_loop, so this was a real,
        # confirmed-current instance of the CR8-6 finding (deferred since 2026-07-05,
        # never revisited). Same asyncio.create_task(asyncio.to_thread(...)) pattern
        # already used for _save_dd_cache/_save_report_cache (CR16-4) — add_ai_log's
        # signature and return value are unchanged, so none of its ~118 call sites needed
        # to change.
        asyncio.create_task(asyncio.to_thread(self._persist_log_entry, entry))
        return entry

    # ── Portfolio snapshot ─────────────────────────────────────────────────

    def _short_positions_snapshot(self) -> list[dict]:
        """The short mirror's open shorts for the Open Positions box (2026-11-27, owner: "im not
        seeing any stocks that i think are being traded in the opens postitions box"). Live
        price and P&L come from the short monitor's Alpaca read (every 30s)."""
        out = []
        today = self._now_et().date().isoformat()
        for t, b in sorted(self._short_book.items(), key=lambda kv: str(kv[1].get("at", ""))):
            qty = float(b.get("qty") or 0)
            entry = float(b.get("entry_price") or 0)
            cur = float(b.get("last_price") or entry)
            if qty <= 0 or entry <= 0:
                continue
            pnl = (entry - cur) * qty
            last = float(b.get("lastday_price") or 0)
            ref = entry if (str(b.get("entry_date")) == today or not last) else last
            day = (ref - cur) * qty
            stop = float(b.get("stop") or 0)
            trail = float(b.get("trail") or 0)
            out.append({
                "ticker": t, "shares": -qty, "entry_price": round(entry, 2), "current_price": round(cur, 2),
                "market_value": round(-qty * cur, 2), "pnl": round(pnl, 2),
                "pnl_pct": round(100.0 * (entry - cur) / entry, 2),
                "day_pnl": round(day, 2), "day_pnl_pct": round(100.0 * (ref - cur) / ref, 2) if ref else 0.0,
                "stop": round(stop, 2), "trail": round(trail, 2) if trail and trail < stop else None,
                "entry_date": b.get("entry_date"), "opened_at": b.get("at"),
            })
        return out

    def get_portfolio_snapshot(self) -> dict:
        p = self.portfolio
        positions = [
            {
                "ticker": pos.ticker,
                "shares": pos.shares,
                "entry_price": round(pos.entry_price, 2),
                "current_price": round(pos.current_price, 2),
                "market_value": round(pos.market_value, 2),
                "day_pnl": round(pos.day_pnl, 2),
                "day_pnl_pct": round(pos.day_pnl_pct, 2),
                # "pnl"/"pnl_pct" switched from raw unrealized_pnl to lifetime_pnl (2026-07-22)
                # -- a position with a fired T1/T2 was silently showing ONLY the remaining
                # shares' gain, dropping the real profit/loss already banked (and sitting in
                # cash) from those earlier partial exits. See Position.lifetime_pnl.
                "pnl": round(pos.lifetime_pnl, 2),
                "pnl_pct": round(pos.lifetime_pnl_pct, 2),
                "stop_loss": round(pos.stop_loss, 2),
                "trailing_stop": round(pos.trailing_stop, 2) if pos.trailing_stop is not None else None,
                "trailing_stop_pct": self._trailing_stop_pct_display.get(pos.ticker),
                "sector": pos.sector,
                "take_profit_targets": [round(t, 2) for t in (pos.take_profit_targets or [])],
                "opened_at": pos.opened_at.isoformat() if pos.opened_at else None,
                "price_direction": self.price_direction.get(pos.ticker),
                # 2026-07-27, for the Positions table's ID/Targets columns.
                "trade_id": pos.trade_id,
                "t1_target_price": round(pos.t1_target_price, 2) if pos.t1_target_price is not None else None,
                "t2_target_price": round(pos.t2_target_price, 2) if pos.t2_target_price is not None else None,
                # "Why AI Bought This" (2026-08-21) -- see Position's own field docstring.
                "buy_thesis": pos.buy_thesis,
                "buy_reasoning": pos.buy_reasoning,
                "buy_conviction": pos.buy_conviction,
                "buy_signal": pos.buy_signal,
                "buy_rr": round(pos.buy_rr, 2) if pos.buy_rr is not None else None,
                "buy_required_rr": round(pos.buy_required_rr, 2) if pos.buy_required_rr is not None else None,
                "buy_fair_value": round(pos.buy_fair_value, 2) if pos.buy_fair_value is not None else None,
            }
            for pos in p.positions.values()
        ]
        ytd_pnl, ytd_pnl_pct = self._ytd_pnl()
        week_pnl, week_pnl_pct = self._week_pnl()
        week_number = self._now_et().date().isocalendar()[1]
        return {
            "total_value": round(p.total_value, 2),
            # Money not in any trade (2026-11-27): Alpaca's cash holds the shorts' sale proceeds, so
            # free cash = account value - longs - shorts = cash - 2 x what the shorts owe.
            "cash": round(p.cash - 2 * (p.short_liability or 0.0), 2),
            "short_liability": round(p.short_liability or 0.0, 2),
            "short_positions": self._short_positions_snapshot(),
            "cash_pct": round(p.cash_pct, 1),
            "day_pnl": round(p.day_pnl, 2),
            "day_pnl_pct": round((p.day_pnl / p.day_start_value * 100) if p.day_start_value else 0, 2),
            "total_pnl": round(p.total_pnl, 2),
            "total_pnl_pct": round(p.total_pnl_pct, 2),
            "total_annualized_pct": _annualized_pct(
                p.total_pnl_pct, self._days_since(self.live_account_start)),
            "total_annualized_days": self._days_since(self.live_account_start),
            "ytd_pnl": ytd_pnl,
            "ytd_pnl_pct": ytd_pnl_pct,
            "ytd_annualized_pct": _annualized_pct(ytd_pnl_pct, self._days_since(
                max(self.live_account_start, f"{self._now_et().year}-01-01"))),
            "ytd_annualized_days": self._days_since(
                max(self.live_account_start, f"{self._now_et().year}-01-01")),
            # No annualized figure for week_pnl (2026-07-27) -- a 7-day window extrapolated
            # to a full year is even noisier than the existing "low confidence" Total/YTD
            # annualized figures, so this follows Day P/L's precedent (also no annualized)
            # rather than Total/YTD's.
            "week_pnl": week_pnl,
            "week_pnl_pct": week_pnl_pct,
            "week_number": week_number,
            "positions": positions,
            "position_count": len(positions),
            # Win/Loss stat tile (2026-07-29) -- read from the cache refreshed by
            # _refresh_win_rate_cache (startup + every near_miss_monitor_loop tick), not
            # computed inline here -- this method is synchronous and called on every
            # portfolio broadcast, too often for a live DB query.
            "win_rate_current_arch_pct": self._win_rate_cache.get("win_rate_current_arch_pct", 0.0),
            "closed_current_arch": self._win_rate_cache.get("closed_current_arch", 0),
            "win_rate_all_time_pct": self._win_rate_cache.get("win_rate_all_time_pct", 0.0),
            "closed_all_time": self._win_rate_cache.get("closed_all_time", 0),
            # Drawdown-halt visibility (2026-09-11) -- check_drawdown() already silently
            # blocked every buy path once triggered, but nothing on the dashboard ever
            # showed it; the only trace was a scrolling AI-log line and a Settings-page
            # control the owner had no reason to know existed. Sent on every portfolio
            # broadcast (this function's existing call pattern) so the banner in
            # dashboard.html tracks the real state live, not just at page load.
            "drawdown_state": self.risk_manager.check_drawdown(p),
            "drawdown_pct": round((p.peak_value - p.total_value) / p.peak_value * 100, 2) if p.peak_value else 0.0,
            "peak_value": round(p.peak_value, 2),
            # Market buy pause (2026-11-21) -- drives dashboard.html's #marketPausePill and graph, live on
            # every portfolio broadcast exactly like drawdown_state above.
            "market_pause": self._market_pause_snapshot(),
        }

    async def get_init_payload(self) -> dict:
        """Everything websocket_endpoint sends as its first message on a fresh connection —
        factored out (2026-07-23) so /api/dashboard-poll (the HTTP-polling fallback used
        when a client's WebSocket can't stay connected — see GET /api/dashboard-poll's own
        docstring) can serve byte-identical data through a completely different transport,
        rather than drifting out of sync with a second hand-maintained copy.

        async since 2026-08-30 (GitHub #102) -- the watchlist_manager calls below now
        dispatch their DB work via asyncio.to_thread internally, so this function (and
        get_scan_status, which it calls) had to become async to await them."""
        return {
            "type": "init",
            "portfolio": self.get_portfolio_snapshot(),
            "ai_log": self.ai_log[-150:],
            "signals": self.active_signals,
            "ticker_signals": self.ticker_signals,
            # deep_dive_reports deliberately NOT here (2026-09-01, full-codebase
            # review) -- it is unbounded (~810KB and growing) and this payload is
            # re-sent by /api/dashboard-poll every 10s during a WebSocket outage.
            # Fetched lazily from /api/deep-dive-reports instead, same treatment
            # research_reports already has; live updates still arrive through the
            # per-ticker deep_dive_report broadcast.
            "broker_status": {
                "connected": self.broker_connected,
                "broker": self.config["trading"]["broker"],
                "paper_trading": self.config["trading"]["paper_trading"],
            },
            "stocks": await self.watchlist_manager.get_active(),
            "watchlist_size": await self.watchlist_manager.size(),
            "watchlist_target": self.watchlist_manager.target_size,
            "scan_status": await self.get_scan_status(),
            "max_positions": self.config.get("portfolio", {}).get("max_positions", 10),
            "needs_first_scan": self.needs_first_scan,
            "promotion_attempts": self.promotion_attempts,
            "market_open": self._is_market_open(),
            "market_session": await self._market_session_now(),   # the badge's real session (2026-12-10)
            # Reconciles the "Full Scan" button's disabled/"Scanning..." state on every
            # fresh WS connection and HTTP-polling-fallback tick (2026-08-09, GitHub #61)
            # -- the button previously only ever re-enabled via the one-shot
            # full_scan_done broadcast, which a client disconnected during the ~20-minute
            # scan window (an ordinary, expected drop this dashboard already has a whole
            # disconnect-banner/polling-fallback system for) would simply never receive,
            # leaving it stuck disabled indefinitely after reconnect.
            "full_scan_in_progress": self._full_scan_in_progress,
        }

    def _days_since(self, date_str: str) -> int:
        """Whole days between date_str (YYYY-MM-DD) and today, floored at 1 so a same-day
        calculation never divides by zero in _annualized_pct below."""
        try:
            start = datetime.strptime(date_str, "%Y-%m-%d")
        except ValueError:
            return 1
        return max(1, (self._now_et().replace(tzinfo=None) - start).days)

    async def _closed_trades_since(self, cutoff: str) -> list[dict]:
        """Real trade_id-grouped closed trades since cutoff (2026-07-29 Win/Loss stat
        fix) -- shared by get_portfolio_health's win-rate figures and
        _refresh_win_rate_cache, so both read the identical grouping logic
        (_group_closed_trades) instead of two copies that could drift. See that
        function's docstring for why grouping by trade_id matters (a position's T1/T2/
        final tranches must count as ONE trade, not three).

        Floors the effective cutoff to _TRADE_ID_RELIABLE_SINCE (2026-07-30 fix) --
        callers may legitimately ask for an earlier date (self.live_account_start,
        _CURRENT_ARCHITECTURE_START), but trade_id itself didn't exist before
        2026-07-27, so honoring an earlier request as-is would include known
        NULL-trade_id rows that _group_closed_trades can only count individually,
        re-introducing the exact per-tranche-counted-as-a-separate-trade distortion
        this whole feature was built to eliminate."""
        effective_cutoff = max(cutoff, _TRADE_ID_RELIABLE_SINCE)
        if not self.portfolio._db:
            return []
        async with self.portfolio._db.execute(
            "SELECT trade_id, ticker, pnl, timestamp FROM trade_history "
            "WHERE action = 'SELL' AND timestamp >= ? "
            "ORDER BY timestamp DESC",
            (effective_cutoff,),
        ) as cur:
            rows = await cur.fetchall()
        return _group_closed_trades(rows)

    async def _refresh_win_rate_cache(self) -> None:
        """Recomputes the Win/Loss dashboard stat tile's cached figures (2026-07-29).
        Uses the CURRENT-architecture cutoff as the tile's headline figure, same
        reasoning as get_portfolio_health's existing split: a stat blending in trades
        decided by the pre-2026-07-17 Watchlist-based system (which no longer exists)
        isn't a fair read on how the current logic performs. All-time is kept alongside
        it for the tile's popup detail view.

        Skips the 2 real _closed_trades_since scans entirely when nothing in
        trade_history has changed since the last successful refresh (2026-08-24,
        GitHub #95) -- this is called unconditionally every 60s tick, even overnight
        and on weekends (deliberately, by design -- see the call site's own comment:
        a viewer checking the dashboard after close shouldn't see a stale win rate).
        Without this, that meant 2 full table scans + Python-side trade_id grouping on
        every single tick regardless of whether a trade had actually closed since the
        last check -- roughly 1,440+ unnecessary scan-pairs/day. Uses `MAX(id) FROM
        trade_history WHERE action = 'SELL'` (trade_history.id is a real INTEGER
        PRIMARY KEY AUTOINCREMENT column; confirmed no DELETE statement against this
        table exists anywhere in the codebase, so it's genuinely append-only and this
        max strictly increases only when a new SELL is actually recorded) as a cheap,
        self-correcting "has anything relevant changed" fingerprint -- deliberately
        NOT a manually-bumped counter/flag at every SELL write path (the issue's own
        alternative suggestion): a flag risks a future write site forgetting to bump
        it and silently freezing this cache stale forever, whereas deriving the
        signal directly from the database's own real state can never drift out of
        sync with what's actually there."""
        have_fingerprint = False
        latest_sell_id = None
        if self.portfolio._db:
            async with self.portfolio._db.execute(
                "SELECT MAX(id) FROM trade_history WHERE action = 'SELL'"
            ) as cur:
                row = await cur.fetchone()
            latest_sell_id = row[0] if row else None
            have_fingerprint = True
        # Short Mirror trades live in their own log (2026-12-04): its size + mtime is the shorts' half of the
        # fingerprint, so a buy-back refreshes the card too.
        try:
            _st = _SHORT_MIRROR_TRADES_PATH.stat()
            shorts_sig = (_st.st_mtime_ns, _st.st_size)
        except OSError:
            shorts_sig = None
        if (have_fingerprint and self._win_rate_cache and latest_sell_id == self._win_rate_cache_last_sell_id
                and shorts_sig == self._win_rate_cache_last_shorts_sig):
            return

        covers = await asyncio.to_thread(_short_cover_rows, _SHORT_MIRROR_TRADES_PATH, self.live_account_start)
        current_arch_trades = _merge_closed_trades(
            await self._closed_trades_since(_CURRENT_ARCHITECTURE_START),
            _short_closed_trades([c for c in covers if str(c.get("timestamp") or "") >= _CURRENT_ARCHITECTURE_START]))
        all_time_trades = _merge_closed_trades(
            await self._closed_trades_since(self.live_account_start), _short_closed_trades(covers))
        closed_current_arch = len(current_arch_trades)
        wins_current_arch = sum(1 for t in current_arch_trades if t["is_win"])
        closed_all_time = len(all_time_trades)
        wins_all_time = sum(1 for t in all_time_trades if t["is_win"])
        self._win_rate_cache = {
            "win_rate_current_arch_pct": round(
                (wins_current_arch / closed_current_arch * 100) if closed_current_arch else 0.0, 1),
            "closed_current_arch": closed_current_arch,
            "win_rate_all_time_pct": round(
                (wins_all_time / closed_all_time * 100) if closed_all_time else 0.0, 1),
            "closed_all_time": closed_all_time,
            # Most-recent-first: each trade's closed_at is its latest tranche or buy-back
            # (_closed_trades_since queries ORDER BY timestamp DESC), and _merge_closed_trades
            # sorts the longs and shorts together by it.
            "trades": current_arch_trades,
        }
        # Recorded only AFTER the recompute above actually succeeded (fixed, GitHub
        # #131) -- it used to be set right after the fingerprint was read, so a
        # transient failure in either _closed_trades_since call (a SQLite lock/timeout,
        # a class of contention this codebase has a documented history of) left the
        # fingerprint already advanced: every subsequent tick then matched the skip
        # check above and the cache stayed silently frozen at its last good values
        # until some unrelated real SELL happened to move MAX(id) again. Still recorded
        # on the very first real call too (when _win_rate_cache was still empty), so
        # the next tick has a real baseline instead of its __init__ default.
        if have_fingerprint:
            self._win_rate_cache_last_sell_id = latest_sell_id
            self._win_rate_cache_last_shorts_sig = shorts_sig

    async def _process_sell_analysis_queue(self) -> None:
        """"Recent Sell" post-mortem (2026-08-21, owner request: "an analisys of what
        the program could have done for a better sell if warented... saved for future
        analysis"). Drains at most one pending immediate post-mortem and one due delayed
        follow-up per call (bounded real Claude spend per tick, same "small bounded batch
        per pass" pattern as this project's other periodic queues, e.g. On Deck
        backfill). The raw facts were already captured synchronously by
        Portfolio.close_position_async at the moment of close (see that method) --
        this only ever generates the AI judgment on top of already-safe, already-
        persisted data, so a failure here just leaves a row pending for the next tick,
        never loses anything."""
        pending = await self.portfolio.get_pending_sell_analyses(limit=1)
        for row in pending:
            ticker = row["ticker"]
            company_name = self.research_reports.get(ticker, {}).get("company_name", ticker)
            async with self.portfolio._db.execute(
                "SELECT price, reason, pnl, timestamp FROM trade_history "
                "WHERE trade_id = ? AND action = 'SELL' ORDER BY timestamp ASC",
                (row["trade_id"],),
            ) as cur:
                tranche_rows = await cur.fetchall()
            tranches = [
                {"date": ts.split("T")[0] if ts else "unknown", "price": price,
                 "reason": reason or "Not recorded", "pnl": pnl}
                for price, reason, pnl, ts in tranche_rows
            ]
            opened_date = (row["opened_at"] or "").split("T")[0]
            closed_date = (row["closed_at"] or "").split("T")[0]
            price_history = []
            if opened_date:
                try:
                    hist = await self.market_data.get_historical(ticker, period="1y")
                    price_history = [
                        {"date": p["date"], "close": p["close"]}
                        for p in hist if opened_date <= p["date"] <= closed_date
                    ]
                except Exception as e:
                    logger.warning("sell-analysis price history fetch failed for %s: %s", ticker, e)
            days_ago = None
            if row["opened_at"]:
                try:
                    opened_dt = datetime.fromisoformat(row["opened_at"])
                    days_ago = (datetime.now() - opened_dt).total_seconds() / 86400
                except ValueError:
                    pass
            result = await self.research_engine.analyze_sell_decision(
                ticker=ticker, company_name=company_name,
                buy_thesis=row["buy_thesis"], buy_reasoning=row["buy_reasoning"],
                buy_conviction=row["buy_conviction"], buy_rr=row["buy_rr"],
                buy_required_rr=row["buy_required_rr"], entry_price=row["entry_price"],
                opened_at_days_ago=days_ago, tranches=tranches, price_history=price_history,
            )
            if result is None:
                continue  # leaves the row pending -- retried on a later tick
            followup_due = (self._now_et() + timedelta(
                days=self.config.get("research", {}).get("sell_analysis_followup_days", 5)
            )).strftime("%Y-%m-%d")
            exit_price = tranches[-1]["price"] if tranches else None
            await self.portfolio.save_sell_analysis_post_mortem(
                row["trade_id"], result["thesis"], result["reasoning"], followup_due,
                exit_price=exit_price)
            entry = self.add_ai_log(
                ticker, "SELL_ANALYSIS", f"Post-mortem: {result['thesis']}", "info")
            await self.broadcast({"type": "ai_log", "entry": entry})

        today_str = self._now_et().strftime("%Y-%m-%d")
        due = await self.portfolio.get_due_sell_analysis_followups(today_str, limit=1)
        for row in due:
            ticker = row["ticker"]
            company_name = self.research_reports.get(ticker, {}).get("company_name", ticker)
            closed_date = (row["closed_at"] or "").split("T")[0]
            price_history_since = []
            if closed_date:
                try:
                    hist = await self.market_data.get_historical(ticker, period="3mo")
                    price_history_since = [
                        {"date": p["date"], "close": p["close"]}
                        for p in hist if p["date"] > closed_date
                    ]
                except Exception as e:
                    logger.warning("sell-analysis followup price fetch failed for %s: %s", ticker, e)
            closed_days_ago = None
            if row["closed_at"]:
                try:
                    closed_dt = datetime.fromisoformat(row["closed_at"])
                    closed_days_ago = (datetime.now() - closed_dt).total_seconds() / 86400
                except ValueError:
                    pass
            followup = await self.research_engine.analyze_sell_followup(
                ticker=ticker, company_name=company_name,
                post_mortem_thesis=row["post_mortem_thesis"],
                post_mortem_reasoning=row["post_mortem_reasoning"],
                exit_price=row["exit_price"] if row["exit_price"] is not None else row["entry_price"],
                closed_at_days_ago=closed_days_ago,
                price_history_since=price_history_since,
            )
            if followup is None:
                continue  # retried on a later due check -- followup_due_date stays in the past
            await self.portfolio.save_sell_analysis_followup(row["trade_id"], followup)
            entry = self.add_ai_log(
                ticker, "SELL_ANALYSIS", f"Post-mortem follow-up: {followup}", "info")
            await self.broadcast({"type": "ai_log", "entry": entry})

    def _ytd_pnl(self) -> tuple[float | None, float | None]:
        """Year-to-date P&L. When the account's entire real history began within the current
        year (true here since go-live 2026-07-12), YTD is definitionally identical to Total
        P&L -- so this uses the same initial_capital origin Total P&L uses (`Portfolio.
        total_pnl`), not the first performance_history snapshot.

        Bug found live 2026-07-21 (user: "i think its off"): the daily-snapshot mechanism
        didn't exist at go-live, so the earliest entry in performance_history is dated
        2026-07-13 -- one day AFTER inception -- and by then the account had already made
        $133.12 of real gains. Using that entry as the YTD baseline silently understated
        true YTD gain by that first day's gain (2.91% Total vs 1.56% YTD at the time this
        was caught, a $133.12 / 1.35pp gap that should not have existed). Falls back to a
        real Jan-1 performance_history snapshot only once the account has survived past its
        first calendar-year boundary, since at that point initial_capital is no longer a
        correct YTD anchor (it would include prior years' gains too)."""
        year_start = f"{self._now_et().year}-01-01"
        if self.live_account_start >= year_start:
            base = self.portfolio.initial_capital
        else:
            candidates = [p for p in self.performance_history if p["date"] >= year_start]
            if not candidates:
                return None, None
            base = candidates[0]["portfolio_value"]
        if not base:
            return None, None
        current = self.portfolio.total_value
        pnl = current - base
        return round(pnl, 2), round(pnl / base * 100, 2)

    def _week_start_value(self, iso_year: int, iso_week: int) -> float:
        """Portfolio value baseline for one ISO calendar week: the last
        performance_history snapshot strictly before that week's Monday, or
        initial_capital if no earlier snapshot exists yet (the very first
        week real data covers). Shared by _weekly_pnl_buckets() (historical
        breakdown) and _week_pnl() (live tile) so both agree on week
        boundaries (2026-07-27)."""
        monday_str = date.fromisocalendar(iso_year, iso_week, 1).isoformat()
        candidates = [p for p in self.performance_history if p["date"] < monday_str]
        if not candidates:
            return self.portfolio.initial_capital
        return max(candidates, key=lambda p: p["date"])["portfolio_value"]

    def _weekly_pnl_buckets(self) -> list[dict]:
        """Groups performance_history into real ISO calendar weeks (Monday-Sunday,
        date.isocalendar()) for the Week P/L popup's historical breakdown
        (2026-07-27 redesign -- was a single trailing-7-day figure). Each bucket's
        P&L is settled-snapshot-to-settled-snapshot (end_value is the last
        snapshot captured so far, not a live quote) -- the live tile itself
        (_week_pnl below) is what stays intraday-accurate for the current week."""
        if not self.performance_history:
            return []
        groups: dict[tuple[int, int], list[dict]] = defaultdict(list)
        for p in self.performance_history:
            d = date.fromisoformat(p["date"])
            iso_year, iso_week, _ = d.isocalendar()
            groups[(iso_year, iso_week)].append(p)

        today = self._now_et().date()
        current_key = today.isocalendar()[:2]
        # weekday() < 5 (Mon=0..Fri=4) -- fixed 2026-08-15, owner report: the ISO week
        # doesn't calendar-roll to the next one until Monday, so a plain iso-week-number
        # match kept showing "(in progress)" all through Saturday/Sunday even though the
        # market only trades Mon-Fri and nothing can change that week's P&L again until
        # the next trading week starts. "In progress" now means "this ISO week AND
        # today's still a weekday" -- turns off at midnight Friday night, not at the
        # actual ISO week boundary (midnight Sunday).
        is_current_week_and_weekday = today.weekday() < 5
        buckets = []
        for (iso_year, iso_week), entries in groups.items():
            entries_sorted = sorted(entries, key=lambda p: p["date"])
            start_value = self._week_start_value(iso_year, iso_week)
            end_value = entries_sorted[-1]["portfolio_value"]
            pnl = end_value - start_value
            buckets.append({
                "iso_year": iso_year,
                "iso_week": iso_week,
                "start_date": entries_sorted[0]["date"],
                "end_date": entries_sorted[-1]["date"],
                "pnl": round(pnl, 2),
                "pnl_pct": round(pnl / start_value * 100, 2) if start_value else None,
                "is_current": (iso_year, iso_week) == current_key and is_current_week_and_weekday,
            })
        buckets.sort(key=lambda b: (b["iso_year"], b["iso_week"]), reverse=True)
        return buckets

    def _daily_pnl_buckets(self) -> list[dict]:
        """Backs the Day P/L popup's running per-day history list (2026-08-14, owner
        request: "a running history of every days P/L... backdate all the way to
        inception"). Same day-over-day-diff shape as _weekly_pnl_buckets() above, just
        against consecutive performance_history entries instead of ISO week boundaries
        -- each settled day's P&L is that day's own portfolio_value minus the PRIOR
        entry's (the very first entry in the file diffs against initial_capital, same
        "no earlier snapshot yet" fallback _week_start_value uses).

        Deliberately reads the full, unfiltered performance_history list, no recent-
        window truncation -- checked live (2026-08-14) whether Alpaca's own portfolio-
        history API could backfill further back than this file's own first entry
        (2026-07-13): it can, down to 2026-07-07, but everything before
        self.live_account_start (2026-07-12, the Sunday before that first Monday --
        now sourced from the self-initializing _get_or_init_account_genesis rather
        than a hardcoded literal, see that function's docstring) is the
        already-documented pre-migration dev/test window this codebase filters out
        everywhere else -- so this file's own first entry already IS genuine day one,
        nothing to backfill.

        Today itself is intentionally NOT included here -- it's still in progress and
        has no settled performance_history entry yet; the live figure for "today"
        comes from Portfolio.day_pnl/day_pnl_pct directly (the same numbers already
        driving the Day P/L tile), stitched in by the caller so today always shows
        instantly rather than only appearing after tonight's snapshot job runs."""
        if not self.performance_history:
            return []
        entries_sorted = sorted(self.performance_history, key=lambda p: p["date"])
        buckets = []
        prev_value = self.portfolio.initial_capital
        for entry in entries_sorted:
            value = entry["portfolio_value"]
            pnl = value - prev_value
            buckets.append({
                "date": entry["date"],
                "pnl": round(pnl, 2),
                "pnl_pct": round(pnl / prev_value * 100, 2) if prev_value else None,
            })
            prev_value = value
        buckets.reverse()
        return buckets

    def _week_pnl(self) -> tuple[float | None, float | None]:
        """Live P&L for the CURRENT ISO calendar week -- same (pnl, pnl_pct) shape
        as before, but "week" now means a real Monday-Sunday ISO week (matching
        _weekly_pnl_buckets()'s historical breakdown) instead of a trailing 7
        calendar days (2026-07-27 redesign, see
        docs/superpowers/specs/2026-07-27-week-pnl-redesign-design.md). Diffs
        against the LIVE portfolio value (not the latest stored snapshot) so the
        tile stays intraday-accurate, unlike the settled end-of-day figures
        _weekly_pnl_buckets() returns for the popup."""
        today = self._now_et().date()
        iso_year, iso_week, _ = today.isocalendar()
        base = self._week_start_value(iso_year, iso_week)
        if not base:
            return None, None
        current = self.portfolio.total_value
        pnl = current - base
        return round(pnl, 2), round(pnl / base * 100, 2)

    async def get_scan_status(self) -> dict:
        return {
            "current_ticker": self.current_ticker,
            "cycle": self.cycle_count,
            "index": self.scan_index,
            "total": await self.watchlist_manager.size(),
            "next_cycle": self.next_cycle_at,
            "run_status": self.run_status(),
        }

    def _rank_position(self, ticker: str) -> float:
        """Score a held position — lower score = weaker holding, better swap candidate.

        Confirmed dead code as of 2026-08-24 (GitHub #84 investigation) -- this
        function's only callers are inside _try_rotation_swap below, and
        _try_rotation_swap's own only caller is _buy_from_watchlist_by_price, already
        documented elsewhere in this file as dead (zero callers, superseded by the
        2026-07-17 Watchlist-removal redesign). The real live promotion path
        (_attempt_near_miss_promotion) dropped its own rotation-swap-on-full-portfolio
        behavior entirely on 2026-07-20/21 -- see that function's own docstring and
        the "max_positions is now purely the sizing guideline" comment inside it --
        so nothing in the live system reaches this formula today.

        This uses conviction + unrealized_pnl_pct/10, a genuinely different (and
        independently drifted) formula from the shared _on_deck_composite_score
        (conviction + margin_of_safety_pct/10 + rr_vs_gate*2, capped 2026-08-12) that
        ranks On Deck/On Shore candidates -- a real inconsistency were this code ever
        live, since it doesn't use the same conviction-scaled R/R comparison at all.
        Left unreconciled and left in place (not deleted) per this project's standing
        precedent for confirmed-dead code -- see e.g. _replace_one_watchlist_slot's
        and analyze_stock_with_logging's own docstrings for the same pattern. If this
        code is ever revived, reconcile it with _on_deck_composite_score at that
        point, using each held position's own current conviction/margin_of_safety_pct/
        R/R (computable from its cached report + entry/stop/current price), rather
        than reviving this drifted formula as-is."""
        pos = self.portfolio.positions.get(ticker)
        if not pos:
            return float("inf")

        report = self.research_engine.reports.get(ticker)
        conviction = report.conviction_score if report else 5

        return conviction + (pos.unrealized_pnl_pct / 10)

    async def _try_rotation_swap(self, new_candidate: dict, rotated_out: set | None = None) -> tuple[bool, float]:
        """Sell weakest holding if new candidate scores higher. Returns (swapped, proceeds)."""
        from src.decision.signal_generator import TradeSignal
        from src.research.engine import Signal as Sig

        today = self._now_et().date()
        already_sold = rotated_out or set()

        # Only consider positions not already rotated out this cycle and not bought today
        eligible = [
            t for t in self.portfolio.positions
            if t not in already_sold
            and (self.portfolio.positions[t].opened_at is None
                 or self.portfolio.positions[t].opened_at.date() != today)
        ]

        ranked = sorted(eligible, key=lambda t: self._rank_position(t))

        if not ranked:
            return False, 0.0

        weakest_ticker = ranked[0]
        weakest_score = self._rank_position(weakest_ticker)
        new_score = new_candidate["score"]

        weakest_pos = self.portfolio.positions[weakest_ticker]
        weakest_report = self.research_engine.reports.get(weakest_ticker)
        weakest_conviction = weakest_report.conviction_score if weakest_report else 5

        if new_score <= weakest_score:
            entry = self.add_ai_log(new_candidate["ticker"], "ROTATION",
                f"New candidate (score {new_score:.1f}) does not beat weakest holding "
                f"{weakest_ticker} (score {weakest_score:.1f}) — keeping current portfolio", "info")
            await self.broadcast({"type": "ai_log", "entry": entry})
            return False, 0.0

        entry = self.add_ai_log(weakest_ticker, "ROTATION",
            f"SWAPPING {weakest_ticker} (conviction {weakest_conviction}, P&L {weakest_pos.unrealized_pnl_pct:+.1f}%) "
            f"→ {new_candidate['ticker']} (conviction {new_candidate['conviction']}, "
            f"margin of safety {new_candidate['margin']:.0f}%)", "sell")
        await self.broadcast({"type": "ai_log", "entry": entry})

        sell_signal = TradeSignal(
            ticker=weakest_ticker, signal=Sig.SELL, conviction=10,
            entry_price=weakest_pos.current_price, stop_loss=0,
            take_profit_targets=[], position_size_pct=0,
            position_size_dollars=weakest_pos.market_value,
            shares=weakest_pos.shares,
            reasoning=f"Portfolio rotation: replacing with stronger candidate {new_candidate['ticker']}",
            research_report=weakest_report, generated_at=datetime.now(),
            should_execute=True,
        )

        proceeds = weakest_pos.market_value
        try:
            order = await self.order_manager.execute(sell_signal)
            if order and order.status == OrderStatus.FILLED:
                # Log the real fill price, not the pre-trade pos.current_price snapshot
                # sell_signal was built from (2026-08-08, GitHub #53).
                if order.filled_price is not None:
                    sell_signal.entry_price = order.filled_price
                self.trade_logger.log_trade(sell_signal, is_paper=getattr(self.order_manager.broker, "paper", True))
                result = {
                    "ticker": weakest_ticker, "status": order.status.value,
                    "filled_price": order.filled_price,
                    "shares": weakest_pos.shares,
                    "pnl": round(weakest_pos.unrealized_pnl, 2),
                }
                await self.broadcast({"type": "trade_executed", "trade": result})
                entry = self.add_ai_log(weakest_ticker, "ROTATION",
                    f"SOLD {weakest_pos.shares} shares — P&L: ${weakest_pos.unrealized_pnl:+.2f} "
                    f"— making room for {new_candidate['ticker']}", "sell")
                await self.broadcast({"type": "ai_log", "entry": entry})
                logger.info("Rotation: sold %s (score %.1f) to make room for %s (score %.1f)",
                            weakest_ticker, weakest_score, new_candidate["ticker"], new_score)
                if rotated_out is not None:
                    rotated_out.add(weakest_ticker)
                return True, 0.0  # portfolio.cash already updated by _execute_sell
            elif order and order.status == OrderStatus.PARTIAL:
                if order.filled_quantity is not None:
                    sell_signal.shares = order.filled_quantity
                if order.filled_price is not None:
                    sell_signal.entry_price = order.filled_price
                self.trade_logger.log_trade(sell_signal, is_paper=getattr(self.order_manager.broker, "paper", True))
                # Broadcast trade_executed for PARTIAL fills too (2026-07-21) -- the frontend
                # no longer reads this message's payload at all (just uses it as a trigger to
                # re-fetch /api/trade-history), so the original "phantom full sale" risk that
                # kept PARTIAL fills off this broadcast no longer applies. Without this, a
                # partial fill was correctly logged to trade_history but invisible on the
                # Trades tab until the next full page reload.
                await self.broadcast({"type": "trade_executed", "trade": {
                    "ticker": weakest_ticker, "status": order.status.value,
                    "filled_price": order.filled_price, "shares": sell_signal.shares,
                }})
                await self.broadcast({"type": "portfolio", "portfolio": self.get_portfolio_snapshot()})
                entry = self.add_ai_log(weakest_ticker, "ROTATION",
                    f"Rotation sell PARTIAL for {weakest_ticker} — position partially reduced, "
                    f"slot not freed for {new_candidate['ticker']}", "warning")
                await self.broadcast({"type": "ai_log", "entry": entry})
                return False, 0.0  # slot not freed — don't proceed with new buy
            elif order and order.status not in (OrderStatus.REJECTED, OrderStatus.CANCELLED):
                # PENDING / SUBMITTED (after-hours) — proceeds not credited yet
                if rotated_out is not None:
                    rotated_out.add(weakest_ticker)
                return True, proceeds  # report uncredited proceeds to effective_cash
        except Exception as e:
            entry = self.add_ai_log(weakest_ticker, "ERROR", f"Rotation sell failed: {e}", "error")
            await self.broadcast({"type": "ai_log", "entry": entry})

        return False, 0.0

    async def _auto_execute_signal(self, report, ticker: str, is_sell: bool, held: bool):
        """Auto-sell on a held position whose re-analysis signal dropped to SELL.

        Sell-side only -- the dead `is_buy` parameter and its docstring's claim that
        "buys are deferred until after deep-dive confirmation" were removed (GitHub
        #153): the body only ever branched on `is_sell and held`, the sole caller
        always passed False, and the deep-dive-confirmation auto-buy subsystem that
        sentence described was deleted under GitHub #72. All real buying happens via
        _attempt_near_miss_promotion (see CLAUDE.md's On Deck Buy Pipeline)."""
        from src.decision.signal_generator import TradeSignal
        from src.research.engine import Signal as Sig

        if is_sell and held:
            pos = self.portfolio.positions.get(ticker)
            if not pos:
                return
            sell_signal = TradeSignal(
                ticker=ticker, signal=Sig.SELL, conviction=report.conviction_score,
                entry_price=pos.current_price, stop_loss=0,
                take_profit_targets=[], position_size_pct=0,
                position_size_dollars=pos.market_value,
                shares=pos.shares, reasoning=f"Auto-sell: signal dropped to {report.signal.value}",
                research_report=report, generated_at=datetime.now(),
                should_execute=True,
            )
            try:
                order = await self.order_manager.execute(sell_signal)
                if order and order.status == OrderStatus.FILLED:
                    # Log the real fill price, not the pre-trade pos.current_price snapshot
                    # sell_signal was built from (2026-08-08, GitHub #53).
                    if order.filled_price is not None:
                        sell_signal.entry_price = order.filled_price
                    self.trade_logger.log_trade(sell_signal, is_paper=getattr(self.order_manager.broker, "paper", True))
                    result = {
                        "ticker": ticker,
                        "status": order.status.value,
                        "filled_price": order.filled_price,
                        "shares": pos.shares,
                        "pnl": round(pos.unrealized_pnl, 2),
                    }
                    await self.broadcast({"type": "trade_executed", "trade": result})
                    await self.broadcast({"type": "portfolio", "portfolio": self.get_portfolio_snapshot()})
                    entry = self.add_ai_log(ticker, "AUTO_TRADE",
                        f"AUTO SELL {pos.shares} shares @ ${order.filled_price or pos.current_price:.2f} "
                        f"P&L: ${pos.unrealized_pnl:+.2f}", "sell")
                    await self.broadcast({"type": "ai_log", "entry": entry})
                    logger.info("Auto-executed SELL %s — %.4g shares, P&L $%.2f",
                                ticker, pos.shares, pos.unrealized_pnl)
                    _fp = order.filled_price or pos.current_price
                    asyncio.create_task(_notify(
                        f"SELL {ticker}",
                        f"{sell_signal.shares:.4g} shares @ ${_fp:.2f} | P&L ${pos.unrealized_pnl:+.2f}",
                        priority="high", tags="red_circle"))
                elif order and order.status == OrderStatus.PARTIAL:
                    if order.filled_quantity is not None:
                        sell_signal.shares = order.filled_quantity
                    if order.filled_price is not None:
                        sell_signal.entry_price = order.filled_price
                    self.trade_logger.log_trade(sell_signal, is_paper=getattr(self.order_manager.broker, "paper", True))
                    # Broadcast trade_executed too (2026-07-21) -- see the matching comment
                    # in _try_rotation_swap for why this is now safe for PARTIAL fills.
                    await self.broadcast({"type": "trade_executed", "trade": {
                        "ticker": ticker, "status": order.status.value,
                        "filled_price": order.filled_price, "shares": sell_signal.shares,
                    }})
                    await self.broadcast({"type": "portfolio", "portfolio": self.get_portfolio_snapshot()})
                    entry = self.add_ai_log(ticker, "AUTO_TRADE",
                        f"Auto-sell PARTIAL for {ticker} — position partially reduced", "warning")
                    await self.broadcast({"type": "ai_log", "entry": entry})
                elif order:
                    entry = self.add_ai_log(ticker, "AUTO_TRADE",
                        f"Auto-sell rejected by broker: {order.status.value}", "error")
                    await self.broadcast({"type": "ai_log", "entry": entry})
            except Exception as e:
                entry = self.add_ai_log(ticker, "AUTO_TRADE", f"Auto-sell failed: {e}", "error")
                await self.broadcast({"type": "ai_log", "entry": entry})

    # ── Broker integration ─────────────────────────────────────────────

    async def connect_broker(self):
        try:
            await self.order_manager.connect()
            self.broker_connected = True
            self._broker_connected_at = self._now_et()
            broker = self.config["trading"]["broker"]
            mode = "PAPER" if self.config["trading"]["paper_trading"] else "LIVE"
            entry = self.add_ai_log("SYSTEM", "BROKER", f"Connected to {broker.upper()} ({mode})", "success")
            await self.broadcast({"type": "ai_log", "entry": entry})
            await self.broadcast({"type": "broker_status", "connected": True, "broker": broker, "mode": mode})
        except Exception as e:
            self.broker_connected = False
            logger.warning("Broker connection failed: %s — trading disabled", e)
            entry = self.add_ai_log("SYSTEM", "BROKER", f"Connection failed: {e}", "error")
            await self.broadcast({"type": "ai_log", "entry": entry})
            await self.broadcast({"type": "broker_status", "connected": False})

    async def _confirm_day_start_from_broker(self) -> None:
        """Day P/L starts from Alpaca's own previous close (2026-12-04, owner: "i dont think the day p/l card is
        working right with the shorts"). The midnight reset in position_update_loop is only a stand-in: it reads the
        account at after-hours prices, so 12-04 started at $10,238.00 against Alpaca's $10,235.54 close. Once
        Alpaca's last_equity is for the prior trading session (its balance_asof says which), that becomes today's
        baseline -- checked at most once a minute until then; a restart reads day_start_asof and doesn't re-ask.
        Display and the daily-loss check only: a failed read just leaves the stand-in for the next try."""
        now = datetime.now()
        if self._day_start_check_at and (now - self._day_start_check_at).total_seconds() < 60:
            return
        self._day_start_check_at = now
        today = self._now_et().date().isoformat()
        try:
            prior = sdip.prior_session_date(await self._stress_dip_sessions(), today)
            if not prior or self.portfolio.day_start_confirmed(today, prior):
                return
            account = await self.order_manager.broker.get_account()
        except Exception as e:
            logger.warning("Day P/L baseline check failed (keeping the current one): %s", e)
            return
        old = self.portfolio.day_start_value
        if not self.portfolio.apply_broker_day_start(account.last_equity, account.balance_asof, prior, today):
            return
        await self.portfolio._save_state()
        entry = self.add_ai_log(
            "SYSTEM", "PORTFOLIO",
            f"Day P/L now measured from Alpaca's {prior} close ${account.last_equity:,.2f} "
            f"(the bot's own start-of-day figure was ${old:,.2f})", "neutral")
        await self.broadcast({"type": "ai_log", "entry": entry})
        await self.broadcast({"type": "portfolio", "portfolio": self.get_portfolio_snapshot()})

    async def position_update_loop(self):
        _current_day = self._now_et().date()
        while True:
            await asyncio.sleep(10)

            # Reset daily P&L at the start of each new trading day — regardless of broker state
            today = self._now_et().date()
            if today != _current_day:
                _current_day = today
                self.portfolio.new_trading_day(today.strftime("%Y-%m-%d"))
                await self.portfolio._save_state()
                # Persist each position's freshly-snapshotted day_open_price (2026-07-22) --
                # new_trading_day() only updates the in-memory values, matching its existing
                # synchronous signature; the actual DB write needs to happen here.
                for _pos in list(self.portfolio.positions.values()):
                    await self.portfolio._save_position(_pos)
                logger.info("New trading day %s — daily P&L reset", today)
                entry = self.add_ai_log("SYSTEM", "PORTFOLIO",
                    f"New trading day — daily P&L reset to $0", "neutral")
                await self.broadcast({"type": "ai_log", "entry": entry})
                await self.broadcast({"type": "portfolio",
                                     "portfolio": self.get_portfolio_snapshot()})

            # Gated on stopped only, NOT paused (GitHub #78 fix, 2026-08-24, ported
            # from AICryptoTrading's identical, already-working position_loop guard)
            # -- position management (stop-loss/trailing-stop/protection-gap checks/
            # exit-order sync) has zero AI cost and must keep running through an
            # ordinary pause, per this feature's own __init__ design comment ("held
            # positions stay fully protected" while paused). Only a full Stop halts
            # it too. Before this fix, self.stopped was never checked here at all --
            # the one loop the "stopped=True... position_update_loop itself stops"
            # comment specifically calls out kept running regardless.
            if self.stopped:
                continue
            if not self.broker_connected:
                continue
            await self._confirm_day_start_from_broker()
            try:
                _prev_prices = {t: pos.current_price for t, pos in self.portfolio.positions.items()}
                _closed_at_broker = await self.order_manager.update_positions()
                for _c in _closed_at_broker:
                    await self._report_alpaca_detected_close(
                        _c["ticker"], _c["shares"], _c["fill_price"], _c["pnl"])
                for _c in self.order_manager.pop_stream_closed_reports():
                    await self._report_alpaca_detected_close(
                        _c["ticker"], _c["shares"], _c["fill_price"], _c["pnl"])
                # Settle buy-cash commitments against the fills just reconciled above
                # (2026-09-01) -- this is the same cycle that turns a pending buy into
                # a real position, so it's where a commitment stops being needed.
                self._prune_pending_buy_reservations()

                # ── Protection-gap verification, every 10s (2026-07-21) ──
                # Previously only sync_exit_orders' hourly pass would ever notice a held
                # position missing real stop/TP orders at the broker — EPRT sat unprotected
                # for roughly a day because of exactly this gap. check_protection_gaps() is
                # read-only (no order calls), so this costs one extra get_open_orders() call
                # per 10s cycle.
                #
                # Alert visibility is delayed (2026-07-23) — see _protection_gap_first_seen's
                # docstring in __init__ — but remediation is NOT: sync_exit_orders() fires on
                # EVERY cycle a gap is open, independent of whether the alert has fired yet.
                # This also fixes a real bug found live the same night: the old code fired
                # sync_exit_orders() from INSIDE the 5-minute re-alert cooldown's guard, so a
                # persisting gap could go up to 5 minutes between retry attempts even though
                # nothing was stopping it from retrying sooner (confirmed: INSW needed 3
                # attempts over ~7 minutes, spaced by the alert cooldown, not by anything
                # about the gap itself).
                #
                # Gated on the pre-open-or-market-open window (2026-07-30, BEN incident) --
                # this whole block used to run unconditionally, 24/7, every 10s. During
                # genuinely dead overnight hours, a missing DAY order is completely
                # expected (the prior session's already expired), not a real gap, and
                # attempting remediation risks acting on a stale/degenerate overnight quote
                # with no genuine price move behind it -- see
                # _exit_order_maintenance_window_open's docstring for the exact incident.
                # Scoped to just this block (not a bare `continue`) -- the rest of this
                # tick (stop-loss/trailing-stop tracking, etc. below) must keep running
                # regardless of this window.
                if self._exit_order_maintenance_window_open():
                    _gaps = await self.order_manager.check_protection_gaps()
                    _gap_tickers = {g["ticker"] for g in _gaps}
                    _gap_alert_delay = self.config.get("risk_management", {}).get(
                        "protection_gap_alert_delay_seconds", 30)
                    for _t in list(self._protection_gap_first_seen):
                        if _t not in _gap_tickers:
                            del self._protection_gap_first_seen[_t]
                            # Only announce a resolution if the gap was actually announced in
                            # the first place — a gap that self-healed inside the alert delay
                            # was never shown, so "resolved" would be an orphaned message with
                            # no matching "detected" line above it.
                            was_alerted = self._protection_gap_alerted.pop(_t, None) is not None
                            if was_alerted:
                                _resolved_entry = self.add_ai_log(_t, "RISK",
                                    f"✅ Protection gap resolved for {_t} — real stop/TP order "
                                    "confirmed at the broker again", "success")
                                await self.broadcast({"type": "ai_log", "entry": _resolved_entry})
                    for _g in _gaps:
                        _ticker = _g["ticker"]
                        if _ticker not in self._protection_gap_first_seen:
                            self._protection_gap_first_seen[_ticker] = self._now_et()
                        _elapsed = (self._now_et() - self._protection_gap_first_seen[_ticker]).total_seconds()
                        # Loud alert (ai_log + push notification) suppressed outside real
                        # trading hours (2026-08-28, AIZ incident) -- confirmed against
                        # Alpaca's own docs that a plain stop order is not extended-hours
                        # eligible at all, so a rejection of this kind before 9:30 AM ET
                        # cannot be resolved by retrying harder or waiting a few more
                        # minutes; sync_exit_orders' own remediation loop below is
                        # completely unaffected by this and keeps retrying on its existing
                        # backoff schedule exactly as before. Alerting on every ~5-minute
                        # retry all night for something structurally unfixable until the
                        # market opens is alarm fatigue, not actionable signal -- real
                        # AIZ incident: 11 identical alerts over 17 hours, all before the
                        # market ever opened. _protection_gap_first_seen keeps accruing
                        # unconditionally in the background the whole time, so the instant
                        # real trading hours begin, a still-open gap (now genuinely
                        # fixable, and therefore genuinely urgent) is alerted immediately
                        # with no additional wait -- _gap_alert_delay was already satisfied
                        # hours ago.
                        if _elapsed >= _gap_alert_delay and _is_regular_trading_hours(self._now_et()):
                            _last = self._protection_gap_alerted.get(_ticker)
                            if _last is None or (self._now_et() - _last).total_seconds() >= 300:
                                self._protection_gap_alerted[_ticker] = self._now_et()
                                _entry = self.add_ai_log(_ticker, "RISK",
                                    f"⚠️ PROTECTION GAP — {_g['reason']}", "error")
                                await self.broadcast({"type": "ai_log", "entry": _entry})
                                logger.error("Protection gap detected for %s: %s", _ticker, _g["reason"])
                                asyncio.create_task(_notify(
                                    f"⚠️ {_ticker} unprotected",
                                    _g["reason"],
                                    priority="urgent", tags="rotating_light"))
                        elif _elapsed >= _gap_alert_delay:
                            logger.info(
                                "Protection gap for %s outside regular trading hours (a "
                                "stop order isn't extended-hours eligible at Alpaca) -- "
                                "remediation keeps retrying below; loud alert suppressed "
                                "until the market opens: %s",
                                _ticker, _g["reason"],
                            )
                    if _gaps:
                        # Attempt an immediate fix on every cycle regardless of alert-display
                        # gating above — most gaps (missing/mispriced order) are exactly what
                        # sync_exit_orders already knows how to correct. A data corruption gap
                        # (0 targets, stop_loss<=0) can't be auto-fixed by it — it'll log its
                        # own warning and skip.
                        #
                        # Fired ONCE per tick regardless of how many tickers have a gap
                        # (fixed 2026-07-28, DV incident) — sync_exit_orders() already walks
                        # every held position in one pass; the old code created one task PER
                        # gap ticker, so any tick with 2+ simultaneous gaps (routine right
                        # after a restart, when several trailing stops need a ratchet at once)
                        # spawned redundant concurrent calls. sync_exit_orders' own
                        # _sync_in_progress guard can't just drop a concurrent call outright
                        # (a real fix for the 2026-07-17 ECPG incident — see
                        # TestSyncExitOrdersRerun), so each redundant call instead forced an
                        # immediate extra pass ~1s later, re-touching tickers the first pass
                        # had already fixed. That extra pass raced Alpaca's own eventual-
                        # consistency window on the replace-in-place path (a stale order id
                        # can still list as "open" for a second or more after being
                        # superseded), producing a doomed re-replace, a failed cancel, and
                        # finally a spurious available:0 on a brand-new placement — the shares
                        # were never actually free, they were still legitimately held by the
                        # first pass's still-live stop. DV was never actually unprotected;
                        # this just made the system fight itself and log a false alarm.
                        asyncio.create_task(self.order_manager.sync_exit_orders())

                _direction_changed = False
                for t, pos in self.portfolio.positions.items():
                    _old = _prev_prices.get(t)
                    if _old is not None and pos.current_price != _old:
                        self.price_direction[t] = "up" if pos.current_price > _old else "down"
                        _direction_changed = True
                if _direction_changed:
                    asyncio.create_task(
                        asyncio.to_thread(_save_price_direction_cache, self.price_direction))

                for ticker, pos in list(self.portfolio.positions.items()):
                    market_open = self._is_market_open()

                    # ── Auto-close cooldown: suppress repeated close attempts for 5 minutes ──
                    # Without this, a trailing-stop or stop-loss condition that stays true
                    # across 30-second cycles submits a new market sell every 30 seconds
                    # (e.g. pre-market PENDING orders accumulate), flooding Alpaca's order
                    # engine and potentially corrupting the paper/live account state.
                    _cooldown_until = self._auto_close_cooldown.get(ticker)
                    _on_cooldown = (
                        _cooldown_until is not None
                        and datetime.now() < _cooldown_until
                    )

                    # ── Stop loss ──
                    _active_conditions = self._risk_condition_active.setdefault(ticker, set())
                    if pos.stop_loss > 0 and pos.current_price <= pos.stop_loss:
                        _was_active = "stop_loss" in _active_conditions
                        _active_conditions.add("stop_loss")
                        if not _was_active:
                            entry = self.add_ai_log(ticker, "RISK",
                                f"STOP LOSS triggered at ${pos.current_price:.2f}", "sell")
                            await self.broadcast({"type": "ai_log", "entry": entry})
                        # First reading of a brand-new breach, seen within the post-
                        # reconnect confirm window -- defer the close one tick rather
                        # than acting on a possibly-stale just-reconnected snapshot
                        # (2026-08-27, AIT/CCEP incident -- see
                        # _within_reconnect_confirm_window's docstring).
                        _needs_confirm = not _was_active and self._within_reconnect_confirm_window()
                        if _needs_confirm:
                            logger.warning(
                                "%s stop-loss breach seen within the post-reconnect confirm "
                                "window (price $%.2f, stop $%.2f) — deferring auto-close one "
                                "tick to confirm against a fresh quote",
                                ticker, pos.current_price, pos.stop_loss,
                            )
                        if (self.config["trading"].get("auto_execute", False) and market_open
                                and not _on_cooldown and not _needs_confirm):
                            self._auto_close_cooldown[ticker] = datetime.now() + timedelta(minutes=5)
                            await self._auto_close_position(ticker, pos, "Stop loss hit")
                        elif _on_cooldown:
                            logger.debug("Stop-loss auto-close suppressed for %s — cooldown active until %s",
                                         ticker, _cooldown_until)
                        if ticker not in self.portfolio.positions:
                            continue  # stop-loss already closed the position — skip trailing stop
                    elif "stop_loss" in _active_conditions and pos.stop_loss > 0 and pos.current_price > pos.stop_loss:
                        # Recovered back above the stop -- log it once, symmetric to the
                        # "triggered" message above, then clear so a future re-breach logs
                        # fresh immediately as its own new one-shot.
                        _active_conditions.discard("stop_loss")
                        entry = self.add_ai_log(ticker, "RISK",
                            f"✅ Price recovered above stop loss (${pos.stop_loss:.2f}) — "
                            f"now ${pos.current_price:.2f}", "success")
                        await self.broadcast({"type": "ai_log", "entry": entry})

                    # ── Trailing stop ──
                    # Stress dip-buyer positions (2026-11-26) have their own exits (close
                    # above the 5-day average / 10 sessions) plus the hard stop above --
                    # the graduated trail would cut them on the first bounce.
                    if (self.config["risk_management"].get("trailing_stop_enabled", True)
                            and ticker not in self._stress_dip_book):
                        # Dollar profit-target latch (2026-07-24) -- checked before the
                        # graduated curve below, arms regardless of market hours (it's not
                        # a trade action, just a permanent tightening of the trail used
                        # from here on). See docs/superpowers/specs/
                        # 2026-07-24-dollar-profit-target-trailing-stop-design.md.
                        if (self.config["take_profit"].get("dollar_target_enabled", False)
                                and not pos.profit_target_hit
                                and pos.lifetime_pnl >= self.config["take_profit"].get(
                                    "dollar_target_amount", 30.0)):
                            pos.profit_target_hit = True
                            await self.portfolio._save_position(pos)
                            _target_amt = self.config["take_profit"].get("dollar_target_amount", 30.0)
                            _target_trail = self.config["take_profit"].get("dollar_target_trail_pct", 1.0)
                            entry = self.add_ai_log(ticker, "RISK",
                                f"🎯 Profit target hit (${_target_amt:.2f} lifetime P&L) — "
                                f"tightening trailing stop to {_target_trail:.1f}%", "success")
                            await self.broadcast({"type": "ai_log", "entry": entry})

                        # Single graduated curve from entry (start_pct = this stock's own
                        # derived stop-loss %) down to final_tranche_trail_pct at T3
                        # (2026-07-23, replaces the old 5%->4%->final-tranche-only-interp
                        # step function — see _graduated_trail_pct). trailing_stop_pct is
                        # cached on the position purely for display (the Positions table
                        # shows it in parens next to the stop figure) — it is NOT used to
                        # decide anything; the actual trailing_stop price below is always
                        # recomputed fresh from trail_pct_value directly.
                        start_pct = _derive_stop_pct(
                            pos.entry_price, pos.stop_loss,
                            self.config["take_profit"].get("stop_loss_pct", 5.0))
                        final_trail_pct = self.config["take_profit"].get(
                            "final_tranche_trail_pct", 0.5)
                        t3_price = pos.take_profit_targets[-1] if pos.take_profit_targets else None
                        graduated_pct = _graduated_trail_pct(
                            pos.entry_price, pos.current_price, start_pct, final_trail_pct,
                            pos.t1_target_price, pos.t2_target_price, t3_price,
                            self.config["risk_management"].get(
                                "trailing_stop_follow_tp_targets", False))
                        trail_pct_value = _profit_target_trail_pct(
                            pos.profit_target_hit,
                            self.config["take_profit"].get("dollar_target_trail_pct", 1.0),
                            graduated_pct)
                        trail_pct = 1 - (trail_pct_value / 100)
                        self._trailing_stop_pct_display[ticker] = round(trail_pct_value, 2)
                        if pos.trailing_stop is None:
                            # Arm the moment the position goes positive (2026-07-23,
                            # replaces the old >5%-gain gate) -- the standing hard stop_loss
                            # order is unaffected either way; this only changes when this
                            # second, ratcheting layer starts contributing.
                            if pos.current_price > pos.entry_price:
                                pos.trailing_stop = pos.current_price * trail_pct
                                await self.portfolio._save_position(pos)
                        else:
                            # Already trailing — ratchet up only, using the current graduated trail_pct
                            new_trailing = pos.current_price * trail_pct
                            if new_trailing > pos.trailing_stop:
                                pos.trailing_stop = new_trailing
                                await self.portfolio._save_position(pos)
                        if pos.trailing_stop is not None and pos.current_price <= pos.trailing_stop:
                            _was_active = "trailing_stop" in _active_conditions
                            _active_conditions.add("trailing_stop")
                            _pt_hit = pos.profit_target_hit
                            _label = "PROFIT-TARGET TRAILING STOP" if _pt_hit else "TRAILING STOP"
                            if not _was_active:
                                entry = self.add_ai_log(ticker, "RISK",
                                    f"{_label} triggered at ${pos.current_price:.2f} "
                                    f"(trail: ${pos.trailing_stop:.2f})", "sell")
                                await self.broadcast({"type": "ai_log", "entry": entry})
                            # Same post-reconnect deferral as the plain stop-loss check
                            # above (2026-08-27, AIT/CCEP incident).
                            _needs_confirm = not _was_active and self._within_reconnect_confirm_window()
                            if _needs_confirm:
                                logger.warning(
                                    "%s trailing-stop breach seen within the post-reconnect "
                                    "confirm window (price $%.2f, trail $%.2f) — deferring "
                                    "auto-close one tick to confirm against a fresh quote",
                                    ticker, pos.current_price, pos.trailing_stop,
                                )
                            if (self.config["trading"].get("auto_execute", False) and market_open
                                    and not _on_cooldown and not _needs_confirm):
                                self._auto_close_cooldown[ticker] = datetime.now() + timedelta(minutes=5)
                                _close_reason = ("Profit-target trailing stop hit" if _pt_hit
                                                 else "Trailing stop hit")
                                await self._auto_close_position(ticker, pos, _close_reason)
                            elif _on_cooldown:
                                logger.debug("Trailing-stop auto-close suppressed for %s — cooldown active until %s",
                                             ticker, _cooldown_until)
                            if ticker not in self.portfolio.positions:
                                continue  # trailing stop closed the position — skip conviction-drop
                        elif ("trailing_stop" in _active_conditions and pos.trailing_stop is not None
                                and pos.current_price > pos.trailing_stop):
                            _active_conditions.discard("trailing_stop")
                            entry = self.add_ai_log(ticker, "RISK",
                                f"✅ Price recovered above trailing stop (${pos.trailing_stop:.2f}) — "
                                f"now ${pos.current_price:.2f}", "success")
                            await self.broadcast({"type": "ai_log", "entry": entry})

                        # ── Event-triggered re-analysis for profitable positions (2026-07-27) ──
                        # These are intentionally skipped by position_monitor_loop's periodic
                        # cycle (see _is_position_profitable_enough_to_skip) -- this is their
                        # only re-analysis path, firing only when price actually nears a real
                        # decision point rather than on a fixed schedule. Explicitly excludes
                        # the "already breached" cases above (those already trigger their own
                        # RISK log + auto-close directly) -- only the "approaching but not
                        # there yet" zone fires this.
                        # market_open gate (fixed 2026-07-27, same day, live incident -- this
                        # fired real Claude calls after hours on every restart, since the
                        # periodic path already checks market hours but this one didn't): no
                        # real decision gets made after close (auto-close itself is already
                        # gated on market_open above), so there's nothing for a re-analysis to
                        # usefully inform until the next session anyway.
                        if (ticker in self.portfolio.positions and market_open
                                and self._is_position_profitable_enough_to_skip(pos)):
                            proximity = self.config["research"].get(
                                "position_monitor_event_proximity_pct", 2.0) / 100
                            nearing_stop = (
                                pos.trailing_stop is not None
                                and pos.current_price > pos.trailing_stop
                                and pos.current_price <= pos.trailing_stop * (1 + proximity)
                            )
                            next_target = pos.take_profit_targets[0] if pos.take_profit_targets else None
                            nearing_target = (
                                next_target is not None
                                and pos.current_price < next_target
                                and pos.current_price >= next_target * (1 - proximity)
                            )
                            if nearing_stop or nearing_target:
                                _cd = self._event_monitor_cooldown.get(ticker)
                                cooldown_min = self.config["research"].get(
                                    "position_monitor_event_cooldown_minutes", 60)
                                if _cd is None or datetime.now() >= _cd:
                                    self._event_monitor_cooldown[ticker] = (
                                        datetime.now() + timedelta(minutes=cooldown_min))
                                    asyncio.create_task(asyncio.to_thread(
                                        _save_event_monitor_cooldown,
                                        dict(self._event_monitor_cooldown), dict(self._loss_event_worst_pct)))
                                    _reason = "nearing trailing stop" if nearing_stop else "nearing next target"
                                    asyncio.create_task(
                                        self._reanalyze_held_position(ticker, trigger_label=f"Event ({_reason})"))

                    # ── Event-triggered re-analysis for positions crossing a loss threshold
                    # (2026-07-29) ── Complements position_monitor_loop's periodic sweep
                    # (which already re-checks every underwater/flat position, just on a
                    # fixed up-to-120-minute cadence) with an immediate check the moment a
                    # position crosses meaningfully further underwater -- per user request
                    # (watching IVZ sit underwater with no fresh re-check), waiting up to two
                    # hours to find out whether a losing position is still worth holding is
                    # too slow. Deliberately independent of trailing_stop_enabled -- unlike
                    # the profitable-side event trigger above, this only depends on P/L, not
                    # on a trailing-stop price existing at all. Shares the same per-ticker
                    # cooldown dict/setting as that profitable-side trigger (a position is
                    # never in both the profitable-skip and underwater buckets at once, so
                    # there's no risk of the two competing over the same cooldown entry).
                    # cooldown_active is the SOLE primary gate (see
                    # _loss_retrigger_should_fire) -- a deepening loss (a full
                    # retrigger_step_pct past whatever level last fired) is the only thing
                    # that can bypass an already-active cooldown, never a substitute for
                    # it. Deliberately does NOT clear _loss_event_worst_pct on recovery
                    # above threshold (fixed same day, IVZ incident) -- an earlier version
                    # did, which combined with a since-removed "never fired before ->
                    # always fire" special case in the pure function caused IVZ's P&L
                    # oscillating right around -3.0% for hours to re-fire a real Claude
                    # call every time it dipped back below the threshold, bypassing the
                    # cooldown every single time (17 real calls in one day, nearly all
                    # wasteful repeats). Leaving the stale value in place is harmless --
                    # it only means a future dip needs to be either past cooldown or
                    # deeper than history's worst to bypass it, exactly the intended
                    # behavior.
                    if (ticker in self.portfolio.positions and market_open
                            and not self._is_position_profitable_enough_to_skip(pos)):
                        loss_trigger_pct = self.config["research"].get(
                            "position_monitor_loss_trigger_pct", 3.0)
                        retrigger_pct = self.config["research"].get(
                            "position_monitor_loss_retrigger_pct", 1.0)
                        _cd = self._event_monitor_cooldown.get(ticker)
                        cooldown_min = self.config["research"].get(
                            "position_monitor_event_cooldown_minutes", 60)
                        cooldown_active = _cd is not None and datetime.now() < _cd
                        if _loss_retrigger_should_fire(
                                pos.unrealized_pnl_pct, loss_trigger_pct, retrigger_pct,
                                self._loss_event_worst_pct.get(ticker), cooldown_active):
                            self._event_monitor_cooldown[ticker] = (
                                datetime.now() + timedelta(minutes=cooldown_min))
                            self._loss_event_worst_pct[ticker] = pos.unrealized_pnl_pct
                            asyncio.create_task(asyncio.to_thread(
                                _save_event_monitor_cooldown,
                                dict(self._event_monitor_cooldown), dict(self._loss_event_worst_pct)))
                            asyncio.create_task(
                                self._reanalyze_held_position(
                                    ticker,
                                    trigger_label=f"Event (down {pos.unrealized_pnl_pct:.1f}%)"))

                    # ── Conviction-drop auto-sell ──
                    # Gated on the same profitable/skip bucket (2026-07-27) as
                    # position_monitor_loop -- a comfortably profitable position's cached
                    # report is intentionally NOT kept fresh by the periodic cycle anymore
                    # (see position_monitor_loop's docstring), so its conviction_score here
                    # could be stale by hours or days; letting a stale number drive a real
                    # sell on a winner would defeat the whole point of skipping it above.
                    # market_open + cooldown gates (fixed 2026-08-31, full-codebase
                    # review) -- this branch was the only auto-close caller without
                    # either: the stop-loss and trailing-stop branches above both
                    # require `market_open and not _on_cooldown` and set
                    # _auto_close_cooldown before calling, but this one fired a fresh
                    # market sell on EVERY 10s tick -- including after hours, where
                    # each order just stacks up PENDING (the exact order-flood failure
                    # the cooldown comment at the top of this loop describes), since a
                    # conviction<=4 cached report stays <=4 tick after tick.
                    if (self.config["trading"].get("auto_execute", False)
                            and market_open and not _on_cooldown
                            and ticker in self.portfolio.positions
                            and ticker not in self._stress_dip_book
                            and not self._is_position_profitable_enough_to_skip(pos)):
                        report = self.research_engine.reports.get(ticker)
                        # AI Data Integrity (GitHub #97): analyze_stock() writes its report
                        # into research_engine.reports unconditionally — including a
                        # rule-based fallback (conviction_score=0.0) produced whenever Claude
                        # is unavailable/rate-limited. Without this guard a transient
                        # Anthropic outage would poison every held position's cached report
                        # and this block would force-liquidate them all on the next 10s tick.
                        # Mirrors _reanalyze_held_position's own existing is_fallback guard.
                        if (report and not getattr(report, "is_fallback", False)
                                and report.conviction_score <= 4):
                            self._auto_close_cooldown[ticker] = datetime.now() + timedelta(minutes=5)
                            entry = self.add_ai_log(ticker, "RISK",
                                f"Conviction dropped to {report.conviction_score}/10 — auto-selling", "sell")
                            await self.broadcast({"type": "ai_log", "entry": entry})
                            await self._auto_close_position(ticker, pos,
                                f"Conviction dropped to {report.conviction_score}/10")

                await self.broadcast({"type": "portfolio", "portfolio": self.get_portfolio_snapshot()})
            except Exception as e:
                logger.warning("Position update failed: %s", e)

    def _is_position_profitable_enough_to_skip(self, pos) -> bool:
        """True when a held position is comfortably profitable enough that the periodic
        position-monitor cycle should skip it (2026-07-27) -- see position_monitor_loop's
        docstring for the full reasoning. Shared with the conviction-drop auto-sell check
        in position_update_loop so that check never acts on a report this system has
        deliberately stopped keeping fresh for a winning position."""
        threshold = self.config["research"].get("position_monitor_profitable_skip_pct", 2.0)
        return pos.unrealized_pnl_pct >= threshold

    async def _reanalyze_held_position(self, ticker: str, trigger_label: str = "Periodic"):
        """One held position's re-analysis + logging + auto-execute -- the actual work
        behind both position_monitor_loop's periodic cycle (underwater/flat positions) and
        the event-triggered check in position_update_loop (profitable positions nearing
        their trailing stop or next target). Extracted (2026-07-27) so both callers share
        one implementation rather than drifting apart. trigger_label only affects the
        ai_log wording so the AI Research Engine feed makes clear which path fired it."""
        if ticker not in self.portfolio.positions:
            return
        # research.position_monitor_enabled (2026-08-27, owner request, default False) --
        # single gate covering all 3 real callers of this function (the periodic 2-hour
        # sweep, and both event-triggered checks: profitable-position proximity-to-exit,
        # underwater-position loss-crossing). Owner asked directly whether any of these
        # had ever actually driven a sell, and the real data said no: a full scan of
        # every closed position in trade_history found zero SELL rows attributable to an
        # AI re-analysis verdict -- every real close came from the broker-side mechanical
        # stop-loss/trailing-stop/take-profit system, which is completely independent of
        # this function and is NOT affected by this toggle. The only concrete effect these
        # calls had ever produced was occasionally tightening a stop-loss a bit sooner
        # ("Stop tightened $51.80→$53.50", 2 instances found in the real log). Turned off
        # entirely for now rather than picking and choosing which of the 3 triggers to
        # keep, per explicit owner instruction ("turn them all off for now") -- read live
        # each call (not cached), so re-enabling via the Settings page takes effect
        # immediately with no restart needed.
        if not self.config["research"].get("position_monitor_enabled", False):
            return
        # Stress dip-buyer positions (2026-11-26) are judged only by their own mechanical
        # exits -- an AI re-analysis could tighten their stop or drive a conviction sell.
        if ticker in self._stress_dip_book:
            return
        # 2026-08-30, GitHub #103 -- see _position_reanalysis_in_flight's own
        # docstring at __init__. This function's 3 callers (the periodic sweep,
        # and both event triggers) are all independent and can legitimately
        # target the same ticker within the same few seconds; without this,
        # a concurrent duplicate call fires a second real Claude call for no
        # benefit while the first is still awaiting its own. Marked before
        # entering try/finally (not inside it) so a blocked caller's own early
        # return never reaches the finally block and can't clear a different,
        # still-running call's marker.
        if ticker in self._position_reanalysis_in_flight:
            return
        self._position_reanalysis_in_flight.add(ticker)
        try:
            entry = self.add_ai_log(ticker, "MONITOR", f"{trigger_label} re-analysis starting...")
            await self.broadcast({"type": "ai_log", "entry": entry})

            # model_position_monitor (2026-07-24) -- split off from the shared
            # model_quick_scan default so the sell-decision engine on holdings can
            # be tuned independently of the live buy pipeline.
            report = await self.research_engine.analyze_stock(
                ticker, model=self.config["research"].get("model_position_monitor", "claude-haiku-4-5"))

            pos = self.portfolio.positions.get(ticker)
            if not pos:
                return

            if getattr(report, "is_fallback", False):
                entry = self.add_ai_log(ticker, "MONITOR",
                    f"⚠ Re-analysis failed — AI unavailable. Holding position, manual review recommended.", "error")
                await self.broadcast({"type": "ai_log", "entry": entry})
                return

            # Persist the fresh report (2026-07-20 fix) — this re-analysis used to only
            # log to ai_log and update the lightweight ticker_signals badge (signal/
            # conviction/price, no thesis/fair-value/sector), leaving state.research_reports
            # frozen at whatever was cached at original buy time no matter how many
            # re-analyses ran since. Found via the portfolio health assessment feature
            # flagging stale fair_value_estimate data on long-held positions.
            self._persist_report(report)
            asyncio.create_task(asyncio.to_thread(_save_report_cache, self.research_reports))

            # AI-chosen stop-loss/TP (2026-07-31) -- see docs/superpowers/specs/
            # 2026-07-31-ai-chosen-stop-loss-tp-design.md. Tighten-only for stop_loss
            # (never widen an already-held position's risk); take_profit_targets update
            # freely since they don't carry the same downside-risk concern. No new
            # order-placement code here -- a changed pos.stop_loss/take_profit_targets
            # is picked up by the existing sync_exit_orders/check_protection_gaps cycle
            # on its own next pass, the same mechanism already driving the graduated
            # trailing-stop ratchet.
            stop_tightened_note = ""
            research_cfg = self.config.get("research", {})
            if research_cfg.get("ai_chosen_stop_tp_enabled", False):
                clamped_stop = _clamp_ai_stop_loss(
                    report.stop_loss, pos.entry_price,
                    research_cfg.get("ai_stop_loss_min_pct", 2.0),
                    research_cfg.get("ai_stop_loss_max_pct", 10.0),
                )
                if _stop_loss_tightened(clamped_stop, pos.stop_loss):
                    old_stop = pos.stop_loss
                    pos.stop_loss = clamped_stop
                    stop_tightened_note = f" | Stop tightened ${old_stop:.2f}→${clamped_stop:.2f}"
                if report.take_profit_targets:
                    pos.take_profit_targets = _reconcile_ai_take_profit_targets(
                        pos.take_profit_targets, report.take_profit_targets)
                await self.portfolio._save_position(pos)

            level = "buy" if "BUY" in report.signal.value else "sell" if "SELL" in report.signal.value else "neutral"
            entry = self.add_ai_log(ticker, "MONITOR",
                f"Updated: {report.signal.value} | Conviction {report.conviction_score}/10 | "
                f"P&L {pos.unrealized_pnl_pct:+.1f}%{stop_tightened_note}", level)
            await self.broadcast({"type": "ai_log", "entry": entry})

            badge = {
                "ticker": ticker, "signal": report.signal.value,
                "conviction": report.conviction_score,
                "price": round(report.entry_price, 2),
                "time": self._now_et().strftime("%H:%M"),
            }
            self.ticker_signals[ticker] = badge
            await self.broadcast({"type": "ticker_signal", "badge": badge})

            if self.config["trading"].get("auto_execute", False) and self.broker_connected:
                held = ticker in self.portfolio.positions
                is_sell = "SELL" in report.signal.value
                await self._auto_execute_signal(report, ticker, is_sell, held)

        except Exception as e:
            entry = self.add_ai_log(ticker, "ERROR", f"Monitor re-analysis failed: {e}", "error")
            await self.broadcast({"type": "ai_log", "entry": entry})
        finally:
            self._position_reanalysis_in_flight.discard(ticker)

    async def position_monitor_loop(self):
        """Periodic re-analysis of held positions that are underwater or flat (2026-07-27,
        replaces the old blanket-hourly design that re-ran this on EVERY position
        regardless of P/L). Comfortably profitable positions (see
        _is_position_profitable_enough_to_skip) are intentionally skipped here — their
        downside is already mechanically protected by the ratcheting trailing stop
        (position_update_loop, independent of any Claude call), so a periodic thesis
        re-check on a winner adds real false-positive-sell risk (the conviction-drop
        auto-sell trigger doesn't otherwise care whether a position is up or down) with no
        offsetting benefit. Those get event-triggered checks instead, fired from
        position_update_loop when price actually nears the trailing stop or the next
        target — see _reanalyze_held_position, shared by both paths."""
        while True:
            interval = self.position_monitor_interval * 60
            await asyncio.sleep(interval)
            if self.paused or self.stopped or not self._is_market_open():
                continue
            if not self.portfolio.positions:
                continue

            held_tickers = list(self.portfolio.positions.keys())
            to_check = [
                t for t in held_tickers
                if (pos := self.portfolio.positions.get(t)) is not None
                and not self._is_position_profitable_enough_to_skip(pos)
            ]
            skipped = len(held_tickers) - len(to_check)
            if not to_check:
                continue
            entry = self.add_ai_log("SYSTEM", "MONITOR",
                f"Position monitor: re-analyzing {len(to_check)} underwater/flat position(s)"
                f"{f' ({skipped} profitable position(s) skipped — event-only)' if skipped else ''}",
                "info")
            await self.broadcast({"type": "ai_log", "entry": entry})

            for ticker in to_check:
                if ticker not in self.portfolio.positions:
                    continue
                await self._reanalyze_held_position(ticker, trigger_label="Periodic")
                await asyncio.sleep(self.stock_delay)

            entry = self.add_ai_log("SYSTEM", "MONITOR",
                f"Position monitor complete — {len(to_check)} position(s) updated", "success")
            await self.broadcast({"type": "ai_log", "entry": entry})

            # Renew any DAY exit orders that expired at market close
            if self.order_manager:
                await self.order_manager.sync_exit_orders()

            # Open slot-filling no longer needs an hourly nudge here (2026-07-17) —
            # near_miss_monitor_loop checks every candidate every 60s continuously, so a slot
            # missed by a blocked scan (drawdown halt, restart, etc.) gets picked up on the
            # very next tick rather than waiting for this hourly cycle.

    async def position_deep_dive_loop(self):
        """Periodic Deep Dive (Sonnet, richer valuation/moat/growth/catalysts prompt) on every
        held position (2026-07-20) — display/context only, does NOT feed any automatic sell
        decision. That's a deliberate scope limit, discussed with the user: using deep-dive
        output to actually DRIVE a sell is a separate, higher-stakes design question (which
        specific signal, how it coexists with the existing hourly quick-scan HOLD/SELL
        auto-close logic so the two don't fight or double-trigger) that needs its own careful
        design pass, not a same-day addition. This loop only populates state.deep_dive_reports
        so the richer analysis is visible in the position detail view (see
        showPositionDetail's deepDiveReports-first lookup) — the same "auto deep dive, purely
        informational" precedent already established for On Deck entries earlier today.

        Deliberately a SEPARATE loop from position_monitor_loop (the existing, critical hourly
        quick-scan + stop-loss-adjacent logic) rather than piggybacking on it — isolates any
        risk in this new, lower-priority addition from the loop that actually matters for
        capital safety. Fires every `position_deep_dive_interval_hours` (default 3, ~2x during
        a 6.5h trading day) rather than a fixed schedule, matching the user's own framing ("a
        couple times a day or more")."""
        while True:
            interval_hours = self.config["research"].get("position_deep_dive_interval_hours", 3)
            await asyncio.sleep(max(1, interval_hours) * 3600)
            if self.paused or self.stopped or not self._is_market_open():
                continue
            if not self.config["research"].get("position_deep_dive_enabled", True):
                continue
            held_tickers = list(self.portfolio.positions.keys())
            if not held_tickers:
                continue

            entry = self.add_ai_log("SYSTEM", "DEEP DIVE",
                f"Periodic deep dive: re-analyzing {len(held_tickers)} held position(s)", "info")
            await self.broadcast({"type": "ai_log", "entry": entry})

            for ticker in held_tickers:
                if ticker not in self.portfolio.positions:
                    continue
                try:
                    # model_periodic_deep_dive (2026-07-24) -- split off from the shared
                    # model_deep_dive default (which stays for manual Deep Dive clicks)
                    # specifically because this recurring every-few-hours re-check on
                    # every holding was the actual cost driver the user flagged, not the
                    # occasional manual click.
                    report = await self.research_engine.deep_dive_analysis(
                        ticker, model=self.config["research"].get("model_periodic_deep_dive", "claude-haiku-4-5"))
                    if report is None or getattr(report, "is_fallback", False):
                        continue
                    self.deep_dive_reports[ticker] = _deep_dive_report_dict(report)
                    asyncio.create_task(asyncio.to_thread(_save_dd_cache, self.deep_dive_reports))
                    entry = self.add_ai_log(ticker, "DEEP DIVE",
                        f"Periodic deep dive — fair value ${report.fair_value_estimate:.2f}, "
                        f"margin {report.margin_of_safety_pct:.0f}%", "neutral")
                    await self.broadcast({"type": "ai_log", "entry": entry})
                    await self.broadcast(
                        {"type": "deep_dive_report", "ticker": ticker, "report": self.deep_dive_reports[ticker]})
                except Exception as e:
                    logger.warning("Periodic position deep-dive failed for %s: %s", ticker, e)
                await asyncio.sleep(self.stock_delay)

    async def _report_alpaca_detected_close(self, ticker: str, shares: float, fill_price: float, pnl: float):
        """Surface a close that Alpaca's own standing stop/TP order executed directly —
        as opposed to a close _auto_close_position itself decided to submit. OrderManager
        already made local state (trade_history SQL table, cash, positions) correct by the
        time this fires; this adds every OTHER user-visible record that path has no way to
        produce itself (no reference to DashboardState, by design): the ai_log entry, the
        dashboard broadcast, the push notification, AND — separate from the SQL table —
        the JSONL trade log (data/trade_history/*.jsonl via trade_logger.log_trade) that
        actually backs the dashboard's Trades tab and the Daily Recap. Mirrors
        _auto_close_position's FILLED branch exactly, including that second log call."""
        from src.decision.signal_generator import TradeSignal
        from src.research.engine import Signal as Sig

        result = {
            "ticker": ticker, "status": "filled", "filled_price": fill_price,
            "shares": shares, "pnl": round(pnl, 2),
        }
        await self.broadcast({"type": "trade_executed", "trade": result})
        sell_signal = TradeSignal(
            ticker=ticker, signal=Sig.SELL, conviction=10,
            entry_price=fill_price, stop_loss=0,
            take_profit_targets=[], position_size_pct=0,
            position_size_dollars=shares * fill_price,
            shares=shares, reasoning="Stop/TP filled at broker",
            research_report=None, generated_at=datetime.now(),
            should_execute=True,
        )
        self.trade_logger.log_trade(sell_signal, is_paper=getattr(self.order_manager.broker, "paper", True))
        entry = self.add_ai_log(ticker, "AUTO_TRADE",
            f"Position closed at broker — stop/TP filled — {shares:.4g} shares @ "
            f"${fill_price:.2f} — P&L: ${pnl:+.2f}", "sell")
        await self.broadcast({"type": "ai_log", "entry": entry})
        logger.info("Alpaca-detected close reported for %s — P&L $%.2f", ticker, pnl)
        asyncio.create_task(_notify(
            f"CLOSED {ticker} — stop/TP filled at broker",
            f"{shares:.4g} shares @ ${fill_price:.2f} | P&L ${pnl:+.2f}",
            priority="urgent", tags="warning"))

    async def _auto_close_position(self, ticker: str, pos, reason: str):
        """Close entire position automatically."""
        from src.decision.signal_generator import TradeSignal
        from src.research.engine import Signal as Sig

        if ticker not in self.portfolio.positions:
            return

        sell_signal = TradeSignal(
            ticker=ticker, signal=Sig.SELL, conviction=10,
            entry_price=pos.current_price, stop_loss=0,
            take_profit_targets=[], position_size_pct=0,
            position_size_dollars=pos.market_value,
            shares=pos.shares, reasoning=reason,
            research_report=None, generated_at=datetime.now(),
            should_execute=True,
        )

        try:
            order = await self.order_manager.execute(sell_signal)
            if order and order.status == OrderStatus.FILLED:
                # Order confirmed filled — clear the cooldown so future genuine signals work
                self._auto_close_cooldown.pop(ticker, None)
                # Also clear this ticker's stop-loss/trailing-stop alert-tracking flag
                # (2026-08-28, audit finding) -- left uncleared, a stale "stop_loss
                # already seen" entry could survive into a legitimate later rebuy of
                # the same ticker (this system supports and exercises same-ticker
                # rebuys after the wash-sale cooldown) and silently bypass the
                # one-tick post-reconnect confirmation deferral for a brand-new
                # position's very first breach reading.
                self._risk_condition_active.pop(ticker, None)
                # Log the real fill price, not the pre-trade pos.current_price snapshot
                # sell_signal was built from (2026-08-08, GitHub #53).
                if order.filled_price is not None:
                    sell_signal.entry_price = order.filled_price
                self.trade_logger.log_trade(sell_signal, is_paper=getattr(self.order_manager.broker, "paper", True))
                result = {
                    "ticker": ticker, "status": order.status.value,
                    "filled_price": order.filled_price,
                    "shares": pos.shares, "pnl": round(pos.unrealized_pnl, 2),
                }
                await self.broadcast({"type": "trade_executed", "trade": result})
                entry = self.add_ai_log(ticker, "AUTO_TRADE",
                    f"AUTO SELL {pos.shares} shares — {reason} — "
                    f"P&L: ${pos.unrealized_pnl:+.2f}", "sell")
                await self.broadcast({"type": "ai_log", "entry": entry})
                logger.info("Auto-closed %s — %s — P&L $%.2f", ticker, reason, pos.unrealized_pnl)
                _fp = order.filled_price or pos.current_price
                asyncio.create_task(_notify(
                    f"CLOSED {ticker} — {reason}",
                    f"{pos.shares:.4g} shares @ ${_fp:.2f} | P&L ${pos.unrealized_pnl:+.2f}",
                    priority="urgent", tags="warning"))
            elif order and order.status == OrderStatus.PARTIAL:
                if order.filled_quantity is not None:
                    sell_signal.shares = order.filled_quantity
                if order.filled_price is not None:
                    sell_signal.entry_price = order.filled_price
                self.trade_logger.log_trade(sell_signal, is_paper=getattr(self.order_manager.broker, "paper", True))
                # Broadcast trade_executed too (2026-07-21) -- see the matching comment
                # in _try_rotation_swap for why this is now safe for PARTIAL fills.
                await self.broadcast({"type": "trade_executed", "trade": {
                    "ticker": ticker, "status": order.status.value,
                    "filled_price": order.filled_price, "shares": sell_signal.shares,
                }})
                await self.broadcast({"type": "portfolio", "portfolio": self.get_portfolio_snapshot()})
                entry = self.add_ai_log(ticker, "AUTO_TRADE",
                    f"Auto-close PARTIAL for {ticker} — {reason} — position partially reduced", "warning")
                await self.broadcast({"type": "ai_log", "entry": entry})
            elif order and order.status in (OrderStatus.PENDING, OrderStatus.SUBMITTED):
                # Order submitted but not yet filled — sync_exit_orders restores protection
                # while we wait; update_positions will detect the fill and close locally.
                entry = self.add_ai_log(ticker, "AUTO_TRADE",
                    f"Auto-close order pending fill — {reason} — monitoring for fill", "warning")
                await self.broadcast({"type": "ai_log", "entry": entry})
            elif order:
                entry = self.add_ai_log(ticker, "ERROR",
                    f"Auto-close rejected by broker: {order.status.value} — {reason}", "error")
                await self.broadcast({"type": "ai_log", "entry": entry})
            else:
                # GitHub #176 (2026-12-02): None = the sell wasn't attempted (another order path held this ticker's
                # lock, e.g. sync_exit_orders replacing its stop). The caller set a 5-minute cooldown first;
                # clear it so the next check retries instead of silently waiting -- or holding a session-20 time
                # exit overnight.
                self._auto_close_cooldown.pop(ticker, None)
                entry = self.add_ai_log(ticker, "AUTO_TRADE",
                    f"Auto-close not sent yet — {reason} — another order for {ticker} was in progress; "
                    f"retrying next check", "warning")
                await self.broadcast({"type": "ai_log", "entry": entry})
        except Exception as e:
            entry = self.add_ai_log(ticker, "ERROR", f"Auto-close failed: {e}", "error")
            await self.broadcast({"type": "ai_log", "entry": entry})

    async def handle_trade_command(self, data: dict, websocket: WebSocket):
        import uuid as _uuid
        cmd = data.get("command")

        if cmd == "execute_buy":
            ticker = data.get("ticker", "").upper().strip()
            valid_tickers = await self.watchlist_manager.get_active_tickers()
            if ticker not in valid_tickers:
                await websocket.send_json({"type": "trade_error", "error": f"Invalid ticker: {ticker}"})
                return
            if self._ticker_is_short(ticker):
                await websocket.send_json({"type": "trade_error", "error": f"{ticker} is shorted by the Short "
                                           f"Mirror -- end the short first (its Cover button), then buy"})
                return
            if not self.broker_connected:
                await websocket.send_json({"type": "trade_error", "error": "Broker not connected"})
                return
            report = self.research_engine.reports.get(ticker)
            if not report:
                await websocket.send_json({"type": "trade_error", "error": f"No report for {ticker}"})
                return

            signal = self.signal_generator._evaluate_report(report)
            if not signal:
                await websocket.send_json({"type": "trade_error", "error": f"Signal rejected by risk checks for {ticker}"})
                return

            risk_ok = self.risk_manager.check_all_rules(report, self.portfolio)
            risk_msg = "" if risk_ok else "One or more risk rules failed"
            earnings_soon, earnings_date = await self._earnings_soon(ticker)
            conf_id = str(_uuid.uuid4())
            preview = {
                "confirmation_id": conf_id,
                "ticker": ticker,
                "shares": signal.shares,
                "entry_price": round(signal.entry_price, 2),
                "stop_loss": round(signal.stop_loss, 2),
                "estimated_cost": round(signal.position_size_dollars, 2),
                "position_pct": round(signal.position_size_pct, 1),
                "risk_check_passed": risk_ok,
                "risk_message": risk_msg,
                "earnings_warning": f"Earnings on {earnings_date} — gap risk is high" if earnings_soon else "",
            }
            self.pending_confirmations[conf_id] = {
                "signal": signal,
                "created_at": datetime.now(),
            }
            await websocket.send_json({"type": "trade_preview", "preview": preview})

        elif cmd == "confirm_buy":
            conf_id = data.get("confirmation_id", "")
            # Evict all expired entries while we're here
            now_ts = datetime.now()
            expired = [k for k, v in self.pending_confirmations.items()
                       if (now_ts - v["created_at"]).total_seconds() > 120]
            for k in expired:
                self.pending_confirmations.pop(k, None)

            pending = self.pending_confirmations.pop(conf_id, None)
            if not pending:
                await websocket.send_json({"type": "trade_error", "error": "Confirmation expired or invalid"})
                return
            if self._ticker_is_short(getattr(pending["signal"], "ticker", "")):
                await websocket.send_json({"type": "trade_error", "error": "That stock is shorted by the Short "
                                           "Mirror -- end the short first (its Cover button), then buy"})
                return
            elapsed = (now_ts - pending["created_at"]).total_seconds()
            if elapsed > 60:
                await websocket.send_json({"type": "trade_error", "error": "Confirmation expired (60s)"})
                return

            signal = pending["signal"]
            # Reject a second concurrent confirm for the same ticker outright (GitHub issue
            # #26) rather than letting both reach check_all_rules/execute() independently —
            # two browser tabs confirming the same ticker at once could otherwise both pass
            # the cash-reserve check before either actually deducted cash.
            if signal.ticker in self._confirm_in_progress:
                await websocket.send_json({"type": "trade_error",
                    "error": f"Another confirmation for {signal.ticker} is already in progress"})
                return
            self._confirm_in_progress.add(signal.ticker)
            try:
                # Re-validate: reject if ticker already held or risk rules now fail
                if signal.ticker in self.portfolio.positions:
                    await websocket.send_json({"type": "trade_error",
                        "error": f"{signal.ticker} already in portfolio (auto-buy may have fired)"})
                    return
                if not self.risk_manager.check_all_rules(signal.research_report, self.portfolio):
                    await websocket.send_json({"type": "trade_error",
                        "error": "Risk rules no longer pass (market conditions changed since preview)"})
                    return
                # Net against in-flight buys before committing (2026-09-01,
                # full-codebase review). check_all_rules' own reserve check reads raw
                # portfolio.cash -- RiskManager has no visibility into _reserved_cash or
                # the accepted-but-unsettled buys tracked here -- so a manual confirm
                # landing while a promotion's order was in flight passed the floor on
                # money that was already spoken for, and the promotion couldn't see this
                # buy either. Both paths now read the same _available_cash().
                if self._cash_reserve_insufficient(
                        signal.position_size_dollars, self._available_cash()):
                    await websocket.send_json({"type": "trade_error",
                        "error": "Insufficient cash reserve — another buy is already in "
                                 "flight for the cash this order needs"})
                    return
                try:
                    order = await self.order_manager.execute(signal)
                    if order and order.status not in (OrderStatus.REJECTED, OrderStatus.CANCELLED):
                        if signal.ticker not in self.portfolio.positions:
                            self._register_pending_buy(
                                signal.ticker, signal.position_size_dollars)
                        # Log the real fill price, not the pre-trade recommendation
                        # (2026-08-08, GitHub #53; real quantity/trade_id too as of
                        # 2026-09-01 -- see _log_buy_trade).
                        await self._log_buy_trade(signal, order)
                        entry = self.add_ai_log(signal.ticker, "TRADE",
                            f"BUY {signal.shares} shares @ ${order.filled_price or signal.entry_price:.2f}", "buy")
                        await self.broadcast({"type": "ai_log", "entry": entry})
                        result = {
                            "ticker": signal.ticker,
                            "status": order.status.value,
                            "filled_price": order.filled_price,
                            "shares": signal.shares,
                        }
                        await self.broadcast({"type": "trade_executed", "trade": result})
                        await self.broadcast({"type": "portfolio", "portfolio": self.get_portfolio_snapshot()})
                    else:
                        status = order.status.value if order else "FAILED"
                        await websocket.send_json({"type": "trade_error",
                                                   "error": f"Buy order failed: {status}"})
                except Exception as e:
                    await websocket.send_json({"type": "trade_error", "error": str(e)})
            finally:
                self._confirm_in_progress.discard(signal.ticker)

        elif cmd == "confirm_short":
            # + Trade's SHORT tab (2026-12-08): the owner confirmed a quote from POST /api/manual-short.
            ok, err = await self._manual_short_open(data.get("confirmation_id", ""))
            if ok:
                await self.broadcast({"type": "portfolio", "portfolio": self.get_portfolio_snapshot()})
            else:
                await websocket.send_json({"type": "trade_error", "error": err})

        elif cmd == "cover_short":
            # Manual cover of a Short Mirror short (2026-12-02): shorts never enter
            # portfolio.positions, so execute_sell can't reach them.
            ok, err = await self._manual_short_cover(data.get("ticker", ""))
            if ok:
                await self.broadcast({"type": "portfolio", "portfolio": self.get_portfolio_snapshot()})
            else:
                await websocket.send_json({"type": "trade_error", "error": err})

        elif cmd == "execute_sell":
            ticker = data.get("ticker", "")
            if not self.broker_connected:
                await websocket.send_json({"type": "trade_error", "error": "Broker not connected"})
                return
            pos = self.portfolio.positions.get(ticker)
            if not pos:
                await websocket.send_json({"type": "trade_error", "error": f"No position in {ticker}"})
                return

            from src.decision.signal_generator import TradeSignal
            from src.research.engine import Signal as Sig
            sell_signal = TradeSignal(
                ticker=ticker, signal=Sig.SELL, conviction=10,
                entry_price=pos.current_price, stop_loss=0,
                take_profit_targets=[], position_size_pct=0,
                position_size_dollars=pos.market_value,
                shares=pos.shares, reasoning="Manual sell",
                research_report=None, generated_at=datetime.now(),
                should_execute=True,
            )
            try:
                order = await self.order_manager.execute(sell_signal)
                result = {
                    "ticker": ticker,
                    "status": order.status.value if order else "FAILED",
                    "filled_price": order.filled_price if order else None,
                    "shares": pos.shares,
                    "pnl": round(pos.unrealized_pnl, 2),
                }
                if order and order.status == OrderStatus.FILLED:
                    # Log the real fill price, not the pre-trade pos.current_price snapshot
                    # sell_signal was built from (2026-08-08, GitHub #53).
                    if order.filled_price is not None:
                        sell_signal.entry_price = order.filled_price
                    self.trade_logger.log_trade(sell_signal, is_paper=getattr(self.order_manager.broker, "paper", True))
                    await self.broadcast({"type": "trade_executed", "trade": result})
                    await self.broadcast({"type": "portfolio", "portfolio": self.get_portfolio_snapshot()})
                    entry = self.add_ai_log(ticker, "TRADE",
                        f"SELL {pos.shares} shares @ ${result['filled_price'] or pos.current_price:.2f} "
                        f"P&L: ${pos.unrealized_pnl:+.2f}", "sell")
                    await self.broadcast({"type": "ai_log", "entry": entry})
                elif order and order.status == OrderStatus.PARTIAL:
                    if order.filled_quantity is not None:
                        sell_signal.shares = order.filled_quantity
                    if order.filled_price is not None:
                        sell_signal.entry_price = order.filled_price
                    self.trade_logger.log_trade(sell_signal, is_paper=getattr(self.order_manager.broker, "paper", True))
                    # Broadcast trade_executed too (2026-07-21) -- see the matching comment
                    # in _try_rotation_swap for why this is now safe for PARTIAL fills.
                    await self.broadcast({"type": "trade_executed", "trade": {
                        "ticker": ticker, "status": order.status.value,
                        "filled_price": order.filled_price, "shares": sell_signal.shares,
                    }})
                    await self.broadcast({"type": "portfolio", "portfolio": self.get_portfolio_snapshot()})
                    await websocket.send_json({"type": "trade_error",
                                               "error": "Partial fill — not all shares sold. Position updated."})
                elif order and order.status in (OrderStatus.PENDING, OrderStatus.SUBMITTED):
                    # Not a failure — order is genuinely still in flight (e.g. after-hours,
                    # or momentarily queued during a busy market). update_positions() will
                    # detect the fill and close the position normally once it completes.
                    await websocket.send_json({"type": "trade_error",
                        "error": f"Sell order submitted, waiting for fill (status: {result['status']})"})
                else:
                    await websocket.send_json({"type": "trade_error",
                                               "error": f"Sell failed: {result['status']}"})
            except Exception as e:
                await websocket.send_json({"type": "trade_error", "error": str(e)})

        elif cmd == "cancel_order":
            order_id = data.get("order_id", "")
            success = await self.order_manager.cancel(order_id)
            await websocket.send_json({"type": "order_cancelled", "order_id": order_id, "success": success})

    # ── Market hours helpers ─────────────────────────────────────────────

    def _now_et(self) -> datetime:
        return datetime.now(self.market_tz)

    def _within_reconnect_confirm_window(self) -> bool:
        """True for a short window right after connect_broker() last succeeded
        (2026-08-27, AIT/CCEP incident) -- position_update_loop's stop-loss and
        trailing-stop checks use this to require one extra confirming tick before
        auto-closing a position whose breach was FIRST seen in this window, rather
        than acting on the very first reading.

        Root cause: on a real restart, AIT and CCEP were both market-sold within
        ~12 seconds of connect_broker() completing, reason "Stop loss hit" -- but
        their real fills (confirmed via trade_history) came back at $336.80 (stop
        was $333.00) and $109.83 (stop was $103.42), both comfortably ABOVE the
        supposed stop level. Neither position was actually anywhere near its stop;
        Alpaca's own get_positions() snapshot price (what update_positions() feeds
        into pos.current_price) was momentarily stale/wrong immediately after the
        fresh reconnection, and the unconditional pos.current_price <= pos.stop_loss
        check in position_update_loop acted on it before a corrected quote arrived.

        Deliberately time-boxed, not a permanent gate -- once update_positions() has
        been polling normally for a while, there's no reason to distrust it, and a
        blanket confirm-every-trigger rule would add a needless ~10s delay to every
        stop-loss close for the life of the process. research.stop_loss_reconnect_
        confirm_window_seconds (default 60) bounds it; a stop/trailing-stop reading
        outside this window is trusted immediately, exactly as before this fix."""
        if self._broker_connected_at is None:
            return False
        window_secs = self.config.get("research", {}).get(
            "stop_loss_reconnect_confirm_window_seconds", 60)
        return (self._now_et() - self._broker_connected_at).total_seconds() < window_secs

    def _past_auto_buy_cutoff(self) -> bool:
        """True once today's real ET clock has passed research.auto_buy_cutoff_time
        (2026-08-27, MGY dip-entry-after-cutoff incident) -- shared by
        _attempt_near_miss_promotion's own existing check (extracted here, not
        duplicated) and _compute_ai_dip_entry's new gate below, so the two can't
        drift on what "past cutoff" means. Owner caught this live: a real, paid
        dip-entry price recommendation fired at 3:42 PM ET for a candidate that
        could never actually be bought that day, since the buy-trigger check right
        after it is already correctly blocked past cutoff -- the dip-entry call
        itself just wasn't gated at all, wasting the one real Claude call whose
        entire purpose is enabling that now-impossible buy."""
        cutoff_str = self.config["research"].get("auto_buy_cutoff_time", "14:00")
        # 2026-08-30, GitHub #101 -- a blank or malformed cutoff_str (e.g. a Settings
        # save whose blank-field-skip fix only covers coercions that raise on "" --
        # a bare str coercion never does) used to raise an uncaught ValueError here,
        # propagating out of this function's sole real caller
        # (_attempt_near_miss_promotion, whose own try block has no except, only a
        # finally) and breaking every remaining promotion attempt in whatever loop
        # called it. Fails toward the SAFER interpretation on a parse failure: treat
        # it as past cutoff (blocks new buys) rather than silently disabling the
        # cutoff entirely -- blocking a buy on a config error costs far less than the
        # real late-day buy this gate exists to prevent.
        try:
            ch, cm = cutoff_str.split(":")
            cutoff_time = dtime(int(ch), int(cm))
        except (ValueError, TypeError):
            logger.warning(
                "_past_auto_buy_cutoff: malformed auto_buy_cutoff_time %r — "
                "treating as past cutoff (blocking new buys) until fixed in Settings",
                cutoff_str,
            )
            return True
        return self._now_et().time() >= cutoff_time

    def _drawdown_diagnostic(self) -> str:
        """Total value / peak value / computed drawdown %, for appending to any halt log
        message. Added 2026-07-18 after the MSCI incident (2026-07-16) where a halt fired
        four times with no way to tell after the fact whether it reflected genuine Alpaca
        equity movement or a transient bad total_value read — see CLAUDE.md.

        Appends a recovery hint once the gap is large enough to plausibly be an external
        balance change rather than genuine trading losses (2026-08-08, GitHub #46) —
        peak_value only ever ratchets upward and nothing resets it automatically, so a
        manual deposit/withdrawal/balance reset reads as a catastrophic loss and
        permanently blocks buying with no self-service way to recover short of a raw DB
        edit. This doesn't try to detect the real cause (that's a judgment call for
        whoever reads it) — just points at the safe, explicit fix that exists now
        (POST /api/recalibrate-drawdown-baseline) instead of leaving someone to
        rediscover that a DB edit was ever the only option."""
        peak = self.portfolio.peak_value
        total = self.portfolio.total_value
        pct = (peak - total) / peak * 100 if peak else 0.0
        diag = f"total=${total:,.2f} peak=${peak:,.2f} drawdown={pct:.2f}%"
        if pct >= 50.0:
            diag += (" — if this doesn't reflect real trading losses (e.g. a manual "
                      "balance change), use Settings > Recalibrate Drawdown Baseline")
        return diag

    async def _earnings_soon(self, ticker: str, days: int = 2, fail_closed: bool = False) -> tuple[bool, str]:
        """Return (True, date_str) if earnings fall within `days` calendar days, else (False, '').
        GitHub #179 (2026-12-02): a data error lets a buy through (fail open, the long side's long-standing choice)
        but blocks a short with fail_closed=True -- (True, "unreadable")."""
        def _fetch():
            try:
                import yfinance as yf
                from datetime import date, timedelta
                cal = yf.Ticker(_yahoo_symbol(ticker)).calendar
                if not cal:
                    return False, ""
                dates = cal.get("Earnings Date", []) if isinstance(cal, dict) else []
                if not dates:
                    return False, ""
                today = date.today()
                cutoff = today + timedelta(days=days)
                for d in dates:
                    try:
                        ed = d.date() if hasattr(d, "date") else d
                        if today <= ed <= cutoff:
                            return True, str(ed)
                    except Exception:
                        pass
                return False, ""
            except Exception:
                # fail open for buys -- never block a buy due to data errors; shorts fail closed
                return (True, "unreadable") if fail_closed else (False, "")
        return await asyncio.to_thread(_fetch)

    async def _recent_momentum_ok(self, ticker: str, minutes: int = 10, tolerance: float = 0.997) -> bool:
        """Backward-looking pre-buy gate: is the stock flat-or-up over the last ~10 minutes,
        or still actively declining right now? Uses 1-minute intraday bars that already exist
        (market_data.get_recent_closes) — no waiting, no continuous monitoring needed, unlike
        near_miss_monitor_loop's forward-looking uptick confirmation (which serves the same
        purpose but has to wait for future ticks since near-miss candidates aren't otherwise
        polled). Added 2026-07-16 after VIRT was bought via the normal watchlist scan while
        actively crashing and stopped out ~1% lower within 10 minutes — real evidence the
        falling-knife risk isn't unique to near-miss, it applies to any buy at any moment the
        stock happens to be sliding. tolerance=0.997 allows ~0.3% noise so ordinary bid/ask
        wobble doesn't block a buy that's genuinely flat. Fails open (True) on any data error
        or insufficient history (e.g. first few minutes after open) — this is a risk-reduction
        gate, not a hard requirement, and a data hiccup should never block an otherwise-good buy."""
        try:
            closes = await self.market_data.get_recent_closes(ticker, minutes=minutes)
        except Exception as e:
            logger.debug("%s: momentum check failed, failing open: %s", ticker, e)
            return True
        if len(closes) < 3:
            return True
        return closes[-1] >= closes[0] * tolerance

    def _is_market_open(self) -> bool:
        now = self._now_et()
        if now.weekday() >= 5:
            return False
        if self._is_holiday:
            return False
        return self.market_open <= now.time() < self.market_close

    async def _market_session_now(self) -> dict:
        """The dashboard's market badge (2026-12-10, owner: "both bots say the market is closed. should they say
        really what the market is doing? since the market stays open most of the day now"): ahs.market_session --
        pre-market, open, after-hours, overnight or closed -- from Alpaca's calendar (the short mirror's cached
        _stress_dip_sessions; holidays and half-days included), or the weekday calendar when the broker can't answer.
        ah_watch = the shorts whose stop the bot watches itself right now (outside regular hours, after-hours stop on:
        Alpaca never triggers a resting stop then). Display only: nothing that trades reads it (_is_market_open does)."""
        now = self._now_et()
        today, hhmm = now.date(), now.strftime("%H:%M")
        tomorrow = today + timedelta(days=1)
        try:
            sessions = await self._stress_dip_sessions()
        except Exception:  # noqa: BLE001 - the badge must never break anything
            sessions = []
        if sessions:
            s_today = sdip.session_for(sessions, today.isoformat())
            tomorrow_trades = sdip.session_for(sessions, tomorrow.isoformat()) is not None
        else:
            s_today = ({"open": self.market_open.strftime("%H:%M"), "close": self.market_close.strftime("%H:%M")}
                       if today.weekday() < 5 and not self._is_holiday else None)
            tomorrow_trades = tomorrow.weekday() < 5
        session = ahs.market_session(bool(s_today), s_today["open"] if s_today else None,
                                     s_today["close"] if s_today else None, tomorrow_trades, hhmm)
        watch = 0
        if session in ("pre", "after", "overnight") and self._short_book and self.broker_connected \
                and not self.stopped:
            try:
                watch = len(self._short_book) if self._short_ah_cfg().enabled else 0
            except ValueError:
                watch = 0
        return {"session": session, "label": ahs.SESSION_LABELS[session], "ah_watch": watch}

    async def market_session_loop(self) -> None:
        """Keeps the market badge current (2026-12-10): every 30 s, a market_status broadcast when the session or the
        number of stops the bot watches changes. Replaces auto_scan_loop's open/closed transitions, which only knew
        regular hours."""
        last, last_err = None, ""
        while True:
            try:
                d = await self._market_session_now()
                key = (d["session"], d["ah_watch"])
                if key != last:
                    last = key
                    await self.broadcast({"type": "market_status", "open": self._is_market_open(),
                                          "market_session": d})
                last_err = ""
            except Exception as e:  # noqa: BLE001 - a badge must never stop anything
                if repr(e) != last_err:
                    last_err = repr(e)
                    logger.warning("market badge update failed: %r", e)
            await asyncio.sleep(30)

    def _exit_order_maintenance_window_open(self) -> bool:
        """True during real market hours OR the pre-open window leading up to it
        (2026-07-30, BEN incident) -- exit-order protection-gap detection/remediation
        doesn't need to run during genuinely dead overnight hours, when a missing DAY
        order is completely expected (the previous session's orders already expired,
        not a real gap) and quote feeds can return stale/degenerate data with no
        business driving a real stop-loss decision. Confirmed live: BEN's own
        renewal attempt hit a real Alpaca quote reading ask=$0 and a bid $2.80 below
        the actual last trade, sitting right after the prior session's close --
        Alpaca's own order validation used that bad reading to reject a perfectly
        legitimate stop placement, triggering a real (if ultimately mitigated) false
        "price already breached" cascade with no genuine price move behind it at
        all. Reuses research.pre_open_batch_hours (already the "how far ahead of
        open should real activity start" dial for the scan pipeline) so protection
        is still fully rebuilt with the same lead time before open as everything
        else, just not hours earlier than that for no benefit."""
        return _in_exit_order_maintenance_window(
            self._now_et(), self.pre_open_batch_time, self.market_close, self._is_holiday)

    async def _update_holiday_flag(self):
        today_str = self._now_et().strftime("%Y-%m-%d")
        if self._holiday_check_date == today_str:
            return
        # Only a check that actually ANSWERED the question marks the day as checked
        # (fixed 2026-09-01, full-codebase review). This used to stamp the date
        # unconditionally "to prevent log spam every 60s when broker is offline",
        # which turned any transient failure into a full-day lockout of the previous
        # value: get_calendar legitimately returns empty every Saturday, so
        # _is_holiday=True is the standing weekend state and every Monday depends on
        # this one check succeeding near midnight ET. A broker still reconnecting at
        # that moment left _is_holiday=True for the entire live session, and the day
        # guard above blocked all 60s retries -- no scans, no promotions, and (far
        # worse) _is_market_open() False disables the stop-loss/trailing auto-close
        # branches AND _in_exit_order_maintenance_window, so the previous session's
        # expired DAY stops were never renewed and the protection-gap remediation
        # never ran: positions traded the whole day with no resting stop and no
        # app-side fallback. Spam is instead handled by logging the failure once per
        # day; the retry itself is silent and cheap.
        answered = False
        try:
            broker = self.order_manager.broker
            if hasattr(broker, "api") and broker.api:
                # GitHub #184: through the broker's 429 retry wrapper when it has one.
                cal = (await broker.get_calendar(today_str, today_str) if hasattr(broker, "get_calendar")
                       else await asyncio.to_thread(broker.api.get_calendar, today_str, today_str))
                self._is_holiday = len(cal) == 0
                answered = True
                if self._is_holiday:
                    logger.info("Market holiday (%s) — scanning paused for the day", today_str)
        except Exception as e:
            if self._holiday_check_failed_date != today_str:
                self._holiday_check_failed_date = today_str
                logger.warning(
                    "Could not check Alpaca market calendar: %s — retrying each cycle "
                    "until it answers (holiday flag left at %s)", e, self._is_holiday)
        if answered:
            self._holiday_check_date = today_str
        elif self._holiday_check_failed_date != today_str:
            self._holiday_check_failed_date = today_str
            logger.warning(
                "Market calendar check skipped (broker not connected) — retrying each "
                "cycle until it answers (holiday flag left at %s)", self._is_holiday)

    def _scan_times_today(self) -> list[dtime]:
        """Build the scheduled scan times across market hours."""
        if self.explicit_scan_times:
            return sorted(self.explicit_scan_times)
        open_mins = self.market_open.hour * 60 + self.market_open.minute
        # Cap last scan at 15:30 so it always falls inside market hours
        # (_is_market_open uses strict '< 16:00', so a 16:00 scan is silently skipped)
        last_mins = self.market_close.hour * 60 + self.market_close.minute - 30
        total = last_mins - open_mins
        count = max(self.scans_per_day, 2)
        times = []
        for i in range(count):
            offset = open_mins + (total * i) // (count - 1)
            times.append(dtime(offset // 60, offset % 60))
        return times

    def _seconds_until_next_scan(self) -> tuple[float, str]:
        """Return (seconds_to_wait, formatted_time) for the next scan."""
        now = self._now_et()
        today_times = self._scan_times_today()

        if now.weekday() < 5:
            for t in today_times:
                scan_dt = now.replace(hour=t.hour, minute=t.minute, second=0, microsecond=0)
                if scan_dt > now:
                    delta = (scan_dt - now).total_seconds()
                    return delta, scan_dt.strftime("%H:%M ET")

        days_ahead = 1
        while True:
            next_day = now + timedelta(days=days_ahead)
            if next_day.weekday() < 5:
                break
            days_ahead += 1

        next_open = now.replace(
            hour=self.market_open.hour, minute=self.market_open.minute,
            second=0, microsecond=0
        ) + timedelta(days=days_ahead)
        delta = (next_open - now).total_seconds()
        return delta, next_open.strftime("%a %H:%M ET")

    # ── Auto-scan loop (runs during market hours) ─────────────────────

    async def auto_scan_loop(self):
        scan_times = self._scan_times_today()
        scan_labels = [t.strftime("%H:%M") for t in scan_times]
        logger.info("Auto-scan loop started — %d scans/day at %s ET",
                    self.scans_per_day, ", ".join(scan_labels))

        _market_was_open = False

        while True:
            await self._update_holiday_flag()

            if self.paused or self.stopped:
                await asyncio.sleep(5)
                continue

            if not self._is_market_open():
                now_et = self._now_et()
                today_str = now_et.strftime("%Y-%m-%d")
                # Fire the pre-open batch once per day when we reach the trigger time (default 7:30 AM ET)
                # Also refuses to launch on top of any already-running universe scan
                # (2026-08-31, full-codebase review) -- symmetric with the mid-day
                # firing check below; the date is deliberately NOT stamped on a skip,
                # so a later tick retries once the other scan finishes.
                if (self._pre_open_batch_date != today_str
                        and self._on_deck_pipeline_enabled()
                        and not self._is_holiday
                        and now_et.weekday() < 5
                        and now_et.time() >= self.pre_open_batch_time
                        and self._scan_conflict() is None):
                    asyncio.create_task(self._run_pre_open_batch())
                    self._pre_open_batch_date = today_str
                # Fire the daily recap once per weekday shortly after market close
                if (self._daily_report_date != today_str
                        and not self._is_holiday
                        and now_et.weekday() < 5
                        and now_et.time() >= self.daily_report_time):
                    asyncio.create_task(self._generate_daily_report())
                    self._daily_report_date = today_str
                # Same trigger point, same once-per-day guard (2026-07-21) -- portfolio-
                # vs-market performance snapshot for the new Day/Total/YTD chart popups.
                if (self._performance_snapshot_date != today_str
                        and not self._is_holiday
                        and now_et.weekday() < 5
                        and now_et.time() >= self.daily_report_time):
                    asyncio.create_task(self._capture_daily_performance_snapshot())
                    asyncio.create_task(self._capture_benchmark_snapshot())
                    self._performance_snapshot_date = today_str
                # The dashboard's market badge is market_session_loop's since 2026-12-10 (the real
                # session: pre-market, after-hours, overnight, not just open/closed).
                _market_was_open = False
                wait_secs, next_label = self._seconds_until_next_scan()
                self.next_cycle_at = next_label
                await self.broadcast({
                    "type": "market_closed",
                    "next_scan": next_label,
                })
                logger.info("Market closed — next scan at %s (%.0f min)",
                            next_label, wait_secs / 60)
                await asyncio.sleep(min(wait_secs, 60))
                continue

            # Market just opened — renew DAY exit orders that expired at prior close
            if not _market_was_open:
                _market_was_open = True
                if self.order_manager:
                    asyncio.create_task(self.order_manager.sync_exit_orders())

            # Mid-day re-scan firing check (2026-07-31) -- independent of scan_times'
            # own 30s-window trigger below (midday_scan_times isn't tied to
            # _seconds_until_next_scan), so checked directly here on every loop pass
            # instead. Per-slot tracking (not a single date flag, since there are 2+
            # configured times/day) mirrors _pre_open_batch_date's restart-catch-up
            # behavior: a slot whose time already passed while the process was down
            # still fires once noticed, since the guard is "already fired TODAY", not
            # "currently at this exact minute". _midday_rescan_in_progress and firing at
            # most one slot per tick (2026-07-31 incident fix) prevent 2+ catch-up slots
            # from firing concurrently on the same restart -- confirmed live to have
            # caused real duplicate Claude spend before this fix. A slot that's skipped
            # this tick because another scan is still running is simply picked up on a
            # later tick, since it isn't marked fired until it actually starts.
            # The "is another universe scan already running" test is _scan_conflict()
            # (2026-09-01) -- one place, so a future fourth scan path can't be forgotten
            # at one of the four sites that used to spell this out inline. It covers the
            # manual Full Scan overlap (2026-08-03, confirmed live twice in one day --
            # both hit the same universe/Claude API and exhausted NewsAPI's free tier)
            # and the scheduled pre-open batch (2026-08-31). A slot skipped for this
            # reason is simply picked up on a later tick, since it isn't marked fired
            # until it actually starts.
            if (self.config.get("research", {}).get("midday_scan_enabled", True)
                    and self._on_deck_pipeline_enabled()
                    and self._scan_conflict() is None):
                _now_et_midday = self._now_et()
                _today_str_midday = _now_et_midday.strftime("%Y-%m-%d")
                for _slot in self.midday_scan_times:
                    _slot_str = _slot.strftime("%H:%M")
                    if (self._midday_scan_fired.get(_slot_str) != _today_str_midday
                            and not self._is_holiday
                            and _now_et_midday.weekday() < 5
                            and _now_et_midday.time() >= _slot):
                        self._midday_scan_fired[_slot_str] = _today_str_midday
                        self._midday_rescan_in_progress = True
                        asyncio.create_task(self._run_midday_rescan(_slot_str))
                        asyncio.create_task(asyncio.to_thread(
                            _save_midday_scan_fired, dict(self._midday_scan_fired)))
                        break

            wait_secs, next_label = self._seconds_until_next_scan()
            if wait_secs > 30:
                self.next_cycle_at = next_label
                await self.broadcast({
                    "type": "waiting",
                    "next_scan": next_label,
                    "seconds": int(wait_secs),
                })
                await asyncio.sleep(min(wait_secs, 30))
                continue

            self.cycle_count += 1
            now_et = self._now_et()
            # Buying now happens exclusively through near_miss_monitor_loop's continuous
            # On Deck monitoring (see CLAUDE.md "Watchlist Replaced Entirely" 2026-07-17) —
            # this scheduled slot no longer does any scanning or buying of its own. Kept as
            # a lightweight heartbeat (cycle broadcasts, portfolio refresh) since the
            # dashboard's "next scan" / cycle-count UI still reads off it, and this loop
            # also owns the pre-open-scan and daily-report triggers above.
            logger.info("Scan cycle #%d at %s ET", self.cycle_count, now_et.strftime("%H:%M"))
            await self.broadcast({"type": "cycle_start", "cycle": self.cycle_count, "total": 0})

            # Repurpose the LAST scheduled scan of the day (2026-07-19) — with 2 scans/day
            # this is the 12:30 slot — to re-analyze every On Deck candidate a second time.
            # The FIRST slot (9:45) is deliberately skipped: it fires too soon after
            # pre-open (~90 min) to have earned a re-check yet. Without this, fair_value_
            # estimate (which drives every R/R gate decision) sits unrefreshed for the
            # entire trading day after pre-open, up to 8-9 hours stale by market close.
            scan_times_today = self._scan_times_today()
            if scan_times_today:
                closest = min(scan_times_today, key=lambda t:
                    abs((now_et.hour * 60 + now_et.minute) - (t.hour * 60 + t.minute)))
                if closest == scan_times_today[-1] and self._on_deck_pipeline_enabled():
                    asyncio.create_task(self._run_midday_reanalysis())

            await self.broadcast({"type": "portfolio", "portfolio": self.get_portfolio_snapshot()})

            # Sleep 60s after each scan so the loop skips past the 30s trigger window
            # and doesn't re-fire the same scan time repeatedly (price-check scans
            # complete in <1s, so without this the loop fires ~30-60 times per scan slot).
            await asyncio.sleep(60)

            wait_secs, next_label = self._seconds_until_next_scan()
            self.next_cycle_at = next_label
            await self.broadcast({
                "type": "cycle_end",
                "cycle": self.cycle_count,
                "next_at": next_label,
            })

            logger.info("Cycle #%d complete. Next scan at %s", self.cycle_count, next_label)

    async def _bootstrap_watchlist(self):
        """First-run: scan universe once to populate an empty watchlist.
        Runs immediately at startup regardless of market hours so new installs
        have a populated watchlist before the first scheduled scan fires."""
        slots = self.watchlist_manager.slots_available()
        if slots == 0:
            return

        entry = self.add_ai_log("SYSTEM", "SETUP",
            f"First-run setup detected — scanning universe to populate {slots} watchlist slots. "
            "Stocks will appear as they are found. This runs once and takes 15–30 min.", "neutral")
        await self.broadcast({"type": "ai_log", "entry": entry})
        logger.info("Bootstrap: starting first-run watchlist population (%d slots)", slots)

        held_tickers = set(self.portfolio.positions.keys())
        min_conviction = self.config.get("research", {}).get("min_conviction_score", 7)
        # Use a faster delay for bootstrap (runs alone, not competing with scan loop)
        bootstrap_delay = 5 if self.has_claude else 1
        filled = 0

        for ticker in STOCK_UNIVERSE:
            if self.watchlist_manager.slots_available() == 0:
                break
            if ticker in held_tickers or ticker in self.watchlist_manager.get_active_tickers():
                continue
            try:
                passes, _, _, _ = await asyncio.to_thread(quick_screen, ticker)
                if not passes:
                    await asyncio.sleep(0.5)
                    continue
            except Exception:
                await asyncio.sleep(0.5)
                continue
            try:
                report = await self.research_engine.analyze_stock(ticker)
            except Exception as e:
                logger.debug("Bootstrap: analysis error for %s: %s", ticker, e)
                await asyncio.sleep(bootstrap_delay)
                continue
            if getattr(report, "is_fallback", False):
                await asyncio.sleep(bootstrap_delay)
                continue
            if report.signal.value in ("BUY", "STRONG BUY") and report.conviction_score >= min_conviction:
                self.watchlist_manager.add(ticker, report.company_name, "")
                filled += 1
                size_now = self.watchlist_manager.size()
                entry = self.add_ai_log(ticker, "SETUP",
                    f"Added — {report.signal.value} | Conviction {report.conviction_score}/10 "
                    f"| Watchlist: {size_now}/{self.watchlist_manager.target_size}", "buy")
                await self.broadcast({"type": "ai_log", "entry": entry})
                await self.broadcast({"type": "stocks_update",
                                      "stocks": self.watchlist_manager.get_active(),
                                      "watchlist_size": self.watchlist_manager.size(),
                                      "watchlist_target": self.watchlist_manager.target_size})
            await asyncio.sleep(bootstrap_delay)

        final_size = self.watchlist_manager.size()
        level = "success" if final_size >= self.watchlist_manager.target_size // 2 else "warning"
        entry = self.add_ai_log("SYSTEM", "SETUP",
            f"First-run setup complete — {filled} stocks added "
            f"({final_size}/{self.watchlist_manager.target_size} watchlist slots filled). "
            "Scheduled scans will maintain and improve the watchlist going forward.", level)
        await self.broadcast({"type": "ai_log", "entry": entry})
        logger.info("Bootstrap complete: %d stocks added to watchlist", filled)

    async def _replace_one_watchlist_slot(self):
        """Find one BUY/STRONG BUY from the universe to fill a freed watchlist slot.

        Its only caller was _auto_buy_after_deep_dive, deleted 2026-08-09 (GitHub #72,
        the dead deep-dive-confirmation auto-buy subsystem) -- this is now itself dead
        (zero callers). Left in place undeleted, same precedent as this project's other
        already-documented dead Watchlist-era functions (_bootstrap_watchlist,
        run_replacement_scan, _evict_underperformers, _buy_from_watchlist_by_price --
        see CLAUDE.md's On Deck Buy Pipeline section), pending an explicit owner
        decision on whether to remove it too.
        """
        min_conviction = self.config.get("research", {}).get("min_conviction_score", 7)
        held_tickers = set(self.portfolio.positions.keys())

        # Batch candidates first (best R/R), then universe
        batch_cands = self.watchlist_manager.get_candidates(limit=10, exclude=held_tickers)
        batch_tickers = [c["ticker"] for c in batch_cands]
        batch_set = set(batch_tickers)
        universe_tickers = [t for t in self.watchlist_manager.available_from_universe(STOCK_UNIVERSE)
                            if t not in held_tickers and t not in batch_set]
        available = batch_tickers + universe_tickers

        for ticker in available:
            is_batch = ticker in batch_set
            if not is_batch:
                passes, reason, _, _ = await asyncio.to_thread(quick_screen, ticker)
                if not passes:
                    logger.debug("Quick screen rejected %s: %s", ticker, reason)
                    if ticker in STOCK_UNIVERSE:
                        self.watchlist_manager.set_scan_cursor(
                            (STOCK_UNIVERSE.index(ticker) + 1) % len(STOCK_UNIVERSE))
                    await asyncio.sleep(0.5)
                    continue
            try:
                report = await self.research_engine.analyze_stock(ticker)
            except Exception:
                if is_batch:
                    self.watchlist_manager.remove_candidate(ticker)
                await asyncio.sleep(self.stock_delay)
                continue
            if is_batch:
                self.watchlist_manager.remove_candidate(ticker)
            elif ticker in STOCK_UNIVERSE:
                self.watchlist_manager.set_scan_cursor(
                    (STOCK_UNIVERSE.index(ticker) + 1) % len(STOCK_UNIVERSE))
            if getattr(report, "is_fallback", False):
                entry = self.add_ai_log(ticker, "WATCHLIST",
                    f"⚠ AI unavailable for {ticker} — skipping watchlist add", "error")
                await self.broadcast({"type": "ai_log", "entry": entry})
                await asyncio.sleep(self.stock_delay)
                continue
            if report.signal.value in ("BUY", "STRONG BUY") and report.conviction_score >= min_conviction:
                self.watchlist_manager.add(ticker, report.company_name, "")
                entry = self.add_ai_log(ticker, "WATCHLIST",
                    f"Added to watchlist (replaced bought position) — "
                    f"{report.signal.value} conviction {report.conviction_score}/10", "buy")
                await self.broadcast({"type": "ai_log", "entry": entry})
                await self.broadcast({"type": "stocks_update",
                                      "stocks": self.watchlist_manager.get_active(),
                                      "watchlist_size": self.watchlist_manager.size(),
                                      "watchlist_target": self.watchlist_manager.target_size})
                logger.info("Watchlist slot filled by %s after buy", ticker)
                return
            await asyncio.sleep(self.stock_delay)
        logger.warning("Could not find a replacement watchlist candidate from universe")

    async def run_replacement_scan(self):
        """Evict underperformers and any held positions, scan universe until all slots filled."""
        if self._replacement_scan_running:
            logger.info("Replacement scan already running — skipping duplicate trigger")
            return
        self._replacement_scan_running = True
        try:
            await self._run_replacement_scan_body()
        finally:
            self._replacement_scan_running = False

    async def _run_replacement_scan_body(self):
        underperformers = self.watchlist_manager.get_underperformers()

        # Also remove any watchlist stocks that are now held — they're monitored hourly
        held_in_watchlist = [t for t in self.watchlist_manager.get_active_tickers()
                             if t in self.portfolio.positions]
        for ticker in held_in_watchlist:
            self.watchlist_manager.remove(ticker)

        if not underperformers and not held_in_watchlist and self.watchlist_manager.slots_available() == 0:
            logger.info("End-of-day replacement scan: watchlist is full and clean — no changes needed")
            return

        for ticker in underperformers:
            self.watchlist_manager.remove(ticker)

        slots = self.watchlist_manager.slots_available()
        logger.info("Weekly replacement scan: evicted %s — scanning universe for %d replacement(s)",
                    ", ".join(underperformers), slots)
        entry = self.add_ai_log("SYSTEM", "WATCHLIST",
            f"Evicted {len(underperformers)} underperformer(s): {', '.join(underperformers)}. "
            f"Scanning for {slots} replacement(s).", "warning")
        await self.broadcast({"type": "ai_log", "entry": entry})

        filled = 0
        screened_out = 0
        analyzed = 0
        held_tickers = set(self.portfolio.positions.keys())
        min_conviction = self.config.get("research", {}).get("min_conviction_score", 7)

        # ── Build scan order: batch candidates first (skip quick screen), then universe ──
        batch_cands = self.watchlist_manager.get_candidates(limit=slots * 3, exclude=held_tickers)
        batch_tickers = [c["ticker"] for c in batch_cands]
        batch_set = set(batch_tickers)
        if batch_tickers:
            entry = self.add_ai_log("SYSTEM", "WATCHLIST",
                f"{len(batch_tickers)} pre-open scan candidates queued first — skipping quick screen", "neutral")
            await self.broadcast({"type": "ai_log", "entry": entry})

        universe_tickers = [t for t in self.watchlist_manager.available_from_universe(STOCK_UNIVERSE)
                            if t not in held_tickers and t not in batch_set]
        available = batch_tickers + universe_tickers
        last_scanned = None

        total_available = len(available)
        scanned_count = 0
        for ticker in available:
            # Live check so the loop stops immediately if target_size was lowered mid-scan
            # or if concurrent additions (held-slot release) brought the watchlist to target.
            if self.watchlist_manager.slots_available() <= 0:
                break
            # Stop if market closes mid-scan — cursor is saved, resumes next open
            if not self._is_market_open():
                logger.info("Market closed mid-replacement scan — pausing at %s, cursor saved", ticker)
                entry = self.add_ai_log("SYSTEM", "WATCHLIST",
                    f"Market closed — replacement scan paused at {ticker}. "
                    f"Resumes next market open ({filled} added this session).", "warning")
                await self.broadcast({"type": "ai_log", "entry": entry})
                break
            last_scanned = ticker
            scanned_count += 1
            is_batch = ticker in batch_set

            # Update the middle panel scan strip so universe scan is visible there too
            self.current_ticker = ticker
            await self.broadcast({"type": "scan_progress", "status": {
                "current_ticker": ticker,
                "index": scanned_count,
                "total": total_available,
                "cycle": self.cycle_count,
                "label": f"{'Pre-screened' if is_batch else 'Universe'} scan — {self.watchlist_manager.slots_available()} slot(s) | {analyzed} analyzed, {screened_out} skipped",
            }})

            if is_batch:
                # Already quick-screened nightly — go straight to full Claude analysis
                entry = self.add_ai_log(ticker, "UNIVERSE SCAN",
                    "Batch pre-screened — running full analysis", "neutral")
                await self.broadcast({"type": "ai_log", "entry": entry})
            else:
                # Quick screen first — 2s vs 25s; skip Claude analysis for obvious non-candidates
                passes, reason = await asyncio.to_thread(quick_screen, ticker)
                if not passes:
                    screened_out += 1
                    logger.debug("Quick screen rejected %s: %s", ticker, reason)
                    entry = self.add_ai_log(ticker, "UNIVERSE SCAN",
                        f"Screened out — {reason}", "neutral")
                    await self.broadcast({"type": "ai_log", "entry": entry})
                    if ticker in STOCK_UNIVERSE:
                        self.watchlist_manager.set_scan_cursor(
                            (STOCK_UNIVERSE.index(ticker) + 1) % len(STOCK_UNIVERSE))
                    await asyncio.sleep(0.5)
                    continue
            analyzed += 1

            try:
                report = await self.research_engine.analyze_stock(ticker)
            except Exception as e:
                logger.warning("Replacement scan error on %s: %s", ticker, e)
                if is_batch:
                    self.watchlist_manager.remove_candidate(ticker)
                await asyncio.sleep(self.stock_delay)
                continue

            if is_batch:
                self.watchlist_manager.remove_candidate(ticker)

            if getattr(report, "is_fallback", False):
                entry = self.add_ai_log(ticker, "UNIVERSE SCAN",
                    f"⚠ AI unavailable for {ticker} — result discarded", "error")
                await self.broadcast({"type": "ai_log", "entry": entry})
                await asyncio.sleep(self.stock_delay)
                continue

            level = "buy" if report.signal.value in ("BUY", "STRONG BUY") else "neutral"
            entry = self.add_ai_log(ticker, "UNIVERSE SCAN",
                f"{report.signal.value} | Conviction {report.conviction_score}/10", level)
            await self.broadcast({"type": "ai_log", "entry": entry})

            if report.signal.value in ("BUY", "STRONG BUY") and report.conviction_score >= min_conviction:
                self.watchlist_manager.add(ticker, report.company_name, "")
                filled += 1
                entry = self.add_ai_log(ticker, "WATCHLIST",
                    f"Added to watchlist — {report.signal.value} conviction {report.conviction_score}/10",
                    "buy")
                await self.broadcast({"type": "ai_log", "entry": entry})
                await self.broadcast({"type": "stocks_update",
                                      "stocks": self.watchlist_manager.get_active(),
                                      "watchlist_size": self.watchlist_manager.size(),
                                      "watchlist_target": self.watchlist_manager.target_size})
                logger.info("Replacement: added %s (%s, conviction %d)",
                            ticker, report.signal.value, report.conviction_score)

            await asyncio.sleep(self.stock_delay)

        if last_scanned and last_scanned in STOCK_UNIVERSE:
            next_cursor = (STOCK_UNIVERSE.index(last_scanned) + 1) % len(STOCK_UNIVERSE)
            self.watchlist_manager.set_scan_cursor(next_cursor)

        # Clear the scan strip
        self.current_ticker = ""
        await self.broadcast({"type": "scan_progress", "status": {
            "current_ticker": "",
            "index": scanned_count,
            "total": total_available,
            "cycle": self.cycle_count,
            "label": "Universe scan complete",
        }})

        logger.info("Replacement scan complete: %d/%d slots filled. Watchlist now %d stocks.",
                    filled, slots, self.watchlist_manager.size())
        entry = self.add_ai_log("SYSTEM", "WATCHLIST",
            f"Universe scan complete — {filled}/{slots} slots filled. "
            f"Watchlist: {self.watchlist_manager.size()} stocks.", "success")
        await self.broadcast({"type": "ai_log", "entry": entry})

    async def _rebuy_legacy_positions(self):
        """Sell round-share (legacy) positions and immediately rebuy notionally to get T1/T2/T3.

        Run-state and market-hours gated (added 2026-09-01, full-codebase review). This
        is a real order-placement path -- it market-sells at line ~4740 and buys via
        order_manager.execute below -- but its only risk gate was the drawdown check,
        so it ran to completion while the system was Paused or Stopped (contradicting
        Stopped's documented "everything halted") and could be fired outside market
        hours, where its 6s post-sell sleep assumes a fill that hasn't happened: the
        cash re-sync then reads pre-sell cash, the local position is already popped
        while the shares still exist at the broker, and the notional rebuy is submitted
        with the sell still queued -- an interleaved sell+buy pair racing at the open.
        Reachable only by an authenticated POST (no UI control), which is why this is a
        gate rather than a redesign; per-ticker risk rules are checked in the loop."""
        from src.decision.signal_generator import TradeSignal
        from src.research.engine import Signal as Sig
        from src.execution.broker import Order, OrderSide, OrderType

        if self.paused or self.stopped:
            entry = self.add_ai_log("SYSTEM", "REBUY",
                "Legacy rebuy refused — system is paused/stopped", "warning")
            await self.broadcast({"type": "ai_log", "entry": entry})
            return
        if not self._is_market_open():
            entry = self.add_ai_log("SYSTEM", "REBUY",
                "Legacy rebuy refused — market is closed (a queued sell+buy pair would "
                "race each other at the open)", "warning")
            await self.broadcast({"type": "ai_log", "entry": entry})
            return

        # Routed through the shared AlpacaBroker instance (fixed 2026-08-24, GitHub #83)
        # -- this used to construct its own raw tradeapi.REST client and call every
        # Alpaca method via bare asyncio.to_thread, none of which went through
        # AlpacaBroker._call_with_rate_limit_retry -- the wrapper every other Alpaca
        # call in the codebase uses to retry a 429 with exponential backoff instead of
        # raising immediately mid-migration (this function sells then immediately
        # rebuys several legacy positions in one pass -- a real burst of API calls).
        broker = self.order_manager.broker

        # Legacy = round share count (bought by qty, not notional)
        all_positions = await broker.get_positions()
        legacy = [
            (p["ticker"], p["shares"], p["market_value"])
            for p in all_positions
            # p["shares"] >= 0: a short mirror position (negative, whole shares) is not legacy.
            if p["shares"] >= 0 and p["shares"] == int(p["shares"])
        ]

        if not legacy:
            entry = self.add_ai_log("SYSTEM", "REBUY", "No legacy positions found", "neutral")
            await self.broadcast({"type": "ai_log", "entry": entry})
            return

        entry = self.add_ai_log("SYSTEM", "REBUY",
            f"Found {len(legacy)} legacy position(s): {', '.join(t for t,_,_ in legacy)} — selling and rebuying notionally",
            "neutral")
        await self.broadcast({"type": "ai_log", "entry": entry})

        skipped = []
        for ticker, qty, mkt_value in legacy:
            if self._ticker_is_short(ticker):
                skipped.append(ticker)
                continue
            # Only rebuy if signal is BUY or STRONG BUY
            sig_info = self.ticker_signals.get(ticker, {})
            sig_str = sig_info.get("signal", "").upper()
            # Fall back to research report if no cached signal
            if not sig_str:
                rpt = self.research_engine.reports.get(ticker)
                sig_str = rpt.signal.value.upper() if rpt else ""
            if sig_str not in ("BUY", "STRONG BUY"):
                entry = self.add_ai_log(ticker, "REBUY",
                    f"Skipping — signal is {sig_str or 'unknown'}, not a buy", "neutral")
                await self.broadcast({"type": "ai_log", "entry": entry})
                skipped.append(ticker)
                continue

            # Cancel existing orders for this ticker
            try:
                open_orders = await broker.get_open_orders()
                for o in open_orders:
                    if o["ticker"] == ticker:
                        await broker.cancel_order(o["order_id"])
                        await asyncio.sleep(0.5)
            except Exception as e:
                logger.warning("Cancel orders failed for %s: %s", ticker, e)

            # Sell all shares at market
            try:
                await broker.submit_order(Order(
                    ticker=ticker, side=OrderSide.SELL, order_type=OrderType.MARKET,
                    quantity=int(qty),
                ))
                entry = self.add_ai_log(ticker, "REBUY",
                    f"Sold {int(qty)} share(s) at market — waiting for fill", "sell")
                await self.broadcast({"type": "ai_log", "entry": entry})
            except Exception as e:
                entry = self.add_ai_log(ticker, "REBUY", f"Sell failed: {e}", "error")
                await self.broadcast({"type": "ai_log", "entry": entry})
                continue

            # Remove old position BEFORE sleeping so position_update_loop cannot concurrently
            # detect the Alpaca close and call close_position_async (double-cash-credit / phantom trade).
            self.portfolio.positions.pop(ticker, None)
            await self.portfolio._remove_position_db(ticker)
            self.order_manager._stop_order_ids.pop(ticker, None)
            self.order_manager._tp_orders.pop(ticker, None)
            self.order_manager._queued_tps.pop(ticker, None)
            self.order_manager._pending_stops.pop(ticker, None)

            # Wait for fill (paper trading fills near-instantly)
            await asyncio.sleep(6)

            # Re-sync cash from Alpaca so the rebuy check uses the actual post-sell balance
            try:
                account = await broker.get_account()
                self.portfolio.cash = account.cash
                await self.portfolio._save_state()
            except Exception as _e:
                logger.warning("Cash re-sync after rebuy sell of %s failed: %s", ticker, _e)

            # Get current price for stop/TP levels
            try:
                quote_price = await broker.get_quote(ticker)
                if quote_price is None:
                    raise ValueError("no quote available")
                current_price = quote_price
            except Exception:
                current_price = mkt_value / qty

            # Use existing research report levels if available, else calculate
            report = self.research_engine.reports.get(ticker)
            if report and report.stop_loss > 0 and len(report.take_profit_targets) >= 3:
                stop_loss = report.stop_loss
                take_profits = list(report.take_profit_targets)
            else:
                # Fallbacks match config/settings.yaml (aligned 2026-09-01,
                # full-codebase review) -- these read 7.0/5.0/10.0/17.0 while the yaml
                # says 5.0/5.0/7.0/9.0 and a sibling reader used 5.0/7.0, so three call
                # sites disagreed on the same four keys. Only reachable on a config
                # missing the take_profit block, but a 40%-wider stop and a nearly-2x
                # further T3 on one path is not a defensible way to find that out.
                tp_cfg = self.config.get("take_profit", {})
                sl  = tp_cfg.get("stop_loss_pct", 5.0) / 100
                t1p = tp_cfg.get("t1_pct", 5.0) / 100
                t2p = tp_cfg.get("t2_pct", 7.0) / 100
                t3p = tp_cfg.get("t3_pct", 9.0) / 100
                stop_loss = round(current_price * (1 - sl), 2)
                take_profits = [
                    round(current_price * (1 + t1p), 2),
                    round(current_price * (1 + t2p), 2),
                    round(current_price * (1 + t3p), 2),
                ]

            # Wash-sale block (added 2026-09-01, full-codebase review) -- CLAUDE.md
            # makes this an unconditional rule ("no buy within wash_sale_cooldown_days
            # of a losing sale"), and this path reached order_manager.execute without
            # it. The sell this function performs moments earlier can itself be the
            # triggering loss, so the shared helper is checked per ticker here.
            if self._wash_sale_blocked(ticker):
                entry = self.add_ai_log(ticker, "REBUY",
                    "Skipping rebuy — within the wash-sale cooldown of a losing sale",
                    "warning")
                await self.broadcast({"type": "ai_log", "entry": entry})
                skipped.append(ticker)
                continue

            # Rebuy notionally for the same dollar amount
            # Respect drawdown halt — don't rebuy into a halted portfolio
            drawdown_status = self.risk_manager.check_drawdown(self.portfolio)
            if drawdown_status in ("halt", "exit_review", "defensive"):
                entry = self.add_ai_log(ticker, "REBUY",
                    f"Skipping rebuy — portfolio in {drawdown_status} state ({self._drawdown_diagnostic()})", "warning")
                await self.broadcast({"type": "ai_log", "entry": entry})
                skipped.append(ticker)
                continue

            signal = TradeSignal(
                ticker=ticker, signal=Sig.BUY, conviction=8,
                entry_price=current_price, stop_loss=stop_loss,
                take_profit_targets=take_profits,
                position_size_pct=7.0, position_size_dollars=round(mkt_value, 2),
                shares=0,
                reasoning="Rebuy notionally to establish T1/T2/T3 take-profit orders",
                research_report=report, generated_at=datetime.now(), should_execute=True,
            )
            try:
                order = await self.order_manager.execute(signal)
                entry = self.add_ai_log(ticker, "REBUY",
                    f"Rebuying ${mkt_value:.0f} notionally — "
                    f"stop ${stop_loss:.2f} | T1 ${take_profits[0]:.2f} | "
                    f"T2 ${take_profits[1]:.2f} | T3 ${take_profits[2]:.2f}", "buy")
                await self.broadcast({"type": "ai_log", "entry": entry})
            except Exception as e:
                entry = self.add_ai_log(ticker, "REBUY", f"Rebuy failed: {e}", "error")
                await self.broadcast({"type": "ai_log", "entry": entry})

            await self.broadcast({"type": "portfolio", "portfolio": self.get_portfolio_snapshot()})
            await asyncio.sleep(4)

        rebuyed = len(legacy) - len(skipped)
        entry = self.add_ai_log("SYSTEM", "REBUY",
            f"Done — {rebuyed} rebuyed, {len(skipped)} skipped ({', '.join(skipped) or 'none'}). "
            "Placing exit orders now...", "success")
        await self.broadcast({"type": "ai_log", "entry": entry})

        # Re-sync everything from Alpaca — fixes cash that got corrupted by sell/rebuy accounting
        await asyncio.sleep(12)
        if self.order_manager:
            await self.order_manager._sync_portfolio()   # authoritative cash + positions from Alpaca
            _closed_at_broker = await self.order_manager.update_positions()  # process any pending fills, check TPs
            for _c in _closed_at_broker:
                await self._report_alpaca_detected_close(
                    _c["ticker"], _c["shares"], _c["fill_price"], _c["pnl"])
            for _c in self.order_manager.pop_stream_closed_reports():
                await self._report_alpaca_detected_close(
                    _c["ticker"], _c["shares"], _c["fill_price"], _c["pnl"])
            await self.order_manager.sync_exit_orders()  # place any missing exit orders

        await self.broadcast({"type": "portfolio", "portfolio": self.get_portfolio_snapshot()})

    async def _evict_underperformers(self):
        """Evict held positions and weak-signal stocks from watchlist.
        Does NOT fill slots — that happens exclusively at pre-open."""
        held_in_watchlist = [t for t in self.watchlist_manager.get_active_tickers()
                             if t in self.portfolio.positions]
        for ticker in held_in_watchlist:
            self.watchlist_manager.remove(ticker)

        underperformers = self.watchlist_manager.get_underperformers()
        for ticker in underperformers:
            self.watchlist_manager.remove(ticker)
            self.deep_dive_reports.pop(ticker, None)

        if held_in_watchlist or underperformers:
            entry = self.add_ai_log("SYSTEM", "WATCHLIST",
                f"Evicted {len(underperformers)} underperformer(s)"
                + (f" + {len(held_in_watchlist)} now-held tickers" if held_in_watchlist else "")
                + f": {', '.join(underperformers + held_in_watchlist)}. "
                "Slots will be refilled at next pre-open scan.", "warning")
            await self.broadcast({"type": "ai_log", "entry": entry})
            await self.broadcast({"type": "stocks_update",
                                  "stocks": self.watchlist_manager.get_active(),
                                  "watchlist_size": self.watchlist_manager.size(),
                                  "watchlist_target": self.watchlist_manager.target_size})

    async def _buy_from_watchlist_by_price(self):
        """Daytime buy: check current price against pre-open deep-dive data, buy if still valid.
        Zero Claude calls — all analysis was done pre-open. One re-dive allowed per stock
        if price moved more than 5% above the pre-open entry price."""
        _now = self._now_et()
        if _now.hour >= 14:
            entry = self.add_ai_log("SYSTEM", "AUTO_TRADE",
                f"Auto-buy skipped — past 2:00 PM ET ({_now.strftime('%H:%M')}); "
                "next window opens at market open", "warning")
            await self.broadcast({"type": "ai_log", "entry": entry})
            return

        if not self.config["trading"].get("auto_execute", False) or not self.broker_connected:
            return

        from src.decision.signal_generator import TradeSignal
        from src.research.engine import Signal as Sig

        max_positions = self.config.get("portfolio", {}).get("max_positions", 10)
        min_conviction = self.config["research"]["min_conviction_score"]
        min_rr = self.config["research"]["min_risk_reward_ratio"]
        price_tolerance_pct = 5.0  # re-analyze if current price rose > this % above pre-open entry

        # Fetch current price for every watchlist candidate once, up front, so the R/R
        # tiebreaker below reflects where the stock actually trades right now rather than
        # its stale pre-open entry price. Free (yfinance, no Claude cost) — the main loop
        # below still re-fetches its own fresh quote per ticker at actual decision time,
        # since some tickers may sit through slow reconfirms before their turn comes up.
        watchlist_ticker_list = [s["ticker"] for s in self.watchlist_manager.get_active()]
        ranking_quotes: dict[str, float] = {}
        for _t in watchlist_ticker_list:
            try:
                _q = await self.market_data.get_quote(_t)
                if _q.price > 0:
                    ranking_quotes[_t] = _q.price
            except Exception as e:
                logger.debug("%s: price fetch failed during ranking: %s", _t, e)

        # Rank by the same quality score used for rotation swaps (conviction + margin/10
        # + R/R tiebreaker, using live price) so limited open slots go to the strongest
        # candidates first, not alphabetical order.
        def _candidate_score(t: str) -> float:
            cand = self.deep_dive_reports.get(t)
            if not cand:
                return -999.0
            base = cand.get("conviction_score", 0) + (cand.get("margin_of_safety_pct", 0) / 10)
            stop = cand.get("stop_loss", 0)
            fair_value = cand.get("fair_value_estimate", 0)
            live_price = ranking_quotes.get(t)
            if live_price and stop > 0 and fair_value and fair_value > 0:
                risk = live_price - stop
                if risk > 0:
                    rr = (fair_value - live_price) / risk
                    base += (rr - min_rr) * 2
            return base

        watchlist_tickers = sorted(watchlist_ticker_list, key=_candidate_score, reverse=True)
        pending_tickers: set[str] = set()
        pending_cash_reserved: float = 0.0
        rotation_proceeds: float = 0.0
        rotated_out: set[str] = set()

        # Suppress peak_value ratcheting while buys/rotation-sells are in flight — a
        # sold position can remain in portfolio.positions (not yet Alpaca-confirmed
        # closed) at the same moment its replacement is already bought, transiently
        # double-counting both in total_value.
        self.portfolio._rotation_in_progress = True

        for ticker in watchlist_tickers:
            if ticker in self.portfolio.positions or ticker in pending_tickers:
                continue

            dd = self.deep_dive_reports.get(ticker)
            if not dd or dd.get("is_fallback"):
                logger.debug("%s: no pre-open deep dive cached — skipping daytime buy", ticker)
                continue

            if dd.get("signal", "") not in ("BUY", "STRONG BUY"):
                continue
            conviction = dd.get("conviction_score", 0)
            if conviction < min_conviction:
                continue

            entry_price = dd.get("entry_price", 0.0)
            stop_loss = dd.get("stop_loss", 0.0)
            targets = dd.get("take_profit_targets") or []
            margin = dd.get("margin_of_safety_pct", 0.0)
            fair_value = dd.get("fair_value_estimate", 0.0)

            if not entry_price or not stop_loss or not targets:
                logger.debug("%s: incomplete pre-open data — skipping", ticker)
                continue

            # Current market price
            try:
                quote = await self.market_data.get_quote(ticker)
                current_price = quote.price
            except Exception as e:
                logger.warning("%s: price fetch failed: %s", ticker, e)
                continue

            if current_price <= 0:
                continue

            # Below stop — don't buy (would immediately stop out)
            if current_price <= stop_loss:
                logger.info("%s: price $%.2f at/below stop $%.2f — skipping", ticker, current_price, stop_loss)
                continue

            pct_from_entry = (current_price - entry_price) / entry_price * 100

            # Price moved up significantly — re-verify with a fresh analysis
            if pct_from_entry > price_tolerance_pct:
                entry_obj = self.add_ai_log(ticker, "SCAN",
                    f"Price +{pct_from_entry:.1f}% from pre-open entry — re-verifying...",
                    "warning")
                await self.broadcast({"type": "ai_log", "entry": entry_obj})
                try:
                    new_report = await self.research_engine.analyze_stock(ticker)
                    if (getattr(new_report, "is_fallback", True)
                            or new_report.signal.value not in ("BUY", "STRONG BUY")
                            or new_report.conviction_score < min_conviction):
                        reason = (f"{new_report.signal.value} | "
                                  f"Conviction {new_report.conviction_score}/10")
                        entry_obj = self.add_ai_log(ticker, "SCAN",
                            f"Re-verify: no longer buyable — {reason}. Removing from watchlist.", "warning")
                        await self.broadcast({"type": "ai_log", "entry": entry_obj})
                        self.watchlist_manager.remove(ticker)
                        self.deep_dive_reports.pop(ticker, None)
                        continue

                    # Use fresh targets (from Claude's new analysis, or compute from config)
                    new_targets = (list(new_report.take_profit_targets)
                                   if new_report.take_profit_targets
                                   else [
                                       round(new_report.entry_price * (1 + self.config["take_profit"]["t1_pct"] / 100), 2),
                                       round(new_report.entry_price * (1 + self.config["take_profit"]["t2_pct"] / 100), 2),
                                       round(new_report.entry_price * (1 + self.config["take_profit"]["t3_pct"] / 100), 2),
                                   ])
                    targets = new_targets
                    entry_price = new_report.entry_price
                    stop_loss = new_report.stop_loss
                    conviction = new_report.conviction_score
                    margin = new_report.margin_of_safety_pct
                    fair_value = new_report.fair_value_estimate
                    self.deep_dive_reports[ticker] = {**dd,
                        "signal": new_report.signal.value,
                        "conviction_score": conviction,
                        "entry_price": entry_price,
                        "stop_loss": stop_loss,
                        "fair_value_estimate": new_report.fair_value_estimate,
                        "margin_of_safety_pct": new_report.margin_of_safety_pct,
                        "take_profit_targets": targets,
                        "is_fallback": False,
                        "generated_at": new_report.generated_at.isoformat(),
                    }
                    asyncio.create_task(asyncio.to_thread(_save_dd_cache, self.deep_dive_reports))
                    entry_obj = self.add_ai_log(ticker, "SCAN",
                        f"Re-verify OK — {new_report.signal.value} | Conviction {conviction}/10 | "
                        f"Entry ${entry_price:.2f}", "success")
                    await self.broadcast({"type": "ai_log", "entry": entry_obj})
                except Exception as e:
                    logger.error("%s: re-verify analysis failed: %s", ticker, e)
                    continue

            buy_price = current_price

            # R/R check with current buy price — reward side is Claude's fair_value_estimate,
            # not a fixed % target, so it actually discriminates between stocks by real
            # estimated upside rather than producing the same ratio for every candidate.
            risk = buy_price - stop_loss
            if not fair_value or fair_value <= 0:
                entry_obj = self.add_ai_log(ticker, "AUTO_TRADE",
                    "Skipping — no valid fair value estimate for R/R check", "warning")
                await self.broadcast({"type": "ai_log", "entry": entry_obj})
                continue
            rr = (fair_value - buy_price) / risk if risk > 0 else 0
            if rr < min_rr:
                entry_obj = self.add_ai_log(ticker, "AUTO_TRADE",
                    f"Skipping — R/R {rr:.2f} < {min_rr} at current price ${buy_price:.2f} "
                    f"(fair value ${fair_value:.2f}, stop ${stop_loss:.2f})", "warning")
                await self.broadcast({"type": "ai_log", "entry": entry_obj})
                continue

            # Position sizing
            position_size = self.risk_manager.calculate_position_size(
                buy_price, stop_loss, self.portfolio.total_value)
            shares = position_size / buy_price if buy_price > 0 else 0
            if shares < 0.001:
                logger.info("%s: position size too small ($%.2f) — skipping", ticker, position_size)
                continue

            # Portfolio capacity
            current_count = len(self.portfolio.positions) + len(pending_tickers)
            if current_count >= max_positions:
                candidate_meta = {
                    "ticker": ticker,
                    "conviction": conviction,
                    "margin": margin,
                    "fair_value": fair_value,
                    "score": conviction + (margin / 10) + (rr - min_rr) * 2,
                }
                swapped, swap_proceeds = await self._try_rotation_swap(candidate_meta, rotated_out)
                if not swapped:
                    entry_obj = self.add_ai_log(ticker, "AUTO_TRADE",
                        f"Portfolio full ({max_positions}) — no weaker holding to swap", "warning")
                    await self.broadcast({"type": "ai_log", "entry": entry_obj})
                    continue
                rotation_proceeds += swap_proceeds

            # Per-candidate halt guards
            if not self.risk_manager.check_daily_loss(self.portfolio):
                entry_obj = self.add_ai_log(ticker, "AUTO_TRADE",
                    "Auto-buy halted — daily loss limit reached during scan", "warning")
                await self.broadcast({"type": "ai_log", "entry": entry_obj})
                break
            dd_state = self.risk_manager.check_drawdown(self.portfolio)
            if dd_state in ("halt", "exit_review", "defensive"):
                entry_obj = self.add_ai_log(ticker, "AUTO_TRADE",
                    f"Auto-buy halted — portfolio in {dd_state} state ({self._drawdown_diagnostic()})", "warning")
                await self.broadcast({"type": "ai_log", "entry": entry_obj})
                if dd_state in ("halt", "exit_review"):
                    asyncio.create_task(_notify(
                        f"Drawdown {dd_state.upper()}",
                        f"Auto-buys suspended — portfolio drawdown exceeded threshold",
                        priority="urgent", tags="rotating_light"))
                break

            # Cash reserve check
            effective_cash = self.portfolio.cash - pending_cash_reserved + rotation_proceeds
            required_reserve = self.portfolio.total_value * (
                self.config["risk_management"]["min_cash_reserve_pct"] / 100)
            if effective_cash - position_size < required_reserve:
                logger.info("%s: insufficient cash (need $%.0f, have $%.0f free)",
                            ticker, position_size, effective_cash - required_reserve)
                continue

            # Momentum check — don't buy into an active decline (see _recent_momentum_ok)
            if not await self._recent_momentum_ok(ticker):
                entry_obj = self.add_ai_log(ticker, "AUTO_TRADE",
                    "Skipping this scan — still actively declining over the last 10 min "
                    "(will re-check next scan)", "warning")
                await self.broadcast({"type": "ai_log", "entry": entry_obj})
                continue

            # Build and execute trade signal
            sig_str = dd.get("signal", "BUY")
            sig_enum = Sig.STRONG_BUY if sig_str == "STRONG BUY" else Sig.BUY
            signal = TradeSignal(
                ticker=ticker,
                signal=sig_enum,
                conviction=conviction,
                entry_price=buy_price,
                stop_loss=stop_loss,
                take_profit_targets=targets,
                position_size_pct=dd.get("position_size_pct",
                                         self.config["risk_management"].get("starting_position_pct", 3.0)),
                position_size_dollars=position_size,
                shares=shares,
                reasoning=(f"Pre-open deep-dive confirmed BUY; "
                           f"price ${buy_price:.2f} ({pct_from_entry:+.1f}% from pre-open entry)"),
                research_report=None,
                generated_at=datetime.now(),
                should_execute=True,
            )

            try:
                order = await self.order_manager.execute(signal)
                if order and order.status not in (OrderStatus.REJECTED, OrderStatus.CANCELLED):
                    pending_tickers.add(ticker)
                    pending_cash_reserved += position_size
                    # Log the real fill price, not the pre-trade recommendation
                    # (2026-08-08, GitHub #53).
                    if order.filled_price is not None:
                        signal.entry_price = order.filled_price
                    self.trade_logger.log_trade(signal, is_paper=getattr(self.order_manager.broker, "paper", True))
                    result = {
                        "ticker": ticker, "status": order.status.value,
                        "filled_price": order.filled_price, "shares": shares,
                    }
                    await self.broadcast({"type": "trade_executed", "trade": result})
                    await self.broadcast({"type": "portfolio", "portfolio": self.get_portfolio_snapshot()})
                    _fp = order.filled_price or buy_price
                    entry_obj = self.add_ai_log(ticker, "AUTO_TRADE",
                        f"AUTO BUY {shares:.4g} shares @ "
                        f"${_fp:.2f} | "
                        f"Conviction {conviction}/10 | Margin {margin:.0f}% | "
                        f"Stop ${stop_loss:.2f} | T3 ${targets[-1]:.2f}", "buy")
                    await self.broadcast({"type": "ai_log", "entry": entry_obj})
                    asyncio.create_task(_notify(
                        f"BUY {ticker}",
                        f"{shares:.4g} shares @ ${_fp:.2f} | Conviction {conviction}/10 | Stop ${stop_loss:.2f} | T3 ${targets[-1]:.2f}",
                        priority="high", tags="white_check_mark"))
                    logger.info("Auto-buy %s — %.4g shares @ $%.2f (margin %.0f%%)",
                                ticker, shares, _fp, margin)
                    # Remove from watchlist — position is monitored hourly
                    self.watchlist_manager.remove(ticker)
                    await self.broadcast({"type": "stocks_update",
                        "stocks": self.watchlist_manager.get_active(),
                        "watchlist_size": self.watchlist_manager.size(),
                        "watchlist_target": self.watchlist_manager.target_size})
                elif order:
                    entry_obj = self.add_ai_log(ticker, "AUTO_TRADE",
                        f"Auto-buy rejected by broker: {order.status.value}", "error")
                    await self.broadcast({"type": "ai_log", "entry": entry_obj})
            except Exception as e:
                entry_obj = self.add_ai_log(ticker, "AUTO_TRADE", f"Auto-buy failed: {e}", "error")
                await self.broadcast({"type": "ai_log", "entry": entry_obj})

        self.portfolio._rotation_in_progress = False

    def _is_on_deck_blocked(self, ticker: str) -> bool:
        """True if ticker was manually removed from On Deck and the block hasn't expired.
        Lazily purges an expired temporary block on the same lookup that finds it — no
        separate cleanup pass needed since every candidate-creation site already calls this
        before adding a ticker. The price-based breakout check (2026-07-29) is checked
        separately and more cheaply by _check_price_based_unblocks (a single free quote per
        blocked ticker per near_miss_monitor_loop tick would be wasteful to also run on
        every one of THIS function's many population-gate call sites)."""
        raw = self.on_deck_blocked.get(ticker, "__absent__")
        if raw == "__absent__":
            return False
        entry = _normalize_block_entry(raw)
        block_until = entry["until"]
        if block_until is None:
            return True  # permanent block
        try:
            if self._now_et() < datetime.fromisoformat(block_until):
                return True
        except Exception:
            pass  # unparseable timestamp — treat as expired rather than stuck blocked forever
        self.on_deck_blocked.pop(ticker, None)
        asyncio.create_task(asyncio.to_thread(_save_on_deck_blocked, dict(self.on_deck_blocked)))
        return False

    def _wash_sale_blocked(self, ticker: str) -> bool:
        """True if ticker currently can't be bought due to the wash-sale rebuy cooldown
        (2026-07-28, user request) -- same underlying check _attempt_near_miss_promotion
        already runs before spending a real Claude call (RiskManager.check_wash_sale_cooldown
        against Portfolio.recent_losses, a pure in-memory lookup). Used to keep a cooled-down
        ticker off On Deck/On Shore entirely, not just block it at promotion time -- a
        candidate that can't legally be bought for the next N days shouldn't sit on the
        dashboard showing a live "Buy" badge as if it's a real prospect."""
        return not self.risk_manager.check_wash_sale_cooldown(ticker, self.portfolio)

    def _on_shore_tickers(self, today_str: str | None = None) -> set[str]:
        """The current "On Shore" ticker set -- cleared quick_screen and got a real
        analysis today via the universe scan, but didn't qualify for On Deck. Extracted
        (2026-08-25) from GET /api/today-scan-rejects's own filter loop, now shared with
        _run_sma_trend_scan -- owner request/live incident: Track 2 was independently
        re-walking the ENTIRE universe every run instead of only looking at stocks that
        had already cleared today's real screen ("why cant it do both track 1 and 2
        withe the same scan... this would take hours and hours scanning the universe
        and cost me a lot of money" / "i cant have it scan like that"). Same "duplicated
        logic drifts" risk this project has hit before with population floors/composite
        scores if this filter were left independently copy-pasted in two places."""
        today_str = today_str or self._now_et().strftime("%Y-%m-%d")
        held = set(self.portfolio.positions.keys())
        result = set()
        for ticker, r in self.research_reports.items():
            if r.get("source") != "universe_scan":
                continue
            if not _on_shore_dated_today(r, today_str):
                continue
            if ticker in self.near_miss_candidates or ticker in held:
                continue
            if self._is_on_deck_blocked(ticker):
                continue
            if self._wash_sale_blocked(ticker):
                continue
            result.add(ticker)
        return result

    async def remove_on_deck_candidate(
        self, ticker: str, permanent: bool, days, note: str = "", initiated_by: str = "user",
    ) -> None:
        """User-initiated removal (2026-07-18) — "if I feel it's not a good stock for any
        reason." Distinct from the automatic conviction-based removal: this is a judgment
        call the user is explicitly allowed to make regardless of what the numbers say.
        Removes immediately and blocks re-adding — permanently (until manually un-blocked via
        a future removal-list UI, not built yet) or for a number of days (default 1, per the
        user's own default — "if we have 3 we don't need 1" was the reasoning for a short
        default rather than always-permanent).

        Two additions (2026-07-29, FNB discussion), both scoped to this same call: (1) a
        reference peak — the recent window high, see _recent_window_high, falling back to
        the candidate's current price if no price history was tracked yet — is captured so
        _check_price_based_unblocks can restore eligibility for free the moment price
        genuinely breaks out, regardless of the days/permanent choice above — user
        pushback: "ya never block it permanently.. why would you do that? ... can we use
        no cost price adjustments." (2) an optional note persists in on_deck_notes
        (separate from on_deck_blocked, and never auto-cleared by either the time-based or
        price-based unblock) so a future re-analysis of this ticker — via the promotion
        attempt or On Deck backfill/swap re-check, see user_note_summary in
        src/research/engine.py — carries this context forward, per explicit request
        ("if analisys ever occurs again it needs to have that side note").

        ref_peak was originally sourced from _windowed_dip's dip_summary "peak" field —
        fixed same day (BRO incident, live-caught by the user: "its supoose to not be
        allowed back for a day" but kept reappearing within a minute) after that peak,
        measured strictly BEFORE the tracked low, turned out to be a stale, near-the-
        window-boundary artifact for a STALE low specifically (BRO's own dip_summary peak
        came back $63.95 while the stock was already trading at ~$74.6 — trivially
        "broke out" the instant the block was set). Since a stale low is exactly the
        scenario "AI declined this entry" (and therefore this removal feature) exists for,
        this wasn't a rare edge case — every stale-dip removal was affected. See
        _recent_window_high's docstring for the full incident."""
        ticker = ticker.upper().strip()
        if not ticker or ticker not in self.near_miss_candidates:
            return
        nm = self.near_miss_candidates.pop(ticker, None)
        history_days = self.config["research"].get("on_deck_history_days", 30)
        windowed = _windowed_price_history(nm, history_days) if nm else []
        ref_peak = _recent_window_high(windowed) or (nm.get("last_price") if nm else None)
        if permanent:
            self.on_deck_blocked[ticker] = {"until": None, "ref_peak": ref_peak}
            block_desc = "permanently"
        else:
            try:
                days_n = max(1, int(days))
            except (TypeError, ValueError):
                days_n = 1
            block_until = self._now_et() + timedelta(days=days_n)
            self.on_deck_blocked[ticker] = {"until": block_until.isoformat(), "ref_peak": ref_peak}
            block_desc = f"for {days_n} day(s)"
        if note:
            self.on_deck_notes[ticker] = note
            asyncio.create_task(asyncio.to_thread(_save_on_deck_notes, dict(self.on_deck_notes)))
        asyncio.create_task(asyncio.to_thread(_save_on_deck_blocked, dict(self.on_deck_blocked)))
        asyncio.create_task(asyncio.to_thread(_save_on_deck_cache, dict(self.near_miss_candidates)))
        # initiated_by (2026-07-30, On Deck auto-removal feature) -- distinguishes the
        # user's own ✕-button click from the automated stale-decline eviction below so
        # the ai_log line attributes the removal correctly instead of always claiming
        # "by user" for something the system did on its own.
        removed_by_desc = "by user" if initiated_by == "user" else "automatically by AI"
        entry = self.add_ai_log(ticker, "ON_DECK",
            f"Removed from On Deck {removed_by_desc} — blocked {block_desc}"
            f"{' (will auto-restore early if price breaks out)' if ref_peak else ''}", "warning")
        await self.broadcast({"type": "ai_log", "entry": entry})
        await self.broadcast({"type": "on_deck_removed", "ticker": ticker})

    async def _fetch_price_history(
        self, ticker: str, current_price: float | None = None,
    ) -> list[tuple[float, float]]:
        """Real intraday bars (15-minute by default, falling back to hourly/daily for longer
        windows — see _yf_interval_and_period_for_days) covering the currently-configured
        on_deck_history_days window (default 30). Read from config at call time, not
        hardcoded, so raising the setting (e.g. to 60) takes effect on the very next candidate
        added or restart-catch-up, not just for future live monitor ticks. Called the moment a
        candidate is added to On Deck (2026-07-18) so its R/R chart and window-low recovery
        check both start with a real, richly-detailed multi-week picture instead of an empty
        chart that only fills in over the following days/weeks of live 60s ticks. Switched
        from once-a-day closes to 15-minute bars the same day (~25x more real points for the
        same 30-day window) per explicit request — daily closes made for a very sparse chart.
        The bar fetch fails open on error (falls back to an empty history rather than
        raising) — callers already treat an empty/short price_history as the pre-existing
        "nothing yet" state. If current_price is available even when the fetch itself fails,
        it's still appended below, so a fetch error yields one real point instead of none.

        current_price, when given, is appended as one final (now, price) sample — fixing a
        real bug found live (2026-07-18): yfinance's own daily close and whatever quote
        Claude's analysis captured (seeded into last_price/rr/the R/R badge) are two
        independent real prices for the same day, and they can simply disagree by a real
        amount ($1+, not just rounding noise) — NOT because either one is stale (re-verified
        directly: yfinance's last bar was correctly the most recent trading day's close, not
        lagged). The R/R badge and the chart's own rightmost point disagreed as a result
        ($74.73 → R/R 2.08 badge vs. $73.38 → R/R 2.49 chart) even though both were genuinely
        "current" by their own source. Appending current_price guarantees the chart's
        rightmost point always matches whatever price the rest of the candidate (last_price,
        rr, the badge) was actually computed from, so the two views of "now" can't disagree
        regardless of which of the two real sources happens to differ on a given day."""
        history_days = self.config["research"].get("on_deck_history_days", 30)
        period, interval = _yf_interval_and_period_for_days(history_days)
        try:
            hist = await self.market_data.get_historical(ticker, period=period, interval=interval)
        except Exception as e:
            logger.debug("%s: price history backfill failed: %s", ticker, e)
            hist = []
        out: list[tuple[float, float]] = []
        for row in hist:
            try:
                out.append((row["timestamp"], float(row["close"])))
            except Exception:
                continue
        if current_price is not None and current_price > 0:
            out.append((self._now_et().timestamp(), current_price))
        return out

    async def _backfill_near_miss_from_cache(self) -> int:
        """Repopulate near_miss_candidates from the restored research_reports cache after a
        restart — near_miss_candidates is pure in-memory and doesn't otherwise survive one.
        Only considers today's reports (a fair_value_estimate from days ago isn't a reliable
        basis — the world's moved on) that clear conviction/signal and aren't already held.
        Includes every qualifying stock regardless of R/R (2026-07-17 — On Deck is the sole
        buy list now, not just R/R-rejects; already-qualifying stocks belong here too, sorted
        to the top by the dashboard). Returns the count added, for a startup log line.

        Cap-aware (fixed 2026-07-27, live complaint: "every time the server is reset" the
        AI Research Engine feed floods with ~20 identical "Dropped from On Deck — over the cap"
        lines) -- previously added EVERY qualifying candidate here unconditionally, then
        relied on the separate _enforce_on_deck_cap() trim step to immediately drop most
        of them back out again on every single restart, re-fetching price_history and
        re-logging the same drops for candidates that were never going to survive anyway.
        Now scores and ranks candidates with the same composite score
        (_on_deck_composite_score) the trim step itself uses, and only actually adds
        (and fetches price_history for)
        however many slots are genuinely open -- so a normal restart with On Deck already
        at full strength adds nothing and logs nothing, instead of overshooting and
        immediately correcting itself every time."""
        min_conviction = self.config["research"]["min_conviction_score"]
        base_rr = self.config["research"]["min_risk_reward_ratio"]
        floor_margin = self.config["research"].get("on_deck_rr_floor_margin")
        ceiling_margin = self.config["research"].get("on_deck_rr_ceiling_margin", 0.15)
        rr_step = self.config["research"].get("on_deck_rr_conviction_step", 0.1)
        rr_floor = self.config["research"].get("on_deck_rr_floor", 1.5)
        # Same population floor as the live Phase 2 fill (_run_pre_open_batch) — a candidate
        # in the conviction-watch band should survive a restart the same way it would survive
        # a normal pre-open cycle, not vanish just because the process happened to bounce.
        conviction_band = self.config["research"].get("on_deck_conviction_band", 0.0)
        population_floor = _on_deck_population_floor(min_conviction, conviction_band)
        today_str = self._now_et().strftime("%Y-%m-%d")
        held = set(self.portfolio.positions.keys())

        candidates: list[tuple[str, dict]] = []
        for ticker, d in self.research_reports.items():
            if (ticker in held or ticker in self.near_miss_candidates
                    or self._is_on_deck_blocked(ticker) or self._wash_sale_blocked(ticker)):
                continue
            if not d.get("generated_at", "").startswith(today_str):
                continue
            if d.get("signal") not in ("BUY", "STRONG BUY"):
                continue
            conviction = d.get("conviction", 0)
            if conviction < population_floor:
                continue
            entry_price = d.get("entry_price", 0.0)
            stop_loss = d.get("stop_loss", 0.0)
            fair_value = d.get("fair_value_estimate", 0.0)
            if entry_price <= 0 or stop_loss <= 0 or fair_value <= 0:
                continue
            risk = entry_price - stop_loss
            if risk <= 0:
                continue
            atr_pct = d.get("atr_pct", 0.0)
            rr = compute_bounded_rr(
                risk, fair_value - entry_price, atr_pct,
                self.config["research"].get("stop_atr_min_mult", 1.0),
                self.config["research"].get("reward_atr_max_mult", 6.0),
                entry_price,
            )
            required_rr = _required_rr(conviction, min_conviction, base_rr, rr_step, rr_floor)
            if _on_deck_rr_floor_not_met(rr, required_rr, floor_margin):
                continue
            if _on_deck_rr_ceiling_exceeded(rr, required_rr, ceiling_margin):
                # Above its own gate by more than the small tolerance margin -- mechanical
                # exclude, no AI call (2026-08-05, owner design; ceiling margin added
                # 2026-08-20). The AI-judgment exception is reserved for a candidate that
                # was actually watched rising past its own gate while tracked (the
                # On-Shore backfill path specifically) -- this restore path has no such
                # track record for any given ticker, so it gets no exception. A candidate
                # only just above its own gate (within ceiling_margin) is still admitted
                # here -- see _on_deck_rr_ceiling_exceeded's docstring for why.
                continue
            entry = {
                "ticker": ticker,
                "company_name": d.get("company_name", ticker),
                "sector": d.get("sector", ""),
                "business_summary": d.get("business_summary", ""),
                "thesis": d.get("thesis", ""),
                "signal": d.get("signal", ""),
                "conviction_score": conviction,
                "fair_value_estimate": fair_value,
                "margin_of_safety_pct": d.get("margin_of_safety_pct", 0.0),
                "atr_pct": d.get("atr_pct", 0.0),
                "last_price": entry_price,
                "rr": rr,
                "required_rr": required_rr,
                "stop_loss_pct": _derive_stop_pct(
                    entry_price, stop_loss, self.config["take_profit"]["stop_loss_pct"]),
                "direction": None,
                "streak": 0,
                "ai_entry_price": None,
                "ai_entry_low_ref": None,
                "ai_entry_reasoning": "",
                "ai_entry_seen_below": False,
                "ai_entry_pending": False,
                "added_at": self._now_et().isoformat(),
            }
            candidates.append((ticker, entry))

        max_size = self.config["research"].get("on_deck_max_size", 0)
        slots_open = (max_size - len(self.near_miss_candidates)) if max_size else len(candidates)
        if slots_open <= 0:
            return 0
        # Tiered ranking (2026-07-31, XRAY-adjacent fix) -- see
        # _on_deck_ranking_key's docstring: a buy-eligible candidate must always fill a
        # slot before a watch-only one, regardless of composite score.
        candidates.sort(key=lambda kv: self._on_deck_ranking_key_for(kv[1]), reverse=True)
        to_add = candidates[:slots_open]

        added = 0
        for ticker, entry in to_add:
            # Real trailing-~30-day daily closes (2026-07-18), anchored with entry_price
            # as the final point so the chart's rightmost sample always matches this same
            # entry_price the rest of the candidate was just computed from (fixes a real
            # bug — see _fetch_price_history's docstring). Only fetched for candidates
            # actually being kept, not the ones about to be capped out.
            entry["price_history"] = await self._fetch_price_history(ticker, entry["last_price"])
            self.near_miss_candidates[ticker] = entry
            added += 1
        return added

    # watchlist_rr_loop REMOVED 2026-09-01 (full-codebase review). It was a live R/R
    # display feed for the watchlist cards (added 2026-07-16, GPN stale-price incident),
    # but the 2026-07-17 redesign deleted the persistent watchlist itself: nothing has
    # written the `watchlist` table since, the only remaining add() call sites are inside
    # the documented-dead Watchlist-era functions, and a live SELECT COUNT(*) confirmed 0
    # rows on this install. So the loop woke every 60s of market hours, ran a DB query,
    # got an empty list and continued -- forever, unable to emit anything. Unlike its
    # documented-dead siblings it carried no "confirmed dead" marker, so it kept
    # appearing in loop audits (the pause/stop design comment still listed it among the
    # "AI-spend loops" pausing protects against) as a thing that could still fire. Its
    # asyncio.create_task in startup() and the orphaned `watchlist_rr_update` WebSocket
    # handler in dashboard.html went with it.

    async def _check_price_based_unblocks(self) -> None:
        """Free (one quote per blocked ticker, no Claude) re-eligibility check for manually
        removed On Deck candidates (2026-07-29, FNB discussion) -- user pushback on the
        removal dialog's blunt N-days/permanent choice: "can we use no cost price
        adjustments to see if its out of the long dip?" A ticker with a captured ref_peak
        (see remove_on_deck_candidate) is restored to eligibility the moment its price
        clears that peak by research.on_deck_block_breakout_pct, regardless of whether its
        time-based block (temporary OR permanent) has expired yet -- a real breakout is a
        more meaningful signal than a blind clock either way. The persistent note in
        on_deck_notes is deliberately left untouched here (see its own docstring) so a
        future re-analysis still carries the context forward even though the block itself
        just cleared."""
        if not self.on_deck_blocked:
            return
        breakout_pct = self.config["research"].get("on_deck_block_breakout_pct", 2.0)
        tickers_with_peaks = []
        for ticker, raw in list(self.on_deck_blocked.items()):
            ref_peak = _normalize_block_entry(raw)["ref_peak"]
            if ref_peak is not None:
                tickers_with_peaks.append((ticker, ref_peak))
        if not tickers_with_peaks:
            return

        # Concurrent quote fetch (2026-08-24, GitHub #94) -- each ticker's quote is
        # independent I/O (yfinance/Finnhub round-trip + thread hop); fetching them one
        # at a time serially paid roughly N * (per-quote latency) of unnecessary
        # wall-clock time every 60s tick for no reason. asyncio.gather with
        # return_exceptions=True preserves the original try/except-and-skip semantics
        # per ticker (a fetch failure for one ticker never blocks or fails the others).
        quotes = await asyncio.gather(
            *(self.market_data.get_quote(t) for t, _ in tickers_with_peaks),
            return_exceptions=True)

        for (ticker, ref_peak), quote in zip(tickers_with_peaks, quotes):
            if isinstance(quote, Exception):
                continue
            if _price_clears_block_breakout(quote.price, ref_peak, breakout_pct):
                self.on_deck_blocked.pop(ticker, None)
                asyncio.create_task(asyncio.to_thread(_save_on_deck_blocked, dict(self.on_deck_blocked)))
                log_entry = self.add_ai_log(ticker, "ON_DECK",
                    f"Auto-restored to On Deck eligibility — price (${quote.price:.2f}) broke "
                    f"out above its stale-dip reference peak (${ref_peak:.2f}) by "
                    f"{breakout_pct:.1f}%+", "success")
                await self.broadcast({"type": "ai_log", "entry": log_entry})

    async def near_miss_monitor_loop(self):
        """Free (yfinance, no Claude) price monitor for near-miss candidates — BUY-signal,
        conviction-qualified stocks rejected at pre-open only for R/R (too expensive relative
        to fair_value_estimate right now). stop is recomputed off the LIVE price each poll
        (price * (1 - stop_loss_pct)), not held at the pre-open level — otherwise, as price
        drops toward a fixed stale stop, (price - stop) shrinks toward zero and R/R would
        blow up or go negative for the wrong reason. Because stop trails price proportionally,
        R/R rising as price drops is the intended, correct behavior (more margin of safety),
        not a bug.

        Promotes on R/R clearing the gate AND a confirmed entry-price recovery, using one of
        two research.on_deck_entry_mode strategies (2026-07-18):

        - "retracement": current price has recovered at least research.on_deck_retracement_pct
          (default 20%) of the dip's own depth, measured from the previous peak (the highest
          price in the window before the low) down to the low. Replaced an earlier flat
          %-off-the-low check per the user's own reasoning: a flat percent asks the same
          absolute bounce regardless of how far a stock actually fell, so a deep,
          still-crashing stock could clear it on a trivial bounce while a shallow dip needed a
          comparatively large one. Measuring the bounce as a % of the dip itself scales
          naturally to each stock's own move (same idea as a technical-analysis retracement
          level, e.g. Fibonacci retracements).
        - "ai": once a real dip has started recovering (2+ consecutive upticks off the low),
          fires a ONE-TIME Claude call (research_engine.recommend_dip_entry, via
          _compute_ai_dip_entry) with the actual observed peak/low/current price and asks for
          a specific recommended entry price, then promotes once price reaches that level.
          Per the user's own reasoning: Claude can't meaningfully predict a pullback entry
          before the dip has happened — a recommendation is only informed once there's a real
          peak, low, and recovery already visible. The result is cached against the low it was
          computed from (ai_entry_low_ref) and invalidated (recomputed on the next qualifying
          uptick) if a new, deeper low forms afterward, making the old number stale.

        Both modes share the same underlying peak/low/depth math (src.research.rr_curve.
        dip_summary) — "retracement" uses its retracement_target directly; "ai" only uses it
        to find peak/low/depth to hand to Claude and to detect when the low has moved (staling
        the cached recommendation).

        price_history persists across pre-open re-vets and restarts (changed 2026-07-18, was
        previously wiped every day/restart) and is now kept in full forever, never trimmed
        (changed again same day — "we want to keep it all") — the chart shows a candidate's
        complete history for as long as it's been on On Deck. The BUY-TRIGGER decision still
        only looks within the rolling on_deck_history_days window (default 30), via a
        windowed slice built fresh each tick rather than by deleting anything from storage —
        a large, slower-moving stock can genuinely take multiple days or weeks to bottom and
        recover, so anchoring "the low" to a single trading day was too short a memory, but a
        months-old low shouldn't keep anchoring a real buy decision long after it's stopped
        being a meaningful reference point for the candidate's current fair_value_estimate,
        even though it's still worth keeping around to look at. Polling every 60s keeps
        detection fast (free) without inflating Finnhub/yfinance load."""
        while True:
            await asyncio.sleep(60)
            try:
                # Win/Loss dashboard stat refresh (2026-07-29) -- deliberately BEFORE the
                # market-hours gate below, unlike the On Deck monitoring this loop is
                # otherwise dedicated to: a viewer checking the dashboard after close or
                # over a weekend shouldn't see a stale win rate just because nothing else
                # in this loop runs outside market hours.
                await self._refresh_win_rate_cache()

                # "Recent Sell" post-mortem queue (2026-08-21) -- also deliberately
                # before the market-hours gate, same reasoning as the win-rate refresh
                # above: a position can close (and need its post-mortem generated)
                # outside market hours (e.g. a stop firing right at the close), and the
                # delayed follow-up check has nothing to do with whether the market is
                # open right now either.
                await self._process_sell_analysis_queue()

                if self.paused or self.stopped or not self._is_market_open():
                    continue
                # The On Deck pipeline is off by default since 2026-11-26 (the Stress
                # Dip-Buyer replaced it) -- no monitoring, backfill, AI dip pricing or
                # promotions. The win-rate refresh and sell post-mortems above still run.
                if not self._on_deck_pipeline_enabled():
                    continue

                # Free price-based On Deck re-eligibility check (2026-07-29) -- runs before
                # backfill so a ticker that clears its breakout this same tick can
                # immediately participate in backfill/persist-check again, rather than
                # waiting a full extra 60s cycle. See _check_price_based_unblocks.
                await self._check_price_based_unblocks()

                # Runs even when near_miss_candidates is empty (2026-07-23) -- that's exactly
                # the scenario backfill exists for; placed BEFORE the emptiness check below so
                # it isn't skipped. See _backfill_on_deck_from_on_shore's own docstring.
                await self._backfill_on_deck_from_on_shore()
                if not self.near_miss_candidates:
                    continue

                base_rr = self.config["research"]["min_risk_reward_ratio"]
                min_conviction = self.config["research"]["min_conviction_score"]
                rr_step = self.config["research"].get("on_deck_rr_conviction_step", 0.1)
                rr_floor = self.config["research"].get("on_deck_rr_floor", 1.5)
                # Whole-percentage units (e.g. 5.0 for 5%), matching the convention every
                # other consumer of stop_loss_pct/_derive_stop_pct uses (see
                # /api/today-scan-rejects' identical `stop_pct / 100` at point of use below) —
                # NOT divided by 100 here. Previously divided here, which silently corrupted
                # every R/R calculation whenever a real per-candidate nm["stop_loss_pct"]
                # (whole-percentage) overrode this default via the .get() below, producing a
                # deeply negative stop price and a near-zero R/R that always failed the gate.
                default_stop_pct = self.config["take_profit"]["stop_loss_pct"]
                history_window_secs = self.config["research"].get("on_deck_history_days", 30) * 86400
                now_ts = datetime.now().timestamp()
                floor_margin = self.config["research"].get("on_deck_rr_floor_margin")
                to_promote: list[tuple[str, float]] = []
                to_evict_stale: list[str] = []
                to_evict_rr_floor: list[tuple[str, float, float]] = []
                to_evict_above_gate: list[tuple[str, float, float, str]] = []

                # Concurrent quote fetch (2026-08-24, GitHub #94) -- each candidate's
                # quote is independent I/O; fetching them one at a time serially paid
                # roughly N * (per-quote latency) of unnecessary wall-clock time every
                # 60s tick, directly delaying how quickly this tick's promotion/eviction
                # decisions could act on fresh prices. Scoped strictly to the fetch
                # itself -- the rest of each candidate's processing below (including a
                # real, conditional Claude call for an above-gate candidate) stays
                # exactly as sequential as before; parallelizing the whole loop body
                # would have meant firing many concurrent Claude calls per tick instead
                # of one at a time, a real, unintended cost-control regression this
                # codebase has repeatedly guarded against elsewhere.
                candidate_tickers = []
                for t in list(self.near_miss_candidates.keys()):
                    if t in self.portfolio.positions:
                        self.near_miss_candidates.pop(t, None)
                    else:
                        candidate_tickers.append(t)
                quotes = await asyncio.gather(
                    *(self.market_data.get_quote(t) for t in candidate_tickers),
                    return_exceptions=True)
                quotes_by_ticker = dict(zip(candidate_tickers, quotes))

                for ticker in candidate_tickers:
                    nm = self.near_miss_candidates.get(ticker)
                    if nm is None:
                        continue
                    quote = quotes_by_ticker.get(ticker)
                    if isinstance(quote, Exception):
                        logger.debug("%s: near-miss price fetch failed: %s", ticker, quote)
                        continue
                    price = quote.price
                    if price <= 0:
                        continue

                    prev_price = nm.get("last_price")
                    nm["price_history"].append((now_ts, price))
                    # price_history is kept in full forever now (changed 2026-07-18, per
                    # explicit request — "don't delete data when it becomes older than 30,
                    # we want to keep it all") — nothing is ever trimmed from the stored
                    # list, so the chart shows the candidate's complete history for as long
                    # as it's stayed on On Deck. The on_deck_history_days window still
                    # matters for the BUY-TRIGGER decision specifically (see the windowed
                    # slice built just before the dip_summary() call below) — a months-old
                    # low shouldn't keep anchoring a real buy decision long after it's
                    # stopped being a relevant reference point, even though it's still worth
                    # keeping around to look at. Storage growth is accepted knowingly: ~390
                    # points/trading day kept indefinitely is roughly 2-3MB/year per
                    # candidate — real but trivial at the scale of a handful of On Deck
                    # candidates at a time, especially since most are bought or removed
                    # within days/weeks rather than staying on the list for years.
                    nm["last_price"] = price

                    # Direction + consecutive-tick streak — same up/down arrow concept as
                    # positions' price_direction, plus a streak count so the dashboard can
                    # show visual momentum building toward the 2-tick uptick confirmation.
                    if prev_price is not None and prev_price > 0 and price != prev_price:
                        new_direction = "up" if price > prev_price else "down"
                        nm["streak"] = (nm.get("streak", 0) + 1
                                         if new_direction == nm.get("direction") else 1)
                        nm["direction"] = new_direction
                        # Rolling window of recent tick directions (2026-07-21) — backs the
                        # no-dip up-tick-count trigger below, a second, independent measure
                        # from the streak above: "how many of the last N changes were up"
                        # rather than "how many in a row right now." A single down-tick barely
                        # moves this count the way it fully resets the streak, so it catches a
                        # steady, low-volatility grind that never produces a long same-direction
                        # streak or a large % price move, without needing either of those.
                        up_ratio_window = self.config["research"].get("on_deck_up_ratio_window", 10)
                        recent = nm.setdefault("recent_directions", [])
                        recent.append(new_direction)
                        if len(recent) > up_ratio_window:
                            del recent[:len(recent) - up_ratio_window]

                    # Per-candidate stop %, not the one global config value (2026-07-18) —
                    # derived once from Claude's own stop_loss recommendation at analysis
                    # time (see _candidate_entry/_persist_on_result), since the real order
                    # this candidate would eventually place uses report.stop_loss directly,
                    # not a flat mechanical percentage. Still trailed live off the current
                    # price every tick (not held as a fixed dollar stop) for the same
                    # stability reason the mechanical version always was: a fixed absolute
                    # stop would make (price - stop) shrink toward zero as price approaches
                    # it, causing R/R to blow up or go negative for the wrong reason. Falls
                    # back to the global default for any candidate that predates this field.
                    stop_pct = nm.get("stop_loss_pct", default_stop_pct)
                    stop = round(price * (1 - stop_pct / 100), 2)
                    fair_value = nm["fair_value_estimate"]
                    risk = price - stop
                    if risk > 0 and fair_value > 0:
                        atr_pct = nm.get("atr_pct", 0.0)
                        rr = compute_bounded_rr(
                            risk, fair_value - price, atr_pct,
                            self.config["research"].get("stop_atr_min_mult", 1.0),
                            self.config["research"].get("reward_atr_max_mult", 6.0),
                            price,
                        )
                    else:
                        rr = -999.0
                    nm["rr"] = rr
                    nm["stop_loss"] = stop
                    # Conviction-scaled gate (2026-07-18), not one flat number for every
                    # stock — see _required_rr's docstring. Stored on the candidate so the
                    # dashboard can show exactly what threshold this specific stock actually
                    # needs to clear, not the flat config base value.
                    min_rr = _required_rr(nm["conviction_score"], min_conviction, base_rr, rr_step, rr_floor)
                    nm["required_rr"] = min_rr

                    # Continuous, free R/R-floor eviction (2026-08-10, owner request) — this
                    # loop already recomputes live R/R every 60s tick for free (no Claude
                    # call, just the quote already fetched above), but until now only the
                    # twice-daily persist-check swept out a candidate whose R/R had fallen
                    # below its own floor; between those sweeps a candidate could sit on the
                    # dashboard for hours showing a badly stale, well-below-floor number
                    # (confirmed live: COF/COP/CVX all sitting at R/R 1.0-1.2 against a
                    # ~1.6-1.7 floor mid-morning, hours before the next scheduled sweep would
                    # have caught them). Deferred into to_evict_rr_floor and processed after
                    # the loop, same reason to_promote/to_evict_stale are — avoid mutating
                    # near_miss_candidates while other tickers are still being processed in
                    # this same pass. Uses the identical _on_deck_rr_floor_not_met check the
                    # persist-check sweep already uses, just evaluated far more often since
                    # it costs nothing extra to run.
                    if _on_deck_rr_floor_not_met(rr, min_rr, floor_margin):
                        to_evict_rr_floor.append((ticker, rr, min_rr))
                        continue

                    if rr < min_rr:
                        continue

                    # Continuous above-gate AI re-judgment (2026-08-18, owner request) --
                    # mirrors the persist-check retention sweep's own above-gate check
                    # (_on_deck_ai_gate_above_gate) below, just running every tick instead of
                    # only 2x/day. Cooldown-gated (on_deck_above_gate_recheck_cooldown_minutes),
                    # unlike the floor-side eviction above -- this one IS a real, billed Claude
                    # call, so re-firing it every single tick for a candidate that just sits
                    # above gate for hours would be real, avoidable spend for a judgment that
                    # barely changes tick to tick. A "still good" verdict (or a not-yet-due
                    # cooldown) falls through to the entry-price trigger logic below exactly as
                    # before -- this only ever short-circuits the loop on eviction.
                    #
                    # Also checks _on_deck_backfill_above_gate_cooldown, not just this path's
                    # own dict (fixed 2026-08-18, cost audit) -- this path and the On Shore
                    # backfill path (_try_add_inner below) ask the identical real question
                    # ("is this candidate, now above its own gate, still a good buy") but
                    # previously tracked their cooldowns in two entirely separate dicts. If
                    # this loop evicted a candidate for being above gate, it could land back
                    # on On Shore and get immediately re-asked the same just-answered question
                    # through the backfill path's own cooldown, which had no record of this
                    # loop's very recent ask. Now stores a cooldown-UNTIL timestamp in
                    # tz-aware ET (self._now_et()), matching the backfill dict's own
                    # representation, instead of the previous naive-local "last checked" time
                    # -- comparing a naive and a tz-aware datetime directly raises TypeError,
                    # so unifying the representation was required to safely check both dicts
                    # together, not just a style preference.
                    if _on_deck_rr_above_gate(rr, min_rr):
                        cooldown_min = self.config["research"].get(
                            "on_deck_above_gate_recheck_cooldown_minutes", 30)
                        now_et = self._now_et()
                        # 2026-08-27, owner request -- no cash above the reserve floor means
                        # there's nothing to promote this candidate INTO regardless of the
                        # verdict, so skip the real Claude call the same way an active
                        # cooldown already does (no eviction, no new cooldown set -- once
                        # cash frees up this re-checks on the very next tick rather than
                        # waiting out a stale cooldown window).
                        due = not (
                            self._no_buying_capacity()
                            or self._market_pause_active()
                            or _on_deck_cooldown_active(self._on_deck_above_gate_cooldown, ticker, now_et)
                            or _on_deck_cooldown_active(
                                self._on_deck_backfill_above_gate_cooldown, ticker, now_et))
                        if due:
                            self._on_deck_above_gate_cooldown[ticker] = now_et + timedelta(minutes=cooldown_min)
                            still_good_buy, reasoning = await self._on_deck_ai_gate_above_gate(
                                ticker=ticker, company_name=nm.get("company_name", ""),
                                thesis=nm.get("thesis", ""), price=price,
                                fair_value_estimate=nm["fair_value_estimate"], stop_loss=stop,
                                rr=rr, required_rr=min_rr, conviction_score=nm["conviction_score"],
                                fail_default=True,
                            )
                            # Re-fetch guard (same pattern as _compute_ai_dip_entry and the
                            # persist-check sweep's own above-gate check): a concurrent
                            # promotion/removal could have popped this candidate while the
                            # real Claude call above was in flight.
                            if ticker not in self.near_miss_candidates:
                                continue
                            if not still_good_buy:
                                to_evict_above_gate.append((ticker, rr, min_rr, reasoning))
                                continue

                    # Entry-price check (2026-07-18) — see this method's docstring for the
                    # full "retracement" vs "ai" design. Both modes start from the same shared
                    # peak/low/depth math (dip_summary, src/research/rr_curve.py) rather than a
                    # second copy of it — that same function backs the card-level "here's
                    # what's happening" summary in /api/near-miss, and a second inline copy
                    # here would risk the two drifting out of sync with each other over future
                    # edits.
                    retracement_pct = self.config["research"].get("on_deck_retracement_pct", 20.0)
                    # Windowed slice, not the full (now-permanent) price_history — the buy
                    # decision should only look as far back as on_deck_history_days, even
                    # though the stored history itself is kept forever for display. Built
                    # fresh each tick, never mutates nm["price_history"] itself.
                    windowed_history = [p for p in nm["price_history"] if p[0] >= now_ts - history_window_secs]
                    dip = dip_summary(windowed_history, retracement_pct)
                    if dip is None:
                        # No measurable peak-to-low dip in this window -- the candidate has
                        # simply been trending the whole time, with no pullback to confirm a
                        # recovery from. Second, independent trigger (2026-07-21, user-approved
                        # after reviewing VLY's case): R/R already enforces "don't overpay" on
                        # its own (measured against fair_value_estimate regardless of
                        # dip/no-dip), so the dip-recovery path's real extra job -- confirming
                        # price has actually stopped falling before buying -- has nothing to
                        # add for a stock that's already been rising the whole time it's been
                        # tracked. A large enough % gain off the window's own low is treated as
                        # a real sustained-uptrend signal here.
                        #
                        # Measured as a % gain, not a consecutive-uptick streak (same-day
                        # revision, 2026-07-21) -- a streak-based version was tried first and
                        # rejected: a single down tick resets a streak counter to zero
                        # regardless of how strong the trend was building beforehand (e.g. 9
                        # straight up-ticks, one down, then 8 more up only reaches streak 8,
                        # never re-crossing a 10-tick bar), which punishes ordinary noise as
                        # harshly as a real reversal. % gain off the window low doesn't have
                        # this problem -- one noisy down tick barely moves the number, so
                        # genuine sustained progress isn't wiped out by it.
                        pct_gain_ok = False
                        low_entry = min(windowed_history, key=lambda p: p[1], default=None)
                        # Staleness guard (2026-07-29, IVZ incident) -- reuses
                        # _dip_low_too_stale, originally the mechanical retracement mode's
                        # own fix for the identical flaw (RRC/OVV, 2026-07-28): measuring
                        # "gain" off the single lowest price anywhere in the full 30-day
                        # window, with no check on how old that low actually is, lets a
                        # stock that's been genuinely declining for days still pass this
                        # check just because it hasn't yet fallen all the way back down to
                        # some much older low from weeks ago. Confirmed live: IVZ bought
                        # while still in a real multi-day decline (a Dip Recovery attempt
                        # for it had failed 2 days earlier) because today's price was still
                        # above a stale 30-day window low.
                        if (low_entry is not None
                                and not _dip_low_too_stale(
                                    low_entry[0], now_ts,
                                    self.config["research"].get("on_deck_max_dip_low_age_days", 14.0))):
                            window_low = low_entry[1]
                            if window_low > 0:
                                pct_gain = (price - window_low) / window_low * 100
                                # Stored on the candidate (not just a local variable) so a
                                # snapshot popped for this attempt carries the exact value that
                                # triggered it — the finally block below needs it to record
                                # no_dip_failed_at_pct_gain on a failed attempt.
                                nm["no_dip_pct_gain"] = round(pct_gain, 2)
                                no_dip_pct_gain = self.config["research"].get("on_deck_no_dip_pct_gain", 10.0)
                                # Dedup mirrors the dip-path's promotion_failed_low: retry only once
                                # price has risen further past whatever gain the last failed
                                # attempt saw (real new information), not just because the gain is
                                # still sitting at the same already-tried level.
                                pct_gain_ok = (pct_gain >= no_dip_pct_gain
                                               and pct_gain > nm.get("no_dip_failed_at_pct_gain", 0.0))

                        # Second, independent no-dip trigger (2026-07-21, user's own design):
                        # a raw count of upticks out of the last N changes, e.g. 7 out of a
                        # window of 10 — catches a steady, low-volatility grind that may never
                        # rack up a large % price gain (the trigger above) but is still a real,
                        # confirmed uptrend by this different measure. Either trigger alone is
                        # sufficient; both are independently useful for different price shapes.
                        up_ratio_ok = False
                        recent = nm.get("recent_directions", [])
                        up_ratio_window = self.config["research"].get("on_deck_up_ratio_window", 10)
                        if len(recent) >= up_ratio_window:
                            up_count = sum(1 for d in recent if d == "up")
                            nm["no_dip_up_count"] = up_count
                            up_ticks_needed = self.config["research"].get("on_deck_up_ticks_needed", 7)
                            up_ratio_ok = (up_count >= up_ticks_needed
                                           and up_count > nm.get("no_dip_failed_at_up_count", 0))

                        if pct_gain_ok or up_ratio_ok:
                            to_promote.append((ticker, None))
                        continue

                    # Don't re-attempt promotion for a dip that already had a failed attempt
                    # (2026-07-20) — the trigger condition below (price vs a stored entry
                    # level) has nothing to do with WHY a promotion actually fails (conviction,
                    # signal, R/R on fresh data) — only price. Retrying purely because price is
                    # still elevated would re-run the same fresh Claude check against a
                    # situation that hasn't meaningfully changed, indefinitely. Cleared the
                    # moment either a genuinely new (deeper) low forms, OR price has recovered
                    # meaningfully further past the level where the last attempt failed
                    # (2026-07-23 — see _dip_recovery_dedup_cleared for why a plain equality
                    # check on the low alone left a recovering candidate stuck for hours), or
                    # the next scheduled persist-check refreshes conviction and resets the
                    # AI-entry state anyway (see _persist_on_result).
                    recovery_retry_pct = self.config["research"].get("on_deck_recovery_retry_pct", 2.0)
                    if not _dip_recovery_dedup_cleared(
                            nm.get("promotion_failed_low"), dip["low"],
                            nm.get("promotion_failed_at_price"), price, recovery_retry_pct):
                        continue

                    entry_mode = self.config["research"].get("on_deck_entry_mode", "ai")
                    if entry_mode == "ai":
                        # Fire a one-time recommendation once a real recovery off the low is
                        # visible (2+ consecutive upticks) and there isn't already a current
                        # one for THIS dip low (a MEANINGFULLY deeper low invalidates any
                        # prior recommendation, since it was reasoned from a now-outdated
                        # bottom -- see _dip_low_changed_meaningfully for why this isn't a
                        # plain != comparison: on_deck_ai_entry_low_refresh_pct filters out
                        # ordinary noise-level drift in the tracked low so it doesn't burn a
                        # real Claude call for essentially the same answer every cycle).
                        refresh_pct = self.config["research"].get(
                            "on_deck_ai_entry_low_refresh_pct", 1.0)
                        low_changed = _dip_low_changed_meaningfully(
                            nm.get("ai_entry_low_ref"), dip["low"], refresh_pct)
                        # Skip re-asking Claude about a low it has already judged
                        # genuinely stale (2026-07-31, BRO repeat-decline incident) --
                        # see _save_on_deck_stale_dip_low's docstring. The in-memory
                        # ai_entry_low_ref guard above is wiped the moment a real stale
                        # verdict's auto-eviction removes this candidate's whole
                        # near_miss_candidates entry, so it can't protect against a
                        # repeat ask once the candidate is restored -- this separate,
                        # never-auto-cleared store is what actually survives that cycle.
                        # A low still within refresh_pct of the one Claude already
                        # declined is treated as still-stale for free, mirroring exactly
                        # what a real repeat call would have said. Two-sided match
                        # (fixed 2026-08-31, full-codebase review) -- see
                        # _stale_low_still_matches: the old one-sided
                        # _dip_low_changed_meaningfully reuse treated a genuinely NEW,
                        # higher dip formed after the stock rose as "still the same
                        # stale low," permanently locking out the dip-recovery path.
                        remembered_stale_low = self.on_deck_stale_dip_low.get(ticker)
                        still_known_stale = _stale_low_still_matches(
                            remembered_stale_low, dip["low"], refresh_pct)
                        if still_known_stale:
                            to_evict_stale.append(ticker)
                            continue
                        if (nm.get("direction") == "up" and nm.get("streak", 0) >= 2
                                and not nm.get("ai_entry_pending")
                                and low_changed
                                and not self._past_auto_buy_cutoff()
                                and not self._no_buying_capacity()
                                and not self._market_pause_active()):
                            # 2026-08-27, owner request -- same reasoning as the cutoff
                            # gate just above: no cash above the reserve floor means
                            # there's nothing to buy into regardless of what price this
                            # call would recommend, so skip it the same way. Also
                            # deliberately does not set ai_entry_pending -- see below.
                            #
                            # 2026-08-27, MGY incident -- owner caught this live: a real
                            # dip-entry price recommendation fired at 3:42 PM ET, a full
                            # 12 minutes past the 3:30 PM auto-buy cutoff, pricing an
                            # entry for a buy that could never happen that day (the
                            # buy-trigger check right after it was already correctly
                            # blocked). This call's entire purpose is enabling an
                            # imminent buy attempt, so once that's impossible today,
                            # spending it is pure waste -- see _past_auto_buy_cutoff's
                            # own docstring. Deliberately does NOT set ai_entry_pending
                            # or otherwise touch this candidate's state when skipped for
                            # this reason -- it's simply not attempted yet, so the exact
                            # same real recovery pattern is picked up fresh tomorrow
                            # (or immediately if the loop notices before cutoff on a
                            # later, faster tick some other day).
                            nm["ai_entry_pending"] = True
                            asyncio.create_task(self._compute_ai_dip_entry(ticker))
                        if low_changed or nm.get("ai_entry_price") is None:
                            continue  # no current AI recommendation for this dip yet
                        # Must genuinely rise UP THROUGH the entry, not merely already sit at
                        # or above it (2026-07-28, DV incident) -- see _ai_entry_trigger's
                        # docstring for the full incident writeup, including the 2026-08-04
                        # arm_band_pct addition that widens "below" to "within this % above."
                        arm_band_pct = self.config["research"].get("on_deck_ai_entry_arm_band_pct", 2.0)
                        should_promote, nm["ai_entry_seen_below"] = _ai_entry_trigger(
                            price, nm["ai_entry_price"], nm.get("ai_entry_seen_below", False), arm_band_pct)
                        if not should_promote:
                            continue  # hasn't genuinely reached the AI-recommended entry yet
                    else:
                        # Mechanical mode has no Claude call to judge staleness the way "ai"
                        # mode now does (2026-07-28, RRC/OVV incident) -- a hardcoded recency
                        # floor on the low itself is the only fix available here. See
                        # _dip_low_too_stale's docstring.
                        max_low_age_days = self.config["research"].get(
                            "on_deck_max_dip_low_age_days", 14.0)
                        if _dip_low_too_stale(dip["low_t"], now_ts, max_low_age_days):
                            continue  # low is too old to represent a genuine, current dip
                        if price < dip["retracement_target"]:
                            continue  # hasn't retraced enough of the dip yet

                    to_promote.append((ticker, dip["low"]))

                # Market buy pause (2026-11-21) -- nothing is popped and no attempt starts, so
                # no card gets dedup markers: a dip that forms during a pause is still there
                # to buy when the pause clears (see _market_pause_active).
                if to_promote and self._market_pause_active():
                    to_promote = []

                for ticker, dip_low in to_promote:
                    nm_snapshot = self.near_miss_candidates.pop(ticker, None)
                    asyncio.create_task(
                        self._attempt_near_miss_promotion(ticker, nm_snapshot, dip_low))

                if to_promote:
                    # Keep the persisted cache in sync so a restart right after a promotion
                    # doesn't resurrect a ticker that's already been bought (or attempted).
                    asyncio.create_task(
                        asyncio.to_thread(_save_on_deck_cache, dict(self.near_miss_candidates)))

                # Continuous R/R-floor eviction (2026-08-10) -- deferred out of the main loop
                # above for the same reason to_promote/to_evict_stale are: avoid mutating
                # near_miss_candidates while other tickers are still being read from it in
                # this same pass. Mirrors the persist-check sweep's own eviction message
                # exactly (same wording, same "warning" level) so the two are indistinguishable
                # in the log except for how quickly each one can catch a given candidate.
                for ticker, rr_val, required_rr in to_evict_rr_floor:
                    self._evict_on_deck_automatic(
                        ticker,
                        f"Removed from On Deck — R/R {rr_val:.2f} below min R/R floor "
                        f"({required_rr + floor_margin:.2f}, its own gate {required_rr:.2f} "
                        f"+ {floor_margin:.2f} margin)")
                if to_evict_rr_floor:
                    asyncio.create_task(
                        asyncio.to_thread(_save_on_deck_cache, dict(self.near_miss_candidates)))

                # Continuous above-gate AI eviction (2026-08-18) -- deferred out of the main
                # loop above for the same reason every other eviction/promotion list here is:
                # avoid mutating near_miss_candidates while other tickers are still being read
                # from it in this same pass. Mirrors the persist-check sweep's own above-gate
                # eviction message exactly (same wording, same "warning" level).
                for ticker, rr_val, required_rr, reasoning in to_evict_above_gate:
                    # 2026-08-26, MGY incident -- record this decline in the same
                    # memory _backfill_on_deck_from_on_shore's own free-gate checks
                    # against, so that mechanism can't immediately re-add a candidate
                    # this continuous above-gate sweep just evicted for the identical
                    # "R/R is mechanically inflated" reason. Confirmed live: MGY was
                    # evicted here, then re-added by the backfill's free gate 14
                    # minutes later (its cached numbers still looked buyable, since
                    # this eviction's own verdict was invisible to that dict), costing
                    # a real backfill call + a real auto-deep-dive call for a candidate
                    # that had just been judged not worth holding.
                    self._on_deck_backfill_declined_at_rr[ticker] = rr_val
                    self._evict_on_deck_automatic(
                        ticker,
                        f"Removed from On Deck — R/R {rr_val:.2f} above its own gate "
                        f"({required_rr:.2f}), AI judged it's no longer a good buy: "
                        f"{reasoning}")
                if to_evict_above_gate:
                    asyncio.create_task(
                        asyncio.to_thread(_save_on_deck_cache, dict(self.near_miss_candidates)))

                # Free re-eviction of a candidate still sitting on a previously-declined
                # stale low (2026-07-31) -- same consequence a real repeat Claude call
                # would have produced, without spending it. Deferred out of the main loop
                # above, same reason to_promote is: avoid mutating near_miss_candidates
                # (remove_on_deck_candidate pops it) while iterating over it.
                block_days = self.config["research"].get("on_deck_ai_stale_decline_block_days", 1)
                for ticker in to_evict_stale:
                    asyncio.create_task(self.remove_on_deck_candidate(
                        ticker, permanent=False, days=block_days,
                        note="Still the same previously-declined stale dip low — skipped re-asking AI",
                        initiated_by="ai",
                    ))
            except Exception as e:
                logger.error("near_miss_monitor_loop error: %s", e)

    async def _compute_ai_dip_entry(self, ticker: str) -> None:
        """Fires once near_miss_monitor_loop sees a real dip that's started recovering (2+
        consecutive upticks off the low) when research.on_deck_entry_mode == "ai" — gives
        Claude the actual observed peak/low/current price and asks for a recommended entry,
        rather than asking it to predict a pullback level before any dip has happened (it
        can't meaningfully do that with no real price action to reason about yet — see the
        2026-07-18 discussion in CLAUDE.md). Runs as a background task, not awaited by the
        monitor loop itself, so one in-flight Claude call never blocks that loop's 60s tick
        for every other candidate."""
        nm = self.near_miss_candidates.get(ticker)
        if nm is None:
            return
        try:
            # Market buy pause (2026-11-21) -- in case this was spawned the tick before the
            # pause turned on. Inside the try on purpose: the finally below clears the
            # ai_entry_pending flag the spawner set, so the card can get a fresh call later.
            if self._market_pause_active():
                return
            retracement_pct = self.config["research"].get("on_deck_retracement_pct", 20.0)
            # Same windowed slice near_miss_monitor_loop's trigger check uses (not the full,
            # now-permanent price_history) — this call only ever fires because that check
            # already found a windowed dip, so it must agree on the same peak/low here.
            history_window_secs = self.config["research"].get("on_deck_history_days", 30) * 86400
            now_ts = datetime.now().timestamp()
            windowed_history = [p for p in nm["price_history"] if p[0] >= now_ts - history_window_secs]
            dip = dip_summary(windowed_history, retracement_pct)
            if dip is None:
                return
            # How long ago the peak/low actually happened (2026-07-28, RRC/OVV incident) --
            # lets Claude judge for itself whether this is a genuine, current dip or just
            # wherever a long trend happened to start, instead of the old prompt's three
            # bare prices with no sense of time at all. See recommend_dip_entry's docstring
            # for the full incident writeup.
            peak_days_ago = (now_ts - dip["peak_t"]) / 86400
            low_days_ago = (now_ts - dip["low_t"]) / 86400
            # Market cap (2026-08-04) -- lets the staleness judgment below calibrate by
            # company size instead of applying one generic day-cutoff instinct to every
            # stock. Best-effort: a fetch failure just omits the context, same as an
            # unknown/zero market cap already does inside recommend_dip_entry itself.
            try:
                market_cap = (await self.research_engine.market_data.get_financials(ticker)).market_cap
            except Exception:
                market_cap = None
            result = await self.research_engine.recommend_dip_entry(
                ticker, nm.get("company_name", ticker), nm.get("thesis", ""),
                nm.get("fair_value_estimate", 0.0), dip["peak"], dip["low"],
                nm.get("last_price", 0.0), peak_days_ago, low_days_ago, market_cap,
            )
            # Re-fetch: the candidate may have been bought, manually removed, or re-analyzed
            # (resetting these same fields) while this call was in flight.
            nm = self.near_miss_candidates.get(ticker)
            if nm is None:
                return
            if result is None:
                entry = self.add_ai_log(ticker, "ON_DECK",
                    "AI dip-entry recommendation unavailable — will retry on next confirmed uptick",
                    "warning")
                await self.broadcast({"type": "ai_log", "entry": entry})
                return
            entry_price, reasoning, stale = result
            if entry_price is None:
                # Claude explicitly declined -- a real, reasoned "no" (stale low, not a
                # genuine current uptrend), not a failure. Record ai_entry_low_ref anyway so
                # _dip_low_changed_meaningfully doesn't treat the still-missing ai_entry_price
                # as "no recommendation exists yet" and immediately re-fire a fresh (billed)
                # call on the very next tick for the exact same low -- same wasteful-refire
                # class of bug already fixed once for this feature (see that function's
                # ALLY docstring). ai_entry_price deliberately stays unset, which keeps the
                # promotion trigger's own "no current AI recommendation" check blocking a
                # buy on this dip, same as an outright failure would.
                nm["ai_entry_low_ref"] = dip["low"]
                entry = self.add_ai_log(ticker, "ON_DECK",
                    f"AI declined this entry — {reasoning}", "warning")
                await self.broadcast({"type": "ai_log", "entry": entry})
                if stale:
                    # Genuinely stale reference point (2026-07-30, user request: a
                    # candidate AI keeps declining on the same old, never-going-to-be-
                    # fresh-again low was supposed to give way to a fresh candidate, not
                    # sit on On Deck taking up a slot indefinitely -- confirmed live for
                    # OKE/OVV, both declining daily on a ~29-day-old already-recovered
                    # low with no automatic consequence). This is Claude's own judgment
                    # (recommend_dip_entry's "stale" field), not a hardcoded proxy --
                    # consistent with this project's standing preference for trusting
                    # real AI judgment over mechanical rules (see CLAUDE.md). Reuses the
                    # exact same manual ✕-button mechanism (remove_on_deck_candidate) --
                    # same free price-based auto-restore if price genuinely breaks out
                    # later, same persisted note -- just triggered automatically instead
                    # of requiring the user to notice and click it themselves. A decline
                    # that's merely "too early" (stale=False) is deliberately left alone;
                    # that candidate is still legitimately developing and this whole
                    # monitoring loop exists to keep watching it.
                    # Persist the declined low separately from the block itself
                    # (2026-07-31, BRO repeat-decline incident) -- the removal below
                    # deletes this candidate's whole near_miss_candidates entry,
                    # including ai_entry_low_ref just set above, so THAT guard can't
                    # survive to protect against a repeat ask once this ticker is
                    # restored. See _save_on_deck_stale_dip_low's docstring.
                    self.on_deck_stale_dip_low[ticker] = dip["low"]
                    asyncio.create_task(asyncio.to_thread(
                        _save_on_deck_stale_dip_low, dict(self.on_deck_stale_dip_low)))
                    block_days = self.config["research"].get(
                        "on_deck_ai_stale_decline_block_days", 1)
                    await self.remove_on_deck_candidate(
                        ticker, permanent=False, days=block_days,
                        note=f"AI auto-removed (stale dip): {reasoning}",
                        initiated_by="ai",
                    )
                    return
                asyncio.create_task(
                    asyncio.to_thread(_save_on_deck_cache, dict(self.near_miss_candidates)))
                return
            nm["ai_entry_price"] = entry_price
            nm["ai_entry_low_ref"] = dip["low"]
            nm["ai_entry_reasoning"] = reasoning
            # A fresh, valid (non-stale) recommendation supersedes any earlier stale
            # verdict remembered for this ticker (2026-07-31) -- the situation has
            # genuinely moved past whatever old low that memory was protecting against.
            if self.on_deck_stale_dip_low.pop(ticker, None) is not None:
                asyncio.create_task(asyncio.to_thread(
                    _save_on_deck_stale_dip_low, dict(self.on_deck_stale_dip_low)))
            # Whether the promotion trigger already starts "armed" (2026-07-28, DV incident)
            # -- Claude is asked for a good entry PRICE, not necessarily one above the
            # current price; it commonly recommends a support level BELOW where price has
            # already recovered to (DV: recommended $10.65 with price already at $11.27).
            # The trigger below requires a genuine rise up through ai_entry_price, so if
            # current price is already at/above the recommendation, that hasn't happened yet
            # -- starts unarmed, requiring a real pullback back below entry first. Only
            # starts pre-armed when price is already below the recommendation, matching the
            # ordinary "waiting for it to rise" case this feature was originally designed for.
            # arm_band_pct (2026-08-04) widens "below" to "within this % above" -- see
            # _ai_entry_initially_armed/_ai_entry_trigger's docstrings for the full reasoning.
            arm_band_pct = self.config["research"].get("on_deck_ai_entry_arm_band_pct", 2.0)
            nm["ai_entry_seen_below"] = _ai_entry_initially_armed(
                nm.get("last_price", 0.0), entry_price, arm_band_pct)
            entry = self.add_ai_log(ticker, "ON_DECK",
                f"AI recommended entry ${entry_price:.2f} — {reasoning}", "neutral")
            await self.broadcast({"type": "ai_log", "entry": entry})
            asyncio.create_task(
                asyncio.to_thread(_save_on_deck_cache, dict(self.near_miss_candidates)))
        finally:
            nm2 = self.near_miss_candidates.get(ticker)
            if nm2 is not None:
                nm2["ai_entry_pending"] = False

    def _record_promotion_attempt(
        self, ticker: str, dip_low: float | None, outcome: str,
        conviction: float | None = None, rr: float | None = None, price: float | None = None,
    ) -> None:
        """One entry per real _attempt_near_miss_promotion call, win or lose (2026-07-21).
        Fire-and-forget cache save, same pattern as every other small JSON cache in this
        file. Capped at 100 (most-recent-first) -- this is a diagnostic log, not a permanent
        trading record (that's trade_history), so unbounded growth isn't worth guarding
        against with anything fancier than a simple cap."""
        entry = {
            "ticker": ticker,
            "timestamp": self._now_et().isoformat(),
            "trigger": "Dip Recovery" if dip_low is not None else "No-Dip Uptrend",
            "outcome": outcome,
            "conviction": conviction,
            "rr": round(rr, 2) if rr is not None else None,
            "price": round(price, 2) if price is not None else None,
        }
        self.promotion_attempts.insert(0, entry)
        del self.promotion_attempts[100:]
        asyncio.create_task(
            asyncio.to_thread(_save_promotion_attempts, list(self.promotion_attempts)))
        asyncio.create_task(
            self.broadcast({"type": "promotion_attempt", "entry": entry}))

    def _cash_reserve_insufficient(self, position_size: float, available_cash: float) -> bool:
        """True if `available_cash` minus this candidate's `position_size` would leave
        less than the configured `min_cash_reserve_pct` floor. Shared by
        _attempt_near_miss_promotion's cheap pre-check (cached nm_snapshot price/stop,
        raw self.portfolio.cash) and its later authoritative check (fresh re-analysis
        price/stop, self.portfolio.cash netted against self._reserved_cash inside the
        promotion-cash lock -- see GitHub #44) (2026-08-24, GitHub #92) -- these two
        call sites used to write out this exact reserve-floor formula independently,
        ~200 lines apart, risking a future tweak (e.g. adding a safety buffer) landing
        on only one copy. `position_size` is passed in rather than computed here so
        neither call site's own `calculate_position_size` call (needed independently
        at the authoritative site, for the position-too-small gate before this check
        even runs) gets duplicated or reordered. Pure comparison, no side effects --
        `available_cash` is each caller's own responsibility to net against
        self._reserved_cash where that matters."""
        required_reserve = self.portfolio.total_value * (
            self.config["risk_management"]["min_cash_reserve_pct"] / 100)
        return available_cash - position_size < required_reserve

    def _scan_conflict(self) -> str | None:
        """The single mutual-exclusion check across the three universe-scan paths
        (2026-09-01, full-codebase review) -- returns a human-readable "X is already
        running" message, or None when it's safe to start a scan.

        The three-flag test was previously written out inline at four sites (the
        auto_scan_loop pre-open and midday checks, /api/trigger-batch-scan and
        /api/trigger-midday-rescan), each with its own near-identical refusals. That is
        the project's proven drift shape: the scheduled pre-open batch was originally
        the one unguarded third path (a real double-scan that exhausted NewsAPI's
        free-tier limit), and the 2026-08-31 fix had to add the third flag at every site
        separately. A fourth scan type would have meant editing four places again.
        Adding a flag here now covers every caller at once."""
        if self._full_scan_in_progress:
            return "A full scan is already in progress"
        if self._midday_rescan_in_progress:
            return "A mid-day re-scan is already in progress"
        if self._pre_open_batch_in_progress:
            return "The scheduled pre-open scan is still running"
        return None

    def _pending_buy_commitment(self) -> float:
        """Dollars committed to buy orders that the broker has accepted but whose cash
        hasn't hit portfolio.cash yet -- see _pending_buy_reservations in __init__.
        Pure read: an entry stops counting once its position exists (add_position has
        now really debited the cash, so counting it again would double-charge) or once
        it ages past the TTL (a queued order that never filled must not strand cash
        indefinitely). The actual dict cleanup is _prune_pending_buy_reservations',
        run from position_update_loop, so this stays free of side effects."""
        if not self._pending_buy_reservations:
            return 0.0
        now = self._now_et()
        total = 0.0
        for tkr, res in self._pending_buy_reservations.items():
            if tkr in self.portfolio.positions:
                continue
            if (now - res["at"]).total_seconds() > _PENDING_BUY_RESERVATION_TTL_SECONDS:
                continue
            total += res["amount"]
        return total

    def _available_cash(self) -> float:
        """The single answer to "how much cash can a new buy actually use" -- live cash
        minus both in-flight promotion reservations and accepted-but-unsettled buys.
        Every buy path's cash gate reads this so no two paths can spend the same
        dollars (2026-09-01, full-codebase review)."""
        # Open shorts count against it (Short Mirror, 2026-11-27, owner: "Yes, count them"): Alpaca's
        # cash holds the short-sale proceeds AND the money the shorts tie up is not free -- long buys
        # may use only free cash (account value - longs - shorts = cash - 2 x short liability), the
        # same figure as the dashboard's Cash card, so no margin is used for longs on top of shorts.
        return (self.portfolio.cash - self._reserved_cash - self._pending_buy_commitment()
                - 2 * (getattr(self.portfolio, "short_liability", 0.0) or 0.0))

    def _register_pending_buy(self, ticker: str, amount: float) -> None:
        """Hold `amount` committed until this ticker's fill is reconciled. Called right
        after a buy order is accepted, on every path that places one."""
        if amount and amount > 0:
            self._pending_buy_reservations[ticker] = {
                "amount": float(amount), "at": self._now_et()}

    def _prune_pending_buy_reservations(self) -> None:
        """Drops settled (position now exists) and expired reservations. Called from
        position_update_loop -- the same 10s cycle that reconciles the fills these
        entries are waiting on."""
        if not self._pending_buy_reservations:
            return
        now = self._now_et()
        for tkr in list(self._pending_buy_reservations.keys()):
            res = self._pending_buy_reservations.get(tkr)
            if res is None:
                continue
            if (tkr in self.portfolio.positions
                    or (now - res["at"]).total_seconds() > _PENDING_BUY_RESERVATION_TTL_SECONDS):
                self._pending_buy_reservations.pop(tkr, None)

    async def _log_buy_trade(self, signal, order) -> None:
        """The single JSONL buy-record writer for every live buy path (2026-09-01,
        full-codebase review). The JSONL log is the documented tax/benchmark source of
        truth, but both buy paths used to write it straight from the submit response:
        on the common PENDING/SUBMITTED resolution that meant the AI's pre-trade
        RECOMMENDATION price, a share count estimated by dividing the notional by that
        same recommendation price, and trade_id=None -- and nothing ever corrected the
        row, because the fill reconcilers create the Position but only sells are
        mirrored into JSONL. Form 8949 therefore took its cost basis from a price the
        trade never happened at (this system's own measurements: $0.40-$1.33/share off,
        e.g. MET recommended $91.50 against a real $92.83 fill), lot quantities didn't
        sum to the sell quantities, and the null trade_id severed the buy-to-sell lot
        link that every later tranche stamps.

        So: give an unresolved order a short, bounded window to report its real fill
        before writing. If it resolves, the record carries the true price, quantity and
        trade_id; if it doesn't, the estimate is written exactly as before, so a slow
        fill can never lose the record entirely (a missing buy row is worse for tax
        than an approximate one -- it leaves the lot with no basis at all)."""
        is_paper = getattr(self.order_manager.broker, "paper", True)
        try:
            # Only a FILLED response is final (2026-10-30, CSX): a partially_filled one
            # already carries filled_avg_price/filled_qty for just the portion done so
            # far, and a notional buy's submit response can itself be partial (BEN,
            # 2026-07-29) -- so anything short of FILLED goes through the poll.
            if order.status != OrderStatus.FILLED or order.filled_price is None:
                await self._await_buy_fill(signal, order)
            else:
                signal.entry_price = order.filled_price
                if getattr(order, "filled_quantity", None):
                    signal.shares = order.filled_quantity
                    signal.position_size_dollars = round(
                        order.filled_quantity * order.filled_price, 2)
            if getattr(signal, "trade_id", None) is None:
                pos = self.portfolio.positions.get(signal.ticker)
                if pos is not None and getattr(pos, "trade_id", None):
                    signal.trade_id = pos.trade_id
        except Exception as e:
            logger.warning(
                "%s: could not confirm the real buy fill for the trade log (%s) — "
                "recording the pre-trade estimate", signal.ticker, e)
        self.trade_logger.log_trade(signal, is_paper=is_paper)

    async def _await_buy_fill(self, signal, order) -> None:
        """Poll a just-submitted buy order briefly for its real fill and write the true
        price/quantity onto `signal` — see _log_buy_trade. Silent no-op if the order
        never reaches a fill inside the window, or if the broker can't be read.

        Waits for status FILLED, never just non-null fill fields (2026-10-30, CSX):
        Alpaca fills a fractional/notional buy in pieces (whole shares first, then the
        fraction, usually <1s apart) and a partially_filled order already reports
        filled_avg_price/filled_qty for the portion done so far. Accepting that wrote
        8 buys since 9/1 with a fraction of their real quantity (CSX 10/29: 7 of
        12.8445). A window that closes still partial keeps the estimate, which for a
        notional order is far closer to the final quantity than any partial."""
        broker = self.order_manager.broker
        if broker is None or not getattr(order, "broker_order_id", None):
            return
        for _ in range(_BUY_FILL_CONFIRM_ATTEMPTS):
            await asyncio.sleep(_BUY_FILL_CONFIRM_INTERVAL_SECONDS)
            try:
                live = await broker.get_order_status(order.broker_order_id)
            except Exception:
                return
            if (live.status == OrderStatus.FILLED and live.filled_price is not None
                    and getattr(live, "filled_quantity", None)):
                signal.entry_price = live.filled_price
                signal.shares = live.filled_quantity
                signal.position_size_dollars = round(
                    live.filled_quantity * live.filled_price, 2)
                logger.info(
                    "%s: trade log recorded at the real fill ($%.2f x %.4g) rather than "
                    "the pre-trade estimate", signal.ticker,
                    live.filled_price, live.filled_quantity)
                return
            if live.status in (OrderStatus.REJECTED, OrderStatus.CANCELLED,
                               OrderStatus.EXPIRED):
                return

    # ── Market buy pause (2026-11-21, owner request) ──────────────────────────────────────
    # No automatic buys while SPY closes below its N-day average AND VIX closes above the
    # level (backtested crash insurance -- docs/research/2026-11-21-vix-spy/). The rule and
    # state live in src/decision/market_pause.py; this section only fetches, saves and
    # announces. Spec: docs/superpowers/specs/2026-11-21-market-buy-pause-design.md.

    def _market_pause_cfg(self) -> MarketPauseConfig:
        """Read live from config, so a Settings change applies on the next tick. A malformed
        hand-edited value falls back to the code defaults rather than breaking every
        portfolio broadcast that calls this."""
        try:
            return market_pause_config(self.config.get("risk_management", {}))
        except (TypeError, ValueError):
            return market_pause_config({})

    def _market_pause_active(self) -> bool:
        """THE shared check every automatic buy gate reads (CLAUDE.md "Shared Guards &
        Helpers") -- never re-test the rule at a call site."""
        return self._market_pause_cfg().enabled and self.market_pause.active

    def _market_pause_snapshot(self) -> dict:
        s = self.market_pause
        return {
            "active": s.active,
            "enabled": self._market_pause_cfg().enabled,
            "reason": s.reason,
            "since": s.since,
            "source": s.source,
            "checked_at": s.checked_at,
            "last_close_check_at": s.last_close_check_at,
            "last_close_date": s.last_close_date,
            "stale": _market_pause_is_stale(s, self._now_et()),
            "never_checked": s.source == "none",
            # The market graph's header + today's live point (2026-11-21): real VIX + SPY vs its average.
            "readings": readings_to_dict(current_readings(self._market_close_readings,
                                                          self._market_live_readings),
                                         self._market_pause_cfg().vix_level),
        }

    def _market_chart_payload(self) -> dict:
        """GET /api/market-chart: the dashboard graph's daily points over the pause's own close
        history (chart_series), plus the rule values they were judged with. vix_level goes out
        only when it's a real number -- a NaN would make the JSON response raise."""
        cfg = self._market_pause_cfg()
        spy, vix = self._market_chart_closes
        return {
            "points": chart_series(spy, vix, cfg.sma_days, cfg.vix_level),
            "sma_days": cfg.sma_days,
            "vix_level": cfg.vix_level if is_usable_price(cfg.vix_level) else None,
        }

    async def _market_pause_close_check(self, force: bool = False) -> bool:
        """Apply the newest finished close. True on a successful fetch (even when the close
        was already applied); False when the fetch failed, leaving the state untouched and
        logging only the first failure of a run. force=True re-judges the newest close under
        changed Settings -- the one way the pause can turn off without a new close."""
        cfg = self._market_pause_cfg()
        now = self._now_et()
        today = now.strftime("%Y-%m-%d")
        after_evening = now.time() >= EVENING_CHECK_TIME
        try:
            # HISTORY_PERIOD covers the longest average Settings allows (a 6mo fetch froze
            # any average over ~128 days -- final review, 2026-11-21).
            spy_bars, vix_bars = await asyncio.gather(
                self.market_data.get_historical("SPY", period=HISTORY_PERIOD),
                self.market_data.get_historical("^VIX", period=HISTORY_PERIOD))
            spy = finished_closes(spy_bars, today, after_evening)
            vix = finished_closes(vix_bars, today, after_evening)
            if len(spy) < cfg.sma_days or not vix:
                raise ValueError(f"too little history (SPY {len(spy)} closes, VIX {len(vix)})")
        except Exception as e:
            if not self._market_pause_fetch_failing:
                logger.warning("Market pause: close-check fetch failed, state unchanged: %s", e)
            self._market_pause_fetch_failing = True
            return False
        self._market_pause_fetch_failing = False
        self._market_pause_spy_closes = [c for d, c in spy if d < today]
        self._market_close_readings = close_readings(spy, vix, cfg.sma_days)
        self._market_chart_closes = (spy, vix)
        if not force:
            new = evaluate_close(
                spy, vix, self.market_pause, cfg.sma_days, cfg.vix_level, now.isoformat())
        else:
            # Settings changed the rule. During market hours with the live watch on, fold a
            # fresh live check into the SAME re-judge, so a change that still flags today's
            # market never briefly lifts a same-day live pause (see rejudge()).
            live = None
            if cfg.enabled and cfg.live_watch and not self._is_holiday and self._is_market_open():
                try:
                    spy_live, vix_live = await self._market_pause_live_quotes()
                    live = (self._market_pause_spy_closes, spy_live, vix_live)
                except Exception as e:
                    logger.warning("Market pause: live quote for the Settings re-judge failed: %s", e)
            new = rejudge(spy, vix, self.market_pause, cfg.sma_days, cfg.vix_level,
                          now.isoformat(), live=live)
        await self._apply_market_pause_state(new)
        return True

    async def _market_pause_live_quotes(self) -> tuple[float, float]:
        """Live SPY and ^VIX prices. Raises on a failed fetch AND on junk values (0/NaN --
        e.g. a fallback feed that doesn't carry ^VIX answers 0), so callers count both as a
        failure that is logged once per run instead of silently disabling the live watch."""
        spy_q, vix_q = await asyncio.gather(
            self.market_data.get_quote("SPY"), self.market_data.get_quote("^VIX"))
        if not (is_usable_quote(spy_q.price) and is_usable_quote(vix_q.price)):
            raise ValueError(f"unusable live quote (SPY {spy_q.price!r}, VIX {vix_q.price!r})")
        return spy_q.price, vix_q.price

    async def _market_pause_live_check(self) -> None:
        """Intraday watch: can only turn the pause ON (evaluate_live never turns it off). The
        same fetch keeps the dashboard market graph's live point current, so it runs every market-hours
        tick even with the pause or its live watch switched off -- but the pause itself is judged
        only when both are on."""
        if not self._market_pause_spy_closes:
            return
        cfg = self._market_pause_cfg()
        try:
            spy_live, vix_live = await self._market_pause_live_quotes()
        except Exception as e:
            if not self._market_pause_fetch_failing:
                logger.warning("Market pause: live-check fetch failed, state unchanged: %s", e)
            self._market_pause_fetch_failing = True
            return
        self._market_pause_fetch_failing = False
        now_iso = self._now_et().isoformat()
        prev_close = self._market_close_readings.vix if self._market_close_readings else None
        self._market_live_readings = live_readings(
            self._market_pause_spy_closes, spy_live, vix_live, prev_close, cfg.sma_days, now_iso)
        if not (cfg.enabled and cfg.live_watch):
            return
        await self._apply_market_pause_state(evaluate_live(
            self._market_pause_spy_closes, spy_live, vix_live, self.market_pause,
            cfg.sma_days, cfg.vix_level, now_iso))

    async def _apply_market_pause_state(self, new: MarketPauseState) -> None:
        """Save any change; announce only an ON/OFF flip, and only while the feature is
        enabled (one AI-log line + one phone notice per flip, never per tick/candidate)."""
        old = self.market_pause
        if new == old:
            return
        self.market_pause = new
        await asyncio.to_thread(_save_market_pause_state, _market_pause_to_dict(new))
        if new.active == old.active or not self._market_pause_cfg().enabled:
            return
        # Long/short mode wording (2026-11-27, owner: "instead of market pause,, should say like,,
        # short mode or long mode").
        if new.active:
            text = (f"SHORT MODE — {new.reason}. The dip-buyer stops buying and the short mirror shorts. "
                    "Back to long mode at a market close when either recovers.")
        else:
            text = (f"LONG MODE — {new.reason} at the {new.last_close_date} close. The dip-buyer buys again; "
                    "no new shorts.")
        entry = self.add_ai_log("SYSTEM", "MARKET", text, "warning" if new.active else "success")
        await self.broadcast({"type": "ai_log", "entry": entry})
        asyncio.create_task(_notify(
            "Short mode on" if new.active else "Long mode on", text, priority="default"))
        await self.broadcast({"type": "portfolio", "portfolio": self.get_portfolio_snapshot()})

    async def market_pause_loop(self) -> None:
        """60s ticks. A close-check on the first tick, then at the morning and evening slots
        (close_check_slot; a slot is marked done only after a successful fetch, so a failed
        one retries next tick). Otherwise, during regular hours, a live fetch -- every tick,
        since it also feeds the dashboard's market graph; it judges the pause only when the
        pause and its live watch are on. Deliberately ignores the Pause/Stop run state: it costs nothing (Yahoo
        only) and the banner should be right the moment the owner presses Start."""
        first = True
        while True:
            try:
                now = self._now_et()
                slot = close_check_slot(now, self.pre_open_batch_time, self._market_pause_slots_done)
                if first or slot:
                    if await self._market_pause_close_check():
                        first = False
                        if slot:
                            self._market_pause_slots_done.add(f"{now.strftime('%Y-%m-%d')}:{slot}")
                elif not self._is_holiday and self._is_market_open():
                    # Every market-hours tick: the fetch also feeds the market graph, so it runs
                    # with the pause off too; _market_pause_live_check judges only when enabled.
                    await self._market_pause_live_check()
            except Exception as e:
                logger.exception("Market pause loop tick failed: %s", e)
            await asyncio.sleep(60)

    def _no_buying_capacity(self) -> bool:
        """True when there isn't enough cash above the reserve floor to fund even
        one realistically-sized new position (2026-08-27, owner request: "when
        there is not enough cash to buy anything.. i want all scans stopped except
        for necessary ones" -- corrected same day after an initial version checked
        only whether cash was above the reserve floor AT ALL, not whether enough
        was left above it to actually buy something: "it needs to be insuffient
        cash... not at or below reserve floor... if were doing 7% for a buy then
        there needs to be that much in there abouve the floor to buy").

        Uses `risk_management.max_position_pct` (the real, live setting -- the cap
        `calculate_position_size` itself applies to any single position) as the
        assumed minimum position size, since no specific candidate's price/stop is
        known yet at any of this check's call sites. Reuses
        _cash_reserve_insufficient with that size, so this can never disagree with
        the real per-candidate cash checks elsewhere -- same reserve-floor formula,
        just sized off the live position cap rather than one specific candidate's
        already-computed size.

        Used to skip AI calls whose only purpose is enabling or pricing a
        brand-new position when there's structurally no way to act on the
        result: the On Deck backfill/swap loop, the continuous above-gate
        re-judgment, the dip-entry pricing call, and the auto deep-dive on new
        On Deck entries. Deliberately NOT applied to the pre-open/mid-day
        universe scans (still necessary to have a fresh candidate pool ready
        for whenever cash frees up), the On Deck persist-check re-vet (runs as
        a sub-step of those same scans, not a separate cost), or sell
        post-mortems (about already-closed trades, cash-irrelevant by
        design)."""
        max_position_pct = self.config["risk_management"].get("max_position_pct", 7.0) / 100
        assumed_position_size = self.portfolio.total_value * max_position_pct
        return self._cash_reserve_insufficient(assumed_position_size, self._available_cash())

    # ── Stress Dip-Buyer (2026-11-26) ─────────────────────────────────────────────
    # The buy strategy since 2026-11-26 (owner: "do all phases.. build this strategy, turn
    # off all other strategies that dont need to be on"). Rules: src/strategy/stress_dip.py.
    # Owner choices the same night: 10 slots of ~1/10 equity each (net of the cash reserve;
    # 20 slots of ~1/20 since 2026-11-27, owner: "make it 20"),
    # and the strategy's OWN 20% drawdown halt instead of the 1.9% daily-loss limit and the
    # risk-tier drawdown halt (those would block it on exactly the stress days it is for).
    # The market buy pause didn't apply to it at first (owner: "turn market pause off"); since
    # 2026-11-27 it does -- the pause is the long/short mode switch (no dip buys while it is on). Hard
    # safety gates kept: run state, auto_execute, market open, wash-sale, earnings within 2
    # days, sector concentration, real cash above the reserve floor, and a fail-closed
    # Claude veto on every buy.

    # ── Short Mirror (2026-11-27) ─────────────────────────────────────────────────
    # Short mode: while the market pause is on, short individual stocks by the dip-buyer's
    # rules mirrored (src/strategy/short_mirror.py; design
    # docs/superpowers/specs/2026-11-27-short-mirror-design.md). Owner: "turn the pause back
    # on and use it to decide if were in a long or short mode", "Stock-by-stock mirror",
    # "Build it in AITrading", "make this happen for todays open". Shorts NEVER enter
    # self.portfolio.positions: OrderManager drops negative-share positions from both of its
    # syncs and sets portfolio.short_liability, so no long-side code can touch them.

    # ── Bot vs Alpaca match check (2026-11-27) ─────────────────────────────────────
    # Owner: "it should check after every trade that the bot and alpaca matches". ~20s after
    # every fill on the trade_updates stream (OrderManager.on_fill), and every 15 minutes in
    # market hours as a backstop, compare every long, short and stop with Alpaca
    # (src/execution/broker_match.py). ✓ / ✗ line in the AI log (phase CHECK); a mismatch is
    # re-checked once 45s later and only then alerts. Read-only: never places or changes an order.

    def _on_broker_fill(self, symbol) -> None:
        if symbol:
            asyncio.create_task(self._broker_match_check(str(symbol), delay_s=20.0))

    def _broker_in_flight(self) -> set:
        om = self.order_manager
        return (set(self._short_opening) | set(self._short_covering) | set(self._pending_buy_reservations)
                | {t for t, b in self._stress_dip_book.items() if b.get("pending")}
                | {t for t, b in self._short_book.items() if (b.get("ah") or {}).get("chasing")}
                | set(getattr(om, "_pending_stops", {}) or {}))

    async def _broker_match_check(self, symbol: str | None = None, delay_s: float = 0.0,
                                  recheck: bool = True, source: str = "fill") -> list[str] | None:
        if delay_s:
            await asyncio.sleep(delay_s)
        if not self.broker_connected or not self.order_manager:
            return None
        # A trade still settling on our side: give it up to a minute more before judging.
        for _ in range(3):
            if not symbol or symbol not in self._broker_in_flight():
                break
            await asyncio.sleep(20)
        broker = self.order_manager.broker
        try:
            positions = await broker.get_positions()
            orders = await broker.get_open_orders()
        except Exception as e:
            logger.warning("Broker match check: Alpaca read failed: %s", e)
            return None
        longs = {t: float(p.shares) for t, p in self.portfolio.positions.items()}
        problems = bmatch.compare_with_broker(
            longs, dict(self._short_book), positions, orders, self._broker_in_flight(),
            check_long_stops=self._is_market_open() and self._exit_order_maintenance_window_open())
        if problems and recheck:
            await asyncio.sleep(45)
            return await self._broker_match_check(symbol, 0.0, recheck=False, source=source)
        n = len(positions)
        rec = {"at": datetime.now().isoformat(timespec="seconds"), "source": source, "symbol": symbol,
               "positions": n, "problems": problems}
        asyncio.create_task(asyncio.to_thread(_append_short_mirror_jsonl, Path("data/broker_checks.jsonl"), rec))
        if problems:
            text = (f"✗ Bot vs Alpaca MISMATCH (after {'the ' + symbol + ' fill' if symbol else source}, "
                    f"still there 45s later): " + "; ".join(problems))
            entry = self.add_ai_log(symbol or "SYSTEM", "CHECK", text, "error")
            await self.broadcast({"type": "ai_log", "entry": entry})
            asyncio.create_task(_notify("Bot vs Alpaca mismatch", "; ".join(problems)[:900],
                                        priority="high", tags="warning"))
        elif symbol:
            text = (f"✓ Checked with Alpaca after the fill: "
                    f"{bmatch.describe(symbol, longs, self._short_book, positions, orders)}. "
                    f"All {n} position(s) match.")
            entry = self.add_ai_log(symbol, "CHECK", text, "success")
            await self.broadcast({"type": "ai_log", "entry": entry})
        else:
            hour = self._now_et().strftime("%Y-%m-%d %H")
            if n and self._broker_check_logged_hour != hour:   # the periodic ✓ at most hourly
                self._broker_check_logged_hour = hour
                entry = self.add_ai_log("SYSTEM", "CHECK", f"✓ Periodic check: all {n} position(s) and their "
                                        f"stops match Alpaca.", "success")
                await self.broadcast({"type": "ai_log", "entry": entry})
        return problems

    async def broker_match_loop(self) -> None:
        """The backstop: every 15 minutes in market hours (the fill stream can drop)."""
        logger.info("Broker match loop started")
        while True:
            await asyncio.sleep(900)
            try:
                if self.stopped or not self._is_market_open():
                    continue
                await self._broker_match_check(None, source="15-minute check")
            except Exception as e:
                logger.warning("Broker match loop tick failed: %s", e)

    def _short_cfg(self) -> "smir.ShortMirrorConfig":
        return smir.short_mirror_cfg(self.config.get("short_mirror"))

    async def _sm_log(self, msg: str, level: str = "info", ticker: str = "SYSTEM",
                      once_key: str | None = None) -> None:
        """AI-feed line under the SHORT phase; once_key makes it one-shot per key."""
        if once_key is not None:
            if once_key in self._short_logged:
                return
            self._short_logged.add(once_key)
            if len(self._short_logged) > 500:
                self._short_logged.clear()
        entry = self.add_ai_log(ticker, "SHORT", msg, level)
        await self.broadcast({"type": "ai_log", "entry": entry})

    async def _sm_mark(self, ticker: str, status: str, reason: str, level: str = "warning") -> None:
        self._short_state.setdefault("status", {})[ticker] = {
            "status": status, "reason": reason, "at": datetime.now().isoformat(timespec="seconds")}
        await self._sm_log(f"Claude vetoed the short: {reason}" if status == "vetoed" else reason, level, ticker=ticker)

    def _short_is_paper(self) -> bool:
        return bool(getattr(getattr(self.order_manager, "broker", None), "paper", True))

    def short_mirror_snapshot(self) -> dict:
        cfg = self._short_cfg()
        st = self._short_state or {}
        return {
            "enabled": cfg.enabled, "short_mode": self._market_pause_active(), "slots": cfg.slots,
            "rsi2_min": cfg.rsi2_min, "vix_min": cfg.vix_min, "max_hold_sessions": smir.max_hold(cfg),
            "exit_mode": cfg.exit_mode, "trail_final_pct": cfg.trail_final_pct, "trail_t3_pct": cfg.trail_t3_pct,
            "stop_min_pct": cfg.stop_min_pct, "stop_max_pct": cfg.stop_max_pct,
            "signal_date": st.get("signal_date"), "vix_close": st.get("vix_close"),
            "computed_at": st.get("computed_at"), "entries_done_date": st.get("entries_done_date"),
            "last_error": st.get("last_error"), "candidates": st.get("candidates") or [],
            "status": st.get("status") or {}, "book": dict(self._short_book),
            "short_liability": round(self.portfolio.short_liability or 0.0, 2),
            # pick order + tightening trail (2026-11-28)
            "rank_by": st.get("rank_by") or cfg.rank_by, "rank_by_setting": cfg.rank_by,
            "trend_period": st.get("trend_period") or self._trend_cfg().period,
            "profiles": st.get("profiles") or {},
            "tighten_start_pct": cfg.tighten_start_pct, "tighten_every_pct": cfg.tighten_every_pct,
            "tighten_by_pct": cfg.tighten_by_pct, "tighten_floor_pct": cfg.tighten_floor_pct,
        }

    async def short_mirror_loop(self) -> None:
        """30s tick. Signals once the latest session is final; entries right after the open
        while the market pause is on (short mode); every tick, protect and reconcile the open
        shorts and catch any short the mirror didn't open; covers in the last minutes before
        the real close. While Paused it still protects and covers (position protection, no AI
        spend); entries need the system running. short_mirror.enabled stops NEW shorts only --
        open ones are always managed."""
        logger.info("Short mirror loop started")
        while True:
            await asyncio.sleep(30)
            try:
                if self.stopped:
                    continue
                cfg = self._short_cfg()
                try:
                    sessions = await self._stress_dip_sessions()
                except Exception:
                    continue
                if not sessions:
                    continue
                now = self._now_et()
                today, hhmm = now.date().isoformat(), now.strftime("%H:%M")

                if cfg.enabled:
                    want = sdip.last_completed_session(sessions, today, hhmm)
                    # A new session's close, or (2026-12-01) a list built under other rules / by an older version.
                    # 2026-12-19: also a list stored before the VIX-drop wait (no prior VIX close in it).
                    if (want and (self._short_state.get("signal_date") != want
                                  or sdip.rules_changed(self._short_state, sdip.signal_rules(cfg, self._trend_cfg(), "short"))
                                  or "vix_prev_close" not in self._short_state)
                            and not self._short_refresh_in_progress
                            and not self._stress_dip_refresh_in_progress
                            and (self._short_refresh_retry_at is None
                                 or datetime.now() >= self._short_refresh_retry_at)):
                        asyncio.create_task(self._short_refresh_signals(want, sdip.prior_session_date(sessions, want)))
                    if (smir.entry_window_open(sessions, today, hhmm, cfg)
                            and self._short_state.get("entries_done_date") != today
                            and not self.paused):
                        prev = sdip.prior_session_date(sessions, today)
                        if self._short_state.get("signal_date") == prev:
                            await self._short_entries(today)
                        else:
                            await self._sm_log(
                                f"Short mirror: no signals for {prev} yet (have "
                                f"{self._short_state.get('signal_date') or 'none'}) -- waiting",
                                "warning", once_key=f"nosig-{today}")

                if self._short_book:
                    await self._short_update_trails(sessions, today, hhmm)
                if self._short_book:
                    await self._short_long_mode_lock(sessions, today, hhmm)
                if self.broker_connected and self.order_manager:
                    await self._short_monitor(sessions, today, hhmm)
                    if self._short_book:
                        try:        # its trouble must never skip the session-20 time exit below
                            await self._short_after_hours(sessions, today, hhmm)
                        except Exception as e:
                            logger.warning("Short mirror: after-hours stop step failed: %s", e)
                    if self._short_book and smir.exit_window_open(sessions, today, hhmm, cfg):
                        await self._short_exits(today, sessions)
            except Exception as e:
                logger.warning("Short mirror loop tick failed: %s", e)

    async def _short_refresh_signals(self, session_date: str, prev_session: str | None = None) -> None:
        if self._short_refresh_in_progress:
            return
        self._short_refresh_in_progress = True
        try:
            cfg = self._short_cfg()
            tickers = list(STOCK_UNIVERSE)
            if not tickers:
                return
            await self._sm_log(f"Short mirror: downloading daily bars for {len(tickers)} stocks + VIX "
                               f"(session {session_date})...")
            vix_hist: dict = {}
            snaps, vix_close = await asyncio.to_thread(_sd_compute_signals, tickers, session_date,
                                                       self._vp_cfg(), self._trend_cfg(), vix_closes=vix_hist)
            if vix_close is None or len(snaps) < 0.5 * len(tickers):
                self._short_refresh_retry_at = datetime.now() + timedelta(minutes=15)
                await self._sm_log(
                    f"Short mirror: Yahoo data for {session_date} not complete yet "
                    f"({len(snaps)}/{len(tickers)} stocks) -- retrying in 15 min", "warning")
                return
            ranked = smir.rank_short_candidates(snaps, vix_close, cfg)
            top = [c.ticker for c in ranked[:25]]
            facts = await asyncio.to_thread(lambda: {t: _sd_ticker_facts(t) for t in top})
            cands = []
            for c in ranked[:50]:
                d = {k: getattr(c, k) for k in ("ticker", "date", "close", "sma5", "sma200", "rsi2", "atr",
                                                 "dollar_volume", "last4_closes", "change_3d_pct", "trend_ma")}
                d["atr_pct"] = c.atr_pct
                d.update(_vp_card_fields(c.vp))
                f = facts.get(c.ticker) or {}
                d["company"] = f.get("company") if f.get("company") != c.ticker else ""
                d["sector"] = f.get("sector", "")
                d["earnings_date"] = f.get("earnings_date", "")
                d["ex_dividend_date"] = f.get("ex_dividend_date", "")
                cands.append(d)
            # The day's statuses reset below; a held short keeps why it was shorted in its book entry.
            for _t, _b in self._short_book.items():
                _st = (self._short_state.get("status") or {}).get(_t) or {}
                if not _b.get("reason") and _st.get("status") == "shorted" and _st.get("reason"):
                    _b["reason"] = _st["reason"]
            await asyncio.to_thread(_save_short_mirror_book, dict(self._short_book))
            self._short_state = {
                "signal_date": session_date, "vix_close": vix_close,
                # the VIX-drop wait (2026-12-19): the close before, None when unknown (no new shorts then)
                "vix_prev_close": vix_hist.get(prev_session) if prev_session else None,
                "vix_prev_date": prev_session,
                "computed_at": datetime.now().isoformat(timespec="seconds"),
                "universe": len(tickers), "with_data": len(snaps), "candidates": cands,
                "rank_by": cfg.rank_by, "trend_period": self._trend_cfg().period,
                "rules": sdip.signal_rules(cfg, self._trend_cfg(), "short"),
                # held shorts' profiles, for the cards of shorts no longer on the list and the
                # Quant chart lines (2026-11-28)
                "profiles": {t: vprof.as_dict(snaps[t].vp) for t in self._short_book
                             if t in snaps and snaps[t].vp is not None},
                "entries_done_date": self._short_state.get("entries_done_date"),
                "last_error": None, "status": {},
            }
            self._short_refresh_retry_at = None
            await asyncio.to_thread(_save_short_mirror_state, dict(self._short_state))
            if vix_close < cfg.vix_min:
                msg = (f"Short mirror signals for {session_date}: VIX closed {vix_close:.2f} "
                       f"(below {cfg.vix_min:.0f}) -- no shorts next session")
            elif not cands:
                msg = f"Short mirror signals for {session_date}: VIX {vix_close:.2f}, no stock qualified"
            else:
                top10 = ", ".join(f"{c['ticker']} ({sdip.rank_value_label(c, cfg.rank_by, 'short')})"
                                  for c in cands[:10])
                msg = (f"Short mirror signals for {session_date}: VIX {vix_close:.2f} -- {len(cands)} "
                       f"qualifier(s), best first: {top10}")
                _wait, _drop = smir.vix_drop_wait(vix_close, self._short_state["vix_prev_close"], cfg)
                if _wait:
                    msg += (f" -- VIX fell {_drop:.2f} points, so no new shorts next session" if _drop is not None
                            else " -- the VIX close before is unknown, so no new shorts next session")
            await self._sm_log(msg, "success" if cands else "info")
        except Exception as e:
            self._short_state["last_error"] = str(e)
            self._short_refresh_retry_at = datetime.now() + timedelta(minutes=15)
            await self._sm_log(f"Short mirror signal refresh failed: {e} -- retrying in 15 min", "error")
        finally:
            self._short_refresh_in_progress = False

    async def _short_entries(self, today: str) -> None:
        cfg = self._short_cfg()
        if not self.config["trading"].get("auto_execute", False) or not self.broker_connected:
            await self._sm_log("Short mirror: auto-execute off or broker not connected -- waiting",
                               "warning", once_key=f"nobroker-{today}")
            return
        if not self._is_market_open():
            return
        # Stamp before shorting: a restart mid-way must not re-run the whole list.
        self._short_state["entries_done_date"] = today
        await asyncio.to_thread(_save_short_mirror_state, dict(self._short_state))
        if not self._market_pause_active():
            await self._sm_log("Short mirror: long mode -- no shorts today")
            return
        cands = list(self._short_state.get("candidates") or [])
        vix = self._short_state.get("vix_close")
        if not cands:
            await self._sm_log(f"Short mirror: nothing to short today (signals from "
                               f"{self._short_state.get('signal_date')})")
            return
        # 2026-12-19 (owner: "when the vix is so close to changing the mode... that should have been a wait and
        # see"): no new shorts the morning after VIX fell vix_drop_wait_points or more (fail closed when the close
        # before is unknown). Shorts already open are untouched. docs/research/2026-12-19-short-entry-wait/.
        wait, drop = smir.vix_drop_wait(vix, self._short_state.get("vix_prev_close"), cfg)
        if wait:
            sig = self._short_state.get("signal_date")
            why = (f"VIX fell {drop:.2f} points at the {sig} close "
                   f"({float(self._short_state['vix_prev_close']):.2f} -> {float(vix):.2f})" if drop is not None
                   else f"the VIX close before {sig} is unknown")
            now_s = datetime.now().isoformat(timespec="seconds")
            statuses = self._short_state.setdefault("status", {})
            for c in cands:
                if c["ticker"] not in self._short_book:
                    statuses[c["ticker"]] = {"status": "waiting", "reason": f"Waiting a day: {why}", "at": now_s}
            await asyncio.to_thread(_save_short_mirror_state, dict(self._short_state))
            await self._sm_log(f"Short mirror: {why} -- waiting a day, no new shorts today")
            return
        if sdip.drawdown_halted(self.portfolio.total_value, self.portfolio.peak_value, cfg.drawdown_halt_pct):
            await self._sm_log(f"Short mirror: account is {cfg.drawdown_halt_pct:.0f}%+ below its peak -- "
                               f"no shorts", "warning")
            return
        try:
            shorting_ok = await self.order_manager.broker.get_shorting_enabled()
        except Exception as e:
            await self._sm_log(f"Short mirror: couldn't read the account's shorting setting ({e}) -- no shorts today",
                               "error")
            return
        if not shorting_ok:
            await self._sm_log("Short mirror: the Alpaca account has shorting turned off -- no shorts today",
                               "warning")
            return
        free = cfg.slots - len(self._short_book)
        if free <= 0:
            await self._sm_log(f"Short mirror: all {cfg.slots} slots full -- no shorts today")
            return
        await self._sm_log(f"Short mirror (short mode): {len(cands)} candidate(s), {free} free slot(s) -- "
                           f"checking in rank order")
        opened = 0
        for c in cands:
            if opened >= free or self.paused or self.stopped:
                break
            t = c["ticker"]
            if t in self._short_book:
                continue
            try:
                if await self._short_try_open(c, vix, cfg, today):
                    opened += 1
            except Exception as e:
                await self._sm_mark(t, "skipped", f"Short attempt failed: {e}", "error")
        statuses = self._short_state.setdefault("status", {})
        for c in cands:
            if c["ticker"] not in statuses and c["ticker"] not in self._short_book:
                statuses[c["ticker"]] = {"status": "waiting", "reason": "No free slot this session",
                                         "at": datetime.now().isoformat(timespec="seconds")}
        await asyncio.to_thread(_save_short_mirror_state, dict(self._short_state))
        await self._sm_log(f"Short mirror: done for today -- {opened} short(s)", "success" if opened else "info")

    def _short_hold_peak(self) -> None:
        """Around every short order: Alpaca's cash (holding the proceeds) and the short
        liability are read at different moments, so total_value is briefly off -- keep
        update_peak() from ratcheting on it for a minute."""
        self.portfolio._peak_hold_until = datetime.now() + timedelta(seconds=60)

    async def _short_resync_value(self) -> None:
        """Right after a short fills or covers: read positions and cash back to back so
        total_value (cash + longs - short liability) is consistent at once."""
        try:
            broker = self.order_manager.broker
            self.portfolio.short_liability = smir.short_liability(await broker.get_positions())
            self.portfolio.cash = (await broker.get_account()).cash
        except Exception as e:
            logger.warning("Short mirror: cash/liability resync failed: %s", e)
        self._short_hold_peak()

    async def _short_wait_terminal(self, order_id: str, timeout_s: float):
        """Poll the order's own status (the house rule: the order is authoritative, never a
        positions snapshot) until filled / cancelled / rejected / expired, or the timeout.
        Returns the last Order read, or None if it couldn't be read at all."""
        broker = self.order_manager.broker
        last = None
        deadline = datetime.now() + timedelta(seconds=timeout_s)
        while True:
            try:
                last = await broker.get_order_status(order_id)
                if last.status in (OrderStatus.FILLED, OrderStatus.CANCELLED,
                                   OrderStatus.REJECTED, OrderStatus.EXPIRED):
                    return last
            except Exception as e:
                logger.warning("Short mirror: order %s status read failed: %s", order_id, e)
            if datetime.now() >= deadline:
                return last
            await asyncio.sleep(1.0)

    async def _short_try_open(self, c: dict, vix, cfg, today: str) -> bool:
        t = c["ticker"]
        broker = self.order_manager.broker
        # Never long and short the same stock, and no order on the other side (Alpaca rejects an
        # opposite-side order that could interact with an open one -- the wash-trade rule).
        if t in self.portfolio.positions or t in self._stress_dip_book or t in self._pending_buy_reservations:
            await self._sm_mark(t, "skipped", "Skipped -- held (or being bought) on the long side")
            return False
        try:
            open_orders = await broker.get_open_orders()
        except Exception as e:
            await self._sm_mark(t, "skipped", f"Skipped -- couldn't read open orders ({e})")
            return False
        if any(o.get("ticker") == t for o in open_orders):
            await self._sm_mark(t, "skipped", "Skipped -- it already has an open order")
            return False
        try:
            flags = await broker.get_asset_flags(t)
        except Exception as e:
            await self._sm_mark(t, "skipped", f"Skipped -- borrow check failed ({e})")
            return False
        if not (flags.get("tradable") and flags.get("shortable") and flags.get("easy_to_borrow")):
            await self._sm_mark(t, "skipped", "Skipped -- not easy to borrow at Alpaca")
            return False
        soon, edate = await self._earnings_soon(t, cfg.earnings_block_days, fail_closed=True)
        if soon:
            await self._sm_mark(t, "skipped", "Skipped -- the earnings date couldn't be read (shorts skip on "
                                "missing data)" if edate == "unreadable" else f"Skipped -- earnings on {edate}")
            return False
        facts = await asyncio.to_thread(_sd_ticker_facts, t)
        if facts.get("calendar_ok") is False:
            # GitHub #179 (2026-12-02): no earnings/dividend data = no short (a short owes any dividend).
            await self._sm_mark(t, "skipped", "Skipped -- Yahoo's earnings/dividend data couldn't be read (shorts "
                                "skip on missing data)")
            return False
        exdiv = facts.get("ex_dividend_date") or c.get("ex_dividend_date") or ""
        if smir.date_within(exdiv, today, cfg.ex_dividend_block_days):
            await self._sm_mark(t, "skipped", f"Skipped -- ex-dividend on {exdiv} (a short owes the dividend)")
            return False
        sector = facts.get("sector") or c.get("sector") or ""
        if sector and sum(1 for b in self._short_book.values() if b.get("sector") == sector) >= cfg.max_per_sector:
            await self._sm_mark(t, "skipped", f"Skipped -- {cfg.max_per_sector} shorts already in {sector}")
            return False
        price = await self._short_live_price(t)
        if price <= 0:
            await self._sm_mark(t, "skipped", "Skipped -- no live price")
            return False
        snap = sdip.TickerSnapshot(
            ticker=t, date=c.get("date", ""), close=float(c["close"]), sma5=c.get("sma5"),
            sma200=c.get("sma200"), rsi2=c.get("rsi2"), atr=c.get("atr"),
            dollar_volume=c.get("dollar_volume"), last4_closes=list(c.get("last4_closes") or []),
            change_3d_pct=c.get("change_3d_pct"))
        stop_pct = smir.stop_distance_pct(snap.atr, snap.close, cfg)

        # Claude red-flag check -- fail-closed.
        headlines: list[str] = []
        try:
            news = await self.news_feed.get_company_news(t, days=7)
            headlines = [f"{n.published:%m-%d} {n.headline}" for n in news[:12]]
        except Exception:
            headlines = []
        prompt = smir.build_short_veto_prompt(
            today=today, ticker=t, company=facts.get("company") or t, price=price, snap=snap,
            vix_close=float(vix), stop_pct=stop_pct, earnings_date=facts.get("earnings_date", ""),
            ex_dividend_date=exdiv, headlines=headlines, max_hold=smir.max_hold(cfg), exit_mode=cfg.exit_mode)
        text = await self.research_engine.ask_stress_dip_veto(t, prompt)
        verdict = smir.parse_veto_response(text or "")
        asyncio.create_task(asyncio.to_thread(_append_short_mirror_jsonl, _SHORT_MIRROR_VETO_LOG_PATH, {
            "at": datetime.now().isoformat(timespec="seconds"), "date": today, "ticker": t,
            "price": price, "signal_date": snap.date, "close": snap.close, "rsi2": snap.rsi2,
            "change_3d_pct": snap.change_3d_pct, "vix": vix, "stop_pct": stop_pct,
            "earnings_date": facts.get("earnings_date", ""), "ex_dividend_date": exdiv,
            "model": self.config.get("research", {}).get("model_stress_dip_veto", sdip.DEFAULT_VETO_MODEL),
            "veto": None if verdict is None else verdict[0],
            "reason": None if verdict is None else verdict[1],
            "raw": None if verdict is not None else (text or "")[:500],
        }))
        if verdict is None:
            await self._sm_mark(t, "skipped", "Skipped -- Claude risk check failed or unreadable (no short without it)")
            return False
        veto, reason = verdict
        if veto:
            await self._sm_mark(t, "vetoed", reason)
            return False
        if self.paused or self.stopped or not self._is_market_open():
            return False

        reserve_pct = self.config["risk_management"].get("min_cash_reserve_pct", 2.0)
        slot = sdip.slot_dollars(self.portfolio.total_value, reserve_pct, cfg.slots)
        qty = smir.short_qty(slot, price)
        if qty < 1:
            await self._sm_mark(t, "skipped", f"Skipped -- one share (${price:.2f}) is more than a slot (${slot:,.0f})")
            return False
        try:
            acct = await broker.get_account()
            if acct.buying_power < qty * price * 1.03:   # Alpaca checks 3% over the ask x qty
                await self._sm_mark(t, "skipped", f"Skipped -- not enough buying power (${acct.buying_power:,.0f})")
                return False
        except Exception as e:
            await self._sm_mark(t, "skipped", f"Skipped -- couldn't read buying power ({e})")
            return False
        # GitHub #169 (2026-12-02): longs still held + every short + this one stay under the gross cap.
        long_value = sum(float(pp.shares) * float(pp.current_price) for pp in self.portfolio.positions.values())
        short_value = float(getattr(self.portfolio, "short_liability", 0.0) or 0.0)
        equity = float(self.portfolio.total_value)
        if not smir.gross_exposure_ok(long_value, short_value, qty * price, equity, cfg.max_gross_exposure_pct):
            await self._sm_mark(t, "skipped", f"Skipped -- longs ${long_value:,.0f} + shorts ${short_value:,.0f} + "
                                f"this ${qty * price:,.0f} would pass {cfg.max_gross_exposure_pct:g}% of equity "
                                f"(${equity:,.0f})")
            return False
        return await self._short_open_position(
            t, qty, price, cfg, today, atr=snap.atr, ref_close=snap.close, signal_date=snap.date,
            stop_pct=stop_pct, sector=sector, company=facts.get("company") or t, vix=vix, rsi2=snap.rsi2,
            reason=f"Claude check: {reason}")

    async def _short_open_position(self, t: str, qty: int, price: float, cfg, today: str, *, atr, ref_close,
                                   signal_date: str, stop_pct: float, sector: str, company: str, vix, rsi2,
                                   reason: str, manual: bool = False) -> bool:
        """The order half of every short (2026-12-08: shared by the mirror's entries and a short opened by hand from
        + Trade, _manual_short_open): a whole-share market SELL, its own status waited on and cancelled if it doesn't
        finish, the book entry (so the trail, the long-mode lock, the time exit and the monitor manage it like any
        mirror short), the short trade log, then the GTC buy stop -- a short whose stop can't be placed is bought
        straight back. True once shares are short. Every gate is the caller's."""
        broker = self.order_manager.broker
        import uuid as _uuid
        self._short_opening.add(t)
        self._short_hold_peak()
        try:
            order = await broker.submit_order(_BrokerOrder(
                ticker=t, side=_OrderSide.SELL, order_type=_OrderType.MARKET, quantity=qty,
                client_order_id=f"short-open-{t}-{_uuid.uuid4().hex[:8]}"))
            # 2026-12-01: cfg.fill_wait_seconds (90) -- 30 s wasn't enough for Alpaca paper near the open
            final = await self._short_wait_terminal(order.broker_order_id, cfg.fill_wait_seconds)
            terminal = (OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.REJECTED, OrderStatus.EXPIRED)
            if final is None or final.status not in terminal:
                # GitHub #174 (2026-12-02): cancel even when the status couldn't be read -- an unread order can
                # still fill, and dropping it left a short with no book entry and no stop.
                try:
                    await broker.cancel_order(order.broker_order_id)
                except Exception:
                    pass
                final = await self._short_wait_terminal(order.broker_order_id, 15)
            filled = int(round(float(getattr(final, "filled_quantity", 0) or 0)))
            if final is None or final.status not in terminal:
                # Still unconfirmed: the position itself is the answer (only this order can have shorted it).
                try:
                    pos = await broker.get_position(t)
                except Exception as e:
                    await self._sm_mark(t, "skipped", f"Short order unconfirmed ({getattr(final, 'status', None)}) "
                                        f"and the position couldn't be read ({e}) -- the accidental-short check "
                                        f"catches anything it opened", "error")
                    return False
                filled = int(round(abs(float(pos["shares"])))) if pos and float(pos.get("shares", 0)) < 0 else 0
            if filled <= 0:
                await self._sm_mark(t, "skipped", f"Short order not filled ({getattr(final, 'status', None)})", "error")
                return False
            await self._short_resync_value()
            entry = float(getattr(final, "filled_price", None) or price)
            stop = smir.short_stop_price(entry, atr, ref_close, cfg)
            self._short_book[t] = {
                "qty": filled, "entry_price": entry, "entry_date": today, "signal_date": signal_date,
                "ref_close": ref_close, "atr": atr, "stop": stop, "stop_pct": round(stop_pct, 2),
                "stop_order_id": None, "open_order_id": order.broker_order_id, "rsi2": rsi2,
                "vix": vix, "sector": sector, "company": company,
                "last_price": entry, "unrealized_pnl": 0.0, "reason": reason,
                "at": datetime.now().isoformat(timespec="seconds"),
            }
            rec = {"event": "short", "at": datetime.now().isoformat(timespec="seconds"), "ticker": t,
                   "qty": filled, "price": entry, "stop": stop, "order_id": order.broker_order_id,
                   "signal_date": signal_date, "rsi2": rsi2, "vix": vix, "is_paper": self._short_is_paper(),
                   "reason": reason}
            if manual:
                self._short_book[t]["manual"] = rec["manual"] = True
            await asyncio.to_thread(_save_short_mirror_book, dict(self._short_book))
            _append_short_mirror_jsonl(_SHORT_MIRROR_TRADES_PATH, rec)
            self._short_state.setdefault("status", {})[t] = {
                "status": "shorted", "reason": f"Shorted {filled} @ ${entry:.2f}; {reason}",
                "at": datetime.now().isoformat(timespec="seconds")}
            why = ("opened by hand from + Trade" if manual
                   else f"RSI(2) {rsi2:.1f} | VIX {float(vix):.2f}")
            await self._sm_log(
                f"SHORT {filled} shares @ ${entry:.2f} (${filled * entry:,.0f}) | {why} | "
                f"buy stop ${stop:.2f} (+{stop_pct:.1f}%)", "sell", ticker=t)
            asyncio.create_task(_notify(
                f"SHORT {t} ({'by hand' if manual else 'short mirror'})",
                f"{filled} shares @ ${entry:.2f} | "
                + ("opened by hand" if manual else f"RSI(2) {rsi2:.1f}, VIX {float(vix):.1f}")
                + f", stop +{stop_pct:.1f}%",
                priority="high", tags="chart_with_downwards_trend"))
            if not await self._short_place_stop(t):
                await self._short_cover(t, "the buy stop could not be placed")
            return True
        finally:
            self._short_opening.discard(t)

    def _ticker_is_short(self, t: str) -> bool:
        """GitHub #178 (2026-12-02): the one "is this stock shorted?" check every buy path asks (manual buy, the dip-
        buyer, the old On Deck promotion, the legacy rebuy). Alpaca rejects a buy against a short or quietly covers
        part of it behind the short book's back."""
        return t in self._short_book or t in self._short_opening

    async def _short_place_stop(self, t: str, refused_note: str | None = None, once_key: str | None = None) -> bool:
        """A GTC BUY STOP for the whole short (Alpaca: GTC allowed for whole-share stops). refused_note replaces the
        "bought back instead" text when Alpaca refuses the stop as under its quote and the caller won't buy back
        (2026-12-10); Alpaca's reason is left in self._short_place_error."""
        self._short_place_error = ""
        b = self._short_book.get(t)
        if not b:
            return False
        if b.get("cover_order_id"):
            return False      # a buy-back's state is unconfirmed: the monitor settles it before any stop goes in
        import uuid as _uuid
        try:
            stop_px = smir.effective_stop(b)      # the hard stop or the trail, whichever is lower
            o = await self.order_manager.broker.submit_order(_BrokerOrder(
                ticker=t, side=_OrderSide.BUY, order_type=_OrderType.STOP, quantity=int(b["qty"]),
                stop_price=stop_px, client_order_id=f"short-stop-{t}-{_uuid.uuid4().hex[:8]}"))
            if o.status in (OrderStatus.REJECTED, OrderStatus.CANCELLED, OrderStatus.EXPIRED):
                raise RuntimeError(f"order {o.status.value}")
            b["stop_order_id"] = o.broker_order_id
            await asyncio.to_thread(_save_short_mirror_book, dict(self._short_book))
            await self._sm_log(f"Buy stop placed: {int(b['qty'])} @ ${stop_px:.2f}", ticker=t)
            return True
        except Exception as e:
            self._short_place_error = str(e)
            why = ""
            if "greater than current price" in str(e):
                why = (refused_note if refused_note is not None
                       else " -- the price is already over it, so the short is bought back instead")
            await self._sm_log(f"Buy stop ${smir.effective_stop(b):.2f} could not be placed: {e}{why}", "error", ticker=t,
                               once_key=once_key)
            return False

    async def _short_record_close(self, t: str, price, qty, reason: str) -> None:
        b = self._short_book.pop(t, None)
        if not b:
            return
        await asyncio.to_thread(_save_short_mirror_book, dict(self._short_book))
        await self._short_resync_value()
        q = abs(float(qty or b["qty"]))
        pnl = smir.short_pnl(float(b["entry_price"]), float(price), q) if price else None
        _append_short_mirror_jsonl(_SHORT_MIRROR_TRADES_PATH, {
            "event": "cover", "at": datetime.now().isoformat(timespec="seconds"), "ticker": t,
            "qty": q, "price": price, "entry_price": b["entry_price"], "entry_date": b.get("entry_date"),
            "pnl": pnl, "reason": reason, "is_paper": self._short_is_paper()})
        self._short_state.setdefault("status", {})[t] = {
            "status": "covered", "reason": reason, "at": datetime.now().isoformat(timespec="seconds")}
        pnl_txt = "P&L unknown" if pnl is None else f"P&L ${pnl:+,.2f}"
        await self._sm_log(f"COVERED {q:g} shares @ {'?' if not price else f'${float(price):.2f}'} "
                           f"(shorted @ ${float(b['entry_price']):.2f}) -- {reason} | {pnl_txt}",
                           "buy" if (pnl or 0) >= 0 else "warning", ticker=t)
        asyncio.create_task(_notify(f"COVER {t} (short mirror)", f"{reason} | {pnl_txt}", tags="white_check_mark"))
        # Recent Exits reloads only on page load or this message (2026-12-17: covers sent none).
        await self.broadcast({"type": "trade_executed", "trade": {
            "ticker": t, "action": "COVER", "status": "filled", "filled_price": price, "shares": q,
            "pnl": None if pnl is None else round(pnl, 2)}})

    async def _short_record_partial(self, t: str, price, qty, reason: str) -> None:
        """Part of a buy-back filled before it was cancelled (CELH 2026-12-02: 8 of 14; XRAY: 1 of 49). Those shares
        are covered for real: their own cover record, the book keeps the rest (the caller sets the new qty)."""
        b = self._short_book.get(t)
        if not b or not price or not qty:
            return
        q = abs(float(qty))
        pnl = smir.short_pnl(float(b["entry_price"]), float(price), q)
        _append_short_mirror_jsonl(_SHORT_MIRROR_TRADES_PATH, {
            "event": "cover", "at": datetime.now().isoformat(timespec="seconds"), "ticker": t, "qty": q,
            "price": price, "entry_price": b["entry_price"], "entry_date": b.get("entry_date"), "pnl": pnl,
            "reason": f"{reason} (part of the order filled)", "partial": True, "is_paper": self._short_is_paper()})
        await self._short_resync_value()
        await self._sm_log(f"COVERED {q:g} of {int(b['qty'])} shares @ ${float(price):.2f} (shorted @ "
                           f"${float(b['entry_price']):.2f}) -- part of the buy-back filled | P&L ${pnl:+,.2f}",
                           "buy" if pnl >= 0 else "warning", ticker=t)
        await self.broadcast({"type": "trade_executed", "trade": {
            "ticker": t, "action": "COVER", "status": "filled", "filled_price": price, "shares": q,
            "pnl": round(pnl, 2)}})

    async def _short_cover(self, t: str, reason: str) -> bool:
        """Cover one short: cancel its buy stop (and confirm), re-read the real position (a
        filled stop already covered it -- buying again would leave the account LONG), then a
        market buy for exactly the short qty, confirmed by the order's own status."""
        if t in self._short_covering or t not in self._short_book:
            return False
        if self._short_book[t].get("cover_order_id"):
            return False      # an earlier buy-back is still unconfirmed: the monitor settles it first
        if (self._short_book[t].get("ah") or {}).get("chasing"):
            return False      # an after-hours buy-back limit is running: _short_after_hours owns this short
        self._short_covering.add(t)
        broker = self.order_manager.broker
        import uuid as _uuid
        try:
            b = self._short_book[t]
            sid = b.get("stop_order_id")
            if sid:
                await broker.cancel_order(sid)
                st = await self._short_wait_terminal(sid, 15)
                if st is not None and st.status == OrderStatus.FILLED:
                    await self._short_record_close(t, st.filled_price, st.filled_quantity, "buy stop filled")
                    return True
                if st is None or st.status not in (OrderStatus.CANCELLED, OrderStatus.EXPIRED, OrderStatus.REJECTED):
                    await self._sm_log(f"Cover deferred -- the buy stop hasn't confirmed cancelled "
                                       f"({getattr(st, 'status', None)})", "warning", ticker=t)
                    return False
                part0 = int(round(float(getattr(st, "filled_quantity", 0) or 0)))
                if part0 > 0 and getattr(st, "filled_price", None):
                    # The stop had filled part of the short before the cancel landed: those shares are covered.
                    await self._short_record_partial(t, st.filled_price, part0, "buy stop filled")
                    b["qty"] = max(0, int(b["qty"]) - part0)
                b["stop_order_id"] = None
                await asyncio.to_thread(_save_short_mirror_book, dict(self._short_book))
            try:
                pos = await broker.get_position(t)
            except Exception as e:
                # GitHub #170 (2026-12-02): "couldn't ask" is not "flat" -- never book a close on a failed read.
                await self._sm_log(f"Couldn't read the {t} position ({e}) -- putting the buy stop back; the next "
                                   f"check retries", "error", ticker=t)
                await self._short_place_stop(t)
                return False
            if pos is None or float(pos.get("shares", 0)) >= 0:
                await self._short_record_close(t, None, b["qty"], f"{reason} -- already flat at the broker")
                return True
            qty = int(round(abs(float(pos["shares"]))))
            self._short_hold_peak()
            order = await broker.submit_order(_BrokerOrder(
                ticker=t, side=_OrderSide.BUY, order_type=_OrderType.MARKET, quantity=qty,
                client_order_id=f"short-cover-{t}-{_uuid.uuid4().hex[:8]}"))
            final = await self._short_wait_terminal(order.broker_order_id, smir.COVER_WAIT_S)
            if final is not None and final.status == OrderStatus.FILLED:
                await self._short_record_close(t, final.filled_price, final.filled_quantity, reason)
                return True
            if final is None or final.status not in (OrderStatus.CANCELLED, OrderStatus.REJECTED,
                                                     OrderStatus.EXPIRED):
                try:
                    await broker.cancel_order(order.broker_order_id)
                except Exception:
                    pass
                final = await self._short_wait_terminal(order.broker_order_id, 15)
                if final is not None and final.status == OrderStatus.FILLED:
                    await self._short_record_close(t, final.filled_price, final.filled_quantity, reason)
                    return True
            if final is None or final.status not in (OrderStatus.CANCELLED, OrderStatus.REJECTED,
                                                     OrderStatus.EXPIRED):
                # 2026-12-02 review: the buy-back's state couldn't be confirmed. A stop placed now could sit beside a
                # still-live market buy and turn the short into a long. Park it; the monitor resolves it first.
                b["cover_order_id"] = order.broker_order_id
                await asyncio.to_thread(_save_short_mirror_book, dict(self._short_book))
                await self._sm_log(f"Couldn't confirm the buy-back order ({getattr(final, 'status', None)}) -- no "
                                   f"second buy order goes in; the next check settles it first", "error", ticker=t)
                return False
            # Not covered: whatever is still short gets its stop back; the next tick retries.
            try:
                pos = await broker.get_position(t)
            except Exception as e:
                part = int(round(float(getattr(final, "filled_quantity", 0) or 0)))
                if 0 < part < qty and getattr(final, "filled_price", None):
                    await self._short_record_partial(t, final.filled_price, part, reason)
                    b["qty"] = max(0, qty - part)
                await self._sm_log(f"Couldn't read the {t} position ({e}) -- putting the buy stop back for "
                                   f"{int(b['qty'])} shares; the next check retries", "error", ticker=t)
                await self._short_place_stop(t)
                return False
            if pos is None or float(pos.get("shares", 0)) >= 0:
                await self._short_record_close(t, getattr(final, "filled_price", None), b["qty"], reason)
                return True
            part = int(round(float(getattr(final, "filled_quantity", 0) or 0))) if final is not None else 0
            if 0 < part < qty and getattr(final, "filled_price", None):
                await self._short_record_partial(t, final.filled_price, part, reason)
            b["qty"] = int(round(abs(float(pos["shares"]))))
            await asyncio.to_thread(_save_short_mirror_book, dict(self._short_book))
            await self._sm_log(f"Cover order didn't fill in {smir.COVER_WAIT_S} s ({getattr(final, 'status', None)})"
                               + (f" -- {part} of {qty} shares bought back" if 0 < part < qty else "")
                               + " -- putting the buy stop back; if the price is already over it, the next check "
                                 "buys it back", "error", ticker=t)
            await self._short_place_stop(t)
            return False
        except Exception as e:
            await self._sm_log(f"Cover failed: {e}", "error", ticker=t)
            return False
        finally:
            self._short_covering.discard(t)

    # ---------------------------------------------------------------- the bot's own stop outside regular hours

    def _short_ah_cfg(self) -> "ahs.AfterHoursConfig":
        return ahs.after_hours_cfg(self.config.get("short_mirror"))

    async def _short_after_hours(self, sessions: list[dict], today: str, hhmm: str) -> None:
        """The bot's own stop outside regular hours (2026-12-08, owner: "since the market is open but the brokers wont
        use stops, we will use the stops from the bot.. and just cover when needed"). Neither broker triggers a
        resting stop outside 9:30-4:00, so from 4:00 am to the open, from the close to 8:00 pm and overnight, once a
        minute: every short's latest trade (Alpaca's free 15-minute-delayed full-market feed) against its own stop
        (smir.effective_stop). Two NEW trades in a row over it (owner's choice B) start a buy-back: the resting stop
        cancelled (confirmed), then an extended-hours limit buy for all the shares, re-priced each minute unfilled
        (ahs.limit_price). Two trades back at or under it end the chase and put the stop back. From open + 5 a chase
        still running hands over to _short_cover (market). State: book["ah"], saved, so a restart settles the saved
        order before anything new goes in. Design: docs/superpowers/specs/2026-12-08-after-hours-short-stops-design.md."""
        now = datetime.now()
        if self._short_ah_read_at is not None and (now - self._short_ah_read_at).total_seconds() < ahs.READ_EVERY_S:
            return
        self._short_ah_read_at = now
        try:
            cfg = self._short_ah_cfg()
        except ValueError as e:
            cfg = ahs.after_hours_cfg(None)
            await self._sm_log(f"After-hours stop settings unreadable ({e}) -- using the defaults", "error",
                               once_key=f"ah-cfg-{today}")
        s_today = sdip.session_for(sessions, today)
        tomorrow = (date.fromisoformat(today) + timedelta(days=1)).isoformat()
        window = ahs.outside_session(bool(s_today), s_today["open"] if s_today else None,
                                     s_today["close"] if s_today else None,
                                     sdip.session_for(sessions, tomorrow) is not None, hhmm)
        regular = bool(s_today and s_today["open"] <= hhmm < s_today["close"]) and self._is_market_open()
        settled = regular and smir.open_settled(sessions, today, hhmm, self._short_cfg())
        mine = [t for t in self._short_book if t not in self._short_covering and t not in self._short_opening]
        changed = False
        if not cfg.enabled:
            # Switched off: a buy-back still running ends and the resting stop goes back. Nothing new starts.
            for t in mine:
                ah = (self._short_book.get(t) or {}).get("ah") or {}
                if not ah.get("chasing"):
                    continue
                await self._sm_log("After-hours stop switched off -- ending the buy-back and putting the buy stop "
                                   "back", "warning", ticker=t)
                self._short_covering.add(t)
                try:
                    if await self._short_ah_end_limit(t) and t in self._short_book:
                        self._short_book[t]["ah"] = {**ahs.new_state(), "last_t": ah.get("last_t")}
                        await asyncio.to_thread(_save_short_mirror_book, dict(self._short_book))
                        await self._short_place_stop(t)
                finally:
                    self._short_covering.discard(t)
            return
        trades: dict = {}
        if window is not None and mine:
            try:
                trades = await self.order_manager.broker.get_latest_trades(mine)
                await self._sm_log(f"After-hours stop watch on ({window}): {len(mine)} short(s), on Alpaca's "
                                   f"15-minute-delayed prices", once_key=f"ah-on-{today}-{window}")
            except Exception as e:
                # A failed read never triggers anything; a buy-back already running still steps below.
                logger.warning("Short mirror: after-hours price read failed: %s", e)
                await self._sm_log(f"After-hours stop watch: couldn't read Alpaca's delayed prices ({e}) -- no "
                                   f"readings this minute", "warning", once_key=f"ah-read-{today}-{hhmm[:4]}")
        for t in mine:
            b = self._short_book.get(t)
            if b is None:
                continue
            old = b.get("ah") or ahs.new_state()
            ah = dict(old)
            if window is not None and t in trades:
                px, when = trades[t]
                ah = ahs.count_reading(ah, px, when, smir.effective_stop(b))
            elif window is None and not ah.get("chasing") and (ah.get("over") or ah.get("under")):
                # Regular hours (the broker's stop has the job) or no trading: a count doesn't carry over. The last
                # trade's time stays, so the same trade never counts twice.
                ah = {**ah, "over": 0, "under": 0}
            if ah != old:
                b["ah"] = ah
                changed = True
            if ah.get("chasing"):
                await self._short_ah_step(t, window, regular, settled, today)
            elif window is not None and ahs.should_start(ah) and not b.get("cover_order_id"):
                await self._short_ah_start(t, window)
        if changed:
            await asyncio.to_thread(_save_short_mirror_book, dict(self._short_book))

    async def _short_ah_start(self, t: str, window: str) -> None:
        """Two new trades over the stop outside regular hours: cancel the resting buy stop and wait for Alpaca to
        confirm it (never two buy orders at once: they flip the short into a long), then a limit buy for the real
        shares short."""
        if t in self._short_covering or t not in self._short_book:
            return
        b = self._short_book[t]
        if b.get("cover_order_id"):
            return      # an earlier buy-back is still unconfirmed: the monitor settles it first
        broker = self.order_manager.broker
        self._short_covering.add(t)
        try:
            stop = smir.effective_stop(b)
            px = float((b.get("ah") or {}).get("px") or 0.0)
            sid = b.get("stop_order_id")
            if sid:
                await broker.cancel_order(sid)
                st = await self._short_wait_terminal(sid, 15)
                if st is not None and st.status == OrderStatus.FILLED:
                    await self._short_record_close(t, st.filled_price, st.filled_quantity, "buy stop filled")
                    return
                if st is None or st.status not in (OrderStatus.CANCELLED, OrderStatus.EXPIRED, OrderStatus.REJECTED):
                    await self._sm_log(f"Over the stop outside regular hours, but the buy stop hasn't confirmed "
                                       f"cancelled ({getattr(st, 'status', None)}) -- no limit goes in; retrying next "
                                       f"minute", "warning", ticker=t, once_key=f"ah-stopwait-{t}-{sid}")
                    return
                part0 = int(round(float(getattr(st, "filled_quantity", 0) or 0)))
                if part0 > 0 and getattr(st, "filled_price", None):
                    await self._short_record_partial(t, st.filled_price, part0, "buy stop filled")
                    b["qty"] = max(0, int(b["qty"]) - part0)
                b["stop_order_id"] = None
                await asyncio.to_thread(_save_short_mirror_book, dict(self._short_book))
            sent = await self._short_ah_send(t, window, 0)
            if sent is not None:
                qty, limit = sent
                msg = (f"Over the stop outside regular hours: buying back {qty} @ limit ${limit:.2f} (last trade "
                       f"${px:.2f}, stop ${stop:.2f})")
                await self._sm_log(msg, "warning", ticker=t)
                asyncio.create_task(_notify(f"BUY BACK {t} (outside regular hours)", msg, priority="high",
                                            tags="warning"))
        except Exception as e:
            await self._sm_log(f"After-hours buy-back failed: {e}", "error", ticker=t)
        finally:
            self._short_covering.discard(t)

    async def _short_ah_send(self, t: str, window: str | None, attempt: int) -> tuple[int, float] | None:
        """Re-read the real position, then a limit buy for exactly the shares short at the last trade + the
        attempt's percent (ahs.limit_price). Returns (shares, limit) once Alpaca has it, else None. A submit that
        raised is looked up by its client id before anything else (it may have reached Alpaca); refused -> the
        resting stop goes back. The caller holds _short_covering."""
        b = self._short_book.get(t)
        if b is None:
            return None
        ah = b.get("ah") or ahs.new_state()
        broker = self.order_manager.broker
        import uuid as _uuid
        try:
            pos = await broker.get_position(t)
        except Exception as e:
            # "couldn't ask" is never "flat": put the stop back, the next readings decide again.
            await self._sm_log(f"Couldn't read the {t} position ({e}) -- putting the buy stop back", "error", ticker=t)
            b["ah"] = {**ahs.new_state(), "last_t": ah.get("last_t")}
            await asyncio.to_thread(_save_short_mirror_book, dict(self._short_book))
            await self._short_place_stop(t)
            return None
        if pos is None or float(pos.get("shares", 0)) >= 0:
            await self._short_record_close(t, None, b["qty"], f"{ahs.REASON} -- already flat at the broker")
            return None
        qty = int(round(abs(float(pos["shares"]))))
        if int(b.get("qty") or 0) > 0:
            # The book was lowered from the orders' own confirmed fills; a position read can lag behind them.
            qty = min(qty, int(b["qty"]))
        b["qty"] = qty
        try:
            cfg = self._short_ah_cfg()
        except ValueError:
            cfg = ahs.after_hours_cfg(None)
        px = float(ah.get("px") or 0.0)
        limit = ahs.limit_price(px, attempt, cfg)
        cid = f"short-ahcover-{t}-{_uuid.uuid4().hex[:8]}"
        self._short_hold_peak()
        # Written down BEFORE it is sent: a restart inside submit_order (an Apply Update) finds the order by its
        # client id first (_short_ah_step), and never sends a second limit beside an untracked one.
        b["ah"] = {**ah, "chasing": True, "order_id": None, "order_cid": cid,
                   "sent_at": datetime.now().isoformat(timespec="seconds"), "attempt": attempt}
        await asyncio.to_thread(_save_short_mirror_book, dict(self._short_book))
        order, why = None, None
        try:
            order = await broker.submit_order(_BrokerOrder(
                ticker=t, side=_OrderSide.BUY, order_type=_OrderType.LIMIT, quantity=qty, limit_price=limit,
                extended_hours=window is not None, client_order_id=cid))
        except Exception as e:
            why = str(e)
            try:
                order = await broker.get_order_by_client_id(cid)
            except Exception as e2:
                # It may or may not be at Alpaca: no stop and no new order until that's known (asked again next minute).
                b["ah"] = {**ah, "chasing": True, "order_id": None, "order_cid": cid,
                           "sent_at": datetime.now().isoformat(timespec="seconds"), "attempt": attempt}
                await asyncio.to_thread(_save_short_mirror_book, dict(self._short_book))
                await self._sm_log(f"The buy-back limit's submit failed ({e}) and Alpaca couldn't be asked whether it "
                                   f"arrived ({e2}) -- nothing new goes in until it's known", "error", ticker=t)
                return None
        if order is not None and order.status in (OrderStatus.REJECTED, OrderStatus.CANCELLED, OrderStatus.EXPIRED):
            why, order = f"order {order.status.value}", None
        if order is None:
            await self._sm_log(f"Alpaca refused the buy-back limit {qty} @ ${limit:.2f} ({why}) -- putting the buy "
                               f"stop back", "error", ticker=t)
            b["ah"] = {**ahs.new_state(), "last_t": ah.get("last_t")}
            await asyncio.to_thread(_save_short_mirror_book, dict(self._short_book))
            await self._short_place_stop(t)
            return None
        b["ah"] = {**ah, "chasing": True, "order_id": order.broker_order_id, "order_cid": None,
                   "sent_at": datetime.now().isoformat(timespec="seconds"), "attempt": attempt}
        await asyncio.to_thread(_save_short_mirror_book, dict(self._short_book))
        if attempt > 0:
            await self._sm_log(f"Buy-back limit re-sent: {qty} @ ${limit:.2f} (last trade ${px:.2f})", "warning",
                               ticker=t, once_key=f"ah-send-{t}-{qty}-{limit:.2f}")
        return qty, limit

    async def _short_ah_step(self, t: str, window: str | None, regular: bool, settled: bool,
                             today: str | None = None) -> None:
        """One minute of a running buy-back. Filled -> the close is recorded. Ended by Alpaca (a DAY order at a
        session edge) -> any part recorded, then re-sent. Live and a minute old -> cancelled (confirmed) and re-sent
        higher. Two trades back under the stop -> the resting stop goes back (refused: keep chasing). Regular hours
        from open + 5 -> hand over to _short_cover (market). Closed for the weekend -> the stop goes back."""
        b = self._short_book.get(t)
        if b is None or t in self._short_covering:
            return
        broker = self.order_manager.broker
        self._short_covering.add(t)
        try:
            ah = b.get("ah") or ahs.new_state()
            oid = ah.get("order_id")
            if not oid and ah.get("order_cid"):
                # A submit that raised: find out whether it reached Alpaca before anything else goes in.
                try:
                    found = await broker.get_order_by_client_id(ah["order_cid"])
                except Exception as e:
                    await self._sm_log(f"Still can't tell whether the last buy-back limit reached Alpaca ({e}) -- "
                                       f"nothing new goes in until it can", "error", ticker=t,
                                       once_key=f"ah-cid-{ah['order_cid']}")
                    return
                ah = {**ah, "order_cid": None, "order_id": found.broker_order_id if found else None}
                b["ah"] = ah
                await asyncio.to_thread(_save_short_mirror_book, dict(self._short_book))
                oid = ah["order_id"]
            live = False
            if oid:
                try:
                    o = await broker.get_order_status(oid)
                except Exception:
                    return          # can't tell: nothing new goes in
                if o.status == OrderStatus.FILLED:
                    await self._short_record_close(t, o.filled_price, o.filled_quantity, ahs.REASON)
                    return
                if o.status in (OrderStatus.CANCELLED, OrderStatus.EXPIRED, OrderStatus.REJECTED):
                    part = int(round(float(getattr(o, "filled_quantity", 0) or 0)))
                    if part > 0 and getattr(o, "filled_price", None):
                        await self._short_record_partial(t, o.filled_price, part, ahs.REASON)
                        b["qty"] = max(0, int(b["qty"]) - part)
                    ah = {**ah, "order_id": None}
                    b["ah"] = ah
                    await asyncio.to_thread(_save_short_mirror_book, dict(self._short_book))
                else:
                    live = True
            if settled:
                # Open + 5: the regular-hours path takes over and buys it back at market, as before.
                if live and not await self._short_ah_end_limit(t):
                    return
                if t not in self._short_book:
                    return
                b["ah"] = {**ahs.new_state(), "last_t": ah.get("last_t")}
                await asyncio.to_thread(_save_short_mirror_book, dict(self._short_book))
                self._short_covering.discard(t)
                await self._short_cover(t, f"{ahs.REASON} -- not filled by the open, bought back at market")
                return
            if live:
                try:
                    age = (datetime.now() - datetime.fromisoformat(str(ah.get("sent_at")))).total_seconds()
                except (TypeError, ValueError):
                    age = 1e9
                if window is None and not ahs.should_stop(ah):
                    return          # 9:30-9:35: the DAY extended-hours limit keeps working until the hand-over
                if not ahs.should_stop(ah) and age < ahs.RESEND_AFTER_S:
                    return
                if not await self._short_ah_end_limit(t):
                    return
                ah = b.get("ah") or ah
            no_window = window is None and not regular
            if no_window and today and ah.get("putback_tried") == today:
                return              # refused today already: once a day until a window opens (no resubmitting)
            if ahs.should_stop(ah) or no_window:
                # Back under the stop (or no trading window left: the weekend or a holiday): the resting stop goes back.
                if await self._short_place_stop(t):
                    b["ah"] = {**ahs.new_state(), "last_t": ah.get("last_t")}
                    await asyncio.to_thread(_save_short_mirror_book, dict(self._short_book))
                    await self._sm_log("Back under the stop -- the buy stop is back and the buy-back ended"
                                       if window is not None else
                                       "No trading until the next session -- the buy stop is back and the buy-back "
                                       "ended", ticker=t)
                    return
                if window is None:
                    if no_window and today:
                        b["ah"] = {**ah, "putback_tried": today}
                        await asyncio.to_thread(_save_short_mirror_book, dict(self._short_book))
                    return          # nothing can be sent now; the next window picks it up again
                # Refused (Alpaca's own price is over the stop): keep chasing; two more readings under try again.
                ah = {**ah, "under": 0}
                b["ah"] = ah
            if window is None:
                return              # 9:30-9:35: the hand-over at open + 5 buys it back at market
            await self._short_ah_send(t, window, int(ah.get("attempt") or 0) + 1)
        except Exception as e:
            await self._sm_log(f"After-hours buy-back step failed: {e}", "error", ticker=t)
        finally:
            self._short_covering.discard(t)

    async def _short_ah_end_limit(self, t: str) -> bool:
        """Cancel the running buy-back limit and wait for Alpaca to confirm it. True once it is gone (any part that
        filled is recorded and the book's share count lowered); False when the short closed (it filled) or the cancel
        can't be confirmed -- then it parks in cover_order_id (no stop or other buy goes in until the monitor settles
        it) and the chase ends. The caller holds _short_covering."""
        b = self._short_book.get(t)
        if b is None:
            return False
        ah = b.get("ah") or ahs.new_state()
        oid = ah.get("order_id")
        broker = self.order_manager.broker
        if not oid and ah.get("order_cid"):
            # A submit that raised: ask Alpaca whether it arrived; "couldn't ask" is never "gone".
            try:
                found = await broker.get_order_by_client_id(ah["order_cid"])
            except Exception:
                return False
            oid = found.broker_order_id if found else None
            ah = {**ah, "order_cid": None, "order_id": oid}
            b["ah"] = ah
        if not oid:
            return True
        try:
            await broker.cancel_order(oid)
        except Exception:
            pass
        o = await self._short_wait_terminal(oid, 15)
        if o is not None and o.status == OrderStatus.FILLED:
            await self._short_record_close(t, o.filled_price, o.filled_quantity, ahs.REASON)
            return False
        if o is None or o.status not in (OrderStatus.CANCELLED, OrderStatus.EXPIRED, OrderStatus.REJECTED):
            b["cover_order_id"] = oid
            b["ah"] = {**ahs.new_state(), "last_t": ah.get("last_t")}
            await asyncio.to_thread(_save_short_mirror_book, dict(self._short_book))
            await self._sm_log(f"Couldn't confirm the buy-back limit cancelled ({getattr(o, 'status', None)}) -- no "
                               f"other buy order goes in; the next check settles it first", "error", ticker=t)
            return False
        part = int(round(float(getattr(o, "filled_quantity", 0) or 0)))
        if part > 0 and getattr(o, "filled_price", None):
            await self._short_record_partial(t, o.filled_price, part, ahs.REASON)
            b["qty"] = max(0, int(b["qty"]) - part)
        b["ah"] = {**ah, "order_id": None}
        await asyncio.to_thread(_save_short_mirror_book, dict(self._short_book))
        return True

    async def _manual_short_cover(self, t: str) -> tuple[bool, str]:
        """The owner ends a short by hand from the dashboard (2026-12-02, owner: "on aitrading i can not
        manually end a trade" -- the shorts had no Sell button). The bot's own buy-back
        (_short_cover: cancel the buy stop and confirm it, re-read the real position, a market
        buy for exactly the shares short, confirmed by the order's own status; unfilled -> the
        stop goes back). Regular session hours only, from Alpaca's calendar so half-days close
        on time: a market buy outside them would sit waiting for the open."""
        t = (t or "").strip().upper()
        if not self.broker_connected:
            return False, "Broker not connected"
        if t not in self._short_book:
            return False, f"No short position in {t}"
        if t in self._short_covering:
            return False, f"{t} is already being bought back"
        is_open, hours = await self._short_hours_now()
        if not is_open:
            return False, f"The market is closed -- a short can be bought back by hand from {hours}"
        await self._sm_log("Manual cover requested from the dashboard -- buying it back at market", ticker=t)
        if await self._short_cover(t, "manual cover"):
            return True, ""
        return False, f"{t} wasn't bought back (see the AI log) -- its stop is still in place"

    async def _short_hours_now(self) -> tuple[bool, str]:
        """(regular session open right now, its hours in words) from Alpaca's calendar, so half-days close on time.
        A market order to short or cover by hand outside them would sit waiting for the open."""
        try:
            sessions = await self._stress_dip_sessions()
        except Exception:
            sessions = []
        now = self._now_et()
        s_today = sdip.session_for(sessions, now.date().isoformat())
        hhmm = now.strftime("%H:%M")
        hours = (f"{s_today['open'].lstrip('0')} to {s_today['close']} ET today" if s_today
                 else "9:30 to 16:00 ET on market days")
        return bool(s_today and s_today["open"] <= hhmm < s_today["close"] and self._is_market_open()), hours

    async def _short_live_price(self, t: str) -> float:
        """The live price for a short: Alpaca's quote, else the market-data quote; 0.0 when neither is usable."""
        price = 0.0
        try:
            price = float(await self.order_manager.broker.get_quote(t) or 0.0)
        except Exception:
            price = 0.0
        if not is_usable_price(price) or price <= 0:
            try:
                q = await self.market_data.get_quote(t)
                price = float(getattr(q, "price", 0.0) or 0.0)
            except Exception:
                price = 0.0
        return price if is_usable_price(price) and price > 0 else 0.0

    async def _manual_short_blocker(self, t: str) -> str:
        """Why a short by hand can't open now ("" = it can), 2026-12-08. The mirror entries' own refusals: the long side,
        an open order, Alpaca's borrow flags (easy to borrow only: no borrow fees), the account's shorting switch, the
        mirror's drawdown halt. Left to the owner: no Claude check, no slot or sector limit, either mode."""
        if not self.broker_connected or not self.order_manager:
            return "Broker not connected"
        if self.stopped:
            return "The bot is stopped -- press Start first (a stopped bot doesn't manage a short)"
        if t in self._short_book or t in self._short_opening:
            return f"{t} is already shorted"
        if t in self._short_covering:
            return f"{t} is being bought back right now"
        if t in self.portfolio.positions or t in self._stress_dip_book or t in self._pending_buy_reservations:
            return f"You own {t} -- sell it first (one stock can't be held long and short at once)"
        cfg = self._short_cfg()
        if sdip.drawdown_halted(self.portfolio.total_value, self.portfolio.peak_value, cfg.drawdown_halt_pct):
            return f"The account is {cfg.drawdown_halt_pct:.0f}%+ below its peak -- no new shorts"
        broker = self.order_manager.broker
        try:
            if not await broker.get_shorting_enabled():
                return "The Alpaca account has shorting turned off"
        except Exception as e:
            return f"Couldn't read the account's shorting setting ({e})"
        try:
            flags = await broker.get_asset_flags(t)
        except Exception as e:
            return f"Couldn't ask Alpaca whether {t} can be shorted ({e})"
        if not flags.get("tradable"):
            return f"Alpaca doesn't trade {t}"
        if not flags.get("shortable"):
            return f"Alpaca won't let {t} be shorted"
        if not flags.get("easy_to_borrow"):
            return f"{t} is hard to borrow at Alpaca -- the bot only shorts easy-to-borrow stocks (no borrow fees)"
        try:
            open_orders = await broker.get_open_orders()
        except Exception as e:
            return f"Couldn't read open orders ({e})"
        if any(o.get("ticker") == t for o in open_orders):
            return f"{t} already has an open order at Alpaca"
        return ""

    async def _manual_short_room(self, qty: int, price: float, cfg) -> str:
        """The account's room for a new short ("" = room): longs + shorts + this one under max_gross_exposure_pct
        (GitHub #169), and Alpaca's buying power at 3% over the price (its documented check for a market short)."""
        long_value = sum(float(pp.shares) * float(pp.current_price) for pp in self.portfolio.positions.values())
        short_value = float(getattr(self.portfolio, "short_liability", 0.0) or 0.0)
        equity = float(self.portfolio.total_value)
        if not smir.gross_exposure_ok(long_value, short_value, qty * price, equity, cfg.max_gross_exposure_pct):
            return (f"Longs ${long_value:,.0f} + shorts ${short_value:,.0f} + this ${qty * price:,.0f} would pass "
                    f"{cfg.max_gross_exposure_pct:g}% of the account (${equity:,.0f})")
        try:
            acct = await self.order_manager.broker.get_account()
        except Exception as e:
            return f"Couldn't read buying power ({e})"
        if acct.buying_power < qty * price * 1.03:
            return f"Not enough buying power (${acct.buying_power:,.0f})"
        return ""

    async def _manual_short_quote(self, ticker, dollars=None, shares=None) -> dict:
        """+ Trade's SHORT tab, step 1 (2026-12-08, owner: "also in the +trade button i could trade long, no option for
        shorting", then "Manage like mirror"): what a short of `dollars` -- or of `shares` (owner: "maybe just make a
        choice between number of stocks or a price") -- would be. Whole shares only (Alpaca has no fractional
        shorts), the mirror's 3 x ATR buy stop, sized no bigger than the risk rule lets a manual buy be. Places
        nothing; raises ValueError with the reason it can't. The quote is good for 60 s (_manual_short_open)."""
        import re as _re
        import uuid as _uuid
        t = str(ticker or "").strip().upper()
        if not _re.fullmatch(r"[A-Z][A-Z.\-]{0,9}", t):
            raise ValueError("Enter a stock symbol")
        by_shares = shares is not None and shares != ""
        try:
            if isinstance(shares if by_shares else dollars, bool):
                raise ValueError
            want = float(shares if by_shares else dollars)
        except (TypeError, ValueError):
            raise ValueError("Enter a number of shares" if by_shares else "Enter a dollar amount")
        if not is_usable_price(want) or want <= 0:
            raise ValueError("Enter a number of shares" if by_shares else "Enter a dollar amount")
        if by_shares and want != int(want):
            raise ValueError("Alpaca shorts whole shares only -- enter a whole number of shares")
        why = await self._manual_short_blocker(t)
        if why:
            raise ValueError(why)
        price = await self._short_live_price(t)
        if price <= 0:
            raise ValueError(f"No live price for {t}")
        cfg = self._short_cfg()
        today = self._now_et().date().isoformat()
        basis = _manual_short_basis(await asyncio.to_thread(_sd_manual_short_rows, t), today)
        atr, ref = float(basis["atr"] or 0.0), float(basis["ref_close"] or 0.0)
        stop_pct = smir.stop_distance_pct(atr, ref, cfg)
        stop = smir.short_stop_price(price, atr, ref, cfg)
        # The manual buy's own cap, mirrored: risk per share is stop - price for a short.
        cap = float(self.risk_manager.calculate_position_size(price, 2 * price - stop, self.portfolio.total_value))
        if by_shares:
            qty = min(int(want), smir.short_qty(cap, price))
            capped = qty < int(want)
            if qty < 1:
                raise ValueError(f"One share (${price:.2f}) is more than ${cap:,.0f} (the most one trade may risk)")
        else:
            use = min(want, cap)
            qty = smir.short_qty(use, price)
            capped = use < want
            if qty < 1:
                raise ValueError(f"One share (${price:.2f}) is more than ${use:,.0f}"
                                 + (" (the most one trade may risk)" if capped else ""))
        room = await self._manual_short_room(qty, price, cfg)
        if room:
            raise ValueError(room)
        facts = await asyncio.to_thread(_sd_ticker_facts, t)
        warnings = []
        soon, edate = await self._earnings_soon(t, cfg.earnings_block_days)
        if soon:
            warnings.append(f"Earnings on {edate} -- gap risk is high")
        exdiv = facts.get("ex_dividend_date") or ""
        if smir.date_within(exdiv, today, cfg.ex_dividend_block_days):
            warnings.append(f"Ex-dividend on {exdiv} -- a short owes the dividend")
        if facts.get("calendar_ok") is False:
            warnings.append("Yahoo's earnings/dividend dates couldn't be read")
        if not self._market_pause_active():
            warnings.append("Long mode -- the bot itself isn't shorting now; this short is still managed like its own")
        if basis["atr"] is None:
            warnings.append(f"Too little price history for its normal stop -- the widest one ({stop_pct:.0f}%) is used")
        is_open, hours = await self._short_hours_now()
        conf_id = f"short_{t}_{_uuid.uuid4().hex[:8]}"
        self._manual_short_pending[conf_id] = {
            "ticker": t, "qty": qty, "atr": atr, "ref_close": ref, "signal_date": basis["signal_date"],
            "rsi2": basis["rsi2"], "stop_pct": stop_pct, "sector": facts.get("sector") or "",
            "company": facts.get("company") or t, "created_at": datetime.now()}
        return {"confirmation_id": conf_id, "ticker": t, "price": price, "shares": qty,
                "dollars": round(qty * price, 2), "capped": capped, "by": "shares" if by_shares else "dollars",
                "requested": int(want) if by_shares else want, "stop": stop,
                "stop_pct": round(stop_pct, 2), "max_hold_sessions": smir.max_hold(cfg), "exit_mode": cfg.exit_mode,
                "warnings": warnings, "market_open": is_open, "hours": hours}

    async def _manual_short_open(self, conf_id: str) -> tuple[bool, str]:
        """+ Trade's SHORT tab, step 2: the owner confirmed a quote. Every check runs again at the live price, in
        regular hours only, then _short_open_position (the mirror's own order path, manual=True)."""
        now = datetime.now()
        for k in [k for k, v in self._manual_short_pending.items() if (now - v["created_at"]).total_seconds() > 120]:
            self._manual_short_pending.pop(k, None)
        p = self._manual_short_pending.pop(conf_id or "", None)
        if not p or (now - p["created_at"]).total_seconds() > 60:
            return False, "The quote expired (60 s) -- get a new quote"
        t = p["ticker"]
        if t in self._confirm_in_progress:
            return False, f"Another order for {t} is already going in"
        self._confirm_in_progress.add(t)
        try:
            is_open, hours = await self._short_hours_now()
            if not is_open:
                return False, f"The market is closed -- a short can be opened by hand from {hours}"
            why = await self._manual_short_blocker(t)
            if why:
                return False, why
            price = await self._short_live_price(t)
            if price <= 0:
                return False, f"No live price for {t}"
            cfg = self._short_cfg()
            qty = int(p["qty"])
            room = await self._manual_short_room(qty, price, cfg)
            if room:
                return False, room
            await self._sm_log(f"Short by hand requested from + Trade: {qty} shares at market", ticker=t)
            opened = await self._short_open_position(
                t, qty, price, cfg, self._now_et().date().isoformat(), atr=p["atr"], ref_close=p["ref_close"],
                signal_date=p["signal_date"], stop_pct=p["stop_pct"], sector=p["sector"], company=p["company"],
                vix=(self._short_state or {}).get("vix_close"), rsi2=p["rsi2"],
                reason="Shorted by hand from + Trade", manual=True)
            return (True, "") if opened else (False, f"{t} wasn't shorted (see the AI log)")
        finally:
            self._confirm_in_progress.discard(t)

    async def _short_find_cover_price(self, t: str, b: dict):
        """GitHub #173: a short that went flat some other way (a manual cover at Alpaca, a missed fill) -- the price of
        the latest filled buy of it since the short opened, or None (the record then says P&L unknown)."""
        try:
            orders = await self.order_manager.broker.get_closed_orders([t])
        except Exception:
            return None
        fill = smir.latest_cover_fill(orders, t, str(b.get("at") or ""))
        return fill["filled_avg_price"] if fill else None

    async def _short_peak_from_snapshot(self, before: list[dict]) -> None:
        """GitHub #181 (2026-12-02): the peak used to stay frozen the whole time any short was open (up to 20
        sessions). Here cash is read between two positions reads; only when no share count changed across them and
        the bot's long book matches Alpaca's does the peak ratchet, so a half-updated value can't set a phantom
        peak. Skipped while a short order is in flight.
        2026-12-10: both reads must also hold every short in the book. From ~2:59 to 3:11 ET Alpaca's positions read
        came back without any of the 19 shorts; both reads agreed, cash still held the short proceeds, and the peak
        jumped to $18,018 against real equity of $10,311 (a false 42.77% drawdown that blocked every buy path)."""
        if self._short_opening or self._short_covering or getattr(self.portfolio, "_rotation_in_progress", False):
            return
        broker = self.order_manager.broker
        try:
            cash = (await broker.get_account()).cash
            after = await broker.get_positions()
        except Exception:
            return

        def counts(ps):
            return {p["ticker"]: round(float(p.get("shares", 0) or 0), 6) for p in ps}

        a = counts(after)
        longs_local = {t: round(float(pos.shares), 6) for t, pos in self.portfolio.positions.items()}
        if (counts(before) != a or {t: q for t, q in a.items() if q > 0} != longs_local or not is_usable_price(cash)
                or not smir.book_shorts_all_present(after, self._short_book)):
            return
        self.portfolio.short_liability = smir.short_liability(after)
        self.portfolio.cash = cash
        tv = self.portfolio.total_value
        if is_usable_price(tv) and tv > self.portfolio.peak_value:
            self.portfolio.peak_value = tv

    async def _short_cover_unknown(self, t: str) -> None:
        """The accidental-short guard's cover: a short the mirror never opened (e.g. a
        long-side double sell once shorting is on). Market buy back exactly what's short.
        2026-12-02 review: it used to send a market buy, wait 30 s and never cancel, and the guard fired again
        every tick -- a slow fill (the open) stacked a second buy and could flip the short to a long. Now: never
        while a buy order for the stock is open at Alpaca, 90 s to fill, then cancel and confirm."""
        import uuid as _uuid
        if t in self._short_covering:
            return
        self._short_covering.add(t)
        broker = self.order_manager.broker
        try:
            try:
                open_orders = await broker.get_open_orders()
                pos = await broker.get_position(t)
            except Exception as e:
                await self._sm_log(f"Accidental-short guard: couldn't read Alpaca ({e}) -- retrying next check",
                                   "warning", ticker=t, once_key=f"unknown-read-{t}")
                return
            if any(o["ticker"] == t and str(o.get("side", "")).lower().endswith("buy") for o in open_orders):
                await self._sm_log("Accidental-short guard: a buy order for it is already open at Alpaca -- not "
                                   "sending another", "warning", ticker=t, once_key=f"unknown-open-{t}")
                return
            if pos is None or float(pos.get("shares", 0)) >= 0:
                return
            qty = abs(float(pos["shares"]))
            order = await broker.submit_order(_BrokerOrder(
                ticker=t, side=_OrderSide.BUY, order_type=_OrderType.MARKET, quantity=qty,
                client_order_id=f"short-guard-{t}-{_uuid.uuid4().hex[:8]}"))
            final = await self._short_wait_terminal(order.broker_order_id, smir.COVER_WAIT_S)
            if final is None or final.status not in (OrderStatus.FILLED, OrderStatus.CANCELLED,
                                                     OrderStatus.REJECTED, OrderStatus.EXPIRED):
                try:
                    await broker.cancel_order(order.broker_order_id)
                except Exception:
                    pass
                final = await self._short_wait_terminal(order.broker_order_id, 15)
            got = float(getattr(final, "filled_quantity", 0) or 0)
            px = getattr(final, "filled_price", None)
            await self._sm_log(f"Accidental-short guard: bought back {got:g} of {qty:g} shares"
                               + (f" @ ${float(px):.2f}" if px else "")
                               + f" ({getattr(final, 'status', None)})"
                               + ("" if got >= qty else " -- the next check retries the rest"),
                               "error", ticker=t)
        finally:
            self._short_covering.discard(t)

    async def _short_monitor(self, sessions: list[dict], today: str, hhmm: str) -> None:
        """Every tick: reconcile the short book with Alpaca, keep a resting buy stop under every
        short, and catch any short the mirror didn't open."""
        broker = self.order_manager.broker
        cfg = self._short_cfg()
        try:
            positions = await broker.get_positions()
        except Exception:
            return
        s_today = sdip.session_for(sessions, today)
        regular = bool(s_today and s_today["open"] <= hhmm < s_today["close"]) and self._is_market_open()
        # 2026-12-02: no market buy-back of a short that still has its resting stop until open + 5 (9:35) -- this
        # paper account barely fills market orders in the first minutes (smir.open_settled).
        settled = regular and smir.open_settled(sessions, today, hhmm, cfg)
        shorts = {p["ticker"]: p for p in positions if float(p.get("shares", 0)) < 0}

        # Accidental-short guard (two ticks in a row, so an in-flight open never trips it).
        unknown = smir.unknown_shorts(positions, self._short_book, self._short_opening | self._short_covering)
        for t in list(self._short_unknown_seen):
            if t not in unknown:
                self._short_unknown_seen.pop(t, None)
        for t in unknown:
            self._short_unknown_seen[t] = self._short_unknown_seen.get(t, 0) + 1
            if self._short_unknown_seen[t] < 2:
                continue
            await self._sm_log(f"ACCIDENTAL SHORT: {shorts[t]['shares']:g} shares short that the short mirror "
                               f"didn't open" + (" -- buying it back now" if regular else
                                                  " -- will buy it back at the open"),
                               "error", ticker=t, once_key=f"unknown-{t}-{today}")
            if regular and self.config["trading"].get("auto_execute", False):
                try:
                    await self._short_cover_unknown(t)
                except Exception as e:
                    await self._sm_log(f"Accidental-short buy-back failed: {e}", "error", ticker=t)

        if not self._short_book:
            return
        # A resting buy stop can fill at any moment; keep the general update_peak() from ratcheting on a
        # half-updated value while shorts are open (the 20% halt stays honest). GitHub #181: the peak still
        # ratchets here, from cash and positions read back to back with nothing changing in between.
        self._short_hold_peak()
        await self._short_peak_from_snapshot(positions)
        try:
            open_orders = await broker.get_open_orders()
            open_ids = {o["order_id"] for o in open_orders}
        except Exception:
            open_ids = None
        changed = False
        for t, b in list(self._short_book.items()):
            if t in self._short_covering or t in self._short_opening:
                continue
            if (b.get("ah") or {}).get("chasing"):
                continue          # an after-hours buy-back limit is running: no stop goes in beside it
            coid = b.get("cover_order_id")
            if coid:
                # A buy-back whose state couldn't be confirmed (2026-12-02 review): settle it before anything else
                # can put another buy order in for this short.
                try:
                    cst = await broker.get_order_status(coid)
                except Exception:
                    continue
                if cst.status == OrderStatus.FILLED:
                    await self._short_record_close(t, cst.filled_price, cst.filled_quantity, "bought back")
                    continue
                if cst.status not in (OrderStatus.CANCELLED, OrderStatus.EXPIRED, OrderStatus.REJECTED):
                    try:
                        await broker.cancel_order(coid)
                    except Exception:
                        pass
                    continue          # the next check confirms the cancel
                cpart = int(round(float(cst.filled_quantity or 0)))
                if cpart > 0 and cst.filled_price:
                    await self._short_record_partial(t, cst.filled_price, cpart, "bought back")
                b.pop("cover_order_id", None)
                changed = True
            p = shorts.get(t)
            if p is None:
                try:
                    age = (datetime.now() - datetime.fromisoformat(b.get("at"))).total_seconds()
                except Exception:
                    age = 999
                if age < 90:
                    continue      # just opened -- the positions endpoint may lag a moment
                # GitHub #173 (2026-12-02): one positions read without the short isn't proof it closed. Ask for the
                # position itself; only Alpaca's "no position" (404) counts, and a read error waits for next check.
                try:
                    pos1 = await broker.get_position(t)
                except Exception:
                    continue
                if pos1 is not None and float(pos1.get("shares", 0)) < 0:
                    continue
                sid = b.get("stop_order_id")
                st = None
                if sid:
                    try:
                        st = await broker.get_order_status(sid)
                    except Exception:
                        pass
                proof = None
                if st is None or st.status != OrderStatus.FILLED:
                    # 2026-12-10 (UNM): Alpaca's "no position" alone isn't proof either. From ~2:59 to 3:11 ET both
                    # position reads said none of the 19 shorts existed while every one was still open; this
                    # cancelled all 19 buy stops (in regular hours it would have booked 19 closes, and the
                    # accidental-short guard would have bought all 19 back once they reappeared). A short only
                    # closes through a buy: with no filled buy of it since it opened, the short and its stop stay.
                    try:
                        orders = await broker.get_closed_orders([t])
                    except Exception:
                        continue
                    proof = smir.latest_cover_fill(orders, t, str(b.get("at") or ""))
                    if proof is None:
                        await self._sm_log("Alpaca says there's no position, but no buy of it has filled since the "
                                           "short opened -- treating it as a bad read: the short and its buy stop "
                                           "stay as they are", "warning", ticker=t,
                                           once_key=f"flat-noproof-{t}-{today}")
                        continue
                self._short_hold_peak()
                price, q, why = None, b["qty"], "position closed at the broker"
                if sid:
                    if st is None or st.status != OrderStatus.FILLED:
                        # Closed some other way: its buy stop must not stay alive (it could open a long later).
                        try:
                            await broker.cancel_order(sid)
                        except Exception:
                            pass
                        st = await self._short_wait_terminal(sid, 10)
                    if st is not None and st.status == OrderStatus.FILLED:
                        price, q, why = st.filled_price, st.filled_quantity, "buy stop filled"
                    elif st is None or st.status not in (OrderStatus.CANCELLED, OrderStatus.EXPIRED,
                                                         OrderStatus.REJECTED):
                        await self._sm_log(f"Flat at Alpaca, but its buy stop hasn't confirmed cancelled "
                                           f"({getattr(st, 'status', None)}) -- retrying next check", "error",
                                           ticker=t, once_key=f"flat-stop-{t}")
                        continue
                if price is None and proof is not None:
                    price = proof["filled_avg_price"]
                if price is None:
                    price = await self._short_find_cover_price(t, b)
                await self._short_record_close(t, price, q, why)
                continue
            b["last_price"] = float(p.get("current_price") or b.get("last_price") or 0.0)
            b["unrealized_pnl"] = float(p.get("unrealized_pnl") or 0.0)
            if p.get("lastday_price"):
                b["lastday_price"] = float(p["lastday_price"])
            changed = True
            real_qty = int(round(abs(float(p["shares"]))))
            if real_qty != int(b["qty"]) and b.get("stop_order_id"):
                # RCUS 2026-12-02: its resting stop filled in pieces at the open (26 short -> 17 -> flat). A stop
                # part-way through filling is left to finish -- cancelling it to resize would drop the filled part.
                try:
                    st0 = await broker.get_order_status(b["stop_order_id"])
                except Exception:
                    st0 = None
                if st0 is not None and st0.status == OrderStatus.PARTIAL:
                    await self._sm_log(f"The buy stop is filling ({real_qty} of {int(b['qty'])} shares still short)"
                                       f" -- leaving it to finish", ticker=t, once_key=f"stopfill-{t}-{today}")
                    continue
            if real_qty != int(b["qty"]):
                await self._sm_log(f"Share count {int(b['qty'])} -> {real_qty} at the broker -- resizing the stop",
                                   "warning", ticker=t, once_key=f"resize-{t}-{int(b['qty'])}-{real_qty}")
                self._short_hold_peak()
                if b.get("stop_order_id"):
                    # GitHub #168 (2026-12-02): only drop the old stop once Alpaca confirms it cancelled. A second
                    # buy stop beside a live first one covers the short and then opens a long.
                    old_sid = b["stop_order_id"]
                    try:
                        await broker.cancel_order(old_sid)
                    except Exception:
                        pass
                    rst = await self._short_wait_terminal(old_sid, 10)
                    if rst is not None and rst.status == OrderStatus.FILLED:
                        continue      # it filled first: the position read drops it next tick
                    if rst is None or rst.status not in (OrderStatus.CANCELLED, OrderStatus.EXPIRED,
                                                         OrderStatus.REJECTED):
                        await self._sm_log(f"Resize waits -- the old buy stop hasn't confirmed cancelled "
                                           f"({getattr(rst, 'status', None)}); retrying next check", "warning",
                                           ticker=t, once_key=f"resize-wait-{t}-{real_qty}")
                        continue
                    b["stop_order_id"] = None
                b["qty"] = real_qty
            # exit_mode "tighten" (2026-11-28, owner: "like in aidaytrading", "live every minute"):
            # in regular hours the lowest price since the short follows the live price and the
            # trail tightens (smir.short_tighten_trail_price -- AIDayTrading's math). Only DOWN, by
            # tighten_min_move_pct+, at most once a minute per short; the code below then moves the
            # resting buy stop in place, or covers if the price is already over it.
            if cfg.exit_mode == "tighten" and regular and is_usable_price(b["last_price"]) and b["last_price"] > 0:
                entry = float(b["entry_price"])
                prev_low = float(b["trail_low"]) if is_usable_price(b.get("trail_low")) and b.get("trail_low") else entry
                best = min(entry, prev_low, float(b["last_price"]))
                b["trail_low"] = best
                start = sdip.tighten_start(
                    b.get("stop_pct") or smir.stop_distance_pct(b.get("atr") or 0, b.get("ref_close") or 0, cfg), cfg)
                new = smir.short_tighten_trail_price(entry, best, start, cfg)
                try:
                    last = datetime.fromisoformat(b["live_trail_at"]) if b.get("live_trail_at") else None
                except (TypeError, ValueError):
                    last = None
                if (smir.short_tighten_should_move(smir.effective_stop(b), new, cfg.tighten_min_move_pct)
                        and (last is None or (datetime.now() - last).total_seconds() >= 60)):
                    old = smir.effective_stop(b)
                    b["trail"] = new
                    b["live_trail_at"] = datetime.now().isoformat(timespec="seconds")
                    await self._sm_log(f"Trail tightened to ${new:.2f} (was ${old:.2f}) -- low since the short "
                                       f"${best:.2f} ({100.0 * (1 - best / entry):.1f}% under it)", "success",
                                       ticker=t)
            if open_ids is None:
                continue
            sid = b.get("stop_order_id")
            want_px = smir.effective_stop(b)
            if sid and sid in open_ids:
                resting = next((o for o in open_orders if o["order_id"] == sid), None)
                rest_px = float((resting or {}).get("stop_price") or 0.0)
                if (rest_px and want_px < rest_px - 0.005 and self._exit_order_maintenance_window_open()):
                    # The trail came down: move the resting buy stop to it (in place; Alpaca gives the
                    # replacement a new id). Price already over it in regular hours = cover now.
                    if settled and b["last_price"] >= want_px:
                        await self._short_cover(t, f"price ${b['last_price']:.2f} is over the trail ${want_px:.2f}")
                        continue
                    # Outside regular hours (2026-12-01): Alpaca rejects a stop the price is already through (this
                    # account's own "stop price must be ... current price" rejections), and a stop only triggers in
                    # regular hours anyway. Keep the resting stop; at the open the branch above buys it back.
                    refused_key = f"{today}|{want_px:.2f}"
                    at = (sdip.add_minutes(s_today["open"], cfg.entry_delay_minutes) if s_today else "9:35").lstrip("0")
                    if not settled and b["last_price"] >= want_px:
                        await self._sm_log(f"Price ${b['last_price']:.2f} is already over the new buy stop ${want_px:.2f}"
                                           f" -- keeping the current stop and buying it back at {at}"
                                           f" (Alpaca fills market orders slowly right after the open)",
                                           "warning", ticker=t, once_key=f"over-{t}-{refused_key}-{regular}")
                        continue
                    if not settled and self._short_move_refused.get(t) == refused_key:
                        continue
                    new_id = await broker.replace_order(sid, stop_price=want_px)
                    refusal = getattr(broker, "last_replace_error", None)   # read before the next await
                    if new_id:
                        self._short_move_refused.pop(t, None)
                        b["stop_order_id"] = new_id
                        await self._sm_log(f"Buy stop moved down to the trail: ${rest_px:.2f} -> ${want_px:.2f}",
                                           ticker=t)
                    elif not settled:
                        # Refused outside regular hours or in the first 5 minutes: cancelling would leave the short
                        # with no stop. Keep it; from 9:35 it moves (or the short is bought back if over it).
                        # The log gives Alpaca's own reason (2026-12-02: its premarket price was already over the
                        # new stop while the bot's price wasn't, and the old text blamed after-hours limits).
                        self._short_move_refused[t] = refused_key
                        refusal = ("Alpaca's price is already over it" if refusal and "greater than current price"
                                   in refusal else f"Alpaca said: {refusal}" if refusal else "no reason given")
                        await self._sm_log(f"Alpaca refused moving the buy stop to ${want_px:.2f} ({refusal}) -- keeping"
                                           f" the current stop (${rest_px:.2f}); at {at} it's moved, or the short is"
                                           f" bought back if the price is over it",
                                           "warning", ticker=t, once_key=f"refused-{t}-{refused_key}")
                    else:
                        try:
                            await broker.cancel_order(sid)
                        except Exception:
                            pass
                        st = await self._short_wait_terminal(sid, 10)
                        if st is not None and st.status == OrderStatus.FILLED:
                            continue          # it filled first: the position read drops it next tick
                        if st is None or st.status not in (OrderStatus.CANCELLED, OrderStatus.EXPIRED,
                                                           OrderStatus.REJECTED):
                            # GitHub #168 (2026-12-02): never place a second stop beside an unconfirmed first one.
                            await self._sm_log(f"Moving the buy stop waits -- the old one hasn't confirmed cancelled "
                                               f"({getattr(st, 'status', None)}); retrying next check", "warning",
                                               ticker=t, once_key=f"move-wait-{t}-{refused_key}")
                            continue
                        mpart = int(round(float(getattr(st, "filled_quantity", 0) or 0)))
                        if mpart > 0 and getattr(st, "filled_price", None):
                            await self._short_record_partial(t, st.filled_price, mpart, "buy stop filled")
                            b["qty"] = max(0, int(b["qty"]) - mpart)
                        b["stop_order_id"] = None
                        if not await self._short_place_stop(t) and regular:
                            await self._short_cover(t, "the trailing buy stop could not be placed")
                continue
            if sid:
                try:
                    st = await broker.get_order_status(sid)
                except Exception:
                    continue          # couldn't read it: never place a second stop on a guess (GitHub #168)
                if st.status == OrderStatus.FILLED:
                    continue          # the position read above will drop it next tick
                if st.status not in (OrderStatus.CANCELLED, OrderStatus.EXPIRED, OrderStatus.REJECTED):
                    # Still live (the open-orders read missed it, or it was replaced and the new id was lost):
                    # adopt the resting buy stop if there is one, otherwise leave it and look again next check.
                    adopt = next((o for o in open_orders if o["ticker"] == t
                                  and str(o.get("side", "")).lower().endswith("buy")
                                  and "stop" in str(o.get("type", "")).lower()), None)
                    if adopt:
                        b["stop_order_id"] = adopt["order_id"]
                        changed = True
                    continue
                spart = int(round(float(st.filled_quantity or 0)))
                if spart > 0 and st.filled_price:
                    await self._short_record_partial(t, st.filled_price, spart, "buy stop filled")
                    b["qty"] = max(0, int(b["qty"]) - spart)
                b["stop_order_id"] = None
            if regular and b["last_price"] >= want_px:
                await self._short_cover(t, f"price ${b['last_price']:.2f} is at or over the stop "
                                           f"${want_px:.2f} with no resting stop")
                continue
            # 2026-12-10 (UNM): Alpaca refuses a buy stop under its OWN quote, and outside regular hours (or in the
            # first minutes) that quote can sit over the stop while the real price doesn't: UNM's $78.60 was refused
            # all pre-market with its last trade $77.30, and the bot re-sent it and logged an error every 30 s.
            # Before open + 5 a refusal never buys the short back (the price check just above still does, on the
            # bot's own price). Outside regular hours a price refusal is tried once per day and stop price while the
            # after-hours watch guards the level; from the open the stop goes in, or the short is bought back.
            refused_key = f"{today}|{want_px:.2f}"
            if not regular and b.get("stop_refused") == refused_key:
                continue
            note = None
            if not settled:
                at = (sdip.add_minutes(s_today["open"], cfg.entry_delay_minutes) if s_today else "9:35").lstrip("0")
                note = (f" -- Alpaca's own quote is over it, the bot's last price is ${b['last_price']:.2f}; "
                        + ("the after-hours watch keeps guarding it, and at the open the stop goes in, or the short "
                           "is bought back if the price is over it" if not regular
                           else f"trying again each check; from {at} the short is bought back if it still can't "
                                f"be placed"))
            if await self._short_place_stop(t, refused_note=note,
                                            once_key=None if settled else f"place-refused-{t}-{refused_key}-{regular}"):
                if b.pop("stop_refused", None) is not None:
                    changed = True
                continue
            if settled:
                await self._short_cover(t, "the buy stop could not be re-placed")
            elif not regular and "greater than current price" in self._short_place_error:
                b["stop_refused"] = refused_key
                changed = True
        if changed:
            await asyncio.to_thread(_save_short_mirror_book, dict(self._short_book))

    async def _short_update_trails(self, sessions: list[dict], today: str, hhmm: str) -> None:
        """exit_mode "trail" (2026-11-27, the short side mirrors the long): once the newest
        session's daily bars are final, lower each short's trailing buy stop from the lowest low
        since the short (the short day included) -- the dip-buyer's stepped curve mirrored
        (smir.short_trail_price). Never raised. It lives in book["trail"]; _short_monitor moves
        the resting buy stop down to it when the exit-order window opens. Same timing as the
        backtest: a day's low moves the trail from the next session on."""
        cfg = self._short_cfg()
        # "tighten" (2026-11-28) runs here too: the nightly catch-up from completed daily lows.
        if cfg.exit_mode not in ("trail", "tighten"):
            return
        want = sdip.last_completed_session(sessions, today, hhmm)
        if not want:
            return
        todo = [t for t, b in self._short_book.items()
                if b.get("trail_session") != want and str(b.get("entry_date", "9999")) <= want]
        if not todo:
            return
        if self._short_trail_retry_at and datetime.now() < self._short_trail_retry_at:
            return
        data = await asyncio.to_thread(_sd_recent_lows, todo)
        missing = False
        for t in todo:
            b = self._short_book.get(t)
            if b is None:
                continue
            rows = [(d, lo) for d, lo in data.get(t, []) if str(b["entry_date"]) <= d <= want]
            if not rows or rows[-1][0] != want:
                missing = True          # Yahoo doesn't have that session yet: try again later
                continue
            low = min(lo for _, lo in rows)
            start = b.get("stop_pct") or smir.stop_distance_pct(b.get("atr") or 0, b.get("ref_close") or 0, cfg)
            if cfg.exit_mode == "tighten":
                if is_usable_price(b.get("trail_low")) and float(b["trail_low"]) > 0:
                    low = min(low, float(b["trail_low"]))
                new = smir.short_tighten_trail_price(float(b["entry_price"]), low,
                                                     sdip.tighten_start(float(start), cfg), cfg)
            else:
                new = smir.short_trail_price(float(b["entry_price"]), low, float(start), cfg)
            b["trail_session"], b["trail_low"] = want, low
            if new > 0 and new < smir.effective_stop(b) - 0.005:
                old = smir.effective_stop(b)
                b["trail"] = new
                drop = 100.0 * (1 - low / float(b["entry_price"]))
                await self._sm_log(f"Trail lowered to ${new:.2f} (was ${old:.2f}) -- low since the short "
                                   f"${low:.2f} ({drop:.1f}% under the short)", "success", ticker=t)
        self._short_trail_retry_at = datetime.now() + timedelta(minutes=10) if missing else None
        await asyncio.to_thread(_save_short_mirror_book, dict(self._short_book))

    async def _short_long_mode_lock(self, sessions: list[dict], today: str, hhmm: str) -> None:
        """Long-mode lock (2026-12-01, owner: "how about moving the stop to positive ground on all the positive
        stocks? not sur what to do with negitive ones.. test that", then "do both"). Once the newest session's daily
        bars are final and the market pause is off (long mode), each short in profit at that close has its buy stop
        lowered to keep long_mode_lock_pct of the gain (smir.long_mode_lock_price). Losers keep their stop. Once per
        session per short, never raised; it lives in book["trail"] like the nightly trail, and _short_monitor moves
        the resting stop (or buys the short back at the open if the price is already over it). Backtest:
        docs/research/2026-12-01-short-regime-exit/."""
        cfg = self._short_cfg()
        if not cfg.long_mode_lock or self._market_pause_active():
            return
        want = sdip.last_completed_session(sessions, today, hhmm)
        if not want:
            return
        todo = [t for t, b in self._short_book.items()
                if b.get("lock_session") != want and str(b.get("entry_date", "9999")) <= want]
        if not todo:
            return
        if self._short_lock_retry_at and datetime.now() < self._short_lock_retry_at:
            return
        data = await asyncio.to_thread(_sd_recent_closes, todo)
        missing = False
        for t in todo:
            b = self._short_book.get(t)
            if b is None:
                continue
            rows = [c for d, c in data.get(t, []) if d == want]
            if not rows or not is_usable_price(rows[-1]):
                missing = True          # Yahoo doesn't have that session yet: try again later
                continue
            close = float(rows[-1])
            b["lock_session"] = want
            new = smir.long_mode_lock_price(b.get("entry_price"), close, cfg.long_mode_lock_pct)
            if new is not None and new > 0 and new < smir.effective_stop(b) - 0.005:
                old = smir.effective_stop(b)
                b["trail"] = new
                gain = (float(b["entry_price"]) - close) * float(b["qty"])
                await self._sm_log(f"Long mode: buy stop lowered to ${new:.2f} (was ${old:.2f}) to keep "
                                   f"{cfg.long_mode_lock_pct:g}% of the ${gain:,.2f} gain at the {want} close "
                                   f"${close:.2f} (shorted @ ${float(b['entry_price']):.2f})", "success", ticker=t)
        self._short_lock_retry_at = datetime.now() + timedelta(minutes=10) if missing else None
        await asyncio.to_thread(_save_short_mirror_book, dict(self._short_book))

    async def _short_exits(self, today: str, sessions: list[dict]) -> None:
        cfg = self._short_cfg()
        held = [t for t in self._short_book if t not in self._short_covering]
        if not held:
            return
        cache = self._short_exit_closes
        if cfg.exit_mode == "average" and (cache.get("date") != today
                                           or any(t not in cache.get("data", {}) for t in held)):
            data = await asyncio.to_thread(_sd_recent_closes, held)
            self._short_exit_closes = cache = {"date": today, "data": data}
        for t in held:
            b = self._short_book.get(t)
            if not b:
                continue
            rows = [(d, c) for d, c in (cache.get("data") or {}).get(t, []) if d < today]
            last4 = [c for _, c in rows[-4:]]
            n = sdip.calendar_sessions_held(sessions, str(b["entry_date"]), today)
            live = float(b.get("last_price") or 0.0)
            if not is_usable_price(live) or live <= 0:
                continue
            if cfg.exit_mode == "average" and len(last4) < 4 and n < smir.max_hold(cfg):
                await self._sm_log("Holding -- not enough completed closes for the 5-day average yet",
                                   ticker=t, once_key=f"few-{t}-{today}")
                continue
            why = smir.cover_reason(live, last4, n, cfg)
            if why is None:
                hold_why = (f"buy stop ${smir.effective_stop(b):.2f}"
                            + (" (trailing)" if b.get("trail") else " (trail not on yet)")
                            if cfg.exit_mode != "average" else f"${live:.2f} not under its 5-day average")
                await self._sm_log(f"Holding the short (session {n}/{smir.max_hold(cfg)}, {hold_why})",
                                   ticker=t, once_key=f"hold-{t}-{today}")
                continue
            await self._short_cover(t, why)

    def _trend_cfg(self) -> "sdip.TrendConfig":
        """The shared long-term trend numbers (2026-12-01): period, fast average, slope window."""
        return sdip.trend_cfg(self.config.get("trend"))

    def _vp_cfg(self) -> "vprof.VpConfig":
        """The shared volume-profile settings (2026-11-28) both strategies' pick order uses."""
        return vprof.vp_cfg(self.config.get("volume_profile"))

    def _stress_dip_cfg(self) -> "sdip.StressDipConfig":
        return sdip.stress_dip_cfg(self.config.get("stress_dip"))

    def _on_deck_pipeline_enabled(self) -> bool:
        """The old Claude-picked buy pipeline -- pre-open universe batch, mid-day universe
        scans, the 12:30 On Deck re-analysis, On Deck monitoring/backfill/promotions and
        Track 2. OFF unless research.on_deck_pipeline_enabled is explicitly true (2026-11-26:
        its picks underperformed its own HOLD calls at every horizon -- see
        docs/research/2026-11-26-swing-strategy-review/). Manual scans still work."""
        v = self.config.get("research", {}).get("on_deck_pipeline_enabled", False)
        if isinstance(v, str):
            return v.strip().lower() in ("true", "1", "yes", "on")
        return v is True

    async def _sd_log(self, msg: str, level: str = "info", ticker: str = "SYSTEM",
                      once_key: str | None = None) -> None:
        """AI-feed line under the DIP phase; once_key makes it one-shot per key."""
        if once_key is not None:
            if once_key in self._stress_dip_logged:
                return
            self._stress_dip_logged.add(once_key)
            if len(self._stress_dip_logged) > 500:
                self._stress_dip_logged.clear()
        entry = self.add_ai_log(ticker, "DIP", msg, level)
        await self.broadcast({"type": "ai_log", "entry": entry})

    async def _sd_mark(self, ticker: str, status: str, reason: str, level: str = "warning") -> None:
        """Record what happened to one candidate this session -- shown on its On Deck card
        (bought / vetoed / skipped / waiting) -- and put the same line in the AI feed."""
        self._stress_dip_state.setdefault("status", {})[ticker] = {
            "status": status, "reason": reason, "at": datetime.now().isoformat(timespec="seconds")}
        await self._sd_log(f"Claude vetoed: {reason}" if status == "vetoed" else reason, level, ticker=ticker)

    async def _stress_dip_sessions(self) -> list[dict]:
        """Alpaca's market calendar, three weeks back to a week ahead, as
        [{date, open, close}] strings (ET), cached per ET day. Half-days carry their real
        close, so the exit window lands before a 13:00 close. [] when the broker can't
        answer (the loop just tries again next tick)."""
        key = self._now_et().date().isoformat()
        cached = self._stress_dip_calendar
        if cached.get("key") == key and cached.get("sessions"):
            return cached["sessions"]
        _broker = getattr(self.order_manager, "broker", None)
        api = getattr(_broker, "api", None)
        if api is None:
            return []
        today = self._now_et().date()
        _start, _end = (today - timedelta(days=21)).isoformat(), (today + timedelta(days=7)).isoformat()
        # GitHub #184: through the broker's 429 retry wrapper when it has one.
        cal = (await _broker.get_calendar(_start, _end) if hasattr(_broker, "get_calendar")
               else await asyncio.to_thread(api.get_calendar, _start, _end))
        sessions = []
        for c in cal or []:
            raw = c if isinstance(c, dict) else (getattr(c, "_raw", None) or {})
            d, o, cl = str(raw.get("date", ""))[:10], str(raw.get("open", ""))[:5], str(raw.get("close", ""))[:5]
            if len(d) == 10 and len(o) == 5 and len(cl) == 5:
                sessions.append({"date": d, "open": o, "close": cl})
        if sessions:
            self._stress_dip_calendar = {"key": key, "sessions": sessions}
        return sessions

    def _stress_dip_prune_book(self) -> bool:
        """Settle pending entries once the position exists; drop entries whose position is
        gone (stop fired, sold, or a buy that never filled within 30 minutes)."""
        changed = False
        now = datetime.now()
        for t, b in list(self._stress_dip_book.items()):
            if t in self.portfolio.positions:
                if b.get("pending"):
                    b["pending"] = False
                    changed = True
                continue
            try:
                age = (now - datetime.fromisoformat(str(b.get("at")))).total_seconds()
            except Exception:
                age = 1e9
            if not b.get("pending") or age > 1800:
                self._stress_dip_book.pop(t, None)
                changed = True
        return changed

    def stress_dip_snapshot(self) -> dict:
        cfg = self._stress_dip_cfg()
        st = self._stress_dip_state
        return {
            "enabled": cfg.enabled, "slots": cfg.slots, "vix_min": cfg.vix_min,
            "rsi2_max": cfg.rsi2_max, "signal_date": st.get("signal_date"),
            "vix_close": st.get("vix_close"), "computed_at": st.get("computed_at"),
            "with_data": st.get("with_data"), "universe": st.get("universe"),
            "candidates": (st.get("candidates") or [])[:25],
            "entries_done_date": st.get("entries_done_date"),
            "last_error": st.get("last_error"),
            "book": self._stress_dip_book,
            "status": st.get("status") or {},
            # Display names from the cached research reports where one exists (free).
            "names": {c["ticker"]: (c.get("company")
                                    or (self.research_reports.get(c["ticker"]) or {}).get("company_name", ""))
                      for c in (st.get("candidates") or [])[:25]},
            "stop_atr_mult": cfg.stop_atr_mult, "stop_min_pct": cfg.stop_min_pct,
            "stop_max_pct": cfg.stop_max_pct, "max_hold_sessions": sdip.max_hold(cfg),
            "exit_mode": cfg.exit_mode, "trail_final_pct": cfg.trail_final_pct, "trail_t3_pct": cfg.trail_t3_pct,
            "on_deck_pipeline_enabled": self._on_deck_pipeline_enabled(),
            # pick order + tightening trail (2026-11-28)
            "rank_by": st.get("rank_by") or cfg.rank_by, "rank_by_setting": cfg.rank_by,
            "trend_period": st.get("trend_period") or self._trend_cfg().period,
            "profiles": st.get("profiles") or {},
            "tighten_start_pct": cfg.tighten_start_pct, "tighten_every_pct": cfg.tighten_every_pct,
            "tighten_by_pct": cfg.tighten_by_pct, "tighten_floor_pct": cfg.tighten_floor_pct,
        }

    async def stress_dip_loop(self) -> None:
        """30s tick: refresh signals once the latest session's bars are final, buy right
        after the open, sell in the last minutes before the real close. Runs while Paused
        too for EXITS only (exits are position protection, not AI spend); entries and the
        veto need the system running."""
        logger.info("Stress dip-buyer loop started")
        while True:
            await asyncio.sleep(30)
            try:
                cfg = self._stress_dip_cfg()
                # GitHub #177 (2026-12-02): "enabled" stops NEW buys only (as the Short Mirror's switch does).
                # Positions it already holds keep their trail raises, the trail-breach sell and the time exit.
                if self.stopped or (not cfg.enabled and not self._stress_dip_book):
                    continue
                if self._stress_dip_prune_book():
                    await asyncio.to_thread(_save_stress_dip_book, dict(self._stress_dip_book))
                try:
                    sessions = await self._stress_dip_sessions()
                except Exception as e:
                    await self._sd_log(f"Dip-buyer: market calendar unavailable ({e}) -- retrying",
                                       "warning", once_key=f"cal-{self._now_et():%Y-%m-%d}")
                    continue
                if not sessions:
                    continue
                now = self._now_et()
                today, hhmm = now.date().isoformat(), now.strftime("%H:%M")

                # 1) Signals for the newest final session.
                want = sdip.last_completed_session(sessions, today, hhmm)
                # A new session's close, or (2026-12-01) a list built under other rules / by an older version.
                if (cfg.enabled and want and (self._stress_dip_state.get("signal_date") != want
                              or sdip.rules_changed(self._stress_dip_state, sdip.signal_rules(cfg, self._trend_cfg(), "long")))
                        and not self._stress_dip_refresh_in_progress
                        and (self._stress_dip_refresh_retry_at is None
                             or datetime.now() >= self._stress_dip_refresh_retry_at)):
                    asyncio.create_task(self._stress_dip_refresh_signals(want))

                # 2) Entries right after the open, once per session.
                if (cfg.enabled and sdip.entry_window_open(sessions, today, hhmm, cfg)
                        and self._stress_dip_state.get("entries_done_date") != today
                        and not self.paused):
                    prev = sdip.prior_session_date(sessions, today)
                    if self._stress_dip_state.get("signal_date") == prev:
                        await self._stress_dip_entries(today)
                    else:
                        await self._sd_log(
                            f"Dip-buyer: no signals for {prev} yet (have "
                            f"{self._stress_dip_state.get('signal_date') or 'none'}) -- waiting",
                            "warning", once_key=f"nosig-{today}")

                # 3) The trailing stop (exit_mode "trail"): raise it once each session's daily
                # high is final; sell at market if the price is already under it (a gap down
                # leaves the broker unable to hold a sell stop above the price).
                await self._stress_dip_update_trails(sessions, today, hhmm)
                # Short-mode lock (2026-12-18): at a close in short mode, winners keep most of their gain.
                await self._stress_dip_short_mode_lock(sessions, today, hhmm)
                # exit_mode "tighten" (2026-11-28): the live tightening trail, every tick.
                await self._stress_dip_live_trail(sessions, today, hhmm)
                await self._stress_dip_trail_breach(sessions, today, hhmm)

                # 4) Exits near the real close.
                if sdip.exit_window_open(sessions, today, hhmm, cfg):
                    await self._stress_dip_exits(today, sessions)
            except Exception as e:
                logger.warning("Stress dip loop tick failed: %s", e)

    async def _stress_dip_refresh_signals(self, session_date: str) -> None:
        if self._stress_dip_refresh_in_progress:
            return
        self._stress_dip_refresh_in_progress = True
        try:
            cfg = self._stress_dip_cfg()
            tickers = list(STOCK_UNIVERSE)
            if not tickers:
                return
            await self._sd_log(f"Dip-buyer: downloading daily bars for {len(tickers)} stocks + VIX "
                               f"(session {session_date})...")
            snaps, vix_close = await asyncio.to_thread(_sd_compute_signals, tickers, session_date,
                                                       self._vp_cfg(), self._trend_cfg())
            if vix_close is None or len(snaps) < 0.5 * len(tickers):
                self._stress_dip_refresh_retry_at = datetime.now() + timedelta(minutes=15)
                await self._sd_log(
                    f"Dip-buyer: Yahoo data for {session_date} not complete yet "
                    f"({len(snaps)}/{len(tickers)} stocks, VIX {'missing' if vix_close is None else 'ok'})"
                    f" -- retrying in 15 min", "warning")
                return
            ranked = sdip.rank_candidates(snaps, vix_close, cfg)
            # Company name / sector / next earnings for the cards (top 25 only -- two Yahoo
            # calls each). Display only: the buy path re-checks earnings and sector itself.
            top = [c.ticker for c in ranked[:25]]
            facts = await asyncio.to_thread(lambda: {t: _sd_ticker_facts(t) for t in top})
            cands = []
            for c in ranked[:50]:
                d = {k: getattr(c, k) for k in ("ticker", "date", "close", "sma5", "sma200", "rsi2", "atr",
                                                 "dollar_volume", "last4_closes", "change_3d_pct", "trend_ma")}
                d["atr_pct"] = c.atr_pct
                d.update(_vp_card_fields(c.vp))
                f = facts.get(c.ticker) or {}
                d["company"] = f.get("company") if f.get("company") != c.ticker else ""
                d["sector"] = f.get("sector", "")
                d["earnings_date"] = f.get("earnings_date", "")
                cands.append(d)
            self._stress_dip_state = {
                "signal_date": session_date, "vix_close": vix_close,
                "computed_at": datetime.now().isoformat(timespec="seconds"),
                "universe": len(tickers), "with_data": len(snaps), "candidates": cands,
                "rank_by": cfg.rank_by, "trend_period": self._trend_cfg().period,
                "rules": sdip.signal_rules(cfg, self._trend_cfg(), "long"),
                # held dip positions' profiles, for the Quant chart lines (2026-11-28)
                "profiles": {t: vprof.as_dict(snaps[t].vp) for t in self._stress_dip_book
                             if t in snaps and snaps[t].vp is not None},
                "entries_done_date": self._stress_dip_state.get("entries_done_date"),
                "last_error": None, "status": {},
            }
            self._stress_dip_refresh_retry_at = None
            await asyncio.to_thread(_save_stress_dip_state, dict(self._stress_dip_state))
            if vix_close < cfg.vix_min:
                msg = (f"Dip-buyer signals for {session_date}: VIX closed {vix_close:.2f} "
                       f"(below {cfg.vix_min:.0f}) -- no buys next session")
            elif not cands:
                msg = f"Dip-buyer signals for {session_date}: VIX {vix_close:.2f}, no stock qualified"
            else:
                top = ", ".join(f"{c['ticker']} ({sdip.rank_value_label(c, cfg.rank_by, 'long')})"
                                for c in cands[:10])
                msg = (f"Dip-buyer signals for {session_date}: VIX {vix_close:.2f} -- {len(cands)} "
                       f"qualifier(s), best first: {top}")
            await self._sd_log(msg, "success" if cands else "info")
        except Exception as e:
            self._stress_dip_state["last_error"] = str(e)
            self._stress_dip_refresh_retry_at = datetime.now() + timedelta(minutes=15)
            await self._sd_log(f"Dip-buyer signal refresh failed: {e} -- retrying in 15 min", "error")
        finally:
            self._stress_dip_refresh_in_progress = False

    async def _stress_dip_entries(self, today: str) -> None:
        cfg = self._stress_dip_cfg()
        # Not stamped yet: a broker that is still reconnecting at 9:31 gets retried on the
        # next tick inside the entry window.
        if not self.config["trading"].get("auto_execute", False) or not self.broker_connected:
            await self._sd_log("Dip-buyer: auto-execute off or broker not connected -- waiting",
                               "warning", once_key=f"nobroker-{today}")
            return
        if not self._is_market_open():
            return
        # Stamp before buying: a restart mid-way must not re-run the whole list (the
        # held/pending checks below also stop any double buy).
        self._stress_dip_state["entries_done_date"] = today
        await asyncio.to_thread(_save_stress_dip_state, dict(self._stress_dip_state))
        cands = list(self._stress_dip_state.get("candidates") or [])
        vix = self._stress_dip_state.get("vix_close")
        if not cands:
            vix_txt = "n/a" if vix is None else f"{vix:.2f}"
            await self._sd_log(f"Dip-buyer: nothing to buy today (VIX {vix_txt}, signals from "
                               f"{self._stress_dip_state.get('signal_date')})")
            return
        # Long/short mode (owner 2026-11-27: "turn the pause back on and use it to decide if
        # were in a long or short mode"): while the market buy pause is on, the dip-buyer
        # makes no new buys -- held ones keep their stops and trail. Backtest (exp15): worst
        # drop -47% -> -19% (2005-15) and -26% -> -9% (2016-26); 2.1 -> 2.3%/yr and
        # 9.1 -> 7.5%/yr. _market_pause_active() is False whenever the pause is switched off.
        if self._market_pause_active():
            why = self.market_pause.reason or "SPY under its average, VIX high"
            now_iso = datetime.now().isoformat(timespec="seconds")
            statuses = self._stress_dip_state.setdefault("status", {})
            for c in cands:
                if c["ticker"] not in self.portfolio.positions:
                    statuses[c["ticker"]] = {"status": "skipped", "at": now_iso,
                                             "reason": f"Short mode -- the dip-buyer buys only in long mode ({why})"}
            await asyncio.to_thread(_save_stress_dip_state, dict(self._stress_dip_state))
            await self._sd_log(f"Dip-buyer: short mode ({why}) -- no buys today, "
                               f"{len(cands)} candidate(s) skipped", "warning")
            return
        if sdip.drawdown_halted(self.portfolio.total_value, self.portfolio.peak_value, cfg.drawdown_halt_pct):
            await self._sd_log(
                f"Dip-buyer: account is {cfg.drawdown_halt_pct:.0f}%+ below its peak "
                f"(${self.portfolio.total_value:,.0f} vs ${self.portfolio.peak_value:,.0f}) -- buys halted",
                "warning")
            return
        held = [t for t in self._stress_dip_book
                if t in self.portfolio.positions or self._stress_dip_book[t].get("pending")]
        free = cfg.slots - len(held)
        if free <= 0:
            await self._sd_log(f"Dip-buyer: all {cfg.slots} slots full -- no buys today")
            return
        await self._sd_log(f"Dip-buyer: {len(cands)} candidate(s), {free} free slot(s) -- checking in rank order")
        bought = 0
        for c in cands:
            if bought >= free or self.paused or self.stopped:
                break
            t = c["ticker"]
            if (t in self.portfolio.positions or t in self._stress_dip_book
                    or t in self._pending_buy_reservations or self._ticker_is_short(t)):
                continue
            try:
                if await self._stress_dip_try_buy(c, vix, cfg, today):
                    bought += 1
            except Exception as e:
                await self._sd_mark(t, "skipped", f"Buy attempt failed: {e}", "error")
        statuses = self._stress_dip_state.setdefault("status", {})
        for c in cands:
            if c["ticker"] not in statuses and c["ticker"] not in self.portfolio.positions:
                statuses[c["ticker"]] = {"status": "waiting", "reason": "No free slot this session",
                                         "at": datetime.now().isoformat(timespec="seconds")}
        await asyncio.to_thread(_save_stress_dip_state, dict(self._stress_dip_state))
        await self._sd_log(f"Dip-buyer: done for today -- {bought} buy(s)", "success" if bought else "info")

    async def _stress_dip_try_buy(self, c: dict, vix: float, cfg, today: str) -> bool:
        t = c["ticker"]
        if not self.risk_manager.check_wash_sale_cooldown(t, self.portfolio):
            await self._sd_mark(t, "skipped", "Skipped -- wash-sale rebuy block (recent losing sale)")
            return False
        soon, edate = await self._earnings_soon(t)
        if soon:
            await self._sd_mark(t, "skipped", f"Skipped -- earnings on {edate} (2-day auto-buy blackout)")
            return False
        facts = await asyncio.to_thread(_sd_ticker_facts, t)
        sector = facts.get("sector", "")
        # Buys still waiting on a fill aren't positions yet, so count them toward the
        # sector limit too (several same-sector dips often qualify on the same morning).
        pending_same = sum(1 for bt, b in self._stress_dip_book.items()
                           if b.get("pending") and bt not in self.portfolio.positions
                           and sector and b.get("sector") == sector)
        if (not self.risk_manager.check_sector_concentration(self.portfolio, sector)
                or (pending_same and self.risk_manager.sector_concentration_enabled
                    and sum(1 for p in self.portfolio.positions.values() if p.sector == sector)
                    + pending_same >= self.risk_manager.max_sector_positions)):
            await self._sd_mark(t, "skipped", f"Skipped -- sector limit reached ({sector})")
            return False
        # Alpaca's live quote first (it is what the market order will meet), Yahoo second.
        price = 0.0
        try:
            price = float(await self.order_manager.broker.get_quote(t) or 0.0)
        except Exception:
            price = 0.0
        if not is_usable_price(price) or price <= 0:
            try:
                q = await self.market_data.get_quote(t)
                price = float(getattr(q, "price", 0.0) or 0.0)
            except Exception:
                price = 0.0
        if not is_usable_price(price) or price <= 0:
            await self._sd_mark(t, "skipped", "Skipped -- no usable live price")
            return False
        snap = sdip.TickerSnapshot(**{k: c.get(k) for k in (
            "ticker", "date", "close", "sma5", "sma200", "rsi2", "atr", "dollar_volume",
            "last4_closes", "change_3d_pct")})
        stop_pct = sdip.stop_distance_pct(snap.atr, snap.close, cfg)
        stop = sdip.stop_price(price, snap.atr, snap.close, cfg)

        # Claude veto -- fail-closed.
        headlines: list[str] = []
        try:
            news = await self.news_feed.get_company_news(t, days=7)
            headlines = [f"{n.published:%m-%d} {n.headline}" for n in news[:12]]
        except Exception:
            headlines = []
        prompt = sdip.build_veto_prompt(
            today=today, ticker=t, company=facts.get("company") or t, price=price, snap=snap,
            vix_close=float(vix), stop_pct=stop_pct, earnings_date=facts.get("earnings_date", ""),
            headlines=headlines, max_hold=sdip.max_hold(cfg), exit_mode=cfg.exit_mode)
        text = await self.research_engine.ask_stress_dip_veto(t, prompt)
        verdict = sdip.parse_veto_response(text or "")
        asyncio.create_task(asyncio.to_thread(_append_stress_dip_veto_log, {
            "at": datetime.now().isoformat(timespec="seconds"), "date": today, "ticker": t,
            "price": price, "signal_date": snap.date, "close": snap.close, "rsi2": snap.rsi2,
            "change_3d_pct": snap.change_3d_pct, "vix": vix, "stop_pct": stop_pct,
            "earnings_date": facts.get("earnings_date", ""),
            "model": self.config.get("research", {}).get("model_stress_dip_veto", sdip.DEFAULT_VETO_MODEL),
            "veto": None if verdict is None else verdict[0],
            "reason": None if verdict is None else verdict[1],
            "raw": None if verdict is not None else (text or "")[:500],
        }))
        if verdict is None:
            await self._sd_mark(t, "skipped", "Skipped -- Claude risk check failed or unreadable (no buy without it)")
            return False
        veto, reason = verdict
        if veto:
            await self._sd_mark(t, "vetoed", reason)
            return False
        if self.paused or self.stopped or not self._is_market_open():
            return False

        reserve_pct = self.config["risk_management"].get("min_cash_reserve_pct", 2.0)
        reserved = 0.0
        async with self._promotion_cash_lock:
            target = sdip.slot_dollars(self.portfolio.total_value, reserve_pct, cfg.slots)
            floor = self.portfolio.total_value * reserve_pct / 100.0
            size = round(min(target, self._available_cash() - floor), 2)
            if size >= max(50.0, 0.25 * target):
                self._reserved_cash += size
                reserved = size
        if reserved <= 0:
            await self._sd_mark(t, "skipped", "Skipped -- not enough cash above the reserve floor")
            return False
        try:
            from types import SimpleNamespace
            from src.decision.signal_generator import TradeSignal
            from src.research.engine import Signal as Sig
            above200 = 100.0 * (snap.close / snap.sma200 - 1) if snap.sma200 else 0.0
            why = (f"Stress dip-buyer -- RSI(2) {snap.rsi2:.1f}, "
                   f"{(snap.change_3d_pct or 0):+.1f}% in 3 days, {above200:+.1f}% above 200d, "
                   f"VIX {float(vix):.2f}; stop {stop_pct:.1f}% (3xATR); "
                   + (f"a stepped trailing stop from {stop_pct:.1f}% down to {cfg.trail_final_pct}% at "
                      f"+{cfg.trail_t3_pct}% does the selling, or the close of session {cfg.trail_max_hold_sessions}"
                      if cfg.exit_mode == "trail" else
                      f"a live tightening trailing stop from {sdip.tighten_start(stop_pct, cfg):.1f}% (every "
                      f"{cfg.tighten_every_pct:g}% gain tightens it {cfg.tighten_by_pct:g}%, never under "
                      f"{cfg.tighten_floor_pct:g}%) does the selling, or the close of session {cfg.trail_max_hold_sessions}"
                      if cfg.exit_mode == "tighten" else
                      f"sells on the first close above its 5-day average or after {cfg.max_hold_sessions} sessions")
                   + f". Claude check: {reason}")
            # Only OrderManager._buy_snapshot_fields reads research_report on a buy -- this
            # fills "Why AI Bought This" with the real rule numbers and Claude's verdict.
            rationale = SimpleNamespace(
                thesis=(f"Mechanical dip-buy: {facts.get('company') or t} fell sharply inside a long-term "
                        f"uptrend while VIX was {float(vix):.1f}."),
                reasoning=why, fair_value_estimate=None)
            signal = TradeSignal(
                ticker=t, signal=Sig.BUY, conviction=0, entry_price=price, stop_loss=stop,
                take_profit_targets=[],
                position_size_pct=round(100.0 * size / max(self.portfolio.total_value, 1.0), 2),
                position_size_dollars=size, shares=size / price,
                reasoning=why, research_report=rationale, generated_at=datetime.now(),
                should_execute=True, sector=sector,
            )
            if self.paused or self.stopped:
                return False
            order = await self.order_manager.execute(signal)
            if not order or order.status in (OrderStatus.REJECTED, OrderStatus.CANCELLED):
                await self._sd_mark(t, "skipped", f"Buy order not accepted ({getattr(order, 'status', None)})", "error")
                return False
            if t not in self.portfolio.positions:
                self._register_pending_buy(t, size)
            self._stress_dip_book[t] = {
                "entry_date": today, "signal_date": snap.date, "ref_close": snap.close,
                "atr": snap.atr, "stop_pct": round(stop_pct, 2), "rsi2": snap.rsi2,
                "vix": vix, "sector": sector, "pending": t not in self.portfolio.positions,
                "at": datetime.now().isoformat(timespec="seconds"),
            }
            await asyncio.to_thread(_save_stress_dip_book, dict(self._stress_dip_book))
            self._stress_dip_state.setdefault("status", {})[t] = {
                "status": "bought", "reason": f"Bought ${size:,.0f}; Claude check: {reason}",
                "at": datetime.now().isoformat(timespec="seconds")}
            await self._log_buy_trade(signal, order)
            _fp = order.filled_price or signal.entry_price
            await self.broadcast({"type": "trade_executed", "trade": {
                "ticker": t, "status": order.status.value, "filled_price": _fp, "shares": signal.shares}})
            await self.broadcast({"type": "portfolio", "portfolio": self.get_portfolio_snapshot()})
            entry = self.add_ai_log(t, "DIP_BUY",
                f"BUY (dip-buyer) {signal.shares:.4g} shares @ ${_fp:.2f} (${size:,.0f}) | "
                f"RSI(2) {snap.rsi2:.1f} | VIX {float(vix):.2f} | Stop ${stop:.2f} (-{stop_pct:.1f}%)", "buy")
            await self.broadcast({"type": "ai_log", "entry": entry})
            asyncio.create_task(_notify(
                f"BUY {t} (dip-buyer)",
                f"{signal.shares:.4g} shares @ ${_fp:.2f} | RSI(2) {snap.rsi2:.1f}, VIX {float(vix):.1f}, "
                f"stop -{stop_pct:.1f}%", priority="high", tags="white_check_mark"))
            logger.info("Dip-buyer buy %s -- $%.2f @ ~$%.2f, stop $%.2f", t, size, _fp, stop)
            return True
        finally:
            async with self._promotion_cash_lock:
                self._reserved_cash -= reserved

    async def _stress_dip_update_trails(self, sessions: list[dict], today: str, hhmm: str) -> None:
        """exit_mode "trail" (owner 2026-11-26: "Let winners run"): once the newest session's
        daily bars are final, raise each dip position's trailing stop from the highest high
        since its buy (the buy day included) -- the stepped curve from its own stop % down to
        0.5% at +8.4% (sdip.trail_price). Ratchets up only. It lives in pos.trailing_stop, and
        the existing exit-order machinery keeps the broker's resting stop at
        max(stop_loss, trailing_stop) (sync_exit_orders / the 10s protection-gap check), so
        the broker itself sells the moment the price touches it. Same timing as the backtest:
        a day's high moves the trail from the next session on."""
        cfg = self._stress_dip_cfg()
        # "tighten" (2026-11-28) runs here too: the nightly catch-up from completed daily highs, so
        # a spike between the live 30s samples still tightens it (same math as the live trail).
        if cfg.exit_mode not in ("trail", "tighten"):
            return
        want = sdip.last_completed_session(sessions, today, hhmm)
        if not want:
            return
        todo = [t for t, b in self._stress_dip_book.items()
                if t in self.portfolio.positions and b.get("trail_session") != want
                and str(b.get("entry_date", "9999")) <= want]
        if not todo:
            return
        if self._stress_dip_trail_retry_at and datetime.now() < self._stress_dip_trail_retry_at:
            return
        data = await asyncio.to_thread(_sd_recent_highs, todo)
        raised, missing = False, False
        for t in todo:
            pos = self.portfolio.positions.get(t)
            b = self._stress_dip_book.get(t)
            if pos is None or b is None:
                continue
            rows = [(d, h) for d, h in data.get(t, []) if str(b["entry_date"]) <= d <= want]
            if not rows or rows[-1][0] != want:
                missing = True          # Yahoo doesn't have that session yet: try again later
                continue
            hi = max(h for _, h in rows)
            start = b.get("stop_pct") or sdip.stop_distance_pct(b.get("atr") or 0, b.get("ref_close") or 0, cfg)
            if cfg.exit_mode == "tighten":
                hi = max(hi, float(b.get("trail_high") or 0))
                new = sdip.tighten_trail_price(pos.entry_price, hi, sdip.tighten_start(float(start), cfg), cfg)
            else:
                new = sdip.trail_price(pos.entry_price, hi, float(start), cfg)
            b["trail_session"], b["trail_high"] = want, hi
            if new > 0 and new > (pos.trailing_stop or 0) + 0.005:
                old = pos.trailing_stop
                pos.trailing_stop = new
                b["trail"] = new
                await self.portfolio._save_position(pos)
                raised = True
                gain = 100.0 * (hi / pos.entry_price - 1)
                await self._sd_log(
                    f"Trail raised to ${new:.2f}{'' if not old else f' (was ${old:.2f})'} -- high since the "
                    f"buy ${hi:.2f} ({gain:+.1f}%)", "success", ticker=t)
        self._stress_dip_trail_retry_at = datetime.now() + timedelta(minutes=10) if missing else None
        await asyncio.to_thread(_save_stress_dip_book, dict(self._stress_dip_book))
        if raised and self.order_manager and self._exit_order_maintenance_window_open():
            asyncio.create_task(self.order_manager.sync_exit_orders())

    async def _stress_dip_short_mode_lock(self, sessions: list[dict], today: str, hhmm: str) -> None:
        """Short-mode lock (2026-12-18, owner: "do we do the same thing when going from short to long?", then "no
        dont backtest it, build it"): the short mirror's long-mode lock (_short_long_mode_lock) mirrored for longs.
        Once the newest session's daily bars are final and the close-check confirmed short mode AT THAT CLOSE, each
        dip-buyer long in profit at that close has its stop raised to keep short_mode_lock_pct of the gain
        (sdip.short_mode_lock_price). Losers keep their stop. Once per session per position, raise-only. It goes
        into pos.trailing_stop like the nightly trail, so the existing exit-order code moves Alpaca's resting stop
        (sync_exit_orders) and _stress_dip_trail_breach sells at market in the session if the price is already
        under it. The live watch can turn the pause on mid-session (the shorts' side never meets this: the pause
        turns OFF only at a close), so a close counts only once the close-check applied it (source "close",
        last_close_date == that session) -- never a lock against the close before the switch. Every exit mode.
        Spec: docs/superpowers/specs/2026-12-18-dip-short-mode-lock-design.md."""
        cfg = self._stress_dip_cfg()
        if not cfg.short_mode_lock or not self._stress_dip_book or not self._market_pause_active():
            return
        want = sdip.last_completed_session(sessions, today, hhmm)
        if not want:
            return
        if self.market_pause.source != "close" or self.market_pause.last_close_date != want:
            return              # short mode not (yet) confirmed at this session's close
        todo = [t for t, b in self._stress_dip_book.items()
                if t in self.portfolio.positions and b.get("lock_session") != want
                and str(b.get("entry_date", "9999")) <= want]
        if not todo:
            return
        if self._stress_dip_lock_retry_at and datetime.now() < self._stress_dip_lock_retry_at:
            return
        data = await asyncio.to_thread(_sd_recent_closes, todo)
        raised, missing = False, False
        for t in todo:
            pos = self.portfolio.positions.get(t)
            b = self._stress_dip_book.get(t)
            if pos is None or b is None:
                continue
            rows = [c for d, c in data.get(t, []) if d == want]
            if not rows or not is_usable_price(rows[-1]):
                missing = True          # Yahoo doesn't have that session yet: try again later
                continue
            close = float(rows[-1])
            b["lock_session"] = want
            new = sdip.short_mode_lock_price(pos.entry_price, close, cfg.short_mode_lock_pct)
            if new is not None and new > (pos.trailing_stop or 0) + 0.005:
                old = pos.trailing_stop
                pos.trailing_stop = new
                b["trail"] = new
                await self.portfolio._save_position(pos)
                raised = True
                gain = (close - float(pos.entry_price)) * float(pos.shares)
                await self._sd_log(f"Short mode: stop raised to ${new:.2f}{'' if not old else f' (was ${old:.2f})'} "
                                   f"to keep {cfg.short_mode_lock_pct:g}% of the ${gain:,.2f} gain at the {want} "
                                   f"close ${close:.2f} (bought @ ${float(pos.entry_price):.2f})", "success", ticker=t)
        self._stress_dip_lock_retry_at = datetime.now() + timedelta(minutes=10) if missing else None
        await asyncio.to_thread(_save_stress_dip_book, dict(self._stress_dip_book))
        if raised and self.order_manager and self._exit_order_maintenance_window_open():
            asyncio.create_task(self.order_manager.sync_exit_orders())

    async def _stress_dip_live_trail(self, sessions: list[dict], today: str, hhmm: str) -> None:
        """exit_mode "tighten" (2026-11-28, owner: "an exit that uses a tightening trailing stop
        like in aidaytrading", "live every minute"): every tick in the real session, the best
        price since the buy follows the live price, and the trail tightens -- tighten_by_pct for
        every tighten_every_pct of gain, never closer than the floor (sdip.tighten_trail_price,
        AIDayTrading's vwap_trail_stop mirrored). It only ever moves UP, by
        tighten_min_move_pct+ and at most once a minute per stock, into pos.trailing_stop; one
        sync_exit_orders pass then moves Alpaca's resting stop in place (replace_order), the
        same machinery the nightly trail uses. _stress_dip_trail_breach (next in the tick) sells
        at market if the price is already under it."""
        cfg = self._stress_dip_cfg()
        if cfg.exit_mode != "tighten" or not self._stress_dip_book or self.stopped:
            return
        # The real session from Alpaca's calendar: premarket/after-hours quotes never move it.
        sess = sdip.session_for(sessions, today)
        if not sess or not (sess["open"] <= hhmm < sess["close"]) or not self._is_market_open():
            return
        now = datetime.now()
        raised, dirty = False, False
        for t, b in list(self._stress_dip_book.items()):
            pos = self.portfolio.positions.get(t)
            if pos is None or not is_usable_price(pos.current_price) or not is_usable_price(pos.entry_price):
                continue
            best = max(float(pos.entry_price), float(b.get("trail_high") or 0), float(pos.current_price))
            if best != b.get("trail_high"):
                b["trail_high"] = best          # the best price so far, even when the stop doesn't move
                dirty = True
            start = sdip.tighten_start(
                b.get("stop_pct") or sdip.stop_distance_pct(b.get("atr") or 0, b.get("ref_close") or 0, cfg), cfg)
            new = sdip.tighten_trail_price(float(pos.entry_price), best, start, cfg)
            if not sdip.tighten_should_move(pos.trailing_stop, new, cfg.tighten_min_move_pct):
                continue
            try:
                last = datetime.fromisoformat(b["live_trail_at"]) if b.get("live_trail_at") else None
            except (TypeError, ValueError):
                last = None
            if last is not None and (now - last).total_seconds() < 60:
                continue                        # at most one broker stop change a minute per stock
            old = pos.trailing_stop
            pos.trailing_stop = new
            b["trail"] = new
            b["live_trail_at"] = now.isoformat(timespec="seconds")
            dirty = True
            await self.portfolio._save_position(pos)
            raised = True
            gain = 100.0 * (best / float(pos.entry_price) - 1)
            # GitHub #184: the broker stop is max(hard stop, trail) -- say so when the trail is still under it.
            under = (f" -- still under the hard stop ${float(pos.stop_loss):.2f}, so the broker stop stays there"
                     if is_usable_price(pos.stop_loss) and new <= float(pos.stop_loss) else "")
            await self._sd_log(f"Trail tightened to ${new:.2f}{'' if not old else f' (was ${old:.2f})'} -- best "
                               f"${best:.2f} ({gain:+.1f}%){under}", "success", ticker=t)
        if dirty:
            await asyncio.to_thread(_save_stress_dip_book, dict(self._stress_dip_book))
        if raised and self.order_manager and self._exit_order_maintenance_window_open():
            asyncio.create_task(self.order_manager.sync_exit_orders())

    async def _stress_dip_trail_breach(self, sessions: list[dict], today: str, hhmm: str) -> None:
        """Market-hours safety net for the trail, mirroring the stop-loss fallback in
        position_update_loop (which reads only pos.stop_loss): if a dip position's price is
        already at or under its trailing stop -- e.g. it opened under it, where the broker
        can't hold a sell stop -- sell at market. Deferred one tick inside the post-reconnect
        confirm window, and on the shared auto-close cooldown."""
        if not self._stress_dip_book or not self.broker_connected or self.stopped:
            return
        if not self.config["trading"].get("auto_execute", False) or not self._is_market_open():
            return
        # The real session from Alpaca's calendar (half-days close at 13:00; _is_market_open
        # assumes 16:00), so a stale after-close price can never send a sell.
        sess = sdip.session_for(sessions, today)
        if not sess or not (sess["open"] <= hhmm < sess["close"]):
            return
        for t in list(self._stress_dip_book):
            pos = self.portfolio.positions.get(t)
            if pos is None or not pos.trailing_stop:
                continue
            if not is_usable_price(pos.current_price) or pos.current_price > pos.trailing_stop:
                continue
            until = self._auto_close_cooldown.get(t)
            if until is not None and datetime.now() < until:
                continue
            if self._within_reconnect_confirm_window():
                continue
            self._auto_close_cooldown[t] = datetime.now() + timedelta(minutes=5)
            await self._sd_log(f"Selling -- price ${pos.current_price:.2f} is under the trail "
                               f"${pos.trailing_stop:.2f}", "sell", ticker=t)
            await self._auto_close_position(t, pos, f"Dip-buyer trail hit (${pos.trailing_stop:.2f})")

    async def _stress_dip_exits(self, today: str, sessions: list[dict]) -> None:
        cfg = self._stress_dip_cfg()
        held = [t for t in self._stress_dip_book if t in self.portfolio.positions]
        if not held or not self.broker_connected or self.stopped:
            return
        if not self.config["trading"].get("auto_execute", False) or not self._is_market_open():
            return
        cache = self._stress_dip_exit_closes
        if cfg.exit_mode == "average" and (cache.get("date") != today
                                           or any(t not in cache.get("data", {}) for t in held)):
            data = await asyncio.to_thread(_sd_recent_closes, held)
            self._stress_dip_exit_closes = cache = {"date": today, "data": data}
        for t in held:
            pos = self.portfolio.positions.get(t)
            if pos is None:
                continue
            until = self._auto_close_cooldown.get(t)
            if until is not None and datetime.now() < until:
                continue
            rows = [(d, c) for d, c in (cache.get("data") or {}).get(t, []) if d < today]
            last4 = [c for _, c in rows][-4:]
            # Counted from the market calendar, so a failed price download can't stall
            # the time exit.
            n = sdip.calendar_sessions_held(sessions, self._stress_dip_book[t].get("entry_date", today), today)
            live = pos.current_price
            if not is_usable_price(live) or live <= 0:
                continue
            if cfg.exit_mode == "average" and len(last4) < 4 and n < sdip.max_hold(cfg):
                await self._sd_log("Can't judge the 5-day average (missing closes) -- holding",
                                   "warning", ticker=t, once_key=f"noclose-{t}-{today}")
                continue
            reason = sdip.exit_reason(live, last4, n, cfg)
            if reason is None:
                why = (f"trail ${pos.trailing_stop:.2f}" if cfg.exit_mode != "average" and pos.trailing_stop
                       else "trail not on yet (price hasn't traded over the buy)" if cfg.exit_mode != "average"
                       else f"${live:.2f} not above its 5-day average")
                await self._sd_log(f"Holding (session {n}/{sdip.max_hold(cfg)}, {why})",
                                   ticker=t, once_key=f"hold-{t}-{today}")
                continue
            self._auto_close_cooldown[t] = datetime.now() + timedelta(minutes=5)
            await self._sd_log(f"Selling -- {reason}", "sell", ticker=t)
            await self._auto_close_position(t, pos, f"Dip-buyer exit: {reason}")

    async def _attempt_near_miss_promotion(
        self, ticker: str, nm_snapshot: dict | None = None, dip_low: float | None = None,
        sma_context: dict | None = None, prefetched_report=None,
    ):
        """Fired when a candidate clears R/R + a confirmed uptick. Runs one fresh Claude
        re-analysis (pre-open data can be hours old) and, if it still passes every normal buy
        gate, executes the buy immediately — the confirmation moment itself is the entry
        signal; waiting for anything else would let it go stale before being acted on. This is
        now the sole buy path (2026-07-17) — if the portfolio is full, attempts a rotation
        swap against the weakest current holding (same pattern _buy_from_watchlist_by_price
        used to use) rather than skipping outright.

        `prefetched_report` (2026-08-27, Track 1/Track 2 merge) -- when set, skips this
        function's own internal analyze_stock() re-analysis entirely and uses the given
        report as-is. Every gate below this point (conviction/signal/entry/stop, R/R +
        the Track 2 override, sector concentration, drawdown, cash) is unchanged --
        only WHERE the report comes from changes. Exists so a candidate whose SMA trend
        context was already folded into its normal universe-scan analysis (see
        _process_universe_scan_result) doesn't pay for a second, redundant Claude call
        just to re-derive the same judgment moments later; the old flow paid for one
        analysis in the main scan, then a second one here just to add sma_context.

        `nm_snapshot` (2026-07-20) — the candidate's dict as it was the instant this attempt
        fired, popped from near_miss_candidates by the caller before this coroutine started.
        If the attempt fails for ANY reason short of an actual buy, this dict is restored back
        onto near_miss_candidates in the `finally` block below — a failed attempt (conviction
        just missed 7.0, signal slipped to HOLD, R/R fell back below gate, a rejected order)
        doesn't mean the stock is bad, just that this specific attempt didn't land; the same
        conviction-collapse-below-3.0 removal floor everywhere else in this codebase already
        governs whether a genuinely weak stock eventually leaves the list, via the next
        persist-check.

        `dip_low` — the peak-to-low dip's low price that triggered THIS attempt, or None if
        this attempt came from the no-dip sustained-uptrend trigger instead (2026-07-21 — see
        near_miss_monitor_loop). On failure, a real dip_low is stored as
        nm["promotion_failed_low"] so near_miss_monitor_loop won't re-trigger another attempt
        for the same dip (the trigger condition is price-based and has nothing to do with why
        a promotion actually fails — conviction, signal, R/R — so retrying purely because
        price is still elevated would just re-run the same check against an unchanged
        real-world situation, indefinitely). Becomes eligible again the moment either a
        genuinely new, deeper low forms, or the next persist-check refreshes conviction and
        resets the AI-entry state anyway. A None dip_low means this attempt came from one of
        the two no-dip triggers instead (see near_miss_monitor_loop) — on failure, both
        nm["no_dip_failed_at_pct_gain"] and nm["no_dip_failed_at_up_count"] are refreshed to
        their current values, same idea as promotion_failed_low but keyed on either measure
        growing further past that point rather than a new low forming."""
        if ticker in self.portfolio.positions or self._ticker_is_short(ticker):
            return
        bought = False
        reserved_amount = 0.0
        evicted = False
        marked_in_flight = False
        # Market buy pause (2026-11-21): set by the two pause gates below so the finally
        # restores the card untouched -- no dedup markers, which would burn the dip.
        pause_skipped = False
        try:
            # 2026-08-30, GitHub #100 -- see _promotion_in_flight's own docstring
            # at __init__ for the full incident: this is the single shared choke
            # point every real promotion caller (Track 1, Track 2, the Track1/
            # Track2-merge override) funnels through, so guarding here protects
            # all of them uniformly against a genuine concurrent double-buy for
            # the same ticker. Checked and marked as literally the first thing
            # inside this try block, before anything else can await. marked_
            # in_flight tracks whether THIS call is the one that set the flag --
            # a blocked concurrent call's own finally must never clear the OTHER,
            # still-running call's marker.
            if ticker in self._promotion_in_flight:
                return
            self._promotion_in_flight.add(ticker)
            marked_in_flight = True
            # Market buy pause (2026-11-21) -- free, before any Claude call. The backstop for
            # the two Track 2 callers (the monitor loop never calls in while paused). Silent
            # and unrecorded by design: a pause can last weeks.
            if self._market_pause_active():
                pause_skipped = True
                return
            if not self.config["trading"].get("auto_execute", False) or not self.broker_connected:
                return
            # Not-yet-open gate (2026-08-28, JNJ/RRC premarket-fill incident) -- the
            # symmetric counterpart to the auto-buy cutoff below, which only ever
            # guarded the LATE side of the trading day. The SMA Track 2 override
            # (both the confirmed-cross merged-call path and the approaching-a-cross
            # scan) can call this function during the pre-open batch, well before the
            # exchange opens -- live-caught: JNJ and RRC were both bought this way,
            # analyzed and submitted at 8:27/8:30 AM ET against a real, live
            # PREMARKET quote (not stale/cached data), but a market order can't fill
            # before 9:30 AM regardless, so Alpaca queued both for over an hour and
            # filled them against the real opening print instead -- 0.5-0.7% away
            # from the premarket price this exact re-analysis reasoned about.
            # Checked first (cheapest possible gate, before even the cutoff check)
            # so a premarket call never pays for the real Claude re-analysis below.
            if not self._is_market_open():
                entry = self.add_ai_log(ticker, "ON_DECK",
                    "R/R + uptick confirmed but market isn't open yet — skipping "
                    "(a buy must be priced off live regular-hours data, not a "
                    "premarket quote)", "warning")
                await self.broadcast({"type": "ai_log", "entry": entry})
                self._record_promotion_attempt(ticker, dip_low, "Market not yet open")
                return
            # Auto-buy cutoff, now a real Settings value (2026-07-20, moved from a hardcoded
            # 2:00 PM) — read fresh from config each call via _past_auto_buy_cutoff() rather
            # than parsed once at startup, so a change takes effect immediately without a
            # restart. Read live, not cached: this loop already re-reads config every tick
            # for other values (min_rr, retracement_pct, etc.). Extracted into the shared
            # _past_auto_buy_cutoff() helper 2026-08-27 so _compute_ai_dip_entry's own new
            # cutoff gate can't drift from this one -- see that helper's docstring.
            if self._past_auto_buy_cutoff():
                _cutoff_str = self.config["research"].get("auto_buy_cutoff_time", "14:00")
                entry = self.add_ai_log(ticker, "ON_DECK",
                    f"R/R + uptick confirmed but past {_cutoff_str} ET cutoff — skipping", "warning")
                await self.broadcast({"type": "ai_log", "entry": entry})
                self._record_promotion_attempt(ticker, dip_low, f"Past {_cutoff_str} ET cutoff")
                return

            # Blanket no-capacity gate (2026-08-27, owner request) — checked before the
            # per-candidate cash pre-check below, and before prefetched_report skips the
            # real re-analysis call, since this covers the case that check misses: it
            # only fires when nm_snapshot has a cached price/stop, which is never true
            # for a prefetched-report call (see prefetched_report's own docstring) or a
            # brand-new candidate with no prior snapshot at all. Free, no-Claude check —
            # if cash is already at/below the reserve floor, no candidate of any size
            # could pass the real cash check further down regardless of what a fresh
            # re-analysis would say, so there's no reason to pay for one.
            if self._no_buying_capacity():
                entry = self.add_ai_log(ticker, "ON_DECK",
                    "Skipped — no cash above the reserve floor for any new position", "warning")
                await self.broadcast({"type": "ai_log", "entry": entry})
                self._record_promotion_attempt(ticker, dip_low, "No buying capacity")
                return

            # Wash-sale rebuy block (2026-07-27) — pure in-memory dict lookup (see
            # Portfolio.recent_losses), so this runs before the cash pre-check below and
            # well before the real Claude re-analysis: no point paying for either if this
            # ticker is going to be rejected regardless. check_all_rules (used by the
            # manual-buy and rotation-swap paths) applies the identical gate via
            # RiskManager.check_wash_sale_cooldown — this is the equivalent check for the
            # automated On Deck promotion path specifically, which doesn't route through
            # check_all_rules.
            if not self.risk_manager.check_wash_sale_cooldown(ticker, self.portfolio):
                _last_loss = self.portfolio.recent_losses.get(ticker)
                _cd_days = self.risk_manager.wash_sale_cooldown_days
                entry = self.add_ai_log(ticker, "ON_DECK",
                    f"Skipped — wash-sale cooldown active (lost money on this ticker "
                    f"{_last_loss.date() if _last_loss else '?'}, {_cd_days}-day rebuy block)", "warning")
                await self.broadcast({"type": "ai_log", "entry": entry})
                self._record_promotion_attempt(ticker, dip_low, "Wash-sale cooldown active")
                # Evict from On Deck too (2026-07-28, user request) -- this ticker just proved
                # it can't legally be bought for the rest of the cooldown, so it shouldn't keep
                # sitting on the dashboard showing a live "Buy" badge. Every population site
                # that could otherwise re-add it (_wash_sale_blocked) is also guarded, so this
                # eviction sticks until the cooldown actually expires.
                self.near_miss_candidates.pop(ticker, None)
                # evicted=True (fixed 2026-08-02, GitHub #41) -- without this, the shared
                # finally block below can't tell this eviction apart from an ordinary
                # "attempt failed, keep watching it" case, and was putting the candidate
                # straight back into near_miss_candidates before this coroutine even finished.
                evicted = True
                asyncio.create_task(
                    asyncio.to_thread(_save_on_deck_cache, dict(self.near_miss_candidates)))
                return

            # Cheap cash pre-check (2026-07-22) — using the candidate's own cached
            # last-known price/stop (not yet the fresh re-analysis below), BEFORE paying for
            # a real Claude call that would be pointless if there's clearly not enough cash
            # regardless of what the fresh numbers turn out to be. Deliberately approximate:
            # entry/stop can shift a little once the real re-analysis lands, so this only
            # rejects a CLEAR shortfall against current data, not a marginal one — the exact,
            # authoritative cash check below (using the real post-analysis numbers) still
            # runs and is still what actually gates the order. Skipped entirely if the cached
            # price/stop aren't available (a brand-new or stale-data candidate) rather than
            # guessing.
            approx_price = nm_snapshot.get("last_price") if nm_snapshot else None
            approx_stop = nm_snapshot.get("stop_loss") if nm_snapshot else None
            if approx_price and approx_stop and approx_price > 0 and approx_stop > 0:
                approx_size = self.risk_manager.calculate_position_size(
                    approx_price, approx_stop, self.portfolio.total_value)
                if self._cash_reserve_insufficient(approx_size, self._available_cash()):
                    entry = self.add_ai_log(ticker, "ON_DECK",
                        "Insufficient cash reserve (pre-check against cached price) — "
                        "skipping before spending on a fresh AI re-analysis", "warning")
                    await self.broadcast({"type": "ai_log", "entry": entry})
                    self._record_promotion_attempt(
                        ticker, dip_low, "Insufficient cash reserve (pre-check)")
                    return

            # Earnings blackout (fixed 2026-08-08, GitHub #54) -- CLAUDE.md has documented
            # this as a hard auto-buy block since _earnings_soon() was first built, but its
            # only 2 call sites (the pre-2026-07-17 watchlist auto-buy path, and the
            # WS execute_buy handler behind a frontend function with zero real callers) were
            # both unreachable dead code -- this is the sole live buy path and never checked
            # it at all. Placed here, before the real Claude re-analysis call, for the same
            # reason as the cash pre-check just above: no point paying for a re-analysis on a
            # ticker that's about to be blocked regardless. Fails open on a data error (see
            # _earnings_soon's own docstring) -- never blocks a buy just because the earnings
            # calendar lookup itself failed.
            earnings_soon, earnings_date = await self._earnings_soon(ticker)
            if earnings_soon:
                entry = self.add_ai_log(ticker, "ON_DECK",
                    f"Skipped — earnings on {earnings_date}, within the auto-buy blackout window",
                    "warning")
                await self.broadcast({"type": "ai_log", "entry": entry})
                self._record_promotion_attempt(
                    ticker, dip_low, f"Earnings blackout ({earnings_date})")
                return

            if prefetched_report is not None:
                # Track 1/Track 2 merge (2026-08-27) -- this candidate's SMA trend
                # context was already folded into its normal universe-scan analysis
                # (see _process_universe_scan_result), so there's a real, current
                # report in hand already. Skip the second Claude call entirely rather
                # than re-deriving the identical judgment moments later.
                report = prefetched_report
            else:
                entry = self.add_ai_log(ticker, "ON_DECK",
                    "R/R recovered + confirmed uptick — running fresh analysis...", "info")
                await self.broadcast({"type": "ai_log", "entry": entry})

                try:
                    trade_history_summary = await self.portfolio.get_trade_history_summary(ticker)
                    analysis_history_summary = await self.portfolio.get_analysis_history_summary(ticker)
                    report = await self.research_engine.analyze_stock(
                        ticker, trade_history_summary, self.on_deck_notes.get(ticker, ""),
                        analysis_history_summary=analysis_history_summary,
                        sma_context=sma_context)
                except Exception as e:
                    entry = self.add_ai_log(ticker, "ON_DECK", f"Re-analysis failed: {e}", "error")
                    await self.broadcast({"type": "ai_log", "entry": entry})
                    self._record_promotion_attempt(ticker, dip_low, f"Re-analysis failed: {e}")
                    return

            # Pause/Stop re-check after the Claude re-analysis (GitHub #99) -- the calling
            # loop only checks paused/stopped between iterations, so a Stop clicked while
            # that multi-second call was in flight would otherwise still let this attempt
            # run all the way through a real, money-spending buy. Uses the same 4-step
            # sequence as the "No longer qualifies" branch rather than _fail_gate, which
            # isn't defined yet here (it closes over rr/min_rr, computed below). NOT an
            # eviction -- the shared finally block restores the candidate as it does for
            # any other failed attempt, so a resume simply retries it later.
            if self.paused or self.stopped:
                entry = self.add_ai_log(ticker, "ON_DECK",
                    "System paused/stopped during re-analysis — buy not executed", "warning")
                await self.broadcast({"type": "ai_log", "entry": entry})
                self._record_promotion_attempt(ticker, dip_low, "System paused/stopped")
                return
            # Market buy pause re-check (2026-11-21) -- the live watch can turn the pause on
            # during the multi-second re-analysis above. Not recorded as an attempt, and the
            # finally restores the card without dedup markers.
            if self._market_pause_active():
                entry = self.add_ai_log(ticker, "ON_DECK",
                    "Market pause turned on during re-analysis — buy not executed", "warning")
                await self.broadcast({"type": "ai_log", "entry": entry})
                pause_skipped = True
                return

            min_conviction = self.config["research"]["min_conviction_score"]
            base_rr = self.config["research"]["min_risk_reward_ratio"]

            def _note_track2_decline(outcome: str) -> None:
                # Only a real verdict on a Track 2 approaching-cross attempt that paid for
                # its own fresh analysis starts the retry cooldown (2026-10-30) -- never a
                # fallback report, and never the portfolio-state gates (cash, sector,
                # drawdown...), which can clear at any moment. See _track2_decline_cooling.
                if (sma_context is None or not sma_context.get("approaching")
                        or prefetched_report is not None
                        or getattr(report, "is_fallback", True)):
                    return
                self._track2_declines[ticker] = {
                    "date": self._now_et().date().isoformat(), "outcome": outcome,
                    "signal": report.signal.value, "conviction": report.conviction_score,
                }
                asyncio.create_task(asyncio.to_thread(
                    _save_track2_declines, dict(self._track2_declines)))

            def _refresh_nm_from_report(rr_val=None, required_rr_val=None):
                # 2026-07-28, user request: a failed promotion attempt used to discard the
                # fresh report it just paid for, leaving the On Deck card showing whatever
                # stale conviction/R/R/fair_value it had BEFORE this re-analysis -- so a
                # candidate that had genuinely fallen off (like NEE repeatedly failing R/R)
                # kept looking as strong as it did originally, sorted near the top by the
                # same stale numbers, and kept attracting re-analysis every time price
                # ticked up 2%. Writing the real numbers back here means the existing
                # composite scoring (_on_deck_composite_score) sorts it to where it actually
                # belongs on the very next render, same as a real persist-check does.
                if nm_snapshot is None:
                    return
                nm_snapshot["company_name"] = report.company_name
                nm_snapshot["sector"] = getattr(report, "sector", "")
                nm_snapshot["business_summary"] = getattr(report, "business_summary", "")
                nm_snapshot["thesis"] = report.thesis
                nm_snapshot["signal"] = report.signal.value
                nm_snapshot["conviction_score"] = report.conviction_score
                nm_snapshot["fair_value_estimate"] = report.fair_value_estimate
                nm_snapshot["margin_of_safety_pct"] = report.margin_of_safety_pct
                nm_snapshot["atr_pct"] = getattr(report, "atr_pct", 0.0)
                if report.entry_price > 0:
                    nm_snapshot["last_price"] = report.entry_price
                if report.entry_price > 0 and report.stop_loss > 0:
                    nm_snapshot["stop_loss_pct"] = _derive_stop_pct(
                        report.entry_price, report.stop_loss,
                        self.config["take_profit"]["stop_loss_pct"])
                if rr_val is not None:
                    nm_snapshot["rr"] = rr_val
                if required_rr_val is not None:
                    nm_snapshot["required_rr"] = required_rr_val
                # A full re-analysis invalidates the old AI-entry recommendation (it was
                # reasoned from the pre-re-analysis fair_value/thesis) -- reset the same way
                # a real persist-check does, forcing a fresh one once a new uptick streak is
                # observed rather than keeping a now-stale entry price/reasoning displayed.
                nm_snapshot["direction"] = None
                nm_snapshot["streak"] = 0
                nm_snapshot["ai_entry_price"] = None
                nm_snapshot["ai_entry_low_ref"] = None
                nm_snapshot["ai_entry_reasoning"] = ""
                nm_snapshot["ai_entry_seen_below"] = False

            if (getattr(report, "is_fallback", True)
                    or report.signal.value not in ("BUY", "STRONG BUY")
                    or report.conviction_score < min_conviction
                    or report.entry_price <= 0 or report.stop_loss <= 0):
                entry = self.add_ai_log(ticker, "ON_DECK",
                    f"No longer qualifies on fresh data — {report.signal.value} | "
                    f"Conviction {report.conviction_score}/10", "warning")
                await self.broadcast({"type": "ai_log", "entry": entry})
                self._record_promotion_attempt(
                    ticker, dip_low, f"No longer qualifies — {report.signal.value}",
                    conviction=report.conviction_score, price=report.entry_price)
                _note_track2_decline(f"No longer qualifies — {report.signal.value}")
                if not getattr(report, "is_fallback", True):
                    _refresh_nm_from_report()
                return

            risk = report.entry_price - report.stop_loss
            fair_value = report.fair_value_estimate
            if risk > 0 and fair_value > 0:
                rr = compute_bounded_rr(
                    risk, fair_value - report.entry_price, getattr(report, "atr_pct", 0.0),
                    self.config["research"].get("stop_atr_min_mult", 1.0),
                    self.config["research"].get("reward_atr_max_mult", 6.0),
                    report.entry_price,
                )
            else:
                rr = 0.0
            rr_step = self.config["research"].get("on_deck_rr_conviction_step", 0.1)
            rr_floor = self.config["research"].get("on_deck_rr_floor", 1.5)
            min_rr = _required_rr(report.conviction_score, min_conviction, base_rr, rr_step, rr_floor)
            # Track 2 override (2026-08-24, SMA Trend-Confirmation Track design,
            # ported from AIShortTrading) -- a candidate that reached this gate via
            # the SMA golden-cross path (sma_context is not None) can still buy
            # despite R/R falling short of its own conviction-scaled gate, IF the
            # fresh analysis's own trend_confirms_entry judgment says this is a
            # genuine, current uptrend AND rr still clears the absolute floor.
            # Conviction was already re-checked above this block (the "No longer
            # qualifies" branch), so it's not re-checked here. See
            # _track2_rr_override_applies's own docstring.
            track2_override = _track2_rr_override_applies(
                sma_context is not None, getattr(report, "trend_confirms_entry", False),
                rr, rr_floor)
            async def _fail_gate(reason: str, log_msg: str, level: str = "warning"):
                # Shared 5-step failure sequence (2026-08-24, GitHub #90) -- every gate
                # check from here down (R/R below gate, above-gate AI decline, daily loss
                # limit, drawdown state, sector concentration, position too small,
                # insufficient cash) repeated the identical add_ai_log -> broadcast ->
                # _record_promotion_attempt -> _refresh_nm_from_report -> return sequence,
                # differing only in the reason string and log message. A fix to one
                # (e.g. adding an 8th gate, or changing what gets persisted on failure)
                # used to require editing 7 near-identical call sites by memory -- easy to
                # update six and miss one, leaving that one gate silently out of sync
                # (e.g. forgetting to refresh nm_snapshot, leaving a stale card on the
                # dashboard for just that gate). `report`/`rr`/`min_rr`/`ticker`/`dip_low`
                # are all already in scope by the time this closure is defined -- every
                # one of the 7 real call sites has rr/min_rr computed by this point in the
                # function, which is exactly why the earlier "No longer qualifies" branch
                # (before rr/min_rr exist yet) is NOT migrated to this helper.
                entry = self.add_ai_log(ticker, "ON_DECK", log_msg, level)
                await self.broadcast({"type": "ai_log", "entry": entry})
                self._record_promotion_attempt(
                    ticker, dip_low, reason,
                    conviction=report.conviction_score, rr=rr, price=report.entry_price)
                _refresh_nm_from_report(rr_val=rr, required_rr_val=min_rr)

            if rr < min_rr and not track2_override:
                await _fail_gate(
                    f"R/R fell below gate ({rr:.2f} < {min_rr:.2f})",
                    f"R/R fell back below gate on fresh data — {rr:.2f} < {min_rr:.2f}")
                _note_track2_decline(f"R/R fell below gate ({rr:.2f} < {min_rr:.2f})")
                return
            if track2_override and rr < min_rr:
                entry = self.add_ai_log(ticker, "ON_DECK",
                    f"R/R below gate ({rr:.2f} < {min_rr:.2f}) but SMA trend-confirmation "
                    f"override applied — AI confirmed a genuine, current uptrend", "info")
                await self.broadcast({"type": "ai_log", "entry": entry})

            # Above-gate ambiguity check at the actual buy trigger (2026-08-13, owner
            # design after the OXY incident) -- clearing the gate here can mean a genuine
            # opportunity, or the same ambiguity _on_deck_ai_gate_above_gate already
            # judges for retention/backfill: a tight stop sitting close to price
            # mechanically inflating the ratio without the setup actually improving. That
            # judgment already ran on OXY itself twice the same morning (both declines,
            # at persist-check and at an On Shore backfill check) but never at the actual
            # moment of spending real money -- the highest-stakes place to ask it.
            # fail_default=False: a call failure blocks the buy rather than letting a
            # missing AI judgment wave one through, same AI Data Integrity principle as
            # every other real trading figure in this codebase. Not an eviction on "no" --
            # treated the same as any other gate failure in this function (this specific
            # attempt didn't land, the candidate keeps watching); _refresh_nm_from_report
            # resets the uptick streak so it can't immediately re-fire on the same
            # unchanged setup next tick.
            if _on_deck_rr_above_gate(rr, min_rr):
                still_good_buy, reasoning = await self._on_deck_ai_gate_above_gate(
                    ticker=ticker, company_name=report.company_name, thesis=report.thesis,
                    price=report.entry_price, fair_value_estimate=fair_value,
                    stop_loss=report.stop_loss, rr=rr, required_rr=min_rr,
                    conviction_score=report.conviction_score, fail_default=False,
                )
                if not still_good_buy:
                    await _fail_gate(
                        f"R/R above gate, AI declined at buy trigger ({rr:.2f} > {min_rr:.2f})",
                        f"R/R {rr:.2f} above its own gate ({min_rr:.2f}) at the buy trigger "
                        f"— AI judged it's not a genuine opportunity: {reasoning}")
                    _note_track2_decline(
                        f"R/R above gate, AI declined at buy trigger ({rr:.2f} > {min_rr:.2f})")
                    return

            if ticker in self.portfolio.positions:  # re-check post-await race
                return

            # max_positions is now purely the sizing guideline used by calculate_position_size
            # (below) — it no longer gates whether a new buy can happen at all. Previously,
            # hitting the headcount cap forced a rotation-swap attempt (sell the weakest
            # current holding) before any buy could proceed, and abandoned the buy entirely
            # if no weak-enough holding qualified to swap — even when real deployable cash
            # already existed (e.g. from partial T1/T2 proceeds sitting idle). Agreed
            # 2026-07-20, built 2026-07-21: the real constraint is cash above the reserve
            # floor, already checked correctly below (required_reserve) — that's now the
            # sole gate. Position count can grow past max_positions as long as cash allows;
            # no automatic ceiling is added on top of that by design (user manages headcount
            # manually via max_positions if the real count drifts too far past the intended
            # average, since they're actively watching the dashboard).

            if not self.risk_manager.check_daily_loss(self.portfolio):
                await _fail_gate("Daily loss limit reached", "Daily loss limit reached — skipping")
                return
            dd_state = self.risk_manager.check_drawdown(self.portfolio)
            if dd_state in ("halt", "exit_review", "defensive"):
                await _fail_gate(
                    f"Portfolio in {dd_state} state",
                    f"Portfolio in {dd_state} state — skipping ({self._drawdown_diagnostic()})")
                return

            # Sector concentration (fixed 2026-08-02, GitHub #42) -- check_all_rules already
            # enforces this on the manual-buy and rotation-swap paths, but this function (the
            # sole automated On Deck promotion path since 2026-07-17) never called it, so the
            # user-enabled sector_concentration_enabled/max_sector_positions cap silently did
            # nothing here despite being turned on in Settings.
            sector = getattr(report, "sector", "")
            if not self.risk_manager.check_sector_concentration(self.portfolio, sector):
                await _fail_gate(
                    f"Sector concentration limit reached ({sector})",
                    f"Sector concentration limit reached ({sector}) — skipping")
                return

            position_size = self.risk_manager.calculate_position_size(
                report.entry_price, report.stop_loss, self.portfolio.total_value)
            shares = position_size / report.entry_price if report.entry_price > 0 else 0
            if shares < 0.001:
                await _fail_gate("Position size too small", "Position size too small — skipping")
                return

            # Lock scope is deliberately tight -- just the shared-state check-then-reserve,
            # not the failure-path logging/broadcast below (which await and don't need to
            # be serialized against other concurrent promotion attempts).
            async with self._promotion_cash_lock:
                insufficient = self._cash_reserve_insufficient(
                    position_size, self._available_cash())
                if not insufficient:
                    self._reserved_cash += position_size
                    reserved_amount = position_size
            if insufficient:
                await _fail_gate("Insufficient cash reserve", "Insufficient cash reserve — skipping")
                return

            targets = (list(report.take_profit_targets) if report.take_profit_targets else [
                round(report.entry_price * (1 + self.config["take_profit"]["t1_pct"] / 100), 2),
                round(report.entry_price * (1 + self.config["take_profit"]["t2_pct"] / 100), 2),
                round(report.entry_price * (1 + self.config["take_profit"]["t3_pct"] / 100), 2),
            ])

            from src.decision.signal_generator import TradeSignal
            from src.research.engine import Signal as Sig
            sig_enum = Sig.STRONG_BUY if report.signal.value == "STRONG BUY" else Sig.BUY
            signal = TradeSignal(
                ticker=ticker, signal=sig_enum, conviction=report.conviction_score,
                entry_price=report.entry_price, stop_loss=report.stop_loss,
                take_profit_targets=targets,
                position_size_pct=(report.position_size_pct
                                    or self.config["risk_management"].get("starting_position_pct", 3.0)),
                position_size_dollars=position_size, shares=shares,
                reasoning=f"On Deck Deploy — R/R recovered to {rr:.2f} with confirmed uptick",
                # research_report used to be hardcoded None here (2026-08-21 fix) --
                # this is the sole live buy path, and the real, fresh `report` this
                # whole function already re-analyzed with is right here in scope; the
                # old None discarded the AI's real thesis/reasoning for every single
                # live buy, the exact data "Why AI Bought This" (Position.buy_thesis
                # etc.) needs. rr/required_rr are the exact numbers that just cleared
                # the gate a few lines above, not a later reconstruction.
                research_report=report, generated_at=datetime.now(), should_execute=True,
                sector=getattr(report, "sector", ""),
                rr=rr, required_rr=min_rr,
            )

            # Last possible moment before real money moves (GitHub #99) -- several of the
            # gates above (the above-gate AI retention judgment in particular) can
            # themselves await a real Claude call, so a Stop can land between the
            # post-analysis check further up and this point. Same _fail_gate treatment as
            # every other gate: logged, recorded as a promotion attempt, candidate kept.
            # Reserved cash is released by the shared finally block on this path too.
            if self.paused or self.stopped:
                await _fail_gate("System paused/stopped",
                                 "System paused/stopped — buy not executed")
                return

            try:
                order = await self.order_manager.execute(signal)
            except Exception as e:
                await _fail_gate(f"Buy failed: {e}", f"Buy failed: {e}", level="error")
                return

            if order and order.status not in (OrderStatus.REJECTED, OrderStatus.CANCELLED):
                bought = True
                # Keep the money committed until the fill is actually reconciled
                # (2026-09-01, full-codebase review) -- the finally block below releases
                # the in-flight reservation unconditionally, which on the common PENDING
                # resolution handed cash back that portfolio.cash hasn't been debited
                # for yet. Settles automatically once the position exists.
                if ticker not in self.portfolio.positions:
                    self._register_pending_buy(ticker, position_size)
                # Log the real fill price, not the AI's pre-trade recommendation
                # (2026-08-08, GitHub #53) -- this is the primary live buy path (On Deck
                # promotion), so this specific call site is the highest-value fix of the
                # 12 in this batch. Real share count and trade_id too as of 2026-09-01;
                # see _log_buy_trade.
                await self._log_buy_trade(signal, order)
                # Report what _log_buy_trade actually confirmed (2026-09-01) -- it
                # resolves the real fill onto the signal, so the dashboard and the AI
                # feed show the true price/quantity instead of the recommendation.
                shares = signal.shares
                result = {"ticker": ticker, "status": order.status.value,
                          "filled_price": order.filled_price or signal.entry_price,
                          "shares": shares}
                await self.broadcast({"type": "trade_executed", "trade": result})
                await self.broadcast({"type": "portfolio", "portfolio": self.get_portfolio_snapshot()})
                _fp = order.filled_price or signal.entry_price or report.entry_price
                # Distinct phase tag for the actual buy-execution line (2026-07-21, a
                # backlog item from 2026-07-16 finally done) -- ON_DECK_DEPLOY, separate
                # from the generic ON_DECK tag every other recommendation/uptick/rejection
                # entry in this function uses, so the real buy moment stands out in the
                # AI Research Engine feed instead of blending into routine On Deck chatter.
                entry = self.add_ai_log(ticker, "ON_DECK_DEPLOY",
                    f"BUY (On Deck Deploy) {shares:.4g} shares @ ${_fp:.2f} | "
                    f"Conviction {report.conviction_score}/10 | R/R {rr:.2f} | "
                    f"Stop ${report.stop_loss:.2f}", "buy")
                await self.broadcast({"type": "ai_log", "entry": entry})
                asyncio.create_task(_notify(
                    f"BUY {ticker} (On Deck Deploy)",
                    f"{shares:.4g} shares @ ${_fp:.2f} | R/R recovered to {rr:.2f} after confirmed uptick",
                    priority="high", tags="white_check_mark"))
                logger.info("On Deck Deploy buy %s — %.4g shares @ $%.2f (R/R %.2f)",
                            ticker, shares, _fp, rr)
                self._record_promotion_attempt(
                    ticker, dip_low, "Bought",
                    conviction=report.conviction_score, rr=rr, price=_fp)
            elif order:
                await _fail_gate(
                    f"Rejected by broker: {order.status.value}",
                    f"Buy rejected by broker: {order.status.value}", level="error")
        finally:
            if marked_in_flight:
                self._promotion_in_flight.discard(ticker)
            if reserved_amount:
                self._reserved_cash -= reserved_amount
            if bought and nm_snapshot is not None:
                # Capture whatever AI-entry recommendation/reasoning actually triggered THIS
                # attempt (2026-07-20) -- visible on the On Deck card right up until the
                # moment of purchase, otherwise lost the instant the ticker leaves
                # near_miss_candidates with nothing in the position detail view explaining
                # why it was bought. Retracement-mode promotions have no ai_entry_price/
                # reasoning to capture (both None/"" on the snapshot) -- stored anyway so the
                # position detail view can at least show "no AI entry reasoning recorded"
                # accurately rather than the key being entirely absent.
                self.buy_reasoning[ticker] = {
                    "ai_entry_price": nm_snapshot.get("ai_entry_price"),
                    "ai_entry_reasoning": nm_snapshot.get("ai_entry_reasoning", ""),
                    "entry_mode": self.config["research"].get("on_deck_entry_mode", "ai"),
                    "recorded_at": self._now_et().isoformat(),
                }
                asyncio.create_task(
                    asyncio.to_thread(_save_buy_reasoning, dict(self.buy_reasoning)))
            elif pause_skipped:
                # Market buy pause (2026-11-21) -- put the card back exactly as it was (only the
                # pending flag cleared), never the failed-attempt dedup markers below.
                if nm_snapshot is not None and ticker not in self.portfolio.positions:
                    nm_snapshot["ai_entry_pending"] = False
                    # Same "first-to-land wins" guard as the failed-attempt branch below.
                    if ticker not in self.near_miss_candidates:
                        self.near_miss_candidates[ticker] = nm_snapshot
            elif (not bought and not evicted and nm_snapshot is not None
                    and ticker not in self.portfolio.positions):
                nm_snapshot["ai_entry_pending"] = False
                if dip_low is not None:
                    nm_snapshot["promotion_failed_low"] = dip_low
                    # Price at the moment of THIS failed attempt (2026-07-23) -- lets the
                    # dedup guard require price to recover meaningfully further past this
                    # exact level before retrying, not just stay stuck forever whenever the
                    # dip's own low happens to never print a new value. See
                    # _dip_recovery_dedup_cleared.
                    nm_snapshot["promotion_failed_at_price"] = nm_snapshot.get("last_price")
                else:
                    # Both no-dip triggers are independently evaluated every tick regardless
                    # of which one actually caused this attempt (see near_miss_monitor_loop),
                    # so both get their dedup value refreshed on a failed attempt — whichever
                    # one(s) were past their bar at this moment are now suppressed until they
                    # grow further, same as if only one had fired.
                    nm_snapshot["no_dip_failed_at_pct_gain"] = nm_snapshot.get("no_dip_pct_gain", 0.0)
                    nm_snapshot["no_dip_failed_at_up_count"] = nm_snapshot.get("no_dip_up_count", 0)
                # Re-check right before writing (2026-08-28, audit finding — same
                # "first-to-land wins" guard GitHub #50 already added to the On Deck
                # backfill's own write). This attempt's analyze_stock() call (plus,
                # if R/R landed above gate, a second AI judgment call) can take long
                # enough for a concurrent backfill to have already legitimately
                # re-added this same ticker with fresher conviction/R/R/thesis while
                # this attempt was still in flight -- an unconditional overwrite here
                # would silently discard that fresher data with this attempt's own
                # stale pre-attempt snapshot.
                if ticker not in self.near_miss_candidates:
                    self.near_miss_candidates[ticker] = nm_snapshot

    async def _capture_daily_performance_snapshot(self):
        """One entry per trading day: portfolio value + the 3 major index closes, so a
        single bad day (like today's real 0.27% vs SPY's 0.86%) can be told apart from a
        genuine multi-week pattern (2026-07-21, user's own concern). Fired once per weekday
        from the same trigger point as _generate_daily_report, a few minutes after market
        close so the day's real closing prices are available. Read-only against live
        quotes, never touches trading state -- wrapped in its own broad try/except so a
        failure here can never affect the daily report or anything else on that trigger."""
        try:
            today_str = self._now_et().strftime("%Y-%m-%d")
            # Concurrent, not one await at a time (GitHub #155) -- three independent
            # network round-trips, same fix already applied to the Day P/L popup's own
            # ETF fetches (GitHub #94). Deliberately NOT return_exceptions=True: a
            # raising quote should still propagate to this function's own outer
            # try/except and skip the whole snapshot, exactly as it did sequentially.
            spy, qqq, dia = await asyncio.gather(
                self.market_data.get_quote("SPY"),
                self.market_data.get_quote("QQQ"),
                self.market_data.get_quote("DIA"),
            )
            entry = {
                "date": today_str,
                "portfolio_value": round(self.portfolio.total_value, 2),
                "spy_close": round(spy.price, 2) if spy and spy.price else None,
                "qqq_close": round(qqq.price, 2) if qqq and qqq.price else None,
                "dia_close": round(dia.price, 2) if dia and dia.price else None,
            }
            # Replace any existing entry for today rather than accumulating duplicates --
            # this can legitimately fire more than once for the same date if the process
            # restarts after the trigger already fired earlier that day.
            self.performance_history = [
                p for p in self.performance_history if p["date"] != today_str]
            self.performance_history.append(entry)
            asyncio.create_task(
                asyncio.to_thread(_save_performance_history, list(self.performance_history)))
            logger.info("Captured daily performance snapshot for %s: portfolio $%.2f, "
                        "SPY $%s, QQQ $%s, DIA $%s",
                        today_str, entry["portfolio_value"], entry["spy_close"],
                        entry["qqq_close"], entry["dia_close"])
        except Exception as e:
            logger.warning("Failed to capture daily performance snapshot: %s", e)

    async def _capture_benchmark_snapshot(self):
        """Extends _capture_daily_performance_snapshot (same trigger, same
        few-minutes-after-close timing) with today's composition-weighted
        benchmark row. See docs/superpowers/specs/2026-07-29-composition-weighted-benchmark-design.md.
        Wrapped in its own broad try/except, same as the sibling snapshot --
        a failure here must never block the daily report or anything else."""
        try:
            from src.analytics.benchmark_store import BenchmarkStore, classify_ticker
            from src.analytics.composition_benchmark import has_real_close

            db_path = self.config.get("database", {}).get("path", "data/aitrading.db")
            store = BenchmarkStore(db_path)
            store.initialize()

            today_str = self._now_et().strftime("%Y-%m-%d")
            settled = store.get_settled_days()
            provisional = store.get_provisional_dates()
            if today_str in settled and today_str not in provisional:
                return  # already captured today for real -- restart re-fired this trigger
            # A provisional today (rare here -- only if an ETF's prev-day close
            # wasn't published yet even by evening) is recomputed, same
            # self-healing behavior as the backfill script's reprocessing.

            holdings_value = _live_holdings_value()
            if not holdings_value:
                return

            # to_thread (2026-08-31) -- same sync-Wikipedia-fetch-on-the-event-loop
            # fix as _live_benchmark_classifications; this snapshot job runs in the
            # evening, but a stale universe cache here still froze the loop.
            sp500 = set(await asyncio.to_thread(get_universe, ["S&P 500"]))
            sp400 = set(await asyncio.to_thread(get_universe, ["S&P 400"]))
            sp600 = set(await asyncio.to_thread(get_universe, ["S&P 600"]))

            def get_sector(ticker):
                pos = self.portfolio.positions.get(ticker)
                return pos.sector if pos and pos.sector else None

            def get_cap_tier_membership():
                return (sp500, sp400, sp600)

            classifications = {
                t: classify_ticker(t, store, get_sector, get_cap_tier_membership)
                for t in holdings_value
            }

            sector_etfs = {c[0] for c in classifications.values() if c[0]}
            cap_tier_etfs = {c[1] for c in classifications.values()}
            etf_daily_returns = {}
            today_is_provisional = False

            # Fetch every ETF's quote+history concurrently (GitHub #155) -- these are
            # independent network round-trips that were being awaited strictly one at a
            # time, the same shape already fixed for the Day P/L popup (GitHub #94).
            # Only the I/O moves; the per-ETF decision logic below is unchanged and
            # still runs sequentially over the gathered results. No return_exceptions,
            # so a raising fetch still aborts the whole snapshot via the outer
            # try/except exactly as it did before.
            async def _fetch_etf(etf: str):
                return etf, await asyncio.gather(
                    self.market_data.get_quote(etf),
                    self.market_data.get_historical(etf, period="5d", interval="1d"),
                )

            fetched = await asyncio.gather(
                *(_fetch_etf(etf) for etf in sector_etfs | cap_tier_etfs))

            for etf, (quote, history) in fetched:
                real_prev_close = (
                    len(history) >= 2 and has_real_close(etf, history[-2]["date"],
                        {etf: {row["date"]: row["close"] for row in history}})
                )
                if quote and quote.price and real_prev_close:
                    prev_close = history[-2]["close"]
                    etf_daily_returns[etf] = (quote.price / prev_close - 1) if prev_close else 0.0
                else:
                    etf_daily_returns[etf] = 0.0
                    today_is_provisional = True

            day_return = weighted_daily_return(holdings_value, classifications, etf_daily_returns)

            prior_dates = sorted(d for d in settled if d != today_str)
            prior_value = settled[prior_dates[-1]] if prior_dates else 100.0
            new_value = prior_value * (1 + day_return)

            total = sum(holdings_value.values())
            composition = {t: v / total for t, v in holdings_value.items()}
            store.save_settled_day(today_str, new_value, composition, is_provisional=today_is_provisional)
            logger.info("Captured benchmark composition snapshot for %s: index=%.4f%s",
                        today_str, new_value, " [provisional]" if today_is_provisional else "")
        except Exception as e:
            logger.warning("Failed to capture benchmark composition snapshot: %s", e)

    async def _generate_daily_report(self):
        """End-of-day recap — read-only against the DB, one Claude call, one ntfy push.
        Wrapped in a broad try/except so a failure here can never affect trading."""
        try:
            today_str = self._now_et().strftime("%Y-%m-%d")

            trade_file = Path("data/trade_history") / f"{today_str}.jsonl"
            trades = []
            if trade_file.exists():
                for line in trade_file.read_text(encoding="utf-8").splitlines():
                    try:
                        trades.append(json.loads(line))
                    except Exception:
                        continue

            # Short Mirror trades (2026-12-04) never reach the long trade log above -- they have their own.
            try:
                short_lines = _SHORT_MIRROR_TRADES_PATH.read_text(encoding="utf-8").splitlines()
            except OSError:
                short_lines = []
            tz = ZoneInfo(self.config.get("research", {}).get("market_timezone", "America/New_York"))
            short_trades = dreport.short_trades_on(short_lines, today_str, tz)

            import sqlite3 as _sqlite3
            with _sqlite3.connect(self._log_db_path, timeout=_SQLITE_TIMEOUT_SECS) as conn:
                # Newest first, then put back in order: on a busy day the report keeps the latest lines (where
                # a warning's resolution is). Which lines count as notable is dreport.notable_log_lines: errors,
                # warnings and confirmations ('buy'/'sell' added 2026-07-22 -- the real fill lines use them, and
                # without them the recap quoted GEN's stale "pending fill"), plus every dip-buyer and short-mirror
                # line (2026-12-04 -- it saw XRAY's 08:00 "keeping the current stop" warning but not the 08:20
                # info line that moved the stop).
                rows = conn.execute(
                    "SELECT timestamp, ticker, phase, content, level FROM ai_log "
                    "WHERE date(created_at) = date('now', 'localtime') "
                    "ORDER BY id DESC LIMIT 3000"
                ).fetchall()[::-1]
            notable, notable_total = dreport.notable_log_lines(rows)

            # 2026-12-04: the account value and day P&L come from Portfolio, which nets out what the open shorts
            # owe. This used to add Alpaca's cash (short-sale money included) to the longs itself -- 12-03 read
            # "up $2,178.34 (+21.3%)" on a +$25 day.
            prompt = dreport.build_prompt(
                today=today_str, total_value=self.portfolio.total_value, day_pnl=self.portfolio.day_pnl,
                day_start=self.portfolio.day_start_value, long_count=len(self.portfolio.positions),
                short_count=len(self._short_positions_snapshot()),
                short_liability=float(getattr(self.portfolio, "short_liability", 0.0) or 0.0),
                long_trades=trades, short_trades=short_trades, log_lines=notable, log_total=notable_total)

            if not self.research_engine.client:
                logger.warning("Daily report skipped — no ANTHROPIC_API_KEY")
                return

            model = self.config.get("research", {}).get("model_quick_scan", "claude-haiku-4-5")
            # Through the engine's shared call (2026-10-26), not a raw messages.create:
            # its max_tokens=400 had no thinking headroom, so on Haiku 5.5 thinking used
            # the whole cap and the report failed 7 of its first 8 days. The helper
            # still extracts via extract_response_text and RAISES ValueError when no
            # text block exists -- caught here to preserve this site's own deliberate
            # tolerance: unlike a real trading decision, this display-only daily report
            # still logs and pushes an explicit "no text in response" summary rather than
            # silently sending the owner nothing.
            try:
                summary = (await self.research_engine._call_claude_with_retry(
                    model=model, max_tokens=400,
                    messages=[{"role": "user", "content": prompt}],
                )).strip()
                generated = True
            except ValueError:
                summary = "Daily report generation failed — no text in response."
                generated = False

            entry = self.add_ai_log("SYSTEM", "DAILY_REPORT", summary, "info")
            await self.broadcast({"type": "ai_log", "entry": entry})

            await _notify(f"📊 Daily Report — {today_str}", summary,
                          priority="default", tags="bar_chart")
            if generated:
                logger.info("Daily report generated and sent for %s", today_str)
            else:
                logger.warning("Daily report for %s had no text — sent the failure "
                               "notice instead", today_str)
        except Exception as e:
            logger.error("Daily report generation failed: %s", e)

    async def _run_batched_chunk_loop(
        self, chunk_source, on_result, should_stop=None,
        analysis_history_summaries: dict[str, str] | None = None,
        sma_contexts: dict[str, dict] | None = None,
    ):
        """Adaptive Batch-API chunk orchestrator shared by pre-open Phase 1 (watchlist
        re-vet — a static pre-sliced chunk source) and Phase 2 (universe fill — a chunk
        source that lazily runs quick_screen to build each ~100-ticker chunk on demand).
        `chunk_source` is an async iterable yielding already-sized `list[str]` chunks.
        Submits the first chunk via research_engine.submit_analysis_batch(). While a
        chunk is in flight, if it has been running longer than
        max(3 minutes, 2x the fastest chunk completed so far this run) and neither
        self.paused, self.stopped, nor the caller's `should_stop()` says to stop, pulls
        and submits the next chunk from `chunk_source` concurrently (capped at 2 chunks
        in flight at once) rather than waiting further — a slow batch doesn't stall the
        whole scan, but a normal-speed run stays sequential with no wasted concurrent
        spend. Calls `on_result(ticker, report)` (async) for every ticker as soon as its
        batch's results are ready, in whatever order batches complete. New chunks stop
        being pulled once `should_stop()` returns True or self.paused/self.stopped is
        set (2026-08-20), but any already
        in-flight batch is always allowed to finish and its results are always
        processed — already-submitted batch work is already paid for and is never
        discarded outright (the caller's own on_result can still choose not to act on a
        given result, e.g. Phase 2 re-checking slots_available() before adding).
        SAFETY NET: if a submitted batch shows zero progress (no succeeded/errored count
        movement) for longer than FALLBACK_TIMEOUT, it's treated as stuck — the batch is
        cancelled and every ticker in that chunk is instead analyzed via the proven
        sequential analyze_stock() path, so a degraded/stalled Batch API queue (observed
        live on 2026-07-15 — see CLAUDE.md) can never leave the pre-open scan hung with
        zero results. Confirmed via direct account history that a real batch has never
        taken longer than ~7 minutes even at 977 requests, so this timeout has generous
        margin above normal variance while still recovering well before market open.

        analysis_history_summaries (2026-08-21, optional, keyed by ticker) is passed
        straight through to submit_analysis_batch/analyze_stock -- only the persist-check
        re-vet (a small chunk of RECURRING On Deck candidates) pre-fetches and passes
        one; the full universe scan doesn't, same cost/relevance-scoped exclusion as
        trade_history_summary. See _build_analysis_history_section's own docstring in
        src/research/engine.py for the full design.

        sma_contexts (2026-08-27, optional, keyed by ticker) is passed straight through
        to submit_analysis_batch/analyze_stock the same way -- only the universe-scan
        chunk source (_run_pre_open_batch/_run_midday_rescan) builds and passes one,
        from the free SMA data quick_screen already returns for every survivor. See
        submit_analysis_batch's own docstring for the full Track 1/Track 2 merge."""
        should_stop = should_stop or (lambda: False)
        chunk_iter = chunk_source.__aiter__()
        exhausted = False

        async def _next_chunk() -> list[str] | None:
            nonlocal exhausted
            if exhausted:
                return None
            try:
                return await chunk_iter.__anext__()
            except StopAsyncIteration:
                exhausted = True
                return None

        MIN_ADAPTIVE_WAIT = 180.0  # 3 minute floor
        MAX_CONCURRENT = 2
        FALLBACK_TIMEOUT = 600.0  # 10 minutes of genuinely zero progress -> assume stuck
        ABSOLUTE_MAX_WAIT = 1800.0  # 30 min hard cap even if slowly, truly progressing
        fastest_seen: float | None = None
        in_flight: dict[asyncio.Task, float] = {}

        async def _sequential_fallback(chunk: list[str]) -> None:
            """Checks self.paused/self.stopped/should_stop() before EVERY ticker (fixed
            2026-08-25, live incident) -- unlike _try_submit_next's own gate on pulling a
            NEW chunk, this loop previously had no interrupt check of its own at all, so
            once it started it ground through every remaining ticker in the chunk (up to
            ~100) regardless of a Pause/Stop issued mid-run. Live-caught: a real account-
            wide Anthropic usage-limit lockout meant every single call in this loop was
            failing, but /api/stop (which DOES correctly stop new chunks/batches from
            starting per _try_submit_next below) had no effect on this already-running
            loop -- the owner's explicit "stop the scan" request could only actually be
            honored by a full service restart, which kills every in-flight asyncio task
            unconditionally. A mid-chunk Pause/Stop now breaks out within one ticker
            instead of requiring a restart to actually take effect."""
            _history = analysis_history_summaries or {}
            _sma = sma_contexts or {}
            for ticker in chunk:
                if self.paused or self.stopped or should_stop():
                    logger.info(
                        "Sequential fallback interrupted (paused/stopped) with %d "
                        "ticker(s) still remaining in this chunk", len(chunk))
                    return
                try:
                    report = await self.research_engine.analyze_stock(
                        ticker, analysis_history_summary=_history.get(ticker, ""),
                        sma_context=_sma.get(ticker))
                    if getattr(report, "is_account_locked", False):
                        # A hard, account-wide Claude API lockout (2026-08-25, live
                        # incident) -- every remaining ticker in this run is guaranteed
                        # to fail identically, so grinding through the rest wastes time
                        # for zero benefit. Auto-pauses (not stops) so position_update_loop
                        # keeps protecting held positions -- same halt severity /api/pause
                        # already uses for "AI is unavailable right now" -- and reports it
                        # plainly on the AI Research Engine log so it's never mistaken for
                        # ordinary silence. Resuming (once the account issue is actually
                        # resolved) is the same one-click Resume button as any other pause.
                        self.paused = True
                        self._save_run_state()
                        entry = self.add_ai_log(
                            "SYSTEM", "SYSTEM",
                            f"⚠ Claude API account lockout detected ({report.thesis}) — "
                            "auto-paused to stop wasting scan time; held positions remain "
                            "protected. Resolve the account issue, then click Resume.",
                            "error",
                        )
                        await self.broadcast({"type": "ai_log", "entry": entry})
                        await self.broadcast({"type": "run_status", "run_status": self.run_status()})
                        return
                    await on_result(ticker, report)
                except Exception as e:
                    logger.error("Sequential fallback failed for %s: %s", ticker, e)
                await asyncio.sleep(1)

        async def _run_one_batch(chunk: list[str]) -> float | None:
            batch_id, inputs_by_ticker = await self.research_engine.submit_analysis_batch(
                chunk, analysis_history_summaries=analysis_history_summaries,
                sma_contexts=sma_contexts)
            if not batch_id:
                logger.warning(
                    "Batch submission produced no batch_id for a %d-ticker chunk — "
                    "falling back to sequential analysis", len(chunk))
                await _sequential_fallback(chunk)
                return None
            start = time.monotonic()
            # Fixed 2026-07-19 — the old check only compared elapsed time against
            # FALLBACK_TIMEOUT, regardless of whether the batch was actually moving. Confirmed
            # live: a 92-ticker chunk had genuinely reached 57/92 succeeded when this fired and
            # cancelled it anyway, losing the batch discount on the other 35 for no reason —
            # the log even claimed "zero progress" without ever actually checking for movement.
            # Now tracks the sum of terminal-state counts (succeeded+errored+canceled+expired)
            # between polls and only resets the stuck-clock when that number actually grows, so
            # a genuinely frozen batch is still caught in FALLBACK_TIMEOUT, but a slowly-but-
            # truly-progressing one is left alone. ABSOLUTE_MAX_WAIT is a hard backstop so a
            # batch that trickles just fast enough to keep resetting the clock can't stall the
            # whole pre-open scan indefinitely.
            last_progress_ts = start
            last_done_count = 0
            stuck = False
            stuck_reason = ""
            while True:
                await asyncio.sleep(15)
                try:
                    status = await self.research_engine.poll_batch_status(batch_id)
                except Exception as e:
                    logger.warning("Batch poll error for %s: %s", batch_id, e)
                    continue
                if status.processing_status == "ended":
                    break
                counts = status.request_counts
                done_count = counts.succeeded + counts.errored + counts.canceled + counts.expired
                now = time.monotonic()
                if done_count > last_done_count:
                    last_done_count = done_count
                    last_progress_ts = now
                if now - last_progress_ts > FALLBACK_TIMEOUT:
                    stuck_reason = (f"genuinely zero progress for {FALLBACK_TIMEOUT / 60:.0f} min "
                                     f"({counts})")
                elif now - start > ABSOLUTE_MAX_WAIT:
                    stuck_reason = (f"still running after {ABSOLUTE_MAX_WAIT / 60:.0f} min despite "
                                     f"ongoing progress ({counts}) — hard cap reached")
                if stuck_reason:
                    logger.error(
                        "Batch %s %s — cancelling and falling back to sequential "
                        "analyze_stock() for the remaining tickers in this %d-ticker chunk",
                        batch_id, stuck_reason, len(chunk))
                    await self.research_engine.cancel_batch(batch_id)
                    stuck = True
                    break
            if stuck:
                # Whatever already succeeded before the cutoff is real, paid-for work —
                # fetch and process it before falling back, rather than discarding it and
                # redoing those tickers sequentially too. Cancellation isn't instantaneous
                # (the batch transitions through its own "canceling" state before reaching
                # "ended"), and results aren't retrievable until it's genuinely ended — so
                # wait for that first, bounded to 60s, rather than fetching immediately and
                # getting nothing back.
                cancel_wait_start = time.monotonic()
                while time.monotonic() - cancel_wait_start < 60:
                    await asyncio.sleep(5)
                    try:
                        cstatus = await self.research_engine.poll_batch_status(batch_id)
                    except Exception:
                        continue
                    if cstatus.processing_status == "ended":
                        break
                try:
                    reports = await self.research_engine.fetch_batch_results(batch_id, inputs_by_ticker)
                except Exception as e:
                    logger.warning("Fetching partial results for cancelled batch %s failed: %s", batch_id, e)
                    reports = {}
                # fetch_batch_results returns a fallback (is_fallback=True) entry for EVERY
                # ticker in the batch, including the ones that were canceled/errored, not
                # just the truly successful ones — so only a genuinely non-fallback result
                # counts as "done"; a canceled ticker still needs a real sequential retry,
                # not to be silently treated as already handled.
                done_tickers = set()
                for ticker, report in reports.items():
                    if getattr(report, "is_fallback", True):
                        continue
                    done_tickers.add(ticker)
                    try:
                        await on_result(ticker, report)
                    except Exception as e:
                        logger.error("Batch on_result failed for %s: %s", ticker, e)
                remaining = [t for t in chunk if t not in done_tickers]
                if remaining:
                    await _sequential_fallback(remaining)
                return None
            elapsed = time.monotonic() - start
            reports = await self.research_engine.fetch_batch_results(batch_id, inputs_by_ticker)
            for ticker, report in reports.items():
                try:
                    await on_result(ticker, report)
                except Exception as e:
                    logger.error("Batch on_result failed for %s: %s", ticker, e)
            return elapsed

        async def _try_submit_next() -> bool:
            if self.paused or self.stopped or should_stop():
                return False
            chunk = await _next_chunk()
            if not chunk:
                return False
            t = asyncio.create_task(_run_one_batch(chunk))
            in_flight[t] = time.monotonic()
            return True

        if not await _try_submit_next():
            return

        while in_flight:
            done, _ = await asyncio.wait(
                in_flight.keys(), timeout=15, return_when=asyncio.FIRST_COMPLETED)

            for t in done:
                del in_flight[t]
                try:
                    elapsed = t.result()
                except Exception as e:
                    logger.error("Batch chunk failed: %s", e)
                    elapsed = None
                if elapsed is not None and (fastest_seen is None or elapsed < fastest_seen):
                    fastest_seen = elapsed

            threshold = max(MIN_ADAPTIVE_WAIT, (fastest_seen or MIN_ADAPTIVE_WAIT) * 2)
            oldest_start = min(in_flight.values()) if in_flight else None
            if len(in_flight) < MAX_CONCURRENT and (
                oldest_start is None or time.monotonic() - oldest_start > threshold
            ):
                await _try_submit_next()

    def _passes_on_deck_rr_gate(self, report) -> tuple[bool, float, float]:
        """Same fair-value-based R/R formula used at buy-time (_attempt_near_miss_promotion
        and _evaluate_report). Requires a valid (>0) fair_value_estimate; candidates without
        one are rejected outright rather than silently falling back to a misleading
        percentage-based target. Gate itself is conviction-scaled (2026-07-18, see
        _required_rr) rather than one flat number for every stock — returns the actual
        required threshold too (not just pass/fail) so callers can log the real per-stock
        number instead of the flat config base value.

        Extracted (2026-07-23) from two near-identical local closures in _run_pre_open_batch
        and _run_on_deck_persist_check into one shared method — the exact kind of drift
        _persist_report's own docstring already flagged as a real risk (a third near-copy
        going unnoticed), now needed by a third real caller (_backfill_on_deck_from_on_shore)."""
        min_conviction = self.config["research"]["min_conviction_score"]
        base_rr = self.config["research"]["min_risk_reward_ratio"]
        rr_step = self.config["research"].get("on_deck_rr_conviction_step", 0.1)
        rr_floor = self.config["research"].get("on_deck_rr_floor", 1.5)
        if not report.fair_value_estimate or report.fair_value_estimate <= 0:
            return False, 0.0, base_rr
        risk = report.entry_price - report.stop_loss
        if risk > 0:
            rr = compute_bounded_rr(
                risk, report.fair_value_estimate - report.entry_price,
                getattr(report, "atr_pct", 0.0),
                self.config["research"].get("stop_atr_min_mult", 1.0),
                self.config["research"].get("reward_atr_max_mult", 6.0),
                report.entry_price,
            )
        else:
            rr = 0
        required = _required_rr(report.conviction_score, min_conviction, base_rr, rr_step, rr_floor)
        return rr >= required, rr, required

    def _build_on_deck_entry(self, report, rr_val: float) -> dict:
        """A BUY-signal, conviction-qualified stock — added regardless of whether it already
        clears R/R; the dashboard sorts by R/R so already-attractive stocks sit at the top.
        price_history is set to [] here as a placeholder — every caller awaits
        self._fetch_price_history(ticker, ...) and overwrites it right after, so every new
        candidate gets a real ~30-day chart immediately instead of an empty one. required_rr
        is also a placeholder (base_rr) — callers overwrite with the real conviction-scaled
        value from _passes_on_deck_rr_gate. Extracted (2026-07-23) alongside
        _passes_on_deck_rr_gate — see that method's docstring for why."""
        base_rr = self.config["research"]["min_risk_reward_ratio"]
        return {
            "ticker": report.ticker,
            "company_name": report.company_name,
            "sector": getattr(report, "sector", ""),
            "business_summary": getattr(report, "business_summary", ""),
            "thesis": report.thesis,
            "signal": report.signal.value,
            "conviction_score": report.conviction_score,
            "fair_value_estimate": report.fair_value_estimate,
            "margin_of_safety_pct": report.margin_of_safety_pct,
            "atr_pct": getattr(report, "atr_pct", 0.0),
            "last_price": report.entry_price,
            "rr": rr_val,
            "required_rr": base_rr,  # placeholder — caller overwrites with the real value
            "stop_loss_pct": _derive_stop_pct(
                report.entry_price, report.stop_loss,
                self.config["take_profit"]["stop_loss_pct"]),
            "direction": None,
            "streak": 0,
            "ai_entry_price": None,
            "ai_entry_low_ref": None,
            "ai_entry_reasoning": "",
            "ai_entry_seen_below": False,
            "ai_entry_pending": False,
            "price_history": [],
            "added_at": self._now_et().isoformat(),
        }

    def _on_deck_ranking_key_for(self, nm: dict) -> tuple[bool, float]:
        """Wraps _on_deck_ranking_key with this candidate's own conviction and the
        live min_conviction_score setting (2026-07-31, XRAY-adjacent fix) -- see that
        function's docstring for why every fill/trim/swap decision must rank a
        buy-eligible candidate ahead of a watch-only one regardless of composite
        score."""
        min_conviction = self.config["research"]["min_conviction_score"]
        return _on_deck_ranking_key(
            nm.get("conviction_score", 0) or 0,
            nm.get("margin_of_safety_pct", 0) or 0,
            nm.get("rr", 0) or 0,
            nm.get("required_rr") or 0.0,
            min_conviction,
        )

    async def _on_deck_ai_gate_above_gate(
        self, *, ticker: str, company_name: str, thesis: str, price: float,
        fair_value_estimate: float, stop_loss: float, rr: float, required_rr: float,
        conviction_score: float, fail_default: bool,
    ) -> tuple[bool, str]:
        """Shared AI judgment for a candidate whose R/R sits above its own real gate
        (2026-08-05, owner design). Used for RETENTION -- both at the twice-daily
        persist-check, and (as of 2026-08-18) continuously every 60s tick inside
        near_miss_monitor_loop, cooldown-gated via on_deck_above_gate_recheck_cooldown_minutes
        so the same still-above-gate candidate can't re-fire this real Claude call every
        single tick -- for one admission path -- `_backfill_on_deck_from_on_shore` -- the
        only one where a candidate genuinely has a track record of being watched rise past
        its own gate while listed before getting bumped for an unrelated reason, and, as of
        2026-08-13, for the actual PROMOTION/BUY TRIGGER itself
        (`_attempt_near_miss_promotion`) -- see that call site's own comment for the OXY
        incident that prompted extending this here: the identical ambiguity this function
        already judged for admission/retention was, until this date, never asked at the one
        moment that actually spends real money. Deliberately NOT used at the other 3
        admission sites (a fresh universe-scan result, the startup cache restore,
        the on-demand Settings-triggered refill): a candidate found above its own
        gate there has zero track record, and owner explicitly wants those excluded
        mechanically, no AI call, no exception -- "ai is for a stock that has risen
        up past the gate," not one that simply happened to already be above it the
        first time it was ever looked at.

        R/R above the gate is ambiguous on its own -- it can mean genuine
        undervaluation, or it can simply mean price kept falling toward the stop
        (or, per the OXY incident, a fresh re-analysis simply plants a tight stop
        right under a recent low), which mechanically inflates the ratio without
        the setup improving. Owner explicitly rejected a hardcoded numeric ceiling
        for "how far above is too far" ("i dont know when it would not be a good
        buy.. maybe something for ai to choose"), so this asks Claude directly,
        with real reasoning, rather than gating on a margin.

        fail_default controls what happens on any call failure (no API key,
        malformed response, API error) -- the caller passes True for retention (fail
        toward keeping the status quo of being listed) and False for both admission
        call sites and the buy trigger (fail toward keeping the status quo of NOT
        being listed / NOT buying), so a failure never actively changes anything or
        spends money either direction -- same AI Data Integrity principle as every
        other real trading figure in this codebase."""
        retention = await self.research_engine.recommend_on_deck_retention(
            ticker=ticker, company_name=company_name, thesis=thesis, price=price,
            fair_value_estimate=fair_value_estimate, stop_loss=stop_loss, rr=rr,
            required_rr=required_rr, conviction_score=conviction_score,
        )
        if retention is None:
            return fail_default, ""
        return retention

    def _mark_universe_reject(self, ticker: str) -> None:
        """Tags ticker's research_reports entry (if one exists) as a same-moment universe-scan
        reject (2026-07-19) so it appears on On Shore immediately once removed from On Deck,
        instead of only reappearing there whenever tomorrow's Phase 2 universe scan happens to
        re-touch it -- which might never happen again if it fails quick_screen tomorrow, in
        which case it would otherwise just silently vanish with no trace anywhere in the UI.
        Called from every AUTOMATIC On Deck removal path (conviction-drop in the persist-check
        and in "Scan Now", over-cap trim) -- deliberately NOT called for a successful buy (the
        ticker is now held, correctly excluded from both lists) or for the user's own manual
        removal via the On Deck card's X button (that's a deliberate "get rid of this, I don't
        want to see it" judgment call with its own block mechanism -- reappearing on On Shore
        immediately would defeat the point; see the on_deck_blocked filter in
        /api/today-scan-rejects instead, which keeps a manually-removed ticker off both lists
        for as long as its block lasts).

        Stamps `surfaced_at`, NOT `generated_at` (fixed 2026-09-01, full-codebase
        review). This used to overwrite generated_at with "now" on a report it had not
        re-analyzed at all, which lied to the one other reader of that field:
        `_not_yet_analyzed_today` treats a today-stamped report as already covered, so
        both mid-day universe scans skipped the ticker for the rest of the day. That
        fires exactly when re-analysis matters most -- on a morning the pre-open
        persist-check couldn't re-vet (its "AI unavailable -- keeping unchanged" branch
        leaves yesterday's report in place), an automatic R/R-floor eviction would
        silently bench the ticker for the session while On Shore displayed day-old
        conviction/fair-value under a timestamp claiming it was minutes old. The two
        questions are genuinely different -- "when was this analysis generated" vs "when
        did this land back on On Shore" -- so they now have their own fields."""
        r = self.research_reports.get(ticker)
        if r is None:
            return
        r["source"] = "universe_scan"
        r["surfaced_at"] = self._now_et().isoformat()
        asyncio.create_task(asyncio.to_thread(_save_report_cache, self.research_reports))

    def _evict_on_deck_automatic(self, ticker: str, log_msg: str) -> None:
        """Shared pop + mark-universe-reject + log + broadcast sequence for an
        AUTOMATIC On Deck eviction (extracted 2026-08-24, GitHub #91) --
        near_miss_monitor_loop's to_evict_rr_floor and to_evict_above_gate
        processing both independently repeated this exact sequence, differing
        only in their log message.

        Deliberately does NOT route through remove_on_deck_candidate (the
        issue's own secondary suggestion) -- that method is this codebase's
        MANUAL-removal mechanism: it sets a re-add block via on_deck_blocked,
        broadcasts a different "on_deck_removed" message, and deliberately
        skips _mark_universe_reject per its own docstring ("the user's own
        manual removal ... has its own block mechanism -- reappearing on On
        Shore immediately would defeat the point"). An automatic R/R-floor or
        above-gate eviction is the opposite case: it should reappear on On
        Shore immediately (via _mark_universe_reject, called here) and must
        never block a future re-add, same as every other automatic removal
        path (conviction-drop, over-cap trim). Routing these through
        remove_on_deck_candidate would have silently added an unwanted re-add
        block and suppressed the immediate On-Shore reappearance -- confirmed
        by reading that method's own body before implementing this fix.

        Caller owns the conditional cache-save -- each of the 2 real call
        sites saves once per BATCH of evictions (only `if <list>:`), not once
        per ticker, so that stays outside this per-ticker helper."""
        self.near_miss_candidates.pop(ticker, None)
        self._mark_universe_reject(ticker)
        entry = self.add_ai_log(ticker, "ON_DECK", log_msg, "warning")
        asyncio.create_task(self.broadcast({"type": "ai_log", "entry": entry}))

    async def _enforce_on_deck_cap(self, phase_tag: str = "PRE-OPEN") -> int:
        """Trims near_miss_candidates down to research.on_deck_max_size (2026-07-19), keeping
        only the top-scoring candidates when over the cap. Deliberately does NOT limit how
        many stocks get scanned/analyzed -- quick_screen and analyze_stock still run against
        the full universe regardless (see _run_pre_open_batch) -- this only decides which
        already-analyzed candidates stay tracked afterward. Same "full-scan-then-rank"
        pattern used once before in this codebase (2026-07-15, before the Watchlist-removal
        redesign), reintroduced now because candidates persist across days and only ever
        leave via a buy or a genuine conviction collapse, so without a cap the list only
        ever grows. Returns the number of candidates dropped, for the caller's log line."""
        max_size = self.config["research"].get("on_deck_max_size", 0)
        if not max_size or len(self.near_miss_candidates) <= max_size:
            return 0
        # Tiered ranking (2026-07-31, XRAY-adjacent fix) -- a buy-eligible candidate
        # must always survive a trim before a watch-only one, regardless of composite
        # score. See _on_deck_ranking_key's docstring.
        ranked = sorted(self.near_miss_candidates.items(),
                         key=lambda kv: self._on_deck_ranking_key_for(kv[1]), reverse=True)
        keep_tickers = {t for t, _ in ranked[:max_size]}
        dropped = [t for t in list(self.near_miss_candidates) if t not in keep_tickers]
        # Pop each dropped ticker individually, never wholesale-reassign the dict
        # (fixed 2026-08-31, full-codebase review) -- the old flow snapshotted
        # `keep = dict(ranked[:max_size])`, awaited one broadcast PER dropped ticker,
        # and only afterwards did `self.near_miss_candidates = keep`: any concurrent
        # mutation during those awaits was silently reverted (a promotion attempt's
        # pop resurrected a just-bought/just-failed candidate -- defeating its
        # finally-block's own "still on the list?" restore guard and the
        # promotion_failed_low dedup write -- and a concurrent backfill add was
        # deleted outright). pop(..., None) also tolerates a ticker a concurrent
        # path already removed mid-loop. A candidate added concurrently mid-trim
        # survives untouched; if that leaves the list one over the cap, the next
        # enforce pass trims it -- a strictly smaller cost than losing real state.
        dropped_count = 0
        for ticker in dropped:
            if self.near_miss_candidates.pop(ticker, None) is None:
                continue  # a concurrent path (promotion/eviction) already removed it
            dropped_count += 1
            entry = self.add_ai_log(ticker, phase_tag,
                f"Dropped from On Deck — over the {max_size}-stock cap, ranked below the cutoff",
                "warning")
            await self.broadcast({"type": "ai_log", "entry": entry})
            self._mark_universe_reject(ticker)
        return dropped_count

    async def _backfill_on_deck_from_on_shore(self) -> None:
        """Actively maintains On Deck at its configured setpoint (research.on_deck_max_size)
        throughout the day (2026-07-23) — previously a slot that opened up (a buy, or a
        candidate failing a persist-check) just stayed open until the next day's pre-open
        batch, even though On Shore already holds real, analyzed candidates that only missed
        out on ranking, not on the underlying gate. Called every near_miss_monitor_loop tick
        (60s); the overwhelming majority of ticks exit immediately with zero cost. Gated on
        research.on_deck_backfill_enabled (default true) so this real, recurring Claude
        spend can be switched off independently of adjusting the size itself.

        Two modes, both real Claude spend beyond pre-open/midday: (1) an open slot gets
        filled with the best-ranked eligible On Shore candidate; (2) once full, the
        BEST eligible On Shore candidate is compared against the WEAKEST current On Deck
        member (2026-07-23, user request: "the best candidates should be in On Deck... if
        it needs to switch out it should") — if it beats the incumbent by at least
        research.on_deck_swap_margin on the same composite score used for cap-trimming, it
        swaps in. That margin exists specifically to prevent thrashing: R/R shifts
        continuously with live price, so without a real margin, ordinary noise could flip
        candidates in and out (and burn a Claude call) on every single tick. Either way,
        never reuses several-hours-old On Shore data directly to actually join On Deck — one
        fresh analyze_stock() re-check first, since a thesis can go stale over a few hours
        (confirmed same-day: MRP and DV both failed a promotion attempt on fresh data after
        looking fine that morning)."""
        if not self.config["research"].get("on_deck_backfill_enabled", True):
            return
        max_size = self.config["research"].get("on_deck_max_size", 0)
        if not max_size:
            return
        if self._no_buying_capacity() or self._market_pause_active():
            # 2026-08-27, owner request -- this whole function exists purely to keep
            # On Deck full/best-ranked for buying; with zero cash above the reserve
            # floor there's structurally no chance of acting on anything it would
            # find, so skip the real Claude re-check(s) entirely (both the open-slot
            # fill and the weakest-member swap) rather than paying for them.
            return

        min_conviction = self.config["research"]["min_conviction_score"]
        conviction_band = self.config["research"].get("on_deck_conviction_band", 0.0)
        population_floor = _on_deck_population_floor(min_conviction, conviction_band)
        today_str = self._now_et().strftime("%Y-%m-%d")
        held = set(self.portfolio.positions.keys())
        default_stop_pct = self.config["take_profit"]["stop_loss_pct"]

        def _shore_score(d: dict) -> tuple[bool, float]:
            """Tiered ranking key (2026-07-31, XRAY-adjacent fix) -- see
            _on_deck_ranking_key's docstring: a buy-eligible candidate must always
            outrank a watch-only one here too, regardless of composite score, or a
            watch-only challenger with a great R/R could bump a genuinely buy-eligible
            On Deck member in the swap check below."""
            entry_price = d.get("entry_price", 0.0)
            stop_loss = d.get("stop_loss", 0.0)
            fair_value = d.get("fair_value_estimate", 0.0)
            conviction = d.get("conviction", 0)
            if entry_price <= 0 or stop_loss <= 0 or fair_value <= 0 or entry_price <= stop_loss:
                return (False, float("-inf"))
            rr = compute_bounded_rr(
                entry_price - stop_loss, fair_value - entry_price, d.get("atr_pct", 0.0),
                self.config["research"].get("stop_atr_min_mult", 1.0),
                self.config["research"].get("reward_atr_max_mult", 6.0),
                entry_price,
            )
            required_rr = _required_rr(
                conviction, min_conviction,
                self.config["research"]["min_risk_reward_ratio"],
                self.config["research"].get("on_deck_rr_conviction_step", 0.1),
                self.config["research"].get("on_deck_rr_floor", 1.5))
            margin = d.get("margin_of_safety_pct", 0.0) or 0.0
            return _on_deck_ranking_key(conviction, margin, rr, required_rr, min_conviction)

        _now_backfill = self._now_et()
        candidates = [
            (ticker, d) for ticker, d in self.research_reports.items()
            if (ticker not in held and ticker not in self.near_miss_candidates
                and not self._is_on_deck_blocked(ticker)
                and not self._wash_sale_blocked(ticker)
                and d.get("source") == "universe_scan"
                and _on_shore_dated_today(d, today_str)
                and d.get("signal") in ("BUY", "STRONG BUY")
                and d.get("conviction", 0) >= population_floor
                and not d.get("is_fallback", False)
                and not _on_deck_cooldown_active(
                    self._on_deck_backfill_reject_cooldown, ticker, _now_backfill)
                and not _on_deck_cooldown_active(
                    self._on_deck_backfill_above_gate_cooldown, ticker, _now_backfill)
                # Also checks the continuous above-gate loop's own cooldown (fixed
                # 2026-08-18, cost audit) -- see near_miss_monitor_loop's matching
                # comment. Without this, a candidate that loop just evicted for being
                # above gate (and asked Claude about) could be immediately reconsidered
                # here as a fresh backfill candidate, re-asking the identical question
                # this dict has no record of.
                and not _on_deck_cooldown_active(
                    self._on_deck_above_gate_cooldown, ticker, _now_backfill))
        ]
        if not candidates:
            return
        candidates.sort(key=lambda kv: _shore_score(kv[1]), reverse=True)

        async def _try_add_inner(ticker: str, d: dict, log_prefix: str) -> bool:
            """One fresh Claude re-check; adds to near_miss_candidates and returns True only
            if it still clears every gate on live data — never trusts the stale On Shore
            snapshot that picked it as a candidate in the first place.

            Gated behind a FREE (live-quote, no-Claude) R/R pre-check before ever spending
            the real analyze_stock() call below (2026-08-26, cost-reduction redesign) — see
            _on_shore_backfill_worth_ai_check's own docstring and
            _on_deck_backfill_declined_at_rr's __init__ comment for the full incident and
            design this replaces."""
            try:
                quote = await self.market_data.get_quote(ticker)
                live_price = quote.price
            except Exception:
                live_price = 0.0
            free_rr = _on_shore_live_rr(
                d.get("entry_price", 0.0) or 0.0, d.get("stop_loss", 0.0) or 0.0,
                d.get("fair_value_estimate", 0.0) or 0.0, live_price, default_stop_pct,
                atr_pct=d.get("atr_pct", 0.0) or 0.0,
                stop_atr_min_mult=self.config["research"].get("stop_atr_min_mult", 1.0),
                reward_atr_max_mult=self.config["research"].get("reward_atr_max_mult", 6.0))
            free_required_rr = _required_rr(
                d.get("conviction", 0) or 0, min_conviction,
                self.config["research"]["min_risk_reward_ratio"],
                self.config["research"].get("on_deck_rr_conviction_step", 0.1),
                self.config["research"].get("on_deck_rr_floor", 1.5))
            floor_margin = self.config["research"].get("on_deck_rr_floor_margin")
            last_declined = self._on_deck_backfill_declined_at_rr.get(ticker)
            refresh_pct = self.config["research"].get("on_deck_backfill_rr_refresh_pct", 2.0)
            if not _on_shore_backfill_worth_ai_check(
                    free_rr, free_required_rr, floor_margin, last_declined, refresh_pct):
                logger.debug(
                    "%s: On Shore backfill skipped — free R/R %.2f doesn't clear its own "
                    "gate (%.2f) or hasn't set a new high past the last AI decline (%s); "
                    "no Claude call spent", ticker, free_rr, free_required_rr, last_declined)
                return False

            try:
                trade_history_summary = await self.portfolio.get_trade_history_summary(ticker)
                analysis_history_summary = await self.portfolio.get_analysis_history_summary(ticker)
                report = await self.research_engine.analyze_stock(
                    ticker, trade_history_summary, self.on_deck_notes.get(ticker, ""),
                    analysis_history_summary=analysis_history_summary)
            except Exception as e:
                logger.debug("%s: On Deck backfill re-analysis failed: %s", ticker, e)
                return False

            # Persist only a REAL report, and only after the fallback check below
            # (fixed 2026-09-01, full-codebase review). This was the one persist site
            # in the file ordered the other way round -- its sibling
            # _process_universe_scan_result checks is_fallback first and persists
            # after, deliberately. Persisting first meant a transient Claude failure
            # during this 60s backfill overwrote the ticker's real morning analysis
            # with a rule-based fallback stamped source="universe_scan" and today's
            # generated_at, so _not_yet_analyzed_today then marked it "already
            # analyzed" and BOTH midday universe scans skipped it for the rest of the
            # day -- a qualified candidate silently benched by a one-minute outage,
            # left showing conviction 0 / HOLD on On Shore. It was also the only
            # writer of the cached-fallback state that the startup rehydrate could
            # later launder into a "real" conviction-0 report (see the is_fallback
            # restore in startup()).
            if getattr(report, "is_fallback", True):
                entry = self.add_ai_log(ticker, "ON_DECK",
                    "On Shore backfill re-analysis came back as fallback data (AI "
                    "unavailable) — today's real report left untouched", "warning")
                await self.broadcast({"type": "ai_log", "entry": entry})
                self._on_deck_backfill_declined_at_rr[ticker] = free_rr
                return False

            # Real AI report -- only now is it safe to record as today's analysis,
            # matching _process_universe_scan_result's ordering. A non-BUY report is
            # still persisted (that is exactly what populates On Shore and what
            # _not_yet_analyzed_today reads); only fallback data is withheld.
            self._persist_report(report, source="universe_scan")
            asyncio.create_task(asyncio.to_thread(_save_report_cache, self.research_reports))

            if (report.signal.value not in ("BUY", "STRONG BUY")
                    or report.conviction_score < population_floor
                    or report.entry_price <= 0 or report.stop_loss <= 0
                    or not report.fair_value_estimate or report.fair_value_estimate <= 0):
                entry = self.add_ai_log(ticker, "ON_DECK",
                    "On Shore backfill candidate no longer qualifies on fresh data — "
                    f"{report.signal.value} | Conviction {report.conviction_score}/10", "warning")
                await self.broadcast({"type": "ai_log", "entry": entry})
                self._on_deck_backfill_declined_at_rr[ticker] = free_rr
                return False

            rr_ok, rr_val, required_rr = self._passes_on_deck_rr_gate(report)
            floor_margin = self.config["research"].get("on_deck_rr_floor_margin")
            if _on_deck_rr_floor_not_met(rr_val, required_rr, floor_margin):
                entry = self.add_ai_log(ticker, "ON_DECK",
                    f"On Shore backfill candidate below min R/R floor — R/R {rr_val:.2f} "
                    f"< {required_rr + floor_margin:.2f} (its own gate {required_rr:.2f} + "
                    f"{floor_margin:.2f} margin)", "warning")
                await self.broadcast({"type": "ai_log", "entry": entry})
                self._on_deck_backfill_declined_at_rr[ticker] = free_rr
                return False
            if _on_deck_rr_above_gate(rr_val, required_rr):
                # Above its own gate -- ask the same shared AI judgment retention uses,
                # rather than a flat ceiling reject (2026-08-05, owner design). This is
                # exactly the re-admission path a candidate needs after getting
                # evicted for an unrelated reason (conviction, cap-trim) while above
                # gate -- it can always find its way back as long as Claude still
                # judges it a good buy. fail_default=False: a call failure keeps the
                # status quo of NOT re-adding it.
                still_good_buy, reasoning = await self._on_deck_ai_gate_above_gate(
                    ticker=ticker, company_name=report.company_name, thesis=report.thesis,
                    price=report.entry_price, fair_value_estimate=report.fair_value_estimate,
                    stop_loss=report.stop_loss, rr=rr_val, required_rr=required_rr,
                    conviction_score=report.conviction_score, fail_default=False,
                )
                if not still_good_buy:
                    # Longer, dedicated cooldown on top of the generic reject cooldown
                    # _try_add's wrapper already applies below (2026-08-18, SNDK
                    # incident) -- see _on_deck_backfill_above_gate_cooldown's own
                    # comment in __init__ for why this decline specifically needs a
                    # much longer gap before being real-Claude-re-asked again.
                    above_gate_cooldown_min = self.config["research"].get(
                        "on_deck_backfill_above_gate_decline_cooldown_minutes", 90)
                    self._on_deck_backfill_above_gate_cooldown[ticker] = (
                        self._now_et() + timedelta(minutes=above_gate_cooldown_min))
                    entry = self.add_ai_log(ticker, "ON_DECK",
                        f"On Shore backfill candidate above its own gate — AI judged it's "
                        f"no longer a good buy: {reasoning}", "warning")
                    await self.broadcast({"type": "ai_log", "entry": entry})
                    self._on_deck_backfill_declined_at_rr[ticker] = free_rr
                    return False

            entry_dict = self._build_on_deck_entry(report, rr_val)
            entry_dict["required_rr"] = required_rr
            entry_dict["price_history"] = await self._fetch_price_history(ticker, report.entry_price)
            # Re-check right before writing (2026-08-08, GitHub #50) -- a different
            # concurrent admission path (e.g. a mid-day rescan's _process_universe_scan_result)
            # could have independently added this same ticker while the two awaits above
            # were in flight; an unconditional overwrite here would silently discard
            # whichever one finished first. First-to-land wins instead.
            if ticker in self.near_miss_candidates:
                logger.debug(
                    "%s: On Deck backfill skipped its own write — already added by a "
                    "concurrent path while this re-check was in flight", ticker)
                return False
            self.near_miss_candidates[ticker] = entry_dict
            self._on_deck_backfill_declined_at_rr.pop(ticker, None)
            asyncio.create_task(self._maybe_auto_deep_dive(ticker, "ON_DECK", buy_eligible=rr_ok))

            status = "clears R/R now" if rr_ok else f"R/R {rr_val:.2f} < {required_rr:.2f} — watching"
            entry = self.add_ai_log(ticker, "ON_DECK",
                f"{log_prefix} — Conviction {report.conviction_score}/10 | R/R {rr_val:.2f} | "
                f"{status}", "success")
            await self.broadcast({"type": "ai_log", "entry": entry})
            return True

        async def _try_add(ticker: str, d: dict, log_prefix: str) -> bool:
            """Wraps _try_add_inner with a reject cooldown (2026-08-03, owner request) --
            see _on_deck_backfill_reject_cooldown's own comment in __init__ for why. A
            failure here means this ticker was the top-ranked On Shore candidate but didn't
            hold up on the free pre-check or fresh Claude data; without this, it's simply
            the top-ranked candidate again next tick and gets re-tried immediately every
            60s until it either stabilizes or something else outranks it -- cheap now that
            most failures never spend a real Claude call at all (see _try_add_inner's own
            free-R/R gate), but this cooldown still throttles the live-quote re-fetch
            itself and remains the sole throttle on a real above-gate-unrelated AI decline
            outside the two dedicated above-gate cooldowns."""
            ok = await _try_add_inner(ticker, d, log_prefix)
            if not ok:
                cooldown_min = self.config["research"].get(
                    "on_deck_backfill_retry_cooldown_minutes", 5)
                self._on_deck_backfill_reject_cooldown[ticker] = (
                    self._now_et() + timedelta(minutes=cooldown_min))
            return ok

        open_slots = max_size - len(self.near_miss_candidates)
        if open_slots > 0:
            # Capped per tick (2026-08-27, owner request) -- open_slots can be much
            # larger than a handful (a bad sell-off day, or a persist-check purge
            # can open many slots at once), and without a cap this loop would
            # attempt a real AI re-check on ALL of them in the SAME 60s tick. The
            # On Shore list is already free-sorted by the same composite score used
            # everywhere else, so the top-ranked candidates are exactly the ones
            # worth spending on first -- capping to a small N spreads a big
            # backfill need across a few ticks instead of bursting, at zero cost to
            # quality (each attempt is still the current best-ranked candidate;
            # anything past the cap just gets picked up on the next tick, re-sorted
            # fresh). Each attempt is still gated by _try_add_inner's own free
            # live-quote R/R pre-check before it ever spends a real Claude call, so
            # this cap is a ceiling on ATTEMPTS, not a claim that all of them spend.
            max_per_tick = self.config["research"].get("on_deck_backfill_max_per_tick", 5)
            for ticker, d in candidates[:min(open_slots, max_per_tick)]:
                await _try_add(ticker, d, "Backfilled to On Deck from On Shore (slot opened up)")
            asyncio.create_task(asyncio.to_thread(_save_on_deck_cache, dict(self.near_miss_candidates)))
            return

        # Full — consider swapping the weakest current member for a stronger challenger.
        if not self.near_miss_candidates:
            return
        swap_margin = self.config["research"].get("on_deck_swap_margin", 2.0)
        weakest_ticker, weakest_nm = min(
            self.near_miss_candidates.items(), key=lambda kv: self._on_deck_ranking_key_for(kv[1]))
        # Tiered threshold (2026-07-31, XRAY-adjacent fix): only the numeric half of
        # the weakest member's key gets the margin added -- the tier (first element)
        # stays intact, so tuple comparison still refuses a watch-only challenger
        # against a buy-eligible weakest member no matter how large swap_margin is.
        # See _on_deck_ranking_key's docstring.
        weakest_tier, weakest_score = self._on_deck_ranking_key_for(weakest_nm)
        challenger_ticker, challenger_d = candidates[0]
        if _shore_score(challenger_d) < (weakest_tier, weakest_score + swap_margin):
            return

        added = await _try_add(
            challenger_ticker, challenger_d,
            f"Swapped into On Deck from On Shore, replacing {weakest_ticker} (weaker-ranked)")
        if not added:
            return
        self.near_miss_candidates.pop(weakest_ticker, None)
        self._mark_universe_reject(weakest_ticker)
        entry = self.add_ai_log(weakest_ticker, "ON_DECK",
            f"Dropped from On Deck — replaced by stronger On Shore candidate {challenger_ticker}",
            "warning")
        await self.broadcast({"type": "ai_log", "entry": entry})
        asyncio.create_task(asyncio.to_thread(_save_on_deck_cache, dict(self.near_miss_candidates)))

    async def _maybe_auto_deep_dive(self, ticker: str, phase_tag: str, buy_eligible: bool = True) -> None:
        """Fires one real Deep Dive automatically the moment a stock ENTERS On Deck
        (2026-07-19) — once per entry event, not a recurring refresh, since On Deck is
        deliberately capped small (10-25 stocks via on_deck_max_size) so the added
        per-candidate cost stays bounded. Called from all three places a ticker is
        newly added to near_miss_candidates: the universe-scan admission path,
        _refill_on_deck_from_shore's restores, and _backfill_on_deck_from_on_shore's
        successful adds. Deliberately NOT called from the persist-check's "kept, still
        on the list" branch — that would re-run this on every existing candidate twice
        a day, which is a different, much larger cost the user didn't ask for.

        Purely a DISPLAY-layer enrichment — populates state.deep_dive_reports[ticker] so
        clicking into the stock shows the full Deep Dive modal (richer thesis, valuation
        reasoning, competitive moat, growth outlook, catalysts, bull/base/bear scenarios)
        instead of the thinner quick-scan research modal, via clickStock's existing
        deepDiveReports-first lookup — no frontend change needed. Deliberately does NOT feed
        the deep dive's own fair_value_estimate/margin_of_safety_pct back into the R/R
        buy-gate math anywhere; that stays driven by the quick-scan tier's fair_value alone
        (refreshed twice daily by the persist-check/midday re-analysis), per the explicit
        design discussion — introducing a second, separately-timed fair-value source into the
        same buy decision would let the two drift out of sync with each other for no benefit.

        deep_dive_analysis() reuses the SAME fundamental/insider/news/competitive data the
        quick-scan already gathered (no new market-data fetch) — it only makes one additional,
        pricier Claude call asking a much bigger question about that same snapshot. Requires
        research_engine.reports[ticker] to already hold a report, which it always does by the
        time this fires: analyze_stock() sets it for a fresh Phase 2 addition, and it's
        rebuilt from data/reports_cache.json at every startup for anything already in
        research_reports — which every refill-eligible On Shore ticker necessarily has.

        Gated on research.on_deck_auto_deep_dive (default True, added 2026-07-19 right after
        this feature shipped, at the user's request for an easy off-switch) — checked here
        rather than at each call site so any future call site inherits the same gate for
        free. Disabling this has no effect on the manual "Deep Dive" button, which always
        works regardless.

        Three more cost-reduction gates, all added 2026-08-26 (same "do not call an ai
        when you can get the info or calculate from the info" cost review as the On Shore
        backfill free-gate fix earlier the same day):
        - `buy_eligible` (passed by the caller, which already computed rr_ok/rr_val vs
          required_rr for its own log message) skips this call entirely for a watch-only
          addition -- On Deck churn adds many candidates that never clear the real buy
          gate at all, and this is display polish, not decision-critical, so it's spent
          only on candidates actually close to being bought. Confirmed live 2026-08-26
          this was a real driver: 10 auto deep-dives fired in the first ~2.5 hours of a
          single trading day.
        - research.on_deck_auto_deep_dive_daily_cap (default 20, 0 disables the cap)
          bounds the worst case regardless of churn rate -- a hard ceiling, not a
          replacement for the eligibility gate above.
        - research.on_deck_auto_deep_dive_brief (default False, preserves existing
          behavior) routes through deep_dive_analysis(brief=True) -- see that function's
          own docstring for what's dropped. Owner's explicit request: keep full detail
          available (manual Deep Dive always stays full), just make the AUTOMATIC
          pre-warm cheaper when enabled."""
        if not self.config["research"].get("on_deck_auto_deep_dive", True):
            return
        if not buy_eligible:
            return
        if self._no_buying_capacity() or self._market_pause_active():
            # 2026-08-27, owner request -- this is display polish for a candidate that
            # might get bought soon; with no cash above the reserve floor there's
            # nothing for it to prepare for, so skip the extra Claude spend.
            return
        today_str = self._now_et().strftime("%Y-%m-%d")
        if self._auto_deep_dive_count_date != today_str:
            self._auto_deep_dive_count_date = today_str
            self._auto_deep_dive_count_today = 0
        daily_cap = self.config["research"].get("on_deck_auto_deep_dive_daily_cap", 20)
        if daily_cap and self._auto_deep_dive_count_today >= daily_cap:
            logger.debug("%s: auto deep-dive skipped -- daily cap (%d) reached", ticker, daily_cap)
            return
        self._auto_deep_dive_count_today += 1
        try:
            brief = self.config["research"].get("on_deck_auto_deep_dive_brief", False)
            report = await self.research_engine.deep_dive_analysis(ticker, brief=brief)
        except Exception as e:
            logger.warning("Auto deep-dive failed for %s: %s", ticker, e)
            return
        if report is None or getattr(report, "is_fallback", False):
            return  # AI unavailable or errored -- leave whatever cached deep dive already exists
        self.deep_dive_reports[ticker] = _deep_dive_report_dict(report)
        asyncio.create_task(asyncio.to_thread(_save_dd_cache, self.deep_dive_reports))
        await self.broadcast(
            {"type": "deep_dive_report", "ticker": ticker, "report": self.deep_dive_reports[ticker]})
        entry = self.add_ai_log(ticker, phase_tag,
            f"Auto deep dive complete — fair value ${report.fair_value_estimate:.2f}, "
            f"margin {report.margin_of_safety_pct:.0f}%", "success")
        await self.broadcast({"type": "ai_log", "entry": entry})

    async def _refill_on_deck_from_shore(self, need: int, phase_tag: str = "SETTINGS") -> int:
        """Pulls the top-`need` highest-scored eligible On Shore candidates back onto On Deck
        (2026-07-19) — fires when a settings save raises on_deck_max_size above the current
        count. Raising the cap has no way to conjure new candidates out of thin air (that
        needs a real scan), but there's usually a ready supply sitting on On Shore already:
        the exact stocks that cleared quick_screen and got a real analysis today, just didn't
        make the cut at whatever the cap used to be. Reuses get_today_scan_rejects()'s own
        ranking (same composite score, same eligibility filters — source==universe_scan,
        today's date, not blocked, not held, not already on-deck) rather than duplicating
        that logic a second time; that endpoint does a live quote+history fetch for every
        eligible ticker just to rank them, so this carries the same cost as opening the On
        Shore tab once — acceptable here since it's a rare, user-initiated event, not a
        background loop.

        Safe to reuse today's frozen conviction/fair_value/thesis without firing a second
        fresh Claude call: being on On Deck only means "watched," not "about to be bought" —
        the real buy trigger (_attempt_near_miss_promotion) always re-analyzes fresh before
        ever executing an order, regardless of how the candidate got onto the list. Refetches
        full price_history for just the tickers actually restored (the On Shore list itself
        only carries a downsampled sparkline, to keep that endpoint's own payload small) so
        each one gets a real chart immediately, same as a brand-new candidate would. Returns
        the number actually restored (may be less than `need` if On Shore doesn't have that
        many eligible candidates)."""
        if need <= 0:
            return 0
        shore = await get_today_scan_rejects()
        # Population floor (2026-07-31, XRAY incident) -- get_today_scan_rejects()
        # itself applies no conviction floor at all (On Shore intentionally includes
        # every real analysis that didn't make On Deck, regardless of score), so this
        # call site must apply the same floor its sibling population paths
        # (_run_pre_open_batch, _backfill_on_deck_from_on_shore) already do. Missing
        # here previously -- confirmed live: XRAY (5.2 conviction) was pulled straight
        # onto On Deck with zero conviction check when a Settings save (that merely
        # included on_deck_max_size in its payload, unchanged) found an open slot.
        # Already sorted by score descending (get_today_scan_rejects' own docstring),
        # so filtering before slicing preserves that order.
        min_conviction = self.config["research"]["min_conviction_score"]
        conviction_band = self.config["research"].get("on_deck_conviction_band", 0.0)
        population_floor = _on_deck_population_floor(min_conviction, conviction_band)
        base_rr = self.config["research"]["min_risk_reward_ratio"]
        rr_step = self.config["research"].get("on_deck_rr_conviction_step", 0.1)
        rr_floor = self.config["research"].get("on_deck_rr_floor", 1.5)
        floor_margin = self.config["research"].get("on_deck_rr_floor_margin")
        ceiling_margin = self.config["research"].get("on_deck_rr_ceiling_margin", 0.15)

        def _required_rr_for(r: dict) -> float:
            return _required_rr(r.get("conviction_score", 0), min_conviction, base_rr, rr_step, rr_floor)

        # Signal and is_fallback filters (added 2026-09-01, full-codebase review) --
        # the same pair every sibling population path applies (_backfill_on_deck_from_
        # on_shore, _process_universe_scan_result, the startup restore). On Shore
        # deliberately holds every analyzed non-qualifier regardless of signal, so
        # without these a conviction-qualified HOLD (or a cached fallback) was pulled
        # straight onto On Deck by a settings save. Nothing downstream would ever
        # remove it: no eviction path checks signal, so it sat in a capped slot
        # indefinitely, outranked real BUY candidates in the tiered ranking, and burned
        # real Claude spend on auto deep dives, above-gate re-judgments, dip-entry
        # pricing and promotion attempts that could only ever fail the promotion's own
        # fresh signal gate. The is_fallback read is fail-closed (default True) exactly
        # as on the buy paths, and also consults the raw research_reports dict since
        # the On Shore payload carries no is_fallback field of its own.
        def _is_real_buy_candidate(t: str, r: dict) -> bool:
            if r.get("signal", "") not in ("BUY", "STRONG BUY"):
                return False
            raw_report = self.research_reports.get(t, {})
            if r.get("is_fallback", raw_report.get("is_fallback", True)):
                return False
            return True

        eligible = [(t, r) for t, r in shore.items()
                    if _is_real_buy_candidate(t, r)
                    and r.get("conviction_score", 0) >= population_floor
                    and not _on_deck_rr_floor_not_met(r.get("rr", 0.0), _required_rr_for(r), floor_margin)]
        default_stop_pct = self.config["take_profit"]["stop_loss_pct"]
        restored = 0
        for ticker, r in eligible:
            if restored >= need:
                break
            raw = self.research_reports.get(ticker, {})
            stop_loss = raw.get("stop_loss", 0.0)
            stop_pct = _derive_stop_pct(raw.get("entry_price", 0.0), stop_loss, default_stop_pct)
            required_rr = _required_rr_for(r)
            rr_val = r.get("rr", 0.0)
            if _on_deck_rr_ceiling_exceeded(rr_val, required_rr, ceiling_margin):
                # Above its own gate by more than the small tolerance margin -- mechanical
                # exclude, no AI call (2026-08-05, owner design; ceiling margin added
                # 2026-08-20). This rare, on-demand refill deliberately reuses today's
                # frozen cached data without a fresh Claude call (see this function's own
                # docstring) -- the AI-judgment exception is reserved for the continuous
                # On-Shore backfill path specifically, which is the one actually watching
                # a candidate's R/R move over time.
                continue
            entry = {
                "ticker": ticker,
                "company_name": r.get("company_name", ticker),
                "sector": r.get("sector", ""),
                "business_summary": r.get("business_summary", ""),
                "thesis": r.get("thesis", ""),
                "signal": r.get("signal", ""),
                "conviction_score": r.get("conviction_score", 0),
                "fair_value_estimate": r.get("fair_value_estimate", 0.0),
                "margin_of_safety_pct": r.get("margin_of_safety_pct", 0.0),
                # Falls back to the research_reports raw dict (fixed 2026-08-31,
                # full-codebase review) -- the shore payload only started carrying
                # atr_pct the same day; raw always has it for a real report, so a
                # restored candidate can never silently lose its volatility bound
                # to a payload-shape drift again.
                "atr_pct": r.get("atr_pct", raw.get("atr_pct", 0.0)),
                "last_price": r.get("last_price", 0.0),
                "rr": r.get("rr", 0.0),
                "required_rr": r.get("required_rr", 0.0),
                "stop_loss_pct": stop_pct,
                "direction": None,
                "streak": 0,
                "ai_entry_price": None,
                "ai_entry_low_ref": None,
                "ai_entry_reasoning": "",
                "ai_entry_seen_below": False,
                "ai_entry_pending": False,
                "price_history": [],
                "added_at": self._now_et().isoformat(),
            }
            entry["price_history"] = await self._fetch_price_history(ticker, entry["last_price"])
            # Re-check right before writing (added 2026-09-01, full-codebase review) --
            # the same first-to-land-wins guard _try_add_inner (GitHub #50) and
            # _process_universe_scan_result both carry, and the third population path
            # was the one missing it. get_today_scan_rejects' live quote+history gather
            # and the per-ticker _fetch_price_history above are seconds of awaits, and
            # the 60s backfill tick draws from this very same ranked On Shore pool: an
            # unconditional write could clobber a fresher entry that just cost a real
            # Claude call (discarding its armed AI-entry state for this one's zeroed,
            # hours-old cached data), or re-list a ticker bought or blocked in the gap.
            if ticker in self.near_miss_candidates:
                logger.debug(
                    "%s: On Shore refill skipped its own write — already added by a "
                    "concurrent path while this re-check was in flight", ticker)
                continue
            if ticker in self.portfolio.positions or self._is_on_deck_blocked(ticker):
                logger.debug(
                    "%s: On Shore refill skipped its own write — became held/blocked "
                    "while this restore was in flight", ticker)
                continue
            self.near_miss_candidates[ticker] = entry
            restored += 1
            log_entry = self.add_ai_log(ticker, phase_tag,
                f"Restored to On Deck from On Shore — Conviction {entry['conviction_score']}/10 "
                f"| R/R {entry['rr']:.2f}", "success")
            await self.broadcast({"type": "ai_log", "entry": log_entry})
            asyncio.create_task(
                self._maybe_auto_deep_dive(ticker, phase_tag, buy_eligible=rr_val >= required_rr))
        return restored

    def _persist_report(self, report, source: str = "") -> None:
        """Save a ResearchReport to the research_reports cache (dashboard-visible, disk-
        persisted via the caller's own asyncio.to_thread(_save_report_cache, ...) —
        deliberately NOT done here, since call sites differ on whether they want to save
        to disk immediately or batch it) and broadcast it live so the Reports tab and any
        open modal patch in place without a refresh.

        Consolidated (2026-07-20) from two near-identical local closures that used to live
        inside _run_on_deck_persist_check and _run_pre_open_batch — differing only in an
        optional `source` tag. That duplication is exactly the kind of drift that let a
        third, real gap go unnoticed: position_monitor_loop's hourly re-analysis of every
        HELD position recomputes a fresh report every hour but never called either
        closure, so research_reports stayed frozen at whatever was cached at original buy
        time — discovered via the portfolio health assessment feature flagging stale
        fair_value_estimate/margin_of_safety_pct data on several long-held positions.
        position_monitor_loop now calls this shared method too, closing that gap without
        adding a third duplicate."""
        report_data = {
            "ticker": report.ticker,
            "company_name": report.company_name,
            "signal": report.signal.value,
            "conviction": report.conviction_score,
            "risk_level": report.risk_level.value,
            "business_summary": getattr(report, "business_summary", ""),
            "thesis": report.thesis,
            "entry_price": round(report.entry_price, 2),
            "stop_loss": round(report.stop_loss, 2),
            "take_profit_targets": [round(t, 2) for t in report.take_profit_targets],
            "position_size_pct": report.position_size_pct,
            "time_horizon": report.time_horizon,
            "reasoning": report.reasoning,
            "fundamental_summary": report.fundamental_summary,
            "insider_summary": report.insider_summary,
            "news_summary": report.news_summary,
            "competitive_summary": report.competitive_summary,
            "risk_factors": report.risk_factors,
            "sector": getattr(report, "sector", ""),
            "fair_value_estimate": report.fair_value_estimate,
            "margin_of_safety_pct": report.margin_of_safety_pct,
            "atr_pct": getattr(report, "atr_pct", 0.0),
            "generated_at": report.generated_at.isoformat(),
            "source": source,
            # Fixed 2026-08-24, GitHub #81 -- without this key, every d.get("is_fallback",
            # False) read against this cached dict elsewhere (e.g.
            # _backfill_on_deck_from_on_shore's admission filter) always fell through to
            # the default False regardless of the real report, making that guard a
            # permanent no-op. Currently masked there by two other, unrelated filters in
            # the same admission check, but a real dead-guard gap otherwise.
            "is_fallback": getattr(report, "is_fallback", False),
        }
        self.research_reports[report.ticker] = report_data
        asyncio.create_task(self.broadcast({"type": "report", "report": report_data}))

        # Signals / Action Items feed (repopulated 2026-08-31, full-codebase
        # review) -- the ONLY population site for active_signals lived inside
        # analyze_stock_with_logging(), deleted as zero-caller dead code on
        # 2026-08-09 (GitHub #73), which silently orphaned the whole feature:
        # _save_active_signals was left with zero callers and the Signals tab
        # froze at whatever data/active_signals_cache.json last held. Restored
        # here at the single choke point every real analysis already flows
        # through, using the deleted code's own entry shape (updateSignals /
        # renderActionItems in dashboard.html read exactly these fields, and the
        # frontend's `case 'signal':` WS handler is still live). Actionable only:
        # BUY/STRONG BUY always; SELL/STRONG SELL and HOLD only for a held
        # position (a SELL on a stock this account doesn't own isn't an action
        # anyone can take). Upserted by ticker and capped, same bounded-in-memory
        # precedent as self.ai_log's own 500-entry cap.
        if not getattr(report, "is_fallback", False):
            _sig = report.signal.value
            _held = report.ticker in self.portfolio.positions
            if "BUY" in _sig or (_held and ("SELL" in _sig or _sig == "HOLD")):
                sig_entry = {
                    "ticker": report.ticker,
                    "signal": f"{_sig} (owned)" if (_held and _sig == "HOLD") else _sig,
                    "conviction": report.conviction_score,
                    "entry_price": round(report.entry_price, 2),
                    "stop_loss": round(report.stop_loss, 2),
                    "time": self._now_et().strftime("%H:%M:%S"),
                    "reasoning": report.reasoning[:150] if report.reasoning else "",
                }
                self.active_signals = [
                    s for s in self.active_signals if s.get("ticker") != report.ticker]
                self.active_signals.append(sig_entry)
                if len(self.active_signals) > 50:
                    self.active_signals = self.active_signals[-50:]
                asyncio.create_task(
                    self.broadcast({"type": "signal", "signals": self.active_signals}))
                asyncio.create_task(asyncio.to_thread(
                    _save_active_signals, list(self.active_signals)))

        # "Analysis History" feed-forward (2026-08-21) -- appends a permanent row
        # (never overwritten, unlike research_reports above) so the NEXT analysis of
        # this same ticker can see the whole arc, including any watch_condition this
        # call stated. Skipped for a fallback report (no real Claude data -- nothing
        # worth remembering) -- same AI Data Integrity principle as every other real
        # trading figure in this codebase. Fire-and-forget: this must never delay or
        # block the report-persistence flow it's recording.
        if not getattr(report, "is_fallback", False):
            # sma_relationship/trend_confirms_entry (2026-08-24, SMA
            # Trend-Confirmation Track design, ported from AIShortTrading) are only
            # ever set for a Track 2 report (source == "sma_track2", stamped by
            # _run_sma_trend_scan) -- every Track 1 report passes None for both.
            _is_track2 = source == "sma_track2"
            asyncio.create_task(self.portfolio.save_analysis_history(
                report.ticker, report.generated_at.isoformat(), report.conviction_score,
                report.signal.value, report.entry_price, report.fair_value_estimate,
                getattr(report, "watch_condition", ""),
                sma_relationship="golden_cross" if _is_track2 else None,
                trend_confirms_entry=(
                    getattr(report, "trend_confirms_entry", False) if _is_track2 else None
                ),
            ))

    async def _run_on_deck_persist_check(self, phase_tag: str = "PRE-OPEN") -> tuple[int, int]:
        """Re-analyze every current On Deck candidate with a fresh, real Claude call —
        extracted (2026-07-19) from _run_pre_open_batch so the exact same logic can also
        run at the repurposed midday scan slot (see _run_midday_reanalysis), not just once
        a day at pre-open. phase_tag tags the ai_log entries ("PRE-OPEN" vs "MIDDAY") so the
        two call sites are distinguishable in the activity feed. Returns (kept, removed)."""
        removal_conviction = self.config["research"].get("on_deck_removal_conviction", 3)

        async def _log(ticker: str, msg: str, level: str = "neutral"):
            entry = self.add_ai_log(ticker, phase_tag, msg, level)
            await self.broadcast({"type": "ai_log", "entry": entry})

        held_tickers = set(self.portfolio.positions.keys())
        to_persist_check = [t for t in list(self.near_miss_candidates.keys())
                             if t not in held_tickers and not self._wash_sale_blocked(t)]
        for t in list(self.near_miss_candidates.keys()):
            if t in held_tickers:
                self.near_miss_candidates.pop(t, None)
            elif self._wash_sale_blocked(t):
                # Sweep eviction (2026-07-28, user request) -- catches a ticker whose
                # wash-sale cooldown started (or was already active) since it was last
                # added, independent of the promotion-time eviction in
                # _attempt_near_miss_promotion. Skipping it from to_persist_check above also
                # saves the real Claude call this pass would otherwise spend re-analyzing a
                # candidate that can't legally be bought right now.
                self.near_miss_candidates.pop(t, None)
                entry = self.add_ai_log(t, phase_tag,
                    "Removed from On Deck — wash-sale cooldown active, can't be bought", "warning")
                asyncio.create_task(self.broadcast({"type": "ai_log", "entry": entry}))

        kept = 0
        removed = 0
        already_gone = 0

        async def _persist_on_result(ticker: str, report) -> None:
            nonlocal kept, removed, already_gone
            nm = self.near_miss_candidates.get(ticker)
            if nm is None:
                # Removed concurrently (e.g. bought, or evicted by a swap/backfill) since
                # to_persist_check was built -- this candidate's fresh analysis result has
                # nowhere to land, so it's correctly neither "kept" nor "removed" by THIS
                # function. Counted separately (2026-08-03) so the completion summary's math
                # actually adds up to the original candidate count -- previously, if every
                # queued candidate happened to be concurrently removed this way (confirmed
                # live: a real "5 candidates" in, "0 kept, 0 removed" out mismatch), the
                # summary gave no indication why the numbers didn't sum to the original count.
                already_gone += 1
                return
            if getattr(report, "is_fallback", True):
                await _log(ticker, "Persist-check: AI unavailable — keeping unchanged", "warning")
                kept += 1
                return

            self._persist_report(report)
            asyncio.create_task(asyncio.to_thread(_save_report_cache, self.research_reports))

            if report.conviction_score < removal_conviction:
                self.near_miss_candidates.pop(ticker, None)
                self._mark_universe_reject(ticker)
                removed += 1
                await _log(ticker,
                    f"Removed from On Deck — conviction fell to {report.conviction_score}/10 "
                    f"(below {removal_conviction})", "warning")
                return

            rr_ok, rr_val, required_rr = self._passes_on_deck_rr_gate(report)

            # R/R band sweep-eviction (2026-08-03, owner request) -- same precedent as the
            # wash-sale sweep above: only re-evaluated here, at persist-check time (real
            # fresh Claude data), not continuously every 60s tick off live price -- a
            # continuous version would risk a candidate bouncing on/off the list purely
            # from ordinary price noise near a band edge. Checked after the conviction
            # removal above but before updating nm, mirroring that check's own
            # pop/mark_universe_reject/removed/log/return pattern.
            #
            # Above-gate retention judged by a real Claude call, not a fixed timer
            # (2026-08-05, owner design -- a grace-period timer was built and deployed
            # earlier the same evening, then explicitly replaced: "i dont like the
            # timer.. lets do this instead... whenever it isnt a good buy any
            # more.. then evict it."). R/R exceeding a candidate's own gate is
            # ambiguous on its own -- it can mean genuine undervaluation, or it can
            # simply mean price kept falling toward the stop, which mechanically
            # inflates the ratio without the setup actually improving. The SAME
            # shared judgment (_on_deck_ai_gate_above_gate) is also used by
            # _backfill_on_deck_from_on_shore specifically (not the other 3
            # admission call sites, which mechanically exclude above-gate
            # candidates instead -- see that helper's docstring for why the scope
            # is narrow) -- so a candidate evicted here for something unrelated
            # (conviction, cap-trim) while above gate isn't permanently locked out
            # of returning via that one path, as long as Claude still judges it a
            # good buy. fail_default=True here: a call failure keeps the status quo
            # of already being listed, never evicting on missing/failed AI data.
            if _on_deck_rr_above_gate(rr_val, required_rr):
                still_good_buy, reasoning = await self._on_deck_ai_gate_above_gate(
                    ticker=ticker, company_name=report.company_name, thesis=report.thesis,
                    price=report.entry_price, fair_value_estimate=report.fair_value_estimate,
                    stop_loss=report.stop_loss, rr=rr_val, required_rr=required_rr,
                    conviction_score=report.conviction_score, fail_default=True,
                )
                # Re-fetch (2026-08-08, GitHub #50): the candidate may have been bought,
                # manually removed, or already re-analyzed and restored by a concurrent
                # promotion attempt's own finally block (_refresh_nm_from_report) while
                # this real Claude call was in flight -- same race class, same fix
                # pattern as _compute_ai_dip_entry's own re-fetch above. Without this, a
                # stale `nm` reference below could either evict a candidate a concurrent
                # path just freshly re-verified, or overwrite its just-restored fresh
                # fields with this call's older report data.
                nm = self.near_miss_candidates.get(ticker)
                if nm is None:
                    already_gone += 1
                    return
                if not still_good_buy:
                    # 2026-08-26, MGY incident -- see the near_miss_monitor_loop
                    # sibling eviction's own comment for the full incident. Same
                    # write here so a persist-check/midday-reanalysis eviction is
                    # equally visible to the backfill's free-gate decline memory.
                    self._on_deck_backfill_declined_at_rr[ticker] = rr_val
                    self.near_miss_candidates.pop(ticker, None)
                    self._mark_universe_reject(ticker)
                    removed += 1
                    await _log(ticker,
                        f"Removed from On Deck — R/R {rr_val:.2f} above its own gate "
                        f"({required_rr:.2f}), AI judged it's no longer a good buy: "
                        f"{reasoning}", "warning")
                    return
                if reasoning:
                    await _log(ticker,
                        f"R/R {rr_val:.2f} above its own gate ({required_rr:.2f}), AI "
                        f"judged it's still a genuine opportunity: {reasoning}", "neutral")
            floor_margin = self.config["research"].get("on_deck_rr_floor_margin")
            if _on_deck_rr_floor_not_met(rr_val, required_rr, floor_margin):
                self.near_miss_candidates.pop(ticker, None)
                self._mark_universe_reject(ticker)
                removed += 1
                await _log(ticker,
                    f"Removed from On Deck — R/R {rr_val:.2f} below min R/R floor "
                    f"({required_rr + floor_margin:.2f}, its own gate {required_rr:.2f} "
                    f"+ {floor_margin:.2f} margin)", "warning")
                return

            nm["company_name"] = report.company_name
            nm["sector"] = getattr(report, "sector", "")
            nm["business_summary"] = getattr(report, "business_summary", "")
            nm["thesis"] = report.thesis
            nm["signal"] = report.signal.value
            nm["conviction_score"] = report.conviction_score
            nm["fair_value_estimate"] = report.fair_value_estimate
            nm["margin_of_safety_pct"] = report.margin_of_safety_pct
            # atr_pct refreshed alongside its siblings (fixed 2026-08-31,
            # full-codebase review) -- this block copied 14 fields from the fresh
            # report but not atr_pct, while _refresh_nm_from_report does copy it,
            # so a candidate that ever landed with atr_pct=0.0 (the refill-path
            # dropout fixed the same day) kept it through every persist-check.
            nm["atr_pct"] = getattr(report, "atr_pct", 0.0)
            nm["last_price"] = report.entry_price
            nm["rr"] = rr_val
            nm["required_rr"] = required_rr
            nm["stop_loss_pct"] = _derive_stop_pct(
                report.entry_price, report.stop_loss, self.config["take_profit"]["stop_loss_pct"])
            nm["direction"] = None
            nm["streak"] = 0
            nm["ai_entry_price"] = None
            nm["ai_entry_low_ref"] = None
            nm["ai_entry_reasoning"] = ""
            nm["ai_entry_seen_below"] = False
            # price_history deliberately NOT reset here — see near_miss_monitor_loop's
            # docstring; the recovery check tracks a multi-day dip cycle, not just today.
            # DO append one fresh point reflecting THIS refresh, though (2026-07-22 fix) —
            # near_miss_monitor_loop only appends ticks during market hours, but this persist-
            # check runs regardless of market hours (pre-open, ~8am; midday, ~12:30pm) and can
            # change fair_value_estimate enough to move the badge's live R/R across its gate.
            # Without a matching price_history point, the chart's last plotted R/R stays
            # anchored to whatever the market-hours loop last recorded — possibly the previous
            # trading day's close — visibly disagreeing with the just-refreshed badge for
            # however long remains until the monitor loop resumes (up to ~1.5h at pre-open).
            nm.setdefault("price_history", []).append(
                (datetime.now().timestamp(), report.entry_price))
            kept += 1
            status = "clears R/R now" if rr_ok else f"R/R {rr_val:.2f} < {required_rr:.2f} — watching"
            await _log(ticker,
                f"Persist-check — Conviction {report.conviction_score}/10 | R/R {rr_val:.2f} | "
                f"{status}", "neutral")

        async def _persist_chunks():
            for i in range(0, len(to_persist_check), 100):
                if self.paused or self.stopped:
                    return
                yield to_persist_check[i:i + 100]

        if to_persist_check and not (self.paused or self.stopped):
            await _log("SYSTEM",
                f"Persist-check — re-analyzing {len(to_persist_check)} existing On Deck "
                "candidate(s)")
            # "Analysis History" feed-forward (2026-08-21) -- pre-fetched here since
            # to_persist_check is always small (bounded by on_deck_max_size, typically
            # ~5), unlike the full universe scan this same _run_batched_chunk_loop
            # orchestrator also drives elsewhere (which never pre-fetches this). These
            # are exactly the RECURRING candidates the owner's request was about ("I
            # see the same stocks analyzed all the time").
            # asyncio.gather, not an `await`-inside-a-dict-comprehension (GitHub #156)
            # -- that form resolves one summary at a time, serializing what are
            # independent DB reads. Same concurrency fix already applied to this
            # loop's own quote fetches (GitHub #94).
            _summaries = await asyncio.gather(
                *(self.portfolio.get_analysis_history_summary(t) for t in to_persist_check))
            analysis_history_summaries = dict(zip(to_persist_check, _summaries))
            await self._run_batched_chunk_loop(
                _persist_chunks(), _persist_on_result,
                analysis_history_summaries=analysis_history_summaries)
            _already_gone_str = (f", {already_gone} already gone (bought/evicted "
                                  "concurrently)" if already_gone else "")
            await _log("SYSTEM",
                f"Persist-check complete — {kept} kept, {removed} removed (conviction below "
                f"{removal_conviction}, or outside the configured R/R band){_already_gone_str}")
        return kept, removed

    async def _run_midday_reanalysis(self) -> None:
        """Repurposes the otherwise-idle midday scan slot (2026-07-19 — auto_scan_loop's
        scheduled cycles do no scanning/buying of their own since the 2026-07-17 On Deck
        redesign) to refresh every On Deck candidate's fair_value_estimate/conviction a
        second time each day. Without this, fair_value_estimate — which drives every R/R
        gate decision for the rest of the day — is up to ~8-9 hours stale by market close,
        entirely unrefreshed between one morning's pre-open and the next. Real added Claude
        cost (one call per current On Deck candidate, same as the daily persist-check) —
        user explicitly accepted this, planning to manage total spend via an On Deck size
        cap rather than by skipping the second look."""
        if not os.getenv("ANTHROPIC_API_KEY", ""):
            return
        entry = self.add_ai_log("SYSTEM", "MIDDAY",
            f"Midday re-analysis starting — refreshing {len(self.near_miss_candidates)} "
            "On Deck candidate(s)", "info")
        await self.broadcast({"type": "ai_log", "entry": entry})
        kept, removed = await self._run_on_deck_persist_check("MIDDAY")
        entry = self.add_ai_log("SYSTEM", "MIDDAY",
            f"Midday re-analysis complete — {kept} kept, {removed} removed "
            f"({len(self.near_miss_candidates)} total on On Deck)", "success")
        await self.broadcast({"type": "ai_log", "entry": entry})
        asyncio.create_task(asyncio.to_thread(_save_on_deck_cache, dict(self.near_miss_candidates)))

    async def _process_universe_scan_result(
        self, ticker: str, report, phase_tag: str, population_floor: float,
        sma_context: dict | None = None,
    ) -> bool:
        """Shared per-ticker result processing for any universe-scan-style Claude
        analysis pass (2026-07-31) -- persists the report, applies the standard On
        Deck admission gates (signal, population floor, wash-sale, valid entry/stop/
        fair-value), and adds a qualifying candidate to near_miss_candidates. Extracted
        from _run_pre_open_batch's original inline _on_result closure so the new
        mid-day re-scan (_run_midday_rescan) can share the exact same admission logic
        instead of maintaining a second copy that could drift -- the same "duplicated
        logic drifts" lesson as the population-floor and composite-score fixes earlier
        the same day (see CLAUDE.md). Returns True if the candidate was added to On
        Deck, False otherwise (caller tracks its own added-count).

        sma_context (2026-08-27, Track 1/Track 2 merge) -- when the caller determined
        this ticker mechanically qualified for a confirmed SMA cross (see
        _fetch_sma_context_if_qualifying) and folded that context into THIS report's
        own prompt, a normal-gate rejection specifically caused by R/R (not signal/
        conviction/fair-value, which Track 2's override never waives) gets one more
        chance: if report.trend_confirms_entry came back true, attempt a promotion
        using this SAME already-paid-for report (_attempt_near_miss_promotion's
        prefetched_report parameter) instead of just dropping to On Shore -- no
        second Claude call, since the judgment was already asked for in the one call
        this function already persisted above."""
        async def _maybe_track2_override() -> None:
            if sma_context is None or not getattr(report, "trend_confirms_entry", False):
                return
            await self._attempt_near_miss_promotion(
                ticker, sma_context=sma_context, prefetched_report=report)
        if getattr(report, "is_fallback", True):
            entry = self.add_ai_log(ticker, phase_tag, "AI unavailable — skipping", "warning")
            await self.broadcast({"type": "ai_log", "entry": entry})
            return False

        self._persist_report(report, source="universe_scan")
        asyncio.create_task(asyncio.to_thread(_save_report_cache, self.research_reports))

        min_conviction = self.config["research"]["min_conviction_score"]
        signal_ok = (report.signal.value in ("BUY", "STRONG BUY")
                     and report.conviction_score >= population_floor
                     and report.entry_price > 0 and report.stop_loss > 0)
        if not signal_ok:
            entry = self.add_ai_log(ticker, phase_tag,
                f"Not added — {report.signal.value} | Conviction {report.conviction_score}/10",
                "neutral")
            await self.broadcast({"type": "ai_log", "entry": entry})
            return False

        if self._wash_sale_blocked(ticker):
            entry = self.add_ai_log(ticker, phase_tag,
                "Not added — wash-sale cooldown active, can't be bought yet", "neutral")
            await self.broadcast({"type": "ai_log", "entry": entry})
            return False

        rr_ok, rr_val, required_rr = self._passes_on_deck_rr_gate(report)
        if not report.fair_value_estimate or report.fair_value_estimate <= 0:
            entry = self.add_ai_log(ticker, phase_tag,
                f"Not added — {report.signal.value} | Conviction {report.conviction_score}/10 | "
                "no valid fair value estimate for R/R", "neutral")
            await self.broadcast({"type": "ai_log", "entry": entry})
            return False

        floor_margin = self.config["research"].get("on_deck_rr_floor_margin")
        if _on_deck_rr_floor_not_met(rr_val, required_rr, floor_margin):
            entry = self.add_ai_log(ticker, phase_tag,
                f"Not added — {report.signal.value} | Conviction {report.conviction_score}/10 | "
                f"R/R {rr_val:.2f} below min R/R floor ({required_rr + floor_margin:.2f}, "
                f"its own gate {required_rr:.2f} + {floor_margin:.2f} margin)", "neutral")
            await self.broadcast({"type": "ai_log", "entry": entry})
            await _maybe_track2_override()
            return False

        ceiling_margin = self.config["research"].get("on_deck_rr_ceiling_margin", 0.15)
        if _on_deck_rr_ceiling_exceeded(rr_val, required_rr, ceiling_margin):
            # Above its own gate by more than the small tolerance margin -- mechanical
            # exclude, no AI call (2026-08-05, owner design; ceiling margin added
            # 2026-08-20). Shared by both the pre-open batch and the mid-day rescan; a
            # candidate found here has zero track record of being watched rise past its
            # own gate, unlike the On-Shore backfill path, which is where the
            # AI-judgment exception is reserved for instead. A candidate only just above
            # its own gate (within ceiling_margin) is still admitted here -- see
            # _on_deck_rr_ceiling_exceeded's docstring for why.
            entry = self.add_ai_log(ticker, phase_tag,
                f"Not added — R/R {rr_val:.2f} above ceiling ({required_rr + ceiling_margin:.2f}, "
                f"its own gate {required_rr:.2f} + {ceiling_margin:.2f} margin) on first look",
                "neutral")
            await self.broadcast({"type": "ai_log", "entry": entry})
            # Deliberately no Track 2 override attempt here (unlike the floor-not-met
            # branch above) -- an above-ceiling R/R is a population-filter exclusion,
            # not something the override was ever designed to waive (it only ever
            # waives rr < min_rr, never a ceiling), and _attempt_near_miss_promotion's
            # own buy-decision R/R check has no ceiling at all (see CLAUDE.md's "does
            # NOT gate the real buy decision" note) -- routing this candidate through
            # would risk buying on the exact "R/R inflated by a tightened stop, not a
            # genuinely better setup" pattern the ceiling exclusion exists to catch.
            return False

        entry_dict = self._build_on_deck_entry(report, rr_val)
        entry_dict["required_rr"] = required_rr
        entry_dict["price_history"] = await self._fetch_price_history(ticker, entry_dict["last_price"])
        # Re-check held/blocked/already-present at WRITE time (fixed 2026-08-31,
        # full-codebase review) -- the chunk-build filters ran minutes-to-hours
        # before this batch result came back (and there's an await right above),
        # so by now the owner may have ✕-removed this ticker mid-scan (a block
        # this unconditional write used to override, the exact "reappears right
        # after manual removal" behavior remove_on_deck_candidate's docstring
        # forbids), a manual buy may have made it a held position, or a concurrent
        # backfill may have added a FRESHER entry (armed ai_entry state, live
        # price_history) this older batch result would clobber. First-to-land wins,
        # mirroring _try_add_inner's own GitHub #50 guard -- whose comment already
        # named this function as the concurrent path, without this side ever
        # reciprocating.
        if ticker in self.portfolio.positions or self._is_on_deck_blocked(ticker):
            entry = self.add_ai_log(ticker, phase_tag,
                "Not added — became held or was manually blocked while this scan's "
                "analysis was in flight", "neutral")
            await self.broadcast({"type": "ai_log", "entry": entry})
            return False
        if ticker in self.near_miss_candidates:
            logger.debug(
                "%s: universe-scan result skipped its own On Deck write — a concurrent "
                "path already added a fresher entry while this batch was in flight", ticker)
            return False
        self.near_miss_candidates[ticker] = entry_dict
        status = "clears R/R now" if rr_ok else f"R/R {rr_val:.2f} < {required_rr:.2f} — watching"
        below_entry = (" (below entry gate " f"{min_conviction} — conviction-watch only)"
                        if report.conviction_score < min_conviction else "")
        entry = self.add_ai_log(ticker, phase_tag,
            f"Added — {report.signal.value} | Conviction {report.conviction_score}/10 | "
            f"R/R {rr_val:.2f} | {status}{below_entry}", "success")
        await self.broadcast({"type": "ai_log", "entry": entry})
        asyncio.create_task(self._maybe_auto_deep_dive(ticker, phase_tag, buy_eligible=rr_ok))
        return True

    async def _run_midday_rescan(self, slot_label: str = "") -> None:
        """Mid-day re-scan (2026-07-31) — re-runs the free quick_screen() universe check
        outside the once-a-day pre-open batch, so a stock that develops a qualifying
        setup after that morning scan isn't stuck waiting until the next day's pre-open
        to get picked up. Deliberately narrow: only tickers with NO research_reports
        entry generated today from ANY source (_not_yet_analyzed_today) get a real
        Claude call — this is what keeps the feature's spend scoped to genuinely new
        opportunities rather than repeating today's already-done analysis. Reuses
        _run_batched_chunk_loop (the same adaptive Batch-API-with-sequential-fallback
        orchestrator the pre-open batch already uses) and _process_universe_scan_result
        (the same admission-gate logic, extracted in the same commit series as this
        feature specifically so this function and _run_pre_open_batch can't drift apart
        — see CLAUDE.md). Does NOT touch the shared universe scan cursor
        (watchlist_manager.set_scan_cursor) or re-vet existing On Deck candidates —
        both are the pre-open batch's job, not this supplementary pass's.

        Concurrency (2026-07-31, added after a live incident deploying this same
        feature): the caller (auto_scan_loop's firing check, or the manual
        /api/trigger-midday-rescan endpoint) is responsible for checking and setting
        self._midday_rescan_in_progress BEFORE calling this method — this function owns
        clearing it in a finally block once done, regardless of how it exits. Without
        this, a restart occurring after a configured slot's time had already passed for
        the day fired that slot immediately via the catch-up logic below, and a second
        slot (or a manual trigger) racing in at the same time started a fully redundant
        concurrent scan over the same 1,500+ ticker universe -- real, confirmed
        duplicate Claude spend, not just a theoretical risk. See
        docs/superpowers/specs/2026-07-31-midday-rescan-design.md and
        docs/CLAUDE_HISTORY.md for the incident."""
        try:
            if not os.getenv("ANTHROPIC_API_KEY", ""):
                logger.warning("No Anthropic API key — mid-day re-scan skipped")
                return

            min_conviction = self.config["research"]["min_conviction_score"]
            conviction_band = self.config["research"].get("on_deck_conviction_band", 0.0)
            population_floor = _on_deck_population_floor(min_conviction, conviction_band)
            today_str = self._now_et().strftime("%Y-%m-%d")
            tag = f"MID-DAY{f' {slot_label}' if slot_label else ''}"

            entry = self.add_ai_log("SYSTEM", tag,
                f"Mid-day re-scan starting — checking {len(STOCK_UNIVERSE):,} universe stocks "
                "for setups not already covered today...", "info")
            await self.broadcast({"type": "ai_log", "entry": entry})

            held_tickers = set(self.portfolio.positions.keys())
            universe_candidates = await self.watchlist_manager.available_from_universe(STOCK_UNIVERSE)

            added = 0
            screened_out = 0
            already_covered = 0
            scanned = 0

            sma_contexts: dict[str, dict] = {}

            async def _on_result(ticker: str, report) -> None:
                nonlocal added
                if await self._process_universe_scan_result(
                        ticker, report, tag, population_floor,
                        sma_context=sma_contexts.get(ticker)):
                    added += 1

            async def _chunks():
                nonlocal screened_out, scanned, already_covered
                buffer: list[str] = []
                for ticker in universe_candidates:
                    if self.paused or self.stopped:
                        break
                    # _wash_sale_blocked here, not only at _process_universe_scan_result's
                    # own post-analysis gate (fixed, GitHub #117) -- it's a pure in-memory
                    # check, and a cooled-down ticker can neither reach On Deck (that gate)
                    # nor appear On Shore (_on_shore_tickers filters it too), so paying for
                    # a full Claude analysis on it up to 3x/day for a ~31-day cooldown buys
                    # nothing. Same pre-spend placement every other admission site uses.
                    if (ticker in held_tickers or ticker in self.near_miss_candidates
                            or self._is_on_deck_blocked(ticker)
                            or self._wash_sale_blocked(ticker)):
                        continue
                    if not _not_yet_analyzed_today(self.research_reports.get(ticker), today_str):
                        already_covered += 1
                        continue

                    scanned += 1
                    # Deliberately does NOT advance watchlist_manager's scan cursor -- that
                    # cursor tracks progress through the ONE canonical daily sweep
                    # (_run_pre_open_batch); this is a supplementary pass, not a second
                    # sweep, so it must not interfere with where the cursor resumes tomorrow.

                    result = await _quick_screen_with_timeout(ticker)
                    if result is None:
                        continue
                    passes, _reason, sma_50, sma_200 = result
                    if sma_50 is not None and sma_200 is not None:
                        self._quick_screen_sma_cache[ticker] = (sma_50, sma_200)

                    if not passes:
                        screened_out += 1
                        await asyncio.sleep(0.2)
                        continue

                    sma_context = await self._fetch_sma_context_if_qualifying(ticker, sma_50, sma_200)
                    if sma_context is not None:
                        sma_contexts[ticker] = sma_context

                    buffer.append(ticker)
                    if len(buffer) >= 100:
                        yield buffer
                        buffer = []
                if buffer:
                    yield buffer

            if self.paused:
                logger.info("Mid-day re-scan skipped — paused")
            else:
                await self._run_batched_chunk_loop(_chunks(), _on_result, sma_contexts=sma_contexts)

            trimmed = await self._enforce_on_deck_cap(tag)

            asyncio.create_task(asyncio.to_thread(_save_report_cache, self.research_reports))
            asyncio.create_task(asyncio.to_thread(_save_on_deck_cache, dict(self.near_miss_candidates)))

            trimmed_str = f"; {trimmed} trimmed (over cap)" if trimmed else ""
            entry = self.add_ai_log("SYSTEM", tag,
                f"Mid-day re-scan complete — {added} new On Deck candidate(s) "
                f"({len(self.near_miss_candidates)} total on On Deck); {scanned:,} genuinely-new "
                f"tickers checked, {screened_out:,} screened out, {already_covered:,} already "
                f"covered today{trimmed_str}.",
                "success")
            await self.broadcast({"type": "ai_log", "entry": entry})
            await self._run_sma_trend_scan(tag)
        finally:
            self._midday_rescan_in_progress = False

    async def _fetch_sma_context_if_qualifying(
        self, ticker: str, sma_50: float | None, sma_200: float | None,
    ) -> dict | None:
        """Stage 1 + Stage 2 of the SMA Trend-Confirmation Track's CONFIRMED-cross
        case only (2026-08-27, Track 1/Track 2 merge — see _run_pre_open_batch's own
        chunk-building loop, the sole real caller). Extracted from what used to be
        _run_sma_trend_scan's own inline confirmed-cross branch, unchanged in logic
        — Stage 1 (_sma_golden_cross_qualifies, free/mechanical) gates whether Stage
        2 (get_sma_crossover_info, a real crossover-date lookup) runs at all, and a
        stale crossover (_sma_crossover_too_stale) is excluded before ever building a
        context dict. Returns None whenever the ticker doesn't mechanically qualify
        or its crossover is too stale — the caller folds a real dict straight into
        that SAME ticker's normal universe-scan prompt (see submit_analysis_batch's
        own sma_contexts parameter), instead of this candidate needing a second,
        separate Claude call later (the old Track 2 design) just to add it.

        Deliberately does NOT cover the "approaching a cross" sub-case — that one
        needs a live price to compute its gap percentage, which isn't available yet
        at this point in the universe-scan chunk-building loop (only quick_screen's
        free SMA data is). _run_sma_trend_scan (below) still runs as a separate,
        smaller pass for that sub-case only, scoped to On Shore (a ticker's own
        current-day price is already cached there by the time it's checked).

        Fetches market_cap BEFORE the staleness check (2026-08-27, owner request:
        "large cap 21 days is fine.. but a small cap that runs faster 21 day may be
        too long") -- reordered from the original design so the real
        research.sma_crossover_max_age_days setting can be tier-scaled by company
        size (_sma_max_age_days_for_market_cap) before deciding staleness, not just
        carried through unscaled to the prompt afterward. Zero extra cost: this
        fetch already happened here regardless, just later, for the prompt's own
        market_cap field."""
        if sma_50 is None or sma_200 is None or not _sma_golden_cross_qualifies(sma_50, sma_200):
            return None
        lookback_days = self.config["research"].get("sma_crossover_lookback_days", 252)
        base_max_age_days = self.config["research"].get("sma_crossover_max_age_days", 21)
        try:
            financials = await self.market_data.get_financials(ticker)
            market_cap = getattr(financials, "market_cap", 0.0)
        except Exception:
            market_cap = 0.0
        max_age_days = _sma_max_age_days_for_market_cap(market_cap, base_max_age_days)
        crossover_info = await self.market_data.get_sma_crossover_info(
            ticker, direction="above", lookback_days=lookback_days)
        if _sma_crossover_too_stale(crossover_info.days_since_crossover, max_age_days):
            return None
        return {
            "sma_50": crossover_info.sma_50 or sma_50,
            "sma_200": crossover_info.sma_200 or sma_200,
            "crossover_date": crossover_info.crossover_date,
            "days_since_crossover": crossover_info.days_since_crossover,
            "market_cap": market_cap,
        }

    async def _run_sma_trend_scan(self, source_label: str = "PRE-OPEN"):
        """Track 2 of the buy pipeline (2026-08-24 design, ported from
        AIShortTrading) -- an independent, additive path alongside Track 1 (the
        existing R/R-gated watch-and-promote mechanism, completely untouched by
        this function). A qualifying candidate goes straight to
        _attempt_near_miss_promotion with sma_context set, which can then buy even
        when R/R doesn't clear its usual gate (see _track2_rr_override_applies).

        Narrowed to the "approaching a golden cross" sub-case only (2026-08-27,
        Track 1/Track 2 merge) -- the CONFIRMED-cross case (a stock already showing
        SMA50 > SMA200) is now folded directly into Track 1's own normal
        universe-scan analysis via _fetch_sma_context_if_qualifying, called inline
        from _run_pre_open_batch's/_run_midday_rescan's own chunk-building loops, so
        a confirmed-cross candidate never needs this SECOND, separate Claude call at
        all anymore (previously: one call in the main scan, then a second one here
        just to add SMA context and re-derive the same judgment). This function's
        remaining job — "not yet crossed, but close" — genuinely needs a live price
        to compute its gap percentage, which the main scan's chunk-building loop
        doesn't have yet (only quick_screen's free SMA50/SMA200 does); reusing
        today's already-cached On Shore price (below) is the cheapest way to get it
        without a second full re-analysis of everything Track 1 already covered.

        Runs as its own guarded pass (self._sma_trend_scan_in_progress) so a slow
        run can't overlap itself -- deliberately does NOT share
        _full_scan_in_progress/_midday_rescan_in_progress with the unrelated Track
        1 scans, since this is a genuinely separate mechanism. Called once at the
        end of both _run_pre_open_batch and _run_midday_rescan (see their own call
        sites), matching Track 1's existing scan cadence.

        Scoped to On Shore only, not the full universe (rewritten 2026-08-25, live
        incident + owner request) -- the original design walked every ticker in
        STOCK_UNIVERSE independently, re-fetching technicals for the whole
        universe a second time regardless of what Track 1 had already covered.
        Confirmed live: a real pre-open run still hadn't reached Track 2 after
        over an hour, and the owner was explicit ("i cant have it scan like
        that... this would take hours and hours scanning the universe and cost
        me a lot of money"). On Shore tickers (self._on_shore_tickers()) already
        cleared quick_screen and got a real Claude analysis TODAY -- exactly the
        "worth a second look" pool Track 2 should be drawing from, not the raw
        universe. Their SMA50/SMA200 values come from self._quick_screen_sma_cache
        (populated for free by Track 1's own quick_screen pass, see that dict's
        own docstring at __init__) -- zero additional fetch needed, since an On
        Shore ticker is by definition one quick_screen already touched today.
        Skips any ticker already held or already on Track 1's near_miss_candidates
        list too (both already excluded by _on_shore_tickers itself)."""
        if self._sma_trend_scan_in_progress:
            return
        # Market-open gate (2026-09-01, full-codebase review). Every candidate this
        # function finds goes straight to _attempt_near_miss_promotion, whose FIRST gate
        # is "is the market open" -- so when called at the end of the pre-open batch
        # (~7:50-8:30 AM ET) every single one was refused and discarded: nothing is
        # queued or restored on that path (nm_snapshot is None), so the whole pass was
        # structurally incapable of producing a buy while still doing its free
        # get_financials fetches and announcing tickers as "sent for analysis" in the AI
        # log. Cheap to check here, and it deliberately does NOT disable the pre-open
        # call outright: a pre-open batch that straggles past 9:30 (documented to happen
        # -- one real run hadn't reached Track 2 after an hour) finds the market open and
        # runs for real, as does the mid-day invocation.
        if not self._is_market_open():
            logger.debug(
                "Track 2 (%s): market closed — skipping, every promotion would be "
                "refused by the market-open gate and discarded", source_label)
            return
        self._sma_trend_scan_in_progress = True
        try:
            near_threshold_pct = self.config["research"].get("sma_near_crossover_threshold_pct", 2.0)
            decline_cooldown_days = int(
                self.config["research"].get("sma_track2_decline_cooldown_days", 3))
            today = self._now_et().date()
            checked = 0
            near_crossover = 0
            attempted = 0
            cooling = 0
            paused_skips = 0

            entry = self.add_ai_log("SYSTEM", source_label,
                "SMA trend-confirmation scan (Track 2, approaching-cross only) starting...", "info")
            await self.broadcast({"type": "ai_log", "entry": entry})

            for ticker in self._on_shore_tickers():
                if self.paused or self.stopped:
                    break
                cached = self._quick_screen_sma_cache.get(ticker)
                if cached is None:
                    continue
                sma_50, sma_200 = cached
                checked += 1

                # A confirmed cross (SMA50 > SMA200) is no longer this function's job --
                # Track 1's own scan already checked and, if it qualified, folded SMA
                # context straight into that ticker's normal analysis (see
                # _fetch_sma_context_if_qualifying). Only "not yet crossed, but close"
                # candidates reach this point.
                if _sma_golden_cross_qualifies(sma_50, sma_200):
                    continue

                # Not yet crossed -- check whether it's close enough to be worth a
                # look anyway (2026-08-25, owner request: "what it needs to look
                # for.. is just about to cross"). Reuses the most recent cached
                # price from today's own research_reports entry (this ticker is On
                # Shore, so it was analyzed today) rather than a fresh fetch.
                cached_price = self.research_reports.get(ticker, {}).get("entry_price", 0.0)
                if not _sma_near_crossover(sma_50, sma_200, cached_price, near_threshold_pct):
                    continue
                near_crossover += 1

                # A fresh analysis already rejected this approaching cross recently --
                # don't pay to re-ask until the cooldown runs out (2026-10-30).
                if _track2_decline_cooling(
                        self._track2_declines.get(ticker), today, decline_cooldown_days):
                    cooling += 1
                    continue

                if self._no_buying_capacity():
                    continue
                # Market buy pause (2026-11-21) -- no attempt, so no Track 2 decline is written.
                if self._market_pause_active():
                    paused_skips += 1
                    continue

                try:
                    financials = await self.market_data.get_financials(ticker)
                    market_cap = getattr(financials, "market_cap", 0.0)
                except Exception:
                    market_cap = 0.0

                gap_pct = (sma_200 - sma_50) / cached_price * 100 if cached_price > 0 else None
                sma_context = {
                    "sma_50": sma_50,
                    "sma_200": sma_200,
                    "market_cap": market_cap,
                    "approaching": True,
                    "gap_pct": gap_pct,
                }

                attempted += 1
                entry = self.add_ai_log(ticker, source_label,
                    "SMA approaching a golden cross — running Track 2 trend-confirmation analysis...",
                    "info")
                await self.broadcast({"type": "ai_log", "entry": entry})
                await self._attempt_near_miss_promotion(ticker, sma_context=sma_context)

            _cooling_note = (
                f", {cooling} skipped (a fresh analysis declined them within the last "
                f"{decline_cooldown_days} days)" if cooling else "")
            _paused_note = f", {paused_skips} skipped (market pause)" if paused_skips else ""
            entry = self.add_ai_log("SYSTEM", source_label,
                f"SMA trend-confirmation scan complete — {checked:,} tickers checked, "
                f"{near_crossover} approaching a cross, {attempted} sent for analysis"
                f"{_cooling_note}{_paused_note}.",
                "success")
            await self.broadcast({"type": "ai_log", "entry": entry})
        finally:
            self._sma_trend_scan_in_progress = False

    async def _run_pre_open_batch(self, source_label: str = "PRE-OPEN"):
        """Pre-open universe scan — quick-screens the full universe, runs full analyze_stock()
        on survivors, and adds every conviction/signal-qualifying stock (regardless of R/R) to
        near_miss_candidates for continuous live monitoring by near_miss_monitor_loop.

        Replaced the old two-phase design (2026-07-17) — Phase 1 existed to re-vet a
        persistent watchlist, but there is no more persistent watchlist to re-vet: buying no
        longer depends on a cached, twice-daily-scanned list, since near_miss_monitor_loop
        watches every qualifying stock continuously and _attempt_near_miss_promotion buys the
        instant a candidate clears R/R + a confirmed uptick (with rotation-swap if the
        portfolio is full). There is also no more slot-based cap on how many candidates get
        tracked — every qualifying stock is watched, sorted by R/R on the dashboard so
        already-attractive stocks sit at the top. All Claude spend is here so daytime scans
        are free (price-check only).

        Candidates now persist across days (2026-07-17) instead of being wiped every morning
        — a stock added yesterday stays on the list, re-analyzed each pre-open alongside new
        universe survivors, and only drops off once its conviction genuinely falls below
        on_deck_removal_conviction. Deliberately set well below the entry gate
        (min_conviction_score, 7) — not just to avoid noise-driven flapping near the entry
        threshold, but per the user's explicit reasoning (2026-07-18): a stock that once
        scored 7+/10 is a genuinely good company, and a dip that temporarily drags its
        conviction down (say, to 4 or 5) is exactly the kind of opportunity On Deck exists to
        keep watching, not a reason to drop it. Only a much deeper conviction collapse (below
        3/10 — a real thesis breakdown, not routine noise) removes it. See the persist-check
        phase below, which runs before the universe fill and re-uses the exact same
        _run_batched_chunk_loop/analyze_stock() machinery — same cost/consistency profile as
        scanning a new stock, not a cheaper shortcut.

        source_label (2026-08-03) tags every ai_log entry this run produces — defaults to
        "PRE-OPEN" for the real scheduled morning run, overridden to "FULL SCAN" by
        _run_full_scan_on_demand() (the manual dashboard button) so the log correctly
        distinguishes a manual mid-day trigger from the actual daily batch, rather than
        every manual run confusingly claiming to be "PRE-OPEN"."""
        if not os.getenv("ANTHROPIC_API_KEY", ""):
            logger.warning("No Anthropic API key — pre-open scan skipped")
            return

        # Visible to every other scan path's concurrency guard for this run's whole
        # duration (2026-08-31, full-codebase review) -- see this flag's __init__
        # comment. Set here (not at the launch sites) so BOTH the scheduled path and
        # the manual Full Scan wrapper are covered by the one flag.
        self._pre_open_batch_in_progress = True
        try:
            await self._run_pre_open_batch_inner(source_label)
        finally:
            self._pre_open_batch_in_progress = False

    async def _run_pre_open_batch_inner(self, source_label: str = "PRE-OPEN"):
        min_conviction = self.config["research"]["min_conviction_score"]
        removal_conviction = self.config["research"].get("on_deck_removal_conviction", 3)
        # Population floor sits BELOW the real entry gate (2026-07-19, user's design — a
        # differential off min_conviction_score rather than an independent absolute number,
        # so it automatically follows if min_conviction_score is ever changed). A stock
        # scoring in this band gets tracked/watched but still can't buy — every real buy
        # decision (_attempt_near_miss_promotion) re-checks conviction fresh against the
        # UNCHANGED min_conviction_score, not this floor. Purpose: a stock at 6.8 is a real,
        # close call worth watching for a later re-analysis to push it over the line, rather
        # than being silently dropped and never reconsidered until the next full universe scan
        # happens to rediscover it from scratch.
        conviction_band = self.config["research"].get("on_deck_conviction_band", 0.0)
        population_floor = _on_deck_population_floor(min_conviction, conviction_band)

        async def _log(ticker: str, msg: str, level: str = "neutral"):
            entry = self.add_ai_log(ticker, source_label, msg, level)
            await self.broadcast({"type": "ai_log", "entry": entry})

        _scan_verb = "Pre-open scan" if source_label == "PRE-OPEN" else "Full scan"
        entry = self.add_ai_log("SYSTEM", source_label,
            f"{_scan_verb} starting — scanning {len(STOCK_UNIVERSE):,} universe stocks...", "info")
        await self.broadcast({"type": "ai_log", "entry": entry})

        held_tickers = set(self.portfolio.positions.keys())
        universe_candidates = await self.watchlist_manager.available_from_universe(STOCK_UNIVERSE)

        added = 0
        screened_out = 0
        scanned = 0

        # Re-analyze every candidate already on the list before touching the universe —
        # extracted (2026-07-19) into _run_on_deck_persist_check so the identical logic
        # can also run at the repurposed midday scan slot, not just once a day here.
        kept, removed = await self._run_on_deck_persist_check(source_label)

        async def _on_result(ticker: str, report) -> None:
            nonlocal added
            if await self._process_universe_scan_result(
                    ticker, report, source_label, population_floor,
                    sma_context=sma_contexts.get(ticker)):
                added += 1

        # Track 1/Track 2 merge (2026-08-27, owner request: "that's could be combined
        # into 1 ai call, not 2") -- keyed by ticker, populated inline below for any
        # survivor whose free SMA data (Stage 1) mechanically qualifies. Passed through
        # to _run_batched_chunk_loop so a qualifying candidate's normal universe-scan
        # analysis already carries the SMA trend section, instead of needing a second,
        # separate Claude call later (the old _run_sma_trend_scan design) just to add
        # it. See _fetch_sma_context_if_qualifying's own docstring for the Stage 1/
        # Stage 2 sequencing and why only the confirmed-cross case is handled here.
        sma_contexts: dict[str, dict] = {}

        # {ticker: index} built once (fixed, GitHub #157) -- the per-ticker cursor
        # advance below used to do `ticker in STOCK_UNIVERSE` followed by
        # `STOCK_UNIVERSE.index(ticker)`, two O(n) list scans per ticker across a
        # ~1,500-ticker universe, i.e. an avoidable O(n^2) pass once a day.
        universe_index = {t: i for i, t in enumerate(STOCK_UNIVERSE)}

        async def _chunks():
            nonlocal screened_out, scanned
            buffer: list[str] = []
            _last_progress_log = scanned
            for ticker in universe_candidates:
                if self.paused or self.stopped:
                    break
                # _wash_sale_blocked pre-spend (fixed, GitHub #117) -- see the mid-day
                # rescan's own _chunks() filter for the full reasoning; same cheap
                # in-memory check, same downstream-identical outcome.
                if (ticker in held_tickers or ticker in self.near_miss_candidates
                        or self._is_on_deck_blocked(ticker)
                        or self._wash_sale_blocked(ticker)):
                    continue

                scanned += 1

                # Advance cursor regardless of outcome so next pre-open resumes from here
                _uidx = universe_index.get(ticker)
                if _uidx is not None:
                    await self.watchlist_manager.set_scan_cursor(
                        (_uidx + 1) % len(STOCK_UNIVERSE))

                # Quick screen first — free, no Claude, filters ~97% of universe now
                result = await _quick_screen_with_timeout(ticker)
                if result is None:
                    continue
                passes, _reason, sma_50, sma_200 = result
                # Cached regardless of pass/fail (2026-08-25, Track 2 cost-sharing) --
                # see _quick_screen_sma_cache's own docstring at __init__ for why.
                if sma_50 is not None and sma_200 is not None:
                    self._quick_screen_sma_cache[ticker] = (sma_50, sma_200)

                if not passes:
                    screened_out += 1
                    await asyncio.sleep(0.2)
                    continue

                sma_context = await self._fetch_sma_context_if_qualifying(ticker, sma_50, sma_200)
                if sma_context is not None:
                    sma_contexts[ticker] = sma_context

                buffer.append(ticker)
                if len(buffer) >= 100:
                    yield buffer
                    buffer = []

                # Periodic progress visibility — a scan can otherwise go completely silent
                # for 10+ minutes with no way to tell it's still working.
                if scanned - _last_progress_log >= 200:
                    _last_progress_log = scanned
                    await _log("SYSTEM",
                        f"Universe scan progress — {scanned:,} scanned, {screened_out:,} "
                        f"screened out, {len(buffer)} quick-screen survivor(s) buffered so far")
            if buffer:
                yield buffer

        if self.paused:
            logger.info("Pre-open scan skipped — paused")
        else:
            await self._run_batched_chunk_loop(_chunks(), _on_result, sma_contexts=sma_contexts)

        trimmed = await self._enforce_on_deck_cap(source_label)

        asyncio.create_task(asyncio.to_thread(_save_report_cache, self.research_reports))
        asyncio.create_task(asyncio.to_thread(_save_on_deck_cache, dict(self.near_miss_candidates)))

        trimmed_str = f"; {trimmed} trimmed (over cap)" if trimmed else ""
        # On Shore count (2026-07-23, user request) -- same core filter
        # get_today_scan_rejects() uses (source=="universe_scan", today's date, not held,
        # not on-deck), but without that endpoint's live quote/R/R fetch per ticker -- this
        # is purely a count for the completion summary, so no need to pay for 80+ live
        # yfinance calls just to report a number.
        _today_str = self._now_et().strftime("%Y-%m-%d")
        _held = set(self.portfolio.positions.keys())
        on_shore_count = sum(
            1 for _t, _r in self.research_reports.items()
            if _r.get("source") == "universe_scan"
            and _on_shore_dated_today(_r, _today_str)
            and _t not in self.near_miss_candidates and _t not in _held
        )
        _complete_verb = "Pre-open complete" if source_label == "PRE-OPEN" else "Full scan complete"
        _ready_suffix = " Ready for market open." if source_label == "PRE-OPEN" else ""
        entry = self.add_ai_log("SYSTEM", source_label,
            f"{_complete_verb} — {added} new, {kept} carried over, {removed} removed "
            f"({len(self.near_miss_candidates)} total on On Deck, {on_shore_count} on On "
            f"Shore; {scanned:,} scanned, {screened_out:,} screened out{trimmed_str})."
            f"{_ready_suffix}",
            "success")
        await self.broadcast({"type": "ai_log", "entry": entry})
        asyncio.create_task(_notify(
            "Pre-open scan complete",
            f"{len(self.near_miss_candidates)} candidate(s) on On Deck — market opens soon",
            priority="default", tags="sunrise"))

        # First-scan-ever marker (2026-07-21) -- see startup()'s fresh-install banner logic.
        # Written on any successful completion of this function, whether triggered by the
        # daily schedule, the user's manual "Run Scan Now" banner button, or the existing
        # /api/trigger-batch-scan endpoint -- any of these mean data now exists, so the
        # banner should never show again after this point.
        if not self.needs_first_scan:
            pass  # already known-populated, nothing to update
        else:
            self.needs_first_scan = False
            try:
                _FIRST_SCAN_MARKER.parent.mkdir(parents=True, exist_ok=True)
                _FIRST_SCAN_MARKER.write_text(datetime.now().isoformat(), encoding="utf-8")
            except Exception as e:
                logger.warning("Failed to write first-scan marker: %s", e)
            await self.broadcast({"type": "first_scan_done"})

        await self._run_sma_trend_scan(source_label)

    async def _run_full_scan_on_demand(self):
        """Wraps _run_pre_open_batch() for the manual "Full Scan" dashboard button
        (2026-08-03) -- deliberately a thin wrapper rather than editing that already-long,
        already-live function to add its own try/finally, so this change can't risk any
        regression in the pre-open batch's own tested behavior. Owns setting/clearing
        self._full_scan_in_progress (caller -- the /api/trigger-batch-scan route -- checks
        and sets it before calling this) and broadcasts an unconditional completion event
        so the button can reset even though _run_pre_open_batch's own completion signal
        (first_scan_done) only ever fires once, the very first time it's ever run."""
        try:
            await self._run_pre_open_batch(source_label="FULL SCAN")
        finally:
            self._full_scan_in_progress = False
            await self.broadcast({"type": "full_scan_done"})


state = DashboardState()


# ── Routes ──────────────────────────────────────────────────────────────────

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return RedirectResponse("/static/icon-192.png")


@app.get("/", response_class=HTMLResponse)
async def dashboard():
    html = (Path(__file__).parent / "templates" / "dashboard.html").read_text(encoding="utf-8")
    return Response(
        content=html,
        media_type="text/html",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0"
        }
    )


_AVAILABLE_MODELS_PATH = Path("data/available_models.json")
_MODEL_DIAL_DEFAULTS = {
    # Mirrors settings.html's DEFAULTS reset map -- kept selectable on every dial.
    "model_quick_scan": "claude-haiku-4-5",
    "model_deep_dive": "claude-sonnet-5",
    "model_deeper_dive": "claude-opus-4-8",
    "model_pre_open_scan": "claude-haiku-4-5",
    "model_position_monitor": "claude-haiku-4-5",
    "model_dip_entry": "claude-haiku-4-5",
    "model_periodic_deep_dive": "claude-haiku-4-5",
    "model_portfolio_health": "claude-haiku-4-5",
}


async def _available_models() -> list[dict]:
    """Model list for the Settings dropdowns (2026-10-13, see
    src/research/model_catalog.py). Serves data/available_models.json; refreshes it
    from the free Models API when older than model_catalog.MAX_AGE_HOURS. A failed
    refresh keeps the old cache (or FALLBACK_MODELS if there is none) and retries on
    the next Settings load -- it never blocks the page beyond the short timeout."""
    from src.research import model_catalog
    cached: dict = {}
    try:
        if _AVAILABLE_MODELS_PATH.exists():
            cached = json.loads(_AVAILABLE_MODELS_PATH.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning("Unreadable %s, refetching: %s", _AVAILABLE_MODELS_PATH, e)
    models = cached.get("models") or []
    client = getattr(state.research_engine, "client", None)
    if client is not None and (not models or model_catalog.catalog_is_stale(cached.get("fetched_at"))):
        try:
            fresh = await asyncio.wait_for(
                asyncio.to_thread(model_catalog.fetch_available_models,
                                  client.with_options(timeout=8.0, max_retries=0)),
                timeout=10.0,
            )
            if fresh:
                models = fresh
                await asyncio.to_thread(
                    _atomic_write_json, _AVAILABLE_MODELS_PATH,
                    {"fetched_at": datetime.now(timezone.utc).isoformat(), "models": fresh},
                    "available models cache",
                )
        except Exception as e:
            logger.warning("Models API refresh failed, using %s model list: %s",
                           "cached" if models else "built-in fallback", e)
    return models or model_catalog.FALLBACK_MODELS


@app.get("/settings", response_class=HTMLResponse)
async def settings_page():
    cfg = state.config
    template = (Path(__file__).parent / "templates" / "settings.html").read_text(encoding="utf-8")

    def _v(section, key, default=""):
        return cfg.get(section, {}).get(key, default)

    # Build a simple namespace object the template can reference
    class _NS:
        pass
    ns = _NS()
    for section in ("portfolio", "take_profit", "risk_management", "research", "trading", "dashboard", "risk_tier"):
        sub = _NS()
        for k, v in cfg.get(section, {}).items():
            setattr(sub, k, v)
        setattr(ns, section, sub)
    # Dip-buyer / short mirror / volume profile (2026-11-28: pick order + tightening trail). The
    # live settings.yaml usually lacks these sections (Apply Update never touches it), so every
    # field shows its CODE default -- a blank would render a wrong select and confuse a save.
    # The short mirror's section also carries the after-hours stop's keys (ahs.AH_DEFAULTS, 2026-12-08).
    for section, defaults in (("stress_dip", sdip.STRESS_DIP_DEFAULTS),
                              ("short_mirror", {**smir.SHORT_MIRROR_DEFAULTS, **ahs.AH_DEFAULTS}),
                              ("volume_profile", vprof.VOLUME_PROFILE_DEFAULTS), ("trend", sdip.TREND_DEFAULTS)):
        sub = _NS()
        merged = dict(defaults)
        merged.update({k: v for k, v in (cfg.get(section) or {}).items() if v is not None and v != ""})
        for k, v in merged.items():
            setattr(sub, k, v)
        setattr(ns, section, sub)
    # Market buy pause (2026-11-21) -- cfg here is an attribute namespace, so a key missing
    # from settings.yaml (the live box never gets new keys from Apply Update) would be
    # Jinja-falsy: the on/off selects would render "Disabled" and the first unrelated
    # Settings save would silently write market_pause_enabled: false. Show the code default.
    for _mp_key, _mp_default in MARKET_PAUSE_DEFAULTS.items():
        if not hasattr(ns.risk_management, _mp_key):
            setattr(ns.risk_management, _mp_key, _mp_default)

    # Load API key status for server-side rendering (avoids JS-fetch dependency on fresh install)
    env_path = Path(__file__).parent.parent / ".env"
    _env_keys: dict[str, str] = {}
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            _env_keys[k.strip()] = v.strip().strip('"').strip("'")
    _paper_url = "https://paper-api.alpaca.markets"
    api_keys = {
        "ANTHROPIC_API_KEY":  {"label": "Anthropic API Key",  "value": _mask_key("ANTHROPIC_API_KEY", _env_keys.get("ANTHROPIC_API_KEY", "")),  "is_set": bool(_env_keys.get("ANTHROPIC_API_KEY"))},
        "ALPACA_API_KEY":     {"label": "Alpaca API Key",     "value": _mask_key("ALPACA_API_KEY", _env_keys.get("ALPACA_API_KEY", "")),     "is_set": bool(_env_keys.get("ALPACA_API_KEY"))},
        "ALPACA_BASE_URL":    {"label": "Alpaca Base URL",    "value": _mask_key("ALPACA_BASE_URL", _env_keys.get("ALPACA_BASE_URL", _paper_url)), "is_set": bool(_env_keys.get("ALPACA_BASE_URL"))},
        "FINNHUB_API_KEY":    {"label": "Finnhub API Key",    "value": _mask_key("FINNHUB_API_KEY", _env_keys.get("FINNHUB_API_KEY", "")),    "is_set": bool(_env_keys.get("FINNHUB_API_KEY"))},
        "NEWSAPI_API_KEY":    {"label": "NewsAPI Key",        "value": _mask_key("NEWSAPI_API_KEY", _env_keys.get("NEWSAPI_API_KEY", "")),    "is_set": bool(_env_keys.get("NEWSAPI_API_KEY"))},
    }

    # Render Jinja2-style template
    from jinja2 import Template
    from src.research.model_catalog import build_model_options
    _models = await _available_models()
    _research_cfg = cfg.get("research", {})
    model_options = {}
    for key, default in _MODEL_DIAL_DEFAULTS.items():
        current = _research_cfg.get(key) or default
        model_options[key] = [
            {**opt, "selected": opt["id"] == current}
            for opt in build_model_options(_models, current, default)
        ]
    _mp_snapshot = state._market_pause_snapshot()
    rendered = Template(template).render(
        cfg=ns, api_keys=api_keys, model_options=model_options,
        market_pause=_mp_snapshot,
        market_pause_status=status_text(state.market_pause, stale=_mp_snapshot["stale"]))
    return Response(
        content=rendered,
        media_type="text/html",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate, max-age=0"},
    )


def _coerce_risk_tier_mode(v: str) -> str:
    if v not in ("auto", "manual"):
        raise ValueError(f"must be 'auto' or 'manual', got {v!r}")
    return v


def _coerce_settings_payload(payload: dict, coercions: dict) -> dict:
    """Validates/coerces every COERCIONS-covered key in a /api/settings payload and
    returns the coerced values as a plain dict -- WITHOUT mutating anything itself
    (fixed 2026-08-09, GitHub #68). Extracted as its own pure function specifically so
    it's testable via this codebase's established AST-extraction technique (web/app.py
    can't be imported directly -- it builds a real DashboardState() at module import
    time). Raises ValueError on the first field that fails coercion, with nothing in
    the return dict for a payload that fails partway through -- the caller can then
    reject the whole save with confidence that NOTHING was ever applied, rather than
    the old behavior of mutating state.config field-by-field inside the same loop that
    could still raise partway through, which left every field processed before the bad
    one silently live while config/settings.yaml was never written and the user was
    told the save failed.

    A BLANK field is skipped rather than treated as a fatal error (fixed 2026-08-25,
    live incident -- a genuinely new COERCIONS entry, e.g. research.
    sma_crossover_lookback_days, was added to this dict and to the Settings page
    template ahead of config/settings.yaml actually having that key on a given
    install, since settings.yaml is deliberately never touched by the normal deploy
    path (see CLAUDE.md's "Deploy path"). The page rendered fine (Jinja2 silently
    prints a missing attribute as ""), but every settings save on that install then
    hit `int("")`/`float("")` on this one never-configured field and aborted the
    ENTIRE ~90-field payload with a 422 -- confirmed live via journalctl. This isn't
    limited to that one field or this one install: ANY newly-added numeric setting
    is blank on every existing install until its config/settings.yaml is manually
    updated, so this failure mode was really "add any new numeric setting, and every
    other install's Settings page stops saving anything at all until it's patched" --
    a real, recurring class of incident (AICryptoTrading's own _SETTINGS_FIELDS hit
    the identical shape on 2026-08-20). A blank field is skipped, not silently
    defaulted to anything -- its dotkey is absent from the result, so the caller
    leaves whatever value state.config/settings.yaml already has for it untouched;
    everything else in the payload still saves normally. A non-blank value that
    still fails to coerce (a real typo/malformed entry, not a missing-key gap) still
    raises and aborts the whole payload exactly as before -- this only widens
    tolerance for genuinely empty input, not for bad input."""
    # Dotkeys where an empty submitted value is a REAL, intentional value the user is
    # choosing to save -- not the "this install's settings.yaml never had this key" gap
    # the blank-skip below exists for. Currently just the R/R floor margin, whose own
    # coercion deliberately maps "" -> None ("unset = no limit"); blank-skipping it
    # would make that value unreachable from the Settings page. Add a key here ONLY
    # when blank genuinely means something for it. Deliberately a function-local, not a
    # module-level constant: this function is exec'd in an isolated namespace by the
    # project's AST-extraction test technique (web/app.py can't be imported), so a
    # module-level global it closed over would be a NameError there.
    blank_is_a_real_value = frozenset({
        "research.on_deck_rr_floor_margin",
    })
    coerced: dict = {}
    for dotkey, raw_val in payload.items():
        if dotkey not in coercions:
            continue
        # The blank-value skip runs BEFORE the coercion, for every field regardless of
        # its coercion type (fixed, GitHub #101). It used to live only inside the
        # except handler below, which meant it never fired for any coercion that
        # doesn't RAISE on blank input: str("") is just "", and "" == "true" is just
        # False. So every str-typed key (all 8 research.model_* dials,
        # research.auto_buy_cutoff_time, research.on_deck_entry_mode, trading.broker)
        # and every boolean silently wrote a blank/False into state.config AND
        # config/settings.yaml on any install whose settings.yaml was missing that key
        # -- a blank research.model_quick_scan would have become the model name used
        # for every real Claude call. Same intent as the original 2026-08-25 fix
        # above, just actually applied to the whole dict instead of the raising subset.
        if raw_val == "" and dotkey not in blank_is_a_real_value:
            logger.warning(
                "_coerce_settings_payload: skipping blank field %s "
                "(config/settings.yaml likely missing this key on this install)",
                dotkey)
            continue
        try:
            coerced[dotkey] = coercions[dotkey](raw_val)
        except (ValueError, TypeError) as e:
            # Retained as a safety net, not as the primary path: a key listed in
            # blank_is_a_real_value whose coercion nonetheless rejects blank should
            # degrade to "leave this one field alone" rather than 422 the entire
            # ~90-field save, which is the incident the 2026-08-25 fix exists for.
            if raw_val == "":
                logger.warning(
                    "_coerce_settings_payload: skipping blank field %s "
                    "(coercion rejected an intentionally-blank value)", dotkey)
                continue
            # A non-blank value that fails to coerce is a real typo/malformed entry and
            # still aborts the WHOLE payload (GitHub #68) -- the caller relies on
            # nothing having been applied when this raises.
            raise ValueError(f"Invalid value for {dotkey}: {e}")
    return coerced


@app.post("/api/settings")
async def save_settings(payload: dict):
    """Persist settings to settings.yaml and update live config."""
    import yaml

    config_path = Path("config/settings.yaml")
    # encoding= explicit (2026-09-01, full-codebase review) -- these were the last two
    # bare open() calls in this file, the exact variant CLAUDE.md's Windows rule names
    # as escaping the read_text/write_text AST test. settings.yaml is real UTF-8 (it
    # already contains "§"), so on the supported Windows dev box the locale cp1252
    # codec mis-decodes it today, and any character whose UTF-8 bytes include one of
    # cp1252's undefined bytes (a curly quote is enough) would 500 every settings save.
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    COERCIONS = {
        "take_profit.stop_loss_pct": float,
        "take_profit.t1_pct": float,
        "take_profit.t2_pct": float,
        "take_profit.t3_pct": float,
        "take_profit.final_tranche_trail_pct": float,
        "take_profit.dollar_target_enabled": lambda v: v == "true",
        "take_profit.dollar_target_amount": float,
        "take_profit.dollar_target_trail_pct": float,
        "portfolio.max_positions": int,
        "portfolio.initial_capital": float,
        "risk_tier.value": float,
        "risk_tier.mode": _coerce_risk_tier_mode,
        "risk_management.max_position_pct": float,
        "risk_management.starting_position_pct": float,
        "risk_management.min_cash_reserve_pct": float,
        "risk_management.daily_loss_limit_pct": float,
        "risk_management.max_loss_per_trade_pct": float,
        "risk_management.sector_concentration_enabled": lambda v: v == "true",
        "risk_management.max_sector_positions": int,
        "risk_management.drawdown_halt_pct": float,
        "risk_management.drawdown_defensive_pct": float,
        "risk_management.drawdown_exit_review_pct": float,
        # Market buy pause (2026-11-21). The two validators raise ValueError on an
        # out-of-range value, which aborts the whole save (_coerce_settings_payload).
        "risk_management.market_pause_enabled": lambda v: v == "true",
        "risk_management.market_pause_live_watch": lambda v: v == "true",
        "risk_management.market_pause_vix_level": coerce_vix_level,
        "risk_management.market_pause_spy_sma_days": coerce_sma_days,
        # Dip-buyer / short mirror pick order + exits, shared volume profile (2026-11-28).
        # Each coercer raises ValueError on a bad value, which aborts the whole save.
        "stress_dip.rank_by": sdip.coerce_rank_by,
        "short_mirror.rank_by": sdip.coerce_rank_by,
        "stress_dip.exit_mode": sdip.coerce_exit_mode,
        "short_mirror.exit_mode": sdip.coerce_exit_mode,
        "stress_dip.tighten_start_pct": sdip.coerce_tighten_start_pct,
        "stress_dip.tighten_every_pct": sdip.coerce_tighten_pct,
        "stress_dip.tighten_by_pct": sdip.coerce_tighten_pct,
        "stress_dip.tighten_floor_pct": sdip.coerce_tighten_pct,
        "stress_dip.tighten_min_move_pct": sdip.coerce_tighten_pct,
        "short_mirror.tighten_start_pct": sdip.coerce_tighten_start_pct,
        "short_mirror.tighten_every_pct": sdip.coerce_tighten_pct,
        "short_mirror.tighten_by_pct": sdip.coerce_tighten_pct,
        "short_mirror.tighten_floor_pct": sdip.coerce_tighten_pct,
        "short_mirror.tighten_min_move_pct": sdip.coerce_tighten_pct,
        "volume_profile.lookback_sessions": vprof.coerce_lookback,
        "volume_profile.rows": vprof.coerce_rows,
        "volume_profile.value_area_pct": vprof.coerce_value_area,
        # Strict long-term trend (2026-12-01): per-strategy switch, shared numbers.
        "stress_dip.strict_trend": lambda v: v == "true",
        "short_mirror.strict_trend": lambda v: v == "true",
        # Long-mode lock (2026-12-01).
        "short_mirror.long_mode_lock": lambda v: v == "true",
        "short_mirror.long_mode_lock_pct": smir.coerce_lock_pct,
        # The VIX-drop wait for new shorts (2026-12-19).
        "short_mirror.vix_drop_wait": lambda v: v == "true",
        "short_mirror.vix_drop_wait_points": smir.coerce_vix_drop_points,
        # Short-mode lock for the dip-buyer's longs (2026-12-18).
        "stress_dip.short_mode_lock": lambda v: v == "true",
        "stress_dip.short_mode_lock_pct": sdip.coerce_lock_pct,
        # The bot's own stop outside regular hours (2026-12-08).
        "short_mirror.after_hours_stop": lambda v: v == "true",
        "short_mirror.after_hours_limit_pct": ahs.coerce_pct,
        "short_mirror.after_hours_step_pct": ahs.coerce_pct,
        "short_mirror.after_hours_cap_pct": ahs.coerce_pct,
        "trend.period": sdip.coerce_trend_period,
        "trend.fast_period": sdip.coerce_trend_fast,
        "trend.slope_sessions": sdip.coerce_trend_slope,
        "risk_management.trailing_stop_enabled": lambda v: v == "true",
        "risk_management.trailing_stop_follow_tp_targets": lambda v: v == "true",
        "risk_management.protection_gap_alert_delay_seconds": int,
        "research.min_conviction_score": float,
        "research.on_deck_conviction_band": float,
        "research.on_deck_removal_conviction": float,
        "research.min_risk_reward_ratio": float,
        "research.on_deck_rr_floor_margin": lambda v: (float(v) if v not in ("", None) else None),
        "research.on_deck_rr_ceiling_margin": float,
        "research.stop_atr_min_mult": float,
        "research.stop_atr_max_mult": float,
        "research.reward_atr_max_mult": float,
        "research.on_deck_rr_conviction_step": float,
        "research.on_deck_rr_floor": float,
        "research.watchlist_size": int,
        "research.long_term_trend_years": int,
        "research.sma_crossover_lookback_days": int,
        "research.sma_crossover_max_age_days": int,
        "research.sma_near_crossover_threshold_pct": float,
        "research.on_deck_entry_mode": str,
        "research.on_deck_ai_entry_low_refresh_pct": float,
        "research.on_deck_ai_entry_arm_band_pct": float,
        "research.on_deck_retracement_pct": float,
        "research.on_deck_no_dip_pct_gain": float,
        "research.on_deck_recovery_retry_pct": float,
        "research.on_deck_max_dip_low_age_days": float,
        "research.on_deck_ai_stale_decline_block_days": int,
        "research.on_deck_block_breakout_pct": float,
        "research.ai_chosen_stop_tp_enabled": lambda v: v == "true",
        "research.ai_stop_loss_min_pct": float,
        "research.ai_stop_loss_max_pct": float,
        "research.midday_scan_enabled": lambda v: v == "true",
        "research.on_deck_up_ticks_needed": int,
        "research.on_deck_up_ratio_window": int,
        "research.on_deck_history_days": int,
        "research.on_deck_max_size": int,
        "research.on_deck_backfill_enabled": lambda v: v == "true",
        "research.on_deck_swap_margin": float,
        "research.on_deck_backfill_max_per_tick": int,
        "research.on_deck_backfill_rr_refresh_pct": float,
        "research.on_deck_backfill_retry_cooldown_minutes": int,
        "research.on_deck_above_gate_recheck_cooldown_minutes": int,
        "research.on_deck_backfill_above_gate_decline_cooldown_minutes": int,
        "research.wash_sale_cooldown_days": int,
        "research.on_deck_auto_deep_dive": lambda v: v == "true",
        "research.on_deck_auto_deep_dive_brief": lambda v: v == "true",
        "research.on_deck_auto_deep_dive_daily_cap": int,
        "research.position_deep_dive_enabled": lambda v: v == "true",
        "research.position_deep_dive_interval_hours": float,
        "research.auto_buy_cutoff_time": str,
        "research.position_monitor_enabled": lambda v: v == "true",
        "research.position_monitor_interval_minutes": int,
        "research.position_monitor_profitable_skip_pct": float,
        "research.position_monitor_event_proximity_pct": float,
        "research.position_monitor_event_cooldown_minutes": int,
        "research.position_monitor_loss_trigger_pct": float,
        "research.position_monitor_loss_retrigger_pct": float,
        "research.pre_open_batch_hours": float,
        "research.model_quick_scan": str,
        "research.model_deep_dive": str,
        "research.model_deeper_dive": str,
        "research.model_pre_open_scan": str,
        "research.model_position_monitor": str,
        "research.model_dip_entry": str,
        "research.model_periodic_deep_dive": str,
        "research.model_portfolio_health": str,
        "trading.paper_trading": lambda v: v == "true",
        "trading.broker": str,
        "trading.auto_execute": lambda v: v == "true",
        "dashboard.ticker_tape_crypto_count": int,
        "dashboard.chart_show_price": lambda v: v == "true",
        "dashboard.chart_show_gate": lambda v: v == "true",
        "dashboard.chart_show_targets": lambda v: v == "true",
        "dashboard.chart_show_highlow": lambda v: v == "true",
        "dashboard.chart_show_markers": lambda v: v == "true",
    }

    # Validate/coerce the WHOLE payload first, before mutating anything (fixed
    # 2026-08-09, GitHub #68) -- this used to write each field into raw/state.config
    # INSIDE the same loop that could still raise HTTPException(422) on a LATER field.
    # Since state.config is read live (not cached) by most of the real buy/sell
    # decision code throughout this file, a single bad field anywhere in the
    # ~82-setting page-wide payload used to leave every field processed before it
    # silently applied and live -- changing real gate thresholds mid-request -- while
    # the 422 response told the user the save failed and config/settings.yaml was never
    # written, with no record anywhere that anything had changed. Now nothing is
    # mutated until every field in the payload has already passed coercion.
    try:
        coerced_values = _coerce_settings_payload(payload, COERCIONS)
    except ValueError as e:
        from fastapi import HTTPException
        raise HTTPException(status_code=422, detail=str(e))

    # The scan-time lists are validated HERE, alongside the coercions and before any
    # mutation (2026-09-01, full-codebase review) -- they used to be parsed far below
    # inside `except Exception: pass`, so a malformed non-blank value was silently
    # dropped while the rest of the payload saved and the endpoint still returned
    # {"status": "ok"} naming the dropped key as saved. That contradicts this
    # endpoint's own documented rule (see _coerce_settings_payload: a non-blank value
    # that fails to coerce "aborts the WHOLE payload"). Shape is checked too: valid
    # JSON of the wrong type used to be written into settings.yaml unvalidated.
    _scan_time_updates: dict[str, list] = {}
    for _st_key, _st_name in (("research.scan_times", "scan_times"),
                              ("research.midday_scan_times", "midday_scan_times")):
        if _st_key not in payload or payload[_st_key] in ("", None):
            continue  # blank = "leave the configured value alone", as everywhere else
        try:
            _times_list = json.loads(payload[_st_key])
            if (not isinstance(_times_list, list)
                    or not all(isinstance(t, str) for t in _times_list)):
                raise ValueError("expected a JSON array of HH:MM strings")
            for _t in _times_list:
                datetime.strptime(_t, "%H:%M")
        except Exception as e:
            from fastapi import HTTPException
            raise HTTPException(
                status_code=422, detail=f"Invalid value for {_st_key}: {e}") from e
        _scan_time_updates[_st_name] = _times_list

    _risk_tier_anchors = state.config.get("risk_tier", {}).get("anchors", {})
    _current_tier_value = state.config.get("risk_tier", {}).get("value")
    _current_tier_mode = state.config.get("risk_tier", {}).get("mode", "auto")
    _new_tier_mode = coerced_values.get("risk_tier.mode", _current_tier_mode)

    if _new_tier_mode != _current_tier_mode:
        # The mode itself just changed -- this is the explicit action, so it always
        # applies regardless of whether risk_tier.value also happened to change.
        if _new_tier_mode == "manual":
            # Leaving auto mode must restore the program's real pre-tier settings,
            # never a hardcoded default (explicit owner direction) -- the anchors
            # ARE that real baseline.
            coerced_values = restore_anchors_to_settings(coerced_values, _risk_tier_anchors)
        else:
            # Entering auto mode applies whatever the dial is currently set to,
            # even if that value itself didn't change on this save.
            coerced_values = apply_risk_tier_to_settings(
                coerced_values, _risk_tier_anchors, current_tier_value=None,
            )
    elif _new_tier_mode == "auto" and "risk_tier.value" in coerced_values:
        coerced_values = apply_risk_tier_to_settings(
            coerced_values, _risk_tier_anchors, current_tier_value=_current_tier_value,
        )
    # else: mode is "manual" and unchanged -- the 8 factor fields are entirely
    # owner-controlled; never recomputed here regardless of risk_tier.value.

    # The _rm_map resync block below reads directly from `payload`, not
    # `coerced_values` -- write any freshly tier-computed/restored values back into
    # `payload` too so that block picks up the real numbers instead of whatever
    # stale value the browser's own (un-updated) form fields held at submit time.
    # See CLAUDE.md's "Risk-Tier Slider" section for the full incident this
    # avoids (found during implementation planning, not a live bug), and the
    # 2026-08-23 Auto/Manual mode addition for the overwrite-on-every-save fix.
    for _dotkey in RISK_TIER_DOTKEYS.values():
        if _dotkey in coerced_values:
            payload[_dotkey] = str(coerced_values[_dotkey])

    _mp_cfg_before = state._market_pause_cfg()
    for dotkey, value in coerced_values.items():
        section, key = dotkey.split(".", 1)
        raw.setdefault(section, {})[key] = value
        state.config.setdefault(section, {})[key] = value

    # Market buy pause (2026-11-21). A change to the rule itself (VIX level or SPY average
    # length) re-judges the newest close right away -- the one deliberate way the pause can
    # turn off without a new close, so the banner never describes a rule that no longer
    # exists. Re-enabling while the state is ON gets one log line (the flip itself was
    # silent while disabled). Any change re-broadcasts so the banner updates at once.
    _mp_cfg_after = state._market_pause_cfg()

    # Pick order (2026-11-28): re-sort the stored lists right away, so the next open's entries
    # (which fill in the stored order) use the order just chosen, not last evening's.
    for _sec, _side, _st_attr, _saver in (("stress_dip", "long", "_stress_dip_state", _save_stress_dip_state),
                                           ("short_mirror", "short", "_short_state", _save_short_mirror_state)):
        _rb = coerced_values.get(f"{_sec}.rank_by")
        _st = getattr(state, _st_attr, None)
        if _rb and isinstance(_st, dict) and _st.get("candidates") and (_st.get("rank_by") or "rsi2") != _rb:
            _st["candidates"] = sdip.rerank_dicts(list(_st["candidates"]), _rb, _side)
            _st["rank_by"] = _rb
            await asyncio.to_thread(_saver, dict(_st))
    if (_mp_cfg_after.vix_level, _mp_cfg_after.sma_days) != (_mp_cfg_before.vix_level, _mp_cfg_before.sma_days):
        asyncio.create_task(state._market_pause_close_check(force=True))
    if _mp_cfg_after.enabled and not _mp_cfg_before.enabled and state.market_pause.active:
        _mp_entry = state.add_ai_log("SYSTEM", "MARKET",
            f"Long/short switch on — SHORT MODE: {state.market_pause.reason}", "warning")
        await state.broadcast({"type": "ai_log", "entry": _mp_entry})
    if _mp_cfg_after != _mp_cfg_before:
        await state.broadcast({"type": "portfolio", "portfolio": state.get_portfolio_snapshot()})

    # Handle universe_indexes list (sent as JSON array from the frontend)
    if "research.universe_indexes" in payload:
        import json as _json_u
        try:
            indexes = _json_u.loads(payload["research.universe_indexes"])
            raw.setdefault("research", {})["universe_indexes"] = indexes
            state.config.setdefault("research", {})["universe_indexes"] = indexes
            STOCK_UNIVERSE[:] = await asyncio.to_thread(get_universe, indexes)
            logger.info("Universe rebuilt: %d stocks from %s", len(STOCK_UNIVERSE), indexes)
        except Exception as e:
            logger.warning("Failed to rebuild universe: %s", e)

    # Apply the scan-time lists validated up front (see the validation block above).
    for _st_name, _times_list in _scan_time_updates.items():
        raw.setdefault("research", {})[_st_name] = _times_list
        state.config.setdefault("research", {})[_st_name] = _times_list

    # Atomic, UTF-8 (2026-09-01) -- the old bare open(config_path, "w") truncated the
    # live settings file BEFORE yaml.dump ran, so a dump that raised partway (with
    # allow_unicode=True, any non-cp1252-encodable character does exactly that on
    # Windows) destroyed the settings.yaml this project documents as unreachable by
    # Apply Update and previously "destroyed live-tuned settings". Writing a temp file
    # and replacing means a failure anywhere leaves the existing file untouched.
    _cfg_tmp = config_path.with_name(f"{config_path.name}.{os.getpid()}.tmp")
    try:
        _cfg_tmp.write_text(
            yaml.dump(raw, default_flow_style=False, allow_unicode=True, sort_keys=False),
            encoding="utf-8")
        os.replace(_cfg_tmp, config_path)
    finally:
        _cfg_tmp.unlink(missing_ok=True)

    # Sync cached instance variables that aren't read from config dynamically.
    # Every numeric read below goes through _resync_num (2026-08-31, full-codebase
    # review) -- this block reads the RAW payload, and a blank submitted value
    # (the routine "settings.yaml on this install never had this key, so its form
    # field renders empty" case) used to hit a bare int("")/float("") and raise
    # AFTER settings.yaml and state.config were already written above: an HTTP 500
    # claiming the save failed while it had actually half-applied, with every
    # cached resync line after the raising one silently skipped -- the exact
    # partial-application state GitHub #68/#101 were fixed to eliminate,
    # reintroduced one block later. Blank means "leave the cached value alone,"
    # mirroring _coerce_settings_payload's own blank-skip rule.
    def _resync_num(key: str, cast):
        v = payload.get(key)
        if v is None or not str(v).strip():
            return None
        return cast(str(v).strip())

    _v = _resync_num("research.position_monitor_interval_minutes", int)
    if _v is not None:
        state.position_monitor_interval = _v
    _v = _resync_num("research.watchlist_size", int)
    if _v is not None:
        state.watchlist_manager.target_size = _v
    _v = _resync_num("research.weak_signal_threshold", int)
    if _v is not None:
        state.watchlist_manager.weak_threshold = _v
    _v = _resync_num("research.wash_sale_cooldown_days", int)
    if _v is not None:
        state.risk_manager.wash_sale_cooldown_days = _v
    if "research.scan_times" in payload:
        import json as _json2
        try:
            times_list = _json2.loads(payload["research.scan_times"])
            state.explicit_scan_times = sorted([
                dtime(int(t.split(":")[0]), int(t.split(":")[1]))
                for t in times_list if t
            ])
        except Exception:
            pass
    if "research.midday_scan_times" in payload:
        import json as _json_mds2
        try:
            times_list = _json_mds2.loads(payload["research.midday_scan_times"])
            state.midday_scan_times = sorted([
                dtime(int(t.split(":")[0]), int(t.split(":")[1]))
                for t in times_list if t
            ])
        except Exception:
            pass
    _v = _resync_num("research.pre_open_batch_hours", float)
    if _v is not None:
        from datetime import timedelta as _tdd, datetime as _dtm
        _open_dt = _dtm.combine(_dtm.today(), state.market_open)
        state.pre_open_batch_time = (_open_dt - _tdd(hours=_v)).time()
    _rm = state.risk_manager
    _rm_map = {
        "risk_management.drawdown_halt_pct":       ("drawdown_halt_pct",       100),
        "risk_management.drawdown_defensive_pct":  ("drawdown_defensive_pct",  100),
        "risk_management.drawdown_exit_review_pct":("drawdown_exit_review_pct",100),
        "risk_management.max_position_pct":        ("max_position_pct",        100),
        "risk_management.max_loss_per_trade_pct":  ("max_loss_per_trade_pct",  100),
        "risk_management.min_cash_reserve_pct":    ("min_cash_reserve_pct",    100),
        "risk_management.daily_loss_limit_pct":    ("daily_loss_limit_pct",    100),
        "risk_management.max_sector_positions":    ("max_sector_positions",      1),
    }
    for key, (attr, divisor) in _rm_map.items():
        _v = _resync_num(key, float)
        if _v is not None:
            setattr(_rm, attr, _v / divisor)
    _v = _resync_num("portfolio.max_positions", int)
    if _v is not None:
        _rm.max_positions = max(1, _v)
    # Explicit true/false only (2026-08-31) -- a blank/malformed value used to
    # silently set the cached attr False even though coercion skipped the field.
    if payload.get("risk_management.sector_concentration_enabled") in ("true", "false"):
        _rm.sector_concentration_enabled = (
            payload["risk_management.sector_concentration_enabled"] == "true"
        )
    _v = _resync_num("portfolio.initial_capital", float)
    if _v is not None:
        state.portfolio.initial_capital = _v
    # Explicit true/false only here too (2026-08-31) -- a blank value used to
    # coerce to paper=False, silently rebuilding the broker client against the
    # LIVE Alpaca endpoint on a save that never touched this field.
    if payload.get("trading.paper_trading") in ("true", "false"):
        paper = payload["trading.paper_trading"] == "true"
        broker = state.order_manager.broker
        if broker is not None:
            import alpaca_trade_api as _tradeapi
            _api_key  = os.getenv("ALPACA_API_KEY", "")
            _secret   = os.getenv("ALPACA_SECRET_KEY", "")
            _base_url = os.getenv("ALPACA_BASE_URL", "") or (
                "https://paper-api.alpaca.markets" if paper else "https://api.alpaca.markets"
            )
            broker.api = _tradeapi.REST(_api_key, _secret, _base_url, api_version="v2")
            # broker.paper follows the endpoint actually in use, not the config
            # flag alone (2026-08-31, full-codebase review) -- ALPACA_BASE_URL
            # from the env wins the URL choice above, so the flag that stamps
            # is_paper on every logged trade must be derived from the real URL or
            # a live account gets stamped paper (and excluded from the tax
            # report) whenever the two disagree. See AlpacaBroker.connect()'s
            # matching reconcile.
            _effective_paper = "paper-api.alpaca.markets" in _base_url
            if _effective_paper != paper:
                logger.warning(
                    "trading.paper_trading=%s contradicts the Alpaca endpoint actually "
                    "in use (%s) — trusting the endpoint: paper=%s",
                    paper, _base_url, _effective_paper)
            broker.paper = _effective_paper

    # _enforce_on_deck_cap otherwise only runs at the end of a pre-open scan or once at
    # startup (2026-07-19 gap, caught live: lowering on_deck_max_size via Settings updated
    # state.config immediately but the already-over-cap list just sat there untrimmed until
    # the next scan/restart). Trim right away if this save actually touched the cap, rather
    # than making the change wait for a scan that might be many hours off.
    if "research.on_deck_max_size" in payload:
        max_size = state.config["research"].get("on_deck_max_size", 0)
        current = len(state.near_miss_candidates)
        if max_size and current > max_size:
            trimmed = await state._enforce_on_deck_cap("SETTINGS")
            if trimmed:
                # No dedicated WS push here -- matches the existing pre-open-scan/startup
                # call sites, which also don't broadcast a trim; the dashboard's own 60s
                # fetchNearMiss() poll picks up the shorter list on its own next cycle.
                asyncio.create_task(
                    asyncio.to_thread(_save_on_deck_cache, dict(state.near_miss_candidates)))
        elif max_size and current < max_size:
            # Raising the cap has no way to conjure brand-new candidates -- that needs a
            # real scan -- but On Shore usually has a ready supply already (see
            # _refill_on_deck_from_shore's docstring). Caught live (2026-07-19): without
            # this, raising the cap back up did nothing until the next scan/restart, which
            # read as "the setting doesn't work" even though the lower-cap direction (the
            # trim above) worked immediately.
            restored = await state._refill_on_deck_from_shore(max_size - current, "SETTINGS")
            if restored:
                asyncio.create_task(
                    asyncio.to_thread(_save_on_deck_cache, dict(state.near_miss_candidates)))

    # 2026-08-30, GitHub #107 -- switching Risk Tier Mode (Auto<->Manual) only ever
    # toggled disabled/CSS lock state on the 11 tier-controlled fields; it never
    # rewrote their displayed .value to the real post-coercion value (the restored
    # anchor on Auto->Manual, or the tier-computed number on Manual->Auto). This
    # response previously carried no data the frontend could self-correct from at
    # all -- saveSettings()'s success handler trusted whatever stale value was
    # already sitting in each <input>, so an unrelated later save would resubmit
    # that stale number and silently overwrite the just-applied real one (the same
    # class of override-drift incident the 2026-08-23 backend-only fix closed for
    # the config file, but never for the page's own displayed state). Returns the
    # real, authoritative current value for all 11 fields from state.config
    # (already updated above) on EVERY save, not just one that happened to touch
    # them -- the frontend can then always resync regardless of what this specific
    # payload changed.
    risk_tier_values = {}
    for _dotkey in RISK_TIER_DOTKEYS.values():
        _section, _key = _dotkey.split(".", 1)
        if _key in state.config.get(_section, {}):
            risk_tier_values[_dotkey] = state.config[_section][_key]

    return {"status": "ok", "saved": list(payload.keys()), "risk_tier_values": risk_tier_values}


@app.get("/api/stocks")
async def get_stocks():
    return await state.watchlist_manager.get_active()


@app.get("/api/portfolio")
async def get_portfolio():
    return state.get_portfolio_snapshot()


@app.get("/api/signals")
async def get_signals():
    return state.active_signals


@app.get("/api/ticker-signals")
async def get_ticker_signals():
    return state.ticker_signals


@app.get("/api/reports")
async def get_reports():
    out = []
    for ticker, report in state.research_engine.reports.items():
        out.append({
            "ticker": report.ticker,
            "company_name": report.company_name,
            "signal": report.signal.value,
            "conviction": report.conviction_score,
            "risk_level": report.risk_level.value,
            "entry_price": round(report.entry_price, 2),
            "stop_loss": round(report.stop_loss, 2),
            "take_profit_targets": [round(t, 2) for t in report.take_profit_targets],
            "thesis": report.thesis,
            "reasoning": report.reasoning,
            "fundamental_summary": report.fundamental_summary,
            "insider_summary": report.insider_summary,
            "news_summary": report.news_summary,
            "competitive_summary": report.competitive_summary,
            "risk_factors": report.risk_factors,
            "generated_at": report.generated_at.isoformat(),
        })
    return out


@app.post("/api/trigger-batch-scan")
async def trigger_batch_scan():
    """Manually kick off the full pre-open-style universe scan -- both the fresh-install
    banner's "Run Scan Now" button and the main dashboard's "Full Scan" button (renamed
    from "Scan Now" 2026-08-03, which used to only re-vet existing On Deck candidates)
    call this same endpoint. Guarded by _full_scan_in_progress so a second click can't
    launch a duplicate, wastefully concurrent full universe scan. Also checks
    _midday_rescan_in_progress (2026-08-03, owner request, after a real live overlap
    hit twice in one day) -- both hit the same universe/Claude API and, confirmed via
    real logs, exhausted NewsAPI's free-tier rate limit between the two."""
    # One shared check across all three scan paths (2026-09-01) -- see _scan_conflict.
    _conflict = state._scan_conflict()
    if _conflict:
        return {"status": "already_running",
                "message": f"{_conflict} — try again once it completes"}
    state._full_scan_in_progress = True
    asyncio.create_task(state._run_full_scan_on_demand())
    return {"status": "started", "message": "Full scan launched — watch AI Research Engine for progress"}


@app.post("/api/trigger-midday-rescan")
async def trigger_midday_rescan():
    """Manually kick off a mid-day re-scan pass, independent of the scheduled
    10:30/13:30 ET times -- exists so the feature can be tried on demand right after
    deploy without waiting for the next scheduled slot. Respects the same
    _midday_rescan_in_progress guard the scheduled firing check uses (2026-07-31
    incident fix) -- refuses to start a second concurrent scan rather than silently
    duplicating real Claude spend against an already-running one. Also checks
    _full_scan_in_progress (2026-08-03, owner request, after a real live overlap with
    the manual "Full Scan" button hit twice in one day)."""
    # One shared check across all three scan paths (2026-09-01) -- see _scan_conflict.
    _conflict = state._scan_conflict()
    if _conflict:
        return {"status": "already_running",
                "message": f"{_conflict} — try again once it completes"}
    state._midday_rescan_in_progress = True
    asyncio.create_task(state._run_midday_rescan("MANUAL"))
    return {"status": "started", "message": "Mid-day re-scan launched — watch AI Research Engine for progress"}


@app.post("/api/trigger-daily-report")
async def trigger_daily_report():
    """Manually generate today's recap (normally fires automatically shortly after market close)."""
    asyncio.create_task(state._generate_daily_report())
    return {"status": "started", "message": "Daily report generating — watch AI Research Engine / ntfy for the result"}


@app.get("/api/research-reports")
async def get_research_reports():
    """Bulk research_reports fetch — moved out of the WS init payload (2026-07-13) since
    it had grown to several MB and was delaying every page load by multiple seconds.
    Frontend fetches this lazily after init instead."""
    return state.research_reports


@app.get("/api/deep-dive-reports")
async def get_deep_dive_reports():
    """Bulk deep_dive_reports fetch — moved out of the WS init payload (2026-09-01,
    full-codebase review) for exactly the reason research_reports was in 2026-07-13,
    and on the same lazy-fetch pattern GitHub #149 later gave that endpoint.

    This dict only ever grows (every auto deep dive on On Deck entry plus every manual
    one adds an entry; the only two removal paths are narrow), and it was already
    809,864 bytes on the dev box. get_init_payload is served both on every fresh
    WebSocket connection AND by /api/dashboard-poll, which the disconnect fallback hits
    every 10 seconds — so a client riding out an outage paid a ~1MB jsonable_encoder +
    JSON render on the event loop, six times a minute, for data that changes a few
    times a day, and the cost grew every week the system ran."""
    return state.deep_dive_reports


@app.get("/api/ticker-tape-config")
async def get_ticker_tape_config():
    """Crypto symbol count for the TradingView ticker tape strip — read fresh from
    state.config each call (already updated in-memory by /api/settings, no restart needed)
    so the dashboard picks up a changed count on its next page load or periodic refresh."""
    count = state.config.get("dashboard", {}).get("ticker_tape_crypto_count", 5)
    return {"crypto_count": max(0, min(5, int(count)))}


@app.get("/api/short-mirror")
async def short_mirror_status():
    """Short Mirror (2026-11-27): short mode's candidates, statuses and open shorts."""
    return state.short_mirror_snapshot()


@app.get("/api/stress-dip")
async def stress_dip_status():
    """The Stress Dip-Buyer's state (2026-11-26): the latest evening's ranked candidates,
    VIX, which positions it owns, and whether the old On Deck pipeline is on."""
    return state.stress_dip_snapshot()


@app.get("/api/market-chart")
async def market_chart():
    """The dashboard's SPY/VIX graph (2026-11-21, owner request: "a graph instead with both on
    it"): about a year of daily SPY, its N-day average, VIX, and the days both pause conditions
    held at the close -- from the market pause's own close check, so it costs no extra fetch.
    Spec: docs/superpowers/specs/2026-11-21-market-chart-panel-design.md."""
    return state._market_chart_payload()


@app.get("/api/chart-display-config")
async def get_chart_display_config():
    """Which optional overlays the On Deck R/R chart draws (price trace, gate line, target
    lines, high/low labels, per-point markers) — user-toggleable checkboxes on the Settings
    page (2026-07-18), so a stock's chart can be decluttered without touching the underlying
    data. Read fresh from state.config each call, same pattern as /api/ticker-tape-config."""
    d = state.config.get("dashboard", {})
    return {
        "price": d.get("chart_show_price", True),
        "gate": d.get("chart_show_gate", True),
        "targets": d.get("chart_show_targets", True),
        "highlow": d.get("chart_show_highlow", True),
        "markers": d.get("chart_show_markers", True),
    }


@app.get("/api/conviction-gate-config")
async def get_conviction_gate_config():
    """Real-time min_conviction_score + on_deck_rr_floor_margin, for the dashboard's On Deck/
    On Shore card coloring — read fresh from state.config each call so the JS color thresholds
    can never drift out of sync with the live settings again (previously a hardcoded JS
    constant, _MIN_CONVICTION_GATE, that needed a manual re-sync every time this setting
    changed — bit us twice on 2026-07-21). Same fetch-once-on-load pattern as
    /api/ticker-tape-config and /api/chart-display-config."""
    return {
        "min_conviction_score": state.config.get("research", {}).get(
            "min_conviction_score", 7.0
        ),
        "on_deck_rr_floor_margin": state.config.get("research", {}).get(
            "on_deck_rr_floor_margin"
        ),
    }


@app.get("/api/risk-tier-preview")
async def risk_tier_preview(value: float):
    """Read-only -- computes what the 11 real risk-tier factors WOULD become at the
    given tier value, without saving anything. Backs the Settings page's live preview
    table (owner: "i would know more about the risk" -- see
    docs/superpowers/specs/2026-08-21-risk-tier-design.md), so there's no surprise
    between moving the slider and clicking Save."""
    anchors = state.config.get("risk_tier", {}).get("anchors", {})
    computed = compute_risk_tier_settings(value, anchors)
    return {"label": risk_tier_label(value), **computed}


_VERSION_FILE_PATH = str(Path(__file__).resolve().parent.parent / "VERSION")


@app.get("/api/update-status")
async def get_update_status():
    """Compares this install's local VERSION against the latest release on
    the distribution repo (update.releases_repo in config) — no credential
    needed, since that repo is public. The frontend polls this endpoint
    periodically (2026-08-12, owner: "if i have to refresh to get it thats
    a problem" — was fetch-once-on-load only) so the badge can appear on an
    already-open dashboard without a manual reload. The real GitHub lookup
    itself is cached for update.check_interval_minutes (default 60) via
    state._update_status_cache — frequent client polling hits this cheap
    local endpoint, not GitHub, keeping this well under GitHub's
    60-req/hour-per-IP unauthenticated limit even with several tabs/devices
    open at once. A fetch failure degrades to the last good cached result if
    one exists, or to 'no update info available' on the very first call —
    this endpoint must never break the dashboard's own load."""
    current = read_local_version(_VERSION_FILE_PATH) or "v0.0.0"
    repo = state.config.get("update", {}).get("releases_repo", "")
    market_open = state._is_market_open()

    if not repo:
        return {
            "current": current,
            "latest": None,
            "available": False,
            "notes": "",
            "severity": "routine",
            "market_open": market_open,
        }

    check_interval = timedelta(
        minutes=state.config.get("update", {}).get("check_interval_minutes", 60)
    )
    cache_is_fresh = (
        state._update_status_cache is not None
        and state._update_status_cache_time is not None
        and datetime.now() - state._update_status_cache_time < check_interval
    )
    if not cache_is_fresh:
        try:
            # to_thread (2026-08-31, full-codebase review) -- this is a real
            # requests.get(timeout=10) to GitHub; run sync on the event loop it
            # froze every trading loop (stop-loss checks included) for up to 10s
            # on every cache expiry (live interval: 2 minutes) whenever GitHub
            # was slow.
            state._update_status_cache = await asyncio.to_thread(fetch_latest_release, repo)
            state._update_status_cache_time = datetime.now()
        except Exception:
            pass  # keep serving the last known-good cached release, if any

    release = state._update_status_cache
    if release is None:
        return {
            "current": current,
            "latest": None,
            "available": False,
            "notes": "",
            "severity": "routine",
            "market_open": market_open,
        }

    # is_newer guarded the same way the fetch above is (fixed, GitHub #129) -- an
    # unparseable tag (a '-rc1'/'-hotfix' suffix on the release tag, or on this
    # install's own VERSION file) used to raise straight out of this endpoint, 500ing
    # every 60s poll from every open dashboard tab until the tag was fixed by hand.
    # Degrading to "no update available" keeps the badge quiet instead of breaking it,
    # matching this endpoint's own stated rule: it must never break the dashboard.
    try:
        available = is_newer(current, release["tag_name"])
    except Exception:
        logger.warning("Could not compare version %s against release tag %s",
                       current, release.get("tag_name"))
        available = False

    return {
        "current": current,
        "latest": release["tag_name"],
        "available": available,
        "notes": release["notes"],
        "severity": release["severity"],
        "market_open": market_open,
    }


_ABOUT_NAME = "Hilton's AITrading"
_ABOUT_DESCRIPTION = (
    "AI-powered research and autonomous trading for long-only U.S. equities. "
    "Claude continuously screens the S&P 500/400/600 universe, tracks qualifying "
    "setups on an On Deck watchlist, and buys automatically once conviction, "
    "risk/reward, and a confirmed technical trigger all align — with a graduated "
    "trailing stop protecting every position from entry to exit."
)


@app.get("/api/about")
async def get_about():
    """Backs the About panel (2026-08-20, owner request — "i see no update
    buttons" led to "maybe i need an about button... so i know what version
    we are running"). Deliberately reuses fetch_recent_releases against the
    same releases_repo Apply Update already reads from, rather than
    authoring/maintaining a separate changelog — the real release notes
    already exist the moment a release is cut. No caching (unlike
    /api/update-status above): this is a manual, user-initiated, low-
    frequency action, not something polled every 60s from an open tab, so
    the request-volume concern that caching exists for there doesn't apply
    here. Degrades to an empty release list (never raises) if the releases
    repo is unreachable, same fail-open philosophy as the update-status
    endpoint — a GitHub hiccup should never break this panel from at least
    showing the current version."""
    current = read_local_version(_VERSION_FILE_PATH) or "v0.0.0"
    repo = state.config.get("update", {}).get("releases_repo", "")
    releases: list[dict] = []
    if repo:
        try:
            # to_thread (2026-08-31) -- same sync-GitHub-fetch-on-the-event-loop
            # fix as /api/update-status above.
            releases = await asyncio.to_thread(fetch_recent_releases, repo, limit=15)
        except Exception:
            pass
    return {
        "name": _ABOUT_NAME,
        "description": _ABOUT_DESCRIPTION,
        "current_version": current,
        "releases": releases,
    }


@app.get("/api/ai-cost-today")
async def get_ai_cost_today():
    """Backs the dashboard's live AI-cost widget (2026-08-26, owner request after
    a real $18/day cost shock: "also dont forget the visual ai cost on each
    server... add a estimate daily amount too"). Reads
    state.research_engine.cost_tracker's own already-running in-memory summary —
    every real Claude call anywhere in this process (the sequential/direct path
    via a transparent client wrapper, the Batch API path via fetch_batch_results'
    own explicit recording) is already tracked as it happens, so this endpoint is
    a cheap, zero-network-call read, safe to poll frequently. See
    src/research/ai_cost_tracker.py's own module docstring for the pricing basis
    and its "this is an ESTIMATE, not real billing" caveat."""
    model = state.config.get("research", {}).get("model_quick_scan", "claude-haiku-4-5")
    return state.research_engine.cost_tracker.summary(model_for_estimate=model)


@app.get("/api/ai-cost-history")
async def get_ai_cost_history():
    """Backs the AI-cost header badge's click-through history popup (2026-08-27,
    owner request right after the widget above shipped: "click AI-cost badge ->
    day-by-day cost history"). Every already-settled day, most-recent-first, via
    AICostTracker.history() -- today itself is never included here since it
    hasn't settled yet (the badge itself already shows today's live running
    total). No retention window/cap, matching this codebase's own Day/Week P/L
    history endpoints."""
    model = state.config.get("research", {}).get("model_quick_scan", "claude-haiku-4-5")
    return {"days": state.research_engine.cost_tracker.history(model_for_estimate=model)}


_INSTALL_ROOT = str(Path(__file__).resolve().parent.parent)


def _restart_service_after_delay():
    """Runs in a background thread so the HTTP response for the apply
    request can reach the client before the service (and this very
    process) restarts."""
    time.sleep(2)
    subprocess.run(["systemctl", "restart", "aitrading"], check=False)


@app.post("/api/apply-update")
async def apply_update():
    """Manually-triggered only — never called automatically. Downloads the
    latest release, replaces only is_path_updatable()-allowed paths,
    reinstalls dependencies if requirements.txt changed, updates VERSION,
    and restarts. No automatic rollback in v1 (see the design spec's Error
    Handling section) — a download/extract failure aborts before touching
    the live install at all; a pip install failure aborts before
    restarting, so a bad release never leaves the service down from this
    endpoint's own actions.

    Guarded by _apply_update_in_progress (2026-08-12, owner concern: "someone
    would push the button again") — the frontend already disables the button
    it was clicked from, but closing and reopening the update panel rebuilds
    a fresh, un-disabled one with no memory of an apply already running.
    Same in-progress-flag pattern as _full_scan_in_progress
    (/api/trigger-batch-scan)."""
    if state._apply_update_in_progress:
        return {"status": "already_applying",
                "detail": "An update is already being applied — wait for it to finish."}
    state._apply_update_in_progress = True
    try:
        repo = state.config.get("update", {}).get("releases_repo", "")
        if not repo:
            return {"status": "error", "detail": "update.releases_repo not configured"}

        try:
            release = await asyncio.to_thread(fetch_latest_release, repo)
        except Exception as exc:
            return {"status": "error", "detail": f"could not fetch latest release: {exc}"}

        with tempfile.TemporaryDirectory() as tmp_dir:
            archive_path = str(Path(tmp_dir) / "release.tar.gz")
            try:
                # Every blocking step below runs via to_thread (2026-08-31,
                # full-codebase review) -- this endpoint used to run a sync
                # 60s-timeout download, archive extraction, file copies, and an
                # unbounded pip install directly on the event loop, freezing
                # position_update_loop's stop-loss enforcement, fill handling,
                # and every WebSocket for the whole duration (applying during
                # market hours is deliberately warn-but-allow, so that freeze
                # was reachable mid-trading-day).
                response = await asyncio.to_thread(
                    requests.get, release["download_url"], timeout=60)
                response.raise_for_status()
                await asyncio.to_thread(Path(archive_path).write_bytes, response.content)
            except Exception as exc:
                return {"status": "error", "detail": f"could not download release archive: {exc}"}

            try:
                extract_dir = str(Path(tmp_dir) / "extracted")
                Path(extract_dir).mkdir()
                extracted_root = await asyncio.to_thread(
                    extract_release_archive, archive_path, extract_dir)
            except Exception as exc:
                return {"status": "error", "detail": f"could not extract release archive: {exc}"}

            old_requirements_path = Path(_INSTALL_ROOT) / "requirements.txt"
            old_requirements = (
                old_requirements_path.read_text(encoding="utf-8") if old_requirements_path.exists() else ""
            )
            new_requirements_path = Path(extracted_root) / "requirements.txt"
            new_requirements = (
                new_requirements_path.read_text(encoding="utf-8") if new_requirements_path.exists() else old_requirements
            )
            needs_pip_install = requirements_changed(old_requirements, new_requirements)

            # Dependencies FIRST, against the extracted archive's own requirements.txt,
            # and only then overwrite the live install (fixed, GitHub #126). The copy
            # used to run unconditionally and pip afterward, so a failed install left
            # the new src/web/scripts already on disk against the still-old dependencies
            # -- harmless to the running process (old code is already in memory) but a
            # live outage waiting for the next unrelated restart (the weekly
            # renew_cert.sh cron, a crash, /api/restart). Installing from extracted_root
            # means an aborted apply never touches the live install root at all, which
            # is the same guarantee the download/extract failures above already give.
            # cwd=extracted_root so any relative reference inside that requirements.txt
            # resolves against the new tree, not the old one.
            if needs_pip_install:
                pip_result = await asyncio.to_thread(
                    subprocess.run,
                    [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
                    cwd=extracted_root,
                    capture_output=True,
                    text=True,
                )
                if pip_result.returncode != 0:
                    return {
                        "status": "error",
                        "detail": "pip install failed — live install left untouched, "
                                  f"service NOT restarted: {pip_result.stderr}",
                    }

            await asyncio.to_thread(copy_updatable_files, extracted_root, _INSTALL_ROOT)

            write_local_version(_VERSION_FILE_PATH, release["tag_name"])

        threading.Thread(target=_restart_service_after_delay, daemon=True).start()

        return {"status": "applying", "target_version": release["tag_name"]}
    finally:
        state._apply_update_in_progress = False


def _chart_price_history(nm: dict) -> list:
    """Price series used for chart display only — real price_history whenever it has
    enough points to plot, otherwise falls back to _debug_price_history if present. Real
    data always wins the moment it exists (>=2 points), so this self-resolves the instant
    near_miss_monitor_loop appends genuine ticks — no cleanup needed once the market opens.
    _debug_price_history is written only by /api/debug/seed-on-deck-chart and is never read
    by near_miss_monitor_loop's promotion logic (window_low / recovery-check), which uses
    nm["price_history"] directly — so seeded chart-preview data can never influence a real
    buy/sell decision, only what these two display endpoints return."""
    real = nm.get("price_history", [])
    if len(real) >= 2:
        return real
    return nm.get("_debug_price_history", []) or real


def _windowed_price_history(nm: dict, history_days: int) -> list[tuple[float, float]]:
    """Chart price history trimmed to the last history_days -- shared cutoff logic used by
    _windowed_dip (below) and by remove_on_deck_candidate's reference-peak capture
    (2026-07-29, BRO fix -- see _recent_window_high's docstring)."""
    now_ts = datetime.now().timestamp()
    cutoff = now_ts - history_days * 86400
    return [p for p in _chart_price_history(nm) if p[0] >= cutoff]


def _windowed_dip(nm: dict, retracement_pct: float, history_days: int) -> dict | None:
    """dip_summary() computed over the SAME windowed slice near_miss_monitor_loop's actual
    buy-trigger check uses — real bug found live (2026-07-18): the display endpoints below
    were calling dip_summary() on the full, now-permanently-kept _chart_price_history(nm)
    (see the 'keep it all' change earlier the same day), so the displayed dip/retracement
    line could reference a low from well outside the configured on_deck_history_days window
    (caught directly: WMB's displayed low was dated over a month back, 39 days, against a
    30-day window) — showing a target line that didn't match what was actually deciding the
    buy. The R/R curve/sparkline itself is correctly still drawn from the FULL history (that
    part of "keep it all" was intentional and correct); only the dip/target-line calculation
    needed to stay windowed to agree with the real trigger logic."""
    return dip_summary(_windowed_price_history(nm, history_days), retracement_pct)


def _recent_window_high(price_history: list[tuple[float, float]]) -> float | None:
    """The highest close anywhere in a windowed price-history slice (2026-07-29, BRO
    incident) -- the reference peak a manually-removed On Deck ticker must clear before
    _check_price_based_unblocks restores its eligibility. Deliberately NOT dip_summary's
    "peak" field: that peak is measured strictly BEFORE the tracked low, which for a
    STALE low (the exact situation this feature exists for -- "AI declined this entry"
    fires specifically when the low is old and mostly recovered from already) can sit
    right at the edge of the history window, leaving almost no real data before it. Real
    incident: BRO's dip had a 29.2-day-old low, and its own dip_summary peak came back
    $63.95 -- a stale, artifact-of-the-window-boundary value -- while BRO was already
    trading at ~$74.6, comfortably ABOVE that "peak" from the moment the block was set.
    _price_clears_block_breakout cleared on the very next tick (~60s later), auto-
    restoring a ticker the user had just explicitly removed, then it got backfilled and
    AI-declined again -- a real, wasteful loop, not a rare edge case, since a stale-dip
    decline is BY DEFINITION the scenario this feature runs against. Taking the max close
    over the whole window instead (not just before some low) directly answers "has this
    stock made a genuinely new high recently" regardless of where any dip's low sits."""
    if not price_history:
        return None
    return max(p[1] for p in price_history)


@app.get("/api/near-miss")
async def get_near_miss():
    """Near-miss candidates — BUY-signal, conviction-qualified stocks rejected at pre-open
    only for R/R, currently being monitored (free, no Claude) for a price recovery + confirmed
    uptick. Fetched lazily by the dashboard, same pattern as /api/research-reports.

    Includes a compact rr_sparkline (R/R values only, downsampled — see
    src.research.rr_curve.rr_sparkline) for each candidate's card-level chart. The full
    price_history stays internal-only; a whole trading day of 60s samples would bloat this
    list payload, so only the derived, capped series is exposed here — the uncapped version
    is available per-ticker via /api/near-miss/{ticker}/history for the detail-view chart.

    Also includes "dip" (see src.research.rr_curve.dip_summary) — the same peak/low/depth
    numbers that actually decide the buy trigger in "retracement" mode, added 2026-07-18 so
    the card can show a plain-English "here's what's happening" line instead of just the raw
    R/R chart. None when there's no measurable dip yet (e.g. a brand-new candidate).

    "entry_mode" echoes the current research.on_deck_entry_mode setting. "dip_target_rr" and
    "ai_entry_target_rr" convert each mode's target PRICE into its equivalent point on the R/R
    axis (via rr_at_price — the same formula the chart itself plots), so the frontend can draw
    a dashed target line directly on the R/R sparkline instead of needing a second, separate
    price chart. Both are included regardless of which mode is active — a deliberate choice
    (2026-07-18) so a user running "ai" mode can still see how the AI's recommended entry
    compares to the flat retracement percentage over time, and vice versa. ai_entry_target_rr
    is None whenever there's no CURRENT AI recommendation (never computed yet, or stale
    against a new deeper low since it was computed) — same "don't show a stale number" rule
    the buy-trigger check itself follows.
    """
    default_stop_pct = state.config["take_profit"]["stop_loss_pct"]
    retracement_pct = state.config["research"].get("on_deck_retracement_pct", 20.0)
    entry_mode = state.config["research"].get("on_deck_entry_mode", "ai")
    history_days = state.config["research"].get("on_deck_history_days", 30)
    base_rr = state.config["research"]["min_risk_reward_ratio"]
    min_conviction = state.config["research"]["min_conviction_score"]
    rr_step = state.config["research"].get("on_deck_rr_conviction_step", 0.1)
    rr_floor = state.config["research"].get("on_deck_rr_floor", 1.5)
    stop_atr_min = state.config["research"].get("stop_atr_min_mult", 1.0)
    reward_atr_max = state.config["research"].get("reward_atr_max_mult", 6.0)
    result = {}
    for ticker, nm in state.near_miss_candidates.items():
        fair_value = nm.get("fair_value_estimate", 0.0)
        # Per-candidate stop % (2026-07-18), not the global default — see near_miss_monitor_
        # loop's matching comment. Keeps the chart's R/R in sync with the badge's, both now
        # reflecting the same stock-specific stop Claude actually recommended (and the real
        # order would actually place), not one flat percentage applied to every stock.
        stop_loss_pct = nm.get("stop_loss_pct", default_stop_pct)
        # Volatility-bounded, matching every live gate (2026-09-01) -- see _rr_bound.
        _bound = _rr_bound(nm.get("atr_pct", 0.0) or 0.0, stop_atr_min, reward_atr_max)
        dip = _windowed_dip(nm, retracement_pct, history_days)
        dip_target_rr = rr_at_price(
            dip["retracement_target"], fair_value, stop_loss_pct, _bound) if dip else None
        ai_entry_target_rr = None
        if (dip is not None and nm.get("ai_entry_price") is not None
                and nm.get("ai_entry_low_ref") == dip["low"]):
            ai_entry_target_rr = rr_at_price(
                nm["ai_entry_price"], fair_value, stop_loss_pct, _bound)
        # required_rr (2026-07-18): this candidate's own conviction-scaled threshold, falling
        # back to computing it fresh for any candidate created before the field existed.
        required_rr = nm.get("required_rr")
        if required_rr is None:
            required_rr = _required_rr(nm.get("conviction_score", min_conviction), min_conviction, base_rr, rr_step, rr_floor)
        result[ticker] = {
            **{k: v for k, v in nm.items() if k not in ("price_history", "_debug_price_history")},
            "rr_sparkline": rr_sparkline(
                _chart_price_history(nm), fair_value, stop_loss_pct, bound=_bound),
            "price_sparkline": price_sparkline(_chart_price_history(nm)),
            "dip": dip,
            "dip_target_rr": dip_target_rr,
            "ai_entry_target_rr": ai_entry_target_rr,
            "required_rr": required_rr,
            "entry_mode": entry_mode,
        }
    return result


@app.get("/api/today-scan-rejects")
async def get_today_scan_rejects():
    """"Today's Scan" tab (2026-07-19) — stocks that cleared quick_screen and got a real
    analysis via the pre-open Phase 2 universe scan TODAY, but didn't qualify for On Deck
    (conviction/signal/population-floor gate). Distinct from every other reason a
    research_reports entry might carry today's date (persist-check re-vet of an existing
    candidate, an hourly position-monitor re-check, a manual Scan Now or Deep Dive) via the
    "source": "universe_scan" tag Phase 2's _persist_report sets — see that call site for
    why a plain date check alone isn't enough to distinguish these.

    Computes rr/required_rr fresh here (not stored — these reports never went through
    _build_on_deck_entry/_passes_on_deck_rr_gate since they were rejected before reaching
    that step) so the tab can sort by the same tiered (is_buy_eligible, composite_score)
    key used for ranking everywhere else in the app (see _on_deck_ranking_key — fixed
    2026-08-12, this endpoint originally sorted by the flat composite score alone, which
    let a non-buy-eligible candidate with an inflated R/R outlier top the list ahead of
    genuinely strong ones; see docs/CLAUDE_HISTORY.md's 2026-08-12 COTY entry).

    R/R uses a LIVE price (2026-07-19 follow-up), not the frozen entry_price from whenever
    this morning's scan happened to analyze this ticker — same free (yfinance, no Claude)
    trick near_miss_monitor_loop already uses for On Deck: derive this stock's own stop % from
    Claude's original entry/stop recommendation, then apply that % to the CURRENT price to get
    a trailing stop, rather than using the original absolute stop_loss forever (which would
    make R/R blow up or go negative for the wrong reason as price moves away from this
    morning's entry point). Conviction/fair_value/thesis stay frozen either way — only the
    price side of R/R is live. Fetched fresh on every request (no scheduled background loop),
    so this is only ever as expensive as someone actually opening the tab, and always
    reflects the current price the moment they do.

    A ticker kicked off On Deck (conviction drop, over-cap trim) reappears here immediately
    via _mark_universe_reject — see that method's docstring. A ticker the user manually
    removed via the On Deck card's X button is explicitly excluded instead (on_deck_blocked
    check below) — that's a deliberate "don't show me this" judgment call, not a quality
    verdict, and should stay off both lists for as long as its block lasts."""
    today_str = state._now_et().strftime("%Y-%m-%d")
    base_rr = state.config["research"]["min_risk_reward_ratio"]
    min_conviction = state.config["research"]["min_conviction_score"]
    rr_step = state.config["research"].get("on_deck_rr_conviction_step", 0.1)
    rr_floor = state.config["research"].get("on_deck_rr_floor", 1.5)
    default_stop_pct = state.config["take_profit"]["stop_loss_pct"]

    candidates = {t: state.research_reports[t] for t in state._on_shore_tickers(today_str)}

    # Concurrent, capped quote + chart-history fetch (2026-07-19 follow-up, full parity with
    # On Deck cards including the R/R sparkline). Measured directly before building this: a
    # single 30-day/15-min history fetch (0.24s) is actually FASTER than a live quote (0.67s)
    # on this box, so doing both per ticker (sequentially within one semaphore slot) adds
    # roughly 4-5s on top of the quote-only ~7s for ~72 tickers, not the much bigger jump
    # that seemed likely before actually measuring it. Reuses _fetch_price_history verbatim
    # (the exact same real-history-plus-live-price-anchor helper On Deck uses when a new
    # candidate is first added) rather than re-implementing the fetch/fallback logic here.
    sem = asyncio.Semaphore(10)
    async def _quote_and_history(ticker):
        async with sem:
            try:
                q = await state.market_data.get_quote(ticker)
                price = q.price
            except Exception:
                price = None
            history = await state._fetch_price_history(ticker, price)
            return ticker, price, history
    fetched = await asyncio.gather(*(_quote_and_history(t) for t in candidates))
    quotes = {t: p for t, p, _h in fetched}
    histories = {t: h for t, _p, h in fetched}

    result = {}
    for ticker, r in candidates.items():
        conviction = r.get("conviction", 0) or 0
        entry_price = r.get("entry_price", 0.0) or 0.0
        stop_loss = r.get("stop_loss", 0.0) or 0.0
        fair_value = r.get("fair_value_estimate", 0.0) or 0.0
        # Fall back to this morning's entry_price if the live quote failed -- same fail-open
        # principle used everywhere else a live price feed can be unavailable.
        live_price = quotes.get(ticker) or entry_price
        stop_pct = _derive_stop_pct(entry_price, stop_loss, default_stop_pct)
        live_stop = live_price * (1 - stop_pct / 100)
        risk = live_price - live_stop
        _bound = _rr_bound(
            r.get("atr_pct", 0.0) or 0.0,
            state.config["research"].get("stop_atr_min_mult", 1.0),
            state.config["research"].get("reward_atr_max_mult", 6.0))
        if risk > 0 and fair_value > 0:
            rr = _bound(risk, fair_value - live_price, live_price)
        else:
            rr = 0.0
        required_rr = _required_rr(conviction, min_conviction, base_rr, rr_step, rr_floor)
        margin = r.get("margin_of_safety_pct", 0.0) or 0.0
        result[ticker] = {
            "ticker": ticker,
            "company_name": r.get("company_name", ticker),
            "sector": r.get("sector", ""),
            "business_summary": r.get("business_summary", ""),
            "thesis": r.get("thesis", ""),
            "signal": r.get("signal", ""),
            "conviction_score": conviction,
            "rr": rr,
            "required_rr": required_rr,
            "last_price": live_price,
            "fair_value_estimate": fair_value,
            "margin_of_safety_pct": margin,
            # Carried through so _refill_on_deck_from_shore's restored candidates
            # keep their volatility bounding (fixed 2026-08-31, full-codebase
            # review) -- this payload never included atr_pct, so that function's
            # r.get("atr_pct", 0.0) always stored 0.0 and compute_bounded_rr fell
            # back to the unbounded ratio for every restored candidate on every
            # subsequent monitor tick, silently disabling the 2026-08-28
            # volatility-bounded R/R for exactly the candidates it was built for.
            "atr_pct": r.get("atr_pct", 0.0),
            "generated_at": r.get("generated_at", ""),
            "rr_sparkline": rr_sparkline(
                histories.get(ticker, []), fair_value, stop_pct, bound=_bound),
            "price_sparkline": price_sparkline(histories.get(ticker, [])),
            # "_score" removed 2026-09-01 (full-codebase review) -- nothing consumed it,
            # and it carried the PRE-2026-08-12 uncapped formula while this payload's
            # real ordering comes from _on_deck_ranking_key below, so it was a stale
            # second answer to a question already answered correctly right here.
        }
    # Sorted by the same tiered (is_buy_eligible, composite_score) key On Deck's own
    # ranking uses (fixed 2026-08-12, COTY incident — conviction 3.2, signal NO ACTION,
    # but an inflated R/R of 12.00 from a tight stop against a big fair-value gap put it
    # at #1 on this list under the old flat-_score sort, ahead of genuinely strong,
    # buy-eligible candidates). _on_deck_ranking_key ranks every buy-eligible candidate
    # ahead of every non-eligible one regardless of composite score, falling back to the
    # flat score only to break ties within the same tier — same fix already applied to
    # every On Deck ranking site (_on_deck_ranking_key's docstring, 2026-07-31). rank
    # added post-sort for the frontend's #N badge, matching On Deck's card numbering.
    ranked = sorted(
        result.items(),
        key=lambda kv: _on_deck_ranking_key(
            kv[1]["conviction_score"], kv[1]["margin_of_safety_pct"],
            kv[1]["rr"], kv[1]["required_rr"], min_conviction,
        ),
        reverse=True,
    )
    for i, (_ticker, entry) in enumerate(ranked):
        entry["rank"] = i + 1
    return dict(ranked)


@app.get("/api/near-miss/{ticker}/history")
async def get_near_miss_history(ticker: str):
    """R/R-over-time chart data for an active On Deck candidate — reconstructs R/R at each
    recorded price point using the same stop-trailing formula near_miss_monitor_loop uses
    live, so the chart matches exactly what has been driving (or not yet driving) a promotion
    decision. 404s once the candidate is bought or otherwise leaves near_miss_candidates —
    the chart is only meaningful while a candidate is actively being watched."""
    ticker = ticker.upper()
    nm = state.near_miss_candidates.get(ticker)
    if not nm:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Not an active On Deck candidate")
    stop_loss_pct = nm.get("stop_loss_pct", state.config["take_profit"]["stop_loss_pct"])
    fair_value = nm.get("fair_value_estimate", 0.0)
    # This candidate's own conviction-scaled threshold (2026-07-18), not the flat config
    # base value — see _required_rr. Falls back to computing it fresh for any candidate
    # that predates the field being stored.
    base_rr = state.config["research"]["min_risk_reward_ratio"]
    min_rr = nm.get("required_rr")
    if min_rr is None:
        min_conviction = state.config["research"]["min_conviction_score"]
        rr_step = state.config["research"].get("on_deck_rr_conviction_step", 0.1)
        rr_floor = state.config["research"].get("on_deck_rr_floor", 1.5)
        min_rr = _required_rr(nm.get("conviction_score", min_conviction), min_conviction, base_rr, rr_step, rr_floor)
    # Volatility-bounded, so the docstring's "matches exactly what has been driving a
    # promotion decision" is actually true (2026-09-01, full-codebase review) -- every
    # live gate has used compute_bounded_rr since 2026-08-28 while this reconstruction
    # kept plotting the raw ratio against the real (bounded) min_rr gate line below.
    _bound = _rr_bound(
        nm.get("atr_pct", 0.0) or 0.0,
        state.config["research"].get("stop_atr_min_mult", 1.0),
        state.config["research"].get("reward_atr_max_mult", 6.0))
    points = rr_points(_chart_price_history(nm), fair_value, stop_loss_pct, _bound)
    # Same dip/entry-target fields as /api/near-miss (2026-07-18) so the bigger modal chart
    # can draw the identical dashed target line the card sparkline does — see that
    # endpoint's docstring for why both modes' targets are always included regardless of
    # which one is active.
    retracement_pct = state.config["research"].get("on_deck_retracement_pct", 20.0)
    entry_mode = state.config["research"].get("on_deck_entry_mode", "ai")
    history_days = state.config["research"].get("on_deck_history_days", 30)
    dip = _windowed_dip(nm, retracement_pct, history_days)
    dip_target_rr = rr_at_price(
        dip["retracement_target"], fair_value, stop_loss_pct, _bound) if dip else None
    ai_entry_target_rr = None
    if (dip is not None and nm.get("ai_entry_price") is not None
            and nm.get("ai_entry_low_ref") == dip["low"]):
        ai_entry_target_rr = rr_at_price(
            nm["ai_entry_price"], fair_value, stop_loss_pct, _bound)
    return {
        "ticker": ticker, "fair_value_estimate": fair_value, "min_rr": min_rr, "points": points,
        "dip": dip, "dip_target_rr": dip_target_rr, "ai_entry_target_rr": ai_entry_target_rr,
        "entry_mode": entry_mode, "ai_entry_price": nm.get("ai_entry_price"),
        "ai_entry_reasoning": nm.get("ai_entry_reasoning", ""),
    }


@app.get("/api/today-scan-rejects/{ticker}/history")
async def get_today_scan_reject_history(ticker: str):
    """Full-resolution R/R-over-time chart for an On Shore ticker (2026-07-19) — the click-
    through modal's chart and its "expand" view were both hardcoded to only work for On Deck
    candidates (fetching /api/near-miss/{ticker}/history, which 404s for anything not
    currently in near_miss_candidates), so opening either for an On Shore stock silently
    showed nothing. Mirrors that endpoint's response shape (points/min_rr, dip/ai_entry
    fields present but always None since retracement/AI-entry tracking is an On-Deck-only
    concept that doesn't apply to an untracked snapshot) so the same frontend rendering code
    handles both without a fork. Unlike /api/today-scan-rejects (which returns a capped/
    downsampled rr_sparkline for the whole list), this fetches the FULL undownsampled
    history for just the one requested ticker, same "list is capped, per-ticker detail isn't"
    split already used for On Deck's own two endpoints."""
    ticker = ticker.upper()
    r = state.research_reports.get(ticker)
    if not r or r.get("source") != "universe_scan":
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Not a today's-scan reject")
    entry_price = r.get("entry_price", 0.0) or 0.0
    stop_loss = r.get("stop_loss", 0.0) or 0.0
    fair_value = r.get("fair_value_estimate", 0.0) or 0.0
    default_stop_pct = state.config["take_profit"]["stop_loss_pct"]
    stop_loss_pct = _derive_stop_pct(entry_price, stop_loss, default_stop_pct)
    try:
        quote = await state.market_data.get_quote(ticker)
        live_price = quote.price
    except Exception:
        live_price = entry_price
    history = await state._fetch_price_history(ticker, live_price)
    base_rr = state.config["research"]["min_risk_reward_ratio"]
    min_conviction = state.config["research"]["min_conviction_score"]
    rr_step = state.config["research"].get("on_deck_rr_conviction_step", 0.1)
    rr_floor = state.config["research"].get("on_deck_rr_floor", 1.5)
    conviction = r.get("conviction", 0) or 0
    min_rr = _required_rr(conviction, min_conviction, base_rr, rr_step, rr_floor)
    # Bounded, same as the On Deck history endpoint above (2026-09-01) -- these points
    # are drawn against min_rr, the real conviction-scaled gate.
    points = rr_points(history, fair_value, stop_loss_pct, _rr_bound(
        r.get("atr_pct", 0.0) or 0.0,
        state.config["research"].get("stop_atr_min_mult", 1.0),
        state.config["research"].get("reward_atr_max_mult", 6.0)))
    return {
        "ticker": ticker, "fair_value_estimate": fair_value, "min_rr": min_rr, "points": points,
        "dip": None, "dip_target_rr": None, "ai_entry_target_rr": None,
        "entry_mode": "none", "ai_entry_price": None, "ai_entry_reasoning": "",
    }


@app.get("/api/stock-chart/{ticker}")
async def get_stock_chart(ticker: str):
    """Daily OHLCV + technicals for any ticker — backs the candlestick chart in the
    manual Deep Dive modal.  Works for any ticker the owner types, not just held
    positions.  ref_lines come from the most-recent cached research report when one
    exists, so entry/stop/TP/fair-value price lines show up automatically."""
    import yfinance as yf

    def _fin(v):
        """Return None for NaN/Inf (yfinance occasionally returns these); otherwise v.
        JSON cannot serialize NaN — a single bad bar crashes the whole endpoint with 500.
        Uses the shared is_usable_price guard (2026-08-24, GitHub #85) -- this function
        already used the correct, stricter isfinite condition (unlike the other 2
        drifted NaN-only guards this codebase had), so this is a consolidation onto the
        shared helper, not a behavior fix, for this one call site specifically."""
        return v if is_usable_price(v) else None

    ticker = ticker.upper()
    try:
        # Fetch the 1y/1d yfinance history exactly once and hand it to both calls below
        # (fixed 2026-08-18, code-review finding) -- they used to each independently
        # re-fetch the identical history, doubling real yfinance network calls per chart
        # open (Deep Dive modal, position detail, every ticker switch).
        hist = await asyncio.to_thread(lambda: yf.Ticker(ticker).history(period="1y", interval="1d"))
        bars, technicals = await asyncio.gather(
            state.market_data.get_historical(ticker, period="1y", interval="1d", hist=hist),
            state.market_data.get_technicals(ticker, hist=hist),
        )
    except Exception as e:
        logger.warning("stock_chart failed for %s: %s", ticker, e)
        return {"points": [], "technicals": None, "ref_lines": None}
    points = [
        {"time": b["date"], "open": b["open"], "high": b["high"],
         "low": b["low"], "close": b["close"], "volume": b.get("volume", 0)}
        for b in bars
        if all(_fin(b.get(k)) is not None for k in ("open", "high", "low", "close"))
    ]
    report = state.research_reports.get(ticker)
    ref_lines = None
    if report:
        ref_lines = {
            "entry": report.get("entry_price"),
            "stop": report.get("stop_loss"),
            "take_profits": report.get("take_profit_targets") or [],
            "fair_value": report.get("fair_value_estimate"),
        }
    return {
        "points": points,
        "technicals": {
            "sma_50": _fin(technicals.sma_50),
            "sma_200": _fin(technicals.sma_200),
            "support_level": _fin(technicals.support_level),
            "resistance_level": _fin(technicals.resistance_level),
        } if technicals else None,
        "ref_lines": ref_lines,
    }


@app.get("/api/position/{ticker}/history")
async def get_position_history(ticker: str):
    """Price-over-time chart data for a currently HELD position (2026-07-20) — deliberately a
    PRICE chart with real entry/stop/take-profit reference lines, not the R/R curve On Deck
    and On Shore use. Those two charts answer "should this become a buy" (R/R is the relevant
    axis, since the stop/target are only proposed). A held position already answers that
    question — what's actually useful now is what the real, currently-live broker-facing
    levels are relative to where price has actually gone, which is a price chart, not R/R.

    404s the moment the ticker is no longer held — same "only meaningful while it's still the
    thing it claims to be" rule as the On Deck/On Shore history endpoints.

    Reuses _fetch_price_history verbatim (same real ~30-day/15-min history + live-price
    anchor already used for every other chart in this app) rather than a third copy of the
    fetch/fallback logic."""
    ticker = ticker.upper()
    pos = state.portfolio.positions.get(ticker)
    if not pos:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Not a currently held position")
    history = await state._fetch_price_history(ticker, pos.current_price)
    points = [{"t": ts, "price": round(price, 2)} for ts, price in history]
    reasoning = state.buy_reasoning.get(ticker, {})
    return {
        "ticker": ticker,
        "points": points,
        "entry_price": pos.entry_price,
        "stop_loss": pos.stop_loss,
        "trailing_stop": pos.trailing_stop,
        "take_profit_targets": list(pos.take_profit_targets or []),
        "opened_at": pos.opened_at.isoformat() if pos.opened_at else None,
        "ai_entry_price": reasoning.get("ai_entry_price"),
        "ai_entry_reasoning": reasoning.get("ai_entry_reasoning", ""),
    }


@app.post("/api/debug/seed-on-deck-chart/{ticker}")
async def debug_seed_on_deck_chart(ticker: str):
    """TEST-ONLY, display-safe: seeds a synthetic dip-and-recovery price series, anchored to
    a real live quote, into nm["_debug_price_history"] — a field near_miss_monitor_loop's
    promotion logic never reads (it uses nm["price_history"] directly). This lets the card
    sparkline and modal chart be visually verified before real market-hours ticks exist,
    with zero possibility of influencing a real buy/sell decision. Does not touch
    price_history, last_price, direction, or streak — none of the real monitoring state.
    Real price_history automatically takes over display (see _chart_price_history) the
    moment near_miss_monitor_loop records 2+ genuine ticks, so this needs no cleanup."""
    ticker = ticker.upper()
    nm = state.near_miss_candidates.get(ticker)
    if not nm:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Not an active On Deck candidate")
    quote = await state.market_data.get_quote(ticker)
    price = quote.price
    if price <= 0:
        from fastapi import HTTPException
        raise HTTPException(status_code=502, detail="Could not fetch a valid quote")
    # ~5 hours at 5-minute bars (matches a realistic morning session length), a smooth
    # dip-and-recovery shape (peak decline ~3.5%, small wobble so it doesn't look too
    # perfectly synthetic) ending exactly at today's real quote.
    n = 60
    offsets = []
    for i in range(n):
        t = i / (n - 1)
        dip = math.sin(t * math.pi) * 0.035  # 0 -> peak mid-session -> 0
        wobble = math.sin(t * 23) * 0.0015
        offsets.append(dip + wobble)
    offsets[-1] = 0.0  # last point lands exactly on the real quote
    now_ts = datetime.now().timestamp()
    nm["_debug_price_history"] = [
        (now_ts - (n - 1 - i) * 300, round(price * (1 + off), 2))
        for i, off in enumerate(offsets)
    ]
    # _save_on_deck_cache already keeps _debug_price_history (it only strips the real
    # price_history field) and _load_on_deck_cache never resets it on load — so persisting
    # here is enough for the seeded preview to survive both a page refresh (already true,
    # it's server-side state) and a full service restart.
    asyncio.create_task(asyncio.to_thread(_save_on_deck_cache, dict(state.near_miss_candidates)))
    return {"ticker": ticker, "seeded_points": n, "span_hours": round(n * 5 / 60, 1),
            "final_price": price,
            "note": "display-only — real price_history and promotion logic untouched; persisted to survive restarts"}


@app.get("/api/stock-report/{ticker}")
async def get_stock_report(ticker: str):
    """Return best available analysis for a ticker: research cache → deep dive → DB summary."""
    ticker = ticker.upper()
    if ticker in state.research_reports:
        return state.research_reports[ticker]
    if ticker in state.deep_dive_reports:
        dd = state.deep_dive_reports[ticker]
        return {**dd, "source": "deep_dive"}
    summary = await state.watchlist_manager.get_stock_summary(ticker)
    if summary:
        return summary
    from fastapi import HTTPException
    raise HTTPException(status_code=404, detail="No analysis found")


@app.post("/api/rebuy-legacy-positions")
async def rebuy_legacy_positions():
    """Sell round-share (legacy) positions and rebuy as notional dollar orders to get T1/T2/T3."""
    asyncio.create_task(state._rebuy_legacy_positions())
    return {"status": "started", "message": "Legacy position rebuy initiated — check AI Research Engine feed"}


@app.post("/api/recalibrate-drawdown-baseline")
async def recalibrate_drawdown_baseline():
    """Explicit, owner-triggered recovery for a false-positive drawdown halt (2026-08-08,
    GitHub #46) — Portfolio.peak_value only ever ratchets upward; there's no mechanism
    anywhere that lowers it, so a manual balance change (a deliberate paper-account reset,
    or a real deposit/withdrawal) reads as a catastrophic trading loss and permanently
    blocks every automated buy path (RiskManager.check_drawdown), with the only previous
    recovery being a raw DB edit -- something CLAUDE.md's own operational rules already
    flag as dangerous to do without care. This is the safe, auditable, in-app alternative:
    fetches the REAL current equity directly from Alpaca (never trusts local state,
    per the same rule) and resets peak_value to it, so drawdown tracking starts fresh
    from right now. Deliberately does NOT touch day_start_value/day_start_date (a
    separate check, check_daily_loss, not implicated in this bug) or attempt to guess
    WHY the balance changed -- that judgment call belongs to whoever clicks the button,
    which is exactly why this is a manual, explicit, confirmable action rather than
    something that fires automatically."""
    if not state.order_manager.broker:
        return {"status": "error", "message": "No broker connected"}
    try:
        account = await state.order_manager.broker.get_account()
    except Exception as e:
        return {"status": "error", "message": f"Could not fetch real Alpaca balance: {e}"}

    old_peak = state.portfolio.peak_value
    new_peak = account.equity
    old_dd_state = state.risk_manager.check_drawdown(state.portfolio)
    state.portfolio.peak_value = new_peak
    await state.portfolio._save_state()
    new_dd_state = state.risk_manager.check_drawdown(state.portfolio)

    entry = state.add_ai_log("SYSTEM", "RISK",
        f"Drawdown baseline recalibrated by owner — peak_value ${old_peak:,.2f} -> "
        f"${new_peak:,.2f} (real Alpaca equity). State: {old_dd_state} -> {new_dd_state}.",
        "warning")
    await state.broadcast({"type": "ai_log", "entry": entry})
    # Also push a fresh portfolio snapshot (2026-09-11) so the dashboard's drawdown-halt
    # banner clears for every connected client immediately, not just whoever clicked --
    # and not only once the next unrelated portfolio broadcast happens to fire.
    await state.broadcast({"type": "portfolio", "portfolio": state.get_portfolio_snapshot()})
    return {
        "status": "ok", "old_peak_value": old_peak, "new_peak_value": new_peak,
        "old_drawdown_state": old_dd_state, "new_drawdown_state": new_dd_state,
    }


@app.get("/api/broker-status")
async def get_broker_status():
    return {
        "connected": state.broker_connected,
        "broker": state.config["trading"]["broker"],
        "paper_trading": state.config["trading"]["paper_trading"],
    }


@app.get("/api/dashboard-poll")
async def get_dashboard_poll():
    """HTTP-polling fallback for a client whose WebSocket can't stay connected (2026-07-23,
    real incident: a user's browser silently blocked the /ws upgrade handshake specifically —
    confirmed the server and session auth were both healthy the whole time via a fresh
    connection from elsewhere — leaving their dashboard frozen for over an hour with no
    visible sign anything was wrong). Returns the exact same payload the WebSocket sends as
    its first "init" message (see DashboardState.get_init_payload) so the frontend's fallback
    poll loop (dashboard.html, engaged automatically once the WebSocket drops) can keep
    everything live over plain HTTP regardless of what's blocking the WS upgrade on a given
    client — same auth gate as every other /api/ route, nothing new to secure."""
    return await state.get_init_payload()


async def _reconstruct_missing_tp_fills(buys_by_ticker: dict) -> list[dict]:
    """Best-effort ESTIMATED entries for TP fills that genuinely happened but were never
    recorded anywhere (2026-07-21) -- check_take_profits() only wrote a trade_history row
    when a fill fully closed the position, until today's fix. Confirmed live: ADC (2
    targets remaining, meaning T1 already fired for real money) had zero trade_history
    rows for that fill. Scoped to currently-HELD positions only -- a closed position's
    hidden partial fills can't be reliably reconstructed (the final close's price is
    already a blended weighted average across however many tranches fired, with no way to
    separate them back out), so this deliberately does not attempt that harder case.

    For each held position missing fewer real SELL rows (since it was opened) than its
    target-count implies should have fired, synthesizes the difference: shares = the
    original buy's share count / 3 (the standard equal-thirds split), price = entry_price
    with the CURRENT config's t1_pct/t2_pct applied (the best available proxy -- the
    config active at the real fill time may have differed, which is exactly why this is
    flagged as an estimate, not real data)."""
    if not state.portfolio._db:
        return []
    tp_cfg = state.config.get("take_profit", {})
    t1_pct = tp_cfg.get("t1_pct", 5.0)
    t2_pct = tp_cfg.get("t2_pct", 7.0)
    estimated: list[dict] = []
    for ticker, pos in state.portfolio.positions.items():
        fired_count = 3 - len(pos.take_profit_targets or [])
        if fired_count <= 0:
            continue
        async with state.portfolio._db.execute(
            "SELECT COUNT(*) FROM trade_history WHERE ticker = ? AND action = 'SELL' "
            "AND timestamp >= ?",
            (ticker, pos.opened_at.isoformat()),
        ) as cur:
            (real_count,) = await cur.fetchone()
        missing = fired_count - real_count
        if missing <= 0:
            continue
        buy = buys_by_ticker.get(ticker)
        original_shares = buy["shares"] if buy else pos.shares * 3  # rough fallback
        tranche_shares = original_shares / 3
        pct_by_tranche = {1: t1_pct, 2: t2_pct}
        for tranche in range(1, missing + 1):
            pct = pct_by_tranche.get(tranche, t1_pct)
            price = round(pos.entry_price * (1 + pct / 100), 2)
            estimated.append({
                "ticker": ticker, "action": "SELL",
                "shares": round(tranche_shares, 4), "price": price,
                "pnl": round((price - pos.entry_price) * tranche_shares, 2),
                "reason": f"Take-Profit T{tranche} (estimated)",
                "timestamp": pos.opened_at.isoformat(),
                "is_estimated": True,
                "trade_id": pos.trade_id,
            })
    return estimated


@app.get("/api/trade-history")
async def get_trade_history():
    """Unified trade list (2026-07-21) -- BUYS come exclusively from the JSONL log
    (trade_logger), which has always carried conviction/reasoning/stop_loss for buys and
    never had a SQL counterpart. SELLS come exclusively from the SQL trade_history table,
    which has real P&L (the JSONL never did) and, as of today's fix, a complete record of
    every real fill including partial TP tranches -- using both would risk double-counting
    the same real sell, since most sell paths already wrote to both logs historically.
    ESTIMATED rows (see _reconstruct_missing_tp_fills) fill the one gap that's still
    reconstructable: TP fills on currently-held positions that predate today's fix."""
    jsonl_trades = state.trade_logger.get_trade_history(days=None)
    # state.live_account_start filter (2026-07-21 fix) -- the JSONL log still contains
    # ~69 leftover pre-migration dev/test buys (2026-06-25 through 2026-07-10, from the
    # local machine before the 2026-07-12 Hetzner go-live) that were already identified
    # and filtered out of /api/portfolio-summary on 2026-07-20 ("$209k Buy-Value" fix) --
    # missed applying that same filter here when this endpoint was rewritten today, so
    # the unified list silently included them again (confirmed live: buy_count of 86 vs
    # the real 17 the already-fixed portfolio-summary endpoint reports; user caught the
    # mismatch directly).
    buys = [t for t in jsonl_trades
            if t.get("signal") in ("BUY", "STRONG BUY")
            and t.get("timestamp", "") >= state.live_account_start]
    for b in buys:
        b["action"] = "BUY"
        b["is_estimated"] = False
        # real_fill_price (2026-07-22) -- every log_trade() call site now updates
        # signal.entry_price to the order's real fill price before logging when the
        # broker's response already includes it (fixed 2026-08-08, GitHub #53), so this
        # workaround is only load-bearing for trades logged BEFORE that fix -- the JSONL
        # log is append-only and those old rows still carry the AI's pre-trade estimate
        # forever (confirmed live at the time: differences of $0.40-$1.33 across several
        # held tickers, e.g. MET's suggested entry was $91.50 but the real fill was
        # $92.83). The real fill price only survives in Position.entry_price, and only
        # while the position is still held -- once sold, it's gone for a pre-fix trade.
        # Left in place rather than removed since it's still correct/needed for that
        # historical window.
        _held = state.portfolio.positions.get(b["ticker"])
        if _held is not None:
            b["real_fill_price"] = round(_held.entry_price, 2)
    buys_by_ticker: dict[str, dict] = {}
    for b in buys:
        # Keep the most recent buy per ticker as the "original shares" reference for
        # reconstruction below -- if a ticker was bought multiple times historically,
        # the latest buy is the one most likely to correspond to the position still held.
        prev = buys_by_ticker.get(b["ticker"])
        if prev is None or b["timestamp"] > prev["timestamp"]:
            buys_by_ticker[b["ticker"]] = b

    sells: list[dict] = []
    if state.portfolio._db:
        async with state.portfolio._db.execute(
            "SELECT ticker, action, shares, price, pnl, timestamp, reason, trade_id FROM trade_history "
            "WHERE action = 'SELL' AND timestamp >= ? ORDER BY timestamp",
            (state.live_account_start,),
        ) as cur:
            rows = await cur.fetchall()
        for ticker, action, shares, price, pnl, timestamp, reason, trade_id in rows:
            sells.append({
                "ticker": ticker, "action": action, "shares": shares, "price": price,
                "pnl": pnl, "timestamp": timestamp,
                "reason": reason or "Not recorded",
                "is_estimated": False,
                "trade_id": trade_id,
            })

    estimated = await _reconstruct_missing_tp_fills(buys_by_ticker)
    # Short Mirror buy-backs (2026-12-02, Recent Exits): only in their own log, never in trade_history.
    covers = _short_cover_rows(_SHORT_MIRROR_TRADES_PATH, state.live_account_start)
    return buys + sells + estimated + covers


@app.get("/api/performance-history")
async def get_performance_history(range: str = "all"):
    """Portfolio vs. the composition-weighted benchmark (see
    docs/superpowers/specs/2026-07-29-composition-weighted-benchmark-design.md),
    normalized to % change since the start of the requested range. Past days
    come from the settled benchmark_composition_history table (backfilled +
    updated once daily); today is stitched on live via weighted_intraday_series,
    chained onto yesterday's settled value so the join is continuous."""
    from src.analytics.benchmark_store import BenchmarkStore
    from src.analytics.composition_benchmark import weighted_intraday_series

    history = state.performance_history
    if range == "ytd":
        year_start = f"{state._now_et().year}-01-01"
        history = [p for p in history if p["date"] >= year_start]
    elif range == "week":
        # 2026-07-27: matches Total/YTD's shape exactly -- last 7 calendar days, not
        # trading days, same simple date-string comparison as the ytd branch above.
        week_start = (state._now_et() - timedelta(days=7)).strftime("%Y-%m-%d")
        history = [p for p in history if p["date"] >= week_start]
    if not history:
        return {"points": []}

    db_path = state.config.get("database", {}).get("path", "data/aitrading.db")
    store = BenchmarkStore(db_path)
    # to_thread, same reasoning as _live_benchmark_classifications below (2026-09-01,
    # full-codebase review) -- initialize() runs CREATE TABLE IF NOT EXISTS + PRAGMA
    # table_info and get_settled_days a full-table read, both sync sqlite (timeout=20s)
    # against the shared db, on an endpoint polled every 60s per tab (every 10s in
    # WebSocket-fallback mode). Blocking here stalls every trading loop in the process.
    await asyncio.to_thread(store.initialize)
    settled = await asyncio.to_thread(store.get_settled_days)

    base = history[0]
    base_benchmark = settled.get(base["date"])
    points = []
    for p in history:
        benchmark_value = settled.get(p["date"])
        benchmark_pct = (
            (benchmark_value - base_benchmark) / base_benchmark * 100
            if benchmark_value is not None and base_benchmark else None
        )
        portfolio_pct = (
            (p["portfolio_value"] - base["portfolio_value"]) / base["portfolio_value"] * 100
            if base["portfolio_value"] else None
        )
        points.append({
            "date": p["date"],
            "portfolio_pct": round(portfolio_pct, 2) if portfolio_pct is not None else None,
            "benchmark_pct": round(benchmark_pct, 2) if benchmark_pct is not None else None,
        })

    today_str = state._now_et().strftime("%Y-%m-%d")
    if today_str not in settled and base_benchmark:
        try:
            holdings_value = _live_holdings_value()
            classifications = await _live_benchmark_classifications(holdings_value)
            etf_bars = await _fetch_today_etf_bars(classifications)
            intraday = weighted_intraday_series(holdings_value, classifications, etf_bars)
            prior_dates = sorted(d for d in settled if d < today_str)
            prior_value = settled[prior_dates[-1]] if prior_dates else base_benchmark
            portfolio_today_pct = (
                (state.portfolio.total_value - base["portfolio_value"]) / base["portfolio_value"] * 100
                if base["portfolio_value"] else None
            )
            # Exactly one point for today (fixed 2026-07-29, live bug: charts
            # rendered blank) -- this chart is keyed by plain "date" strings,
            # and Lightweight Charts requires every point in a series to have
            # a strictly unique, ascending time value. Appending one point
            # per intraday bar put several points on the identical date
            # string "today_str", which silently broke rendering for the
            # whole series. Using only the latest intraday value keeps this
            # genuinely live (recomputed on every request) without violating
            # that constraint -- unlike the Day popup's own chart, which
            # already uses real per-bar Alpaca timestamps and never had this
            # problem.
            if intraday:
                _, pct_since_open = intraday[-1]
                today_value = prior_value * (1 + pct_since_open / 100)
                benchmark_pct = (today_value - base_benchmark) / base_benchmark * 100
                points.append({
                    "date": today_str,
                    "portfolio_pct": round(portfolio_today_pct, 2) if portfolio_today_pct is not None else None,
                    "benchmark_pct": round(benchmark_pct, 2),
                })
        except Exception as e:
            logger.warning("Failed to stitch live intraday benchmark for today: %s", e, exc_info=True)

    return {"points": points}


def _live_holdings_value() -> dict:
    """Dollar value of every currently-held position, for the composition
    benchmark's live paths. Skips (rather than crashes on) any position
    whose shares/current_price isn't a real, finite number -- defensive
    hardening added 2026-07-29 after a live NoneType*float TypeError was
    caught here in production (non-fatal, already wrapped in the caller's
    own try/except, but this stops one bad position from blocking every
    other position's legitimate contribution). Uses the shared
    is_usable_price guard (2026-08-24, GitHub #85) -- this used to be its own
    isnan-only check with no Infinity guard, independently drifted from the 2
    other NaN/Infinity guards this codebase had (composition_benchmark.py's
    own trio, and get_stock_chart's _fin())."""
    holdings_value = {}
    for t, pos in state.portfolio.positions.items():
        shares, price = pos.shares, pos.current_price
        if not is_usable_price(shares) or not is_usable_price(price):
            logger.warning(
                "_live_holdings_value: skipping %s -- shares=%r current_price=%r", t, shares, price)
            continue
        holdings_value[t] = shares * price
    return holdings_value


async def _live_benchmark_classifications(holdings_value: dict) -> dict:
    """Shared by get_performance_history's live "today" stitch and
    get_performance_today -- classifies every currently-held ticker (cached
    after the first lookup ever, see BenchmarkStore/classify_ticker)."""
    from src.analytics.benchmark_store import BenchmarkStore, classify_ticker
    db_path = state.config.get("database", {}).get("path", "data/aitrading.db")
    store = BenchmarkStore(db_path)
    # to_thread on everything below (2026-08-31, full-codebase review) -- this
    # function backs /api/performance-history (x2) and /api/performance-today,
    # polled every 60s by every open dashboard tab. get_universe() is sync
    # sqlite/disk work in the cached case, and on an expired 24h cache entry a
    # BLOCKING Wikipedia requests.get(timeout=15) + pd.read_html -- run directly
    # on the event loop it froze position_update_loop's 10s stop-loss checks and
    # every WebSocket for up to ~45s the moment the cache lapsed during market
    # hours. The settings-save handler already wraps the identical call in
    # to_thread; this site just never did.
    await asyncio.to_thread(store.initialize)
    sp500 = set(await asyncio.to_thread(get_universe, ["S&P 500"]))
    sp400 = set(await asyncio.to_thread(get_universe, ["S&P 400"]))
    sp600 = set(await asyncio.to_thread(get_universe, ["S&P 600"]))

    def get_sector(ticker):
        pos = state.portfolio.positions.get(ticker)
        return pos.sector if pos and pos.sector else None

    def get_cap_tier_membership():
        return (sp500, sp400, sp600)

    # classify_ticker is sync sqlite too (2026-09-01, full-codebase review) -- the
    # 2026-08-31 pass above wrapped store.initialize/get_universe but left this
    # dict comprehension running per-holding on the event loop. Each call opens its
    # own sqlite3 connection (timeout=20s) against the shared multi-writer
    # aitrading.db for a SELECT, and on a cache miss an INSERT+commit -- so the first
    # poll after buying a position during market hours can block behind another
    # writer, freezing the 10s stop-loss tick and every WebSocket for up to the full
    # busy timeout. One to_thread hop covers the whole batch.
    def _classify_all() -> dict:
        return {t: classify_ticker(t, store, get_sector, get_cap_tier_membership)
                for t in holdings_value}

    return await asyncio.to_thread(_classify_all)


async def _fetch_today_etf_bars(classifications: dict) -> dict:
    """Shared by get_performance_history's live "today" stitch and
    get_performance_today -- today's intraday closes for every sector/cap-tier
    ETF actually needed by the currently-classified holdings.

    Fetched concurrently, not one at a time (fixed 2026-08-14, owner report:
    the Day P/L popup "takes a long time to open, always has") -- each ETF's
    get_historical() call is already a real live yfinance fetch wrapped in
    asyncio.to_thread, so awaiting them in a plain for-loop serialized every
    single one; a live-timed real request measured 28.3s for this popup before
    the fix. asyncio.gather runs every ETF's fetch concurrently instead,
    turning that into roughly the time of the single slowest fetch. A failed
    fetch degrades that one ETF to an empty bar list rather than taking down
    the whole batch -- this loop had no per-ETF error handling before this
    fix, unlike get_performance_today's own sibling loop below, which already
    had it."""
    sector_etfs = {c[0] for c in classifications.values() if c[0]}
    cap_tier_etfs = {c[1] for c in classifications.values()}

    async def _fetch_one(etf: str):
        try:
            history = await state.market_data.get_historical(etf, period="1d", interval="1h")
        except Exception:
            history = []
        return etf, [(row["date"] + "T" + str(row["timestamp"]), row["close"]) for row in history]

    results = await asyncio.gather(*(_fetch_one(etf) for etf in sector_etfs | cap_tier_etfs))
    return dict(results)


@app.get("/api/win-loss-trades")
async def get_win_loss_trades():
    """Backs the Win Rate tile's popup (2026-07-29) -- the current-architecture-cutoff
    trade list from the same cache _refresh_win_rate_cache maintains, already
    trade_id-grouped (a position's T1/T2/final tranches count as one combined-outcome
    trade, not three) and most-recent-first. Zero-cost -- reads the cache, no live
    query."""
    return {
        "trades": state._win_rate_cache.get("trades", []),
        "win_rate_current_arch_pct": state._win_rate_cache.get("win_rate_current_arch_pct", 0.0),
        "closed_current_arch": state._win_rate_cache.get("closed_current_arch", 0),
        "win_rate_all_time_pct": state._win_rate_cache.get("win_rate_all_time_pct", 0.0),
        "closed_all_time": state._win_rate_cache.get("closed_all_time", 0),
    }


@app.get("/api/sell-analysis/{trade_id}")
async def get_sell_analysis(trade_id: str):
    """Backs the Recent Sells trade-detail popup's post-mortem section (2026-08-21) --
    the buy-side snapshot plus the AI's immediate and (once due) delayed follow-up
    judgment for one closed trade. Lazy-fetched by the frontend only when a Recent
    Sells row is actually opened, same pattern as every other on-demand popup in this
    app -- not embedded in the base /api/trade-history payload. 404 for a trade_id with
    no row (predates this feature, or never had a real buy_thesis to snapshot -- see
    close_position_async) or one still pending its first AI pass."""
    from fastapi import HTTPException
    record = await state.portfolio.get_sell_analysis(trade_id)
    if not record or not record.get("post_mortem_thesis"):
        raise HTTPException(status_code=404, detail="No sell analysis available for this trade")
    return record


@app.get("/api/weekly-pnl-history")
async def get_weekly_pnl_history():
    """Backs the Week P/L popup's historical list+bar breakdown (2026-07-27
    redesign) -- one entry per ISO calendar week that has real
    performance_history data, newest first. Uses the exact same
    _weekly_pnl_buckets() the live Week P/L tile's _week_pnl() bases its own
    current-week figure on, so the tile and this popup can never disagree
    about week boundaries or baseline values."""
    return {"weeks": state._weekly_pnl_buckets()}


@app.get("/api/daily-pnl-history")
async def get_daily_pnl_history():
    """Backs the Day P/L popup's running per-day history list (2026-08-14) -- one
    entry per settled trading day since genuine live-trading inception, newest
    first, plus today's own still-live figure (Portfolio.day_pnl/day_pnl_pct, the
    same numbers the Day P/L tile itself already shows) stitched on as the first
    entry so today is never missing just because tonight's snapshot hasn't run
    yet -- but only when today is actually a trading day (fixed 2026-08-15); a
    holiday/weekend "today" contributes no row at all rather than a noisy $0.00
    placeholder for a day the market never opened. See _daily_pnl_buckets()'s own
    docstring for why this doesn't need any further backdating."""
    days = state._daily_pnl_buckets()
    today_str = state._now_et().strftime("%Y-%m-%d")
    day_start = state.portfolio.day_start_value
    # Same real-trading-day check this codebase already uses for the pre-open batch/
    # daily report triggers. Originally only gated is_current (fixed 2026-08-15), but
    # the owner pointed out a further problem the same evening: stitching in a $0.00
    # "today" row for a day the market never even opened is just noise, not useful
    # history -- "it shouldnt show any saturday as saturday is not a market day." Now
    # skips the stitch entirely on a non-trading day, so the list simply starts from
    # the most recent real settled trading day instead of a placeholder. The daily
    # snapshot itself only ever fires on real trading days (same gate), so a settled
    # entry for today can never already exist in `days` when today isn't one --
    # nothing to preserve by still checking days[0]["date"] == today_str here.
    today_is_trading_day = not state._is_holiday and state._now_et().weekday() < 5
    if not today_is_trading_day:
        return {"days": days}
    today_entry = {
        "date": today_str,
        "pnl": round(state.portfolio.day_pnl, 2),
        "pnl_pct": round((state.portfolio.day_pnl / day_start * 100) if day_start else 0, 2),
        "is_current": True,
    }
    if days and days[0]["date"] == today_str:
        days[0] = today_entry
    else:
        days.insert(0, today_entry)
    return {"days": days}


@app.get("/api/performance-today")
async def get_performance_today():
    """Intraday version of the same comparison, for the Day P/L popup -- today's portfolio
    equity curve (Alpaca's own hourly portfolio history, filtered to today) vs. the
    composition-weighted benchmark (see
    docs/superpowers/specs/2026-07-29-composition-weighted-benchmark-design.md), both
    normalized to % change since market open. Real intraday granularity, not just two
    endpoints -- shows how today actually unfolded, not just where it landed.

    Alpaca's own equity-history timestamps don't align to yfinance's hourly bar grid, so
    (unlike get_performance_history's today-stitch, which builds its own aligned series
    via weighted_intraday_series) this matches each equity point to the nearest ETF bar
    at or before it, then blends via weighted_daily_return per point -- preserves the
    original "nearest bar at or before this timestamp" matching this endpoint already
    used for the old flat SPY/QQQ/DIA blend."""
    from src.analytics.composition_benchmark import weighted_daily_return

    today_str = state._now_et().strftime("%Y-%m-%d")
    try:
        equity_history = await state.order_manager.broker.get_portfolio_history()
    except Exception:
        equity_history = []
    # tz=state.market_tz, not a bare fromtimestamp() (fixed, GitHub #116) -- a naive
    # fromtimestamp() converts using the SERVER's local timezone (UTC on Hetzner), so
    # an equity point recorded between 8pm ET and midnight ET renders to the next
    # calendar date and silently drops out of "today," truncating the Day P/L chart.
    # today_str is already explicitly ET (state._now_et()), so both sides must be.
    today_equity = [p for p in equity_history if
                    datetime.fromtimestamp(p["t"], tz=state.market_tz).strftime("%Y-%m-%d") == today_str]
    if not today_equity:
        return {"points": []}

    base_equity = today_equity[0]["equity"]
    holdings_value = _live_holdings_value()
    try:
        classifications = await _live_benchmark_classifications(holdings_value)
        sector_etfs = {c[0] for c in classifications.values() if c[0]}
        cap_tier_etfs = {c[1] for c in classifications.values()}

        # Concurrent, not sequential (fixed 2026-08-14, owner report: "takes a
        # long time to open, always has") -- see _fetch_today_etf_bars's own
        # docstring above for the live-measured 28.3s this loop's sequential
        # version produced. Same per-ETF-failure-degrades-to-[] semantics as
        # before, just no longer serialized.
        async def _fetch_one_15m(etf: str):
            try:
                return etf, await state.market_data.get_historical(etf, period="1d", interval="15m")
            except Exception:
                return etf, []

        etf_series: dict[str, list[dict]] = dict(await asyncio.gather(
            *(_fetch_one_15m(etf) for etf in sector_etfs | cap_tier_etfs)))
    except Exception as e:
        logger.warning("Failed to build composition-weighted intraday series: %s", e)
        classifications, etf_series = {}, {}

    # Every ETF weighted_daily_return will actually look up for these
    # holdings -- computed once, since classifications don't change per point.
    required_etfs = {c[0] for c in classifications.values() if c[0]} | {
        c[1] for c in classifications.values()}

    points = []
    for p in today_equity:
        t = p["t"]
        portfolio_pct = (p["equity"] - base_equity) / base_equity * 100 if base_equity else None
        etf_returns_since_open = {}
        for etf, hist in etf_series.items():
            if not hist:
                continue
            base_price = hist[0]["close"]
            # Nearest bar at or before this timestamp
            candidates = [h for h in hist if h.get("timestamp", 0) <= t]
            if candidates and base_price:
                nearest = candidates[-1]
                etf_returns_since_open[etf] = (nearest["close"] - base_price) / base_price
        # Fixed 2026-07-29, live 500 error (KeyError: 'MDY'): weighted_daily_return
        # looks up EVERY etf in required_etfs, not just whichever ones happen to
        # have a bar by this specific timestamp (an ETF's first 15m bar can post
        # later than another's, especially right at/before market open) -- the
        # old check only verified etf_returns_since_open was non-empty, which a
        # partial dict still satisfies right up until the missing key crashes
        # the lookup deep inside weighted_daily_return.
        if holdings_value and classifications and required_etfs <= etf_returns_since_open.keys():
            try:
                blended_pct = weighted_daily_return(
                    holdings_value, classifications, etf_returns_since_open) * 100
            except Exception as e:
                logger.warning("weighted_daily_return failed for a performance-today point: %s", e)
                blended_pct = None
        else:
            blended_pct = None
        points.append({
            "t": t,
            "portfolio_pct": round(portfolio_pct, 2) if portfolio_pct is not None else None,
            "benchmark_pct": round(blended_pct, 2) if blended_pct is not None else None,
        })
    return {"points": points}


@app.get("/api/portfolio-summary")
async def get_portfolio_summary():
    # 2026-07-20 fix: "all-time" trade_history JSONL files include ~3 weeks of leftover
    # local-machine dev/test data (2026-06-25 through 2026-07-10, owned by the pre-migration
    # dev user) that got copied over during the initial Hetzner deploy and never cleaned
    # out -- confirmed via file ownership on the server (uid 1000 = local dev, root = live
    # Hetzner account). Those files contain unrealistic full-capital-sized test trades
    # (e.g. a single $10,000 BUY) that inflated buy_value to ~$209k against a real ~$10k
    # account. Filtered by each trade's own timestamp rather than by filename, since ISO
    # timestamps string-sort correctly and this doesn't depend on any file ever being
    # cleaned up on disk. state.live_account_start (shared with /api/portfolio-health's
    # win-rate query below -- same pollution, same fix) is this install's own real
    # go-live date, self-initializing since 2026-08-20 -- see
    # _get_or_init_account_genesis's docstring.
    trades = [
        t for t in state.trade_logger.get_trade_history(days=None)
        if t.get("timestamp", "") >= state.live_account_start
    ]
    buy_count = 0
    buy_value = 0.0
    sell_count = 0
    sell_value = 0.0
    # classify_trade_signal, not `== "BUY"` (fixed 2026-09-01, full-codebase review) --
    # the JSONL log genuinely contains "STRONG BUY" rows (log_trade writes
    # signal.signal.value, and the promotion path sets Signal.STRONG_BUY), so exact
    # equality silently dropped every high-conviction buy from these counts while the
    # sibling /api/trade-history endpoint counted them via `in ("BUY", "STRONG BUY")` --
    # two endpoints disagreeing about how many trades exist, from the same file. This
    # is the shared helper extracted (GitHub #143) to end exactly that per-reader drift.
    for t in trades:
        value = float(t.get("position_size", 0) or 0)
        is_buy = classify_trade_signal(
            t.get("signal", ""), source="/api/portfolio-summary",
            ticker=t.get("ticker"), file_name="trade_history JSONL")
        if is_buy is True:
            buy_count += 1
            buy_value += value
        elif is_buy is False:
            sell_count += 1
            sell_value += value

    history = []
    broker = state.order_manager.broker
    if broker and hasattr(broker, "get_portfolio_history"):
        try:
            history = await broker.get_portfolio_history()
        except Exception as e:
            logger.warning("Portfolio history fetch failed: %s", e)

    return {
        "buy_count": buy_count, "buy_value": round(buy_value, 2),
        "sell_count": sell_count, "sell_value": round(sell_value, 2),
        "history": history,
    }


def _model_display_name(model: str) -> str:
    """Short name ("Haiku 5.5") from the Settings model list cache (2026-10-13 --
    replaced a hardcoded 4-model map that went stale with every model release).
    Cache read only, never a Models API call; falls back to the raw id."""
    from src.research.model_catalog import FALLBACK_MODELS
    models = []
    try:
        if _AVAILABLE_MODELS_PATH.exists():
            models = json.loads(_AVAILABLE_MODELS_PATH.read_text(encoding="utf-8")).get("models") or []
    except Exception:
        pass
    models = list(models) + FALLBACK_MODELS
    for m in models:
        if m.get("id") == model and m.get("display_name"):
            return m["display_name"].removeprefix("Claude ").strip()
    return model


@app.get("/api/portfolio-health-model")
async def get_portfolio_health_model():
    """Zero-cost, no-Claude-call lookup of which model a Portfolio Health Assessment run
    would currently use -- lets the dashboard show a confirmation prompt with the real
    model name before actually spending a Claude call (2026-07-24, user: accidentally
    opening the Portfolio Summary modal used to fire the assessment immediately with no
    way to back out)."""
    model = state.config["research"].get("model_portfolio_health", "claude-haiku-4-5")
    return {"model": model, "label": _model_display_name(model)}


@app.get("/api/portfolio-health")
async def get_portfolio_health(force: bool = False):
    cache = state.portfolio_health_cache
    now_et = state._now_et()
    if not force and cache.get("generated_at"):
        # Widened 30 min -> effectively once per day (2026-07-20) per direct user feedback:
        # this only ever fires on-demand (no background job calls it), so the real cost
        # driver is how many times the modal gets reopened, not a fixed schedule. Cached
        # for the rest of the same ET trading day once generated, but always treated as
        # stale on the first check of a new day ("refresh in the morning") rather than a
        # flat rolling 24h window, since the underlying inputs (positions, thesis,
        # conviction) genuinely do refresh via the pre-open scan each morning. "Refresh
        # Assessment" (force=true) always bypasses this regardless of either check.
        cached_dt = datetime.fromisoformat(cache["generated_at"])
        if cached_dt.date() == now_et.date():
            return cache

    # Real win/loss determination needs the SQL trade_history table's pnl column —
    # the JSONL log (used by /api/portfolio-summary for buy/sell $ totals) doesn't carry
    # pnl. Same pre-migration pollution as the JSONL fix (2026-07-20): the whole
    # data/aitrading.db file was rsync'd over during the initial Hetzner deploy, and its
    # earliest SELL row is dated 2026-07-07 — before the real 2026-07-12 go-live. Filtered
    # by that cutoff so win_rate reflects only real live-account trades.
    #
    # Split into two figures (2026-07-20, per direct user feedback) rather than one blended
    # number: "all trades since go-live" mixes in trades decided by the pre-2026-07-17
    # Watchlist-based system, which no longer exists — a stat blending two different
    # trading systems' track records isn't a fair read on how the CURRENT logic performs.
    #
    # Grouped by trade_id (2026-07-29 fix) -- see _group_closed_trades's docstring; a
    # position's T1/T2/final tranches must count as one trade's combined outcome, not
    # three separate per-tranche wins/losses.
    async def _win_rate_since(cutoff: str) -> tuple[float, int]:
        trades = await state._closed_trades_since(cutoff)
        closed = len(trades)
        wins = sum(1 for t in trades if t["is_win"])
        return (wins / closed * 100) if closed else 0.0, closed

    win_rate_all_time_pct, closed_all_time = await _win_rate_since(state.live_account_start)
    win_rate_current_arch_pct, closed_current_arch = await _win_rate_since(_CURRENT_ARCHITECTURE_START)

    sector_counts: dict[str, int] = {}
    conviction_values = []
    positions_payload = []
    for ticker, pos in state.portfolio.positions.items():
        sector = pos.sector or "Unknown"
        sector_counts[sector] = sector_counts.get(sector, 0) + 1
        report = state.research_reports.get(ticker, {})
        conviction = report.get("conviction", 0) or 0
        if conviction:
            conviction_values.append(conviction)
        days_held = (now_et.date() - pos.opened_at.date()).days if pos.opened_at else 0
        positions_payload.append({
            "ticker": ticker,
            "thesis": report.get("thesis", ""),
            "fair_value_estimate": report.get("fair_value_estimate", 0.0) or 0.0,
            "margin_of_safety_pct": report.get("margin_of_safety_pct", 0.0) or 0.0,
            "conviction": conviction,
            "unrealized_pnl_pct": pos.unrealized_pnl_pct,
            "days_held": days_held,
        })
    avg_conviction = sum(conviction_values) / len(conviction_values) if conviction_values else 0.0

    portfolio_summary = {
        "total_value": state.portfolio.total_value,
        "cash_pct": state.portfolio.cash_pct,
        "day_pnl_pct": (state.portfolio.day_pnl / state.portfolio.day_start_value * 100)
            if state.portfolio.day_start_value else 0.0,
        "total_pnl_pct": state.portfolio.total_pnl_pct,
        "drawdown_state": state.risk_manager.check_drawdown(state.portfolio),
        "win_rate_all_time_pct": win_rate_all_time_pct,
        "closed_all_time": closed_all_time,
        "win_rate_current_arch_pct": win_rate_current_arch_pct,
        "closed_current_arch": closed_current_arch,
        "avg_conviction": avg_conviction,
        "sector_counts": sector_counts,
        "min_conviction_score": state.config["research"]["min_conviction_score"],
    }

    result = await state.research_engine.recommend_portfolio_health(portfolio_summary, positions_payload)
    if result is None:
        return {"is_fallback": True}

    result["is_fallback"] = False
    result["generated_at"] = now_et.isoformat()
    state.portfolio_health_cache = result
    return result


@app.get("/api/orders")
async def get_orders():
    return [
        {
            "broker_order_id": o.broker_order_id,
            "ticker": o.ticker,
            "side": o.side.value,
            "order_type": o.order_type.value,
            "quantity": o.quantity,
            "limit_price": o.limit_price,
            "stop_price": o.stop_price,
            "status": o.status.value,
            "filled_price": o.filled_price,
            "filled_quantity": o.filled_quantity,
            "submitted_at": o.submitted_at.isoformat() if o.submitted_at else None,
        }
        for o in state.order_manager.active_orders.values()
    ]


@app.post("/api/restart")
async def restart_server():
    logger.info("Server restart requested via UI")
    entry = state.add_ai_log("SYSTEM", "RESTART", "Server restart initiated from dashboard", "info")
    await state.broadcast({"type": "ai_log", "entry": entry})

    async def _do_restart():
        await asyncio.sleep(1.5)
        import subprocess
        subprocess.Popen(
            [sys.executable, str(Path(__file__).parent.parent / "start.py"), "--mode", "web", "--no-browser"],
            start_new_session=True,
        )

    asyncio.create_task(_do_restart())
    return {"status": "restarting"}


def _deep_dive_report_dict(report) -> dict:
    """Shared dict shape for a completed (non-fallback) DeepDiveReport, extracted (2026-07-19)
    from _run_manual_deep_dive so the new On-Deck-entry auto-trigger (_maybe_auto_deep_dive)
    can populate state.deep_dive_reports identically without a second copy of this ~25-field
    literal. Pure function, no side effects — caller handles caching/broadcasting."""
    return {
        "ticker": report.ticker,
        "company_name": report.company_name,
        "generated_at": report.generated_at.isoformat(),
        "signal": report.signal,
        "conviction_score": report.conviction_score,
        "thesis": report.thesis,
        "valuation_analysis": report.valuation_analysis,
        "fair_value_estimate": report.fair_value_estimate,
        "margin_of_safety_pct": report.margin_of_safety_pct,
        "entry_price": report.entry_price,
        "stop_loss": report.stop_loss,
        "risk_factors": report.risk_factors,
        "technical_analysis": report.technical_analysis,
        "competitive_moat": report.competitive_moat,
        "growth_outlook": report.growth_outlook,
        "catalysts": report.catalysts,
        "risk_scenarios": report.risk_scenarios,
        "entry_zone_low": report.entry_zone_low,
        "entry_zone_high": report.entry_zone_high,
        "monitoring_checklist": report.monitoring_checklist,
        "enhanced_reasoning": report.enhanced_reasoning,
        "peer_comparison": getattr(report, "peer_comparison", ""),
        "management_quality": getattr(report, "management_quality", ""),
        "macro_sensitivity": getattr(report, "macro_sensitivity", ""),
        "historical_patterns": getattr(report, "historical_patterns", ""),
        "expected_return_6m": getattr(report, "expected_return_6m", 0.0),
        "expected_return_12m": getattr(report, "expected_return_12m", 0.0),
        "is_deeper_dive": getattr(report, "is_deeper_dive", False),
        "is_fallback": False,
    }


@app.post("/api/deep-dive")
async def manual_deep_dive(payload: dict):
    ticker = payload.get("ticker", "").upper().strip()
    if not ticker:
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail="ticker required")
    asyncio.create_task(_run_manual_deep_dive(ticker))
    return {"status": "started", "ticker": ticker}


async def _run_manual_deep_dive(ticker: str):
    entry = state.add_ai_log(ticker, "DEEP DIVE", f"Manual deep dive started for {ticker}", "neutral")
    await state.broadcast({"type": "ai_log", "entry": entry})
    if ticker not in state.research_engine.reports:
        try:
            await state.research_engine.analyze_stock(ticker)
        except Exception as e:
            entry = state.add_ai_log(ticker, "DEEP DIVE", f"Pre-scan failed for {ticker}: {e}", "negative")
            await state.broadcast({"type": "ai_log", "entry": entry})
            return
    try:
        report = await state.research_engine.deep_dive_analysis(ticker)
        if report:
            if report.is_fallback:
                entry = state.add_ai_log(ticker, "DEEP DIVE",
                    f"⚠ Deep dive failed — AI unavailable. Reason: {report.fallback_reason}", "negative")
                await state.broadcast({"type": "ai_log", "entry": entry})
                await state.broadcast({"type": "deep_dive_failed", "ticker": ticker, "reason": report.fallback_reason})
                return
            state.deep_dive_reports[ticker] = _deep_dive_report_dict(report)
            asyncio.create_task(asyncio.to_thread(_save_dd_cache, state.deep_dive_reports))
            await state.broadcast({"type": "deep_dive_report", "ticker": ticker, "report": state.deep_dive_reports[ticker]})
            entry = state.add_ai_log(ticker, "DEEP DIVE", f"Deep dive complete for {ticker}", "positive")
            await state.broadcast({"type": "ai_log", "entry": entry})
    except Exception as e:
        entry = state.add_ai_log(ticker, "DEEP DIVE", f"Deep dive failed for {ticker}: {e}", "negative")
        await state.broadcast({"type": "ai_log", "entry": entry})


async def _run_manual_deeper_dive(ticker: str):
    entry = state.add_ai_log(ticker, "DEEPER DIVE", f"Deeper dive started for {ticker}...", "neutral")
    await state.broadcast({"type": "ai_log", "entry": entry})
    try:
        report = await state.research_engine.deeper_dive_analysis(ticker)
        if report:
            if report.is_fallback:
                entry = state.add_ai_log(ticker, "DEEPER DIVE",
                    f"⚠ Deeper dive failed — AI unavailable. Reason: {report.fallback_reason}", "negative")
                await state.broadcast({"type": "ai_log", "entry": entry})
                await state.broadcast({"type": "deep_dive_failed", "ticker": ticker, "reason": report.fallback_reason})
                return
            state.deep_dive_reports[ticker] = {
                "ticker": ticker,
                "company_name": report.company_name,
                "generated_at": report.generated_at.isoformat(),
                "signal": report.signal,
                "conviction_score": report.conviction_score,
                "thesis": report.thesis,
                "valuation_analysis": report.valuation_analysis,
                "fair_value_estimate": report.fair_value_estimate,
                "margin_of_safety_pct": report.margin_of_safety_pct,
                "entry_price": report.entry_price,
                "stop_loss": report.stop_loss,
                "risk_factors": report.risk_factors,
                "technical_analysis": report.technical_analysis,
                "competitive_moat": report.competitive_moat,
                "growth_outlook": report.growth_outlook,
                "catalysts": report.catalysts,
                "risk_scenarios": report.risk_scenarios,
                "entry_zone_low": report.entry_zone_low,
                "entry_zone_high": report.entry_zone_high,
                "monitoring_checklist": report.monitoring_checklist,
                "enhanced_reasoning": report.enhanced_reasoning,
                "peer_comparison": report.peer_comparison,
                "management_quality": report.management_quality,
                "macro_sensitivity": report.macro_sensitivity,
                "historical_patterns": report.historical_patterns,
                "expected_return_6m": report.expected_return_6m,
                "expected_return_12m": report.expected_return_12m,
                "is_deeper_dive": True,
                "is_fallback": False,
            }
            asyncio.create_task(asyncio.to_thread(_save_dd_cache, state.deep_dive_reports))
            await state.broadcast({"type": "deep_dive_report", "ticker": ticker, "report": state.deep_dive_reports[ticker]})
            entry = state.add_ai_log(ticker, "DEEPER DIVE",
                f"Deeper dive complete — E[r] 6m: {report.expected_return_6m:+.1f}% | 12m: {report.expected_return_12m:+.1f}%",
                "positive")
            await state.broadcast({"type": "ai_log", "entry": entry})
    except Exception as e:
        entry = state.add_ai_log(ticker, "DEEPER DIVE", f"Deeper dive failed for {ticker}: {e}", "negative")
        await state.broadcast({"type": "ai_log", "entry": entry})


@app.post("/api/deeper-dive")
async def deeper_dive(payload: dict):
    ticker = payload.get("ticker", "").upper().strip()
    if not ticker:
        return {"status": "error", "detail": "ticker required"}
    asyncio.create_task(_run_manual_deeper_dive(ticker))
    return {"status": "started", "ticker": ticker}


@app.post("/api/manual-buy")
async def manual_buy(payload: dict):
    from fastapi import HTTPException
    ticker = payload.get("ticker", "").upper().strip()
    # Guarded (fixed 2026-08-09, GitHub #69) -- every other validation failure in this
    # endpoint (missing ticker, non-positive dollars, broker not connected, bad quote,
    # invalid stop) is deliberately caught and turned into a clean HTTPException(400,
    # ...); a non-numeric dollars value used to raise an unguarded ValueError instead,
    # which FastAPI's default handler turns into a generic 500 with no indication of
    # what was actually wrong, unlike every neighboring check in this same function.
    try:
        dollars = float(payload.get("dollars", 0))
    except (ValueError, TypeError):
        raise HTTPException(status_code=400, detail="dollars must be a number")
    # NaN guard (found in a same-day recheck) -- float() happily parses the literal
    # string "nan" with no exception, and NaN's broken comparison semantics
    # (nan <= 0 is always False) meant it would slip straight past the very check
    # right below this. Downstream, `min(dollars, max_size)` returns NaN itself
    # (Python's min/max just return whichever argument comes first when either side
    # is NaN), poisoning position_dollars/shares with NaN all the way into a real
    # trade confirmation -- the same class of bug as GitHub #65's conviction_score
    # NaN guard, just reachable through a different field.
    if math.isnan(dollars):
        raise HTTPException(status_code=400, detail="dollars must be a number")
    if not ticker or dollars <= 0:
        raise HTTPException(status_code=400, detail="ticker and dollars required")
    if not state.broker_connected:
        raise HTTPException(status_code=400, detail="Broker not connected")

    try:
        quote = await state.market_data.get_quote(ticker)
        price = quote.price
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not fetch price for {ticker}: {e}")

    if not price or price <= 0:
        raise HTTPException(status_code=400, detail=f"Invalid price for {ticker}")

    # Fallbacks match config/settings.yaml (aligned 2026-09-01, full-codebase review) --
    # t2/t3 previously read 10.0/17.0 here against the yaml's 7.0/9.0.
    tp_cfg = state.config.get("take_profit", {})
    stop_loss_pct = tp_cfg.get("stop_loss_pct", 5.0)
    t1_pct = tp_cfg.get("t1_pct", 5.0)
    t2_pct = tp_cfg.get("t2_pct", 7.0)
    t3_pct = tp_cfg.get("t3_pct", 9.0)

    if stop_loss_pct <= 0:
        raise HTTPException(status_code=400, detail="stop_loss_pct must be > 0 — check Settings")

    stop = round(price * (1 - stop_loss_pct / 100), 2)
    if stop <= 0 or stop >= price:
        raise HTTPException(status_code=400, detail=f"Computed stop loss ${stop:.2f} is invalid for price ${price:.2f}")
    targets = [
        round(price * (1 + t1_pct / 100), 2),
        round(price * (1 + t2_pct / 100), 2),
        round(price * (1 + t3_pct / 100), 2),
    ]

    from src.research.engine import ResearchReport, Signal, RiskLevel
    report = ResearchReport(
        ticker=ticker,
        company_name=ticker,
        generated_at=datetime.now(),
        conviction_score=10,
        signal=Signal.BUY,
        risk_level=RiskLevel.MODERATE,
        thesis="Manual buy order",
        fundamental_summary="",
        insider_summary="",
        news_summary="",
        competitive_summary="",
        risk_factors="",
        recommended_action="BUY",
        entry_price=price,
        position_size_pct=0,
        stop_loss=stop,
        take_profit_targets=targets,
    )

    # Sector populated here (fixed 2026-08-24, GitHub #79) -- without a real sector,
    # check_sector_concentration()'s own `if not sector: return True` early-out always
    # passes, silently letting a manual buy bypass the sector cap the automated On Deck
    # path already enforces (GitHub #42). Same real, cheap (no Claude call) lookup
    # analyze_stock() itself uses, same fail-open-on-fetch-error pattern already
    # established at _run_sma_trend_scan's own get_financials call site -- a data-fetch
    # hiccup must not hard-block a manual buy, it just falls back to today's unchecked
    # behavior for that one request.
    try:
        financials = await state.market_data.get_financials(ticker)
        report.sector = getattr(financials, "sector", "") or ""
    except Exception:
        pass

    if not state.risk_manager.check_all_rules(report, state.portfolio):
        raise HTTPException(status_code=400, detail="Trade rejected by risk management (cash reserve, sector limits, or drawdown rules)")

    max_size = state.risk_manager.calculate_position_size(price, stop, state.portfolio.total_value)
    position_dollars = min(dollars, max_size)
    shares = round(position_dollars / price, 6)

    from src.decision.signal_generator import TradeSignal
    from src.research.engine import Signal as Sig
    signal = TradeSignal(
        ticker=ticker,
        signal=Sig.BUY,
        conviction=10,
        entry_price=price,
        stop_loss=stop,
        take_profit_targets=targets,
        position_size_pct=round(position_dollars / state.portfolio.total_value * 100, 2),
        position_size_dollars=position_dollars,
        shares=shares,
        reasoning="Manual buy",
        research_report=report,
        generated_at=datetime.now(),
        should_execute=True,
    )

    import uuid as _uuid_mod
    conf_id = f"manual_{ticker}_{_uuid_mod.uuid4().hex[:8]}"
    state.pending_confirmations[conf_id] = {"signal": signal, "created_at": datetime.now()}

    # Earnings warning (fixed 2026-08-08, GitHub #54) -- CLAUDE.md has documented this as
    # a real behavior ("Manual buys show an amber warning banner but still allow the user
    # to proceed") since _earnings_soon() was first built, but this endpoint -- the real,
    # live manual-buy path (the "+ Trade" button / submitManualBuy(), as opposed to the
    # dead WS execute_buy/requestTrade flow the pre-built #earningsWarning banner element
    # was actually wired to) -- never called it at all. Advisory only, matching the
    # documented behavior: never blocks the buy, just surfaces the date for the frontend
    # to render as a warning.
    earnings_soon, earnings_date = await state._earnings_soon(ticker)

    return {
        "confirmation_id": conf_id,
        "ticker": ticker,
        "price": price,
        "shares": shares,
        "dollars": position_dollars,
        "stop_loss": stop,
        "targets": targets,
        "capped": position_dollars < dollars,
        "earnings_warning": f"Earnings on {earnings_date}" if earnings_soon else None,
        # Market buy pause (2026-11-21) -- advisory only, like the earnings warning: the
        # pause blocks automatic buys, never a manual one.
        "market_pause_warning": state.market_pause.reason if state._market_pause_active() else None,
    }


@app.post("/api/manual-short")
async def manual_short(payload: dict):
    """+ Trade's SHORT tab, step 1 (2026-12-08): the quote. Places nothing; the WS confirm_short opens it."""
    from fastapi import HTTPException
    try:
        return await state._manual_short_quote(payload.get("ticker", ""), payload.get("dollars"), payload.get("shares"))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/shortable/{ticker}")
async def shortable(ticker: str):
    """Can this stock be shorted at Alpaca? (2026-12-08, owner: the research couldn't tell.) One free asset read;
    the bot shorts easy-to-borrow stocks only."""
    t = (ticker or "").strip().upper()
    if not state.broker_connected or not state.order_manager:
        return {"ticker": t, "error": "Broker not connected"}
    try:
        flags = await state.order_manager.broker.get_asset_flags(t)
    except Exception as e:
        return {"ticker": t, "error": f"Couldn't ask Alpaca ({e})"}
    ok = bool(flags.get("tradable") and flags.get("shortable") and flags.get("easy_to_borrow"))
    text = ("Alpaca will let it be shorted (easy to borrow, no borrow fee)" if ok
            else "Alpaca won't let it be shorted" if not flags.get("shortable") or not flags.get("tradable")
            else "Hard to borrow at Alpaca -- the bot only shorts easy-to-borrow stocks")
    return {"ticker": t, **flags, "can_short": ok, "held_short": t in state._short_book, "text": text}


@app.get("/api/keys/masked")
async def get_keys_masked():
    env_path = Path(__file__).parent.parent / ".env"
    keys = {}
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            k, _, v = line.partition('=')
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            keys[k] = v
    result = {}
    for k in ["ANTHROPIC_API_KEY", "ALPACA_API_KEY", "ALPACA_SECRET_KEY", "ALPACA_BASE_URL", "FINNHUB_API_KEY", "NEWSAPI_API_KEY"]:
        result[k] = _mask_key(k, keys.get(k, ""))      # GitHub #172: never the secret itself
    return result


@app.post("/api/keys")
async def save_keys(payload: dict):
    env_path = Path(__file__).parent.parent / ".env"
    existing = {}
    lines = []
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith('#') and '=' in stripped:
                k, _, v = stripped.partition('=')
                existing[k.strip()] = len(lines)
            lines.append(line)

    allowed = {"ANTHROPIC_API_KEY", "ALPACA_API_KEY", "ALPACA_SECRET_KEY", "ALPACA_BASE_URL", "FINNHUB_API_KEY", "NEWSAPI_API_KEY"}
    # GitHub #183 (2026-12-02): every value is one line with no spaces, checked before anything is written -- a
    # newline would add arbitrary extra lines to .env.
    for k, v in payload.items():
        if k in allowed and str(v).strip() and not _key_value_ok(str(v).strip()):
            return JSONResponse({"status": "error", "error": f"{k}: a key can't contain spaces or line breaks"},
                                status_code=400)
    changed: set[str] = set()
    for k, v in payload.items():
        if k not in allowed:
            continue
        v = str(v).strip()
        if not v:
            continue
        new_line = f"{k}={v}"
        if k in existing:
            lines[existing[k]] = new_line
        else:
            lines.append(new_line)
        os.environ[k] = v
        changed.add(k)

    env_path.write_text('\n'.join(lines) + '\n', encoding="utf-8")

    # Hot-swap live clients so the server doesn't need a restart
    if "ANTHROPIC_API_KEY" in changed:
        import anthropic as _anthropic
        from src.research.ai_cost_tracker import CostTrackingClient as _CTC
        # Re-wrapped in CostTrackingClient (fixed 2026-08-31, full-codebase
        # review) -- ResearchEngine.__init__ is the canonical construction and
        # always wraps, but this hot-swap installed a bare client, so every
        # sequential-path Claude call after a key edit silently vanished from the
        # AI-cost badge/history until the next restart.
        state.research_engine.client = _CTC(
            _anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"]),
            state.research_engine.cost_tracker)
        state.has_claude = True
        state.stock_delay = 15

    if changed & {"ALPACA_API_KEY", "ALPACA_SECRET_KEY", "ALPACA_BASE_URL"}:
        import alpaca_trade_api as tradeapi
        broker = state.order_manager.broker
        if broker is not None:
            api_key = os.getenv("ALPACA_API_KEY", "")
            secret  = os.getenv("ALPACA_SECRET_KEY", "")
            base_url = os.getenv("ALPACA_BASE_URL", "") or (
                "https://paper-api.alpaca.markets" if broker.paper else "https://api.alpaca.markets"
            )
            broker.api = tradeapi.REST(api_key, secret, base_url, api_version="v2")
            # broker.paper follows the endpoint actually in use (2026-08-31,
            # full-codebase review) -- editing ALPACA_BASE_URL here changes which
            # account gets traded, but broker.paper (the flag that stamps
            # is_paper on every logged trade, backing the tax report's
            # paper-exclusion guarantee) previously never moved with it: pointing
            # this at the live endpoint without also flipping
            # trading.paper_trading stamped every real-money trade as paper and
            # excluded it from Form 8949. See AlpacaBroker.connect()'s matching
            # reconcile.
            _effective_paper = "paper-api.alpaca.markets" in base_url
            if _effective_paper != broker.paper:
                logger.warning(
                    "API-keys hot-swap: broker.paper=%s contradicts the Alpaca endpoint "
                    "now in use (%s) — trusting the endpoint: paper=%s",
                    broker.paper, base_url, _effective_paper)
                broker.paper = _effective_paper
            # GitHub #183: the live fill stream keeps the credentials it started with. Orders and polling use the
            # new keys at once; say plainly that the stream needs a restart.
            _ke = state.add_ai_log("SYSTEM", "SYSTEM", "Alpaca keys changed: orders and the 10 s checks use the "
                                   "new keys now; restart the bot so the live fill stream uses them too",
                                   "warning")
            await state.broadcast({"type": "ai_log", "entry": _ke})

    if "FINNHUB_API_KEY" in changed:
        state.market_data.finnhub_key = os.environ["FINNHUB_API_KEY"]
        state.news_feed.finnhub_key   = os.environ["FINNHUB_API_KEY"]

    if "NEWSAPI_API_KEY" in changed:
        state.news_feed.newsapi_key = os.environ["NEWSAPI_API_KEY"]

    return {"status": "ok"}


@app.post("/api/pause")
async def pause_trading():
    """Pause (GitHub #78 fix, 2026-08-24, ported from AICryptoTrading's identical,
    already-working feature) -- stops every AI-spend loop (position_monitor_loop,
    position_deep_dive_loop, auto_scan_loop, near_miss_monitor_loop, the pre-open/
    midday batch paths). Zero Claude calls. position_update_loop keeps running --
    held positions stay fully protected (stop-loss/trailing-stop/protection-gap
    checks/exit-order sync) -- see run_status()'s own docstring for the full
    paused/stopped split. Persists to disk so this survives a restart/Apply
    Update, unlike the pre-existing WebSocket "pause"/"resume" commands, which
    never called _save_run_state() at all."""
    state.paused = True
    state._save_run_state()
    entry = state.add_ai_log("SYSTEM", "SYSTEM",
        "Trading paused — no scans or AI analysis will run until resumed.", "warning")
    await state.broadcast({"type": "ai_log", "entry": entry})
    await state.broadcast({"type": "run_status", "run_status": state.run_status()})
    return {"status": "paused", "run_status": state.run_status()}


@app.post("/api/resume")
async def resume_trading():
    """Counterpart to /api/pause -- clears paused only (does not affect stopped)."""
    state.paused = False
    state._save_run_state()
    entry = state.add_ai_log("SYSTEM", "SYSTEM",
        "Trading resumed — scans and AI analysis active again.", "info")
    await state.broadcast({"type": "ai_log", "entry": entry})
    await state.broadcast({"type": "run_status", "run_status": state.run_status()})
    return {"status": "resumed", "run_status": state.run_status()}


@app.post("/api/stop")
async def stop_trading():
    """Full stop (GitHub #78 fix, 2026-08-24, ported from AICryptoTrading's
    identical, already-working feature) -- every loop halts, including
    position_update_loop -- no broker-side position management of any kind
    happens while stopped, on top of everything /api/pause already blocks.
    Deliberately does NOT kill the process itself (same reasoning as
    AICryptoTrading's own /api/stop) -- a real process kill has no self-service
    recovery path for a non-technical operator (no dashboard to reach, no button
    to click, only SSH+systemctl); this way the dashboard and Start System button
    stay reachable, with the exact same real-world effect (zero AI spend, zero
    broker-side management) while stopped."""
    state.stopped = True
    state._save_run_state()
    entry = state.add_ai_log("SYSTEM", "SYSTEM",
        "Trading STOPPED — no scans, AI analysis, or position management (stop-loss/"
        "trailing-stop/take-profit) will run until Start System is clicked.", "warning")
    await state.broadcast({"type": "ai_log", "entry": entry})
    await state.broadcast({"type": "run_status", "run_status": state.run_status()})
    return {"status": "stopped", "run_status": state.run_status()}


@app.post("/api/start")
async def start_trading():
    """Clears both stopped and paused -- the counterpart to /api/stop, brings the
    system back to fully running from either a pause or a full stop."""
    state.paused = False
    state.stopped = False
    state._save_run_state()
    entry = state.add_ai_log("SYSTEM", "SYSTEM",
        "Trading started — all systems running normally.", "success")
    await state.broadcast({"type": "ai_log", "entry": entry})
    await state.broadcast({"type": "run_status", "run_status": state.run_status()})
    return {"status": "running", "run_status": state.run_status()}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    # Auth gate (2026-07-22, GitHub #13) -- BaseHTTPMiddleware (what @app.middleware("http")
    # compiles to) only ever processes "http"-scope ASGI connections, so _auth_gate above
    # never runs for this route at all; the WebSocket needs its own explicit check.
    # websocket.session is already populated at this point -- SessionMiddleware operates on
    # both "http" and "websocket" scope types and runs before the route handler regardless of
    # accept() having been called yet, so this check (and the close-without-accepting on
    # failure) works correctly.
    if not websocket.session.get("authenticated"):
        await websocket.close(code=4401)
        return
    await websocket.accept()
    state.connected_clients.append(websocket)

    # research_reports intentionally omitted — fetched lazily via GET /api/research-reports
    # (see that endpoint's docstring for why).
    await websocket.send_json(await state.get_init_payload())

    try:
        while True:
            data = await websocket.receive_json()
            cmd = data.get("command")

            if cmd == "pause":
                # Fixed 2026-08-24 (GitHub #78 investigation) -- this WS path never
                # called _save_run_state() at all, so a pause set here silently
                # un-paused on the very next restart/Apply Update with no warning,
                # exactly the gap the paused/stopped feature's own design comment
                # says persistence exists to close. The dashboard's own Pause button
                # now calls POST /api/pause instead (see that endpoint's docstring),
                # but this command is kept working the same way for any other caller.
                state.paused = True
                state._save_run_state()
                await state.broadcast({"type": "paused", "paused": True})
                await state.broadcast({"type": "run_status", "run_status": state.run_status()})
            elif cmd == "resume":
                state.paused = False
                state._save_run_state()
                await state.broadcast({"type": "paused", "paused": False})
                await state.broadcast({"type": "run_status", "run_status": state.run_status()})
            elif cmd == "get_portfolio":
                await websocket.send_json({"type": "portfolio", "portfolio": state.get_portfolio_snapshot()})
            elif cmd == "set_max_positions":
                val = int(data.get("value", 10))
                val = max(1, min(50, val))
                state.config.setdefault("portfolio", {})["max_positions"] = val
                await state.broadcast({"type": "max_positions", "value": val})
                entry = state.add_ai_log("SYSTEM", "CONFIG",
                    f"Max stock positions changed to {val}", "info")
                await state.broadcast({"type": "ai_log", "entry": entry})
                logger.info("Max positions updated to %d", val)
            elif cmd == "remove_on_deck":
                await state.remove_on_deck_candidate(
                    data.get("ticker", ""), data.get("permanent", False), data.get("days", 1),
                    data.get("note", ""))
            elif cmd in ("execute_buy", "confirm_buy", "execute_sell", "cover_short", "cancel_order"):
                await state.handle_trade_command(data, websocket)

    except WebSocketDisconnect:
        if websocket in state.connected_clients:
            state.connected_clients.remove(websocket)


def _ensure_wal_mode(db_path: str) -> None:
    """Switches the shared SQLite database to WAL (write-ahead log) journal mode, once,
    at every startup (2026-08-19, live incident) -- see _SQLITE_TIMEOUT_SECS's own
    comment above for the real crash this pairs with: _run_pre_open_batch died with
    sqlite3.OperationalError: database is locked ~19 minutes into a live run, silently
    killing that morning's On Deck refresh. Rollback-journal mode (SQLite's default)
    lets one writer's transaction block every other reader AND writer for its duration;
    WAL mode lets readers and a single writer proceed concurrently without blocking
    each other, which is the dominant source of contention in an app this size --
    position_update_loop, ai_log persistence, trade history writes, and the watchlist
    cursor write that actually crashed all touch this same file from independent async
    loops with no coordination between them. WAL mode is a property of the database
    FILE itself (stored in its header), not the connection -- setting it once here
    covers every connection this app opens afterward (sync sqlite3 in
    watchlist_manager.py/benchmark_store.py/this file, and aiosqlite in portfolio.py),
    regardless of which module's connection happens to open the file first. Idempotent
    and cheap to call unconditionally on every startup -- querying an already-WAL
    database for its journal_mode is a no-op, not a real migration each time."""
    import sqlite3 as _sqlite3
    conn = _sqlite3.connect(db_path, timeout=_SQLITE_TIMEOUT_SECS)
    try:
        row = conn.execute("PRAGMA journal_mode=WAL;").fetchone()
        logger.info("Database journal mode: %s (%s)", row[0] if row else "?", db_path)
    finally:
        conn.close()


@app.on_event("startup")
async def startup():
    Path("data").mkdir(exist_ok=True)
    _ensure_wal_mode(state.config.get("database", {}).get("path", "data/aitrading.db"))
    state.deep_dive_reports = _load_dd_cache()
    if state.deep_dive_reports:
        logger.info("Restored %d deep dive report(s) from cache", len(state.deep_dive_reports))
    state.price_direction = _load_price_direction_cache()
    if state.price_direction:
        logger.info("Restored %d price direction(s) from cache", len(state.price_direction))
    state.research_reports = _load_report_cache()
    if state.research_reports:
        logger.info("Restored %d research report(s) from cache", len(state.research_reports))
        # Rebuild in-memory ResearchReport objects so deep_dive_analysis() works after restart
        from src.research.engine import ResearchReport, Signal, RiskLevel
        _sig_map = {s.value: s for s in Signal}
        _risk_map = {r.value: r for r in RiskLevel}
        for _ticker, _d in state.research_reports.items():
            try:
                state.research_engine.reports[_ticker] = ResearchReport(
                    ticker=_ticker,
                    company_name=_d.get("company_name", _ticker),
                    generated_at=datetime.fromisoformat(_d["generated_at"]) if "generated_at" in _d else datetime.now(),
                    conviction_score=_d.get("conviction", 0),
                    signal=_sig_map.get(_d.get("signal", "HOLD"), Signal.HOLD),
                    risk_level=_risk_map.get(_d.get("risk_level", "MODERATE"), RiskLevel.MODERATE),
                    thesis=_d.get("thesis", ""),
                    fundamental_summary=_d.get("fundamental_summary", ""),
                    insider_summary=_d.get("insider_summary", ""),
                    news_summary=_d.get("news_summary", ""),
                    competitive_summary=_d.get("competitive_summary", ""),
                    risk_factors=_d.get("risk_factors", ""),
                    recommended_action=_d.get("signal", "HOLD"),
                    entry_price=_d.get("entry_price", 0.0),
                    position_size_pct=_d.get("position_size_pct", 0.0),
                    stop_loss=_d.get("stop_loss", 0.0),
                    take_profit_targets=_d.get("take_profit_targets", []),
                    time_horizon=_d.get("time_horizon", ""),
                    reasoning=_d.get("reasoning", ""),
                    sector=_d.get("sector", ""),
                    fair_value_estimate=_d.get("fair_value_estimate", 0.0),
                    margin_of_safety_pct=_d.get("margin_of_safety_pct", 0.0),
                    atr_pct=_d.get("atr_pct", 0.0),
                    # Read the persisted flag, never a hardcoded False (fixed
                    # 2026-09-01, full-codebase review). _persist_report deliberately
                    # stores is_fallback (GitHub #81) precisely so a cached rule-based
                    # report stays identifiable, but this rebuild threw it away and
                    # stamped every restored object as a genuine AI report. A cached
                    # fallback (capped HOLD, conviction 0) therefore came back as a
                    # "real" conviction-0 report, and the conviction-drop auto-close
                    # branch -- whose ONLY protection against acting on fallback data
                    # is `not getattr(report, "is_fallback", False)` (GitHub #97) --
                    # would then force-liquidate a perfectly healthy held position on
                    # the first tick after a restart. atr_pct was dropped the same way,
                    # silently disabling the volatility bound for any consumer of a
                    # restored report (CLAUDE.md: it "must be carried onto every
                    # candidate/report dict copy ... or the bound silently turns off").
                    is_fallback=_d.get("is_fallback", False),
                )
            except Exception as _e:
                logger.warning("Could not restore ResearchReport for %s: %s", _ticker, _e)
        logger.info("Rebuilt %d ResearchReport objects in engine from cache", len(state.research_engine.reports))
    await state.portfolio.initialize()
    await state.connect_broker()
    await state.order_manager.start_trade_updates_stream()

    # Remove any watchlist stocks already held as positions — they don't need a slot
    held = set(state.portfolio.positions.keys())
    for ticker in held:
        if ticker in await state.watchlist_manager.get_active_tickers():
            await state.watchlist_manager.remove(ticker)
            logger.info("Startup cleanup: removed held position %s from watchlist", ticker)

    # Manual On Deck removals (2026-07-18) — loaded before near_miss_candidates so a ticker
    # that's both in the restored cache AND currently blocked (e.g. blocked, then the cache
    # was saved again by something else before the block was checked) gets caught below.
    state.on_deck_blocked = _load_on_deck_blocked()
    if state.on_deck_blocked:
        logger.info("Restored %d manually-blocked On Deck ticker(s)", len(state.on_deck_blocked))

    state.on_deck_notes = _load_on_deck_notes()
    if state.on_deck_notes:
        logger.info("Restored %d On Deck note(s)", len(state.on_deck_notes))

    state._track2_declines = _load_track2_declines()
    if state._track2_declines:
        logger.info("Restored %d Track 2 decline(s)", len(state._track2_declines))
    state._stress_dip_state = _load_stress_dip_state()
    state._stress_dip_book = _load_stress_dip_book()
    state._short_state = _load_short_mirror_json(_SHORT_MIRROR_STATE_PATH, "short mirror state")
    state._short_book = _load_short_mirror_json(_SHORT_MIRROR_BOOK_PATH, "short mirror book")
    if state._stress_dip_book:
        logger.info("Restored %d stress dip-buyer position record(s)", len(state._stress_dip_book))

    state.market_pause = _load_market_pause_state()
    if state.market_pause.active:
        logger.info("Restored market pause: ON since %s", state.market_pause.since)

    state.on_deck_stale_dip_low = _load_on_deck_stale_dip_low()
    if state.on_deck_stale_dip_low:
        logger.info("Restored %d known-stale dip low(s)", len(state.on_deck_stale_dip_low))

    state.buy_reasoning = _load_buy_reasoning()
    if state.buy_reasoning:
        logger.info("Restored buy reasoning for %d ticker(s)", len(state.buy_reasoning))

    # Event-monitor cooldown (2026-07-30, real-cost fix) -- restoring this across a
    # restart is what actually matters: without it, ANY restart (even one deploying an
    # urgent, unrelated safety fix) wiped every ticker's cooldown clock, causing an
    # immediate real Claude re-fire for a condition that had just been checked minutes
    # earlier. Live-caught the same day: 3 same-day restarts each re-fired ONB's/GEN's
    # event-triggered re-analysis within seconds of startup.
    state._event_monitor_cooldown, state._loss_event_worst_pct = _load_event_monitor_cooldown()
    if state._event_monitor_cooldown:
        logger.info(
            "Restored event-monitor cooldown for %d ticker(s)", len(state._event_monitor_cooldown))

    # Mid-day re-scan fired tracker (2026-07-31 incident) -- restoring this across a
    # restart is what actually matters: without it, a restart occurring after a
    # configured slot's time had already passed for the day re-fires that slot again,
    # possibly concurrently with another still-running mid-day scan. Live-caught
    # deploying this very feature (see docs/CLAUDE_HISTORY.md).
    state._midday_scan_fired = _load_midday_scan_fired()
    if state._midday_scan_fired:
        logger.info("Restored mid-day scan fired state: %s", state._midday_scan_fired)

    state.promotion_attempts = _load_promotion_attempts()
    if state.promotion_attempts:
        logger.info("Restored %d promotion attempt(s) from cache", len(state.promotion_attempts))

    state.active_signals = _load_active_signals()
    if state.active_signals:
        logger.info("Restored %d active signal(s) from cache", len(state.active_signals))

    state.performance_history = _load_performance_history()
    if state.performance_history:
        logger.info("Restored %d day(s) of performance history", len(state.performance_history))

    # On Deck now persists across restarts and calendar days (2026-07-17) — load the
    # cross-day cache first (primary source), then run the existing same-day backfill as a
    # supplementary self-heal for tickers analyzed since the cache was last saved (e.g. a
    # restart mid-pre-open-run); that function already skips any ticker already present, so
    # loading the on_deck_cache first is what makes it "supplement, don't duplicate."
    state.near_miss_candidates = _load_on_deck_cache()
    for _t in list(state.near_miss_candidates.keys()):
        if state._is_on_deck_blocked(_t):
            state.near_miss_candidates.pop(_t, None)
    for _t in list(state.near_miss_candidates.keys()):
        if _t in state.portfolio.positions:
            state.near_miss_candidates.pop(_t, None)
    for _t in list(state.near_miss_candidates.keys()):
        # 2026-07-28 -- a ticker that went wash-sale-blocked before a restart (or was
        # already blocked when this exact cache was last saved) shouldn't come back from
        # the cache load either; every other population/eviction path is guarded the same
        # way, this closes the one restoration itself could otherwise reintroduce.
        if state._wash_sale_blocked(_t):
            state.near_miss_candidates.pop(_t, None)
    if state.near_miss_candidates:
        logger.info("Restored %d On Deck candidate(s) from cross-day cache",
                    len(state.near_miss_candidates))

    # Restored candidates from before the 2026-07-18 price-history-on-add change never got a
    # real backfill — they'd otherwise sit on the synthetic debug chart indefinitely (it only
    # gets replaced once 2+ real live ticks land). One-time catch-up: any restored candidate
    # still showing an empty real price_history gets the same real ~30-day backfill a brand
    # new candidate gets. Sequential, not concurrent — this list is small (On Deck candidates
    # only, not the full universe) and startup isn't latency-sensitive enough to need
    # asyncio.gather here.
    _catchup_ran = False
    for _t, _nm in state.near_miss_candidates.items():
        if not _nm.get("price_history"):
            _nm["price_history"] = await state._fetch_price_history(_t, _nm.get("last_price"))
            _catchup_ran = True
    if _catchup_ran:
        # FIXED 2026-07-18: this loop only ever updated the in-memory dict — nothing here
        # persisted the result, so every restart silently redid the same backfill in memory
        # and lost it again on the NEXT restart (the on-disk cache never actually gained the
        # real data). Caught live: WMB/JPM/META/PM had all been through this catch-up
        # multiple times today, yet their persisted price_history was still empty. Saving
        # here makes the backfill actually stick.
        await asyncio.to_thread(_save_on_deck_cache, dict(state.near_miss_candidates))
        logger.info("Persisted retroactive price_history backfill to on_deck_cache.json")

    _nm_added = await state._backfill_near_miss_from_cache()
    if _nm_added:
        logger.info("Backfilled %d additional On Deck candidate(s) from today's cached reports", _nm_added)
    # Defensive re-check (2026-07-19) -- e.g. if on_deck_max_size was lowered via Settings
    # since the cache was last saved, a straight restore could otherwise restart over cap.
    _nm_trimmed = await state._enforce_on_deck_cap("SYSTEM")
    if _nm_trimmed:
        logger.info("Trimmed %d On Deck candidate(s) over the size cap after restart", _nm_trimmed)
        # Without this, the trim above only ever updates the in-memory dict -- the stale,
        # still-over-cap set sitting in on_deck_cache.json survives untouched, so the very
        # next restart reloads it and re-drops (and re-logs) the identical tickers again,
        # forever. Same fix already applied to the Settings-triggered trim path above.
        await asyncio.to_thread(_save_on_deck_cache, dict(state.near_miss_candidates))

    # Win/Loss stat cache (2026-07-29) -- populate once here so the dashboard's Win Rate
    # tile shows real data immediately on startup instead of sitting empty for up to 60s
    # until near_miss_monitor_loop's own periodic refresh first fires.
    await state._refresh_win_rate_cache()

    asyncio.create_task(state.auto_scan_loop())
    asyncio.create_task(state.near_miss_monitor_loop())
    asyncio.create_task(state.position_update_loop())
    asyncio.create_task(state.position_monitor_loop())
    asyncio.create_task(state.position_deep_dive_loop())
    asyncio.create_task(state.market_pause_loop())
    asyncio.create_task(state.stress_dip_loop())
    asyncio.create_task(state.short_mirror_loop())
    asyncio.create_task(state.market_session_loop())
    if state.order_manager:
        state.order_manager.on_fill = state._on_broker_fill
    asyncio.create_task(state.broker_match_loop())
    logger.info("Dashboard started — auto-scan running, position monitor active")

    # First-run bootstrap removed 2026-07-17 — it triggered on watchlist_manager.size() == 0,
    # which used to mean "fresh install" but now means nothing (the watchlist is never
    # populated at all since On Deck replaced it as the sole buy path), so this would have
    # fired its expensive 15-30 min full-universe scan on every single restart. On Deck
    # candidates are already restored via _backfill_near_miss_from_cache() above, and the
    # next scheduled pre-open scan repopulates fresh regardless — no gap for this to fill.

    # Fresh-install banner (2026-07-21) -- replaces the old bootstrap concept properly this
    # time: checks whether a scan has EVER completed (a real, install-lifetime marker file),
    # not a value that resets to "empty" on every restart. Never auto-fires anything itself
    # -- just tells the dashboard whether to show the "run your first scan?" banner, which
    # the user accepts or dismisses on their own terms (may still be adding API keys, etc.).
    state.needs_first_scan = not _FIRST_SCAN_MARKER.exists()
    if state.needs_first_scan:
        logger.info("No scan has ever completed on this install — dashboard will offer a first-scan banner")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
