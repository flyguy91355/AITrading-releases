"""Short Mirror -- the Stress Dip-Buyer's rules turned upside down, traded only in SHORT MODE
(the market pause on). Owner, 2026-11-27: "turn the pause back on and use it to decide if were
in a long or short mode", "short would be the exact opposite of the long correct?",
"Stock-by-stock mirror", "Build it in AITrading". Design:
docs/superpowers/specs/2026-11-27-short-mirror-design.md.

  * Each evening, from COMPLETED daily bars only (the same snapshots as the dip-buyer): a stock
    qualifies when it closes BELOW its 200-day average, its 2-day RSI is ABOVE 90 (a sharp 2-3
    day bounce), it trades at least $20M/day (63 days), it closes at $5 or more, AND VIX closed
    at 20 or more. Ranked by highest RSI(2).
  * Next session, right after the open, only while the market pause is on: short up to 20
    slots (each ~1/20 of equity net of the cash reserve), whole shares (Alpaca has no
    fractional or notional shorts), easy-to-borrow only, after a Claude red-flag check.
  * Hard stop: a GTC BUY STOP at entry + 3 x ATR(14), clipped to 3%-15%.
  * Exit (exit_mode "trail", the default since 2026-11-27 -- owner: the short side mirrors the
    long, trailing stop included): the dip-buyer's stepped trail mirrored. It turns on once the
    price trades under the short, starts at the stock's own stop %, narrows (through -4.7% and
    -6.6%) to 0.5% over the lowest low at -8.4%, is lowered once per session from the completed
    daily lows since the short (never raised), and the resting buy stop is moved down to it.
    Cover at the close of the 20th session held if nothing else has. Backtest (exp16, short mode
    only): 0.2%/yr (2005-15) and -7.1%/yr (2016-26) vs 0.8% / -6.1% for exit_mode "average":
    the first close under the 5-day average (live price standing in for today's close), or the
    10th session.

Backtest (scratchpad exp16, 20 slots, dividends charged via adjusted prices, 0.5%/yr borrow):
0.8%/yr (2005-15) and -6.1%/yr (2016-26) on its own; long mode + this short mode 3.2%/yr and
1.0%/yr vs long mode alone 2.3% and 7.5%. The owner chose to build it anyway, switched on.

Pure (no I/O): web/app.py owns the loop, data, Claude call and orders."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta

from src.strategy import stress_dip as sdip
from src.strategy.stress_dip import TickerSnapshot, _as_bool, _finite

SHORT_MIRROR_DEFAULTS = {
    "enabled": True,                  # the owner's on/off switch ("i can turn it on or off")
    "slots": 20,
    "vix_min": 20.0,
    "rsi2_min": 90.0,                 # short when RSI(2) is ABOVE this
    "min_dollar_volume": 20_000_000.0,
    "min_price": 5.0,
    "stop_atr_mult": 3.0,
    "stop_min_pct": 3.0,
    "stop_max_pct": 15.0,
    "max_hold_sessions": 10,          # exit_mode "average"
    "exit_mode": "trail",             # "trail" (mirrored stepped trail) or "average" (5-day average)
    "trail_max_hold_sessions": 20,    # exit_mode "trail"
    "trail_final_pct": 0.5,           # the trail's width at -trail_t3_pct
    "trail_t1_pct": 4.7,
    "trail_t2_pct": 6.6,
    "trail_t3_pct": 8.4,
    "entry_delay_minutes": 5,        # 2026-12-01 (owner: "Yes, fix it"): was 1. Every market short sent
                                      # 9:31-9:35 on 11-27 and 11-30 came back cancelled (Alpaca paper hadn't
                                      # filled it in the 30 s wait); the ones sent from 9:36 on filled.
    "fill_wait_seconds": 90,          # how long a market short may take to fill before it is cancelled (was 30)
    "entry_window_minutes": 60,
    "exit_minutes_before_close": 10,
    "drawdown_halt_pct": 20.0,
    "max_per_sector": 3,
    "ex_dividend_block_days": 14,     # owner: "i dont want any dividened stocks" -- narrow form:
                                      # no short with an ex-dividend date inside the hold window
    "earnings_block_days": 2,
    # Pick order (2026-11-28): "rsi2" (highest first, the original rule), "volume_profile"
    # (furthest OVER the point of control in ATRs) or "move3" (biggest 3-day rise). The dip-buyer's
    # orders mirrored; only the order changes. The short side's order is untested (the research
    # ranked dips only) -- the owner: "we will backtest later for proper settings".
    "rank_by": "rsi2",
    # exit_mode "tighten" (2026-11-28): AIDayTrading's trail as it was built (for shorts): the buy
    # stop trails the lowest price since the short, its distance shrinking tighten_by_pct for
    # every tighten_every_pct the price falls, never closer than tighten_floor_pct. Live.
    "tighten_start_pct": 0.0,
    "tighten_every_pct": 0.1,
    "tighten_by_pct": 0.2,
    "tighten_floor_pct": 2.0,
    "tighten_min_move_pct": 0.2,
    # Strict long-term trend (2026-12-01): only clean downtrends -- close under the long-term average, that average
    # falling, the fast average under it (sdip.trend_ok). The trend numbers are shared (config section "trend").
    "strict_trend": True,
    # Long-mode lock (2026-12-01, owner: "how about moving the stop to positive ground on all the positive stocks?",
    # then "do both"): at each close while the market pause is off (long mode), a short in profit has its buy stop
    # lowered to keep this % of the gain at that close; losers keep their stop. Backtest 2016-2026
    # (docs/research/2026-12-01-short-regime-exit/): -4.5%/yr vs -5.9% for no lock, worst drop -45% vs -52%.
    "long_mode_lock": True,
    "long_mode_lock_pct": 75.0,
    # VIX-drop wait (2026-12-19, owner: "when the vix is so close to changing the mode... that should have been a
    # wait and see", then "whatever the backtest says, i want it built and turned on"): no new shorts the morning
    # after VIX fell this many points or more, close to close. Shorts already open are untouched. Backtest
    # 2016-2026 (docs/research/2026-12-19-short-entry-wait/): the skipped shorts averaged -1.83% (42% winners)
    # against -0.42% for the rest; the system +2.2% a year against +0.6%, worst drop -19.1% against -23.1%.
    # A higher VIX bar instead (no shorts until VIX is over 22) skipped the BETTER shorts (-0.09% against -0.95%).
    "vix_drop_wait": True,
    "vix_drop_wait_points": 2.0,
    # GitHub #169 (2026-12-02, owner chose "why not more?" over a shared 20): longs still held + every short +
    # the new one stay at or under this % of equity. 150 lets about 10 shorts run beside 20 longs; without it the
    # two books could reach ~200% on margin. The long side is already bounded (free cash nets 2x the shorts).
    "max_gross_exposure_pct": 150.0,
}


@dataclass(frozen=True)
class ShortMirrorConfig:
    enabled: bool
    slots: int
    vix_min: float
    rsi2_min: float
    min_dollar_volume: float
    min_price: float
    stop_atr_mult: float
    stop_min_pct: float
    stop_max_pct: float
    max_hold_sessions: int
    exit_mode: str
    trail_max_hold_sessions: int
    trail_final_pct: float
    trail_t1_pct: float
    trail_t2_pct: float
    trail_t3_pct: float
    entry_delay_minutes: int
    entry_window_minutes: int
    exit_minutes_before_close: int
    drawdown_halt_pct: float
    max_per_sector: int
    ex_dividend_block_days: int
    earnings_block_days: int
    fill_wait_seconds: float
    rank_by: str
    tighten_start_pct: float
    tighten_every_pct: float
    tighten_by_pct: float
    tighten_floor_pct: float
    tighten_min_move_pct: float
    strict_trend: bool
    long_mode_lock: bool
    long_mode_lock_pct: float
    max_gross_exposure_pct: float
    vix_drop_wait: bool
    vix_drop_wait_points: float


def short_mirror_cfg(raw: dict | None) -> ShortMirrorConfig:
    """config['short_mirror'] merged over SHORT_MIRROR_DEFAULTS. A blank/None value keeps the
    default; a malformed value raises (a typo must not silently become a live number)."""
    merged = dict(SHORT_MIRROR_DEFAULTS)
    for k, v in (raw or {}).items():
        if k in merged and v is not None and v != "":
            merged[k] = v
    return ShortMirrorConfig(
        enabled=_as_bool(merged["enabled"]),
        slots=int(merged["slots"]),
        vix_min=float(merged["vix_min"]),
        rsi2_min=float(merged["rsi2_min"]),
        min_dollar_volume=float(merged["min_dollar_volume"]),
        min_price=float(merged["min_price"]),
        stop_atr_mult=float(merged["stop_atr_mult"]),
        stop_min_pct=float(merged["stop_min_pct"]),
        stop_max_pct=float(merged["stop_max_pct"]),
        max_hold_sessions=int(merged["max_hold_sessions"]),
        exit_mode=sdip._exit_mode(merged["exit_mode"]),
        trail_max_hold_sessions=int(merged["trail_max_hold_sessions"]),
        trail_final_pct=float(merged["trail_final_pct"]),
        trail_t1_pct=float(merged["trail_t1_pct"]),
        trail_t2_pct=float(merged["trail_t2_pct"]),
        trail_t3_pct=float(merged["trail_t3_pct"]),
        entry_delay_minutes=int(merged["entry_delay_minutes"]),
        entry_window_minutes=int(merged["entry_window_minutes"]),
        exit_minutes_before_close=int(merged["exit_minutes_before_close"]),
        drawdown_halt_pct=float(merged["drawdown_halt_pct"]),
        max_per_sector=int(merged["max_per_sector"]),
        ex_dividend_block_days=int(merged["ex_dividend_block_days"]),
        earnings_block_days=int(merged["earnings_block_days"]),
        fill_wait_seconds=float(merged["fill_wait_seconds"]),
        rank_by=sdip._rank_by(merged["rank_by"]),
        tighten_start_pct=float(merged["tighten_start_pct"]),
        tighten_every_pct=float(merged["tighten_every_pct"]),
        tighten_by_pct=float(merged["tighten_by_pct"]),
        tighten_floor_pct=float(merged["tighten_floor_pct"]),
        tighten_min_move_pct=float(merged["tighten_min_move_pct"]),
        strict_trend=_as_bool(merged["strict_trend"]),
        long_mode_lock=_as_bool(merged["long_mode_lock"]),
        long_mode_lock_pct=coerce_lock_pct(merged["long_mode_lock_pct"]),
        max_gross_exposure_pct=max(0.0, float(merged["max_gross_exposure_pct"])),
        vix_drop_wait=_as_bool(merged["vix_drop_wait"]),
        vix_drop_wait_points=coerce_vix_drop_points(merged["vix_drop_wait_points"]),
    )


def coerce_lock_pct(v) -> float:
    """The long-mode lock's share of the gain to keep: 0 (the buy stop at the entry price) to 95 (%)."""
    x = float(str(v).strip())
    if not math.isfinite(x) or not 0 <= x <= 95:
        raise ValueError(f"the long-mode lock must keep 0-95% of the gain, got {v!r}")
    return x


def long_mode_lock_price(entry, close, keep_pct: float) -> float | None:
    """The buy stop that keeps keep_pct % of a short's gain at this close: entry - keep_pct% x (entry - close).
    None for a short not in profit at the close (losers keep their stop) or an unusable price."""
    if not (_finite(entry) and _finite(close)) or float(entry) <= 0 or float(close) <= 0:
        return None
    entry, close = float(entry), float(close)
    if close >= entry:
        return None
    return entry - (float(keep_pct) / 100.0) * (entry - close)


def coerce_vix_drop_points(v) -> float:
    """The VIX-drop wait's size: a fall of this many points (over 0, at most 20) at the signal close."""
    x = float(str(v).strip())
    if not math.isfinite(x) or not 0 < x <= 20:
        raise ValueError(f"the VIX drop that holds new shorts must be over 0 and at most 20 points, got {v!r}")
    return x


def vix_drop_wait(vix_close, vix_prev, cfg: ShortMirrorConfig) -> tuple[bool, float | None]:
    """(wait, drop): should this morning's new shorts wait because VIX fell vix_drop_wait_points or more at the
    signal close? drop = vix_prev - vix_close in points (positive = VIX fell), None when either close is unusable.
    Off: never waits. On with an unusable close: waits (fail closed, like the other unreadable-data checks)."""
    usable = all(_finite(x) and float(x) > 0 for x in (vix_close, vix_prev))
    drop = float(vix_prev) - float(vix_close) if usable else None
    if not cfg.vix_drop_wait:
        return False, drop
    if drop is None:
        return True, None
    return drop >= cfg.vix_drop_wait_points - 1e-9, drop


# ---------------------------------------------------------------- the rule
def qualifies_short(s: TickerSnapshot, vix_close: float | None, cfg: ShortMirrorConfig) -> bool:
    if not _finite(vix_close) or float(vix_close) < cfg.vix_min:
        return False
    if not all(_finite(x) for x in (s.close, s.sma200, s.rsi2, s.atr, s.dollar_volume)):
        return False
    return (s.close >= cfg.min_price
            and s.dollar_volume >= cfg.min_dollar_volume
            and sdip.trend_ok(s, "short", cfg.strict_trend)
            and s.rsi2 > cfg.rsi2_min)


def rank_short_candidates(snaps: dict[str, TickerSnapshot], vix_close: float | None,
                          cfg: ShortMirrorConfig) -> list[TickerSnapshot]:
    """Qualifiers in the configured pick order (cfg.rank_by), the dip-buyer's orders mirrored.
    "rsi2": highest RSI(2) first (ties: larger 3-day rise, then ticker). "volume_profile": furthest
    OVER the point of control in ATRs first; no profile after all that have one. "move3": biggest
    3-day rise first; an unknown change last. Ties: higher RSI(2), then ticker."""
    picks = [s for s in snaps.values() if qualifies_short(s, vix_close, cfg)]
    picks.sort(key=lambda s: sdip.rank_key(cfg.rank_by, "short", s.rsi2, s.change_3d_pct,
                                           s.vp.poc_atr if s.vp is not None else None, s.ticker))
    return picks


def stop_distance_pct(atr: float, ref_close: float, cfg: ShortMirrorConfig) -> float:
    """Stop distance in percent ABOVE the entry: stop_atr_mult x ATR as a % of the signal-day
    close, clipped to [stop_min_pct, stop_max_pct]."""
    if not (_finite(atr) and _finite(ref_close)) or ref_close <= 0 or atr <= 0:
        return cfg.stop_max_pct
    raw = 100.0 * cfg.stop_atr_mult * atr / ref_close
    return min(max(raw, cfg.stop_min_pct), cfg.stop_max_pct)


def short_stop_price(entry_price: float, atr: float, ref_close: float, cfg: ShortMirrorConfig) -> float:
    """The buy stop, rounded UP to the cent (never closer to the entry than the rule says)."""
    raw = entry_price * (1 + stop_distance_pct(atr, ref_close, cfg) / 100.0)
    return math.ceil(raw * 100 - 1e-9) / 100.0


def short_qty(slot_dollars: float, price: float) -> int:
    """Whole shares only (Alpaca has no fractional or notional shorts); 0 = can't size it."""
    if not (_finite(slot_dollars) and _finite(price)) or price <= 0 or slot_dollars <= 0:
        return 0
    return int(math.floor(slot_dollars / price + 1e-9))


def short_pnl(entry_price: float, cover_price: float, qty: float) -> float:
    return round((entry_price - cover_price) * abs(qty), 2)


def max_hold(cfg: ShortMirrorConfig) -> int:
    """Sessions until the time exit, for the configured exit mode."""
    return cfg.trail_max_hold_sessions if cfg.exit_mode in ("trail", "tighten") else cfg.max_hold_sessions


def cover_reason(live_price: float, last4_closes: list[float], sessions_held: int,
                 cfg: ShortMirrorConfig) -> str | None:
    """Why to cover now (near the close), or None to keep holding. sessions_held counts the
    entry session as 1, so the 10th (20th in trail mode) session held is the time exit (same as
    the backtest). In trail mode the trailing buy stop does the rest, at the broker."""
    if cfg.exit_mode == "average":
        avg = sdip.sma5_with_live(last4_closes, live_price)
        if avg is not None and live_price < avg:
            return f"closed under its 5-day average (${live_price:.2f} < ${avg:.2f})"
    limit = max_hold(cfg)
    if sessions_held >= limit:
        return f"{limit}-session time limit reached"
    return None


def short_trail_width(entry: float, low: float, start_pct: float, cfg: ShortMirrorConfig) -> float:
    """The trail's width in % (above the low) when the lowest low is `low`: start_pct at the
    short, a straight line through the -T1/-T2 checkpoints (each one step narrower) to
    trail_final_pct at -T3 and below. The dip-buyer's stepped_trail_width mirrored."""
    final = cfg.trail_final_pct
    step = (start_pct - final) / 3.0
    g = (entry - low) / entry
    ap = [0.0, cfg.trail_t1_pct / 100, cfg.trail_t2_pct / 100, cfg.trail_t3_pct / 100]
    av = [start_pct, start_pct - step, start_pct - 2 * step, final]
    if g <= ap[0]:
        return av[0]
    if g >= ap[3]:
        return av[3]
    for k in range(3):
        if g <= ap[k + 1]:
            return av[k] - (g - ap[k]) / (ap[k + 1] - ap[k]) * (av[k] - av[k + 1])
    return final


def short_trail_price(entry: float, lowest_low: float, start_pct: float, cfg: ShortMirrorConfig) -> float:
    """The trailing buy stop for the next session from the lowest completed daily low since the
    short (the short day included), rounded UP to the cent; 0.0 while the price hasn't traded
    under the short (not armed)."""
    if not (_finite(entry) and _finite(lowest_low) and _finite(start_pct)) or entry <= 0 or lowest_low <= 0:
        return 0.0
    if lowest_low >= entry:
        return 0.0
    w = short_trail_width(entry, lowest_low, start_pct, cfg)
    return math.ceil(lowest_low * (1 + w / 100.0) * 100 - 1e-9) / 100.0


def short_tighten_trail_price(entry: float, best_low: float, start_pct: float, cfg: ShortMirrorConfig) -> float:
    """exit_mode "tighten" (AIDayTrading's vwap_trail_stop "tighten" math): the buy stop sits
    `width`% over the lowest price since the short, width = start - by/every x the % fall, never
    under the floor. Rounded UP to the cent. 0.0 while the price hasn't traded under the short (not
    armed: the hard stop rules), or on any bad input."""
    vals = (entry, best_low, start_pct, cfg.tighten_every_pct, cfg.tighten_by_pct, cfg.tighten_floor_pct)
    if not all(_finite(x) for x in vals) or entry <= 0 or best_low <= 0 or start_pct <= 0 \
            or cfg.tighten_every_pct <= 0:
        return 0.0
    if best_low >= entry:
        return 0.0
    fall = (entry - best_low) / entry * 100.0
    width = max(cfg.tighten_floor_pct, start_pct - cfg.tighten_by_pct / cfg.tighten_every_pct * fall)
    if not 0 < width < 100:
        return 0.0
    return math.ceil(best_low * (1 + width / 100.0) * 100 - 1e-9) / 100.0


def short_tighten_should_move(current: float | None, new: float, min_move_pct: float) -> bool:
    """A short's live trail moves only DOWN, and only by min_move_pct% or more."""
    if not _finite(new) or new <= 0:
        return False
    if not _finite(current) or not current or current <= 0:
        return True
    return new <= current * (1 - max(0.0, min_move_pct) / 100.0) + 1e-9


def effective_stop(book_entry: dict) -> float:
    """The buy stop in force for a short: the hard stop or the trail, whichever is LOWER."""
    stop = float(book_entry.get("stop") or 0.0)
    trail = float(book_entry.get("trail") or 0.0)
    return min(stop, trail) if trail > 0 else stop


def date_within(day_iso: str, today_iso: str, days: int) -> bool:
    """True when day_iso falls from today through today + days (calendar days). Blank or
    unreadable dates, and past dates, are not 'within'."""
    try:
        d = date.fromisoformat(str(day_iso)[:10])
        t = date.fromisoformat(str(today_iso)[:10])
    except (TypeError, ValueError):
        return False
    return t <= d <= t + timedelta(days=days)


def entry_window_open(sessions: list[dict], day: str, now_hhmm: str, cfg: ShortMirrorConfig) -> bool:
    return sdip.entry_window_open(sessions, day, now_hhmm, cfg)


def exit_window_open(sessions: list[dict], day: str, now_hhmm: str, cfg: ShortMirrorConfig) -> bool:
    return sdip.exit_window_open(sessions, day, now_hhmm, cfg)


# How long a market buy-back waits for its fill before it is cancelled (2026-12-02: was 30 s, like the entries'
# old wait; the entries have waited 90 s since v1.0.143).
COVER_WAIT_S = 90


def open_settled(sessions: list[dict], day: str, now_hhmm: str, cfg: ShortMirrorConfig) -> bool:
    """True from today's open + entry_delay_minutes (9:35). Before that, this paper account's market orders barely
    fill: sent 9:30-9:34 (Oct-Dec 2026), 21 of 31 weren't filled and the median fill took 76 s, against 3.5 s for
    9:35-9:39 and 1.3 s later (2026-12-02 live: eight 9:30-9:34 buy-backs cancelled unfilled after 30 s). A short
    with a resting stop keeps it until then; the market buy-backs wait for this."""
    s = sdip.session_for(sessions, day)
    return bool(s) and now_hhmm >= sdip.add_minutes(s["open"], cfg.entry_delay_minutes)


def unknown_shorts(positions: list[dict], book: dict, in_flight: set | frozenset) -> list[str]:
    """Short positions at the broker that the short mirror didn't open (and isn't opening) --
    e.g. a long-side double sell once shorting is on. The caller alerts and covers them."""
    return sorted(p["ticker"] for p in positions
                  if _finite(p.get("shares")) and float(p["shares"]) < 0
                  and p["ticker"] not in book and p["ticker"] not in in_flight)


def book_shorts_all_present(positions: list[dict], book: dict) -> bool:
    """True when every short in the book is in this positions read, short its booked share count.
    2026-12-10 (~2:59-3:11 ET): Alpaca's positions read came back without any of the 19 shorts while its cash still
    held their sale proceeds. A read like that values the account $7,707 too high, so it must never set the peak."""
    held: dict[str, float] = {}
    for p in positions:
        if _finite(p.get("shares")):
            held[p["ticker"]] = float(p["shares"])
    for t, b in book.items():
        q = held.get(t)
        if q is None or abs(q + float(b.get("qty") or 0)) > 1e-6:
            return False
    return True


def latest_cover_fill(orders: list[dict], ticker: str, since: str) -> dict | None:
    """The latest filled buy of `ticker` since the short opened, or None. `orders` are broker.get_closed_orders rows;
    `since` is the book's "at" (compared by date, as filled_at is UTC and "at" is the box's clock). A short only
    closes through a buy, so with none here Alpaca's "no position" is a read glitch (2026-12-10), not a close."""
    buys = [o for o in orders if o.get("symbol") == ticker and str(o.get("side", "")).lower().endswith("buy")
            and o.get("filled_avg_price") and str(o.get("filled_at") or "") >= str(since or "")[:10]]
    buys.sort(key=lambda o: str(o.get("filled_at") or ""))
    return buys[-1] if buys else None


def gross_exposure_ok(long_value: float, short_value: float, new_short_value: float, equity: float,
                      cap_pct: float) -> bool:
    """GitHub #169: True when longs + shorts + the new short stay at or under cap_pct of equity. Unknown or
    non-positive equity says no (never size on a broken read)."""
    vals = (long_value, short_value, new_short_value, equity, cap_pct)
    if not all(_finite(v) for v in vals) or equity <= 0:
        return False
    return abs(long_value) + abs(short_value) + abs(new_short_value) <= equity * cap_pct / 100.0 + 1e-9


def short_liability(positions: list[dict]) -> float:
    """What the account's short positions owe at market: the sum of |market value| over every
    position with negative shares. Portfolio.total_value subtracts it, because Alpaca's cash
    already includes the short-sale proceeds."""
    total = 0.0
    for p in positions:
        try:
            if float(p.get("shares", 0)) < 0 and _finite(p.get("market_value")):
                total += abs(float(p["market_value"]))
        except (TypeError, ValueError):
            continue
    return round(total, 2)


def short_counts(positions: list[dict]) -> dict[str, float]:
    """{ticker: shares short} for every short position. When this changes, Alpaca's cash changed with it (a short
    opened or a buy-back filled), so OrderManager re-reads cash in the same pass (2026-12-04)."""
    out: dict[str, float] = {}
    for p in positions:
        try:
            q = float(p.get("shares", 0))
        except (TypeError, ValueError):
            continue
        if q < 0 and p.get("ticker"):
            out[str(p["ticker"])] = round(abs(q), 6)
    return out


# ---------------------------------------------------------------- Claude veto
def build_short_veto_prompt(*, today: str, ticker: str, company: str, price: float,
                            snap: TickerSnapshot, vix_close: float, stop_pct: float,
                            earnings_date: str, ex_dividend_date: str, headlines: list[str],
                            max_hold: int, exit_mode: str = "average") -> str:
    per, ma = sdip.trend_avg(snap)
    # GitHub #182 (2026-12-02): describe the exit actually in use (the live default is the trailing stop).
    if exit_mode in ("trail", "tighten"):
        exit_txt = (f"It covers on a trailing buy stop that starts about {stop_pct:.1f}% above the short price and "
                    f"tightens as the price falls, or after {max_hold} trading days at most.")
    else:
        exit_txt = (f"It covers\non the first close back under the 5-day average, or after {max_hold} trading days "
                    f"at most, with a\nhard buy stop about {stop_pct:.1f}% above the short price.")
    vs_trend = 100.0 * (snap.close / ma - 1) if ma else float("nan")
    news = "\n".join(f"- {h}" for h in headlines[:12]) or "- (no headlines found)"
    chg = f"{snap.change_3d_pct:+.1f}%" if snap.change_3d_pct is not None else "n/a"
    return f"""You are the risk check for a short-term mean-reversion SHORT-SELLING strategy.

TODAY'S DATE: {today}

THE STRATEGY (fixed rules, not yours to change): it sells short liquid US stocks that are in a
long-term downtrend (below their {per}-day average) right after a sharp 2-3 day bounce, only while
the market is weak and stressed (S&P 500 below its 50-day average and VIX 20 or higher). {exit_txt}

YOUR ONLY JOB: decide whether there is a SPECIFIC, CONCRETE reason this particular bounce is
not an ordinary dead-cat bounce and is likely to keep rising over the next 1-{max_hold} trading
days, or a reason shorting it is dangerous. Real reasons look like: a pending or rumored
acquisition, buyout or tender offer; activist involvement; very high short interest or a
squeeze setup (a heavily shorted or meme stock); an earnings report inside the holding window;
a fresh positive catalyst that CAUSED the bounce (regulatory approval, contract win, guidance
raise, upgrade cycle, index addition, buyback announcement); a special dividend or spin-off.
Do NOT veto for general market fear, valuation, the stock simply being up, or vague
uncertainty -- the bounce inside a downtrend IS the setup. If there is no specific red flag,
allow the trade.

STOCK: {ticker} - {company}
PRICE NOW: ${price:.2f}  (last close ${snap.close:.2f}, 3-day change {chg}, 2-day RSI {snap.rsi2:.1f})
TREND: {vs_trend:+.1f}% vs its {per}-day average
VIX (last close): {vix_close:.2f}
NEXT EARNINGS DATE: {earnings_date or "unknown"}
EX-DIVIDEND DATE: {ex_dividend_date or "none found"}
RECENT HEADLINES (newest first):
{news}

Respond with ONLY this JSON object, no other text:
{{"veto": <true or false>, "reason": "<one sentence>"}}
"""


parse_veto_response = sdip.parse_veto_response
