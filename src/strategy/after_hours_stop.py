"""The bot's own stop outside regular hours (shorts). Owner, 2026-12-08: "since the market is open but the brokers
wont use stops, we will use the stops from the bot.. and just cover when needed". Design:
docs/superpowers/specs/2026-12-08-after-hours-short-stops-design.md.

Neither broker triggers a resting stop outside 9:30-4:00, so outside regular hours the bot watches each short's own
stop (the hard stop, or the trail once lower) on the latest trades and buys the short back itself with a limit buy
after two NEW trades over it (owner's choice B, "two readings").

Pure rules only: the trading window, counting readings, the limit price and the config. Standard library only:
AIDayTrading copies this file unchanged (daytrader/mirror/after_hours_stop.py), so fixes port both ways.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

REASON = "bought back outside regular hours (bot's stop)"
READ_EVERY_S = 60      # one price read a minute
RESEND_AFTER_S = 60    # an unfilled limit is cancelled and re-priced after a minute

AH_DEFAULTS = {
    "after_hours_stop": True,
    "after_hours_limit_pct": 3.0,   # the first limit: the last trade + 3%
    "after_hours_step_pct": 2.0,    # raised this much each minute unfilled
    "after_hours_cap_pct": 15.0,    # never more than the last trade + 15%
}

PRE_OPEN = "04:00"        # pre-market starts
AFTER_END = "20:00"       # after-hours ends; the overnight session runs 20:00-04:00
AFTER_MAX_MINUTES = 240   # after-hours lasts at most 4 hours after the close (a half-day's ends at 17:00)


@dataclass(frozen=True)
class AfterHoursConfig:
    enabled: bool
    limit_pct: float
    step_pct: float
    cap_pct: float


def _as_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "1", "yes", "on"):
            return True
        if s in ("false", "0", "no", "off"):
            return False
        raise ValueError(f"not a boolean: {v!r}")
    return bool(v)


def _finite_pos(x) -> bool:
    try:
        return x is not None and math.isfinite(float(x)) and float(x) > 0
    except (TypeError, ValueError):
        return False


def coerce_pct(v) -> float:
    """A limit percent: 0-50 (%). Anything else raises (a typo must not become a live number)."""
    x = float(str(v).strip())
    if not math.isfinite(x) or not 0 <= x <= 50:
        raise ValueError(f"the after-hours limit percents must be 0-50%, got {v!r}")
    return x


def after_hours_cfg(raw: dict | None, overrides: dict | None = None) -> AfterHoursConfig:
    """AH_DEFAULTS, then `overrides` (a bot's own defaults), then `raw` (the short_mirror config section) on top.
    Unknown keys are ignored; a blank/None value keeps the value below it; a malformed value raises ValueError. The
    cap is raised to the first limit when it is lower."""
    merged = dict(AH_DEFAULTS)
    for layer in (overrides, raw):
        for k, v in (layer or {}).items():
            if k in merged and v is not None and v != "":
                merged[k] = v
    limit = coerce_pct(merged["after_hours_limit_pct"])
    return AfterHoursConfig(
        enabled=_as_bool(merged["after_hours_stop"]),
        limit_pct=limit,
        step_pct=coerce_pct(merged["after_hours_step_pct"]),
        cap_pct=max(limit, coerce_pct(merged["after_hours_cap_pct"])),
    )


def _minutes(hhmm: str) -> int:
    h, m = str(hhmm).split(":")[:2]
    return int(h) * 60 + int(m)


def _hhmm(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def outside_session(today_is_session: bool, today_open: str | None, today_close: str | None,
                    tomorrow_is_session: bool, hhmm: str) -> str | None:
    """Which trading window outside the regular session `hhmm` (ET, "HH:MM") falls in, or None (regular hours, or no
    trading at all: Friday 20:00 to Sunday 20:00, around holidays).
      "pre"       04:00 to today's open
      "after"     today's close to 20:00 (at most 4 hours: a 13:00 half-day's ends at 17:00)
      "overnight" 20:00-24:00 when tomorrow is a session; 00:00-04:00 when today is one
    """
    session = bool(today_is_session and today_open and today_close)
    if session and hhmm < PRE_OPEN:
        return "overnight"
    if session and PRE_OPEN <= hhmm < str(today_open):
        return "pre"
    if session and str(today_open) <= hhmm < str(today_close):
        return None
    if session and hhmm >= str(today_close):
        after_end = min(AFTER_END, _hhmm(_minutes(str(today_close)) + AFTER_MAX_MINUTES))
        if hhmm < after_end:
            return "after"
    if hhmm >= AFTER_END and tomorrow_is_session:
        return "overnight"
    return None


# The dashboard badge's words (2026-12-10, owner: "both bots say the market is closed. should they say really what
# the market is doing? since the market stays open most of the day now").
SESSION_LABELS = {"pre": "PRE-MARKET", "open": "OPEN", "after": "AFTER-HOURS", "overnight": "OVERNIGHT",
                  "closed": "CLOSED"}


def market_session(today_is_session: bool, today_open: str | None, today_close: str | None,
                   tomorrow_is_session: bool, hhmm: str) -> str:
    """What the market is doing at `hhmm` (ET): outside_session's "pre" / "after" / "overnight", "open" in regular
    hours, "closed" when nothing trades (Friday 20:00 to Sunday 20:00, holidays, 17:00-20:00 after a half-day).
    For the dashboards only: nothing that trades reads it."""
    window = outside_session(today_is_session, today_open, today_close, tomorrow_is_session, hhmm)
    if window:
        return window
    if today_is_session and today_open and today_close and str(today_open) <= hhmm < str(today_close):
        return "open"
    return "closed"


def new_state() -> dict:
    """A short's after-hours state (kept in its book entry as b["ah"])."""
    return {"last_t": None, "px": None, "over": 0, "under": 0, "chasing": False,
            "order_id": None, "sent_at": None, "attempt": 0}


def count_reading(st: dict, price, trade_t: datetime, stop: float) -> dict:
    """Count one reading: the latest trade's price and time against the stop in force. Returns a new state.
    Only a NEW trade (newer than the last one counted) with a real price counts: over the stop -> over + 1 and the
    under count reset; at or under it -> under + 1 and the over count reset. A repeated or older trade, a missing or
    bad price or time, or no real stop changes nothing (a failed read never triggers anything)."""
    if not isinstance(trade_t, datetime) or not _finite_pos(price) or not _finite_pos(stop):
        return st
    last = st.get("last_t")
    if last:
        try:
            last_t = datetime.fromisoformat(str(last))
        except (TypeError, ValueError):
            last_t = None   # an unreadable saved time: start counting afresh from this trade
        if last_t is not None:
            try:
                if trade_t <= last_t:
                    return st
            except TypeError:   # a time without a zone against one with: can't tell it is newer
                return st
    out = dict(st)
    px = float(price)
    if px > float(stop):
        out["over"] = int(st.get("over") or 0) + 1
        out["under"] = 0
    else:
        out["under"] = int(st.get("under") or 0) + 1
        out["over"] = 0
    out["last_t"] = trade_t.isoformat()
    out["px"] = px
    return out


def should_start(st: dict) -> bool:
    """Two new trades in a row over the stop, and no buy-back running yet."""
    return not st.get("chasing") and int(st.get("over") or 0) >= 2


def should_stop(st: dict) -> bool:
    """A buy-back running, and two new trades in a row back at or under the stop: stop chasing."""
    return bool(st.get("chasing")) and int(st.get("under") or 0) >= 2


def tick_round(px: float) -> float:
    """A valid limit price: 2 decimals from $1, 4 under."""
    return round(px, 2) if px >= 1 else round(px, 4)


def limit_price(last: float, attempt: int, cfg: AfterHoursConfig) -> float:
    """The buy-back's limit (a ceiling: a buy limit fills at the best ask up to it): the last trade + limit_pct,
    raised step_pct for each minute unfilled (attempt 0, 1, 2 ...), never more than + cap_pct."""
    pct = min(cfg.limit_pct + cfg.step_pct * max(0, int(attempt)), cfg.cap_pct)
    return tick_round(float(last) * (1 + pct / 100))
