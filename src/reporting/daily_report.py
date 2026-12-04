"""The end-of-day daily report's facts and Claude prompt (pure; `_generate_daily_report` in web/app.py gathers the
inputs, makes the one Claude call and pushes the result).

2026-12-04: the report used to add up the account itself (Alpaca's cash + the long positions), which leaves out what
open shorts owe -- Alpaca's cash holds their sale money -- so 12-03 read "up $2,178.34 (+21.3%)" on a +$25 day. The
caller now passes `Portfolio.total_value` / `Portfolio.day_pnl`, the short count, and the short mirror's own trade log
(short trades never reach the long trade log)."""
from __future__ import annotations

import json
from datetime import datetime
from typing import Iterable

from src.analytics.composition_benchmark import is_usable_price

# What the report reads from the AI log: errors, warnings and confirmations, plus EVERY line from the live strategies
# -- their info lines carry how a warning resolved (12-03: XRAY's 08:00 "keeping the current stop" warning, then the
# 08:20 info line that moved the stop).
NOTABLE_LEVELS = frozenset({"error", "warning", "success", "buy", "sell"})
STRATEGY_PHASES = frozenset({"SHORT", "DIP"})
MAX_LOG_LINES = 100


def notable_log_lines(rows: Iterable[tuple], limit: int = MAX_LOG_LINES) -> tuple[list[str], int]:
    """`rows` are (timestamp, ticker, phase, content, level), oldest first. Returns the newest `limit` notable lines
    (oldest first) and how many notable lines there were, so the prompt can say when some were left out."""
    kept = []
    for ts, ticker, phase, content, level in rows:
        content = str(content or "")
        if level not in NOTABLE_LEVELS and phase not in STRATEGY_PHASES:
            continue
        if "Quick screen passed" in content or content.startswith("Not added"):
            continue
        kept.append(f"{ts} {ticker} {phase} ({level}): {content}")
    return kept[-limit:] if limit > 0 else [], len(kept)


def short_trades_on(lines: Iterable[str], day: str, tz) -> list[dict]:
    """The short mirror's trade log rows (event "short" / "cover") whose time falls on market date `day`
    ("YYYY-MM-DD" in `tz`). `at` is written by datetime.now() -- naive local time on the machine that wrote it -- so a
    naive value is read as local time. A bad line or time is skipped, never an error."""
    out = []
    for line in lines:
        try:
            r = json.loads(line)
            if not isinstance(r, dict) or r.get("event") not in ("short", "cover"):
                continue
            at = datetime.fromisoformat(str(r.get("at")))
            if at.astimezone(tz).date().isoformat() == day:
                out.append(r)
        except (ValueError, TypeError, OverflowError, OSError):
            continue
    return out


def _price(v) -> str:
    try:
        return f"{float(v):.2f}" if is_usable_price(float(v)) else "?"
    except (TypeError, ValueError):
        return "?"


def _qty(v) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "?"
    if not is_usable_price(f):
        return "?"
    return str(int(f)) if f == int(f) else f"{f:g}"


def _trade_lines(long_trades: list[dict], short_trades: list[dict]) -> list[str]:
    out = [f"- {t.get('signal')} {t.get('ticker')} — {_qty(t.get('shares'))} sh @ ${_price(t.get('entry_price'))}"
           for t in long_trades]
    for t in short_trades:
        if t.get("event") == "short":
            out.append(f"- SHORT {t.get('ticker')} — {_qty(t.get('qty'))} sh @ ${_price(t.get('price'))}")
            continue
        line = f"- COVER {t.get('ticker')} — {_qty(t.get('qty'))} sh @ ${_price(t.get('price'))}"
        if t.get("entry_price") is not None:
            line += f" (shorted @ ${_price(t.get('entry_price'))})"
        try:
            pnl = float(t.get("pnl"))
            if is_usable_price(pnl):
                line += f", P&L ${pnl:+,.2f}"
        except (TypeError, ValueError):
            pass
        if t.get("partial"):
            line += " (part of the order)"
        out.append(line)
    return out


def build_prompt(*, today: str, total_value: float, day_pnl: float, day_start: float, long_count: int,
                 short_count: int, short_liability: float, long_trades: list[dict], short_trades: list[dict],
                 log_lines: list[str], log_total: int) -> str:
    """The daily report's prompt. `total_value` / `day_pnl` are Portfolio.total_value / Portfolio.day_pnl (shorts
    already netted out); `day_start` 0 or None means no baseline, so the day P&L reads $0."""
    pnl = day_pnl if day_start else 0.0
    pnl_pct = (pnl / day_start * 100) if day_start else 0.0
    positions = f"{long_count + short_count} open positions ({long_count} long, {short_count} short"
    if short_count:
        positions += (f"; the shorts owe ${short_liability:,.2f} at market, already subtracted from the total -- "
                      "Alpaca's cash includes their sale money, so cash is not the account value")
    positions += ")"
    trades_summary = "\n".join(_trade_lines(long_trades, short_trades)) or "No trades executed today."
    log_header = "NOTABLE LOG ENTRIES (errors/warnings/confirmations and every dip-buyer/short-mirror line, chronological"
    if log_total > len(log_lines):
        log_header += f"; the newest {len(log_lines)} of {log_total}"
    log_header += "):"
    log_summary = "\n".join(log_lines) or "No notable errors or warnings."

    return f"""Summarize today's automated stock trading activity in 3-5 sentences, \
plain English, for a push notification. Be concise and flag anything that looks wrong or \
needs attention.

DATE: {today}
PORTFOLIO: ${total_value:,.2f} total, day P&L ${pnl:+,.2f} ({pnl_pct:+.1f}%), {positions}

TRADES EXECUTED TODAY (SHORT = a short opened, COVER = a short bought back):
{trades_summary}

{log_header}
{log_summary}

IMPORTANT — read entries chronologically before concluding anything is wrong:
- A "PROTECTION GAP" line is only a real, ongoing problem if there's no later "Protection
  gap resolved" line for that same ticker. This system's stop/take-profit orders routinely
  get replaced (at market open, market close, and whenever a trailing stop ratchets), which
  briefly shows as a gap and self-heals within seconds — that is normal, not a critical issue.
  Only call this out as needing attention if a ticker's gap has NO matching resolution
  anywhere later in today's log.
- A trade can show a "pending fill" / "monitoring for fill" line followed later by its real
  outcome (a fill confirmation, or a different error). Always use the LATEST entry for a
  given ticker/order as the true status, never an earlier in-flight one. The same goes for a
  short's buy stop: a warning followed by a later "Buy stop moved" or "COVERED" line for that
  ticker is resolved.
- Short positions are a normal part of this account (the short mirror); they are counted in
  the open positions above.

Respond with ONLY the summary text, no preamble, no markdown."""
