"""
compression_lab/universe.py
===========================
Build the diagnostic trade universe:
    - 13 actual v1.5/v1.6 trade entry days (from outputs/backtest_trades.csv)
    - 7 candidate signal days that were filtered out by capacity/cooldown,
      one per signal cluster that did not produce a trade plus a couple of
      additional in-cluster days where a third position would have opened
      had max_concurrent_positions allowed it.

Also builds the 5 candidate spread structures the lab evaluates against
each entry day.

For every (entry_day, structure) pair, identifies a target VIX expiry using
the same DTE window as the live engine (50–80 calendar days), and returns
the matching UXn column so the rest of the analysis can pull a forward-
matched futures price on every subsequent trading day.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import List, Optional

import calendar
import pandas as pd

from config.settings import STRIKE


# ---------------------------------------------------------------------------
# Universe definition
# ---------------------------------------------------------------------------

# 13 actual trade entry dates from outputs/backtest_trades.csv (v1.5 backtest run).
ACTUAL_TRADE_DATES: List[str] = [
    "2023-12-13", "2023-12-14",
    "2024-06-13", "2024-06-14",
    "2024-08-16", "2024-08-19",
    "2024-11-29", "2024-12-02",
    "2025-07-10", "2025-07-11",
    "2025-12-01", "2025-12-03",
    "2026-01-29",
]

# 7 candidate signal days that were filtered out — chosen as one per signal
# cluster that did not produce a trade plus a few additional same-cluster days
# representative of "would have opened had capacity allowed".
FILTERED_CANDIDATE_DATES: List[str] = [
    "2023-12-29",   # cluster 2 — no trade opened
    "2024-08-15",   # cluster 4 — first day, score 0.71, before two trades opened on next bars
    "2024-11-28",   # cluster 5 — first day, before two trades opened
    "2025-07-25",   # cluster 7 — no trade opened
    "2025-08-08",   # cluster 8 — no trade opened (cooldown after July loss)
    "2025-12-19",   # cluster 10 — no trade opened
    "2026-01-22",   # cluster 11 — first day, before trade #13 opened
]


# ---------------------------------------------------------------------------
# Candidate structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StructureSpec:
    name: str
    long_offset: int     # K_long - F (rounded to 1pt strike)
    short_offset: int    # K_short - F
    q: float             # short ratio (1.0 = standard 1x1, 0.5 = 1x0.5 asymmetric)


STRUCTURES: List[StructureSpec] = [
    StructureSpec("narrow_1x1",   long_offset=-1, short_offset=4,  q=1.0),  # baseline (failed)
    StructureSpec("wider_1x1",    long_offset=-1, short_offset=9,  q=1.0),  # 10pt
    StructureSpec("far_wing_1x1", long_offset=-1, short_offset=19, q=1.0),  # 20pt
    StructureSpec("vfar_wing_1x1",long_offset=-1, short_offset=29, q=1.0),  # 30pt
    StructureSpec("asym_1x05",    long_offset=-1, short_offset=9,  q=0.5),  # 1x0.5 ratio
]


# ---------------------------------------------------------------------------
# VIX expiry calendar (replicates BacktestEngine logic)
# ---------------------------------------------------------------------------

def _third_friday(year: int, month: int) -> date:
    cal = calendar.monthcalendar(year, month)
    fridays = [week[4] for week in cal if week[4] != 0]
    return date(year, month, fridays[2])


def build_vix_expiry_calendar(start_year: int, end_year: int) -> List[date]:
    expiries: List[date] = []
    for y in range(start_year, end_year + 1):
        for m in range(1, 13):
            next_m = m + 1 if m < 12 else 1
            next_y = y if m < 12 else y + 1
            third_fri = _third_friday(next_y, next_m)
            expiries.append(third_fri - timedelta(days=30))
    return sorted(expiries)


def find_target_expiry(entry_dt: date, calendar_: List[date]) -> Optional[date]:
    """First VIX expiry within configured DTE window."""
    dte_min, dte_max = STRIKE.dte_range
    for exp in calendar_:
        dte = (exp - entry_dt).days
        if dte < dte_min:
            continue
        if dte > dte_max:
            return None
        return exp
    return None


def get_ux_column(current_dt: date, target_expiry: date, calendar_: List[date]) -> Optional[str]:
    """Map (current_date, target_expiry) -> generic 'UXn' column name."""
    n = 0
    for exp in calendar_:
        if exp <= current_dt:
            continue
        n += 1
        if exp == target_expiry:
            return f"UX{n}" if n <= 9 else None
    return None


# ---------------------------------------------------------------------------
# Public assembly
# ---------------------------------------------------------------------------

def build_universe() -> pd.DataFrame:
    """Return DataFrame indexed 0..N-1 with entry_date (Timestamp) and is_actual_trade flag."""
    rows = []
    for d in ACTUAL_TRADE_DATES:
        rows.append({"entry_date": pd.Timestamp(d), "is_actual_trade": True})
    for d in FILTERED_CANDIDATE_DATES:
        rows.append({"entry_date": pd.Timestamp(d), "is_actual_trade": False})
    return pd.DataFrame(rows).sort_values("entry_date").reset_index(drop=True)
