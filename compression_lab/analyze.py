"""
compression_lab/analyze.py
==========================
Main analysis loop. For each (entry_day, structure) in the diagnostic universe:

  1. Resolve the target VIX expiry and matching UXn forward.
  2. Compute entry-day Black-76 metrics: debit, IV, vegas, z_S.
  3. Walk forward day-by-day until a stylised exit (regime change, or
     spread reaches 30% / 60% of width, or 10 days to expiry, or
     stop-loss at 70% premium loss). Mark κ, R_v, z_S, package_width.
  4. Identify F* = max forward observed during the hold (empirical stress).
  5. Return a long-format dataframe of every daily observation plus a
     per-trade summary row.

We use VVIX/100 as a flat IV proxy because the project does not have an
actual option-chain feed. This produces structurally faithful relative
comparisons across the 5 candidate structures even though the absolute
debits will not match Bloomberg quotes exactly.
"""

from __future__ import annotations

from datetime import date
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import SIGNAL
from .pricing import spread_metrics
from .universe import (
    STRUCTURES,
    StructureSpec,
    build_universe,
    build_vix_expiry_calendar,
    find_target_expiry,
    get_ux_column,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _round_strike(x: float) -> int:
    """VIX options have $1 strike increments; round to nearest integer."""
    return int(round(x))


def _safe_iv(vvix: Optional[float]) -> Optional[float]:
    if vvix is None or not np.isfinite(vvix) or vvix <= 0:
        return None
    return float(vvix) / 100.0


def _exit_reason_for(
    *,
    profit_pct_of_max: float,
    pnl_pct: float,
    dte: int,
    half_closed: bool,
    current_regime: Optional[int],
) -> Optional[str]:
    """
    Stylised exit logic that mirrors signals.composite_score.ExitSignalGenerator
    so the lab's holding periods match the live engine to first order.

    Rules (v1.5/v1.6):
      - HALF_CLOSE  when profit_pct_of_max >= first_exit_pct  (30%)
      - FULL_EXIT   when profit_pct_of_max >= second_exit_pct (60%) and half_closed
      - PRE_SETTLE  when dte <= 1
      - TIME_STOP   when dte <= 10 AND pnl_pct <= 0
      - REGIME      when current_regime == HIGH_VOL (==2)
      - STOP_LOSS   when pnl_pct <= -stop_loss_pct (70%)
    """
    # Profit-based exits first (engine ordering)
    if not half_closed and profit_pct_of_max >= SIGNAL.first_exit_pct:
        return "HALF_CLOSE"
    if half_closed and profit_pct_of_max >= SIGNAL.second_exit_pct:
        return "FULL_EXIT"

    if dte <= SIGNAL.pre_settlement_close_dte:
        return "PRE_SETTLEMENT"
    if dte <= SIGNAL.time_stop_dte and pnl_pct <= 0:
        return "TIME_STOP"
    if SIGNAL.regime_exit and current_regime == 2:
        return "REGIME_CHANGE"
    if pnl_pct <= -SIGNAL.stop_loss_pct:
        return "STOP_LOSS"
    return None


# ---------------------------------------------------------------------------
# Per-trade simulator
# ---------------------------------------------------------------------------

def simulate_one(
    df: pd.DataFrame,
    entry_dt: date,
    structure: StructureSpec,
    expiry_cal: List[date],
) -> Optional[Tuple[dict, pd.DataFrame]]:
    """
    Simulate a single (entry_day × structure) trade.

    Returns:
        (summary_row, daily_marks_df)  — or None if data is missing.
    """
    entry_ts = pd.Timestamp(entry_dt)
    if entry_ts not in df.index:
        return None

    expiry_dt = find_target_expiry(entry_dt, expiry_cal)
    if expiry_dt is None:
        return None

    ux_col = get_ux_column(entry_dt, expiry_dt, expiry_cal)
    if ux_col is None:
        return None

    entry_row = df.loc[entry_ts]
    F0 = entry_row.get(ux_col)
    if F0 is None or not np.isfinite(F0):
        return None

    sigma0 = _safe_iv(entry_row.get("VVIX"))
    if sigma0 is None:
        return None

    K_long = _round_strike(F0 + structure.long_offset)
    K_short = _round_strike(F0 + structure.short_offset)
    q = structure.q
    tau0 = max((expiry_dt - entry_dt).days, 0) / 365.0

    entry_metrics = spread_metrics(F0, K_long, K_short, q, sigma0, tau0)
    entry_debit = entry_metrics["entry_debit"]
    if not np.isfinite(entry_debit) or entry_debit <= 0:
        return None

    # Max profit at expiry = q * (K_short - K_long) - entry_debit, but the live
    # engine uses (K_short - K_long) - entry_debit even for asymmetric q. Use the
    # economic ratio-aware max so the half/full-close thresholds are coherent for
    # 1x0.5 structures too.
    max_profit = q * (K_short - K_long) - entry_debit
    if max_profit <= 0:
        return None

    entry_regime = entry_row.get("Regime")
    entry_regime = int(entry_regime) if entry_regime is not None and np.isfinite(entry_regime) else None

    # ------------------------------------------------------------------ walk
    daily_rows: List[dict] = []
    half_closed = False
    exit_reason: Optional[str] = None
    exit_dt: Optional[date] = None
    exit_mark: float = entry_debit
    exit_pnl_pct: float = 0.0

    # Iterate trading days strictly after entry, up to expiry_dt.
    forward = df.loc[entry_dt:].iloc[1:]
    forward = forward[forward.index.date <= expiry_dt]

    for cur_ts, cur_row in forward.iterrows():
        cur_dt = cur_ts.date() if hasattr(cur_ts, "date") else cur_ts
        ux_col_t = get_ux_column(cur_dt, expiry_dt, expiry_cal) or ux_col
        F_t = cur_row.get(ux_col_t)
        if F_t is None or not np.isfinite(F_t):
            F_t = cur_row.get("UX1", cur_row.get("VIX_Spot"))
        if F_t is None or not np.isfinite(F_t):
            continue

        sigma_t = _safe_iv(cur_row.get("VVIX")) or sigma0
        tau_t = max((expiry_dt - cur_dt).days, 0) / 365.0

        m = spread_metrics(F_t, K_long, K_short, q, sigma_t, tau_t)
        mark = m["mark_value"]
        pnl_pct = (mark - entry_debit) / entry_debit
        profit_pct_of_max = (mark - entry_debit) / max_profit if max_profit > 0 else 0.0

        regime_t = cur_row.get("Regime")
        regime_t = int(regime_t) if regime_t is not None and np.isfinite(regime_t) else entry_regime

        dte_t = max((expiry_dt - cur_dt).days, 0)

        daily_rows.append({
            "entry_date": entry_dt,
            "structure": structure.name,
            "K_L": K_long,
            "K_S": K_short,
            "q": q,
            "date": cur_dt,
            "dte": dte_t,
            "F": F_t,
            "sigma": sigma_t,
            "VVIX": cur_row.get("VVIX"),
            "VVIX_Pctl_1yr": cur_row.get("VVIX_Pctl_1yr"),
            "regime": regime_t,
            "mark_value": mark,
            "intrinsic": m["intrinsic"],
            "kappa": m["kappa"],
            "long_vega": m["long_vega"],
            "short_vega": m["short_vega"],
            "short_vega_ratio": m["short_vega_ratio"],
            "long_z": m["long_z"],
            "short_z": m["short_z"],
            "package_width": m["package_width"],
            "pnl_pct": pnl_pct,
        })

        reason = _exit_reason_for(
            profit_pct_of_max=profit_pct_of_max,
            pnl_pct=pnl_pct,
            dte=dte_t,
            half_closed=half_closed,
            current_regime=regime_t,
        )
        if reason == "HALF_CLOSE":
            half_closed = True
            continue
        if reason in ("FULL_EXIT", "PRE_SETTLEMENT", "TIME_STOP", "REGIME_CHANGE", "STOP_LOSS"):
            exit_reason = reason
            exit_dt = cur_dt
            exit_mark = mark
            exit_pnl_pct = pnl_pct
            break

    if exit_reason is None and daily_rows:
        # Force-close at end of window
        last = daily_rows[-1]
        exit_reason = "EXPIRY_OR_END"
        exit_dt = last["date"]
        exit_mark = last["mark_value"]
        exit_pnl_pct = last["pnl_pct"]

    # ---------------------------------------------------------------- summary
    daily_df = pd.DataFrame(daily_rows)

    if daily_df.empty:
        return None

    F_star = daily_df["F"].max()
    min_short_z = daily_df["short_z"].min()
    max_short_vega_ratio = daily_df["short_vega_ratio"].max()
    max_pnl_pct = daily_df["pnl_pct"].max()

    summary = {
        "entry_date": entry_dt,
        "exit_date": exit_dt,
        "structure": structure.name,
        "K_L": K_long,
        "K_S": K_short,
        "q": q,
        "F0": F0,
        "F_star": F_star,
        "F_star_z_S": (np.log(K_short / F_star) - 0.5 * sigma0 * sigma0 * tau0)
                        / (sigma0 * np.sqrt(tau0)) if F_star > 0 else np.nan,
        "entry_debit": entry_debit,
        "entry_long_iv": entry_metrics["long_iv"],
        "entry_short_iv": entry_metrics["short_iv"],
        "entry_long_vega": entry_metrics["long_vega"],
        "entry_short_vega": entry_metrics["short_vega"],
        "entry_short_vega_ratio": entry_metrics["short_vega_ratio"],
        "entry_z_S": entry_metrics["short_z"],
        "exit_value": exit_mark,
        "exit_intrinsic": daily_df.iloc[-1]["intrinsic"] if not daily_df.empty else np.nan,
        "kappa_at_exit": daily_df.iloc[-1]["kappa"],
        "kappa_min": daily_df["kappa"].min(),
        "max_short_vega_ratio": max_short_vega_ratio,
        "min_z_S": min_short_z,
        "max_pnl_pct": max_pnl_pct,
        "pnl": exit_mark - entry_debit,
        "pnl_pct": exit_pnl_pct,
        "exit_reason": exit_reason,
        "holding_days": (exit_dt - entry_dt).days if exit_dt else 0,
    }
    return summary, daily_df


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run_lab(signals_path: str = "outputs/signals_dataset.parquet"):
    """
    Run the full compression lab.

    Returns:
        (summaries_df, daily_df, universe_df)
    """
    df = pd.read_parquet(signals_path)
    df.index = pd.to_datetime(df.index)

    universe = build_universe()
    expiry_cal = build_vix_expiry_calendar(
        df.index.min().year, df.index.max().year + 1
    )

    summaries: List[dict] = []
    all_daily: List[pd.DataFrame] = []
    skipped: List[Tuple[str, str]] = []

    for _, urow in universe.iterrows():
        entry_ts = pd.Timestamp(urow["entry_date"])
        if entry_ts not in df.index:
            # snap to nearest available trading day going forward
            future = df.index[df.index >= entry_ts]
            if future.empty:
                skipped.append((str(urow["entry_date"]), "no_data"))
                continue
            entry_ts = future[0]
        entry_dt = entry_ts.date()

        for spec in STRUCTURES:
            res = simulate_one(df, entry_dt, spec, expiry_cal)
            if res is None:
                skipped.append((str(entry_dt), f"sim_failed_{spec.name}"))
                continue
            summary, daily = res
            summary["is_actual_trade"] = bool(urow["is_actual_trade"])
            summaries.append(summary)
            all_daily.append(daily)

    summaries_df = pd.DataFrame(summaries)
    daily_df = pd.concat(all_daily, ignore_index=True) if all_daily else pd.DataFrame()

    return summaries_df, daily_df, universe, skipped
