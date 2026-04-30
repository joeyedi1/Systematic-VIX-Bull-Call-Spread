"""
scripts/pull_phase1_5_chains.py
===============================
One-shot Bloomberg pull for Phase 1.5 NBBO validation.

For every trade in outputs/backtest_trades.csv we:
  1. Derive the matching VIX expiry from (entry_date + dte_at_entry).
  2. Compute F = matched UXn future at entry, then K_long = round(F-1),
     K_short = round(F+9) for the 1x0.5 asymmetric structure.
  3. Group strikes by expiry so each Bloomberg call covers many trades at once.
  4. Pull daily PX_BID / PX_ASK / PX_LAST / PX_MID / IVOL_MID / DELTA_MID /
     VEGA_MID / THETA_MID / OPEN_INT / PX_VOLUME from the first relevant entry
     day through the expiry date.
  5. Cache to outputs/cache/options_chain_phase1_5.parquet (long format,
     one row per (Date, Expiry, Strike) with all fields as columns).

Run on a Bloomberg terminal:
    python scripts/pull_phase1_5_chains.py

The script makes ONE BDH call per unique expiry (8 in total for the v1.5/v1.6
trade set), which is well within standard BDH limits and should complete in a
few minutes.

If a single BDH call fails the script logs the failure and continues with the
remaining expiries — partial results are still cached so a re-run only needs
to refill the gaps.
"""

from __future__ import annotations

import calendar
import logging
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pandas as pd

# Make sure project root is on sys.path when running from anywhere.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.bloomberg_fetcher import BloombergDataPipeline  # noqa: E402


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-25s | %(levelname)-5s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("phase1_5_pull")


TRADES_PATH = PROJECT_ROOT / "outputs" / "backtest_trades.csv"
SIGNALS_PATH = PROJECT_ROOT / "outputs" / "signals_dataset.parquet"
CACHE_PATH = PROJECT_ROOT / "outputs" / "cache" / "options_chain_phase1_5.parquet"


# ---------------------------------------------------------------------------
# VIX expiry calendar (mirrors backtest/engine.py + compression_lab/universe.py)
# ---------------------------------------------------------------------------

def _third_friday(year: int, month: int) -> date:
    cal = calendar.monthcalendar(year, month)
    fridays = [w[4] for w in cal if w[4] != 0]
    return date(year, month, fridays[2])


def vix_expiry_calendar(year_start: int, year_end: int) -> List[date]:
    out: List[date] = []
    for y in range(year_start, year_end + 1):
        for m in range(1, 13):
            next_m = m + 1 if m < 12 else 1
            next_y = y if m < 12 else y + 1
            third_fri = _third_friday(next_y, next_m)
            out.append(third_fri - timedelta(days=30))
    return sorted(out)


def ux_column_for(entry_dt: date, target_expiry: date, calendar_: List[date]) -> str | None:
    n = 0
    for exp in calendar_:
        if exp <= entry_dt:
            continue
        n += 1
        if exp == target_expiry:
            return f"UX{n}" if n <= 9 else None
    return None


# ---------------------------------------------------------------------------
# Build the (expiry, strikes, fetch-window) plan
# ---------------------------------------------------------------------------

def build_plan() -> Tuple[Dict[date, Dict], pd.DataFrame]:
    """
    Returns:
        plan: { expiry_date -> {"strikes": set[int], "start": date, "end": date,
                                 "trades": [trade_id, ...]} }
        trades_df: per-trade derived strikes (for audit / Phase 1.5 backtest).
    """
    if not TRADES_PATH.exists():
        raise FileNotFoundError(f"Trade list not found: {TRADES_PATH}. "
                                f"Run the v1.5/v1.6 backtest first.")
    if not SIGNALS_PATH.exists():
        raise FileNotFoundError(f"Signals dataset not found: {SIGNALS_PATH}.")

    trades = pd.read_csv(TRADES_PATH)
    trades["entry_date"] = pd.to_datetime(trades["entry_date"])
    trades["exit_date"] = pd.to_datetime(trades["exit_date"])

    sig = pd.read_parquet(SIGNALS_PATH)
    sig.index = pd.to_datetime(sig.index)

    expiry_cal = vix_expiry_calendar(
        sig.index.min().year, sig.index.max().year + 1
    )

    rows = []
    plan: Dict[date, Dict] = {}

    for _, r in trades.iterrows():
        entry_dt = r["entry_date"].date()
        dte = int(r["dte_at_entry"])
        expiry_dt = entry_dt + timedelta(days=dte)

        ux_col = ux_column_for(entry_dt, expiry_dt, expiry_cal)
        if ux_col is None:
            log.warning("Trade %s: no UX column for expiry %s — skipping", r["id"], expiry_dt)
            continue

        if r["entry_date"] not in sig.index:
            log.warning("Trade %s: entry %s missing from signals dataset — skipping",
                        r["id"], entry_dt)
            continue

        F = float(sig.loc[r["entry_date"], ux_col])
        K_long = int(round(F - 1))
        K_short = int(round(F + 9))

        rows.append({
            "trade_id": int(r["id"]),
            "entry_date": entry_dt,
            "exit_date": r["exit_date"].date(),
            "expiry_date": expiry_dt,
            "ux_col": ux_col,
            "F_at_entry": F,
            "K_long": K_long,
            "K_short": K_short,
            "orig_long_strike": int(r["long_strike"]),
            "orig_short_strike": int(r["short_strike"]),
        })

        slot = plan.setdefault(expiry_dt, {
            "strikes": set(),
            "start": entry_dt,
            "end": expiry_dt,
            "trades": [],
        })
        slot["strikes"].update([K_long, K_short])
        slot["start"] = min(slot["start"], entry_dt)
        slot["trades"].append(int(r["id"]))

    derived = pd.DataFrame(rows)
    return plan, derived


# ---------------------------------------------------------------------------
# Bloomberg pull
# ---------------------------------------------------------------------------

def fetch_one_expiry(
    pipeline: BloombergDataPipeline,
    expiry_dt: date,
    strikes: List[int],
    start_dt: date,
    end_dt: date,
) -> pd.DataFrame:
    """Fetch one (expiry, strikes) batch and return long-format chain rows."""
    expiry_str = expiry_dt.strftime("%m/%d/%y")  # Bloomberg "MM/DD/YY"
    start_str = (start_dt - timedelta(days=2)).strftime("%Y%m%d")
    end_str = end_dt.strftime("%Y%m%d")

    log.info("→ pulling expiry %s strikes %s [%s … %s]",
             expiry_str, sorted(strikes), start_str, end_str)

    raw = pipeline.fetch_vix_options_history(
        expiry_date=expiry_str,
        strikes=sorted(strikes),
        start_date=start_str,
        end_date=end_str,
        option_type="C",
    )
    if raw.empty:
        log.warning("   empty result for expiry %s", expiry_str)
        return raw

    raw = raw.copy()
    raw["Expiry"] = expiry_dt
    raw["Strike"] = raw["Strike"].astype(int)
    return raw


def main():
    log.info("=" * 64)
    log.info("PHASE 1.5  — pulling NBBO for 1x0.5 asymmetric structure")
    log.info("=" * 64)

    plan, derived = build_plan()
    log.info("Trades planned        : %d", len(derived))
    log.info("Unique expiries       : %d", len(plan))
    total_strike_calls = sum(len(p["strikes"]) for p in plan.values())
    log.info("Total (expiry,strike) : %d", total_strike_calls)
    log.info("-" * 64)

    # Echo the per-expiry plan so the user can sanity check before any pulls.
    for exp_dt in sorted(plan.keys()):
        slot = plan[exp_dt]
        log.info("  %s | strikes=%s | window %s..%s | trades=%s",
                 exp_dt, sorted(slot["strikes"]),
                 slot["start"], slot["end"], slot["trades"])
    log.info("-" * 64)

    derived_path = PROJECT_ROOT / "outputs" / "cache" / "phase1_5_trade_derived.csv"
    derived_path.parent.mkdir(parents=True, exist_ok=True)
    derived.to_csv(derived_path, index=False)
    log.info("Wrote per-trade derived strike map → %s", derived_path)

    # ------------------------------------------------------------ Bloomberg
    pipeline = BloombergDataPipeline(use_cache=False)
    all_chunks: List[pd.DataFrame] = []
    failures: List[Tuple[date, str]] = []

    try:
        for exp_dt in sorted(plan.keys()):
            slot = plan[exp_dt]
            try:
                chunk = fetch_one_expiry(
                    pipeline,
                    exp_dt,
                    sorted(slot["strikes"]),
                    slot["start"],
                    slot["end"],
                )
                if not chunk.empty:
                    all_chunks.append(chunk)
            except Exception as exc:
                log.exception("   FAILED expiry %s: %s", exp_dt, exc)
                failures.append((exp_dt, str(exc)))
    finally:
        try:
            pipeline.close()
        except Exception:
            pass

    if not all_chunks:
        log.error("No chains pulled. Aborting cache write.")
        sys.exit(1)

    chain = pd.concat(all_chunks, ignore_index=True)
    # Stabilise schema/order
    front_cols = ["Date", "Expiry", "Strike", "Strike_Label", "Ticker"]
    other_cols = [c for c in chain.columns if c not in front_cols]
    chain = chain[front_cols + other_cols]
    chain = chain.sort_values(["Expiry", "Strike", "Date"]).reset_index(drop=True)

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    chain.to_parquet(CACHE_PATH)
    log.info("=" * 64)
    log.info("Cached %d rows × %d columns → %s",
             len(chain), len(chain.columns), CACHE_PATH)
    log.info("Coverage:")
    cov = chain.groupby("Expiry").agg(
        n_rows=("Date", "count"),
        n_strikes=("Strike", "nunique"),
        first_date=("Date", "min"),
        last_date=("Date", "max"),
    )
    log.info("\n%s", cov.to_string())
    if failures:
        log.warning("FAILED expiries (re-run to retry): %s", failures)
    log.info("=" * 64)


if __name__ == "__main__":
    main()
