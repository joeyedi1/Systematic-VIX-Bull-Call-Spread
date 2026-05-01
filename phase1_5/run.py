"""
phase1_5/run.py
===============
Entry point for the Phase 1.5 backtest.

    python -m phase1_5.run
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from phase1_5.engine import Phase15Engine, PROFIT_TARGET_PCT_OF_MAX, SHORT_RATIO


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-22s | %(levelname)-5s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("phase1_5")


SIGNALS_PATH = Path("outputs/signals_dataset.parquet")
OUT_DIR = Path("outputs/phase1_5")


def _format_money(x: float) -> str:
    sign = "-" if x < 0 else "+"
    return f"{sign}${abs(x):.2f}"


def main():
    if not SIGNALS_PATH.exists():
        raise FileNotFoundError(
            f"{SIGNALS_PATH} not found — run main.py to regenerate signals first."
        )

    log.info("=" * 72)
    log.info("PHASE 1.5  —  1x0.5 asymmetric ratio call spread on real NBBO")
    log.info("=" * 72)
    log.info("Strikes  : K_L = round(F-1), K_S = round(F+9), q = %.2f", SHORT_RATIO)
    log.info("Entry    : ask(K_L) - %.2f * bid(K_S)   (real NBBO, market fill)", SHORT_RATIO)
    log.info("Mark     : mid(K_L) - %.2f * mid(K_S)", SHORT_RATIO)
    log.info("Exit     : bid(K_L) - %.2f * ask(K_S)", SHORT_RATIO)
    log.info("Profit   : %.0f%% of max_profit (single full exit, no scale-out)",
             PROFIT_TARGET_PCT_OF_MAX * 100)
    log.info("-" * 72)

    df = pd.read_parquet(SIGNALS_PATH)
    df.index = pd.to_datetime(df.index)
    log.info("Loaded signals: %d rows  (%s … %s)",
             len(df), df.index.min().date(), df.index.max().date())

    engine = Phase15Engine()
    log.info("Chain store ready: real NBBO active.")

    result = engine.run(df)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    trades = result["trades"]
    if not trades.empty:
        trades.to_csv(OUT_DIR / "phase1_5_trades.csv", index=False)
        result["daily_pnl"].to_csv(OUT_DIR / "phase1_5_daily_pnl.csv")
        result["cum_pnl"].to_csv(OUT_DIR / "phase1_5_cumulative_pnl.csv")

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)

    print("\n" + "=" * 72)
    print("PHASE 1.5  RESULTS  —  1x0.5 ASYMMETRIC RATIO ON REAL NBBO")
    print("=" * 72)
    print(f"Total Trades       : {result['total_trades']}")
    print(f"Winning Trades     : {result['winning_trades']}")
    print(f"Losing Trades      : {result['losing_trades']}")
    print(f"Win Rate           : {result['win_rate_pct']:.1f}%")
    print(f"Avg Win            : {_format_money(result['avg_win'])}")
    print(f"Avg Loss           : {_format_money(result['avg_loss'])}")
    pf = result["profit_factor"]
    print(f"Profit Factor      : {pf:.2f}" if np.isfinite(pf) else f"Profit Factor      : ∞")
    print(f"Total P&L          : {_format_money(result['total_pnl'])}")
    print(f"Max Drawdown       : {_format_money(result['max_drawdown'])}")
    print(f"Sharpe Ratio       : {result['sharpe_ratio']:.2f}")
    print(f"Avg Holding Days   : {result['avg_holding_days']:.1f}")
    print("-" * 72)
    print("Direct comparison vs production engine:")
    print(f"  v1.5 (narrow 1x1, real NBBO)        : -$0.69")
    print(f"  v1.6 (narrow 1x1 + tighter filters) : +$2.32")
    print(f"  Phase 1.5 (1x0.5 asymmetric)        : {_format_money(result['total_pnl'])}")
    print("=" * 72)

    if not trades.empty:
        cols = [
            "id", "entry_date", "exit_date", "K_long", "K_short", "entry_F", "F_exit",
            "entry_debit", "exit_price", "max_profit", "pnl", "pnl_pct",
            "short_vega_ratio_exit", "z_S_exit", "exit_reason", "holding_days",
        ]
        present = [c for c in cols if c in trades.columns]
        print("\nTrade Log (per-trade short_vega_ratio + z_S at exit):")
        print(trades[present].to_string(index=False))

        # Toxic-zone summary
        toxic = (trades["z_S_exit"].abs() < 0.5) & (trades["short_vega_ratio_exit"] > 0.8)
        n_toxic = int(toxic.sum())
        n_total = len(trades)
        print("\nToxic-zone exposure at exit (|z_S|<0.5 AND short_vega_ratio>0.8):")
        print(f"  {n_toxic} of {n_total} trades ({100*n_toxic/n_total:.1f}%)")
        if not trades["short_vega_ratio_exit"].dropna().empty:
            print(f"  short_vega_ratio mean : {trades['short_vega_ratio_exit'].mean():.3f}")
            print(f"  short_vega_ratio max  : {trades['short_vega_ratio_exit'].max():.3f}")
        if not trades["z_S_exit"].dropna().empty:
            print(f"  z_S min              : {trades['z_S_exit'].min():.3f}")
            print(f"  z_S median           : {trades['z_S_exit'].median():.3f}")
        print("=" * 72)

    log.info("Wrote %d trades → %s", len(trades), OUT_DIR / "phase1_5_trades.csv")
    return result


if __name__ == "__main__":
    main()
