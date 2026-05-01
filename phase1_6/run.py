"""
phase1_6/run.py
===============
Sweep entry point: 5 profit-target values × 2 directional-filter modes = 10 configs.

    python -m phase1_6.run
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from phase1_6.engine import Phase16Engine


logging.basicConfig(
    level=logging.WARNING,   # quiet — sweep produces a single table at the end
    format="%(asctime)s | %(name)-22s | %(levelname)-5s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("phase1_6")


SIGNALS_PATH = Path("outputs/signals_dataset.parquet")
OUT_DIR = Path("outputs/phase1_6")

TARGET_PCTS = [0.50, 0.75, 1.00, 1.25, 1.50]
FILTER_MODES = [False, True]


def _money(x: float) -> str:
    sign = "-" if x < 0 else "+"
    return f"{sign}${abs(x):.2f}"


def main():
    if not SIGNALS_PATH.exists():
        raise FileNotFoundError(f"{SIGNALS_PATH} not found.")

    df = pd.read_parquet(SIGNALS_PATH)
    df.index = pd.to_datetime(df.index)

    print()
    print("=" * 92)
    print("PHASE 1.6 SWEEP — 1x0.5 asymmetric, debit-relative target × directional filter")
    print("=" * 92)
    print(f"Signals          : {SIGNALS_PATH} ({len(df)} rows, {df.index.min().date()}…{df.index.max().date()})")
    print(f"Chain data       : outputs/cache/vix_option_chains/ (real NBBO via OptionChainStore)")
    print(f"Targets swept    : {TARGET_PCTS}  (mark >= debit*(1+t))")
    print(f"Filter modes     : OFF and ON  (block if VIX_Mom_5d<0 OR UX2/UX1 > 5d MA)")
    print("-" * 92)

    rows = []
    all_results = {}

    for dir_filter in FILTER_MODES:
        for target_pct in TARGET_PCTS:
            label = f"t={target_pct:.2f},dir={'on' if dir_filter else 'off'}"
            engine = Phase16Engine(
                profit_target_debit_pct=target_pct,
                directional_filter=dir_filter,
            )
            res = engine.run(df)
            all_results[label] = res

            rows.append({
                "config": label,
                "target_pct": target_pct,
                "dir_filter": "on" if dir_filter else "off",
                "trades": res["total_trades"],
                "win_pct": round(res["win_rate_pct"], 1),
                "PF": round(res["profit_factor"], 2) if np.isfinite(res["profit_factor"]) else float("inf"),
                "total_pnl": round(res["total_pnl"], 2),
                "sharpe": round(res["sharpe_ratio"], 2),
                "max_dd": round(res["max_drawdown"], 2),
                "avg_hold": round(res["avg_holding_days"], 1),
            })

    table = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / "sweep_summary.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)

    print("\nSweep results (10 configs):")
    print(table.to_string(index=False))

    # ----- pick best by total P&L (tie-break: Sharpe, then PF) -----
    table_sorted = table.sort_values(
        ["total_pnl", "sharpe", "PF"], ascending=False
    ).reset_index(drop=True)
    best = table_sorted.iloc[0]
    print("\n" + "-" * 92)
    print("Best config by P&L (tie-break Sharpe, PF):")
    print(f"  {best['config']}  ->  P&L {_money(best['total_pnl'])} | "
          f"Sharpe {best['sharpe']:.2f} | PF {best['PF']:.2f} | "
          f"WinRate {best['win_pct']:.1f}% | MaxDD {_money(best['max_dd'])} | "
          f"{best['trades']} trades")
    print("-" * 92)

    # ----- best config full trade log -----
    best_res = all_results[best["config"]]
    best_trades = best_res["trades"]
    if not best_trades.empty:
        best_trades.to_csv(OUT_DIR / f"best_{best['config'].replace(',', '_').replace('=','-')}_trades.csv",
                          index=False)
        cols = [
            "id", "entry_date", "exit_date", "K_long", "K_short",
            "entry_F", "F_exit", "entry_debit", "exit_price",
            "pnl", "pnl_pct", "exit_reason",
            "short_vega_ratio_exit", "z_S_exit", "holding_days",
        ]
        present = [c for c in cols if c in best_trades.columns]
        print("\nBest-config trade log:")
        print(best_trades[present].to_string(index=False))

    # ----- baseline comparison -----
    print("\n" + "=" * 92)
    print("BASELINE COMPARISON")
    print("=" * 92)
    print(f"  v1.6 production (narrow 1x1, real NBBO)   : +$2.32  | Sharpe  0.73")
    print(f"  Phase 1.5 (asym 1x0.5, 75% of max_profit) : +$0.58  | Sharpe  0.04")
    print(f"  Phase 1.6 best ({best['config']})  :"
          f" {_money(best['total_pnl'])} | Sharpe {best['sharpe']:>5.2f}")
    print("=" * 92)

    log.info("Sweep saved to %s", OUT_DIR / "sweep_summary.csv")


if __name__ == "__main__":
    main()
