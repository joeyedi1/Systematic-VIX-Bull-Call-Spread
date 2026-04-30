"""
compression_lab/run.py
======================
Entry point — run the lab end-to-end and save the three diagnostic outputs.

    python -m compression_lab.run
"""

from __future__ import annotations

import logging
import pandas as pd

from .analyze import run_lab
from .outputs import write_all, OUT_DIR


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-22s | %(levelname)-5s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("compression_lab")


def main():
    log.info("=" * 64)
    log.info("COMPRESSION LAB (Phase 1, diagnostic-only)")
    log.info("=" * 64)
    log.info("IV proxy : VVIX/100, flat across strikes")
    log.info("NBBO     : modeled (5%% prop, $0.05 floor) — chain feed unavailable")
    log.info("Universe : 13 actual v1.5/v1.6 trades + 7 filtered candidate days")
    log.info("Structures: narrow_1x1, wider_1x1, far_wing_1x1, vfar_wing_1x1, asym_1x05")
    log.info("-" * 64)

    summaries, daily, universe, skipped = run_lab()
    log.info("Universe size      : %d", len(universe))
    log.info("(entry,structure)  : %d simulated, %d skipped", len(summaries), len(skipped))
    if skipped:
        log.warning("Skipped pairs: %s", skipped[:5])

    paths = write_all(summaries, daily)

    log.info("-" * 64)
    log.info("OUTPUT A heatmap : %s", paths["heatmap"])
    log.info("OUTPUT B audit   : %s", paths["audit"])
    log.info("OUTPUT C summary : %s", paths["summary"])
    log.info("-" * 64)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    log.info("Structure comparison (Output C):\n%s",
             paths["summary_df"].to_string(index=False))

    print("\nWorst 10 (structure × entry) by P&L:")
    print(paths["audit_df"].head(10)[
        ["entry_date", "structure", "K_L", "K_S", "entry_debit", "exit_value",
         "kappa_at_exit", "max_short_vega_ratio", "min_z_S", "pnl", "pnl_pct", "exit_reason"]
    ].to_string(index=False))

    print("\nBest 10 (structure × entry) by P&L:")
    print(paths["audit_df"].tail(10)[
        ["entry_date", "structure", "K_L", "K_S", "entry_debit", "exit_value",
         "kappa_at_exit", "max_short_vega_ratio", "min_z_S", "pnl", "pnl_pct", "exit_reason"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
