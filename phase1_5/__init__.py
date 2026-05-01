"""
phase1_5
========
Standalone Phase 1.5 backtest of the 1x0.5 asymmetric ratio call spread on
real NBBO chain data. Diagnostic / validation only — does not modify any
production engine, signals, or strike-selection code.

Reuses outputs/signals_dataset.parquet (HMM + composite signals from v1.6) and
outputs/cache/vix_option_chains/ (real Bloomberg NBBO).

Run:
    python -m phase1_5.run
"""
