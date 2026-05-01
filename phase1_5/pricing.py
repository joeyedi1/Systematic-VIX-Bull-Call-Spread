"""
phase1_5/pricing.py
===================
Black-76 utilities for Phase 1.5 reporting:
    - implied vol inversion from market mid
    - vega
    - z_S stress distance

These are NOT used for entry/exit pricing (that uses real NBBO from
OptionChainStore). They feed the per-trade audit columns the user asked for:
    short_vega_ratio at exit, z_S at exit.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq


# ---------------------------------------------------------------------------
# Black-76
# ---------------------------------------------------------------------------

def _d1(F: float, K: float, sigma: float, tau: float) -> float:
    return (np.log(F / K) + 0.5 * sigma * sigma * tau) / (sigma * np.sqrt(tau))


def black76_call(F: float, K: float, sigma: float, tau: float) -> float:
    """Undiscounted call (zero rates — fine for short tenors)."""
    if tau <= 0 or sigma <= 0 or F <= 0 or K <= 0:
        return max(F - K, 0.0)
    d1 = _d1(F, K, sigma, tau)
    d2 = d1 - sigma * np.sqrt(tau)
    return F * norm.cdf(d1) - K * norm.cdf(d2)


def vega(F: float, K: float, sigma: float, tau: float) -> float:
    """Per-1.0-vol vega: ∂C/∂σ = F·φ(d1)·√τ."""
    if tau <= 0 or sigma <= 0 or F <= 0 or K <= 0:
        return 0.0
    d1 = _d1(F, K, sigma, tau)
    return F * norm.pdf(d1) * np.sqrt(tau)


def stress_distance_z(K: float, F: float, sigma: float, tau: float) -> float:
    """z_S = [ln(K/F) - 0.5·σ²·τ] / (σ·√τ)."""
    if tau <= 0 or sigma <= 0 or F <= 0 or K <= 0:
        return float("nan")
    return (np.log(K / F) - 0.5 * sigma * sigma * tau) / (sigma * np.sqrt(tau))


# ---------------------------------------------------------------------------
# Implied vol inversion
# ---------------------------------------------------------------------------

def implied_vol(price: float, F: float, K: float, tau: float,
                sigma_lo: float = 0.05, sigma_hi: float = 5.0) -> float:
    """
    Solve Black76(F, K, σ, τ) = price for σ. Returns NaN if the price is
    outside the no-arbitrage envelope or the solver fails.
    """
    if (
        not all(map(np.isfinite, [price, F, K, tau]))
        or tau <= 0 or F <= 0 or K <= 0 or price <= 0
    ):
        return float("nan")

    intrinsic = max(F - K, 0.0)
    upper = F  # Black-76 call is bounded above by F
    if price <= intrinsic + 1e-6:
        return float("nan")
    if price >= upper - 1e-6:
        return float("nan")

    f_lo = black76_call(F, K, sigma_lo, tau) - price
    f_hi = black76_call(F, K, sigma_hi, tau) - price
    if f_lo * f_hi > 0:
        # Walk the upper bound out; rare for VIX vol-of-vol.
        for hi in (8.0, 12.0, 20.0):
            f_hi = black76_call(F, K, hi, tau) - price
            if f_lo * f_hi <= 0:
                sigma_hi = hi
                break
        else:
            return float("nan")

    try:
        return brentq(lambda s: black76_call(F, K, s, tau) - price,
                      sigma_lo, sigma_hi, xtol=1e-5, maxiter=80)
    except (RuntimeError, ValueError):
        return float("nan")
