"""
compression_lab/pricing.py
==========================
Black-76 pricing utilities for VIX call options + analytic Greeks
+ modeled NBBO (since the project lacks an actual chain feed).

IV input is VVIX/100 (treated as flat across strikes for diagnostic
purposes — smile is second-order to the structural compression
dynamics this lab is designed to test).

Bid/ask is modeled as mid ± half-spread, with spread = max(0.05, 5%·mid).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


# Quoted-spread floor and proportional component (used for both legs).
BID_ASK_FLOOR = 0.05
BID_ASK_PCT = 0.05


def _safe_d1(F: float, K: float, sigma: float, tau: float) -> float:
    if tau <= 0 or sigma <= 0 or F <= 0 or K <= 0:
        return np.nan
    return (np.log(F / K) + 0.5 * sigma * sigma * tau) / (sigma * np.sqrt(tau))


def black76_call(F: float, K: float, sigma: float, tau: float) -> float:
    """Black-76 undiscounted call price (zero rates assumption — fine for short tenors)."""
    if tau <= 0 or sigma <= 0:
        return max(F - K, 0.0)
    d1 = _safe_d1(F, K, sigma, tau)
    d2 = d1 - sigma * np.sqrt(tau)
    return F * norm.cdf(d1) - K * norm.cdf(d2)


def vega(F: float, K: float, sigma: float, tau: float) -> float:
    """Per-1.0-vol vega: ∂C/∂σ = F·φ(d1)·√τ."""
    if tau <= 0 or sigma <= 0 or F <= 0 or K <= 0:
        return 0.0
    d1 = _safe_d1(F, K, sigma, tau)
    return F * norm.pdf(d1) * np.sqrt(tau)


def stress_distance_z(K: float, F: float, sigma: float, tau: float) -> float:
    """
    z_S = [ln(K/F) - 0.5·σ²·τ] / (σ·√τ)
    Stress distance from current forward F to strike K. z_S ≈ 0 means the
    short strike sits right on the stressed forward (max vega zone).
    """
    if tau <= 0 or sigma <= 0 or F <= 0 or K <= 0:
        return np.nan
    return (np.log(K / F) - 0.5 * sigma * sigma * tau) / (sigma * np.sqrt(tau))


def model_bid_ask(mid: float) -> tuple[float, float]:
    """Symmetric bid/ask around mid: floor of 5c, otherwise 5% proportional."""
    if not np.isfinite(mid) or mid <= 0:
        return 0.0, max(BID_ASK_FLOOR, 0.0)
    half_spread = max(BID_ASK_FLOOR, BID_ASK_PCT * mid) / 2.0
    bid = max(0.0, mid - half_spread)
    ask = mid + half_spread
    return bid, ask


def price_leg(F: float, K: float, sigma: float, tau: float) -> dict:
    """Compute mid, bid, ask, vega, IV, z for a single call leg."""
    mid = black76_call(F, K, sigma, tau)
    bid, ask = model_bid_ask(mid)
    return {
        "mid": mid,
        "bid": bid,
        "ask": ask,
        "vega": vega(F, K, sigma, tau),
        "iv": sigma,
        "z": stress_distance_z(K, F, sigma, tau),
    }


def spread_metrics(
    F: float,
    K_long: int,
    K_short: int,
    q: float,
    sigma: float,
    tau: float,
) -> dict:
    """
    Compute every metric the compression lab needs for one (long, short, q)
    structure at a given (F, σ, τ).

    Returns:
        long_*, short_*: per-leg quotes and Greeks
        entry_debit: ask(long) - q·bid(short)              (cross to enter)
        mark_value:  bid(long) - q·ask(short)              (cross to exit / mark-to-bid)
        intrinsic:   max(F-K_long, 0) - q·max(F-K_short, 0)
        kappa:       mark_value / intrinsic when intrinsic > 0
        short_vega_ratio R_v: q·v_S / v_L
        package_width: (ask_L - bid_S) - (bid_L - ask_S) = sum of leg bid/ask spreads
    """
    L = price_leg(F, K_long, sigma, tau)
    S = price_leg(F, K_short, sigma, tau)

    entry_debit = L["ask"] - q * S["bid"]
    mark_value = L["bid"] - q * S["ask"]
    intrinsic = max(F - K_long, 0.0) - q * max(F - K_short, 0.0)

    if intrinsic > 1e-9:
        kappa = mark_value / intrinsic
    else:
        kappa = np.nan

    if L["vega"] > 1e-9:
        short_vega_ratio = q * S["vega"] / L["vega"]
    else:
        short_vega_ratio = np.nan

    package_width = (L["ask"] - S["bid"]) - (L["bid"] - S["ask"])  # = (ask_L-bid_L)+(ask_S-bid_S)

    return {
        "long_mid": L["mid"], "long_bid": L["bid"], "long_ask": L["ask"],
        "long_vega": L["vega"], "long_iv": L["iv"], "long_z": L["z"],
        "short_mid": S["mid"], "short_bid": S["bid"], "short_ask": S["ask"],
        "short_vega": S["vega"], "short_iv": S["iv"], "short_z": S["z"],
        "entry_debit": entry_debit,
        "mark_value": mark_value,
        "intrinsic": intrinsic,
        "kappa": kappa,
        "short_vega_ratio": short_vega_ratio,
        "package_width": package_width,
    }
