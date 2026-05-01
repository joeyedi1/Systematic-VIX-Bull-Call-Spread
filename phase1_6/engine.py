"""
phase1_6/engine.py
==================
Phase 1.6 backtest engine — parametric variant of phase1_5.engine.

Two knobs versus Phase 1.5:
    profit_target_debit_pct: float
        EXIT_PROFIT_TARGET fires when mark >= entry_debit * (1 + target_pct).
        Phase 1.5 used a fixed 75% of max_profit which almost never fired for
        the 1x0.5 structure (max_profit ≈ width − debit ≈ 7.5x debit).

    directional_filter: bool
        When True, blocks an entry on top of v1.6's existing filters when:
            VIX_Momentum_5d < 0         (VIX is currently falling)
          OR  UX2/UX1 today > 5d MA     (term structure rolling up)
        These two conditions catch post-spike-recovery setups that the
        existing >= -3% momentum filter alone misses.

Everything else (strikes K_L=F-1, K_S=F+9, q=0.5, real NBBO entry/mark/exit
with intrinsic floor + stale-quote guards, signal-reset cooldown, max-2
concurrent, LOW_VOL gate, time-stop, regime-change, stop-loss) is identical
to phase1_5.engine.
"""

from __future__ import annotations

import calendar
import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config.settings import BACKTEST, SIGNAL, STRIKE
from data.option_chain_store import OptionChainStore
from regime.hmm_classifier import VolRegime

from phase1_5.pricing import implied_vol, stress_distance_z, vega

logger = logging.getLogger(__name__)


SHORT_RATIO: float = 0.5


# ---------------------------------------------------------------------------
# Position
# ---------------------------------------------------------------------------

@dataclass
class Position:
    id: int
    entry_date: str
    expiry_date: str
    K_long: int
    K_short: int
    q: float
    entry_debit: float
    entry_F: float
    entry_dte: int
    entry_regime: int
    max_profit: float

    current_price: float = 0.0
    current_pnl: float = 0.0
    current_dte: int = 0

    exit_date: Optional[str] = None
    exit_price: float = 0.0
    exit_reason: str = ""

    F_exit: float = float("nan")
    sigma_long_exit: float = float("nan")
    sigma_short_exit: float = float("nan")
    vega_long_exit: float = float("nan")
    vega_short_exit: float = float("nan")
    short_vega_ratio_exit: float = float("nan")
    z_S_exit: float = float("nan")
    long_mid_exit: float = float("nan")
    short_mid_exit: float = float("nan")

    @property
    def is_open(self) -> bool:
        return self.exit_date is None


# ---------------------------------------------------------------------------
# VIX expiry calendar
# ---------------------------------------------------------------------------

def _third_friday(year: int, month: int) -> date:
    cal = calendar.monthcalendar(year, month)
    fris = [w[4] for w in cal if w[4] != 0]
    return date(year, month, fris[2])


def _build_vix_expiry_calendar(start_year: int, end_year: int) -> List[date]:
    out: List[date] = []
    for y in range(start_year, end_year + 1):
        for m in range(1, 13):
            nm = m + 1 if m < 12 else 1
            ny = y if m < 12 else y + 1
            out.append(_third_friday(ny, nm) - timedelta(days=30))
    return sorted(out)


def _find_target_expiry(entry_dt: date, calendar_: List[date]) -> Optional[date]:
    dte_min, dte_max = STRIKE.dte_range
    for exp in calendar_:
        d = (exp - entry_dt).days
        if d < dte_min:
            continue
        if d > dte_max:
            return None
        return exp
    return None


def _ux_column(current_dt: date, target_expiry: date, calendar_: List[date]) -> Optional[str]:
    n = 0
    for exp in calendar_:
        if exp <= current_dt:
            continue
        n += 1
        if exp == target_expiry:
            return f"UX{n}" if n <= 9 else None
    return None


# ---------------------------------------------------------------------------
# Helper: build directional filter columns on the signals dataset
# ---------------------------------------------------------------------------

def add_directional_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add the columns required by the directional filter.

    UX2_UX1_Ratio        : today's UX2/UX1
    UX2_UX1_Ratio_5dMA   : 5-day MA of UX2/UX1 (uses prior 5 days strictly)
    """
    out = df.copy()
    out["UX2_UX1_Ratio"] = out["UX2"] / out["UX1"]
    out["UX2_UX1_Ratio_5dMA"] = out["UX2_UX1_Ratio"].rolling(5, min_periods=2).mean()
    return out


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class Phase16Engine:
    """1x0.5 asymmetric ratio backtest with re-tuned exits + optional dir filter."""

    def __init__(
        self,
        chain_store: Optional[OptionChainStore] = None,
        config=BACKTEST,
        signal_config=SIGNAL,
        profit_target_debit_pct: float = 0.75,
        directional_filter: bool = False,
    ):
        self.config = config
        self.signal_config = signal_config
        self.profit_target_debit_pct = profit_target_debit_pct
        self.directional_filter = directional_filter

        self.chain = chain_store or OptionChainStore()
        if not self.chain.available():
            raise RuntimeError(
                "OptionChainStore reports no chain data. Phase 1.6 requires "
                "outputs/cache/vix_option_chains/*.parquet."
            )
        self.positions: List[Position] = []
        self.closed: List[Position] = []
        self._next_id = 1
        self._pending_entry = False
        self._score_rearmed = True
        self._expiry_cal: List[date] = []

    # ------------------------------------------------------------------ run

    def run(self, df: pd.DataFrame) -> Dict:
        df = add_directional_columns(df.sort_index())
        self._expiry_cal = _build_vix_expiry_calendar(
            df.index.min().year, df.index.max().year + 1
        )

        daily_pnl = pd.Series(0.0, index=df.index, name="Daily_PnL")
        prev_pv = 0.0

        for ts, row in df.iterrows():
            date_str = ts.strftime("%Y-%m-%d")

            self._update_positions(row, date_str)
            self._check_exits(row, date_str)
            self._update_cooldown_rearm(row)

            if self._pending_entry:
                self._pending_entry = False
                self._try_entry(row, date_str)

            if bool(row.get("Signal_Entry", False)):
                self._pending_entry = True

            unrealised = sum(p.current_pnl for p in self.positions if p.is_open)
            realised = sum(p.current_pnl for p in self.closed)
            pv = unrealised + realised
            daily_pnl.loc[ts] = pv - prev_pv
            prev_pv = pv

        last_ts = df.index[-1]
        last_str = last_ts.strftime("%Y-%m-%d")
        for pos in list(self.positions):
            if pos.is_open:
                self._close(pos, df.loc[last_ts], last_str, "BACKTEST_END")

        return self._build_result(daily_pnl)

    # ----------------------------------------------------------- entry side

    def _update_cooldown_rearm(self, row: pd.Series):
        if self._score_rearmed:
            return
        if not bool(row.get("Signal_Entry", False)):
            self._score_rearmed = True

    def _passes_directional_filter(self, row: pd.Series) -> bool:
        if not self.directional_filter:
            return True
        mom = row.get("VIX_Momentum_5d", np.nan)
        if not np.isfinite(mom) or mom < 0:
            return False
        ratio = row.get("UX2_UX1_Ratio", np.nan)
        ratio_ma = row.get("UX2_UX1_Ratio_5dMA", np.nan)
        if np.isfinite(ratio) and np.isfinite(ratio_ma) and ratio > ratio_ma:
            return False
        return True

    def _try_entry(self, row: pd.Series, date_str: str):
        if self.closed and not self._score_rearmed:
            return
        if len(self.positions) >= self.config.max_concurrent_positions:
            return
        regime = row.get("Regime", None)
        if regime is None or np.isnan(regime):
            return
        if int(regime) != int(VolRegime.LOW_VOL):
            return

        if not self._passes_directional_filter(row):
            return

        entry_dt = datetime.strptime(date_str, "%Y-%m-%d").date()
        target_exp = _find_target_expiry(entry_dt, self._expiry_cal)
        if target_exp is None:
            return
        ux_col = _ux_column(entry_dt, target_exp, self._expiry_cal)
        if ux_col is None:
            return
        F = row.get(ux_col, np.nan)
        if not np.isfinite(F) or F <= 0:
            return

        K_long = int(round(F - 1))
        K_short = int(round(F + 9))
        expiry_str = target_exp.strftime("%Y-%m-%d")

        long_ask = self.chain.get_call_ask(expiry_str, date_str, K_long)
        short_bid = self.chain.get_call_bid(expiry_str, date_str, K_short)
        if long_ask is None or short_bid is None:
            return

        # Stale-ask guard on long leg
        long_bid = self.chain.get_call_bid(expiry_str, date_str, K_long)
        if long_bid is not None and long_bid > 0:
            if long_ask > 4.0 * long_bid and (long_ask - long_bid) > 1.0:
                return

        gross_debit = long_ask - SHORT_RATIO * short_bid
        if gross_debit <= 0:
            return
        if gross_debit >= 0.6 * (K_short - K_long):
            return

        commission = self.config.commission_per_contract * (1 + SHORT_RATIO) / 100.0
        entry_debit = gross_debit + commission
        max_profit = (K_short - K_long) - entry_debit
        if max_profit <= 0:
            return

        actual_dte = (target_exp - entry_dt).days
        pos = Position(
            id=self._next_id,
            entry_date=date_str,
            expiry_date=expiry_str,
            K_long=K_long,
            K_short=K_short,
            q=SHORT_RATIO,
            entry_debit=round(entry_debit, 4),
            entry_F=float(F),
            entry_dte=actual_dte,
            entry_regime=int(regime),
            max_profit=round(max_profit, 4),
        )
        self._next_id += 1
        self.positions.append(pos)

    # ------------------------------------------------------------ daily mark

    def _update_positions(self, row: pd.Series, date_str: str):
        cur_dt = datetime.strptime(date_str, "%Y-%m-%d").date()
        for pos in self.positions:
            if not pos.is_open:
                continue
            exp_dt = datetime.strptime(pos.expiry_date, "%Y-%m-%d").date()
            pos.current_dte = max(0, (exp_dt - cur_dt).days)

            long_bid = self.chain.get_call_bid(pos.expiry_date, date_str, pos.K_long)
            short_ask = self.chain.get_call_ask(pos.expiry_date, date_str, pos.K_short)

            ux_col = _ux_column(cur_dt, exp_dt, self._expiry_cal)
            F_t = row.get(ux_col) if ux_col else None
            if F_t is None or not np.isfinite(F_t):
                F_t = row.get("UX1", row.get("VIX_Spot", np.nan))
            intrinsic = (
                max(F_t - pos.K_long, 0) - pos.q * max(F_t - pos.K_short, 0)
                if np.isfinite(F_t) else None
            )

            if long_bid is not None and short_ask is not None:
                bid_cross = float(long_bid) - pos.q * float(short_ask)
                if intrinsic is not None and bid_cross < intrinsic:
                    pos.current_price = intrinsic
                else:
                    pos.current_price = bid_cross
            else:
                if intrinsic is None:
                    continue
                if pos.current_dte > 0 and pos.entry_dte > 0:
                    decay = np.sqrt(pos.current_dte / pos.entry_dte)
                    initial_tv = max(pos.entry_debit - intrinsic, 0)
                    pos.current_price = intrinsic + initial_tv * decay * 0.5
                else:
                    pos.current_price = intrinsic

            pos.current_pnl = pos.current_price - pos.entry_debit

    # ---------------------------------------------------------------- exits

    def _check_exits(self, row: pd.Series, date_str: str):
        regime = row.get("Regime", None)
        cur_regime = int(regime) if regime is not None and np.isfinite(regime) else int(VolRegime.TRANSITION)

        for pos in list(self.positions):
            if not pos.is_open:
                continue

            pnl = pos.current_pnl
            pnl_pct = pnl / pos.entry_debit if pos.entry_debit > 0 else 0.0

            reason = None
            # Phase 1.6: debit-relative profit target.
            if pnl_pct >= self.profit_target_debit_pct:
                reason = "EXIT_PROFIT_TARGET"
            elif pos.current_dte <= self.signal_config.pre_settlement_close_dte:
                reason = "EXIT_PRE_SETTLEMENT"
            elif pos.current_dte <= self.signal_config.time_stop_dte and pnl <= 0:
                reason = "EXIT_TIME_STOP"
            elif self.signal_config.regime_exit and cur_regime == int(VolRegime.HIGH_VOL):
                reason = "EXIT_REGIME_CHANGE"
            elif pnl_pct <= -self.signal_config.stop_loss_pct:
                reason = "EXIT_STOP_LOSS"

            if reason:
                self._close(pos, row, date_str, reason)

    def _close(self, pos: Position, row: pd.Series, date_str: str, reason: str):
        long_bid = self.chain.get_call_bid(pos.expiry_date, date_str, pos.K_long)
        short_ask = self.chain.get_call_ask(pos.expiry_date, date_str, pos.K_short)

        cur_dt = datetime.strptime(date_str, "%Y-%m-%d").date()
        exp_dt = datetime.strptime(pos.expiry_date, "%Y-%m-%d").date()
        ux_col = _ux_column(cur_dt, exp_dt, self._expiry_cal)
        F_t = row.get(ux_col) if ux_col else None
        if F_t is None or not np.isfinite(F_t):
            F_t = row.get("UX1", row.get("VIX_Spot", np.nan))
        intrinsic = (
            max(F_t - pos.K_long, 0) - pos.q * max(F_t - pos.K_short, 0)
            if np.isfinite(F_t) else 0.0
        )

        if long_bid is not None and short_ask is not None:
            proceeds = float(long_bid) - pos.q * float(short_ask)
            if proceeds < intrinsic:
                proceeds = intrinsic
        else:
            proceeds = pos.current_price * (1 - self.config.exit_slippage_pct)

        commission = self.config.commission_per_contract * (1 + SHORT_RATIO) / 100.0
        proceeds -= commission

        pos.exit_date = date_str
        pos.exit_price = round(max(proceeds, 0.0), 4)
        pos.current_pnl = round(pos.exit_price - pos.entry_debit, 4)
        pos.exit_reason = reason

        # Audit columns
        tau = max((exp_dt - cur_dt).days, 0) / 365.0
        pos.F_exit = float(F_t) if np.isfinite(F_t) else float("nan")
        long_mid = self.chain.get_call_mid(pos.expiry_date, date_str, pos.K_long)
        short_mid = self.chain.get_call_mid(pos.expiry_date, date_str, pos.K_short)
        pos.long_mid_exit = float(long_mid) if long_mid is not None else float("nan")
        pos.short_mid_exit = float(short_mid) if short_mid is not None else float("nan")
        if np.isfinite(pos.F_exit) and tau > 0:
            if np.isfinite(pos.long_mid_exit) and pos.long_mid_exit > 0:
                pos.sigma_long_exit = implied_vol(pos.long_mid_exit, pos.F_exit, pos.K_long, tau)
            if np.isfinite(pos.short_mid_exit) and pos.short_mid_exit > 0:
                pos.sigma_short_exit = implied_vol(pos.short_mid_exit, pos.F_exit, pos.K_short, tau)
            if np.isfinite(pos.sigma_long_exit):
                pos.vega_long_exit = vega(pos.F_exit, pos.K_long, pos.sigma_long_exit, tau)
            if np.isfinite(pos.sigma_short_exit):
                pos.vega_short_exit = vega(pos.F_exit, pos.K_short, pos.sigma_short_exit, tau)
                pos.z_S_exit = stress_distance_z(pos.K_short, pos.F_exit, pos.sigma_short_exit, tau)
            if (np.isfinite(pos.vega_short_exit) and np.isfinite(pos.vega_long_exit)
                    and pos.vega_long_exit > 1e-9):
                pos.short_vega_ratio_exit = pos.q * pos.vega_short_exit / pos.vega_long_exit

        self.positions.remove(pos)
        self.closed.append(pos)

        if pos.current_pnl < 0:
            self._score_rearmed = False

    # --------------------------------------------------------------- result

    def _build_result(self, daily_pnl: pd.Series) -> Dict:
        rows = []
        for p in self.closed:
            rows.append({
                "id": p.id,
                "entry_date": p.entry_date,
                "exit_date": p.exit_date,
                "K_long": p.K_long,
                "K_short": p.K_short,
                "q": p.q,
                "entry_F": round(p.entry_F, 4),
                "F_exit": round(p.F_exit, 4) if np.isfinite(p.F_exit) else np.nan,
                "entry_debit": p.entry_debit,
                "exit_price": p.exit_price,
                "max_profit": p.max_profit,
                "pnl": p.current_pnl,
                "pnl_pct": round(100 * p.current_pnl / p.entry_debit, 1) if p.entry_debit > 0 else 0.0,
                "exit_reason": p.exit_reason,
                "regime_at_entry": VolRegime(p.entry_regime).name if p.entry_regime in (0, 1, 2) else "UNKNOWN",
                "dte_at_entry": p.entry_dte,
                "holding_days": (datetime.strptime(p.exit_date, "%Y-%m-%d")
                                 - datetime.strptime(p.entry_date, "%Y-%m-%d")).days
                                 if p.exit_date else 0,
                "short_vega_ratio_exit": round(p.short_vega_ratio_exit, 4) if np.isfinite(p.short_vega_ratio_exit) else np.nan,
                "z_S_exit": round(p.z_S_exit, 4) if np.isfinite(p.z_S_exit) else np.nan,
            })

        trades = pd.DataFrame(rows)
        cum = daily_pnl.cumsum()
        total_pnl = trades["pnl"].sum() if not trades.empty else 0.0
        wins = trades[trades["pnl"] > 0] if not trades.empty else trades
        losses = trades[trades["pnl"] <= 0] if not trades.empty else trades

        max_dd = 0.0
        if not daily_pnl.empty:
            peak = cum.cummax()
            dd = cum - peak
            max_dd = float(dd.min())

        sharpe = 0.0
        if not trades.empty:
            premium_days = sum(t["entry_debit"] * t["holding_days"]
                               for _, t in trades.iterrows()
                               if t["holding_days"] > 0)
            active_days = (daily_pnl != 0).sum()
            avg_par = premium_days / max(active_days, 1)
            if avg_par > 0:
                rets = daily_pnl / avg_par
                rets = rets[rets != 0]
                if len(rets) > 1 and rets.std() > 0:
                    sharpe = float(rets.mean() / rets.std() * np.sqrt(252))

        pf = (
            float(abs(wins["pnl"].sum() / losses["pnl"].sum()))
            if (not losses.empty and losses["pnl"].sum() != 0)
            else float("inf") if not wins.empty else 0.0
        )

        return {
            "trades": trades,
            "daily_pnl": daily_pnl,
            "cum_pnl": cum,
            "total_trades": len(trades),
            "winning_trades": len(wins),
            "losing_trades": len(losses),
            "win_rate_pct": (len(wins) / max(len(trades), 1)) * 100.0,
            "avg_win": float(wins["pnl"].mean()) if not wins.empty else 0.0,
            "avg_loss": float(losses["pnl"].mean()) if not losses.empty else 0.0,
            "profit_factor": pf,
            "total_pnl": float(total_pnl),
            "max_drawdown": max_dd,
            "sharpe_ratio": sharpe,
            "avg_holding_days": float(trades["holding_days"].mean()) if not trades.empty else 0.0,
        }
