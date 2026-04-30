"""
compression_lab/outputs.py
==========================
Generate the three diagnostic deliverables:

    Output A  heatmap_kappa_zS_vs_VVIX.png
              average compression ratio κ binned by (short-strike z_S, VVIX
              percentile). One panel per candidate structure.

    Output B  per_trade_audit.csv
              long-format per-trade rows sorted P&L worst→best.

    Output C  structure_comparison.csv
              per-structure aggregates: avg κ, avg short-vega ratio, win
              rate, avg / max P&L during hold.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt


OUT_DIR = Path("outputs/compression_lab")


# ---------------------------------------------------------------------------
# Output A — heatmap
# ---------------------------------------------------------------------------

def _heatmap_one(ax, sub: pd.DataFrame, title: str):
    """Plot κ heatmap for a single structure on an Axes."""
    z_edges = np.arange(0.0, 3.001, 0.25)
    v_edges = np.arange(75, 140.0001, 5)  # VVIX absolute level, 5pt bins (75–140)

    sub = sub.copy()
    sub["z_bin"] = pd.cut(sub["short_z"].clip(0, 3), bins=z_edges, include_lowest=True)
    sub["v_bin"] = pd.cut(sub["VVIX"].clip(75, 140), bins=v_edges, include_lowest=True)

    grid = sub.groupby(["v_bin", "z_bin"], observed=False)["kappa"].mean().unstack("z_bin")
    counts = sub.groupby(["v_bin", "z_bin"], observed=False)["kappa"].count().unstack("z_bin")

    arr = grid.values.astype(float)
    # κ values >= 1.5 are clipped to fully green; κ ≤ 0.5 reads as deep red.
    arr_clipped = np.clip(arr, 0.0, 1.5)
    im = ax.imshow(
        arr_clipped,
        aspect="auto",
        origin="lower",
        cmap="RdYlGn",
        vmin=0.5,
        vmax=1.5,
        extent=(z_edges[0], z_edges[-1], v_edges[0], v_edges[-1]),
        interpolation="nearest",
    )
    # annotate κ value + sample count per cell
    cell_w = z_edges[1] - z_edges[0]
    cell_h = v_edges[1] - v_edges[0]
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            n = counts.values[i, j]
            v = arr[i, j]
            if n and not np.isnan(v):
                ax.text(
                    z_edges[j] + cell_w / 2,
                    v_edges[i] + cell_h / 2,
                    f"{v:.2f}\nn={int(n)}",
                    ha="center", va="center",
                    fontsize=6,
                    color="black",
                )
    ax.set_xlabel("short-strike z_S")
    ax.set_ylabel("VVIX")
    ax.set_xlim(z_edges[0], z_edges[-1])
    ax.set_ylim(v_edges[0], v_edges[-1])
    ax.set_title(title, fontsize=10)
    return im


def make_heatmap(daily: pd.DataFrame, out_path: Path = OUT_DIR / "heatmap_kappa_zS_vs_VVIX.png"):
    """Build the four-panel heatmap and save."""
    structures = ["narrow_1x1", "wider_1x1", "far_wing_1x1", "vfar_wing_1x1", "asym_1x05"]
    valid = daily.dropna(subset=["short_z", "kappa", "VVIX_Pctl_1yr"]).copy()
    valid = valid[valid["intrinsic"] > 0]

    fig, axes = plt.subplots(2, 3, figsize=(22, 14))
    axes = axes.flatten()
    last_im = None
    for ax, name in zip(axes, structures):
        sub = valid[valid["structure"] == name]
        if sub.empty:
            ax.set_visible(False)
            continue
        last_im = _heatmap_one(ax, sub, title=name)
    # hide spare panel
    if len(axes) > len(structures):
        for ax in axes[len(structures):]:
            ax.set_visible(False)

    if last_im is not None:
        cbar = fig.colorbar(last_im, ax=axes.tolist(), shrink=0.7, location="right",
                            label="avg κ = mark / intrinsic")
        cbar.ax.tick_params(labelsize=8)

    fig.suptitle(
        "Compression κ heatmap — short-strike stress distance z_S vs VVIX 1y pctl\n"
        "Green = value preserved · Red = compressed (toxic zone)",
        fontsize=11,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Output B — per-trade audit
# ---------------------------------------------------------------------------

AUDIT_COLUMNS = [
    "entry_date", "exit_date", "is_actual_trade", "structure",
    "K_L", "K_S", "q",
    "F0", "F_star", "F_star_z_S",
    "entry_debit", "entry_long_iv", "entry_short_iv",
    "entry_long_vega", "entry_short_vega", "entry_short_vega_ratio",
    "entry_z_S",
    "exit_value", "exit_intrinsic",
    "kappa_at_exit", "kappa_min",
    "max_short_vega_ratio", "min_z_S",
    "max_pnl_pct",
    "pnl", "pnl_pct",
    "exit_reason", "holding_days",
]


def make_audit(summaries: pd.DataFrame, out_path: Path = OUT_DIR / "per_trade_audit.csv"):
    df = summaries[AUDIT_COLUMNS].copy().sort_values(["pnl", "structure"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, float_format="%.4f")
    return out_path, df


# ---------------------------------------------------------------------------
# Output C — structure comparison summary
# ---------------------------------------------------------------------------

def make_structure_summary(
    summaries: pd.DataFrame,
    daily: pd.DataFrame,
    out_path: Path = OUT_DIR / "structure_comparison.csv",
) -> Tuple[Path, pd.DataFrame]:
    """Aggregate metrics per structure across all trades."""
    rows = []
    for name, group in summaries.groupby("structure"):
        d_sub = daily[daily["structure"] == name]
        d_valid = d_sub[d_sub["intrinsic"] > 0]
        rows.append({
            "structure": name,
            "n_trades": len(group),
            "win_rate_pct": (group["pnl"] > 0).mean() * 100,
            "avg_pnl": group["pnl"].mean(),
            "median_pnl": group["pnl"].median(),
            "avg_pnl_pct": group["pnl_pct"].mean() * 100,
            "avg_max_pnl_pct_in_hold": group["max_pnl_pct"].mean() * 100,
            "avg_kappa_at_exit": group["kappa_at_exit"].mean(),
            "avg_kappa_min_in_hold": group["kappa_min"].mean(),
            "avg_kappa_when_intrinsic_pos": d_valid["kappa"].mean() if not d_valid.empty else np.nan,
            "avg_short_vega_ratio_in_hold": d_sub["short_vega_ratio"].mean(),
            "avg_max_short_vega_ratio": group["max_short_vega_ratio"].mean(),
            "avg_min_short_z_in_hold": group["min_z_S"].mean(),
            "avg_entry_debit": group["entry_debit"].mean(),
            "avg_holding_days": group["holding_days"].mean(),
        })
    df = pd.DataFrame(rows).sort_values("avg_pnl_pct", ascending=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, float_format="%.4f")
    return out_path, df


# ---------------------------------------------------------------------------
# Top-level
# ---------------------------------------------------------------------------

def write_all(summaries: pd.DataFrame, daily: pd.DataFrame):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summaries.to_csv(OUT_DIR / "summaries_full.csv", index=False, float_format="%.6f")
    daily.to_csv(OUT_DIR / "daily_marks.csv", index=False, float_format="%.6f")
    a = make_heatmap(daily)
    b, audit_df = make_audit(summaries)
    c, struct_df = make_structure_summary(summaries, daily)
    return {"heatmap": a, "audit": b, "audit_df": audit_df, "summary": c, "summary_df": struct_df}
