"""Shared figure style for error-rate curves.

One look for every figure in the report: thin lines, light grid, a fixed series
colour order (colour follows the entity, e.g. 16QAM is always the same colour),
and direct labels at the curve ends in addition to the legend.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# No matplotlib.use() here: the CLI selects the headless "Agg" backend itself, and
# leaving the backend alone keeps inline figures working in Jupyter.

# Fixed categorical order; index by series identity, never by rank.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def series_color(index: int) -> str:
    if index >= len(SERIES_COLORS):
        raise ValueError("more than 8 series: split into several figures instead of inventing colours")
    return SERIES_COLORS[index]


def new_axes(xlabel: str, ylabel: str, title: str | None = None, logy: bool = True):
    fig, ax = plt.subplots(figsize=(7.0, 4.8), dpi=150)
    if logy:
        ax.set_yscale("log")
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.grid(True, which="minor", color=GRID, linewidth=0.4, alpha=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, which="both")
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    if title:
        ax.set_title(title, color=INK, loc="left", fontsize=11)
    return fig, ax


def style_legend(ax, extra_handles: list | None = None, loc: str = "lower left"):
    handles, labels = ax.get_legend_handles_labels()
    if extra_handles:
        handles += extra_handles
        labels += [h.get_label() for h in extra_handles]
    leg = ax.legend(handles, labels, loc=loc, frameon=False, fontsize=8, labelcolor=INK_2)
    return leg


def sim_vs_theory_key() -> list:
    """Legend entries that explain the two line styles, drawn in neutral ink."""
    return [
        Line2D([], [], color=INK_2, linewidth=1.5, label="theory"),
        Line2D([], [], color=INK_2, linestyle="none", marker="o", markersize=5,
               markerfacecolor="white", label="simulation"),
    ]


def save(fig, path: str | Path | None):
    """Save and close the figure; with ``path=None`` just return it (for notebooks)."""
    fig.tight_layout()
    if path is None:
        return fig
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
