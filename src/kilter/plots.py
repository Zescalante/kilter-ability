"""Figures for the notebooks and the write-up."""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e4e4e4", "#257de0"
STYLE = {
    "font.family": "sans-serif",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": GRID,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "figure.dpi": 150,
}


def _points(ax, labels, value, low, high, line=False) -> None:
    x = range(len(labels))
    ax.vlines(x, low, high, color=BLUE, lw=2, alpha=0.45)
    if line:
        ax.plot(x, value, color=BLUE, lw=2)
    ax.scatter(x, value, s=60, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
    ax.set_xticks(list(x), labels)
    ax.set_xlim(-0.6, len(labels) - 0.4)


def _headline(fig: Figure, title: str, subtitle: str) -> None:
    fig.text(0.01, 0.985, title, fontsize=14, fontweight="bold", va="top")
    fig.text(0.01, 0.905, subtitle, color=MUTED, va="top")


def plot_grade_differences(diffs: pd.DataFrame) -> Figure:
    with plt.rc_context(STYLE):
        fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.4))
        years = diffs["year"].astype(str).tolist()
        _points(left, years, diffs["mean_diff"], diffs["low"], diffs["high"])
        left.axhline(0, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
        left.set_title("My grade minus the community's", loc="left", fontsize=11)
        left.set_ylabel("Font grades (above 0 = I graded harder)")
        _points(right, years, diffs["same"], diffs["same"], diffs["same"], line=True)
        right.set_ylim(0, 1)
        right.yaxis.set_major_formatter(PercentFormatter(1))
        right.set_title("Sends where we gave the same grade", loc="left", fontsize=11)
        _headline(
            fig,
            "I graded harder than the community in 2020, and closely match it now",
            "Sends I graded, by year. Bars are 95% intervals.",
        )
        fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=3)
    plt.close(fig)  # so a notebook shows it once, where it is asked for
    return fig


def plot_send_factors(rates: pd.DataFrame) -> Figure:
    panels = [
        ("angle", "Wall angle", "Degrees"),
        ("rest", "Days since last session", "Days"),
        ("position", "Position in the session", "Climb number that day"),
    ]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True)
        overall = None
        for ax, (factor, title, label) in zip(axes, panels):
            rows = rates[rates["factor"] == factor]
            overall = (rows["raw"] * rows["climbs"]).sum() / rows["climbs"].sum()
            _points(ax, rows["level"], rows["adjusted"], rows["low"], rows["high"])
            ax.axhline(overall, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
            ax.set_title(title, loc="left", fontsize=11)
            ax.set_xlabel(label)
        axes[0].set_ylim(0.2, 0.8)
        axes[0].yaxis.set_major_formatter(PercentFormatter(1))
        axes[0].set_ylabel("Adjusted send rate")
        axes[2].text(6.4, overall + 0.008, f"Average {overall:.0%}", ha="right", color=MUTED)
        _headline(
            fig,
            "I send less as a session goes on, and rest days make no clear difference",
            "V6 to V11 climbs since August 2022, adjusted for grade, time period, repeats and "
            "the other two factors. Bars are 95% intervals.",
        )
        fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=2)
    plt.close(fig)  # so a notebook shows it once, where it is asked for
    return fig


def plot_send_rate_over_time(rates: pd.DataFrame) -> Figure:
    rows = rates[rates["factor"] == "period"]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(10, 4.4))
        labels = [level.replace(" ", "\n") for level in rows["level"]]
        x = range(len(rows))
        _points(ax, labels, rows["adjusted"], rows["low"], rows["high"], line=True)
        ax.plot(x, rows["raw"], color=MUTED, lw=1.5, marker="o", ms=5, mec="white", zorder=2)
        ax.set_ylim(0.2, 0.85)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylabel("Send rate")
        if "2026 Apr-Jun" in list(rows["level"]):
            switch = list(rows["level"]).index("2026 Apr-Jun") - 0.5
            ax.axvline(switch, color=MUTED, lw=1)
            ax.text(switch + 0.08, 0.215, "New app", color=MUTED)
        ax.plot([], [], color=BLUE, lw=2, marker="o", ms=7, label="Adjusted for what I climbed")
        ax.plot([], [], color=MUTED, lw=1.5, marker="o", ms=5, label="Raw")
        ax.legend(frameon=False, loc="upper center", ncol=2)
        _headline(
            fig,
            "My send rate at the same grades rose to 2025, then dropped with the new app",
            "V6 to V11 climbs. Adjusted for grade, angle, rest, session position "
            "and repeats. Bars are 95% intervals.",
        )
        fig.tight_layout(rect=(0, 0, 1, 0.86))
    plt.close(fig)  # so a notebook shows it once, where it is asked for
    return fig
