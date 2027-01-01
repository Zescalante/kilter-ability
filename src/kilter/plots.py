"""Figures for the notebooks and the write-up."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.dates import DateFormatter, MonthLocator
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from kilter.clean import CUTOVER
from kilter.features import OFF_KILTER
from kilter.grades import FONT, FONT_TO_V

INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e4e4e4", "#257de0"
ORANGE = "#f47230"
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
    "xtick.major.pad": 8,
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
            "V6 to V11 climbs since August 2022, adjusted for grade, time period, repeats, "
            "ascents and the other two factors. Bars are 95% intervals.",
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
            "V6 to V11 climbs. Adjusted for grade, ascents, angle, rest, session "
            "position and repeats. Bars are 95% intervals.",
        )
        fig.tight_layout(rect=(0, 0, 1, 0.86))
    plt.close(fig)  # so a notebook shows it once, where it is asked for
    return fig


OUTCOME_STYLE = {"sent": (BLUE, "Send that day"), "flashed": (ORANGE, "Flash")}


def plot_elo_ratings(weekly: dict[str, pd.Series], holdout_start: pd.Timestamp) -> Figure:
    """Weekly ratings, keyed by outcome, with a smoothed line over the noise."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(10, 4.8))
        for outcome, ratings in weekly.items():
            color, label = OUTCOME_STYLE[outcome]
            ax.scatter(ratings.index, ratings, s=12, color=color, alpha=0.3, linewidth=0)
            by_week = ratings.asfreq("7D")
            smooth = by_week.rolling(13, center=True, min_periods=4).mean()
            ax.plot(smooth.index, smooth, color=color, lw=2, label=label)
        ax.axvline(pd.Timestamp("2026-03-14"), color=MUTED, lw=1)
        low = int(min(r.min() for r in weekly.values()))
        high = int(max(r.max() for r in weekly.values())) + 1
        ax.set_ylim(low, high)
        ax.set_yticks(range(low, high + 1))
        ax.set_yticklabels([f"{FONT[i]} / V{FONT_TO_V[FONT[i]]}" for i in range(low, high + 1)])
        ax.xaxis.set_major_locator(MonthLocator([1, 7]))
        ax.xaxis.set_major_formatter(DateFormatter("%b %Y"))
        ax.text(pd.Timestamp("2026-03-24"), low + 0.12, "New app", color=MUTED)
        ax.legend(frameon=False, loc="upper center", ncol=2)
        _headline(
            fig,
            "My flash rating rose to late 2025, then slipped in 2026",
            "Elo rating: the grade I have a 50% chance on. Dots are weeks, lines are 13-week "
            "averages.",
        )
        fig.tight_layout(rect=(0, 0, 1, 0.87))
    plt.close(fig)  # so a notebook shows it once, where it is asked for
    return fig


def plot_calibration(
    tables: dict[str, dict[str, pd.DataFrame]],
    headline: str = "Without updates, Elo was too pessimistic about the holdout",
) -> Figure:
    """One panel per outcome; each holds calibration tables keyed by model name."""
    colors = [BLUE, ORANGE, "#00b894"]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(tables), figsize=(10, 5), sharey=True, squeeze=False)
        for ax, (outcome, models) in zip(axes[0], tables.items()):
            ax.plot([0, 1], [0, 1], color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
            for color, (name, table) in zip(colors, models.items()):
                ax.plot(
                    table["predicted"], table["actual"], color=color, lw=2, marker="o", ms=8,
                    mec="white", mew=1.5, label=name,
                )  # fmt: skip
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.xaxis.set_major_formatter(PercentFormatter(1))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_title(OUTCOME_STYLE[outcome][1], loc="left", fontsize=11)
            ax.set_xlabel("Predicted chance")
        axes[0][0].set_ylabel("How often it happened")
        axes[0][0].legend(frameon=False, loc="upper left")
        _headline(
            fig,
            headline,
            "September 16 to December 15, 2026, in fifths by predicted chance. The dashed line is perfect.",
        )
        fig.tight_layout(rect=(0, 0, 1, 0.87), w_pad=3)
    plt.close(fig)  # so a notebook shows it once, where it is asked for
    return fig


def plot_ascents(by_period: pd.DataFrame, rates: pd.DataFrame) -> Figure:
    rows = rates[(rates["factor"] == "ascents") & (rates["level"] != "unknown")]
    with plt.rc_context(STYLE):
        fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6))
        labels = [p.replace(" ", "\n") for p in by_period["period"]]
        _points(left, labels, by_period["median"], by_period["low"], by_period["high"], line=True)
        left.set_yscale("log")
        left.set_yticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1,000", "10,000"])
        left.minorticks_off()
        left.tick_params(axis="x", labelsize=8)
        left.set_title("Ascents of the climbs I tried for the first time", loc="left", fontsize=11)
        left.set_ylabel("Median, with the middle half")
        _points(right, rows["level"], rows["adjusted"], rows["low"], rows["high"])
        right.set_ylim(0.2, 0.8)
        right.yaxis.set_major_formatter(PercentFormatter(1))
        right.set_title("My send rate at the same grade", loc="left", fontsize=11)
        right.set_xlabel("Ascents by anyone")
        _headline(
            fig,
            "I moved to climbs with fewer ascents, and I send the least-climbed ones less often",
            "Ascent counts are from January 2026. Send rates are for V6 to V11 climbs, adjusted for "
            "the other factors, with 95% intervals.",
        )
        fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=3)
    plt.close(fig)  # so a notebook shows it once, where it is asked for
    return fig


def _band(ax: Axes, weeks: pd.DatetimeIndex, draws: np.ndarray, color: str, label: str) -> None:
    """Median line with a 95% band, from draws of shape (weeks, draws)."""
    low, middle, high = np.percentile(draws, [2.5, 50, 97.5], axis=1)
    ax.fill_between(weeks, low, high, color=color, alpha=0.18, lw=0)
    ax.plot(weeks, middle, color=color, lw=2, label=label)


def plot_ability(weeks: pd.DatetimeIndex, draws: np.ndarray, headline: str) -> Figure:
    """Weekly ability in grades, with the off-Kilter period and the app switch marked."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(10, 4.8))
        _band(ax, weeks, draws, BLUE, "Ability")
        ax.axvspan(*OFF_KILTER, color=GRID, alpha=0.6, lw=0, zorder=0)
        low, high = np.floor(draws.min(axis=0).mean()), np.ceil(draws.max(axis=0).mean())
        ticks = np.arange(int(low) - 1, int(high) + 2)
        ax.set_yticks(ticks, [f"{FONT[t]} / V{FONT_TO_V[FONT[t]]}" for t in ticks])
        ax.set_ylim(ticks[0], ticks[-1])
        ax.xaxis.set_major_locator(MonthLocator((1, 7)))
        ax.xaxis.set_major_formatter(DateFormatter("%b %Y"))
        ax.axvline(CUTOVER, color=MUTED, lw=1)
        ax.text(CUTOVER, ticks[0] + 0.1, " New app", color=MUTED)
        middle = OFF_KILTER[0] + (OFF_KILTER[1] - OFF_KILTER[0]) / 2
        ax.text(middle, ticks[0] + 0.1, "Mostly off Kilter", color=MUTED, ha="center")
        _headline(
            fig,
            headline,
            "The grade I have a 50% chance of sending on each try, with a 95% band. For a new climb "
            "at 40° with 101 to 1,000 ascents.",
        )
        fig.tight_layout(rect=(0, 0, 1, 0.87))
    plt.close(fig)
    return fig


def plot_recovery(examples: dict[str, tuple]) -> Figure:
    """Simulated climbers: the true ability, and what the model says with and without ascents.

    `examples` maps a title to (true ability, draws with ascents, draws without).
    """
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(examples), figsize=(12, 4.2), sharey=True, squeeze=False)
        for ax, (title, (true, full, naive)) in zip(axes[0], examples.items(), strict=True):
            _band(ax, true.index, full, BLUE, "Model")
            middle = np.median(naive, axis=1)
            ax.plot(true.index, middle, color=ORANGE, lw=2, label="Ignoring ascents")
            ax.plot(true.index, true, color=INK, lw=1.5, ls=(0, (4, 2)), label="True ability")
            ax.set_title(title, loc="left", fontsize=11)
            ax.set_xticks([])
        axes[0, 0].set_ylabel("Ability (logit scale)")
        axes[0, 0].legend(frameon=False, loc="upper left")
        _headline(
            fig,
            "The model finds the true ability of simulated climbers",
            "Each climber moves to climbs with fewer ascents over time, as I did. "
            "The band is the model's 95% interval.",
        )
        fig.tight_layout(rect=(0, 0, 1, 0.86))
    plt.close(fig)
    return fig


def plot_effects(tables: dict[str, pd.DataFrame], headline: str) -> Figure:
    """Effect of each factor in percentage points. Keys are panel titles."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(tables), figsize=(12, 4.6), sharey=True, squeeze=False)
        for ax, (title, table) in zip(axes[0], tables.items(), strict=True):
            labels = table.index.astype(str).tolist()
            _points(ax, labels, table["points"], table["low"], table["high"])
            ax.axhline(0, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
            ax.set_title(title, loc="left", fontsize=11)
        axes[0, 0].set_ylabel("Change in chance per try (points)")
        _headline(
            fig,
            headline,
            "Change on a try I would otherwise have a 50% chance on, with 95% intervals. "
            "The level at zero is the comparison.",
        )
        fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=2)
    plt.close(fig)
    return fig


def plot_gaps(panels: dict[str, dict[str, pd.DataFrame]], headline: str, subtitle: str) -> Figure:
    """Log loss gaps with intervals. Panels hold one table per group of climbs."""
    colors = [BLUE, ORANGE]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(panels), figsize=(12, 4.2), sharex=True, squeeze=False)
        for ax, (title, groups) in zip(axes[0], panels.items(), strict=True):
            for i, (color, (label, table)) in enumerate(zip(colors, groups.items())):
                y = np.arange(len(table)) + (i - (len(groups) - 1) / 2) * 0.28
                ax.hlines(y, table["low"], table["high"], color=color, lw=2, alpha=0.45)
                ax.scatter(
                    table["difference"], y, s=60, color=color, ec="white", lw=1.5, zorder=3,
                    label=label,
                )  # fmt: skip
                ax.set_yticks(np.arange(len(table)), table.index)
            ax.set_ylim(len(table) - 0.5, -0.5)
            ax.axvline(0, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
            ax.grid(True, axis="x")
            ax.grid(False, axis="y")
            ax.set_title(title, loc="left", fontsize=11)
            ax.set_xlabel("Log loss gap (left of the line predicts better)")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(
            handles, labels, frameon=False, loc="upper right", ncols=2, bbox_to_anchor=(1, 0.93)
        )
        _headline(fig, headline, subtitle)
        fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=3)
    plt.close(fig)
    return fig


def plot_replicated(table: pd.DataFrame, headline: str) -> Figure:
    """Sends and flash rate at each grade: the log against logs simulated from the model."""
    titles = {"sent": "Sends at each grade", "flashed": "Flash rate on first encounters"}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        for ax, (outcome, title) in zip(axes, titles.items(), strict=True):
            rows = table[table["outcome"] == outcome]
            x = np.arange(len(rows))
            ax.vlines(x, rows["low"], rows["high"], color=BLUE, lw=8, alpha=0.3, label="Model")
            ax.scatter(x, rows["actual"], s=45, color=INK, zorder=3, label="My log")
            labels = [f"{FONT[g]}\nV{FONT_TO_V[FONT[g]]}" for g in rows["grade"]]
            ax.set_xticks(x, labels, fontsize=8)
            ax.set_ylim(0)
            ax.set_title(title, loc="left", fontsize=11)
        axes[1].yaxis.set_major_formatter(PercentFormatter(1))
        axes[1].legend(frameon=False, loc="upper right")
        _headline(fig, headline, "Bars hold 95% of simulated logs. Dots are what I logged.")
        fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=3)
    plt.close(fig)
    return fig
