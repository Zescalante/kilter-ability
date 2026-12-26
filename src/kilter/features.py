"""Sessions, rest days, session position, repeats and off-Kilter periods."""

import pandas as pd

from kilter.grades import font_to_num

# Failed attempts are only logged from this date, so the main model starts here.
MODEL_START = pd.Timestamp("2022-08-18")

# Climbing regularly, but not on the Kilter Board.
OFF_KILTER = (pd.Timestamp("2024-07-01"), pd.Timestamp("2024-12-31"))


def add_features(days: pd.DataFrame) -> pd.DataFrame:
    """Add model and chart columns to the one-row-per-climb-day table.

    A session is one calendar day. Rest and session position only see logged Kilter climbs.
    """
    days = days.sort_values(["logged_at", "key"], ignore_index=True)

    sessions = days["date"].drop_duplicates()
    gaps = pd.Series(sessions.diff().dt.days.to_numpy(), index=sessions.to_numpy())
    days["days_since_session"] = days["date"].map(gaps).astype("Int64")
    days["session_position"] = days.groupby("date").cumcount() + 1

    climb = days.groupby(["key", "angle"])
    days["days_tried_before"] = climb.cumcount()
    days["sent_before"] = (climb["sent"].cumsum() - days["sent"]) > 0

    days["community_num"] = font_to_num(days["community_grade"])
    days["own_num"] = font_to_num(days["own_grade"])
    days["chart_grade"] = days["own_grade"].fillna(days["community_grade"])

    days["week"] = days["date"].dt.to_period("W").dt.start_time
    days["off_kilter"] = days["date"].between(*OFF_KILTER)
    # Aurora's times of day are off by an unknown number of hours. Dates and order still hold.
    days["clock_reliable"] = days["source"] == "boardlib"
    days["in_model"] = (days["date"] >= MODEL_START) & ~days["maybe_friend"]
    return days
