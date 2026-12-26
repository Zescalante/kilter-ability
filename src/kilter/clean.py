"""Combine the two exports, unify tries, fix Aurora's clock, and flag friends' sends."""

import re
import unicodedata

import pandas as pd

from kilter.grades import num_to_font

# Aurora is used before this date, BoardLib from it onward.
CUTOVER = pd.Timestamp("2026-03-14")

# Aurora's times are behind local time by this much. See the data rules in the plan.
AURORA_CLOCK_ERROR = pd.Timedelta("8h")

# Comments like "Sam's first kilter" or "Sam's 2nd problem".
FRIEND_COMMENT = r"^[A-Z]\w+['’]s (?:first|\d+(?:st|nd|rd|th))\b"


def climb_key(name: str) -> str:
    """Spell a climb name the same way in both exports.

    The Aurora export replaced emoji with "?" and uses different quote marks, so letters
    and digits are all that can be compared. Names with neither are kept as they are.
    """
    text = unicodedata.normalize("NFKD", name).casefold()
    letters = re.sub(r"[^\w\s]|_", "", text)
    return " ".join(letters.split()) or text.strip()


def add_community_grade(
    aurora: pd.DataFrame, boardlib: pd.DataFrame, rename_within: str = "60s"
) -> pd.DataFrame:
    """Look up each Aurora row's community grade in the BoardLib log.

    Match on climb and angle, taking the entry nearest in time. A climb still unmatched may
    have been renamed: accept a BoardLib climb that Aurora has never heard of, at the same
    angle and logged at nearly the same moment, and use its new name.
    """
    aurora = aurora.sort_values("logged_at", ignore_index=True)
    lookup = boardlib[["logged_at", "key", "angle", "community_grade"]].sort_values("logged_at")
    aurora_climbs = pd.MultiIndex.from_frame(aurora[["key", "angle"]])
    lookup_climbs = pd.MultiIndex.from_frame(lookup[["key", "angle"]])
    unmatched = ~aurora_climbs.isin(lookup_climbs)

    renamed = pd.merge_asof(
        aurora.loc[unmatched, ["logged_at", "key", "angle"]].reset_index(),
        lookup.loc[~lookup_climbs.isin(aurora_climbs), ["logged_at", "key", "angle"]],
        on="logged_at",
        by="angle",
        direction="nearest",
        tolerance=pd.Timedelta(rename_within),
        suffixes=("", "_new"),
    ).dropna(subset="key_new")
    new_names = renamed.drop_duplicates(["key", "angle"]).set_index(["key", "angle"])["key_new"]
    aurora["key"] = [
        new_names.get(climb, climb[0]) for climb in zip(aurora["key"], aurora["angle"])
    ]

    return pd.merge_asof(aurora, lookup, on="logged_at", by=["key", "angle"], direction="nearest")


def combine_logs(aurora: pd.DataFrame, boardlib: pd.DataFrame) -> pd.DataFrame:
    """One log across both apps, with a community grade on every row that has one."""
    aurora = aurora.assign(key=aurora["climb"].map(climb_key), source="aurora")
    boardlib = boardlib.assign(key=boardlib["climb"].map(climb_key), source="boardlib")
    old = add_community_grade(aurora[aurora["logged_at"] < CUTOVER], boardlib)
    # BoardLib copied Aurora's wrong clock, so this has to come after matching by time.
    old["logged_at"] += AURORA_CLOCK_ERROR
    new = boardlib[boardlib["logged_at"] >= CUTOVER]
    log = pd.concat([old, new], ignore_index=True)
    comment = log["comment"].astype("string").fillna("")
    log["maybe_friend"] = comment.str.contains(FRIEND_COMMENT).astype(bool)
    return log.drop(columns="comment").sort_values("logged_at", ignore_index=True)


def add_climb_stats(log: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    """Add each climb's ascent count and unrounded grade, and fill in missing grades.

    Climbs are matched by name and angle. When several share a name, the one with the most
    ascents is the likeliest. Climbs set after January 2026 have no match.
    """
    stats = stats.assign(key=stats["climb"].map(climb_key))
    best = stats.sort_values("ascents").drop_duplicates(["key", "angle"], keep="last")
    log = log.merge(best[["key", "angle", "ascents", "average_num"]], how="left")
    log["ascents"] = log["ascents"].astype("Int64")
    log["grade_filled"] = log["community_grade"].isna() & log["average_num"].notna()
    log["community_grade"] = log["community_grade"].fillna(num_to_font(log["average_num"]))
    return log


def to_climb_days(log: pd.DataFrame) -> pd.DataFrame:
    """Reduce the log to one row per climb, angle and day.

    Tries run up to the first send of the day, including failed tries logged before it.
    Anything logged after that send is ignored. Without a send, all the day's tries count.
    """
    keys = ["date", "key", "angle"]
    log = log.assign(date=log["logged_at"].dt.normalize()).sort_values("logged_at")
    sends_before = log.groupby(keys)["sent"].cumsum() - log["sent"]
    log = log[sends_before == 0]
    days = log.groupby(keys, as_index=False).agg(
        logged_at=("logged_at", "first"),
        climb=("climb", "last"),
        source=("source", "last"),
        sent=("sent", "any"),
        tries=("tries", lambda t: t.sum(skipna=False)),
        own_grade=("own_grade", "last"),
        community_grade=("community_grade", "last"),
        maybe_friend=("maybe_friend", "any"),
        **{c: (c, "last") for c in ("ascents", "average_num", "grade_filled") if c in log},
    )
    return days.sort_values(["logged_at", "key"], ignore_index=True)
