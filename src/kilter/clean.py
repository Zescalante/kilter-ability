"""Combine the two exports, unify tries, fix Aurora's clock, and flag friends' sends."""

import re
import unicodedata

import pandas as pd

# Aurora is used before this date, BoardLib from it onward.
CUTOVER = pd.Timestamp("2026-03-14")

# A climbing day runs until this hour, so a session that passes midnight stays whole.
DAY_ENDS_AT = pd.Timedelta("4h")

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


def fix_aurora_clock(logged_at: pd.Series, created_at: pd.Series) -> pd.Series:
    """Correct Aurora's times, which had the UTC offset subtracted twice too often.

    The export's created_at is ahead of logged_at by exactly one offset: 4 hours in US
    Eastern summer time, 5 in winter. Local time is two offsets ahead of logged_at. Entries
    added long after the climb don't show the offset, so they use the US Eastern one.
    """
    gap = (created_at - logged_at) / pd.Timedelta("1h")
    shown = gap.round().where((gap - gap.round()).abs() < 0.25)
    noon = logged_at.dt.normalize() + pd.Timedelta("12h")
    eastern = noon - noon.dt.tz_localize("UTC").dt.tz_convert("America/New_York").dt.tz_localize(
        None
    )
    offset = shown.where(shown.isin([4, 5]), eastern / pd.Timedelta("1h"))
    return logged_at + pd.to_timedelta(2 * offset, unit="h")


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
    old["logged_at"] = fix_aurora_clock(old["logged_at"], old["created_at"])
    new = boardlib[boardlib["logged_at"] >= CUTOVER]
    log = pd.concat([old, new], ignore_index=True)
    comment = log["comment"].astype("string").fillna("")
    log["maybe_friend"] = comment.str.contains(FRIEND_COMMENT).astype(bool)
    return log.drop(columns=["comment", "created_at"]).sort_values("logged_at", ignore_index=True)


def to_climb_days(log: pd.DataFrame) -> pd.DataFrame:
    """Reduce the log to one row per climb, angle and climbing day.

    Tries run up to the first send of the day, including failed tries logged before it.
    Anything logged after that send is ignored. Without a send, all the day's tries count.
    """
    keys = ["date", "key", "angle"]
    log = log.assign(date=(log["logged_at"] - DAY_ENDS_AT).dt.normalize()).sort_values("logged_at")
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
    )
    return days.sort_values(["logged_at", "key"], ignore_index=True)
