"""Load the Aurora JSON export and the BoardLib CSV export.

Both loaders return one row per log entry with the same columns: logged_at, climb,
angle, sent, tries, own_grade, comment. BoardLib rows also have community_grade. Aurora
rows also have created_at, which clean.fix_aurora_clock needs.
"""

import json
from pathlib import Path

import pandas as pd

from kilter.grades import parse_font

LOG_COLUMNS = ["logged_at", "climb", "angle", "sent", "tries", "own_grade", "comment"]


def parse_tries(text: pd.Series, count: pd.Series) -> pd.Series:
    """Combine the two ways Aurora stored tries.

    Early sends store text ("Flash", "3 tries") and a meaningless count of 1. Later sends
    have no text and store tries in the count. Other text becomes missing.
    """
    text = text.astype("string")
    from_text = text.str.extract(r"^(\d+) tr(?:y|ies)$")[0].astype("Int64")
    from_text = from_text.mask(text == "Flash", 1)
    return from_text.where(text.notna(), count.astype("Int64"))


def load_aurora(path: Path) -> pd.DataFrame:
    data = json.loads(Path(path).read_text())
    sends = pd.DataFrame(data["ascents"])
    fails = pd.DataFrame(data["attempts"])
    sends = sends.assign(
        sent=True,
        tries=parse_tries(sends["attempts"], sends["count"]),
        own_grade=parse_font(sends["grade"]),
    )
    fails = fails.assign(
        sent=False,
        tries=fails["count"].astype("Int64"),
        own_grade=pd.Series(pd.NA, index=fails.index, dtype="string"),
    )
    log = pd.concat([sends, fails], ignore_index=True)
    log["logged_at"] = pd.to_datetime(log["climbed_at"])
    log["created_at"] = pd.to_datetime(log["created_at"], format="ISO8601")
    return log[LOG_COLUMNS + ["created_at"]].sort_values("logged_at", ignore_index=True)


def load_boardlib(path: Path) -> pd.DataFrame:
    log = pd.read_csv(path).rename(columns={"climb_name": "climb", "is_ascent": "sent"})
    log["logged_at"] = pd.to_datetime(log["date"])
    log["tries"] = log["tries"].astype("Int64")
    log["own_grade"] = parse_font(log["logged_grade"]).where(log["sent"])
    log["community_grade"] = parse_font(log["displayed_grade"])
    return log[LOG_COLUMNS + ["community_grade"]].sort_values("logged_at", ignore_index=True)
