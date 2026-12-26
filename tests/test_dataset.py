"""Cleaning rules, checked on made-up climbs."""

import json
import sqlite3

import pandas as pd
import pytest

from kilter.build import build
from kilter.clean import add_climb_stats, climb_key, combine_logs, to_climb_days
from kilter.features import add_features
from kilter.grades import FONT, V, font_to_num, font_to_v, num_to_font, parse_font
from kilter.io import load_aurora, load_boardlib, load_climb_stats, parse_tries


def log(*rows, **extra):
    """Rows are (logged_at, climb, angle, sent, tries)."""
    df = pd.DataFrame(rows, columns=["logged_at", "climb", "angle", "sent", "tries"])
    df["logged_at"] = pd.to_datetime(df["logged_at"])
    df["tries"] = df["tries"].astype("Int64")
    df["own_grade"] = pd.Series(pd.NA, index=df.index, dtype="string")
    df["comment"] = None
    return df.assign(**extra)


def combined(aurora, boardlib):
    return combine_logs(aurora, boardlib).set_index("climb")


# Grades


def test_grade_ladder_never_goes_down():
    assert len(FONT) == len(V)
    assert V == sorted(V)


def test_parse_font_reads_both_export_styles():
    grades = parse_font(pd.Series(["7A+/V7", "7a+", None]))
    assert grades[:2].tolist() == ["7a+", "7a+"]
    assert grades.isna()[2]
    assert font_to_v(grades)[0] == 7
    assert font_to_num(grades)[0] == FONT.index("7a+")


def test_ungraded_placeholder_is_missing_not_v0():
    assert parse_font(pd.Series(["1A/V0"])).isna().all()


def test_unknown_grade_is_an_error():
    with pytest.raises(ValueError):
        parse_font(pd.Series(["9z"]))


# Tries


def test_tries_from_text_and_count():
    text = pd.Series(["Flash", "10 tries", "2 years", None])
    count = pd.Series([1, 1, 1, 4])
    tries = parse_tries(text, count)
    assert tries[0] == 1
    assert tries[1] == 10
    assert pd.isna(tries[2])
    assert tries[3] == 4


# Matching climbs between exports


def test_climb_key_ignores_quotes_emoji_and_case():
    assert climb_key("Sam’s Arête 🌿") == climb_key("sam's arete ?")
    assert climb_key("???") == "???"


def test_community_grade_is_matched_per_angle():
    old = log(
        ("2023-01-01 10:00", "Alpha", 40, True, 1), ("2023-01-01 10:05", "Alpha", 50, False, 2)
    )
    new = log(
        ("2023-01-01 10:00", "alpha", 40, True, 1),
        ("2025-01-01 10:00", "alpha", 50, True, 1),
        community_grade=["7a", "7b"],
    )
    result = combine_logs(old, new)
    assert result["community_grade"].tolist() == ["7a", "7b"]


def test_climb_missing_from_boardlib_has_no_community_grade():
    old = log(("2023-01-01 10:00", "Alpha", 40, True, 1))
    new = log(("2023-01-05 10:00", "Beta", 40, True, 1), community_grade="7a")
    assert pd.isna(combined(old, new).loc["Alpha", "community_grade"])


def test_renamed_climb_is_matched_by_time_and_angle():
    old = log(("2023-01-01 10:00:00", "Alpha", 40, True, 1))
    new = log(("2023-01-01 10:00:09", "Omega", 40, True, 1), community_grade="7a")
    row = combined(old, new).loc["Alpha"]
    assert row["key"] == "omega"
    assert row["community_grade"] == "7a"


def test_rename_never_takes_a_climb_aurora_already_knows():
    old = log(
        ("2023-01-01 10:00:00", "Alpha", 40, True, 1), ("2023-01-01 10:00:30", "Beta", 40, True, 1)
    )
    new = log(("2023-01-01 10:00:30", "Beta", 40, True, 1), community_grade="7a")
    assert combined(old, new).loc["Alpha", "key"] == "alpha"


def test_each_source_is_used_on_its_side_of_the_cutover():
    old = log(("2026-03-13 10:00", "Alpha", 40, True, 1))
    new = log(
        ("2026-03-13 10:00", "Alpha", 40, True, 1),
        ("2026-04-24 10:00", "Beta", 40, True, 1),
        community_grade="7a",
    )
    assert combine_logs(old, new)["source"].tolist() == ["aurora", "boardlib"]


def test_friend_comments_are_flagged():
    old = log(
        ("2023-01-01 10:00", "Alpha", 40, True, 1),
        ("2023-01-01 10:05", "Beta", 40, True, 1),
        ("2023-01-01 10:10", "Gamma", 40, True, 1),
        comment=["Sam’s first kilter", "Sam's beta", None],
    )
    new = log(("2023-01-01 10:00", "Alpha", 40, True, 1), community_grade="7a")
    result = combined(old, new)
    assert result["maybe_friend"].tolist() == [True, False, False]
    assert "comment" not in result


# Ascent counts


def make_climb_db(path, *rows):
    """A tiny copy of the old app's database. Rows are (name, angle, ascents, difficulty)."""
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE climbs (uuid, name)")
        db.execute(
            "CREATE TABLE climb_stats (climb_uuid, angle, ascensionist_count, difficulty_average)"
        )
        for i, (name, *stats) in enumerate(rows):
            db.execute("INSERT INTO climbs VALUES (?, ?)", (i, name))
            db.execute("INSERT INTO climb_stats VALUES (?, ?, ?, ?)", (i, *stats))
    return path


def test_num_to_font_rounds_to_the_nearest_grade():
    fonts = num_to_font(pd.Series([12.4, 12.6, None]))
    assert fonts[:2].tolist() == ["7a", "7a+"]
    assert fonts.isna()[2]


def test_climb_stats_match_on_angle_and_prefer_the_popular_namesake():
    entries = log(
        ("2023-01-01 10:00", "Alpha", 40, True, 1), ("2023-01-01 10:05", "Alpha", 50, True, 1)
    )
    entries["key"] = "alpha"
    entries["community_grade"] = pd.Series(["7b", None], dtype="string")
    stats = pd.DataFrame(
        {"climb": ["alpha", "Alpha", "ALPHA"], "angle": [40, 40, 50], "ascents": [900, 3, 7],
         "average_num": [12.1, 18.0, 15.8]}
    )  # fmt: skip
    result = add_climb_stats(entries, stats)
    assert len(result) == 2
    assert result["ascents"].tolist() == [900, 7]
    assert result["community_grade"].tolist() == ["7b", "7c"]  # only the missing one is filled
    assert result["grade_filled"].tolist() == [False, True]


# One row per climb, angle and day


def climb_days(*rows):
    return to_climb_days(
        log(*rows).assign(key="alpha", source="aurora", community_grade="7a", maybe_friend=False)
    )


def test_failed_tries_before_a_send_are_added():
    days = climb_days(
        ("2023-01-01 10:00", "Alpha", 40, False, 3), ("2023-01-01 10:20", "Alpha", 40, True, 1)
    )
    assert len(days) == 1
    assert days.loc[0, "sent"]
    assert days.loc[0, "tries"] == 4


def test_climbing_after_the_first_send_is_ignored():
    days = climb_days(
        ("2023-01-01 10:00", "Alpha", 40, True, 1),
        ("2023-01-01 10:20", "Alpha", 40, False, 5),
        ("2023-01-01 10:40", "Alpha", 40, True, 2),
    )
    assert days["tries"].tolist() == [1]


def test_failed_day_adds_all_tries_and_stays_unsent():
    days = climb_days(
        ("2023-01-01 10:00", "Alpha", 40, False, 3), ("2023-01-01 10:20", "Alpha", 40, False, 2)
    )
    assert not days.loc[0, "sent"]
    assert days.loc[0, "tries"] == 5


def test_unknown_tries_stay_unknown():
    days = climb_days(("2023-01-01 10:00", "Alpha", 40, True, None))
    assert days["tries"].isna().all()


def test_angles_and_days_stay_separate():
    days = climb_days(
        ("2023-01-01 10:00", "Alpha", 40, True, 1),
        ("2023-01-01 10:20", "Alpha", 50, True, 1),
        ("2023-01-02 10:00", "Alpha", 40, True, 1),
    )
    assert len(days) == 3


# Features


def test_features():
    entries = log(
        ("2023-01-01 10:00", "Alpha", 40, False, 2),
        ("2023-01-01 10:20", "Beta", 40, True, 1),
        ("2023-01-04 10:00", "Alpha", 40, True, 1),
        ("2024-08-01 10:00", "Alpha", 40, True, 1),
    )
    entries["key"] = entries["climb"].map(climb_key)
    entries = entries.assign(source="aurora", community_grade="7a", maybe_friend=False)
    entries["own_grade"] = pd.Series([None, "7b", None, None], dtype="string")
    days = add_features(to_climb_days(entries))

    assert days["session_position"].tolist() == [1, 2, 1, 1]
    assert days["days_since_session"].isna()[:2].all()
    assert days["days_since_session"][2] == 3
    assert days["days_tried_before"].tolist() == [0, 0, 1, 2]
    assert days["sent_before"].tolist() == [False, False, False, True]
    assert days["off_kilter"].tolist() == [False, False, False, True]
    assert days["chart_grade"].tolist() == ["7a", "7b", "7a", "7a"]


def test_model_period_starts_with_failed_attempts_and_skips_friends():
    entries = log(
        ("2022-08-17 10:00", "Alpha", 40, True, 1),
        ("2022-08-18 10:00", "Beta", 40, True, 1),
        ("2022-08-18 10:10", "Gamma", 40, True, 1),
    )
    entries["key"] = entries["climb"].map(climb_key)
    entries = entries.assign(
        source="aurora", community_grade="7a", maybe_friend=[False, False, True]
    )
    assert add_features(to_climb_days(entries))["in_model"].tolist() == [False, True, False]


# Whole pipeline, from files


def test_build_from_files(tmp_path):
    aurora = tmp_path / "aurora.json"
    aurora.write_text(
        json.dumps(
            {
                "ascents": [
                    {"climb": "Alpha", "angle": 40, "climbed_at": "2022-01-01 10:00:00", "count": 1,
                     "attempts": "3 tries", "grade": "7a", "comment": None},
                    {"climb": "Beta", "angle": 40, "climbed_at": "2023-01-01 10:00:00", "count": 2,
                     "grade": "7b", "comment": None},
                ],
                "attempts": [
                    {"climb": "Gamma", "angle": 50, "climbed_at": "2023-01-01 10:10:00", "count": 4,
                     "comment": None},
                ],
            }
        )
    )  # fmt: skip
    boardlib = tmp_path / "boardlib.csv"
    boardlib.write_text(
        "climb_name,angle,date,logged_grade,displayed_grade,tries,is_ascent,comment\n"
        "Alpha,40,2022-01-01 10:00:05,,7A+/V7,1,True,\n"
        "Gamma,50,2023-01-01 10:10:05,,1A/V0,4,False,\n"
        "Delta,30,2026-05-01 17:00:00,6C/V5,7A/V6,1,True,\n"
    )
    assert len(load_aurora(aurora)) == 3
    assert len(load_boardlib(boardlib)) == 3

    stats = make_climb_db(
        tmp_path / "climbs.db",
        ("Alpha", 40, 500, 23.2),
        ("Beta", 40, 2, 24.6),
        ("Gamma", 50, 1, 25.0),
    )
    assert load_climb_stats(stats)["average_num"].round(1).tolist() == [13.2, 14.6, 15.0]

    days = build(aurora, boardlib, stats).set_index("climb")
    assert days["ascents"].fillna(0).to_dict() == {"Alpha": 500, "Beta": 2, "Gamma": 1, "Delta": 0}
    assert days["grade_filled"].to_dict() == {
        "Alpha": False,
        "Beta": True,
        "Gamma": True,
        "Delta": False,
    }
    assert days["community_grade"].to_dict() == {
        "Alpha": "7a+", "Beta": "7b+", "Gamma": "7b+", "Delta": "7a",
    }  # fmt: skip
    assert days["sent"].to_dict() == {"Alpha": True, "Beta": True, "Gamma": False, "Delta": True}
    assert days["tries"].to_dict() == {"Alpha": 3, "Beta": 2, "Gamma": 4, "Delta": 1}
    assert days["logged_at"].dt.hour.to_dict() == {
        "Alpha": 18,
        "Beta": 18,
        "Gamma": 18,
        "Delta": 17,
    }
    assert days.loc["Alpha", "community_grade"] == "7a+"


# Aurora's clock


def test_only_aurora_times_are_moved_forward():
    old = log(
        ("2025-07-10 10:00", "Alpha", 40, True, 1), ("2026-01-10 10:00", "Alpha", 40, True, 1)
    )
    new = log(("2026-04-24 18:00", "Beta", 40, True, 1), community_grade="7a")
    assert combine_logs(old, new)["logged_at"].dt.hour.tolist() == [18, 18, 18]


def test_clock_fix_does_not_break_matching_by_time():
    old = log(("2023-01-01 10:00:00", "Alpha", 40, True, 1))
    new = log(("2023-01-01 10:00:09", "Omega", 40, True, 1), community_grade="7a")
    row = combined(old, new).loc["Alpha"]
    assert row["community_grade"] == "7a"
    assert row["logged_at"] == pd.Timestamp("2023-01-01 18:00:00")


def test_late_session_keeps_its_date_order_and_rest_days():
    old = log(
        ("2023-01-10 14:20", "Alpha", 40, False, 2),
        ("2023-01-10 15:00", "Beta", 40, True, 1),
        ("2023-01-10 15:20", "Alpha", 40, True, 1),
        ("2023-01-12 09:00", "Beta", 40, True, 1),
    )
    new = log(("2023-01-10 14:20", "Alpha", 40, False, 2), community_grade="7a")
    days = add_features(to_climb_days(combine_logs(old, new)))
    assert days["date"].tolist() == list(pd.to_datetime(["2023-01-10", "2023-01-10", "2023-01-12"]))
    assert days["tries"].tolist() == [3, 1, 1]
    assert days["session_position"].tolist() == [1, 2, 1]
    assert days["days_since_session"][2] == 2
