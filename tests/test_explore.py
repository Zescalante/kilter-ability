"""Exploration, checked on simulated climbs with known effects."""

import matplotlib
import numpy as np
import pandas as pd
import pytest

from kilter.clean import climb_key, to_climb_days
from kilter.explore import (
    FACTORS,
    adjusted_rates,
    app_grade_check,
    app_switch_check,
    ascents_by_period,
    contested_climbs,
    grade_differences,
)
from kilter.features import add_features
from kilter.plots import (
    plot_ascents,
    plot_grade_differences,
    plot_send_factors,
    plot_send_rate_over_time,
)

matplotlib.use("Agg")


@pytest.fixture(scope="module")
def days():
    """Simulated log, run through the real pipeline steps. Later climbs are sent less."""
    rng = np.random.default_rng(3)
    dates = pd.Timestamp("2022-09-01 18:00") + pd.to_timedelta(
        np.cumsum(rng.integers(1, 6, 250)), unit="D"
    )
    rows = []
    for date in dates:
        for i in range(12):
            grade = rng.choice(["7a", "7b", "7c"])
            chance = {"7a": 0.9, "7b": 0.6, "7c": 0.4}[grade] - 0.03 * i
            rows.append(
                {
                    "logged_at": date + pd.Timedelta(minutes=5 * i),
                    "climb": f"climb {len(rows)}",
                    "angle": int(rng.choice([30, 40, 50])),
                    "sent": rng.random() < chance,
                    "tries": 1,
                    "own_grade": "7b",
                    "community_grade": grade,
                    "source": "boardlib",
                    "maybe_friend": False,
                    "ascents": int(rng.choice([2, 50, 5000])),
                    "average_num": 12.0,
                    "grade_filled": False,
                }
            )
    log = pd.DataFrame(rows).astype({"tries": "Int64", "own_grade": "string"})
    log["key"] = log["climb"].map(climb_key)
    return add_features(to_climb_days(log))


@pytest.fixture(scope="module")
def rates(days):
    return adjusted_rates(contested_climbs(days), n_boot=200)


def pick(rates, factor):
    return rates[rates["factor"] == factor].set_index("level")


def test_recovers_the_drop_through_a_session(rates):
    position = pick(rates, "position")["adjusted"]
    assert position["1-3"] - position["10-12"] == pytest.approx(0.27, abs=0.05)


def test_finds_nothing_where_there_is_no_effect(rates):
    for factor in ("angle", "rest", "ascents"):
        levels = pick(rates, factor).query("climbs > 100")
        assert levels["adjusted"].max() - levels["adjusted"].min() < 0.1


def test_adjusting_removes_the_effect_of_grade_choice():
    rng = np.random.default_rng(5)
    n = 6000
    hard = rng.random(n) < 0.5
    steep = rng.random(n) < np.where(hard, 0.8, 0.2)
    climbs = pd.DataFrame(
        {
            "date": pd.Timestamp("2023-01-01") + pd.to_timedelta(np.arange(n) // 10, unit="D"),
            "sent": (rng.random(n) < np.where(hard, 0.3, 0.7)).astype(float),
            "grade": np.where(hard, 16, 12),
            "angle": np.where(steep, "50", "40"),
        }
    )
    angle = pick(adjusted_rates(climbs, ["grade", "angle"], n_boot=50), "angle")
    assert angle.loc["40", "raw"] - angle.loc["50", "raw"] > 0.2
    assert angle.loc["40", "adjusted"] == pytest.approx(angle.loc["50", "adjusted"], abs=0.04)


def test_adjusted_rates_average_to_the_overall_rate(days, rates):
    overall = contested_climbs(days)["sent"].mean()
    for factor in FACTORS:
        rows = pick(rates, factor)
        assert np.average(rows["adjusted"], weights=rows["climbs"]) == pytest.approx(overall)
        assert (rows["low"] <= rows["adjusted"]).all() and (rows["adjusted"] <= rows["high"]).all()


def test_every_contested_climb_has_every_factor(days):
    climbs = contested_climbs(days)
    assert climbs[FACTORS].notna().all().all()
    assert climbs["date"].nunique() == days["date"].nunique() - 1


def test_grade_differences(days):
    sent = days[days["sent"]].copy()
    table = grade_differences(sent.assign(own_num=sent["community_num"] + 1), n_boot=50)
    assert (table["mean_diff"] == 1).all()
    assert (table["higher"] == 1).all()
    assert table["sends"].sum() == len(sent)


def test_figures_draw(days, rates):
    assert plot_send_factors(rates).axes
    assert plot_send_rate_over_time(rates).axes
    assert plot_grade_differences(grade_differences(days, n_boot=50)).axes


def test_period_splits_where_the_app_changed():
    log = pd.DataFrame(
        {
            "logged_at": pd.to_datetime(
                ["2025-12-01 18:00", "2025-12-30 18:00", "2026-03-13 18:00", "2026-04-24 18:00"]
            ),
            "climb": ["a", "b", "c", "d"],
            "key": ["a", "b", "c", "d"],
            "angle": 40,
            "sent": True,
            "tries": 1,
            "own_grade": None,
            "community_grade": "7a",
            "source": "aurora",
            "maybe_friend": False,
            "ascents": pd.array([None] * 4, dtype="Int64"),
        }
    )
    climbs = contested_climbs(add_features(to_climb_days(log)))
    assert climbs["period"].tolist() == ["2025 H2", "2026 Jan-Mar", "2026 Apr-Jun"]


def switch_log(old_rate, new_rate):
    """Sessions either side of the app change, revisiting the same 300 climbs."""
    rng = np.random.default_rng(7)
    rows = []
    for start, rate in (
        ("2025-07-01", old_rate),
        ("2025-10-01", old_rate),
        ("2026-05-01", new_rate),
    ):
        for i in range(300):
            when = pd.Timestamp(start) + pd.Timedelta(
                days=2 * (i // 10), hours=18, minutes=5 * (i % 10)
            )
            rows.append({"logged_at": when, "key": f"climb {i}", "sent": rng.random() < rate})
    log = pd.DataFrame(rows).assign(
        angle=40,
        tries=1,
        own_grade=None,
        community_grade="7a",
        source="x",
        maybe_friend=False,
        ascents=5,
    )
    log["climb"] = log["key"]
    return contested_climbs(add_features(to_climb_days(log)))


def test_app_switch_check_finds_a_drop_on_old_climbs():
    table = app_switch_check(switch_log(0.7, 0.4), n_boot=50).loc["back on an old-app climb"]
    assert table.loc["old app", "raw"] - table.loc["new app", "raw"] == pytest.approx(0.3, abs=0.1)
    assert table.loc["old app", "adjusted"] > table.loc["new app", "adjusted"]


def test_old_app_climbs_are_recognised_after_the_switch():
    climbs = switch_log(0.5, 0.5)
    after = climbs[climbs["date"] >= "2026-04-01"]
    assert after["old_app_climb"].all()
    assert (after["tried_before"] == 2).all()


def test_app_grade_check_compares_whole_grades(days):
    same = days.assign(average_num=days["community_num"].astype(float) + 0.4)
    assert app_grade_check(same)["same"].eq(1).all()
    lower = days.assign(average_num=days["community_num"].astype(float) + 1)
    assert app_grade_check(lower)["mean_change"].eq(-1).all()
    assert len(app_grade_check(lower.assign(grade_filled=True))) == 0


def test_ascents_by_period(days, rates):
    table = ascents_by_period(days)
    assert table["climbs"].sum() == len(days)
    assert (table["median"] == 50).all()
    assert plot_ascents(table, rates).axes
