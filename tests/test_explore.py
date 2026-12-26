"""Exploration, checked on simulated climbs with known effects."""

import matplotlib
import numpy as np
import pandas as pd
import pytest

from kilter.clean import climb_key, to_climb_days
from kilter.explore import FACTORS, adjusted_rates, contested_climbs, grade_differences
from kilter.features import add_features
from kilter.plots import plot_grade_differences, plot_send_factors, plot_send_rate_over_time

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
    for factor in ("angle", "rest"):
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
        }
    )
    climbs = contested_climbs(add_features(to_climb_days(log)))
    assert climbs["period"].tolist() == ["2025 H2", "2026 Jan-Mar", "2026 Apr-Jun"]
