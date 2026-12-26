"""The Elo baseline and the holdout scores, checked on simulated climbers."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from kilter.clean import combine_logs, to_climb_days
from kilter.evaluate import (
    HOLDOUT_START,
    calibration,
    log_losses,
    loss_difference,
    model_rows,
    outcome_rows,
    score,
)
from kilter.features import add_features
from kilter.grades import FONT
from kilter.models.elo import (
    EloParams,
    elo_ratings,
    fit_elo,
    forecast,
    predict_from,
    rolling_scores,
    score_table,
    weekly_ratings,
)
from kilter.plots import plot_calibration, plot_elo_ratings


def simulate(ability, slope=0.8, seed=1):
    rng = np.random.default_rng(seed)
    difficulty = np.round(rng.normal(14, 1.8, len(ability)))
    return difficulty, (rng.random(len(ability)) < expit(slope * (ability - difficulty))).astype(
        float
    )


@pytest.fixture(scope="module")
def rows():
    """A climber who improves by three grades, logged in both apps and run through the pipeline."""
    rng = np.random.default_rng(11)
    dates = pd.date_range("2022-08-20 10:00", "2026-12-10", freq="4D")
    ability = np.linspace(12.5, 15.5, len(dates))
    log = []
    for date, level in zip(dates, ability):
        for i in range(10):
            grade = int(np.clip(round(rng.normal(14, 1.8)), 6, 19))
            log.append(
                {
                    "logged_at": date + pd.Timedelta(minutes=5 * i),
                    "climb": f"climb {len(log)}",
                    "angle": 40,
                    "sent": bool(rng.random() < expit(0.8 * (level - grade))),
                    "tries": int(rng.integers(1, 3)),
                    "own_grade": None,
                    "comment": None,
                    "community_grade": FONT[grade],
                }
            )
    log = pd.DataFrame(log).astype({"tries": "Int64", "own_grade": "string"})
    aurora = log.drop(columns="community_grade")
    return model_rows(add_features(to_climb_days(combine_logs(aurora, log))))


# Rating


def test_rating_moves_toward_the_surprise():
    params = EloParams(start=14, k=0.5, slope=1)
    chance, after = elo_ratings(np.array([14.0, 14.0]), np.array([1, 0]), params)
    assert chance[0] == 0.5
    assert after[0] == 14.25
    assert after[1] < after[0]


def test_predictions_never_use_later_results():
    difficulty, y = simulate(np.full(200, 14.0))
    changed = y.copy()
    changed[100:] = 1 - changed[100:]
    params = EloParams(14, 0.2, 0.8)
    before, after = (
        elo_ratings(difficulty, y, params)[0],
        elo_ratings(difficulty, changed, params)[0],
    )
    np.testing.assert_array_equal(before[:101], after[:101])
    assert not np.allclose(before[101:], after[101:])


def test_fit_recovers_a_steady_climber():
    params = fit_elo(*simulate(np.full(6000, 14.5)), moving=False)
    assert params.k == 0
    assert params.start == pytest.approx(14.5, abs=0.15)
    assert params.slope == pytest.approx(0.8, abs=0.08)


def test_elo_follows_a_changing_climber():
    ability = 14 + 1.5 * np.sin(np.linspace(0, 6, 5000))
    difficulty, y = simulate(ability)
    params = fit_elo(difficulty, y)
    chance, after = elo_ratings(difficulty, y, params)
    assert np.corrcoef(after[200:], ability[200:])[0, 1] > 0.85
    fixed = fit_elo(difficulty, y, moving=False)
    assert log_losses(y, chance).mean() < log_losses(y, elo_ratings(difficulty, y, fixed)[0]).mean()


def test_equal_rating_and_difficulty_is_a_coin_flip():
    assert predict_from(14, [14], EloParams(0, 0, 0.7))[0] == 0.5


# Scores


def test_scores_reward_better_predictions():
    y = np.array([1, 1, 0, 0])
    good, bad = np.array([0.9, 0.8, 0.2, 0.1]), np.full(4, 0.5)
    assert score(y, good)["log_loss"] < score(y, bad)["log_loss"] == pytest.approx(np.log(2))
    gap = loss_difference(y, good, bad, session=[1, 1, 2, 2], n_boot=50)
    assert gap["high"] < 0


def test_calibration_of_honest_chances():
    rng = np.random.default_rng(2)
    chance = rng.random(20000)
    table = calibration(rng.random(20000) < chance, chance)
    np.testing.assert_allclose(table["predicted"], table["actual"], atol=0.03)


# On the output of the earlier steps


def test_only_first_encounters_can_be_flashes(rows):
    again = rows.assign(first_time=rows.index % 2 == 0)
    assert len(outcome_rows(again, "flashed")) == len(rows) // 2 + len(rows) % 2
    assert len(outcome_rows(again, "sent")) == len(rows)
    with pytest.raises(ValueError):
        outcome_rows(rows, "topped")


def test_forecast_uses_only_the_past(rows):
    result = forecast(rows, "sent", HOLDOUT_START)
    assert (result.test["date"] >= HOLDOUT_START).all()
    flipped = rows.assign(sent=rows["sent"] ^ (rows["date"] >= HOLDOUT_START))
    other = forecast(flipped, "sent", HOLDOUT_START)
    assert other.params == result.params
    for name in ("average", "grade only", "Elo, no updates"):
        np.testing.assert_array_equal(result.chances[name], other.chances[name])


def test_elo_beats_grade_only_when_ability_has_moved(rows):
    table = score_table(forecast(rows, "sent", HOLDOUT_START))
    assert table.loc["grade only", "vs_grade_difference"] == 0
    assert table.loc["Elo, no updates", "log_loss"] < table.loc["grade only", "log_loss"]
    assert table.loc["grade only", "log_loss"] < table.loc["average", "log_loss"]


def test_rolling_windows_stop_before_the_holdout(rows):
    windows = rolling_scores(rows, "sent", first="2025-09-16")
    assert windows["start"].tolist() == list(
        pd.to_datetime(["2025-09-16", "2025-12-16", "2026-03-16", "2026-06-16"])
    )
    assert windows["climbs"].sum() == rows["date"].between("2025-09-16", "2026-09-15").sum()


def test_figures_draw(rows):
    params = EloParams(14, 0.1, 0.8)
    after = elo_ratings(rows["difficulty"].to_numpy(), rows["sent"].to_numpy(float), params)[1]
    weekly = weekly_ratings(rows, after)
    assert weekly.index.is_monotonic_increasing
    assert plot_elo_ratings({"sent": weekly, "flashed": weekly - 1}, HOLDOUT_START).axes
    table = calibration(rows["sent"], np.linspace(0.1, 0.9, len(rows)))
    assert plot_calibration({"sent": {"a": table}, "flashed": {"a": table}}).axes
