"""Predictions from the ability model, checked by hand and on a small simulated climber."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.special import expit

from kilter import predict
from kilter.evaluate import OUTCOMES, model_rows, outcome_rows
from kilter.fit import forecast_windows
from kilter.models.elo import forecast
from kilter.plots import plot_gaps, plot_replicated
from kilter.predict import (
    CLIMB,
    add_chances,
    as_known_at,
    forecast_ability,
    gaps_to,
    go_again_rate,
    next_climb_ability,
    replicate_by_grade,
    send_chance,
    side_by_side,
    update_through,
)
from kilter.simulate import simulate_climber

# Short runs would always count as unsettled, so the tests that fit accept any R-hat.
QUICK = {"draws": 60, "tune": 150, "chains": 2}


@pytest.fixture(autouse=True)
def no_reruns(monkeypatch):
    monkeypatch.setattr(predict, "LOOSEST_RHAT", np.inf)


@pytest.fixture(scope="module")
def days():
    return simulate_climber("rising", weeks=20, climbs_per_session=10, seed=5)[0]


def test_send_chance_matches_simulated_tries():
    rng = np.random.default_rng(0)
    needed, patience = rng.geometric(0.3, 200_000), rng.geometric(1 - 0.6, 200_000)
    sent = needed <= patience
    assert send_chance(0.3, 0.6) == pytest.approx(sent.mean(), abs=0.005)
    rows = pd.DataFrame({"sent": sent, "tries": np.minimum(needed, patience)})
    assert go_again_rate(rows) == pytest.approx(0.6, abs=0.005)


def test_forecasts_do_not_see_history_from_their_own_window():
    dates = pd.to_datetime(["2025-01-01", "2025-02-01", "2025-02-05"])
    days = pd.DataFrame(
        {"date": dates, "key": "alpha", "angle": 40, "sent": [False, True, True],
         "sent_before": [False, False, True], "days_tried_before": [0, 1, 2]}
    )  # fmt: skip
    known = as_known_at(days, pd.Timestamp("2025-02-01"))
    assert known["sent_before"].tolist() == [False, False, False]
    assert known["days_tried_before"].tolist() == [0, 1, 1]


def test_updating_climb_by_climb_matches_exact_bayes():
    """With two possible logits, the updated chances can be worked out by hand."""
    logit = np.tile([[-1.0, 1.0]], (3, 1))
    result = update_through(logit, np.array([1, 0, 1]), np.array([1, 2, 1]), 0.0)
    low, high = expit(-1), expit(1)
    after_send = (low**2 + high**2) / (low + high)
    w = np.array([low * (1 - low) ** 2, high * (1 - high) ** 2])
    after_failures = w @ [low, high] / w.sum()
    assert result["flashed"].tolist() == pytest.approx([0.5, after_send, after_failures])
    assert result["effective_draws"][0] == pytest.approx(2)


def test_results_after_a_climb_do_not_change_its_prediction():
    rng = np.random.default_rng(1)
    logit, tries = rng.normal(size=(6, 50)), np.ones(6, int)
    one = update_through(logit, np.array([1, 0, 1, 0, 1, 1]), tries, 0.5)
    other = update_through(logit, np.array([1, 0, 1, 1, 0, 0]), tries, 0.5)
    assert one["sent"][:4].tolist() == other["sent"][:4].tolist()
    assert one["sent"][4] != other["sent"][4]


def test_forecast_and_next_climb_line_up_with_the_baselines(days):
    start, end = days["date"].quantile(0.8), days["date"].max() + pd.Timedelta(days=1)
    start = start.normalize()
    models = {
        "ahead": forecast_ability(days, start, end, **QUICK),
        "next": next_climb_ability(days, start, end, step=14, **QUICK),
    }
    for outcome in OUTCOMES:
        baseline = forecast(outcome_rows(model_rows(days), outcome), outcome, start, end)
        chances = baseline.chances
        for name, model in models.items():
            chances = add_chances(baseline.test, chances, name, model, outcome)
            assert ((chances[name] > 0) & (chances[name] < 1)).all()
            assert len(chances[name]) == len(baseline.test)
    ahead = models["ahead"]
    assert (ahead["sent"] > ahead["flashed"]).all()
    assert not ahead.duplicated(CLIMB).any()
    table = side_by_side(days, ahead.assign(start=start), "flashed", "Model")
    assert table["Model"].tolist() == chances["ahead"].tolist()
    gaps = gaps_to(table, "grade only", ["Model", "grade only"])
    assert gaps.loc["grade only", "difference"] == 0
    assert plot_gaps({"Flashes": {"Test": gaps}}, "Test", "Test").axes
    with pytest.raises(ValueError):
        add_chances(baseline.test, {}, "short", ahead.iloc[1:], "flashed")


def test_a_forecast_ignores_what_happens_after_its_start(days):
    start, end = days["date"].quantile(0.8).normalize(), days["date"].max() + pd.Timedelta(days=1)
    changed = days.copy()
    later = changed["date"] >= start
    changed.loc[later, "sent"] = ~changed.loc[later, "sent"]
    one, other = (forecast_ability(d, start, end, **QUICK) for d in (days, changed))
    np.testing.assert_allclose(one["sent"], other["sent"])


def test_a_fit_that_did_not_settle_is_redone_with_a_longer_run(days, monkeypatch):
    lengths, checks = [], iter([1.5, 1.01])

    def fit(model, draws, tune, **kwargs):
        lengths.append((draws, tune))
        logit = np.zeros((1, 2, 5))
        return {"posterior": xr.Dataset({"logit": (("chain", "draw", "row"), logit)})}

    monkeypatch.setattr(predict, "LOOSEST_RHAT", 1.03)
    monkeypatch.setattr(predict, "fit_ability", fit)
    monkeypatch.setattr(predict, "sampling_problems", lambda *a, **k: {"worst_rhat": next(checks)})
    predict._fit_and_predict(days, days["date"].quantile(0.8), draws=10, tune=20)
    assert lengths == [(10, 20), (30, 40)]


def test_replicated_logs_cover_most_grades(days):
    table = replicate_by_grade(days, **QUICK)
    inside = table["actual"].between(table["low"], table["high"])
    assert inside.mean() > 0.7
    assert plot_replicated(table, "Test").axes
    assert {"worst_rhat", "smallest_ess", "divergences"} <= set(table)
    assert table.loc[table["outcome"] == "flashed", "high"].max() <= 1


def test_windows_are_three_months_and_skip_empty_ones():
    dates = pd.to_datetime(["2023-10-01", "2026-06-20", "2026-10-01", "2026-12-28"])
    windows = forecast_windows(pd.DataFrame({"date": dates}))
    assert [w[0].strftime("%Y-%m") for w in windows] == ["2023-09", "2026-06", "2026-09"]
    # Climbs logged after the evaluation was run are not scored.
    assert windows[-1][1] == pd.Timestamp("2026-12-16")
