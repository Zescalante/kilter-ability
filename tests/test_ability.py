"""The ability model: its inputs, its likelihood, and recovery on a small simulated climber."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr

from kilter.evaluate import HOLDOUT_START, compare_scores
from kilter.features import MODEL_START
from kilter.fit import cross_validate_factors, fit_log, variants
from kilter.models.ability import (
    REFERENCE_ANGLE,
    REFERENCE_ASCENTS,
    REFERENCE_GRADE,
    REFERENCE_POSITION,
    REFERENCE_REST,
    SEND_FACTORS,
    UNKNOWN,
    ability_data,
    ability_model,
    compare_periods,
    effect_table,
    fit_ability,
    predictive_scores,
)
from kilter.plots import plot_ability, plot_effects, plot_recovery
from kilter.simulate import (
    FACTOR_TRUTH,
    SHAPES,
    Truth,
    ability_curve,
    recovery,
    simulate_climber,
    typical_ability,
)


@pytest.fixture(scope="module")
def climber():
    return simulate_climber("rising", weeks=30, climbs_per_session=10, seed=3)


def test_simulated_log_looks_like_the_tidy_table(climber):
    days, ability = climber
    assert days["in_model"].all() and days["date"].min() >= MODEL_START
    assert not days.duplicated(["key", "angle", "date"]).any()
    assert set(days["week"]) <= set(ability.index)
    assert days["days_tried_before"].gt(0).any() and days["sent_before"].any()
    again, _ = simulate_climber("rising", weeks=30, climbs_per_session=10, seed=3)
    pd.testing.assert_frame_equal(days, again)


def test_simulated_climber_moves_to_climbs_with_fewer_ascents():
    days, _ = simulate_climber(weeks=100, seed=1)
    ascents = days["ascents"].astype(float)
    early = days["week"] < days["week"].median()
    assert ascents[early].median() > 3 * ascents[~early].median()


def test_ability_curves_have_their_shape():
    end = {
        s: np.diff(ability_curve(200, s, np.random.default_rng(0))[[0, 150, -1]]) for s in SHAPES
    }
    assert abs(end["drifting"]).max() < 0.8
    assert end["rising"].min() > 0
    assert end["rise and dip"][0] > 0 > end["rise and dip"][1]


def test_model_data_counts_failures_and_keeps_empty_weeks(climber):
    days, _ = climber
    days = days[days["week"] != days["week"].unique()[5]]
    data = ability_data(days)
    gaps = data.weeks.to_series().diff().dropna()
    assert (gaps == pd.Timedelta(days=7)).all() and len(data.weeks) > days["week"].nunique()
    assert data.rows["failures"].sum() == days["tries"].sum() - days["sent"].sum()
    assert (data.rows.loc[data.rows["sent"] == 0, "failures"] >= 1).all()
    assert (data.rows["sent_before"] + data.rows["tried_before"]).max() == 1
    assert len(data.climbs) == days.groupby(["key", "angle"]).ngroups


def test_likelihood_is_geometric_with_unsent_days_censored(climber):
    days = climber[0].iloc[:2].copy()
    days["sent"], days["tries"] = [True, False], pd.array([3, 2], dtype="Int64")
    model = ability_model(ability_data(days), use_ascents=False)
    grades = days["community_num"].astype(float).to_numpy() - REFERENCE_GRADE
    # With a grade step of 1 and every effect at zero, only ability and grade are left.
    settings = {v.name: np.zeros(v.shape.eval()) for v in model.free_RVs} | {"grade_step": 1.0}
    for ability in (0.0, 1.0):
        fixed = pm.do(model, settings | {"start": ability})
        p = 1 / (1 + np.exp(-(ability - grades)))
        expected = 2 * np.log(1 - p[0]) + np.log(p[0]) + 2 * np.log(1 - p[1])
        assert fixed["tries"].eval() == pytest.approx(expected)


def test_missing_grades_and_ascent_counts_are_allowed(climber):
    days = climber[0].copy()
    lost = days["key"].isin(days["key"].unique()[:5])
    days.loc[lost, "ascents"] = pd.NA
    days.loc[lost, "community_num"] = pd.NA
    data = ability_data(days)
    assert (data.climbs["ascent_group"] == UNKNOWN).sum() == 5
    model = ability_model(data)
    assert model["missing_grade"].shape.eval() == 5
    assert np.isfinite(list(model.point_logps().values())).all()


def test_recovers_ability_and_fixes_the_reference_levels(climber):
    days, ability = climber
    fit = fit_ability(ability_model(ability_data(days)), draws=300, tune=400, chains=2)
    scores = recovery(fit, ability)
    assert scores["weeks_covered"] > 0.8
    assert scores["effects_covered"] >= scores["effects"] - 2
    effects = fit["posterior"]
    assert (effects["ascent_effect"].sel(ascent_group=REFERENCE_ASCENTS) == 0).all()
    assert (effects["angle_effect"].sel(angle=REFERENCE_ANGLE) == 0).all()
    assert (effects["grade_step"] > 0).all()
    assert Truth().grade_step == pytest.approx(float(effects["grade_step"].mean()), abs=0.3)


def test_saved_fits_can_be_read_back_and_plotted(climber, tmp_path):
    days, truth = climber
    checks = fit_log(days, tmp_path, draws=30, tune=60, chains=2, progressbar=False)
    assert checks["fit"].tolist() == list(variants(days))
    draws = {}
    for name in ("main", "ignore_ascents"):
        with xr.open_dataset(tmp_path / f"ability_{name}.nc", engine="h5netcdf") as saved:
            ability = saved[["ability", "ability_grade"]].stack(draw_id=("chain", "draw")).load()
        draws[name] = ability["ability"].to_numpy()
    weeks = ability["week"].to_index()
    assert draws["main"].shape == (len(weeks), 60)
    assert plot_ability(weeks, ability["ability_grade"].to_numpy(), "Test").axes
    example = (truth.loc[weeks], draws["main"], draws["ignore_ascents"])
    assert plot_recovery({"Test": example}).axes


def test_compare_periods_measures_change_from_the_reference():
    weeks = pd.date_range("2025-01-06", periods=4, freq="7D")
    grades = np.array([[[14.0, 14.0, 13.0, 13.5]], [[15.0, 15.0, 14.5, 14.5]]])
    fit = xr.Dataset({"ability_grade": (("chain", "draw", "week"), grades)}, {"week": weeks})
    periods = {"before": ("2025-01-01", "2025-01-20"), "after": ("2025-01-20", "2025-02-10")}
    table = compare_periods(fit, periods, "before")
    assert table.loc["before", ["ability", "change"]].tolist() == [14.5, 0]
    assert table.loc["after", "change"] == pytest.approx(-0.625)
    assert table.loc["after", "chance_lower"] == 1


def test_factor_effects_shift_the_logit_by_level(climber):
    data = ability_data(climber[0])
    model = ability_model(data, use_ascents=False, factors=SEND_FACTORS, good_days=True)
    settings = {v.name: np.zeros(v.shape.eval()) for v in model.free_RVs} | {"grade_step": 1.0}
    base = pm.do(model, settings)
    # Only climbs 10 to 12 get an effect, and it averages zero over the log.
    bump = settings | {"position_spread": 1.0, "position_effect_free": np.eye(7)[3]}
    changed = pm.do(model, bump)
    assert changed["position_effect"].eval().tolist() == [0, 0, 0, 1, 0, 0, 0]
    rows, grade = data.rows, data.climbs["community_num"].to_numpy() - REFERENCE_GRADE
    late = climber[0].sort_values("logged_at")["session_position"].between(10, 12).to_numpy()
    logit = -grade[rows["climb"]] + late - late.mean()
    expected = -np.logaddexp(0, -logit) * rows["sent"] - np.logaddexp(0, logit) * rows["failures"]
    assert changed["tries"].eval() == pytest.approx(expected.sum())
    assert changed["tries"].eval() != pytest.approx(base["tries"].eval())


def test_held_out_climbs_are_scored_and_not_fitted(climber):
    data = ability_data(climber[0])
    held_out = (data.rows["session"] % 4 == 0).to_numpy()
    whole, part = ability_model(data), ability_model(data, held_out=held_out)
    settings = {v.name: np.zeros(v.shape.eval()) for v in whole.free_RVs} | {"grade_step": 1.0}
    whole, part = pm.do(whole, settings), pm.do(part, settings)
    scores = part["held_out_score"].eval()
    assert len(scores) == held_out.sum()
    assert part["tries"].eval() + scores.sum() == pytest.approx(whole["tries"].eval())


def test_predictive_scores_average_chances_not_logs():
    logs = np.log([[[0.2], [0.4]]])
    fit = xr.Dataset({"held_out_score": (("chain", "draw", "row"), logs)})
    assert predictive_scores(fit) == pytest.approx(np.log([0.3]))


def test_simulated_factors_change_the_log_and_are_measured_from_the_reference():
    # A short log can only show a strong effect. The full recovery run uses realistic ones.
    fade = {"13-15": -2.0, "16-20": -2.0, "21+": -2.0}
    truth = replace(FACTOR_TRUTH, position_effect=fade)
    days, _ = simulate_climber(weeks=60, truth=truth, seed=2)
    early = days["session_position"] <= 3
    assert days["community_num"][early].mean() < days["community_num"][~early].mean() - 0.8
    data = ability_data(days)
    model = ability_model(data, factors=SEND_FACTORS, good_days=True)
    fit = fit_ability(model, draws=200, tune=300, chains=2, progressbar=False)["posterior"]
    for factor, reference in (("rest", REFERENCE_REST), ("position", REFERENCE_POSITION)):
        table = effect_table(fit, factor)
        assert table.loc[reference, "points"] == 0 and np.isnan(
            table.loc[reference, "chance_better"]
        )
        assert (table["low"] <= table["high"]).all()
    assert effect_table(fit, "position").loc["16-20", "high"] < 0
    assert plot_effects({"Position": effect_table(fit, "position")}, "Test").axes


def test_typical_ability_averages_the_true_factor_effects():
    days = pd.DataFrame({"days_since_session": [pd.NA, 1], "session_position": [2, 21]})
    ability = typical_ability(pd.Series([1.0]), days.astype("Int64"), FACTOR_TRUTH)
    assert ability[0] == pytest.approx(1 + (-0.4 - 0.3) / 2 + (0 - 0.8) / 2)


def test_cross_validation_leaves_whole_sessions_out(climber):
    days = climber[0].iloc[:80]
    assert days["date"].max() < HOLDOUT_START
    scores = cross_validate_factors(
        days, ("position",), folds=2, draws=20, tune=30, chains=1, progressbar=False
    )
    assert len(scores) == len(days)
    assert scores.groupby("session")["fold"].nunique().eq(1).all()
    assert (scores.drop(columns=["session", "fold"]) < 0).all().all()
    table = compare_scores(scores, "all factors")
    assert table.loc["all factors", "total_difference"] == 0


def test_compare_scores_is_positive_for_the_better_model():
    scores = pd.DataFrame({"session": [0, 0, 1, 2], "fold": 0, "good": -0.5, "bad": -0.7})
    table = compare_scores(scores, "bad")
    assert table.loc["good", "total_difference"] == pytest.approx(0.8)
    assert table.loc["good", "total_low"] > 0
