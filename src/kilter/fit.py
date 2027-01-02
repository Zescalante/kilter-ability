"""Fit the ability model and save it. The slow step, so notebooks read the saved results.

uv run python -m kilter.fit             # my log, under each set of assumptions (about 20 minutes)
uv run python -m kilter.fit --recovery  # simulated climbers with known ability (about 50 minutes)
uv run python -m kilter.fit --factors   # rest and session position, all checks (about 2 hours)
uv run python -m kilter.fit --new-climbs  # every fit that uses the whole log (about an hour)
uv run python -m kilter.fit --evaluate  # forecasts to compare with the baselines (about 2 hours)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from kilter.evaluate import HOLDOUT_END, HOLDOUT_START
from kilter.models.ability import (
    REFERENCE_GRADE,
    SEND_FACTORS,
    ability_data,
    ability_model,
    fit_ability,
    predictive_scores,
    sampling_problems,
)
from kilter.predict import forecast_ability, next_climb_ability, replicate_by_grade
from kilter.simulate import FACTOR_TRUTH, SHAPES, recovery, simulate_climber, typical_ability

PROCESSED = Path("data/processed")

# Kept in the saved file. The rest is one value per climb and is only needed while fitting.
SMALL = [
    "ability", "ability_grade", "weekly_change", "grade_step", "climb_spread",
    "few_ascents_spread", "unknown_spread", "ascent_effect", "angle_effect", "angle_spread",
    "sent_before", "tried_before", "session_spread", "rest_effect", "rest_spread",
    "position_effect", "position_spread",
]  # fmt: skip


def variants(days: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, bool]]:
    """The main fit, and the same fit with one assumption changed at a time."""
    return {
        "main": (days, True),
        "ignore ascents": (days, False),
        "drop climbs with no grade": (days[days["community_num"].notna()], True),
        "first time on each climb": (days[days["days_tried_before"] == 0], True),
    }


def save(fit: xr.DataTree, path: Path) -> None:
    posterior = fit["posterior"].to_dataset()
    kept = posterior[[name for name in SMALL if name in posterior]]
    kept.to_netcdf(path, engine="h5netcdf")


def fit_log(days: pd.DataFrame, out: Path, **kwargs) -> pd.DataFrame:
    """Fit every variant, save its draws, and return the sampler checks."""
    checks = {}
    for name, (rows, use_ascents) in variants(days).items():
        fit = fit_ability(ability_model(ability_data(rows), use_ascents), **kwargs)
        checks[name] = sampling_problems(fit)
        save(fit, out / f"ability_{name.replace(' ', '_')}.nc")
        print(name, checks[name], flush=True)
    return pd.DataFrame(checks).T.rename_axis("fit").reset_index()


def fit_simulated(seeds: range, out: Path, **kwargs) -> pd.DataFrame:
    """Recovery scores for each simulated climber, with and without the ascent terms."""
    results = []
    for shape in SHAPES:
        for seed in seeds:
            days, truth = simulate_climber(shape, seed=seed)
            data = ability_data(days)
            for use_ascents in (True, False):
                fit = fit_ability(ability_model(data, use_ascents), **kwargs)
                result = {"shape": shape, "seed": seed, "use_ascents": use_ascents}
                results.append(result | recovery(fit, truth) | sampling_problems(fit))
                terms = "with_ascents" if use_ascents else "without_ascents"
                save(fit, out / f"simulated_{shape.replace(' ', '_')}_{seed}_{terms}.nc")
                print(results[-1], flush=True)
    return pd.DataFrame(results)


def factor_variants(days: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The factor fit on the whole log, and on parts where a pattern would be harder to fake."""
    days = days[days["in_model"]]
    climbs = days.groupby("date")["key"].transform("size")
    return {
        "all climbs": days,
        "V6 and up": days[days["community_num"] >= REFERENCE_GRADE - 2],
        "first time on each climb": days[days["days_tried_before"] == 0],
        "sessions of 13 or more climbs": days[climbs >= 13],
    }


def fit_factors(days: pd.DataFrame, out: Path, **kwargs) -> pd.DataFrame:
    """Fit all three send factors to each variant, and return the sampler checks."""
    checks = {}
    for name, rows in factor_variants(days).items():
        model = ability_model(ability_data(rows), factors=SEND_FACTORS, good_days=True)
        fit = fit_ability(model, **kwargs)
        checks[name] = {"climb_days": len(rows)} | sampling_problems(fit)
        save(fit, out / f"factors_{name.replace(' ', '_')}.nc")
        print(name, checks[name], flush=True)
    return pd.DataFrame(checks).T.rename_axis("fit").reset_index()


def recover_factors(out: Path, seeds: range, weeks: int = 227, **kwargs) -> pd.DataFrame:
    """Fit simulated climbers whose rest and position effects are known."""
    results = []
    for shape in SHAPES:
        for seed in seeds:
            days, ability = simulate_climber(shape, weeks=weeks, truth=FACTOR_TRUTH, seed=seed)
            model = ability_model(ability_data(days), factors=SEND_FACTORS, good_days=True)
            fit = fit_ability(model, **kwargs)
            save(fit, out / f"simulated_factors_{shape.replace(' ', '_')}_{seed}.nc")
            ability = typical_ability(ability, days, FACTOR_TRUTH)
            scores = recovery(fit, ability, FACTOR_TRUTH) | sampling_problems(fit)
            results.append({"shape": shape, "seed": seed} | scores)
            print(results[-1], flush=True)
    return pd.DataFrame(results)


def cross_validate_factors(
    days: pd.DataFrame,
    factors: tuple[str, ...] = SEND_FACTORS,
    folds: int = 5,
    seed: int = 0,
    **kwargs,
) -> pd.DataFrame:
    """Score climbs in sessions the model hasn't seen, with and without each factor.

    Whole sessions are left out at random. The holdout and later climbs stay out of it, because they
    are kept for the evaluation. Returns one row per climb-day and one column per model.
    """
    days = days[days["date"] < HOLDOUT_START]
    data = ability_data(days)
    session = data.rows["session"].to_numpy()
    order = np.random.default_rng(seed).permutation(session.max() + 1)
    fold = (order % folds)[session]
    models = {"no factors": ()} | {
        f"without {f}": tuple(x for x in factors if x != f) for f in factors
    }
    models["all factors"] = factors
    scores = pd.DataFrame({"session": session, "fold": fold})
    for name, included in models.items():
        for k in range(folds):
            held_out = fold == k
            model = ability_model(data, factors=included, good_days=True, held_out=held_out)
            fit = fit_ability(model, **kwargs)
            scores.loc[held_out, name] = predictive_scores(fit["posterior"])
        print(name, round(scores[name].mean(), 4), flush=True)
    return scores


def forecast_windows(days: pd.DataFrame, first: str = "2023-09-16") -> list[tuple]:
    """Three-month windows with any climbing, ending with the holdout."""
    starts = pd.date_range(first, HOLDOUT_START, freq=pd.DateOffset(months=3))
    windows = [(start, start + pd.DateOffset(months=3)) for start in starts]
    windows[-1] = (HOLDOUT_START, HOLDOUT_END)
    return [w for w in windows if days["date"].between(*w, inclusive="left").any()]


def evaluate(days: pd.DataFrame, out: Path) -> None:
    """Predict every window three months ahead, and the last two climb by climb."""
    windows = forecast_windows(days)
    ahead = [
        forecast_ability(days, start, end, draws=1500, tune=1000).assign(start=start)
        for start, end in windows
    ]
    pd.concat(ahead).to_parquet(out / "forecasts.parquet", index=False)
    following = [
        next_climb_ability(days, start, end, step=3, draws=750, tune=700).assign(start=start)
        for start, end in windows[-2:]
    ]
    pd.concat(following).to_parquet(out / "next_climb.parquet", index=False)
    replicate(days, out)


def replicate(days: pd.DataFrame, out: Path) -> None:
    """Save the simulated logs for the whole log."""
    table = replicate_by_grade(days, draws=750, tune=1000)
    table.to_parquet(out / "replicated.parquet", index=False)


def fit_whole_log_ability(days: pd.DataFrame, out: Path) -> None:
    table = fit_log(days, out, draws=4000, tune=2000, progressbar=False)
    table.to_parquet(out / "ability_checks.parquet", index=False)


def fit_whole_log_factors(days: pd.DataFrame, out: Path) -> None:
    table = fit_factors(days, out, draws=5000, tune=2000, progressbar=False)
    table.to_parquet(out / "factor_checks.parquet", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--recovery", action="store_true", help="fit simulated climbers instead")
    parser.add_argument("--factors", action="store_true", help="fit and check the send factors")
    parser.add_argument("--new-climbs", action="store_true", help="refit after adding climbs")
    parser.add_argument("--evaluate", action="store_true", help="predict held-out climbs")
    args = parser.parse_args()
    days = pd.read_parquet(PROCESSED / "climb_days.parquet")
    if args.recovery:
        table = fit_simulated(range(1, 3), PROCESSED, draws=3000, tune=1500, progressbar=False)
        table.to_parquet(PROCESSED / "recovery.parquet", index=False)
    elif args.evaluate:
        evaluate(days, PROCESSED)
    elif args.new_climbs:
        # Everything else uses simulated climbers, or climbs from before the end of the holdout.
        fit_whole_log_ability(days, PROCESSED)
        fit_whole_log_factors(days, PROCESSED)
        replicate(days, PROCESSED)
    elif args.factors:
        quiet = {"progressbar": False}
        table = recover_factors(PROCESSED, range(1, 5), draws=2000, tune=1500, **quiet)
        table.to_parquet(PROCESSED / "factor_recovery.parquet", index=False)
        fit_whole_log_factors(days, PROCESSED)
        table = cross_validate_factors(days, draws=750, tune=1000, **quiet)
        table.to_parquet(PROCESSED / "factor_scores.parquet", index=False)
    else:
        fit_whole_log_ability(days, PROCESSED)


if __name__ == "__main__":
    main()
