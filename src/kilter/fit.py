"""Fit the ability model and save it. The slow step, so notebooks read the saved results.

uv run python -m kilter.fit             # my log, under each set of assumptions (about 20 minutes)
uv run python -m kilter.fit --recovery  # simulated climbers with known ability (about 50 minutes)
"""

import argparse
from pathlib import Path

import pandas as pd
import xarray as xr

from kilter.models.ability import ability_data, ability_model, fit_ability, sampling_problems
from kilter.simulate import SHAPES, recovery, simulate_climber

PROCESSED = Path("data/processed")

# Kept in the saved file. The rest is one value per climb and is only needed while fitting.
SMALL = [
    "ability", "ability_grade", "weekly_change", "grade_step", "climb_spread",
    "few_ascents_spread", "unknown_spread", "ascent_effect", "angle_effect", "angle_spread",
    "sent_before", "tried_before",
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--recovery", action="store_true", help="fit simulated climbers instead")
    args = parser.parse_args()
    if args.recovery:
        table = fit_simulated(range(1, 3), PROCESSED, draws=3000, tune=1500, progressbar=False)
        table.to_parquet(PROCESSED / "recovery.parquet", index=False)
    else:
        days = pd.read_parquet(PROCESSED / "climb_days.parquet")
        table = fit_log(days, PROCESSED, draws=4000, tune=2000, progressbar=False)
        table.to_parquet(PROCESSED / "ability_checks.parquet", index=False)


if __name__ == "__main__":
    main()
