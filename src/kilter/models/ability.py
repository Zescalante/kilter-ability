"""Bayesian ability model in PyMC.

Every try succeeds with probability logit⁻¹(ability that week − difficulty + other effects).
A send on try t is t − 1 failures and a success. A day without a send is only failures.

Ability is measured on a reference climb: a 7b at 40°, with 101 to 1,000 ascents, that I had
never tried before. Rest and session position are averaged over my climbs, not fixed at
one level, so ability is for a typical moment in a typical session.
"""

from dataclasses import dataclass

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import xarray as xr
from scipy.special import logsumexp

from kilter.explore import ASCENT_BINS, POSITION_BINS, REST_BINS
from kilter.grades import FONT

REFERENCE_GRADE = FONT.index("7b")
REFERENCE_ANGLE = 40
REFERENCE_ASCENTS = "101-1000"
REFERENCE_REST = "2"  # days since the last session, so one day off in between
REFERENCE_POSITION = "4-6"
UNKNOWN = "unknown"
SEND_FACTORS = ("angle", "rest", "position")


@dataclass(frozen=True)
class AbilityData:
    """One entry per climb-day in `rows`, and one per climb and angle in `climbs`."""

    rows: pd.DataFrame
    climbs: pd.DataFrame
    weeks: pd.DatetimeIndex
    angles: list[int]


def _bin_codes(values: pd.Series, bins: dict[str, float]) -> np.ndarray:
    return pd.cut(values.astype(float), [0, *bins.values()], labels=list(bins)).cat.codes


def ability_data(days: pd.DataFrame) -> AbilityData:
    """Turn the tidy table into what the model needs. Every week is kept, climbed or not."""
    days = days[days["in_model"]].sort_values("logged_at", ignore_index=True, kind="stable")
    weeks = pd.date_range(days["week"].min(), days["week"].max(), freq="7D")
    climb = days.groupby(["key", "angle"], sort=False)
    angles = sorted(set(days["angle"]))
    rows = pd.DataFrame(
        {
            "sent": days["sent"].astype(int),
            "failures": days["tries"].astype(int) - days["sent"],
            "week": weeks.get_indexer(days["week"]),
            "climb": climb.ngroup(),
            "angle": days["angle"].map({a: i for i, a in enumerate(angles)}),
            "session": days.groupby("date").ngroup(),
            # The first session has nothing before it, which counts as a long rest.
            "rest": _bin_codes(days["days_since_session"].fillna(999), REST_BINS),
            "position": _bin_codes(days["session_position"], POSITION_BINS),
            "sent_before": days["sent_before"].astype(int),
            "tried_before": ((days["days_tried_before"] > 0) & ~days["sent_before"]).astype(int),
        }
    )
    climbs = climb[["community_num", "ascents"]].last().astype(float).reset_index(drop=True)
    edges = [0, *ASCENT_BINS.values()]
    group = pd.cut(climbs["ascents"], edges, labels=list(ASCENT_BINS)).cat.add_categories(UNKNOWN)
    climbs["ascent_group"] = group.fillna(UNKNOWN)
    return AbilityData(rows, climbs, weeks, angles)


def _with_reference(name: str, dim: str, levels: list, reference, sigma) -> pt.TensorVariable:
    """One effect per level, measured from a reference level fixed at zero."""
    others = [i for i, level in enumerate(levels) if level != reference]
    free = pm.Normal(f"{name}_free", 0, 1, shape=len(others)) * sigma
    return pm.Deterministic(name, pt.zeros(len(levels))[others].set(free), dims=dim)


def _around_average(
    name: str, dim: str, levels: list, reference, sigma, codes: np.ndarray
) -> pt.TensorVariable:
    """One effect per level, centered so that it averages zero over all climb-days.

    Centering matters for ability. If effects were instead pulled toward a reference level at
    zero, any error in that one level would shift every week's ability. The saved effects are
    still differences from the reference level, which are easier to read.
    """
    free = pm.Normal(f"{name}_free", 0, 1, shape=len(levels)) * sigma
    pm.Deterministic(name, free - free[levels.index(reference)], dims=dim)
    share = np.bincount(codes, minlength=len(levels)) / len(codes)
    return free - pt.dot(share, free)


def ability_model(
    data: AbilityData,
    use_ascents: bool = True,
    factors: tuple[str, ...] = ("angle",),
    good_days: bool = False,
    held_out: np.ndarray | None = None,
    save_logit: np.ndarray | None = None,
) -> pm.Model:
    """The ability model, with optional parts.

    `use_ascents=False` treats every grade as equally reliable, to show what that costs.
    `factors` picks from SEND_FACTORS. `good_days` lets whole sessions go better or worse than
    ability suggests. Rest needs it: all climbs in a session share the same rest, so without it
    one good day would count as many separate pieces of evidence.
    `held_out` marks climb-days to predict instead of fit. Their log scores are saved.
    `save_logit` marks climb-days whose logit per try is saved, for predictions.
    """
    rows, climbs = data.rows, data.climbs
    groups = list(climbs["ascent_group"].cat.categories)
    known = climbs["community_num"].notna().to_numpy()
    levels = {
        "angle": (data.angles, REFERENCE_ANGLE),
        "rest": (list(REST_BINS), REFERENCE_REST),
        "position": (list(POSITION_BINS), REFERENCE_POSITION),
    }
    coords = {"week": data.weeks, "ascent_group": groups}
    coords |= {factor: levels[factor][0] for factor in factors}

    with pm.Model(coords=coords) as model:
        # Ability walks from week to week, so empty weeks are bridged with more uncertainty.
        start = pm.Normal("start", 0, 2)
        weekly_change = pm.HalfNormal("weekly_change", 0.3)
        steps = pm.Normal("steps", 0, 1, shape=len(data.weeks) - 1)
        walk = pt.concatenate([[0.0], pt.cumsum(steps) * weekly_change])
        ability = pm.Deterministic("ability", start + walk, dims="week")

        # A climb with no grade is assumed to come from the same mix as the ones with a grade.
        grade_step = pm.LogNormal("grade_step", np.log(0.7), 0.5)
        grade = pt.as_tensor(climbs["community_num"].fillna(0).to_numpy())
        if not known.all():
            seen = climbs["community_num"]
            missing = pm.Normal("missing_grade", seen.mean(), seen.std(), shape=int((~known).sum()))
            grade = grade[np.flatnonzero(~known)].set(missing)

        # How far a climb is from its grade. Few opinions make the grade less certain.
        spread = pm.HalfNormal("climb_spread", 1)
        variance = pt.full(len(climbs), spread**2)
        offset = pt.zeros(len(climbs))
        if use_ascents:
            few = pm.HalfNormal("few_ascents_spread", 1)
            unknown_spread = pm.HalfNormal("unknown_spread", 1)
            counted = climbs["ascents"].notna().to_numpy()
            per_ascent = 1 / climbs["ascents"].fillna(1).clip(lower=1).to_numpy()
            extra = pt.switch(counted, few**2 * per_ascent, unknown_spread**2)
            variance = variance + extra
            effect = _with_reference(
                "ascent_effect", "ascent_group", groups, REFERENCE_ASCENTS, 1.0
            )
            offset = effect[climbs["ascent_group"].cat.codes.to_numpy()]
        climb_error = pm.Normal("climb_error", 0, 1, shape=len(climbs)) * pt.sqrt(variance)
        difficulty = grade_step * (grade - REFERENCE_GRADE) + offset + climb_error

        sent_before = pm.Normal("sent_before", 0, 1)
        tried_before = pm.Normal("tried_before", 0, 1)

        logit = (
            ability[rows["week"].to_numpy()]
            - difficulty[rows["climb"].to_numpy()]
            + sent_before * rows["sent_before"].to_numpy()
            + tried_before * rows["tried_before"].to_numpy()
        )
        for factor in factors:
            effect_spread = pm.HalfNormal(f"{factor}_spread", 0.5)
            args = (f"{factor}_effect", factor, *levels[factor], effect_spread)
            codes = rows[factor].to_numpy()
            if factor == "angle":
                effect = _with_reference(*args)
            else:
                effect = _around_average(*args, codes)
            logit = logit + effect[codes]
        if good_days:
            session_spread = pm.HalfNormal("session_spread", 0.5)
            session = pm.Normal("session", 0, 1, shape=int(rows["session"].max()) + 1)
            logit = logit + session_spread * session[rows["session"].to_numpy()]

        if save_logit is not None:
            pm.Deterministic("logit", logit[np.flatnonzero(save_logit)])
        log_chance = -rows["sent"].to_numpy() * pt.softplus(-logit)
        log_failures = -rows["failures"].to_numpy() * pt.softplus(logit)
        log_score = log_chance + log_failures
        if held_out is not None:
            pm.Deterministic("held_out_score", log_score[np.flatnonzero(held_out)])
            log_score = log_score[np.flatnonzero(~held_out)]
        pm.Potential("tries", log_score.sum())
        pm.Deterministic("ability_grade", REFERENCE_GRADE + ability / grade_step, dims="week")
    return model


def fit_ability(
    model: pm.Model,
    draws: int = 1000,
    tune: int = 1000,
    chains: int = 4,
    seed: int = 0,
    target_accept: float = 0.97,
    **kwargs,
) -> xr.DataTree:
    with model:
        return pm.sample(
            draws,
            tune=tune,
            chains=chains,
            random_seed=seed,
            nuts_sampler="nutpie",
            target_accept=target_accept,
            **kwargs,
        )


def sampling_problems(fit: xr.DataTree, skip: tuple[str, ...] = ()) -> dict[str, float]:
    """The three checks to pass before reading a fit: R-hat, sample size and divergences.

    `skip` leaves out large per-climb variables, which take a long time to summarize.
    """
    names = [name for name in fit["posterior"].data_vars if name not in skip]
    summary = az.summary(fit, var_names=names, round_to="none")
    return {
        "worst_rhat": float(summary["r_hat"].astype(float).max()),
        "smallest_ess": float(summary[["ess_bulk", "ess_tail"]].astype(float).min().min()),
        "divergences": int(fit["sample_stats"]["diverging"].sum()),
    }


def compare_periods(
    fit: xr.Dataset, periods: dict[str, tuple[str, str]], reference: str
) -> pd.DataFrame:
    """Average ability in grades for each period, and its change from the reference period.

    A period is (first day, day after the last). `chance_lower` is the probability that ability
    was lower than in the reference period.
    """
    weeks = fit["week"].to_index()
    draws = fit["ability_grade"].stack(draw_id=("chain", "draw")).transpose("week", "draw_id")
    means = {
        name: draws.to_numpy()[(weeks >= start) & (weeks < end)].mean(axis=0)
        for name, (start, end) in periods.items()
    }
    table = {}
    for name, mean in means.items():
        change = mean - means[reference]
        low, high = np.percentile(mean, [2.5, 97.5])
        change_low, change_high = np.percentile(change, [2.5, 97.5])
        table[name] = {
            "ability": mean.mean(), "low": low, "high": high,
            "change": change.mean(), "change_low": change_low, "change_high": change_high,
            "chance_lower": (change < 0).mean() if name != reference else np.nan,
        }  # fmt: skip
    return pd.DataFrame(table).T.rename_axis("period")


def effect_table(fit: xr.Dataset, factor: str) -> pd.DataFrame:
    """Each level's effect in percentage points, on a try with a 50% chance at the reference."""
    chance = 100 / (1 + np.exp(-fit[f"{factor}_effect"]))
    low, median, high = (chance - 50).quantile([0.025, 0.5, 0.975], ("chain", "draw")).to_numpy()
    effect = fit[f"{factor}_effect"]
    better = (effect > 0).mean(("chain", "draw")).where((effect != 0).any(("chain", "draw")))
    index = pd.Index(fit[factor].to_numpy(), name=factor)
    return pd.DataFrame(
        {"low": low, "points": median, "high": high, "chance_better": better.to_numpy()},
        index=index,
    )


def predictive_scores(fit: xr.Dataset) -> np.ndarray:
    """Log score of each held-out climb-day, averaging the predicted chance over all draws."""
    draws = fit["held_out_score"].stack(draw_id=("chain", "draw")).transpose(..., "draw_id")
    return logsumexp(draws.to_numpy(), axis=1) - np.log(draws.sizes["draw_id"])
