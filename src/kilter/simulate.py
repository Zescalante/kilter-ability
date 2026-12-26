"""Simulate climbers with known ability for the recovery test.

The simulated climber behaves like me in the ways that could fool the model: picks grades near
their level, goes back to climbs they failed, and moves to climbs with fewer ascents over time.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import xarray as xr

from kilter.features import MODEL_START, add_features
from kilter.grades import FONT
from kilter.models.ability import REFERENCE_GRADE


@dataclass(frozen=True)
class Truth:
    """Effects on the logit scale. Positive ascent effects mean harder than the grade says."""

    grade_step: float = 0.7
    climb_spread: float = 0.7
    few_ascents_spread: float = 1.0
    few_ascents_effect: float = 0.6  # climbs with one to three ascents
    popular_effect: float = -0.4  # climbs with more than 1,000
    sent_before: float = 1.0
    tried_before: float = 0.2
    angle_effect: dict[int, float] = field(
        default_factory=lambda: {30: -0.2, 40: 0.0, 45: -0.1, 50: -0.2, 60: -0.5}
    )


SHAPES = ("drifting", "rising", "rise and dip")


def ability_curve(weeks: int, shape: str, rng: np.random.Generator) -> np.ndarray:
    """Weekly ability on the logit scale: a known shape plus small week-to-week noise."""
    x = np.linspace(0, 1, weeks)
    if shape == "drifting":
        curve = np.zeros(weeks)
    elif shape == "rising":
        curve = 1.5 * x
    elif shape == "rise and dip":
        curve = 1.4 * np.minimum(x / 0.75, 1) - np.clip((x - 0.75) / 0.1, 0, 1)
    else:
        raise ValueError(f"Unknown shape: {shape}")
    return -0.3 + curve + np.cumsum(rng.normal(0, 0.03, weeks))


def simulate_climber(
    shape: str = "rise and dip",
    weeks: int = 227,
    sessions_per_week: float = 1.6,
    climbs_per_session: int = 13,
    truth: Truth | None = None,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.Series]:
    """A log in the same form as the tidy table, and the true weekly ability behind it."""
    truth = truth or Truth()
    rng = np.random.default_rng(seed)
    ability = ability_curve(weeks, shape, rng)
    first_monday = MODEL_START.to_period("W").start_time + pd.Timedelta(weeks=1)
    angles = list(truth.angle_effect)
    catalogue, unsent, sent, log = [], [], [], []

    def new_climb(week: int) -> int:
        # The typical ascent count falls from about 2,000 to about 10.
        ascents = int(np.ceil(10 ** rng.normal(3.3 - 2.3 * week / weeks, 0.9)))
        spread = np.hypot(truth.climb_spread, truth.few_ascents_spread / np.sqrt(ascents))
        offset = truth.few_ascents_effect * (ascents <= 3) + truth.popular_effect * (ascents > 1000)
        level = REFERENCE_GRADE + ability[week] / truth.grade_step
        grade = int(np.clip(round(rng.normal(level - 0.3, 1.8)), 0, len(FONT) - 1))
        hard = truth.grade_step * (grade - REFERENCE_GRADE) + offset + rng.normal(0, spread)
        angle = int(rng.choice(angles))
        catalogue.append((f"climb{len(catalogue)}", grade, ascents, angle, hard))
        return len(catalogue) - 1

    for week in range(weeks):
        days = np.sort(rng.choice(7, min(rng.poisson(sessions_per_week), 7), replace=False))
        for day in days:
            today = set()
            for position in range(rng.poisson(climbs_per_session)):
                choice = rng.random()
                pool = unsent[-60:] if choice < 0.25 else sent if choice < 0.31 else []
                pool = [c for c in pool if c not in today]
                climb = int(rng.choice(pool)) if pool else new_climb(week)
                today.add(climb)
                name, grade, ascents, angle, hard = catalogue[climb]
                logit = ability[week] - hard + truth.angle_effect[angle]
                logit += truth.sent_before * (climb in sent)
                logit += truth.tried_before * (climb in unsent)
                needed, patience = rng.geometric(1 / (1 + np.exp(-logit))), rng.geometric(0.6)
                success = needed <= patience
                if success and climb not in sent:
                    sent.append(climb)
                    if climb in unsent:
                        unsent.remove(climb)
                elif not success and climb not in unsent and climb not in sent:
                    unsent.append(climb)
                date = first_monday + pd.Timedelta(weeks=week, days=int(day))
                log.append(
                    {
                        "date": date,
                        "key": name,
                        "angle": angle,
                        "logged_at": date + pd.Timedelta(hours=19, minutes=5 * position),
                        "sent": success,
                        "tries": min(needed, patience),
                        "own_grade": None,
                        "community_grade": FONT[grade],
                        "maybe_friend": False,
                        "ascents": ascents,
                    }
                )
    days = pd.DataFrame(log).astype(
        {"own_grade": "string", "community_grade": "string", "ascents": "Int64", "tries": "Int64"}
    )
    index = pd.date_range(first_monday, periods=weeks, freq="7D", name="week")
    return add_features(days), pd.Series(ability, index=index, name="ability")


def recovery(fit: xr.DataTree, ability: pd.Series, truth: Truth | None = None) -> dict[str, float]:
    """How well a fit recovers the ability it was simulated from, and the effects around it."""
    truth = truth or Truth()
    posterior = fit["posterior"]
    draws = posterior["ability"].stack(draw_id=("chain", "draw")).to_numpy()
    true = ability.reindex(posterior["week"].to_index()).to_numpy()
    low, high = np.percentile(draws, [2.5, 97.5], axis=1)
    error = draws.mean(axis=1) - true
    third = len(true) // 3
    scores = {
        "weeks_covered": float(np.mean((low <= true) & (true <= high))),
        "typical_error": float(np.sqrt(np.mean(error**2))),
        # An error that grows from the first third to the last is a false trend in ability.
        "false_trend": float(error[-third:].mean() - error[:third].mean()),
    }
    known = {
        "grade_step": (posterior["grade_step"], truth.grade_step),
        "sent_before": (posterior["sent_before"], truth.sent_before),
        "tried_before": (posterior["tried_before"], truth.tried_before),
    }
    angles = truth.angle_effect
    for angle in posterior["angle"].to_numpy():
        if angles[int(angle)] != 0:
            known[f"angle_{angle}"] = (posterior["angle_effect"].sel(angle=angle), angles[angle])
    if "ascent_effect" in posterior:
        effect = posterior["ascent_effect"]
        known["few_ascents"] = (effect.sel(ascent_group="1-3"), truth.few_ascents_effect)
        known["popular"] = (effect.sel(ascent_group="1000+"), truth.popular_effect)
    inside = [
        q[0] <= value <= q[1]
        for d, value in known.values()
        for q in [np.percentile(d, [2.5, 97.5])]
    ]
    return scores | {"effects_covered": sum(inside), "effects": len(inside)}
