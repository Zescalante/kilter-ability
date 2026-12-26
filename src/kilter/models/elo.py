"""Elo-style baseline.

My rating and each climb's difficulty are on the same scale, the numeric Font grade. The
chance of an outcome is logistic in the gap between them, and after every climb my rating
moves by k times the surprise. A climb rated equal to me is a coin flip.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from kilter.evaluate import HOLDOUT_START, log_losses, loss_difference, score


@dataclass(frozen=True)
class EloParams:
    start: float  # rating before the first climb
    k: float  # grades moved per unit of surprise; 0 keeps the rating fixed
    slope: float  # how sharply the chance falls per grade


def elo_ratings(
    difficulty: np.ndarray, outcome: np.ndarray, params: EloParams
) -> tuple[np.ndarray, np.ndarray]:
    """Chance given to each climb before seeing its result, and the rating after it."""
    chance = np.empty(len(outcome))
    after = np.empty(len(outcome))
    rating = params.start
    for i, (d, y) in enumerate(zip(difficulty, outcome)):
        chance[i] = expit(params.slope * (rating - d))
        rating += params.k * (y - chance[i])
        after[i] = rating
    return chance, after


def predict_from(rating: float, difficulty: np.ndarray, params: EloParams) -> np.ndarray:
    """Chances for later climbs when the rating is no longer updated."""
    return expit(params.slope * (rating - np.asarray(difficulty, dtype=float)))


def fit_elo(difficulty: np.ndarray, outcome: np.ndarray, moving: bool = True) -> EloParams:
    """Choose the settings that best predict each climb from the ones before it.

    With moving=False the rating never changes, which is a plain logistic curve on grade.
    """

    def unpack(z: np.ndarray) -> EloParams:
        return EloParams(float(z[0]), float(np.exp(z[2])) if moving else 0.0, float(np.exp(z[1])))

    def loss(z: np.ndarray) -> float:
        return log_losses(outcome, elo_ratings(difficulty, outcome, unpack(z))[0]).mean()

    first = [float(np.mean(difficulty)), np.log(0.5)] + ([np.log(0.1)] if moving else [])
    result = minimize(loss, first, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-7})
    return unpack(result.x)


def weekly_ratings(rows: pd.DataFrame, after: np.ndarray) -> pd.Series:
    """Average rating over each week with any climbing.

    The average is steadier than the last value, which dips when a session ends tired.
    """
    return pd.Series(after, index=rows["week"].to_numpy()).groupby(level=0).mean()


@dataclass(frozen=True)
class Forecast:
    """Chances for the climbs after a cutoff, from settings tuned only on those before it."""

    params: EloParams
    test: pd.DataFrame
    outcome: np.ndarray
    chances: dict[str, np.ndarray]


def forecast(rows: pd.DataFrame, outcome: str, start: pd.Timestamp, end=None) -> Forecast:
    """Predict the climbs from start up to end in four ways.

    - "average": the past success rate for every climb.
    - "grade only": a fixed rating, so only the grade matters.
    - "Elo, no updates": the rating as it stood at the cutoff. This is a true forecast.
    - "Elo, updated": the rating keeps learning from each result, so it sees earlier test
      climbs. Compare it only with models that do the same.
    """
    rows = rows if end is None else rows[rows["date"] < end]
    y = rows[outcome].to_numpy(dtype=float)
    difficulty = rows["difficulty"].to_numpy()
    n = int((rows["date"] < start).sum())
    elo = fit_elo(difficulty[:n], y[:n])
    fixed = fit_elo(difficulty[:n], y[:n], moving=False)
    chance, after = elo_ratings(difficulty, y, elo)
    chances = {
        "average": np.full(len(y) - n, y[:n].mean()),
        "grade only": predict_from(fixed.start, difficulty[n:], fixed),
        "Elo, no updates": predict_from(after[n - 1], difficulty[n:], elo),
        "Elo, updated": chance[n:],
    }
    return Forecast(elo, rows.iloc[n:], y[n:], chances)


def score_table(result: Forecast) -> pd.DataFrame:
    """Scores for each way of predicting, with the log loss gap to grade only."""
    reference = result.chances["grade only"]
    session = result.test["date"].to_numpy()
    return pd.DataFrame(
        {
            name: score(result.outcome, chance)
            | {
                f"vs_grade_{k}": v
                for k, v in loss_difference(result.outcome, chance, reference, session).items()
            }
            for name, chance in result.chances.items()
        }
    ).T


def rolling_scores(rows: pd.DataFrame, outcome: str, first: str = "2023-09-16") -> pd.DataFrame:
    """Log loss for each three-month window before the holdout, tuned only on earlier climbs."""
    out = []
    for start in pd.date_range(first, HOLDOUT_START, freq=pd.DateOffset(months=3)):
        end = start + pd.DateOffset(months=3)
        if end > HOLDOUT_START:
            break
        result = forecast(rows, outcome, start, end)
        if len(result.test) == 0:
            continue
        losses = {k: log_losses(result.outcome, c).mean() for k, c in result.chances.items()}
        out.append({"start": start, "climbs": len(result.test), **losses})
    return pd.DataFrame(out)
