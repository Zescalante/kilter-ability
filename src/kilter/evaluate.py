"""Holdout scores and calibration, shared by every model."""

import numpy as np
import pandas as pd

# The three months kept for the evaluation, up to the last log when it was run. No model is tuned
# on them. Later climbs are never scored, so adding them can't change a result already seen.
HOLDOUT_START = pd.Timestamp("2026-09-16")
HOLDOUT_END = pd.Timestamp("2026-12-16")  # the first day after it

OUTCOMES = ("sent", "flashed")


def model_rows(days: pd.DataFrame) -> pd.DataFrame:
    """Climbs a grade-based model can use, in the order they were climbed.

    A flash is a send on the first try of a climb I had never logged before.
    """
    rows = days[days["in_model"] & days["community_num"].notna()]
    rows = rows.sort_values("logged_at", ignore_index=True)
    return rows.assign(
        difficulty=rows["community_num"].astype(float),
        flashed=rows["sent"] & (rows["tries"] == 1).fillna(False),
        first_time=rows["days_tried_before"] == 0,
    )


def outcome_rows(rows: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """Every climb counts for sends. Only a first encounter can be a flash."""
    if outcome not in OUTCOMES:
        raise ValueError(f"Unknown outcome: {outcome}")
    return rows if outcome == "sent" else rows[rows["first_time"]].reset_index(drop=True)


def log_losses(outcome: np.ndarray, chance: np.ndarray) -> np.ndarray:
    y = np.asarray(outcome, dtype=float)
    p = np.clip(np.asarray(chance, dtype=float), 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def score(outcome: np.ndarray, chance: np.ndarray) -> dict[str, float]:
    """Lower is better for both. Log loss punishes confident mistakes harder."""
    y, p = np.asarray(outcome, dtype=float), np.asarray(chance, dtype=float)
    return {
        "log_loss": float(log_losses(y, p).mean()),
        "brier": float(np.mean((y - p) ** 2)),
        "mean_chance": float(p.mean()),
        "actual_rate": float(y.mean()),
    }


def loss_difference(
    outcome: np.ndarray,
    chance: np.ndarray,
    reference: np.ndarray,
    session: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Mean log loss minus the reference's, with a 95% interval from resampling sessions."""
    gap = log_losses(outcome, chance) - log_losses(outcome, reference)
    return session_interval(gap, session, n_boot, seed)


def session_interval(
    gap: np.ndarray, session: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> dict[str, float]:
    """Mean of a per-climb gap, with a 95% interval from resampling whole sessions."""
    totals = pd.Series(gap).groupby(np.asarray(session)).agg(["sum", "size"]).to_numpy()
    pick = np.random.default_rng(seed).integers(len(totals), size=(n_boot, len(totals)))
    sums = totals[pick].sum(axis=1)
    low, high = np.percentile(sums[:, 0] / sums[:, 1], [2.5, 97.5])
    return {"difference": float(gap.mean()), "low": float(low), "high": float(high)}


def compare_scores(scores: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Total log score of each model against a reference one. Above zero predicts better.

    `scores` has a session column, a fold column, and one column of log scores per model.
    """
    models = scores.columns.drop(["session", "fold"])
    table = {}
    for name in models:
        gap = (scores[name] - scores[reference]).to_numpy()
        interval = session_interval(gap, scores["session"].to_numpy())
        table[name] = {"mean_score": scores[name].mean()} | {
            f"total_{k}": v * len(gap) for k, v in interval.items()
        }
    return pd.DataFrame(table).T.rename_axis("model")


def calibration(outcome: np.ndarray, chance: np.ndarray, bins: int = 5) -> pd.DataFrame:
    """Predicted against actual rate, in groups of equal size by predicted chance."""
    table = pd.DataFrame({"actual": np.asarray(outcome, float), "predicted": chance})
    group = pd.qcut(table["predicted"], bins, labels=False, duplicates="drop")
    out = table.groupby(group).agg(
        climbs=("actual", "size"), predicted=("predicted", "mean"), actual=("actual", "mean")
    )
    return out.reset_index(drop=True)
