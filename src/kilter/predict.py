"""Predictions from the ability model, on the same terms as the baselines.

The model gives a chance per try. A flash is a send on the first try. Sending that day also
depends on how many tries I give a climb, so that is estimated from the log: after a failed try,
I go again with a fixed probability.
"""

from collections.abc import Iterable

import numpy as np
import pandas as pd
from scipy.special import expit, softmax

from kilter.evaluate import log_losses, loss_difference, model_rows, outcome_rows
from kilter.models.ability import (
    SEND_FACTORS,
    ability_data,
    ability_model,
    fit_ability,
    sampling_problems,
)
from kilter.models.elo import forecast

CLIMB = ["date", "key", "angle"]  # identifies a climb-day
LOOSEST_RHAT = 1.03  # a fit above this is redone once with a longer run


def go_again_rate(rows: pd.DataFrame) -> float:
    """How often a failed try is followed by another one the same day."""
    tries = int(rows["tries"].sum())
    return (tries - len(rows)) / (tries - int(rows["sent"].sum()))


def send_chance(per_try: np.ndarray, go_again: float) -> np.ndarray:
    """Chance of sending that day: on the first try, or after any number of failures."""
    return per_try / (1 - (1 - per_try) * go_again)


def as_known_at(days: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    """Later climbs, with only the history that was known at the start of a forecast.

    Without this, a repeat in the forecast window would reveal how an earlier visit in the
    same window went.
    """
    climb = [days["key"], days["angle"]]
    before = days["date"] < start
    sent = (days["sent"] & before).groupby(climb).transform("any")
    tried = before.groupby(climb).transform("sum")
    return days.assign(
        sent_before=days["sent_before"].where(before, sent),
        days_tried_before=days["days_tried_before"].where(before, tried),
    )


def _settled_fit(model, draws: int = 1000, tune: int = 1000, **kwargs) -> tuple:
    """Fit a model. Returns the logits as rows by draws, and the sampler checks.

    A fit whose chains disagree is redone with three times the draws and twice the tuning.
    """
    for longer in (False, True):
        length = (
            {"draws": draws * 3, "tune": tune * 2} if longer else {"draws": draws, "tune": tune}
        )
        fit = fit_ability(model, progressbar=False, **length, **kwargs)
        checks = sampling_problems(fit, skip=("logit", "held_out_score", "climb_error"))
        if checks["worst_rhat"] <= LOOSEST_RHAT:
            break
    logit = fit["posterior"]["logit"].stack(draw_id=("chain", "draw")).transpose(..., "draw_id")
    return logit.to_numpy(), checks


def _fit_and_predict(rows: pd.DataFrame, start: pd.Timestamp, **kwargs) -> tuple:
    """Fit to the climbs before start. Returns the logits of the rest, and the sampler checks."""
    later = (rows["date"] >= start).to_numpy()
    model = ability_model(
        ability_data(rows),
        factors=SEND_FACTORS,
        good_days=True,
        held_out=later,
        save_logit=later,
    )
    return _settled_fit(model, **kwargs)


def _model_climbs(days: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    rows = days[days["in_model"] & (days["date"] < end)]
    return rows.sort_values("logged_at", ignore_index=True, kind="stable")


def forecast_ability(
    days: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, **kwargs
) -> pd.DataFrame:
    """Chances for the climbs from start up to end, using nothing learned after start."""
    rows = as_known_at(_model_climbs(days, end), start)
    logit, checks = _fit_and_predict(rows, start, **kwargs)
    past, future = rows[rows["date"] < start], rows[rows["date"] >= start]
    per_try = expit(logit)
    return future[CLIMB].assign(
        sent=send_chance(per_try, go_again_rate(past)).mean(axis=1),
        flashed=per_try.mean(axis=1),
        **checks,
    )


def update_through(
    logit: np.ndarray, sent: np.ndarray, tries: np.ndarray, go_again: float
) -> pd.DataFrame:
    """Predict climbs one at a time, learning from each result before the next.

    The draws are reweighted by how well they predicted each result, which gives the same answer
    as refitting after every climb while enough draws still count. `effective_draws` says how
    many do.
    """
    log_weight = np.zeros(logit.shape[1])
    out = []
    for row, success, count in zip(logit, sent, tries, strict=True):
        weight, per_try = softmax(log_weight), expit(row)
        out.append(
            {
                "sent": weight @ send_chance(per_try, go_again),
                "flashed": weight @ per_try,
                "effective_draws": 1 / np.sum(weight**2),
            }
        )
        log_weight -= success * np.logaddexp(0, -row) + (count - success) * np.logaddexp(0, row)
    return pd.DataFrame(out)


def next_climb_ability(
    days: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, step: int = 7, **kwargs
) -> pd.DataFrame:
    """Chances for each climb from start up to end, knowing every result before it.

    The model is refitted every `step` days and updated climb by climb in between.
    """
    out = []
    for block in pd.date_range(start, end, freq=f"{step}D", inclusive="left"):
        rows = _model_climbs(days, min(block + pd.Timedelta(days=step), end))
        past, future = rows[rows["date"] < block], rows[rows["date"] >= block]
        if future.empty:
            continue
        logit, checks = _fit_and_predict(rows, block, **kwargs)
        chances = update_through(
            logit,
            future["sent"].to_numpy(int),
            future["tries"].to_numpy(int),
            go_again_rate(past),
        )
        chances.index = future.index
        out.append(future[CLIMB].join(chances).assign(**checks))
        print(block.date(), len(future), round(chances["effective_draws"].min()), flush=True)
    return pd.concat(out, ignore_index=True)


def add_chances(
    test: pd.DataFrame, chances: dict[str, np.ndarray], name: str, model: pd.DataFrame, outcome: str
) -> dict[str, np.ndarray]:
    """Put the model's chances beside the baselines', lined up climb by climb."""
    column = test[CLIMB].merge(model[[*CLIMB, outcome]], how="left", validate="one_to_one")
    if column[outcome].isna().any():
        raise ValueError(f"{name} has no prediction for some climbs")
    return chances | {name: column[outcome].to_numpy()}


def side_by_side(
    days: pd.DataFrame, predictions: pd.DataFrame, outcome: str, name: str
) -> pd.DataFrame:
    """One row per predicted climb: what happened, and every model's chance for it.

    Each window's baselines are tuned only on the climbs before it, like the model.
    """
    rows = outcome_rows(model_rows(days), outcome)
    tables = []
    for start, model in predictions.groupby("start"):
        end = model["date"].max() + pd.Timedelta(days=1)
        baseline = forecast(rows, outcome, start, end)
        chances = add_chances(baseline.test, baseline.chances, name, model, outcome)
        table = pd.DataFrame(chances).assign(actual=baseline.outcome, start=start)
        tables.append(table.assign(session=baseline.test["date"].to_numpy()))
    return pd.concat(tables, ignore_index=True)


def gaps_to(table: pd.DataFrame, reference: str, models: list[str]) -> pd.DataFrame:
    """Log loss of each model minus the reference's. Below zero predicts better."""
    args = (table[reference], table["session"])
    return pd.DataFrame(
        {
            name: {"log_loss": log_losses(table["actual"], table[name]).mean()}
            | loss_difference(table["actual"], table[name], *args)
            for name in models
        }
    ).T.rename_axis("model")


def replicate_by_grade(
    days: pd.DataFrame, seed: int = 0, grades: Iterable[int] = range(6, 19), **kwargs
) -> pd.DataFrame:
    """Does the fitted model produce logs like mine? Sends and flash rate at each grade.

    Simulates every climb-day once per draw and compares each grade's totals with the log's.
    """
    rows = _model_climbs(days, days["date"].max() + pd.Timedelta(days=1))
    everything = np.ones(len(rows), dtype=bool)
    model = ability_model(
        ability_data(rows), factors=SEND_FACTORS, good_days=True, save_logit=everything
    )
    logit, checks = _settled_fit(model, **kwargs)
    per_try = expit(logit)
    rng = np.random.default_rng(seed)
    # One random number per climb-day and draw, so a flash is always also a send.
    luck = rng.random(per_try.shape)
    simulated = {
        "sent": luck < send_chance(per_try, go_again_rate(rows)),
        "flashed": luck < per_try,
    }
    actual = model_rows(rows.assign(community_num=rows["community_num"].fillna(-1)))
    out = []
    for grade in grades:
        at_grade = (rows["community_num"] == grade).fillna(False).to_numpy()
        first = at_grade & (rows["days_tried_before"] == 0).to_numpy()
        for outcome, chosen, scale in (("sent", at_grade, 1), ("flashed", first, first.sum())):
            if not chosen.any():
                continue
            totals = simulated[outcome][chosen].sum(axis=0) / scale
            low, middle, high = np.percentile(totals, [2.5, 50, 97.5])
            real = actual.loc[chosen, outcome].sum() / scale
            out.append(
                {"grade": grade, "outcome": outcome, "climbs": int(chosen.sum()), "actual": real,
                 "low": low, "median": middle, "high": high}
            )  # fmt: skip
    return pd.DataFrame(out).assign(**checks)
