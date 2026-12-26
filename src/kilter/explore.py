"""First-look comparisons: own grades against community grades, and what goes with a send.

These are descriptive. The adjusted send rates are a rough stand-in for the main model.
"""

import numpy as np
import pandas as pd

from kilter.clean import CUTOVER
from kilter.grades import FONT_TO_NUM

# Easier climbs are nearly always sent and harder ones are rare, so neither says much
# about what tips a climb from a fall to a send.
CONTESTED = (FONT_TO_NUM["7a"], FONT_TO_NUM["8a"])  # V6 to V11

REST_BINS = {"1": 1, "2": 2, "3": 3, "4": 4, "5-7": 7, "8-14": 14, "15+": np.inf}
POSITION_BINS = {"1-3": 3, "4-6": 6, "7-9": 9, "10-12": 12, "13-15": 15, "16-20": 20, "21+": np.inf}
ASCENT_BINS = {"1-3": 3, "4-10": 10, "11-30": 30, "31-100": 100, "101-1000": 1000, "1000+": np.inf}
FACTORS = ["grade", "period", "sent_before", "angle", "rest", "position", "ascents"]


def _bin(values: pd.Series, bins: dict[str, float]) -> pd.Series:
    edges = [0, *bins.values()]
    return pd.cut(values.astype("Float64").astype(float), edges, labels=list(bins))


def contested_climbs(days: pd.DataFrame) -> pd.DataFrame:
    """Model-period climbs at V6 to V11, with each factor as a category.

    The very first session in the log has no rest gap, so it is left out.
    """
    rows = days[days["in_model"] & days["community_num"].between(*CONTESTED).fillna(False)]
    first_logged = days.groupby(["key", "angle"])["date"].transform("min")
    date = rows["date"]
    half = date.dt.year.astype(str) + " H" + ((date.dt.month > 6) + 1).astype(str)
    # The app changed partway through a half-year, so split it there to keep the two apart.
    half = half.mask(half == "2026 H1", np.where(date < CUTOVER, "2026 Jan-Mar", "2026 Apr-Jun"))
    order = sorted(half.unique(), key=lambda p: date[half == p].min())
    angle = rows["angle"].clip(lower=30)
    return pd.DataFrame(
        {
            "date": date,
            "sent": rows["sent"].astype(float),
            "grade": rows["community_num"].astype(int),
            "period": pd.Categorical(half, order),
            "sent_before": rows["sent_before"],
            "tried_before": rows["days_tried_before"].clip(upper=3),
            "old_app_climb": first_logged.loc[rows.index] < CUTOVER,
            "angle": angle.astype(str).where(angle > 30, "20-30"),
            "rest": _bin(rows["days_since_session"], REST_BINS),
            "position": _bin(rows["session_position"], POSITION_BINS),
            "ascents": _bin(rows["ascents"], ASCENT_BINS)
            .cat.add_categories("unknown")
            .fillna("unknown"),
        }
    ).dropna(ignore_index=True)


def adjusted_rates(
    climbs: pd.DataFrame, factors: list[str] = FACTORS, n_boot: int = 1000, seed: int = 0
) -> pd.DataFrame:
    """Send rate at each level of each factor, holding the other factors at their usual mix.

    Fits one linear regression with every factor as a category. Climbs from the same session
    are not independent, so the 95% intervals resample whole sessions.
    """
    blocks = [pd.get_dummies(climbs[f]).astype(float) for f in factors]
    blocks = [b.loc[:, b.any()] for b in blocks]
    names = [(f, level) for f, block in zip(factors, blocks) for level in block.columns]
    slices, start = [], 0
    for block in blocks:
        slices.append(slice(start, start + block.shape[1]))
        start += block.shape[1]
    x = np.hstack([b.to_numpy() for b in blocks])
    y = climbs["sent"].to_numpy()
    session = pd.factorize(climbs["date"])[0]
    n_sessions = session.max() + 1

    # Sums per session, so that each resample only has to add them up.
    xx = np.zeros((n_sessions, x.shape[1], x.shape[1]))
    xy = np.zeros((n_sessions, x.shape[1]))
    np.add.at(xx, session, x[:, :, None] * x[:, None, :])
    np.add.at(xy, session, x * y[:, None])

    def rates(weights: np.ndarray) -> np.ndarray:
        gram, moment = np.tensordot(weights, xx, 1), weights @ xy
        coef = np.linalg.lstsq(gram, moment, rcond=1e-10)[0]
        counts = np.diag(gram)
        out = np.full(len(coef), np.nan)
        for s in slices:
            total = counts[s].sum()
            out[s] = moment[s].sum() / total + coef[s] - counts[s] @ coef[s] / total
        out[counts == 0] = np.nan
        return out

    rng = np.random.default_rng(seed)
    even = np.full(n_sessions, 1 / n_sessions)
    boot = np.array([rates(rng.multinomial(n_sessions, even)) for _ in range(n_boot)])
    low, high = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    counts = x.sum(axis=0)
    return pd.DataFrame(
        {
            "factor": [n[0] for n in names],
            "level": [str(n[1]) for n in names],
            "climbs": counts.astype(int),
            "raw": (x.T @ y) / counts,
            "adjusted": rates(np.ones(n_sessions)),
            "low": low,
            "high": high,
        }
    )


def app_switch_check(climbs: pd.DataFrame, since: str = "2025-07-01", **kwargs) -> pd.DataFrame:
    """Adjusted send rates just before and after the app changed, for three sets of climbs.

    Climbs first logged in the old app are the useful set. My old-app grades for them agree
    with today's community grade, so regrading can't explain a drop on those.
    """
    recent = climbs[climbs["date"] >= since]
    recent = recent.assign(app=np.where(recent["date"] < CUTOVER, "old app", "new app"))
    first_try = recent["tried_before"] == 0
    base = ["grade", "angle", "rest", "position", "ascents"]
    history = ["tried_before", "sent_before"]
    sets = {
        "all climbs": (recent, base + history),
        "first time on the climb": (recent[first_try], base),
        "back on an old-app climb": (recent[recent["old_app_climb"] & ~first_try], base + history),
    }
    out = []
    for name, (rows, factors) in sets.items():
        rates = adjusted_rates(rows.reset_index(drop=True), [*factors, "app"], **kwargs)
        out.append(rates[rates["factor"] == "app"].assign(climbs_used=name))
    table = pd.concat(out, ignore_index=True).drop(columns="factor")
    return table.rename(columns={"level": "app"}).set_index(["climbs_used", "app"])


def app_grade_check(days: pd.DataFrame) -> pd.DataFrame:
    """New app's community grade minus the old app's, for the same climbs at the same angle.

    The old app's average is rounded to a grade first, as the app did. Positive means the new
    app grades higher.
    """
    climbs = days[~days["grade_filled"]].drop_duplicates(["key", "angle"])
    climbs = climbs.dropna(subset=["community_num", "average_num"])
    change = (climbs["community_num"] - climbs["average_num"].round()).astype(float)
    group = np.where(climbs["date"] < CUTOVER, "first logged in the old app", "in the new app")
    return change.groupby(group).agg(
        climbs="size",
        same=lambda c: (c == 0).mean(),
        lower=lambda c: (c < 0).mean(),
        higher=lambda c: (c > 0).mean(),
        mean_change="mean",
    )


def ascents_by_period(days: pd.DataFrame) -> pd.DataFrame:
    """How well-travelled the climbs I tried for the first time were, by half-year."""
    first = days[(days["days_tried_before"] == 0) & days["ascents"].notna()]
    ascents = first["ascents"].astype(float)
    half = first["date"].dt.year.astype(str) + " H" + ((first["date"].dt.month > 6) + 1).astype(str)
    table = ascents.groupby(half).quantile([0.25, 0.5, 0.75]).unstack()
    table.columns = ["low", "median", "high"]
    return table.assign(climbs=ascents.groupby(half).size()).rename_axis("period").reset_index()


def grade_differences(days: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Own grade minus community grade per year, in Font grades, for sends I graded.

    Positive means I called climbs harder than the community does.
    """
    rows = days[days["sent"] & ~days["maybe_friend"]].dropna(subset=["own_num", "community_num"])
    diff = (rows["own_num"] - rows["community_num"]).astype(float)
    rng = np.random.default_rng(seed)
    out = []
    for year, d in diff.groupby(rows["date"].dt.year):
        sessions = d.groupby(rows.loc[d.index, "date"]).agg(["sum", "size"]).to_numpy()
        pick = rng.integers(len(sessions), size=(n_boot, len(sessions)))
        totals = sessions[pick].sum(axis=1)
        low, high = np.percentile(totals[:, 0] / totals[:, 1], [2.5, 97.5])
        out.append(
            {
                "year": year,
                "sends": len(d),
                "mean_diff": d.mean(),
                "low": low,
                "high": high,
                "lower": (d < 0).mean(),
                "same": (d == 0).mean(),
                "higher": (d > 0).mean(),
            }
        )
    return pd.DataFrame(out)
