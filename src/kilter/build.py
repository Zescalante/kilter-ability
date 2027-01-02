"""Build data/processed/climb_days.parquet from the raw exports.

Run with: uv run python -m kilter.build
"""

import argparse
from pathlib import Path

import pandas as pd

from kilter.clean import add_climb_stats, combine_logs, to_climb_days
from kilter.features import add_features
from kilter.io import load_aurora, load_boardlib, load_climb_stats


def build(aurora_path: Path, boardlib_path: Path, stats_path: Path) -> pd.DataFrame:
    log = combine_logs(load_aurora(aurora_path), load_boardlib(boardlib_path))
    log = add_climb_stats(log, load_climb_stats(stats_path))
    return add_features(to_climb_days(log))


def summarize(days: pd.DataFrame) -> str:
    model = days[days["in_model"]]
    missing = model.loc[model["community_num"].isna(), "sent"]
    return "\n".join(
        [
            f"{len(days):,} climb-days, {days['date'].min():%Y-%m-%d} to {days['date'].max():%Y-%m-%d}",
            f"  sent: {days['sent'].sum():,}   not sent: {(~days['sent']).sum():,}",
            f"  sessions: {days['date'].nunique():,}",
            f"  possible friends' sends: {days['maybe_friend'].sum()}",
            f"Model period: {len(model):,} climb-days, {model['sent'].mean():.0%} sent",
            f"  no community grade: {missing.sum()} sent, {(~missing).sum()} not sent",
            f"  no ascent count: {model['ascents'].isna().sum()}",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aurora", type=Path, default=Path("data/raw/export-ZachE.json"))
    parser.add_argument("--boardlib", type=Path, default=Path("data/raw/kilter_2026.csv"))
    parser.add_argument("--stats", type=Path, default=Path("data/raw/kilter.db"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/climb_days.parquet"))
    args = parser.parse_args()

    days = build(args.aurora, args.boardlib, args.stats)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    days.to_parquet(args.out, index=False)
    print(summarize(days))


if __name__ == "__main__":
    main()
