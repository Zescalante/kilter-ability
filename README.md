# Kilter ability

How has my climbing ability changed over six years on the Kilter Board, once you account for which problems I chose to climb?

This project fits a Bayesian model of ability over time to my own logbook (September 2020 to December 2026). It also asks what makes a send more likely, such as wall angle and rest days.

**Status:** the tidy dataset, a first exploration, the Elo baseline, the Bayesian ability model, the send-likelihood factors and the evaluation are done. The write-up is next. The method is in [docs/analysis_plan.md](docs/analysis_plan.md), and the choices behind it are in [docs/decisions.md](docs/decisions.md).

## Setup

Needs [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```

## Data

The raw logbook is private and is not in this repo. A small synthetic sample will live in `data/sample/` so the code can be run without it.

With the two exports and the old app's climb database (`boardlib database kilter data/raw/kilter.db`) in `data/raw/`, this builds one row per climb, angle and day in `data/processed/climb_days.parquet`:

```bash
uv run python -m kilter.build
```

The ability model is slow to fit, so it has its own command. The notebooks read what it saves:

```bash
uv run python -m kilter.fit             # my log, about 20 minutes
uv run python -m kilter.fit --recovery  # simulated climbers, about 50 minutes
uv run python -m kilter.fit --factors   # rest and session position, about 2 hours
uv run python -m kilter.fit --evaluate  # forecasts for the comparison, about 2 hours
uv run python -m kilter.fit --new-climbs  # after a new export: only the fits it changes, about an hour
```
