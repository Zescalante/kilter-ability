# Kilter ability

How has my climbing ability changed over six years on the Kilter Board, once you account for which problems I chose to climb?

This project fits a Bayesian model of ability over time to my own logbook (September 2020 to now). It also asks what makes a send more likely, such as wall angle and rest days.

**Status:** planning is done and no analysis code is written yet. The method is in [docs/analysis_plan.md](docs/analysis_plan.md), and the choices behind it are in [docs/decisions.md](docs/decisions.md).

## Setup

Needs [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Data

The raw logbook is private and is not in this repo. A small synthetic sample will live in `data/sample/` so the code can be run without it.
