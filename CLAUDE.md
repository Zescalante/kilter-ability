# Kilter ability

A portfolio data science project on Zach's Kilter Board logbook. Zach steers and Claude builds.

Read `docs/analysis_plan.md` before starting work. It defines the questions, the models, the data rules and the milestones. `docs/decisions.md` records what has been settled and why.

## Privacy

This repo is meant to be public. Treat every commit as published.

- Never commit anything from `data/raw/` or `data/processed/`, and never force-add an ignored file.
- Never put logbook comments, other people's names, account details or logins in code, tests, docs, notebooks or commit messages.
- Test data is synthetic. Do not copy real rows into tests or `data/sample/`.
- Clear notebook outputs that show individual log rows before committing. Aggregate tables and figures are fine.

## How we work

- Ask Zach before changing the question, the model or the scope.
- One milestone per pull request, on a branch. Zach reviews and merges.
- When a modeling or cleaning choice is made, add a line to `docs/decisions.md`. If it changes the method, update the plan in the same pull request.
- For figures, show Zach the image before treating it as final.

## Code

- Logic lives in `src/kilter/`. Notebooks import from it and only explore or present.
- Every cleaning rule has a test.
- Every milestone adds tests for its own step, plus at least one that runs it on the output of the earlier steps. Run the whole suite before opening or updating a pull request, and rebuild the dataset if the pipeline changed.
- Files in `data/raw/` are never edited. Everything in `data/processed/` can be rebuilt from them.
- Set and record random seeds for simulation and sampling.
- Before reporting a model result, check R-hat, effective sample size and divergences, and report any problem along with the result.
- Describe effects such as rest days as associations, not causes.

## Commands

```bash
uv sync            # install
uv run python -m kilter.build  # rebuild the tidy dataset
uv run python -m kilter.fit    # refit the ability model (add --recovery for the test)
uv run pytest      # tests
uv run ruff check  # lint
```
