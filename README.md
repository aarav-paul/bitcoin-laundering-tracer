# Bitcoin Laundering Investigation Platform

Ranks suspicious Bitcoin transactions, shows why each was flagged, traces the
money, and warns when the model has gone stale. See
[project-overview.md](project-overview.md) for the plan.

Status: baselines and a first graph model done. See
[docs/baseline-results.md](docs/baseline-results.md) and
[docs/graph-results.md](docs/graph-results.md).

## Setup

Requires [uv](https://docs.astral.sh/uv/). On a Mac, XGBoost also needs
`brew install libomp`.

```sh
uv sync
uv run python -m tracer.download   # about 760 MB, saved to data/raw/
uv run python -m tracer.baselines  # trains and tests the baseline models
uv run python -m tracer.gnn        # trains and tests GraphSAGE
uv run python -m tracer.connections  # real vs. shuffled vs. no links
uv run python -m tracer.hybrid     # adds graph information to XGBoost
uv run python -m tracer.drift      # drift alarm
uv run pytest
```

## Data

[Elliptic++](https://github.com/git-disl/EllipticPlusPlus) by Youssef Elmougy and
Ling Liu ([paper](https://arxiv.org/abs/2306.06108)). The dataset repository
states no license, so this project downloads the data from the authors' link and
does not redistribute it.
