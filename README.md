# Bitcoin Laundering Investigation Platform

Ranks suspicious Bitcoin transactions, shows why each was flagged, traces the
money, and warns when the model has gone stale. See
[project-overview.md](project-overview.md) for the plan.

Status: early development. No results yet.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run python -m tracer.download   # about 760 MB, saved to data/raw/
uv run pytest
```

## Data

[Elliptic++](https://github.com/git-disl/EllipticPlusPlus) by Youssef Elmougy and
Ling Liu ([paper](https://arxiv.org/abs/2306.06108)). The dataset repository
states no license, so this project downloads the data from the authors' link and
does not redistribute it.
