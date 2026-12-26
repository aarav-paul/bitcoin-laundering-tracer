# Bitcoin Laundering Investigation Platform

Ranks suspicious Bitcoin transactions, shows why each was flagged, traces the
money, and warns when the model has gone stale. See
[project-overview.md](project-overview.md) for the plan.

Status: experiments done, the app runs locally and is not deployed yet. Results:
[baselines](docs/baseline-results.md), [graph models](docs/graph-results.md),
[unseen senders](docs/sender-results.md), [drift alarm](docs/drift-results.md),
[retraining](docs/retraining-results.md) and
[the alerts themselves](docs/alert-results.md).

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
uv run python -m tracer.retraining # retraining policies and label delays
uv run python -m tracer.senders    # does it just recognize senders?
uv run python -m tracer.cases      # alerts, reasons and links for the app
uv run pytest
```

## Run the app's backend

Needs Docker with Compose, and the commands above up to `tracer.cases`.

```sh
docker compose up -d --wait db     # Postgres, on port 5433
uv run python -m tracer.app.load   # fills the database
uv run uvicorn tracer.app.api:app --port 8010
```

Then open http://localhost:8010/docs to try it. To use your own Postgres, set
`DATABASE_URL`, for example `postgresql:///tracer`. Loading replaces the app's
four tables: `periods`, `transactions`, `links` and `reasons`.

## Run the web page

Needs [Node](https://nodejs.org) 24 or newer, with the backend above running.

```sh
cd web
npm install
npm run build
npm start        # http://localhost:3010
npm test
```

## Data

[Elliptic++](https://github.com/git-disl/EllipticPlusPlus) by Youssef Elmougy and
Ling Liu ([paper](https://arxiv.org/abs/2306.06108)). The dataset repository
states no license, so this project downloads the data from the authors' link and
does not redistribute it.
