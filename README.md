# Bitcoin Laundering Investigation Platform

Ranks suspicious Bitcoin transactions, shows why each was flagged, traces the
money, and warns when the model has gone stale. See
[project-overview.md](project-overview.md) for the plan.

Status: experiments done, the app runs locally and is not deployed yet. Results:
[baselines](docs/baseline-results.md), [graph models](docs/graph-results.md),
[unseen senders](docs/sender-results.md), [drift alarm](docs/drift-results.md),
[retraining](docs/retraining-results.md) and
[the alerts themselves](docs/alert-results.md).

## Try the app

Needs Docker with Compose.

```sh
docker compose up --build    # then open http://localhost:3010
```

It starts with **made-up example data**, labeled as such on the page. To see the
real results, run the experiments below as far as `tracer.cases`. Then, with the app
still running, load them and refresh the page:

```sh
uv run python -m tracer.app.load
```

They stay loaded until you run `docker compose down -v`.

## Run the experiments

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

## Develop the app

This runs it without Docker, except for the database. The backend:

```sh
docker compose up -d --wait db     # Postgres, on port 5433
uv run python -m tracer.app.load   # fills the database (--demo loads made-up data)
uv run uvicorn tracer.app.api:app --port 8010   # try it at /docs
```

The web page needs [Node](https://nodejs.org) 24 or newer:

```sh
cd web
npm install
npm test
npm run dev      # http://localhost:3010
```

To use your own Postgres, set `DATABASE_URL`, for example `postgresql:///tracer`.
Loading replaces the app's tables: `about`, `periods`, `transactions`, `links` and
`reasons`.

To put it online, see [docs/deploy.md](docs/deploy.md).

## Data

[Elliptic++](https://github.com/git-disl/EllipticPlusPlus) by Youssef Elmougy and
Ling Liu ([paper](https://arxiv.org/abs/2306.06108)). The dataset repository
states no license, so this project downloads the data from the authors' link and
does not redistribute it.
