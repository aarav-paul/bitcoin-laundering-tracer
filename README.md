# Bitcoin Laundering Investigation Platform

Ranks suspicious Bitcoin transactions, shows why each was flagged, traces the
money, and warns when the model can no longer be trusted.

**[Try the live demo](https://bitcoin-laundering-tracer.vercel.app)** (made-up data)

![The app: alerts on the left, one alert's money trail and reasons on the right](docs/demo.png)

## What I found

The question: when does following the money beat looking at each transaction alone,
and can the system tell when it is no longer reliable? Models trained on steps 1-34
of [Elliptic++](#data) and were tested on steps 35-49, with no future data. A step
is about two weeks.

- **Following the money helps a little.** Adding averages of linked transactions to
  XGBoost raised PR-AUC from 0.802 to 0.814 (+0.012, 95% interval 0.002 to 0.029).
  A graph neural network alone did worse than a random forest, 0.738 against 0.793.
  [Details](docs/graph-results.md)
- **Then the model broke.** A dark market shut down at step 43, and the best model's
  F1 fell from 0.91 to 0.03.
- **An alarm can catch that, but only with confirmed cases.** It fired at step 43
  with no false alarms in steps 35-42. Two of the three signals that need no labels
  never fired, and the third gave a false alarm. [Details](docs/drift-results.md)
- **Retraining only helps if labels arrive quickly.** Retraining on the alarm
  recovered 26% of the lost detection with instant labels, and 3.5% when they came
  two steps late. [Details](docs/retraining-results.md)
- **The model mostly finds one shape.** 98% of its confirmed illicit alerts send
  everything from one wallet to one wallet. After step 43, no known illicit
  transaction looks like that. [Details](docs/alert-results.md)

Also: [baselines](docs/baseline-results.md) and
[whether it just recognizes senders](docs/sender-results.md).

## Limits

- An alert is a lead for review, not proof of a crime.
- This is one dataset with one major shift, so the results may not carry over.
- The dataset's original features may leak information between training and test
  periods, according to
  [other researchers](https://dfrws.org/wp-content/uploads/2026/04/DFRWS_USA_2026_Camera_Ready_Paper_65.pdf).
  I didn't rebuild them, so real performance could be lower.
- Most transactions have no label. Of the app's 1,500 real alerts, 1,074 can't be
  checked.
- Many features are anonymized, so about 72% of what drives a score can't be
  explained. The app says so.
- 965 transactions with missing values are left out. None are labeled illicit.
  [Details](docs/data-notes.md)

## How it's built

Python, XGBoost and PyTorch Geometric for the models; FastAPI and Postgres for the
backend; Next.js for the page; Docker and GitHub Actions to run and test it. The
demo runs on Vercel and Neon.

## Run it yourself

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
