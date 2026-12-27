# Put the demo online

The public demo shows **made-up data only**. Every deployment runs
`tracer.app.load --demo`, which replaces the app's tables in that database. Never
point it at a database that holds the real results.

Vercel runs the web page and the backend as one project (`vercel.json`). The
backend has no public address; only the web page can call it. Neon runs Postgres.

1. **Neon:** create a project at [neon.com](https://neon.com) in AWS US East
   (N. Virginia), which is close to Vercel's default region. Copy its connection
   string.
2. **Vercel:** at [vercel.com/new](https://vercel.com/new), import this repository
   from GitHub. Leave the root directory as it is.
3. Before deploying, add an environment variable named `DATABASE_URL` with the
   connection string, for the Production environment. Without it the build fails.
   Treat it like a password: never commit or share it.
4. Deploy, then check that the page says "Example data".

Each push to `main` then updates the demo.

## Why these two

Checked in December 2026. Both have free plans, and limits can change.

- **Render** was the first idea, but its [free database](https://render.com/docs/free)
  expires after 30 days, and a free server takes about a minute to wake up.
- **[Neon's free plan](https://neon.com/docs/introduction/plans)** lists no expiry date.
  The database sleeps after 5 idle minutes and wakes in under a second. The limits
  are 1 GB of storage and 5 GB of transfer a month; past the transfer limit, the
  demo stops until the next month.
- **[Vercel's Hobby plan](https://vercel.com/docs/plans/hobby)** is free for
  personal, non-commercial use, and pauses instead of charging at its limits.
  Running two services in one project is a beta feature.
