"""Read-only API for the investigator app.

    uv run uvicorn tracer.app.api:app --port 8010      # docs at /docs

An alert is a lead for review, not proof of a crime.
"""

from collections.abc import Iterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request
from psycopg import Connection
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from tracer.app.settings import DATABASE_URL

MAX_NODES = 60

# Follow links one step from a set of transactions, keeping the highest-scoring
# few for each and counting the rest. {near} is the side we already have.
FOLLOW = """
SELECT source, target, others FROM (
    SELECT l.source, l.target, l.{far} AS found,
           count(*) OVER (PARTITION BY l.{near}) AS others,
           row_number() OVER (PARTITION BY l.{near} ORDER BY t.score DESC, t.tx_id) AS place
    FROM links l JOIN transactions t ON t.tx_id = l.{far}
    WHERE l.{near} = ANY(%s)
) ranked WHERE place <= %s ORDER BY place, source, target
"""


def only_read(db: Connection) -> None:
    # Applied to each transaction, because hosted databases can share one
    # connection between users and session settings would leak to them.
    db.read_only = True


def database(request: Request) -> Iterator[Connection]:
    with request.app.state.pool.connection() as db:
        db.execute("SET LOCAL statement_timeout = '5s'")
        yield db


Database = Annotated[Connection, Depends(database)]
BIGGEST = 2**31 - 1  # larger numbers would overflow the database's integer type
TxId = Annotated[int, Path(ge=0, le=BIGGEST)]


def follow(db: Connection, start: int, direction: str, hops: int, width: int,
           room: int) -> tuple[dict[int, int], set[tuple[int, int]], dict[int, int]]:
    """Trace money back to its senders ("in") or on to its receivers ("out").

    Returns how far away each transaction is, the links, and how many further
    links each transaction has that are not shown.
    """
    near, far = ("target", "source") if direction == "in" else ("source", "target")
    query = FOLLOW.format(near=near, far=far)
    distance, links, hidden, frontier = {start: 0}, set(), {}, [start]
    for hop in range(1, hops + 1):
        following = []
        for link in db.execute(query, (frontier, width)).fetchall():
            here, there = link[near], link[far]
            hidden.setdefault(here, link["others"])
            if there not in distance:
                if len(distance) > room:
                    continue
                distance[there] = hop
                following.append(there)
            links.add((link["source"], link["target"]))
            hidden[here] -= 1
        if not following:
            break
        frontier = following
    return distance, links, {tx: count for tx, count in hidden.items() if count}


def create_app(url: str = DATABASE_URL) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # A sleeping database drops its connections, so each is checked before use.
        with ConnectionPool(url, min_size=0, max_size=5, configure=only_read,
                            check=ConnectionPool.check_connection,
                            kwargs={"row_factory": dict_row, "prepare_threshold": None}) as pool:
            app.state.pool = pool
            yield

    app = FastAPI(title="Bitcoin Laundering Investigation Platform", lifespan=lifespan,
                  description="Alerts are leads for review, not proof of a crime.")

    @app.get("/api/health")
    def health(db: Database) -> dict:
        db.execute("SELECT 1 FROM periods LIMIT 1")
        return {"status": "ok"}

    @app.get("/api/about")
    def about(db: Database) -> dict:
        """Say whether the data is real or made up."""
        return db.execute("SELECT made_up FROM about").fetchone()

    @app.get("/api/periods")
    def periods(db: Database) -> list[dict]:
        """List the time steps, and whether the model can still be trusted in each."""
        return db.execute("""
            SELECT p.*, count(*) AS transactions, count(*) FILTER (WHERE t.alert) AS alerts,
                   count(*) FILTER (WHERE t.alert AND t.label = 'illicit') AS alerts_illicit,
                   count(*) FILTER (WHERE t.alert AND t.label = 'unknown') AS alerts_unknown
            FROM periods p JOIN transactions t USING (step) GROUP BY p.step ORDER BY p.step
        """).fetchall()

    @app.get("/api/alerts")
    def alerts(db: Database, step: Annotated[int, Query(ge=1, le=BIGGEST)],
               limit: Annotated[int, Query(ge=1, le=100)] = 25,
               offset: Annotated[int, Query(ge=0, le=BIGGEST)] = 0) -> dict:
        """List one step's alerts, highest score first."""
        period = db.execute("SELECT * FROM periods WHERE step = %s", (step,)).fetchone()
        if period is None:
            raise HTTPException(404, f"There is no data for step {step}")
        total = db.execute("SELECT count(*) AS n FROM transactions WHERE step = %s AND alert",
                           (step,)).fetchone()["n"]
        found = db.execute("""
            SELECT t.*, r.text AS top_readable_reason
            FROM transactions t LEFT JOIN LATERAL (
                SELECT text FROM reasons
                WHERE tx_id = t.tx_id AND readable AND contribution > 0
                ORDER BY position LIMIT 1
            ) r ON true
            WHERE t.step = %s AND t.alert ORDER BY t.rank LIMIT %s OFFSET %s
        """, (step, limit, offset)).fetchall()
        return {"period": period, "total": total, "alerts": found}

    def find(db: Connection, tx_id: int) -> dict:
        found = db.execute("SELECT * FROM transactions WHERE tx_id = %s", (tx_id,)).fetchone()
        if found is None:
            raise HTTPException(404, f"There is no transaction {tx_id}")
        return found

    @app.get("/api/transactions/{tx_id}")
    def transaction(db: Database, tx_id: TxId) -> dict:
        """Return a transaction, its step's reliability and, for an alert, the reasons."""
        found = find(db, tx_id)
        return {
            "transaction": found,
            "period": db.execute("SELECT * FROM periods WHERE step = %s",
                                 (found["step"],)).fetchone(),
            "reasons": db.execute("""
                SELECT position, role, topic, readable, contribution, text
                FROM reasons WHERE tx_id = %s ORDER BY position
            """, (tx_id,)).fetchall(),
        }

    @app.get("/api/transactions/{tx_id}/flow")
    def flow(db: Database, tx_id: TxId, hops: Annotated[int, Query(ge=1, le=5)] = 3,
             width: Annotated[int, Query(ge=1, le=20)] = 5) -> dict:
        """Trace the money back to its senders and on to its receivers.

        Each transaction shows its `width` highest-scoring links. `hidden_in` and
        `hidden_out` count the links that were left out.
        """
        find(db, tx_id)
        back, links_in, hidden_in = follow(db, tx_id, "in", hops, width, MAX_NODES // 2)
        on, links_out, hidden_out = follow(db, tx_id, "out", hops, width, MAX_NODES // 2)
        nodes = db.execute("SELECT * FROM transactions WHERE tx_id = ANY(%s)",
                           ([*back, *on],)).fetchall()
        for node in nodes:
            tx = node["tx_id"]
            node["position"] = -back[tx] if tx in back else on[tx]  # below 0 paid in
            node["hidden_in"], node["hidden_out"] = hidden_in.get(tx, 0), hidden_out.get(tx, 0)
        return {"start": tx_id, "nodes": sorted(nodes, key=lambda n: (n["position"], n["rank"])),
                "links": [{"source": s, "target": t} for s, t in sorted(links_in | links_out)]}

    return app


app = create_app()
