"""Load the app's tables into Postgres.

    uv run python -m tracer.app.load                   # run tracer.cases first
    uv run python -m tracer.app.load --demo            # made-up data
    uv run python -m tracer.app.load --demo-if-empty   # the same, but keeps existing data

The app says so on every page when its data is made up.

This replaces the app's tables in one step, so a failed load leaves the old
data in place. It touches nothing else in the database.
"""

import argparse
import os
from pathlib import Path

import pandas as pd
import psycopg
from psycopg import sql

from tracer.app.demo import make_demo

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://tracer:tracer@localhost:5433/tracer")
DATA = Path(__file__).resolve().parents[3] / "data" / "app"
LABELS = {1: "illicit", 2: "licit", 3: "unknown"}
RENAME = {"txId": "tx_id", "total_BTC": "total_btc", "fees": "fee_btc", "size": "size_bytes",
          "num_input_addresses": "sending_wallets", "num_output_addresses": "receiving_wallets",
          "in_txs_degree": "links_in", "out_txs_degree": "links_out"}
COUNTS = ["size_bytes", "sending_wallets", "receiving_wallets", "links_in", "links_out",
          "sender_earlier_txs", "sender_earlier_illicit", "sender_earlier_licit"]
TABLES = ["periods", "transactions", "links", "reasons"]  # referenced tables first


def prepare(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Rename columns and set types to match schema.sql."""
    txs = frames["transactions"].rename(columns=RENAME)
    txs["label"] = txs.pop("class").map(LABELS)
    txs = txs.astype(dict.fromkeys(COUNTS, "Int64"))  # allows missing values
    reasons = frames["reasons"].rename(columns=RENAME).drop(columns="feature")
    reasons["position"] = reasons.groupby("tx_id").cumcount() + 1  # already sorted by strength
    return {**frames, "transactions": txs, "reasons": reasons}


def load(url: str, frames: dict[str, pd.DataFrame], made_up: bool) -> None:
    with psycopg.connect(url) as db:  # one transaction: all of it or none of it
        db.execute(Path(__file__).with_name("schema.sql").read_text())
        db.execute("INSERT INTO about VALUES (%s)", (made_up,))
        for name in TABLES:
            frame = frames[name]
            copy = sql.SQL("COPY {} ({}) FROM STDIN").format(
                sql.Identifier(name), sql.SQL(", ").join(map(sql.Identifier, frame)))
            rows = frame.astype(object).where(frame.notna(), None)
            with db.cursor().copy(copy) as out:
                for row in rows.itertuples(index=False, name=None):
                    out.write_row(row)
    with psycopg.connect(url, autocommit=True) as db:
        db.execute("ANALYZE periods, transactions, links, reasons")


def is_loaded(url: str) -> bool:
    with psycopg.connect(url) as db:
        return db.execute("SELECT to_regclass('about') IS NOT NULL").fetchone()[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Load the app's tables into Postgres")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--demo", action="store_true", help="load made-up data")
    choice.add_argument("--demo-if-empty", action="store_true",
                        help="load made-up data unless the app already has data")
    args = parser.parse_args()
    if args.demo_if_empty and is_loaded(DATABASE_URL):
        print("Kept the data that was already loaded")
        return
    made_up = args.demo or args.demo_if_empty
    if not made_up and not DATA.exists():
        parser.error("there are no results to load. Run tracer.cases first, or use --demo")
    frames = prepare(make_demo() if made_up else
                     {name: pd.read_parquet(DATA / f"{name}.parquet") for name in TABLES})
    load(DATABASE_URL, frames, made_up)
    print("Loaded made-up example data" if made_up else "Loaded the Elliptic++ results")
    for name in TABLES:
        print(f"{name}: {len(frames[name]):,} rows")


if __name__ == "__main__":
    main()
