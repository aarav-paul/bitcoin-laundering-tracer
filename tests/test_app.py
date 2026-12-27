"""These need Postgres: set DATABASE_URL, or run `docker compose up -d db`."""

import os
import uuid

import pandas as pd
import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg.conninfo import make_conninfo

from tracer.app.api import MAX_NODES, create_app
from tracer.app.demo import make_demo
from tracer.app.load import is_loaded, load, prepare
from tracer.app.settings import DATABASE_URL
from tracer.app.text import number

# Money flows 1 -> 3, 2 -> 3, 3 -> 4 -> 5 -> 3 (a loop). 100 pays 101 to 180.
LINKS = [(1, 3), (2, 3), (3, 4), (4, 5), (5, 3), *[(100, n) for n in range(101, 181)]]


def frames() -> dict:
    ids = [1, 2, 3, 4, 5, *range(100, 181)]
    count = len(ids)
    txs = pd.DataFrame({
        "txId": ids, "step": [35] * 5 + [43] * (count - 5), "class": [2, 3, 1, 3, 3] + [3] * (count - 5),
        "total_BTC": 1.5, "fees": 0.001, "size": 191.0, "num_input_addresses": 1.0,
        "num_output_addresses": 1.0, "in_txs_degree": 1.0, "out_txs_degree": 1.0,
        "score": [0.2, 0.1, 0.9, 0.5, 0.3] + [1 - i / 100 for i in range(count - 5)],
        "one_to_one": True, "rank": [4, 5, 1, 2, 3] + list(range(1, count - 4)),
        "alert": [False, False, True, True, False] + [False] * (count - 5),
        "sender_earlier_txs": [None, None, 0, 2, None] + [None] * (count - 5),
        "sender_earlier_illicit": None, "sender_earlier_licit": None,
    })
    reasons = pd.DataFrame({
        "txId": [3, 3, 3], "role": "this", "topic": ["anonymized", "size", "fee"],
        "readable": [False, True, True], "contribution": [3.0, -2.0, 1.0], "feature": "x",
        "text": ["hidden", "small", "high fee"]})
    periods = pd.DataFrame({"step": [35, 43], "known_illicit": [1, 0], "caught": [1, 0],
                            "missed": [0.3, 0.9], "limit": 0.7, "alarm": [False, True],
                            "stale": [False, True]})
    return {"transactions": txs, "links": pd.DataFrame(LINKS, columns=["source", "target"]),
            "reasons": reasons, "periods": periods}


@pytest.fixture(scope="module")
def url():
    """A throwaway schema, so tests never touch the app's own tables."""
    schema = f"test_{uuid.uuid4().hex}"
    try:
        db = psycopg.connect(DATABASE_URL, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError as error:
        if os.environ.get("REQUIRE_DATABASE"):
            raise
        pytest.skip(f"Postgres is not running: {error}")
    with db:
        db.execute(f"CREATE SCHEMA {schema}")
        try:
            yield make_conninfo(DATABASE_URL, options=f"-csearch_path={schema}")
        finally:
            db.execute(f"DROP SCHEMA {schema} CASCADE")


@pytest.fixture(scope="module")
def client(url):
    assert not is_loaded(url)
    load(url, prepare(frames()), made_up=False)
    with TestClient(create_app(url)) as client:
        yield client


def test_periods_say_when_the_model_is_stale(client):
    first, second = client.get("/api/periods").json()
    assert (first["stale"], first["transactions"], first["alerts"], first["alerts_illicit"]) == (
        False, 5, 2, 1)
    assert second["stale"]


def test_alerts_are_ranked_and_paged(client):
    got = client.get("/api/alerts?step=35").json()
    assert got["total"] == 2
    assert [a["tx_id"] for a in got["alerts"]] == [3, 4]
    # The strongest reason is anonymized and the next lowered the score.
    assert got["alerts"][0]["top_readable_reason"] == "high fee"
    assert got["alerts"][1]["top_readable_reason"] is None
    assert [a["tx_id"] for a in client.get("/api/alerts?step=35&limit=1&offset=1").json()["alerts"]] == [4]


def test_transaction_has_its_reasons_in_order(client):
    got = client.get("/api/transactions/3").json()
    assert got["transaction"]["label"] == "illicit"
    assert got["transaction"]["size_bytes"] == 191
    assert [r["text"] for r in got["reasons"]] == ["hidden", "small", "high fee"]
    assert client.get("/api/transactions/1").json()["reasons"] == []


def test_flow_follows_money_both_ways(client):
    got = client.get("/api/transactions/4/flow?hops=1").json()
    assert {n["tx_id"]: n["position"] for n in got["nodes"]} == {3: -1, 4: 0, 5: 1}
    assert got["links"] == [{"source": 3, "target": 4}, {"source": 4, "target": 5}]


def test_flow_survives_a_loop(client):
    got = client.get("/api/transactions/3/flow?hops=5").json()
    assert {n["tx_id"] for n in got["nodes"]} == {1, 2, 3, 4, 5}
    assert len(got["links"]) == 5


def test_flow_says_how_much_it_hides(client):
    got = client.get("/api/transactions/100/flow?width=5").json()
    start = next(n for n in got["nodes"] if n["tx_id"] == 100)
    assert start["hidden_out"] == 75
    # Keeps the highest scores.
    assert {n["tx_id"] for n in got["nodes"]} == {100, 101, 102, 103, 104, 105}


def test_flow_never_exceeds_its_limit(client):
    assert len(client.get("/api/transactions/100/flow?width=20&hops=5").json()["nodes"]) <= MAX_NODES + 1


@pytest.mark.parametrize("path, status", [
    ("/api/transactions/999", 404), ("/api/transactions/999/flow", 404), ("/api/alerts?step=1", 404),
    ("/api/alerts", 422), ("/api/alerts?step=35&limit=1000", 422),
    ("/api/transactions/99999999999999999999", 422), ("/api/transactions/1;DROP", 422),
    ("/api/transactions/3/flow?hops=50", 422),
])
def test_bad_requests_are_refused(client, path, status):
    assert client.get(path).status_code == status


def test_api_cannot_write(client):
    with client.app.state.pool.connection() as db:
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
            db.execute("DELETE FROM links")


def test_failed_load_keeps_the_old_data(client, url):
    broken = frames()
    broken["links"] = pd.DataFrame({"source": [1], "target": [12345]})  # no such transaction
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        load(url, prepare(broken), made_up=False)
    assert client.get("/api/transactions/3").status_code == 200


def test_made_up_data_loads_and_is_labelled(url):
    load(url, prepare(make_demo()), made_up=True)
    with TestClient(create_app(url)) as client:
        assert client.get("/api/about").json() == {"made_up": True}
        periods = client.get("/api/periods").json()
        assert [p["step"] for p in periods if p["stale"]] == list(range(43, 50))
        for period in periods:
            alerts = client.get(f"/api/alerts?step={period['step']}&limit=100").json()["alerts"]
            assert len(alerts) == 100
            tx = alerts[0]["tx_id"]
            assert client.get(f"/api/transactions/{tx}").json()["reasons"]
            assert client.get(f"/api/transactions/{tx}/flow").status_code == 200
        assert is_loaded(url)


@pytest.mark.parametrize("value, text", [
    (0.00005355, "0.00005355"), (191.0, "191"), (0.018, "0.018"), (11391.86, "11,392"), (0.0, "0")])
def test_numbers_are_never_scientific(value, text):
    assert number(value) == text


def test_settings_do_not_leak_to_the_next_user_of_a_connection(client):
    client.get("/api/periods")
    with client.app.state.pool.connection() as db:
        assert db.execute("SHOW statement_timeout").fetchone()["statement_timeout"] != "5s"
        assert db.execute("SHOW default_transaction_read_only").fetchone() == {
            "default_transaction_read_only": "off"}


def test_api_recovers_when_the_database_drops_its_connections(client, url):
    assert client.get("/api/periods").status_code == 200
    with client.app.state.pool.connection() as db:
        pid = db.info.backend_pid
    with psycopg.connect(url, autocommit=True) as admin:
        admin.execute("SELECT pg_terminate_backend(%s)", (pid,))
    assert client.get("/api/periods").status_code == 200
