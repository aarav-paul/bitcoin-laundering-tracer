DROP TABLE IF EXISTS reasons, links, transactions, periods, about;

CREATE TABLE about (
    made_up boolean NOT NULL  -- true when the data comes from demo.py
);

CREATE TABLE periods (
    step          integer PRIMARY KEY,
    known_illicit integer NOT NULL,
    caught        integer NOT NULL,
    missed        double precision NOT NULL,
    "limit"       double precision NOT NULL,
    alarm         boolean NOT NULL,
    stale         boolean NOT NULL
);

CREATE TABLE transactions (
    tx_id                  bigint PRIMARY KEY,
    step                   integer NOT NULL REFERENCES periods,
    label                  text NOT NULL CHECK (label IN ('illicit', 'licit', 'unknown')),
    total_btc              real NOT NULL,
    fee_btc                real NOT NULL,
    size_bytes             integer NOT NULL,
    sending_wallets        integer NOT NULL,
    receiving_wallets      integer NOT NULL,
    links_in               integer NOT NULL,
    links_out              integer NOT NULL,
    one_to_one             boolean NOT NULL,
    score                  real NOT NULL,
    rank                   integer NOT NULL,
    alert                  boolean NOT NULL,
    -- Only counted for alerts.
    sender_earlier_txs     integer,
    sender_earlier_illicit integer,
    sender_earlier_licit   integer,
    UNIQUE (step, rank)
);

CREATE TABLE links (
    source bigint NOT NULL REFERENCES transactions,
    target bigint NOT NULL REFERENCES transactions,
    PRIMARY KEY (source, target)
);
CREATE INDEX ON links (target);

CREATE TABLE reasons (
    tx_id        bigint NOT NULL REFERENCES transactions,
    position     integer NOT NULL,  -- 1 moved the score the most
    role         text NOT NULL,
    topic        text NOT NULL,
    readable     boolean NOT NULL,
    contribution real NOT NULL,     -- above 0 raised the score, below 0 lowered it
    text         text NOT NULL,
    PRIMARY KEY (tx_id, position)
);
