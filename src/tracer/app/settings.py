import os

# The default is the database started by `docker compose up`.
DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://tracer:tracer@localhost:5433/tracer")
