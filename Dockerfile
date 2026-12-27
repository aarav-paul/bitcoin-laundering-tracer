# The API and the database loader. Leaves out the machine learning packages.
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --group load --no-install-project --no-cache
COPY src src
RUN uv sync --locked --no-dev --group load --no-cache
ENV PATH="/app/.venv/bin:$PATH"
USER nobody
CMD ["uvicorn", "tracer.app.api:app", "--host", "0.0.0.0", "--port", "8010"]
