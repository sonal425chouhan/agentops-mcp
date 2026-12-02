# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    AGENTOPS_DATA_DIR=/data

RUN pip install --no-cache-dir uv==0.13.7

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY examples ./examples
COPY demo ./demo
RUN uv sync --frozen --no-dev

RUN useradd --create-home --uid 10001 agentops && mkdir -p /data && chown agentops /data
USER agentops
VOLUME ["/data"]

# STDIO MCP server by default: run with `docker run -i --rm agentops-toolkit`
ENTRYPOINT ["/app/.venv/bin/agentops-toolkit"]
CMD ["serve"]
