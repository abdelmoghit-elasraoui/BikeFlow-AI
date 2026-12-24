# syntax=docker/dockerfile:1
FROM node:20-alpine AS frontend
WORKDIR /build/dashboard
COPY dashboard/package.json dashboard/package-lock.json ./
RUN npm ci
COPY dashboard/ ./
RUN npm run build

FROM ghcr.io/astral-sh/uv:0.11.16 AS uv

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*
RUN groupadd --system bikeflow \
    && useradd --system --gid bikeflow --home-dir /app --shell /usr/sbin/nologin bikeflow
COPY --from=uv /uv /uvx /bin/
WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY src ./src
RUN uv sync --frozen --no-dev
COPY --from=frontend /build/dashboard/dist ./dashboard/dist
RUN mkdir -p /app/data && chown -R bikeflow:bikeflow /app
USER bikeflow
ENV PATH="/app/.venv/bin:$PATH" \
    BIKEFLOW_DATA_DIR=/app/data \
    BIKEFLOW_DASHBOARD_DIR=/app/dashboard/dist
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1
CMD ["bikeflow", "serve", "--version", "v5", "--host", "0.0.0.0", "--port", "8000"]
