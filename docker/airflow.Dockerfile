FROM apache/airflow:2.10.5-python3.12
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.11.16 /uv /uvx /bin/
COPY pyproject.toml uv.lock /opt/bikeflow/
COPY src /opt/bikeflow/src
RUN cd /opt/bikeflow && uv sync --frozen --no-dev && chown -R airflow:root /opt/bikeflow
RUN mkdir -p /app /app/data /app/reports /app/data/mlops && chown -R airflow:root /app
USER airflow
WORKDIR /app
ENV PATH="/opt/bikeflow/.venv/bin:$PATH" BIKEFLOW_DATA_DIR=/app/data
