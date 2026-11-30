# The streaming producer and scorer (fincrime stream-produce, stream-score, stream-parity), the
# investigation service (fincrime serve) and the investigator desk (Streamlit): the project's
# Python 3.12 environment without Spark. Nothing this image runs starts a JVM, so it
# has none and leaves PySpark out of the environment; the Kafka client (confluent-kafka) ships
# librdkafka in its wheel. The broker is the apache/kafka image of docker-compose.yml.
#
# As in the other images, the project is installed in editable mode from /workspace, where
# docker-compose.yml mounts the repository.

FROM ghcr.io/astral-sh/uv:0.13.9 AS uv

FROM debian:bookworm-slim

# LightGBM's wheel links OpenMP (libgomp).
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /usr/local/bin/uv

ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1

WORKDIR /workspace
COPY .python-version pyproject.toml uv.lock ./
RUN uv python install \
    && uv sync --locked --no-install-project --no-install-package pyspark

COPY README.md LICENSE ./
COPY src ./src
RUN uv sync --locked --no-install-package pyspark \
    && /opt/venv/bin/python -c "import fastapi, neo4j, streamlit, uvicorn, fincrime.service" \
    && /opt/venv/bin/python -c "import confluent_kafka, lightgbm, igraph, fincrime.stream_kafka; \
print('confluent-kafka', confluent_kafka.version(), 'librdkafka', confluent_kafka.libversion()[0])"

# MLflow and Matplotlib keep caches under $HOME. It is world-writable because docker-compose.yml
# can run the container under the host's uid (FINCRIME_UID).
RUN mkdir -p /home/fincrime && chmod 1777 /home/fincrime

ENV PATH=/opt/venv/bin:$PATH \
    HOME=/home/fincrime \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_NO_SYNC=1

CMD ["fincrime", "--help"]
