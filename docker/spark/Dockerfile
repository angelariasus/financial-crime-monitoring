# Spark 4.3 on Java 21 with the project's Python 3.12 environment.
#
# The official image ships Ubuntu 22.04's Python 3.10, older than the package targets. Rather
# than replace the system interpreter, uv installs a standalone CPython 3.12 under /opt/python
# and builds the locked environment in /opt/venv. PySpark itself is not installed from PyPI: the
# environment imports the distribution already in $SPARK_HOME, so the JVM and Python sides are
# the same build, and the build fails if that version drifts from the one in uv.lock.
#
# The project is installed in editable mode from /workspace, where docker-compose.yml mounts the
# repository: code changes take effect without rebuilding the image.

ARG SPARK_IMAGE=apache/spark:4.3.0-java21-python3

FROM ghcr.io/astral-sh/uv:0.13.9 AS uv

FROM ${SPARK_IMAGE}

USER root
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
    && site=$(/opt/venv/bin/python -c "import sysconfig; print(sysconfig.get_path('purelib'))") \
    && echo "${SPARK_HOME}/python" > "${site}/spark_distribution.pth" \
    && /opt/venv/bin/python -c "import pyspark, tomllib; \
locked = next(p['version'] for p in tomllib.load(open('uv.lock', 'rb'))['package'] \
              if p['name'] == 'pyspark'); \
assert pyspark.__version__ == locked, (pyspark.__version__, locked)" \
    # LightGBM's wheel links OpenMP (libgomp, shipped by the base image) and igraph its own C
    # core: importing both here fails the build, not the first training run, if one is missing.
    && /opt/venv/bin/python -c "import lightgbm, igraph"

# The base image's spark user has no home directory; Prefect and Spark keep state under $HOME.
# It is world-writable because docker-compose.yml can run the container under the host's uid
# (FINCRIME_UID), so that files written to the mounted data/ belong to the host user on Linux.
RUN mkdir -p /home/spark && chmod 1777 /home/spark

ENV PATH=/opt/venv/bin:$PATH \
    HOME=/home/spark \
    PYSPARK_PYTHON=/opt/venv/bin/python \
    PYSPARK_DRIVER_PYTHON=/opt/venv/bin/python \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_NO_SYNC=1

COPY --chmod=755 docker/spark/entrypoint.sh /usr/local/bin/fincrime-entrypoint
USER spark
ENTRYPOINT ["/usr/bin/tini", "-s", "--", "/usr/local/bin/fincrime-entrypoint"]
CMD ["fincrime", "--help"]
