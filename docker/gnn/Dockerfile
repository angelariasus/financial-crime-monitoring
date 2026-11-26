# PyTorch with CUDA, PyTorch Geometric and the project's Python 3.12 environment, for the graph
# neural network challenger (fincrime gnn-train). The Spark image stays as it is: this one has
# no JVM, and nothing it runs starts Spark.
#
# PyPI's Linux wheel of PyTorch bundles the CUDA runtime it was built with (CUDA 13 for the
# locked version), so the base image needs no CUDA toolkit: the host's NVIDIA driver is mounted
# in by the NVIDIA container runtime (docker-compose.yml reserves the GPU). Blackwell GPUs
# (compute capability 12.0, sm_120) need a build with CUDA 12.8 or later; the build fails if the
# installed wheel has no sm_120 kernels. `fincrime gnn-check` runs a small CUDA operation on the
# GPU at run time.
#
# As in the Spark image, the project is installed in editable mode from /workspace, where
# docker-compose.yml mounts the repository.

FROM ghcr.io/astral-sh/uv:0.13.9 AS uv

FROM debian:bookworm-slim

# LightGBM's wheel links OpenMP (libgomp); the stacked model trains in this image.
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
    && uv sync --locked --group gnn --no-install-project

COPY README.md LICENSE ./
COPY src ./src
RUN uv sync --locked --group gnn \
    && /opt/venv/bin/python -c "import torch, torch_geometric, lightgbm; \
flags = torch._C._cuda_getArchFlags(); \
print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'PyG', torch_geometric.__version__, flags); \
assert torch.version.cuda and int(torch.version.cuda.split('.')[0]) * 10 + int(torch.version.cuda.split('.')[1]) >= 128, torch.version.cuda; \
assert 'sm_120' in flags, flags"

# Torch, Triton and MLflow keep caches under $HOME. It is world-writable because
# docker-compose.yml can run the container under the host's uid (FINCRIME_UID).
RUN mkdir -p /home/fincrime && chmod 1777 /home/fincrime

ENV PATH=/opt/venv/bin:$PATH \
    HOME=/home/fincrime \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_NO_SYNC=1

CMD ["fincrime", "gnn-check"]
