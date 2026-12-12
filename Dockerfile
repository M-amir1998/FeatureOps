# syntax=docker/dockerfile:1
#
# FeatureOps API image (optional; the core needs no Docker).
#
# Status: written, NOT built. The Docker daemon was not running on the dev
# host. Build and smoke test: `uv run python scripts/ci.py --stage image`
# (see docs/deployment.md).
#
# - Multi-stage: dependencies are installed from uv.lock (frozen) into
#   /opt/venv in a build stage. The runtime image gets only the venv, the
#   feature repo and one config.
# - Runs as an unprivileged user (uid 10001). Data lives in the /data volume.
# - No data, models or secrets are baked in. The API token comes from the
#   environment at run time.
# - For reproducible rebuilds, pin the base images by digest in your registry.

ARG PYTHON_IMAGE=python:3.12.13-slim-trixie
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.11.21

FROM ${UV_IMAGE} AS uv

FROM ${PYTHON_IMAGE} AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /src
# Dependencies first, so this layer is reused when only the source changes.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

FROM ${PYTHON_IMAGE} AS runtime
RUN groupadd --system --gid 10001 featureops \
 && useradd --system --uid 10001 --gid featureops --no-create-home --shell /usr/sbin/nologin featureops \
 && mkdir -p /data \
 && chown featureops:featureops /data
COPY --from=build /opt/venv /opt/venv
COPY feature_repo /app/feature_repo
COPY configs/docker.yaml /app/configs/docker.yaml
ENV PATH=/opt/venv/bin:$PATH \
    FEATUREOPS_CONFIG=/app/configs/docker.yaml \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2
WORKDIR /app
USER featureops
VOLUME ["/data"]
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import urllib.request as u, sys; sys.exit(0 if u.urlopen('http://127.0.0.1:8765/healthz', timeout=3).status == 200 else 1)"]
ENTRYPOINT ["featureops"]
# Binding 0.0.0.0 inside the container needs FEATUREOPS_API_TOKEN (serve refuses
# a non-loopback bind without a token). Publish the port on 127.0.0.1 only.
CMD ["serve", "--host", "0.0.0.0"]
