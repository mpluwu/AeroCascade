# One image recipe for every Cascade worker. EXTRAS picks the dependency set as a comma list, for
# example EXTRAS=stream or EXTRAS=ingest,stream, so the kafka-init image does not carry LightGBM.
#
# The build stage holds uv and the build tools; only the finished venv reaches the runtime stage.
FROM python:3.11-slim AS build

ARG EXTRAS=""

# Image Python only: uv must not download its own interpreter, or the venv's python link would point
# at a path missing from the runtime stage. Copy mode because the uv cache is not kept in the image.
ENV UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/local/bin/python3.11 \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

RUN pip install --no-cache-dir --root-user-action=ignore "uv==0.13.7"

WORKDIR /src

# Dependencies come first in their own layer: changing the code then reuses this slow layer, and only
# a change to pyproject.toml or uv.lock reinstalls them. --locked fails on a stale lock instead of
# resolving new versions at build time. --no-editable leaves a real wheel with no link back to /src.
COPY pyproject.toml uv.lock ./
RUN extra_flags=""; \
    for extra in $(printf '%s' "$EXTRAS" | tr ',' ' '); do extra_flags="$extra_flags --extra $extra"; done; \
    uv sync --locked --no-dev --no-editable --no-install-project $extra_flags

COPY README.md ./
COPY src ./src
RUN extra_flags=""; \
    for extra in $(printf '%s' "$EXTRAS" | tr ',' ' '); do extra_flags="$extra_flags --extra $extra"; done; \
    uv sync --locked --no-dev --no-editable $extra_flags


FROM python:3.11-slim AS runtime

# LightGBM needs libgomp at import time, and python:3.11-slim does not have it (project notes).
RUN apt-get update \
    && apt-get install --yes --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 cascade

COPY --from=build /app/.venv /app/.venv
COPY configs /app/configs

# Settings anchors data and reports paths at /app. /app is root's, so without these a worker writing to
# them gets PermissionError, and a named volume mounted there would start out owned by root as well.
RUN mkdir -p /app/data /app/reports && chown cascade /app/data /app/reports

# A wheel in site-packages cannot find configs/ by searching upward, so the path is set explicitly.
ENV PATH=/app/.venv/bin:$PATH \
    CASCADE_CONFIG_FILE=/app/configs/default.yaml

WORKDIR /app
USER cascade
