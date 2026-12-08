# ChurnGuard API image.
#   docker build -t churnguard .
#   docker run --rm -p 8000:8000 churnguard      then open http://127.0.0.1:8000/docs
#
# Two stages: the "builder" installs the packages, then only the result is copied into a clean
# final image. Build tools (uv, caches) never reach the image that runs in production.

# ---- Stage 1: install the packages exactly as uv.lock pins them -------------------------------
FROM python:3.12-slim AS builder

# Copy just the uv program out of uv's official image (same version as on the dev machine).
COPY --from=ghcr.io/astral-sh/uv:0.10.8 /uv /bin/uv

# COMPILE_BYTECODE: pre-compile .py files, so the server starts faster.
# LINK_MODE=copy: real file copies, which the next stage can copy out of this one.
# PYTHON_DOWNLOADS=0: use this image's Python 3.12, never download another one.
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0

WORKDIR /app

# Install the packages first, in their own layer. Docker caches each step, so as long as
# pyproject.toml and uv.lock don't change, a rebuild after a code change skips this slow step.
# --locked: fail if uv.lock is out of date.  --no-dev: no pytest, Jupyter etc.
# --no-install-package nvidia-nccl-cu13: on Linux, XGBoost lists this 200 MB library for
# training across several GPUs. We only predict, on CPU, so it is never used: skip it.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-install-package nvidia-nccl-cu13

# Now our own code, installed into the same environment (.venv).
COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev --no-install-package nvidia-nccl-cu13


# ---- Stage 2: the image that actually runs ---------------------------------------------------
FROM python:3.12-slim

# Run as an ordinary user, not root: if the app were ever exploited, the attacker can't
# change the system inside the container.
RUN useradd --create-home --uid 1000 churnguard

WORKDIR /app

# The installed packages, our code and the saved models. Paths stay the same as in stage 1
# (/app/.venv, /app/src, /app/models), which matters: config.py finds models/ relative to src/.
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src /app/src
COPY models ./models

# PATH: `python` and `uvicorn` now mean the ones inside .venv.
# PYTHONUNBUFFERED: print logs immediately, so `docker logs` and Render show them live.
# PORT: hosting platforms such as Render set their own; 8000 is the default for local runs.
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PORT=8000

USER churnguard
EXPOSE 8000

# Docker calls /health every 30 s and marks the container "unhealthy" if it stops answering.
# (Uses Python's built-in urllib, because the slim image has no curl.)
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)"

# --host 0.0.0.0: accept connections from outside the container (127.0.0.1 would only accept
# connections from inside it). `sh -c` is needed so that ${PORT} gets replaced by its value.
CMD ["sh", "-c", "uvicorn churnguard.api:app --host 0.0.0.0 --port ${PORT}"]
