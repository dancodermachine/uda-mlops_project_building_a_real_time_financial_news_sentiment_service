# Task 4: image for the FastAPI sentiment service.
# Dependencies come from poetry.lock, so the image gets exactly the locked versions.
# Documentation: https://docs.docker.com/reference/dockerfile/

# ---------- Stage 1: install dependencies with Poetry ----------
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    POETRY_VERSION=2.5.1 \
    POETRY_NO_INTERACTION=1 \
    POETRY_VIRTUALENVS_IN_PROJECT=1 \
    POETRY_CACHE_DIR=/tmp/poetry-cache

RUN pip install "poetry==${POETRY_VERSION}"

WORKDIR /app

# Only the dependency files first, so this layer is cached until they change
COPY pyproject.toml poetry.lock ./

# --only main: just the API's runtime packages (no pipeline/dev groups)
# --no-root:   install dependencies only, not the project itself
# torch comes from the CPU-only source defined in pyproject.toml
RUN poetry install --only main --no-root \
    && rm -rf "${POETRY_CACHE_DIR}"

# ---------- Stage 2: runtime image (no Poetry, just the virtualenv) ----------
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:${PATH}" \
    HF_HOME=/home/app/.cache/huggingface

WORKDIR /app

# Run as a non-root user
RUN useradd --create-home --uid 1000 app

# Copy the installed dependencies and the application code
COPY --from=builder /app/.venv /app/.venv
COPY --chown=app:app app/ ./app/
USER app

# Port the API listens on. 8000 locally; the ECS task definition sets PORT=80.
ENV PORT=8000
EXPOSE 8000

# The model takes a while to load, so allow a generous start period.
# python:slim has no curl, so the check uses Python's standard library.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/health', timeout=4)" || exit 1

# Start the FastAPI service with uvicorn.
# --app-dir app: main.py imports its helper as `from utils import ...`
# Shell form so ${PORT} is expanded; exec keeps uvicorn as PID 1 (receives stop signals)
CMD ["sh", "-c", "exec uvicorn main:app --app-dir app --host 0.0.0.0 --port ${PORT}"]
