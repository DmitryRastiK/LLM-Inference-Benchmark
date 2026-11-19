FROM python:3.12.16-slim-bookworm@sha256:935c3c5b12357a7e10caa9c1e6ca5692344d97cf229832ef584be2cec9fc03df AS python

FROM python AS build
WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:0.13.7@sha256:96f40d3904aad8d0bd010539001d36c8e2188b981e1334471a90c4a1d93bb490 /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock ./
COPY src/ src/
RUN --mount=type=cache,id=llm-bench-uv,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable --link-mode copy

FROM python
COPY --from=build /app/.venv /app/.venv
RUN useradd --create-home --user-group --uid 10001 bench
USER bench
WORKDIR /home/bench
ENTRYPOINT ["/app/.venv/bin/bench"]
