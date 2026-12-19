FROM node:24-bookworm-slim AS web
WORKDIR /build
COPY package.json package-lock.json ./
RUN npm ci
COPY web ./web
RUN npm run build

FROM python:3.11-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /uvx /bin/
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-default-groups --extra inference --no-install-project --no-cache
COPY api/__init__.py api/main.py api/compare.py ./api/
COPY --from=web /build/web/dist ./web/dist
COPY config/champion.example.json ./config/champion.example.json
RUN useradd -m -u 1000 app
USER app
ENV PORT=7860 ASR_DEVICE=cpu ASR_THREADS_PER_MODEL=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UV_CACHE_DIR=/home/app/.cache/uv
EXPOSE 7860
CMD ["uv", "run", "--no-sync", "uvicorn", "api.compare:app", "--host", "0.0.0.0", "--port", "7860", "--no-access-log"]
