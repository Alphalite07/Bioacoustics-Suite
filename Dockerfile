FROM node:20-alpine AS frontend-build
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BIOSUITE_PROJECT_DB=/app/data/projects.db \
    BIOSUITE_ALLOW_WEIGHT_DOWNLOAD=0

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt pyproject.toml README.md ./
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.txt
COPY . ./
RUN python -m pip install --no-cache-dir .
COPY --from=frontend-build /app/frontend/dist ./frontend/dist
RUN groupadd --system --gid 10001 biosuite \
    && useradd --system --uid 10001 --gid biosuite --home-dir /app biosuite \
    && mkdir -p /app/data /app/runs /app/benchmarks /app/raw_audio /app/raw_images /app/models /app/behavior_data \
    && chown -R biosuite:biosuite /app/data /app/runs /app/benchmarks /app/raw_audio /app/raw_images /app/models /app/behavior_data

EXPOSE 8000
USER biosuite
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4).read()"]
CMD ["biosuite", "serve", "--host", "0.0.0.0", "--port", "8000"]
