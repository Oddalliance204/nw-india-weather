# Google Cloud Run container for NW India 7-Day Multi-Model Weather AI & Live IMD Dashboard
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

# libgomp1 is required by LightGBM & XGBoost on Debian slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml ./
COPY src ./src
COPY configs ./configs
COPY models_artifacts ./models_artifacts
COPY data ./data

RUN pip install --no-cache-dir --prefer-binary -e .

EXPOSE 8080

CMD ["python", "-m", "nw_weather.cloud_server"]
