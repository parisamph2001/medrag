FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends git unzip && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md config.yaml ./
COPY src ./src
COPY scripts ./scripts
RUN pip install --no-cache-dir ".[api]"
RUN ./scripts/download_data.sh && medrag build
ENV MEDRAG_INDEX_DIR=/app/artifacts MEDRAG_BACKEND=extractive
EXPOSE 8000
CMD ["uvicorn", "medrag.api:app", "--host", "0.0.0.0", "--port", "8000"]
