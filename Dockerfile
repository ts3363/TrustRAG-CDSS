# Multi-stage build for lightweight, production-grade container
FROM python:3.11-slim AS base

# Prevent Python from buffering stdout/stderr and writing pyc files
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8080 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# Install minimal OS dependencies for sentence-transformers / numpy / faiss
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source code, TriC-MedNet package, and data
COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY data/ ./data/
COPY tricmednet/ ./tricmednet/

# Pre-download and cache the sentence-transformers model inside the image
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Run as non-root user for container hardening
RUN useradd --create-home --shell /bin/bash appuser && chown -R appuser:appuser /app
USER appuser

# Expose port (Cloud Run / Render / AWS ECS default is configurable via $PORT)
EXPOSE 8080

# Healthcheck for orchestration
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD curl -f http://localhost:${PORT}/api/health || exit 1

# Start FastAPI via uvicorn
WORKDIR /app/backend
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT}"]
