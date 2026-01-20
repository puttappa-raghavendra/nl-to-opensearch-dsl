# Multi-stage Dockerfile for edge deployment
# Target: < 150MB container, < 100MB RAM at runtime

# =============================================================================
# Stage 1: Builder - Install dependencies
# =============================================================================
FROM python:3.11-slim as builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install Python dependencies (minimal for runtime)
COPY requirements.txt .

# Install only runtime dependencies (exclude training dependencies)
RUN pip install --no-cache-dir \
    onnxruntime>=1.16.0 \
    transformers>=4.35.0 \
    tokenizers>=0.15.0 \
    fastapi>=0.104.0 \
    "uvicorn[standard]>=0.24.0" \
    pydantic>=2.5.0 \
    pyyaml>=6.0.1

# =============================================================================
# Stage 2: Production - Minimal runtime image
# =============================================================================
FROM python:3.11-slim as production

WORKDIR /app

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy application code
COPY src/ /app/src/
COPY config/ /app/config/

# Create models directory (models mounted or copied separately)
RUN mkdir -p /app/models/onnx/intent /app/models/onnx/ner

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    NLP_CONFIG_DIR=/app/config \
    NLP_MODELS_DIR=/app/models/onnx \
    NLP_HOST=0.0.0.0 \
    NLP_PORT=8080 \
    NLP_WORKERS=1

# Expose port
EXPOSE 8080

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/health')" || exit 1

# Run the server
CMD ["python", "-m", "uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8080"]

# =============================================================================
# Stage 3: Development - Includes training dependencies
# =============================================================================
FROM python:3.11-slim as development

WORKDIR /app

# Install all dependencies including training
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all code
COPY . /app/

ENV PYTHONUNBUFFERED=1 \
    NLP_CONFIG_DIR=/app/config \
    NLP_MODELS_DIR=/app/models/onnx

EXPOSE 8080

CMD ["python", "-m", "uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8080", "--reload"]
