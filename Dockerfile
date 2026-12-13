# ---- build stage -------------------------------------------------------------
FROM python:3.12-slim AS build
WORKDIR /app
ENV PIP_NO_CACHE_DIR=1
COPY pyproject.toml ./
COPY rag ./rag
ARG EXTRAS="local-models,qdrant"
RUN pip install --prefix=/install ".[${EXTRAS}]"

# ---- runtime stage -----------------------------------------------------------
FROM python:3.12-slim
RUN useradd --create-home --uid 10001 rag
WORKDIR /app
COPY --from=build /install /usr/local
COPY rag ./rag
ENV RAG_DATA_DIR=/data \
    HF_HOME=/data/hf-cache \
    PYTHONUNBUFFERED=1
RUN mkdir -p /data && chown rag:rag /data
USER rag
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/healthz')"
CMD ["python", "-m", "rag.cli", "serve", "--port", "8000", "--workers", "2"]
