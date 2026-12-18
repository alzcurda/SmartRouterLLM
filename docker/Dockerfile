# Smart Router LLM — Imagen ligera de producción (< 200 MB RAM en reposo)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Usuario sin privilegios
RUN useradd --create-home --shell /usr/sbin/nologin appuser

COPY pyproject.toml README.md ./
RUN mkdir -p src/smart_router_llm \
    && touch src/smart_router_llm/__init__.py \
    && pip install --upgrade pip hatchling \
    && pip install --no-build-isolation . \
    && rm -rf src

COPY src ./src
RUN pip install --no-deps --no-build-isolation . \
    && mkdir -p /app/config /app/data \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8088

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8088/healthz', timeout=3)"

CMD ["smart-router-llm"]
