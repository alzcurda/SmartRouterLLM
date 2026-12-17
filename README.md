# Smart Router LLM

Router y gateway ligero de modelos de IA compatible con la API de OpenAI: un único endpoint (`model: "auto"`) que elige automáticamente entre modelos locales (Ollama en CPU) y APIs cloud (Gemini, OpenAI-compatible, etc.) según privacidad, capacidades, coste, latencia y calidad.

## Estado del proyecto

- **Fase 0 — Investigación y decisiones:** completada ([ADRs](docs/decisions/README.md), prototipos YAML y JSON Schema).
- **Fase 1 — MVP determinista:** completada y verificada en producción en DACNAS (`~42 MiB` RAM).
- **Fase 2 — Estimación, costes y cola:** completada (`ModelAwareScheduler`, `estimate/batch`, `mode: confirm`, cuotas y `/v1/router/usage`).
- **Fase 3 — Aprendizaje:** completada (feedback, exportación JSONL, calibración empírica, `LearnedScorer`, *shadow mode* y CLI `smart-router-eval`).
- **Fase 4 — Producto:** completada:
  - **Panel web mínimo integrado (`/ui`):** resumen de gasto y presupuesto, alertas activas, tabla de decisiones con etiquetado en 1 clic, catálogo/calibración de modelos, probador `estimate` sin coste y gestión de claves API (HTML/CSS/JS puro, 0 dependencias externas).
  - **Claves API multiusuario en SQLite (`/v1/router/keys`):** alta con hash SHA-256, roles `admin`/`client` y revocación inmediata manteniendo la clave maestra de `.env`.
  - **Observabilidad:** alertas (`GET /v1/router/alerts`), detalle de modelos (`GET /v1/router/models/detail`) y métricas Prometheus (`GET /metrics`).
  - **Documentación de integración:** [docs/integration-guide.md](docs/integration-guide.md).

## Inicio rápido

### 1. Configuración inicial

```bash
cp .env.example .env
cp config/models.example.yaml config/models.yaml
cp config/policies.example.yaml config/policies.yaml
```

Edita `.env` (añade `SMART_ROUTER_DEFAULT_API_KEY` y, si activas Gemini, `GEMINI_API_KEY`) y ajusta en `config/models.yaml` los tags reales de Ollama y los precios/modelos cloud verificados.

### 2. Ejecución local (desarrollo)

```bash
python -m venv .venv
.venv/Scripts/activate   # o `source .venv/bin/activate` en Linux/macOS
pip install -e ".[dev]"
smart-router-llm
```

### 3. Despliegue con Docker Compose (CasaOS / servidor Linux)

```bash
docker compose -f docker/docker-compose.yml --env-file .env up -d --build
```

### 4. Ejemplos de petición

**Enrutado automático (`auto`):**

```bash
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $SMART_ROUTER_DEFAULT_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "messages": [{"role": "user", "content": "Resume en 3 puntos qué es DNS."}]
  }'
```

**Datos privados (nunca salen a cloud):**

```bash
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $SMART_ROUTER_DEFAULT_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto-private",
    "messages": [{"role": "user", "content": "Analiza este documento confidencial."}],
    "smart_router": {"privacy": "private"}
  }'
```

**Estimación sin ejecutar (`mode: estimate`):**

```bash
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $SMART_ROUTER_DEFAULT_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "messages": [{"role": "user", "content": "Extrae entidades de este contrato."}],
    "smart_router": {"mode": "estimate"}
  }'
```

## Calidad y tests

```bash
ruff check src tests
mypy src
pytest -v
```

## Documentación

- [AGENTS.md](AGENTS.md) — visión, requisitos y hoja de ruta.
- [docs/decisions/README.md](docs/decisions/README.md) — decisiones de arquitectura (ADRs).
- [docs/schemas/request-metadata.schema.json](docs/schemas/request-metadata.schema.json) — contrato de metadatos de petición y estimación.

## Licencia

Licencia dual: **GNU AGPL-3.0** para uso abierto o **licencia comercial** bajo acuerdo con el titular. Ver [LICENSE.md](LICENSE.md).
