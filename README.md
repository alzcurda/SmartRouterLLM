# Smart Router LLM

Router y gateway ligero de modelos de IA compatible con la API de OpenAI: un único endpoint (`model: "auto"`) que elige automáticamente entre modelos locales (Ollama en CPU) y APIs cloud (Gemini, OpenAI-compatible, etc.) según privacidad, capacidades, coste, latencia y calidad.

## Estado del proyecto

- **Fase 0 — Investigación y decisiones:** completada ([ADRs](docs/decisions/README.md), prototipos YAML y JSON Schema).
- **Fase 1 — MVP determinista:** completada y verificada en producción en DACNAS (`~42 MiB` RAM).
- **Fase 2 — Estimación, costes y cola:** completada (`ModelAwareScheduler`, `estimate/batch`, `mode: confirm`, cuotas y `/v1/router/usage`).
- **Fase 3 — Aprendizaje:** completada:
  - **Etiquetado y exportación:** `POST /v1/router/decisions/{id}/feedback`, `GET /v1/router/decisions` y `GET /v1/router/export` (`JSONL`/`JSON`, preservando retención `hash_only`/`metadata_only`).
  - **Calibración empírica (`POST /v1/router/calibrate`):** calcula velocidades reales `[p10, p50, p90]` de prefill, decode y cold-load en el Intel N150 + suavizado bayesiano de calidad por tarea, y las persiste en SQLite (`model_calibrations`) con recarga automática al arrancar.
  - **Clasificador ligero entrenable (`POST /v1/router/train` + `LearnedScorer`):** regresión logística L2 en Python puro (0 dependencias ML pesadas, artefacto JSON auditable y degradación elegante a heurísticas).
  - ***Shadow mode* (`GET /v1/router/shadow/summary`):** ejecuta una política candidata en paralelo sin afectar producción y mide tasa de acuerdo, delta de coste y delta de latencia.
  - **Evaluación de *golden sets* (`smart-router-eval`):** estima y solicita confirmación explícita del presupuesto antes de ejecutar lotes (`estimate`, `run`, `calibrate`, `train`, `export`). Ver plantilla en [golden_set.example.jsonl](config/golden_set.example.jsonl).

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
