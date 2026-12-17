# Smart Router LLM

Router y gateway ligero de modelos de IA compatible con la API de OpenAI: un único endpoint (`model: "auto"`) que elige automáticamente entre modelos locales (Ollama en CPU) y APIs cloud (Gemini, OpenAI-compatible, etc.) según privacidad, capacidades, coste, latencia y calidad.

## Estado del proyecto

- **Fase 0 — Investigación y decisiones:** completada ([ADRs](docs/decisions/README.md), prototipos YAML y JSON Schema).
- **Fase 1 — MVP determinista:** completada y verificada en producción en DACNAS (`~42 MiB` RAM).
- **Fase 2 — Estimación, costes y cola:** completada:
  - **Estimación y confirmación:** `POST /v1/router/estimate`, `POST /v1/router/estimate/batch` (presupuesto agregado para lotes de entrenamiento/evaluación), `mode: confirm` (`202 Accepted` con TTL) y `POST /v1/router/confirm/{decision_id}` (`approve`/`cancel` manteniendo reglas duras de privacidad).
  - **Costes, presupuestos y cuotas:** `GET /v1/router/usage` (resumen por periodo, aplicación, modelo, presupuestos restantes y cuotas de suscripción) y exclusión automática por cuota agotada.
  - **Cola con prioridades y agrupación por modelo:** `ModelAwareScheduler` (`interactive` > `normal` > `batch`) con afinidad de modelo caliente en Ollama, protección anti-inanición, cancelación limpia y `GET /v1/router/queue`.
  - **Validación ampliada e inspección:** `max_unknown_ratio` (escalado por exceso de respuestas vacías / `"no consta"`) y `GET /v1/router/decisions/{decision_id}`.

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
