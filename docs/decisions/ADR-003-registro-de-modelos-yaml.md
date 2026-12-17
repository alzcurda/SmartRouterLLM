# ADR-003: Formato declarativo del registro de modelos y políticas (YAML)

- **Estado:** Aceptada
- **Fecha:** 2026-12-17
- **Fase:** Fase 0 — Investigación y decisiones

## Contexto

Uno de los pilares de `AGENTS.md` es que **añadir un modelo nuevo consista únicamente en añadir un bloque YAML** (y configurar su credencial por variable de entorno), sin modificar código. Además:

- No deben almacenarse secretos ni claves en los ficheros YAML.
- Ningún dato de precio, velocidad o nombre de modelo no verificado puede inventarse: debe quedar explícitamente marcado como `unverified` hasta ser confirmado o medido.
- El sistema necesita modelar costes heterogéneos (`free_local`, `per_token`, `subscription_quota`) y rendimiento desglosado (**prefill** vs **decode** + **carga en frío** para modelos locales en CPU).

## Decisión

Separar la configuración en **dos ficheros YAML** validados al arranque con Pydantic v2 (con opción de recarga controlada en caliente en fases posteriores):

1. **`config/models.yaml` (catálogo de modelos):** describe *qué modelos existen*, cómo se conectan, cuánto cuestan, qué capacidades tienen, cuál es su perfil de rendimiento/calidad y qué niveles de privacidad aceptan.
2. **`config/policies.yaml` (políticas de enrutado):** describe *cómo se decide*: alias virtuales (`auto`, `auto-cheap`, `auto-fast`, `auto-best`, `auto-private`), pesos de scoring por prioridad, presupuestos globales y por app, umbrales de confirmación, reglas de escalado y retención de logs.

Esta separación permite cambiar presupuestos o reglas de escalado sin tocar el catálogo de modelos, y viceversa.

### Estructura del registro de modelos (`models.yaml`)

Cada entrada bajo `models:` contiene:

- `id`: identificador único estable en Smart Router LLM (p. ej. `ollama-qwen-4b`, `gemini-flash`).
- `enabled`: booleano para activar/desactivar sin borrar la definición.
- `provider`: `ollama` | `openai_compatible` | `anthropic`.
- `provider_model`: nombre exacto del modelo esperado por el proveedor (p. ej. `qwen2.5:3b` o el nombre real de API).
- `endpoint`: URL base del proveedor.
- `auth`:
  - `type`: `none` | `bearer_env` | `anthropic_key_env` | `header_env`.
  - `env_var`: nombre de la variable de entorno (nunca el secreto literal).
- `cost`:
  - `type`: `free_local` | `per_token` | `subscription_quota`.
  - `currency`: `EUR` | `USD` (el motor convierte internamente a la moneda base configurada, p. ej. `EUR`, usando un tipo de cambio explícito y configurable en `policies.yaml`).
  - `input_per_1m_tokens`, `output_per_1m_tokens` (para `per_token`).
  - `quota` (para `subscription_quota`): `unit` (`requests` | `tokens`), `limit`, `reset_window` (`daily` | `monthly` | `rolling_hours`), `reset_hours`.
  - `verification_status`: `verified` | `unverified` (y opcionalmente `verified_at`, `source`).
- `privacy`:
  - `allowed_levels`: lista de subconjuntos de `["public", "private", "restricted"]`.
  - **Regla de seguridad por defecto:** si se omite en un modelo `cloud` (`per_token`/`subscription_quota`), el validador solo permite `["public"]`. Un modelo `free_local` permite por defecto `["public", "private", "restricted"]`.
- `capabilities`:
  - `max_context_tokens`, `max_output_tokens`
  - `json_mode`: bool
  - `strict_json_schema`: bool
  - `tool_calling`: bool
  - `streaming`: bool
  - `vision`: bool
  - `strong_languages`: lista de códigos ISO-639-1 (p. ej. `["es", "en"]`).
- `performance`:
  - `prefill_tokens_per_s`: rango `{min, expected, max}` (o valor único expandido con margen de incertidumbre por defecto).
  - `decode_tokens_per_s`: rango `{min, expected, max}`.
  - `base_latency_s`: latencia de red/arranque de petición `{min, expected, max}`.
  - `cold_load_s`: tiempo estimado de carga en memoria en Ollama cuando el modelo no está caliente `{min, expected, max}`.
  - `verification_status`: `measured` | `verified` | `unverified`.
- `quality_profile`:
  - `default`: puntuación `0.0–1.0`.
  - `by_task`: mapa opcional (`extraction`, `summarization`, `reasoning`, `writing`, `code`, `classification`, `general`).
  - `verification_status`: `calibrated` | `manual` | `unverified`.
- `limits`:
  - `max_concurrency`: entero (p. ej. `1` para Ollama en CPU).
  - `requests_per_minute`: opcional.
  - `tokens_per_minute`: opcional.
  - `timeout_s`: timeout por petición (alto para locales, p. ej. `1800` s).

### Regla explícita de datos `unverified`

- Los ficheros de ejemplo (`config/models.example.yaml`) marcan como `verification_status: unverified` cualquier precio, nombre de modelo cloud o velocidad no medida aún en el equipo del usuario.
- Al arrancar, Smart Router LLM emite una advertencia en logs listando los modelos activos con campos `unverified`, y las respuestas de `mode: estimate` incluyen una bandera `contains_unverified_assumptions: true` para no generar falsa sensación de precisión.

## Consecuencias

- **Positivas:**
  - Cumple estrictamente "alta de modelo = bloque YAML sin tocar código".
  - La validación Pydantic al arranque falla rápido (*fail-fast*) ante configuraciones inválidas o inseguras.
  - Prepara el terreno para que las Fases 2 y 3 actualicen o sobrescriban `performance` y `quality_profile` con mediciones reales almacenadas en SQLite sin reescribir manualmente el YAML.
- **Negativas:**
  - El esquema tiene cierta verbosidad; se mitiga proporcionando defaults sensatos y plantillas comentadas en `config/models.example.yaml` y `config/policies.example.yaml`.
