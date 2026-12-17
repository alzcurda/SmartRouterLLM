# ADR-004: Esquema de persistencia, telemetría y retención de contenido

- **Estado:** Aceptada *(confirmada política por defecto: `hash_only` para `public`/`private` y `metadata_only` para `restricted`)*
- **Fecha:** 2026-12-17
- **Fase:** Fase 0 — Investigación y decisiones

## Contexto

Smart Router LLM debe:

1. Registrar de forma estructurada **cada decisión** (señales calculadas, candidatos evaluados, modelo elegido, justificación, resultado, validaciones, coste, latencia, escalados).
2. Llevar contabilidad precisa de costes, cuotas y presupuestos por aplicación, modelo y periodo.
3. Permitir el **bucle de aprendizaje** en Fase 3 (etiquetado bueno/malo, exportación de datasets, *shadow mode* y calibración de latencias/calidades reales).
4. Respetar la **privacidad por diseño**: los prompts pueden contener datos sensibles (`private` o `restricted`), por lo que la retención del contenido debe ser configurable (`full`, `hash_only`, `metadata_only`).
5. Mantenerse ligero (< 200 MB RAM) y sin requerir un servidor de base de datos adicional en el NAS.

## Decisión

Usar **SQLite 3 en modo `WAL`** (`data/smart_router.db`) con acceso asíncrono (`aiosqlite`) y migraciones SQL numeradas (`migrations/0001_init.sql`, etc.). El diseño de tablas es portable a PostgreSQL si el volumen creciera en el futuro.

### Modelo de datos inicial

#### 1. `routing_decisions` (una fila por petición recibida)
| Columna | Tipo | Descripción |
|---|---|---|
| `decision_id` | `TEXT PK` | UUIDv7 ordenable temporalmente |
| `created_at` | `TEXT NOT NULL` | Timestamp ISO-8601 UTC |
| `app` | `TEXT NOT NULL` | Identidad de la aplicación (derivada de la API key o metadato) |
| `tag` | `TEXT` | Etiqueta opcional del caso de uso |
| `requested_model` | `TEXT NOT NULL` | `auto`, alias (`auto-cheap`...) o modelo concreto (*passthrough*) |
| `mode` | `TEXT NOT NULL` | `auto` \| `estimate` \| `confirm` |
| `privacy_level` | `TEXT NOT NULL` | `public` \| `private` \| `restricted` |
| `priority` | `TEXT NOT NULL` | `cost` \| `speed` \| `quality` \| `balanced` |
| `task_type` | `TEXT` | Pista del cliente o inferida por el analizador |
| `policy_version` | `TEXT NOT NULL` | Hash/versión de la política activa (útil para *shadow mode*) |
| `signals_json` | `TEXT NOT NULL` | JSON con señales calculadas (tokens estimados, formato requerido, idioma, presencia de código/tablas, etc.) |
| `candidates_json` | `TEXT NOT NULL` | JSON con lista ordenada de candidatos, descartados (y motivo de regla dura), puntuaciones y estimaciones |
| `selected_model` | `TEXT` | Modelo finalmente utilizado con éxito (o último intentado) |
| `selection_reason` | `TEXT NOT NULL` | Explicación legible en lenguaje natural |
| `status` | `TEXT NOT NULL` | `succeeded` \| `failed` \| `estimated` \| `awaiting_confirmation` \| `rejected_policy` \| `cancelled` |
| `escalation_count` | `INTEGER NOT NULL DEFAULT 0` | Número de escalados/reintentos de modelo |
| `total_input_tokens` | `INTEGER` | Suma de tokens de entrada consumidos en todos los intentos |
| `total_output_tokens` | `INTEGER` | Suma de tokens de salida consumidos en todos los intentos |
| `total_cost_eur` | `REAL NOT NULL DEFAULT 0.0` | Coste acumulado real de la petición |
| `total_latency_ms` | `INTEGER` | Latencia total extremo a extremo |
| `content_retention` | `TEXT NOT NULL` | `full` \| `hash_only` \| `metadata_only` |
| `prompt_sha256` | `TEXT` | Hash SHA-256 del prompt (si `hash_only` o `full`) |
| `prompt_payload_json` | `TEXT` | Mensajes de entrada (solo si `full`, `NULL` en otro caso) |
| `response_payload_json` | `TEXT` | Respuesta final (solo si `full`, `NULL` en otro caso) |

#### 2. `execution_attempts` (una fila por invocación a proveedor)
| Columna | Tipo | Descripción |
|---|---|---|
| `attempt_id` | `TEXT PK` | UUIDv7 |
| `decision_id` | `TEXT NOT NULL FK` | Referencia a `routing_decisions` |
| `attempt_index` | `INTEGER NOT NULL` | `0`, `1`, `2`... |
| `model_id` | `TEXT NOT NULL` | ID del modelo en el registro |
| `provider` | `TEXT NOT NULL` | `ollama`, `openai_compatible`, `anthropic`... |
| `started_at` | `TEXT NOT NULL` | Inicio del intento |
| `finished_at` | `TEXT` | Fin del intento |
| `status` | `TEXT NOT NULL` | `succeeded` \| `provider_error` \| `timeout` \| `rate_limited` \| `validation_failed` \| `cancelled` |
| `http_status` | `INTEGER` | Código HTTP si aplica |
| `error_detail` | `TEXT` | Mensaje de error saneado (sin secretos ni prompts) |
| `validation_passed` | `INTEGER` | `1`, `0` o `NULL` si no aplicó validación |
| `validation_errors_json` | `TEXT` | Detalle de fallos de validación (p. ej. JSON Schema o citas) |
| `input_tokens` | `INTEGER` | Tokens de entrada reportados por el proveedor |
| `output_tokens` | `INTEGER` | Tokens de salida reportados por el proveedor |
| `load_ms` | `INTEGER` | Tiempo de carga de modelo (nativo de Ollama) |
| `prefill_ms` | `INTEGER` | Tiempo de prefill (nativo de Ollama) |
| `decode_ms` | `INTEGER` | Tiempo de decode (nativo de Ollama) |
| `total_ms` | `INTEGER` | Latencia total del intento |
| `cost_eur` | `REAL NOT NULL DEFAULT 0.0` | Coste real del intento |

#### 3. `feedback_labels` (preparada desde el inicio para Fase 3)
| Columna | Tipo | Descripción |
|---|---|---|
| `label_id` | `TEXT PK` | UUIDv7 |
| `decision_id` | `TEXT NOT NULL FK` | Decisión evaluada |
| `attempt_id` | `TEXT FK` | Intento concreto (opcional) |
| `source` | `TEXT NOT NULL` | `human` \| `validator` \| `golden_eval` |
| `verdict` | `TEXT NOT NULL` | `good` \| `bad` \| `acceptable` |
| `score` | `REAL` | Puntuación opcional `0.0–1.0` |
| `notes` | `TEXT` | Comentario opcional |
| `created_at` | `TEXT NOT NULL` | Timestamp UTC |

#### 4. `shadow_evaluations` (para Fase 3 — *shadow mode*)
Almacenará la decisión que habría tomado una política candidata frente a la política en producción, referenciando `decision_id`, para comparar coste/calidad sin impacto en clientes.

### Política de retención y seguridad de logs

- Modos soportados:
  - `metadata_only`: solo métricas, señales, candidatos, coste y latencia (`prompt_sha256`, `prompt_payload_json` y `response_payload_json` quedan en `NULL`).
  - `hash_only`: añade `prompt_sha256` para detectar duplicados o enlazar con *golden sets* externos sin guardar texto en claro.
  - `full`: guarda además mensajes y respuesta (sujeto a TTL/purga configurable en días).
- **Defensa en profundidad:**
  - Las cabeceras de autorización y claves de proveedor nunca entran en el objeto de telemetría.
  - Política por defecto confirmada por el usuario: `public -> hash_only`, `private -> hash_only`, `restricted -> metadata_only`.
- Índices iniciales: `(created_at)`, `(app, created_at)`, `(selected_model, created_at)` y `(decision_id)` en `execution_attempts`, garantizando consultas rápidas de presupuesto diario/mensual.

## Consecuencias

- **Positivas:**
  - Un único fichero SQLite fácil de respaldar y exportar a Parquet/JSONL para entrenamiento en Fase 3.
  - Captura nativa de `load_ms`, `prefill_ms` y `decode_ms` para calibrar automáticamente las estimaciones de Ollama en CPU.
  - Cumple privacidad por diseño desde el primer commit.
- **Negativas:**
  - SQLite admite un único escritor simultáneo; con modo `WAL`, `busy_timeout` y un solo worker FastAPI esto es más que suficiente para cientos de peticiones por minuto en un NAS, pero si el servicio escala a múltiples nodos habrá que migrar a PostgreSQL.
