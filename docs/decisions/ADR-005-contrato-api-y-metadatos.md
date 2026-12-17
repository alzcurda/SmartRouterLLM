# ADR-005: Contrato de API OpenAI-compatible, metadatos de enrutado y modos `estimate`/`confirm`

- **Estado:** Aceptada *(API OpenAI-compatible en Fase 1; en producción con API keys el agotamiento de recursos/presupuesto devuelve error claro + log; la estimación y confirmación previa se priorizan para lotes de entrenamiento/calibración y clientes que pidan `mode: estimate`/`confirm`)*
- **Fecha:** 2026-12-17
- **Fase:** Fase 0 — Investigación y decisiones

## Contexto

Los clientes iniciales son aplicaciones propias (workers batch) y, potencialmente, clientes de chat compatibles con OpenAI. Smart Router LLM debe funcionar como un reemplazo directo (*drop-in*) de OpenAI cuando el cliente no quiere conocer detalles internos, y al mismo tiempo ofrecer controles ricos de privacidad, presupuesto, estimación y confirmación a los clientes conscientes del router.

## Decisión

### 1. Endpoints HTTP

**Capa OpenAI-compatible (Fase 1):**
- `POST /v1/chat/completions`: endpoint principal (soporta `stream`, `response_format`, `tools`, `tool_choice`).
- `GET /v1/models`: expone los modelos virtuales (`auto`, `auto-cheap`, `auto-fast`, `auto-best`, `auto-private`) y los modelos concretos habilitados.

**Capa propia de Smart Router LLM (Fase 1–2):**
- `GET /healthz`: estado del servicio y conectividad básica con el registro/SQLite.
- `POST /v1/router/estimate` (Fase 2, equivalente a `POST /v1/chat/completions` con `smart_router.mode = "estimate"`).
- `POST /v1/router/confirm/{decision_id}` (Fase 2, aprobar o elegir un candidato alternativo de una petición pendiente de confirmación).
- `GET /v1/router/usage` (Fase 2, resumen de gasto y tokens por periodo, app y modelo).
- `POST /v1/router/decisions/{decision_id}/feedback` (Fase 3, etiquetado bueno/malo).

*(Endpoints adicionales como `/v1/embeddings` o `/v1/completions` se habilitarán en iteraciones posteriores solo cuando exista necesidad real, manteniendo la arquitectura extensible).*

### 2. Autenticación

- Todas las rutas `/v1/*` requieren `Authorization: Bearer <SMART_ROUTER_API_KEY>`.
- **Fases 1–2 (despliegue sencillo):** una **única clave compartida** (`SMART_ROUTER_API_KEY`, con soporte heredado para `SMART_ROUTER_DEFAULT_API_KEY`) para todos los clientes del entorno. Cada cliente puede seguir enviando opcionalmente `smart_router.app` o `X-SmartRouter-App` para etiquetar su consumo en logs.
- **Fase 4 (multiusuario / multiherramienta):** gestión dinámica de múltiples claves/clientes persistida en **SQLite** (no en YAML).

### 3. Modelos virtuales y modo *passthrough*

- `auto`: aplica la política equilibrada por defecto.
- Alias configurables en `policies.yaml`:
  - `auto-cheap` → `priority: cost`
  - `auto-fast` → `priority: speed`
  - `auto-best` → `priority: quality`
  - `auto-private` → `privacy: private` (fuerza modelos locales/autorizados)
- **Modelo concreto (*passthrough*):** si el cliente solicita explícitamente un `id` del registro (p. ej. `gemini-flash`), se respeta **salvo que viole una regla dura** (por ejemplo, enviar `privacy: private` a un modelo cloud o superar un presupuesto con bloqueo duro), en cuyo caso se devuelve HTTP `403` o `429` con explicación clara.

### 4. Metadatos de enrutado (`smart_router`)

Se aceptan por dos vías (con prioridad del cuerpo sobre cabeceras):

1. **Campo `smart_router` en el cuerpo JSON** (clientes con `extra_body` en SDKs de OpenAI o clientes HTTP propios).
2. **Cabeceras HTTP** (clientes de chat estándar que solo permiten headers personalizados):
   - `X-SmartRouter-App`
   - `X-SmartRouter-Tag`
   - `X-SmartRouter-Privacy` (`public` | `private` | `restricted`)
   - `X-SmartRouter-Priority` (`cost` | `speed` | `quality` | `balanced`)
   - `X-SmartRouter-Task-Type` (`extraction` | `summarization` | `reasoning` | `writing` | `code` | `classification` | `general`)
   - `X-SmartRouter-Mode` (`auto` | `estimate` | `confirm`)
   - `X-SmartRouter-Max-Cost-Eur`
   - `X-SmartRouter-Max-Latency-S`
   - `X-SmartRouter-Min-Quality`

El esquema formal está prototipado en [`docs/schemas/request-metadata.schema.json`](../schemas/request-metadata.schema.json).

### 5. Transparencia y explicabilidad en la respuesta

Cada respuesta de `/v1/chat/completions` informa **qué modelo se usó y por qué**:

- **Cabeceras HTTP (siempre presentes, 100 % compatibles con cualquier SDK OpenAI):**
  - `X-SmartRouter-Decision-Id`
  - `X-SmartRouter-Model`
  - `X-SmartRouter-Provider`
  - `X-SmartRouter-Reason` (resumen breve en UTF-8/ASCII seguro)
  - `X-SmartRouter-Escalations`
  - `X-SmartRouter-Cost-Eur`
- **Campo `smart_router` en el JSON de respuesta** (activado por defecto en respuestas no-streaming y configurable por app como `include_response_metadata: false` si un cliente estricto rechaza campos extra): incluye `decision_id`, `selected_model`, `provider`, `reason`, `escalations`, `cost_eur`, `latency_ms` y `validation`.

### 6. Modos `estimate` y `confirm` (Fase 2, contrato diseñado desde Fase 0)

- **`mode: estimate`:** no invoca ningún modelo. Devuelve HTTP `200` con:
  - `decision_id`
  - `recommended_model` y `summary_es` (mensaje legible en español con comparación de opciones, p. ej.: *"Con gemini-flash costará ~0,02–0,04 € y tardará ~3–6 s; con ollama-9b es gratis pero tardará ~9–15 min."*).
  - `options`: tabla ordenada de candidatos elegibles con rangos `{min, expected, max}` de coste y latencia, calidad esperada, puntuación, justificación y bandera `contains_unverified_assumptions`.
  - `rejected`: candidatos descartados por reglas duras y el motivo exacto.
- **`mode: confirm`:**
  - Si la opción recomendada queda por debajo de los umbrales de coste y latencia configurados, ejecuta directamente como `auto`.
  - Si supera un umbral, devuelve HTTP `202 Accepted` con `status: "awaiting_confirmation"`, `decision_id`, `expires_at`, la tabla de `options` (igual que `estimate`) y la acción esperada (`POST /v1/router/confirm/{decision_id}` eligiendo el modelo o cancelando).
  - **Criterio operativo confirmado:**
    - En **operación normal (producción)** con API keys configuradas, no se bloquea esperando aprobaciones interactivas ni se requiere bot de notificaciones push: si se agota el presupuesto, cuota o recursos del proveedor, el router devuelve un error HTTP claro (`429` / `402` / `503`) con el motivo exacto y lo registra en el log.
    - La **estimación de presupuesto y confirmación previa** (`estimate` / `confirm`, con aprobación automática bajo umbral y pausa/confirmación si se supera) se enfoca especialmente en los **procesos de entrenamiento, calibración y evaluación por lotes** (Fase 2–3), así como en cualquier cliente que lo solicite explícitamente.

## Consecuencias

- **Positivas:**
  - Compatibilidad inmediata con el SDK oficial de OpenAI y clientes existentes sin perder explicabilidad.
  - Diseño coherente entre Fase 1 (`auto`), Fase 2 (`estimate`/`confirm`) y Fase 3 (`feedback`).
- **Negativas:**
  - En modo `stream=True`, los costes finales y posibles escalados solo se conocen al cerrar el stream; por ello, el escalado por validación de respuesta completa solo aplica a peticiones no-streaming (o streaming con *buffer* explícito), mientras que el fallback por error de conexión antes del primer token sí funciona en streaming.
