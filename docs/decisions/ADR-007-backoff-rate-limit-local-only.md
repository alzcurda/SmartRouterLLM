# ADR-007: Revisión frente a la propuesta "router ligero local-first" — backoff, límite RPM y `x-local-only`

- **Estado:** Aceptada
- **Fecha:** 2026-12-18
- **Fase:** Post-Fase 4 (endurecimiento del *dispatcher*)

## Contexto

Se contrastó Smart Router LLM con una propuesta externa de "router LLM ligero para NAS" (script de ~150 líneas con FastAPI/httpx, alias en YAML, fallback local → Gemini free tier, marca de privacidad por cabecera, imagen < 100 MB y sin BD ni panel).

La revisión confirmó que el proyecto **ya implementa la opción A** de esa propuesta (adaptadores propios sobre `httpx`, sin LiteLLM; ver [ADR-002](ADR-002-evaluacion-librerias-y-adaptadores.md)) y cubre alias, fallback, privacidad, SSE y logging. Se detectaron tres huecos aprovechables:

1. **Sin reintento en el mismo backend:** ante un `429`/`503` transitorio (habitual en Gemini: picos `503 UNAVAILABLE`) se saltaba directamente al siguiente candidato.
2. **`limits.requests_per_minute` declarado pero no aplicado:** el campo existía en el esquema y en `models.example.yaml`, pero ningún componente lo hacía cumplir. Era crítico para no agotar la capa gratuita de Gemini.
3. **Sin atajo de privacidad simple:** clientes sencillos debían conocer `X-SmartRouter-Privacy` o el alias `auto-private`.

## Decisión

### 1. Reintento en el mismo modelo con backoff exponencial
- En `RequestDispatcher._invoke_model` (`dispatcher/executor.py`), si el proveedor devuelve un estado incluido en `escalation.retry_same_model_on_status` (por defecto `[429, 503]`), se reintenta el **mismo** modelo hasta `escalation.same_model_retries` veces (por defecto `2`).
- Espera: `c = min(backoff_max_s, backoff_base_s · 2^i)`, valor aleatorio en `[c/2, c]` (*equal jitter*). Por defecto `1 s`, `8 s`.
- **No** se reintentan timeouts (`504`): en Ollama/CPU un timeout puede suponer decenas de minutos.
- Agotados los reintentos, se mantiene el comportamiento previo: fallback al siguiente candidato según `retry_on`. Los reintentos no cuentan como escalados.
- Streaming: no se reintenta tras abrir el flujo (sin cambios).

### 2. Límite local de peticiones/minuto por modelo
- Nuevo `ModelRateLimiter` (`dispatcher/rate_limit.py`): ventana deslizante de 60 s en memoria por `model.id` (sin BD ni dependencias; unos cientos de bytes por modelo; se reinicia con el contenedor).
- Lee `limits.requests_per_minute` en cada llamada, por lo que la recarga en caliente del catálogo aplica al instante.
- Si no hay hueco, espera hasta `escalation.rate_limit_max_wait_s` (por defecto `5 s`); si el hueco está más lejos, falla localmente con `rate_limited` (**sin consumir cuota upstream**) y el dispatcher pasa al siguiente candidato. En modo *passthrough* responde `429`.
- Streaming: se elige el primer candidato con hueco libre antes de abrir el flujo.
- Editable desde `/ui` → *Editar modelo* → "Límite peticiones/min" (`0` = sin límite) y vía `PATCH /v1/router/models/{id}` con `requests_per_minute`.
- `tokens_per_minute` sigue declarado pero **no aplicado** (pendiente).

### 3. Cabecera `x-local-only`
- `x-local-only: true` (o `X-SmartRouter-Local-Only`) eleva la privacidad a `private` como mínimo.
- Es una restricción dura que **solo endurece**: prevalece sobre `smart_router.privacy: public` del cuerpo. Valores aceptados `true/1/yes/on` y `false/0/no/off`; cualquier otro → `400`.

## Alternativas descartadas
- **Reescribir como script mínimo:** perdería `estimate`/`confirm`, presupuestos, cola agrupada por modelo, validación con escalado y aprendizaje (requisitos diferenciales de `AGENTS.md`).
- **Respetar `Retry-After`/`retryDelay` del proveedor:** útil, pero los 429 de cuota diaria de Gemini pueden pedir esperas largas; se acota con `backoff_max_s`. Puede añadirse más adelante.
- **Limitador persistente (SQLite/Redis):** innecesario para un solo proceso.

## Consecuencias
- **Positivas:** menos escalados innecesarios ante 503 transitorios; protección real del free tier; integración más fácil para apps simples. Sin dependencias nuevas ni impacto apreciable en RAM.
- **Negativas:** una petición puede tardar hasta ~`1 + 2 + rate_limit_max_wait_s` segundos más antes de escalar; mientras espera el backoff mantiene su hueco de concurrencia en la cola del modelo (contrapresión deliberada).
- **Pendiente / no adoptado de la propuesta:** imagen Docker < 100 MB (la actual se basa en `python:3.12-slim`; RAM en reposo ~47 MiB, ya bajo objetivo). SQLite y `/ui` se mantienen por requisitos de `AGENTS.md`.

> [!WARNING]
> La capa gratuita de la API de Gemini puede usar los prompts para mejorar productos de Google. Los modelos Gemini solo admiten `privacy: public` por defecto; no envíes datos reales sin `x-local-only: true` o `auto-private`. Los límites RPM concretos del tier gratuito **no están verificados** en este repositorio: consúltalos en Google AI Studio y configúralos por modelo.
