# ADR-008: Histórico de descubrimiento por gateway, salud de modelos y circuit breaker

- **Estado:** Aceptada
- **Fecha:** 2026-12-18
- **Fase:** Post-Fase 4

## Contexto

Durante la validación en vivo en DACNAS con la API de Google Gemini se observaron tres problemas derivados del catálogo que devuelve `/v1beta/openai/models`:

1. **Modelos no aptos mezclados:** devuelve 75 entradas incluyendo embeddings, audio nativo (`live`), TTS, generación de imagen y vídeo (`genie-4`, `veo`, `nano-banana`).
2. **Modelos retirados o sin cuota listados igualmente:** modelos como `gemini-4-argon` (`404` para usuarios nuevos) o `gemini-4-carbon` (`429` cuota 0 en capa gratuita) aparecen como disponibles hasta que se invocan.
3. **Timeouts poco informativos y *thinking* en `Probar`:** un `httpx.ReadTimeout` sin mensaje producía `Timeout llamando a proveedor '...': ` vacío, y los modelos con `thinking: True` podían agotar `max_tokens=96` razonando antes de emitir texto SSE.
4. **Necesidad de flujo de evaluación sin gastar cuota de inferencia:** poder registrar un gateway (API key), guardar todos los modelos descubiertos en SQLite con su histórico y evaluarlos externamente antes de activarlos en el router.

## Decisión

### 1. Filtrado e histórico persistente (`discovered_models` en SQLite)
- Para `adapter_type == "gemini"`, `discover_models` consulta primero el endpoint nativo `GET /v1beta/models?pageSize=200` (con `x-goog-api-key`) para extraer `supportedGenerationMethods`, `inputTokenLimit`, `outputTokenLimit` y `thinking`, con fallback transparente a `/models` OpenAI-compatible si el endpoint nativo no aplica.
- Se ocultan por defecto los modelos sin `generateContent` o especializados (`-tts`, `-image`, `imagen-`, `veo-`, `lyria`, `nano-banana`, `embedding`, `aqa`), activables con `include_non_chat=true`.
- Todo descubrimiento se sincroniza en la tabla `discovered_models` (`review_status`: `new` | `approved` | `dismissed`, `review_notes`, `first_seen_at`, `last_seen_at`, `still_listed`), conservando decisiones previas en re-descubrimientos y rellenando `max_context_tokens`/`max_output_tokens` iniciales al registrar un modelo.
- Al dar de alta un gateway nuevo se ejecuta un descubrimiento inicial *best-effort* (sin llamadas de inferencia ni gasto de cuota).
- Endpoints sin llamadas externas sobre la bandeja persistida: `GET /v1/router/providers/{id}/discovered`, `PATCH .../discovered/{model}` y `POST .../discovered/review` en lote. En `/ui` cada gateway muestra los modelos nuevos por evaluar y un botón **Bandeja**.

### 2. Clasificación de salud en `probe_model` y formato de timeouts
- `OpenAICompatibleAdapter` y `OllamaAdapter` incluyen el tipo de excepción y los segundos en cualquier `TimeoutException` (`Timeout (ReadTimeout tras 25s) ...`).
- El *probe* cloud usa timeout acotado (`min(timeout_s, 25s)`), `max_tokens=256` y `reasoning_effort="low"` (con fallback automático si un proveedor devuelve `400`).
- `ModelEntry.health` persiste `status` (`unknown` | `healthy` | `degraded` | `unavailable` | `no_quota`), `last_checked_at`, `last_error` y `last_http_status`:
  - `404` → `unavailable` + **auto-deshabilitado** (`enabled = False`).
  - `429` con mensaje de cuota/facturación (`limit: 0`, `exceeded your current quota`, etc.) → `no_quota` + **auto-deshabilitado**.
  - `503` / timeout → `degraded` (no se deshabilita porque suele ser transitorio).

### 3. Circuit breaker en memoria (`ModelHealthTracker`)
- `ModelHealthTracker` (`dispatcher/health.py`) mantiene en memoria (sin consultas a BD):
  - `404` en tráfico real → marca permanente + callback para auto-deshabilitar en SQLite.
  - `429` de cuota agotada → enfriamiento largo (`escalation.quota_cooldown_s`, `600 s` por defecto).
  - `transient_failure_threshold` (`2`) fallos transitorios seguidos (`503`/timeout/`5xx`) → enfriamiento corto (`transient_cooldown_s`, `60 s`).
- Los bloqueos locales de `ModelRateLimiter` (`LocalRateLimitError`) **no** disparan el circuit breaker.
- `HardRulesFilter` descarta modelos en enfriamiento (`rule="unhealthy"`) antes del scoring; reactivar un modelo o pasar un `probe` limpia el estado.

## Consecuencias
- **Positivas:** la Bandeja en SQLite permite curar modelos nuevos sin consumir cuota; los modelos retirados o sin cuota se aíslan automáticamente y los `503`/timeouts repetidos dejan de penalizar peticiones consecutivas.
- **Negativas:** el estado del circuit breaker es por proceso (se reinicia al recrear el contenedor, aunque los `404`/`no_quota` detectados por *probe* o `404` en vivo sí quedan persistidos en SQLite).
