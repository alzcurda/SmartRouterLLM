# Arquitectura — Smart Router LLM (SRL)

Este documento describe de forma visual y directa cómo está construido **Smart Router LLM (SRL)**, cómo se comunican sus componentes internos y **quién llama a quién y qué devuelve cada interacción**.

Para ejemplos prácticos listos para copiar (`curl` y Python), consulta la [Guía de Integración](integration-guide.md).

---

## 1. Visión general de la arquitectura

Smart Router LLM corre como un único contenedor ligero (`smart-router-llm`, puerto configurable, por defecto `8088`) delante de los proveedores locales y en la nube configurados en cada entorno:

- **Red de entrada (red Docker compartida / LAN):** recibe peticiones compatibles con OpenAI de cualquier aplicación cliente (workers batch, servicios backend, scripts, interfaces de chat) y tráfico de administración del panel `/ui`.
- **Red interna aislada (`smart_router_net`):** comunica exclusivamente con el servicio local de inferencia (por ejemplo, `ollama`, 100 % local, sin salida a Internet).
- **Salida HTTPS externa:** solo se usa para APIs cloud compatibles con OpenAI configuradas por el usuario (por ejemplo, Gemini, OpenAI, Anthropic, Mistral…) cuando la petición **no** está marcada como `private`/`restricted` ni lleva `x-local-only: true`.

![Arquitectura general de Smart Router LLM](images/architecture-overview.png)

---

## 2. Flujos de interacción (quién llama a quién y qué devuelve qué)

La siguiente imagen resume los **4 modos de uso** desde el punto de vista de un cliente:

1. **Enrutado automático (`auto` / `auto-private`):** SRL elige, ejecuta, valida y escala si hace falta.
2. **Previsualización sin ejecutar (`POST /v1/router/estimate`):** SRL explica qué modelo elegiría, cuánto costaría y cuánto tardaría, **sin llamar a ningún LLM**.
3. **Forzar un modelo concreto (*passthrough*):** el cliente pasa un `model_id` exacto; SRL **se salta el evaluador (*scorer*)** e invoca únicamente ese modelo (manteniendo intactas las reglas duras de seguridad).
4. **Confirmación en 2 pasos (`mode: "confirm"`):** si la petición supera el umbral de coste/latencia, SRL pausa y devuelve `202 Accepted` para que el usuario apruebe, cambie de modelo sin reenviar el prompt o cancele.

![Flujos de interacción de Smart Router LLM](images/interaction-flows.png)

### Diagramas de secuencia (referencia rápida en texto)

#### Flujo A — Enrutado automático con validación y escalado

```mermaid
sequenceDiagram
    actor C as Cliente / App
    participant API as SRL API (routes.py)
    participant PE as PolicyEngine
    participant D as Cola + Dispatcher + Validator
    participant P as Ollama / Cloud
    participant DB as SQLite (smart_router.db)

    C->>API: POST /v1/chat/completions (model: "auto")
    API->>PE: plan(request, metadata, app)
    PE-->>API: RoutingPlan (candidatos ordenados + rechazados)
    API->>D: dispatch(plan)
    D->>P: Invoca candidato #1 (backoff ante 429/503)
    P-->>D: Respuesta + tokens + tiempos
    Note over D: Si JSON inválido o fallo → escala a candidato #2
    D->>DB: Guarda decisión, intentos y coste real
    D-->>API: Resultado final + metadatos
    API-->>C: 200 OK + JSON OpenAI + cabeceras X-SmartRouter-*
```

#### Flujo B — Previsualizar antes de lanzar (`estimate`)

```mermaid
sequenceDiagram
    actor C as Cliente / /ui
    participant API as SRL API (routes.py)
    participant PE as PolicyEngine + Estimator
    participant DB as SQLite

    C->>API: POST /v1/router/estimate (model: "auto", messages)
    API->>PE: plan(request, mode="estimate")
    Note over PE: NO invoca a ningún LLM (0,00 EUR)
    PE-->>API: RoutingPlan (options[] + rejected[] + summary_es)
    API->>DB: Registra decisión con status="estimated"
    API-->>C: 200 OK { recommended_model, summary_es, options, rejected }
```

#### Flujo C — Forzar un modelo concreto (*passthrough*)

```mermaid
sequenceDiagram
    actor C as Cliente / App
    participant API as SRL API (routes.py)
    participant HR as HardRulesFilter (sin Scorer)
    participant P as Modelo exacto pedido

    C->>API: GET /v1/models
    API-->>C: Lista de alias auto* y model_id exactos
    C->>API: POST /v1/chat/completions (model: "ollama-local:<modelo-local>")
    API->>HR: Solo valida reglas duras (privacidad, contexto, cuota, RPM)
    alt Viola regla dura (ej. private → cloud)
        HR-->>API: Rechazo
        API-->>C: 403 / 429 con motivo exacto
    else Cumple reglas duras
        HR-->>API: Candidato único (sin fallback)
        API->>P: Invoca únicamente ese modelo
        P-->>API: Respuesta real
        API-->>C: 200 OK + X-SmartRouter-Model + X-SmartRouter-Provider
    end
```

---

## 3. Mapa de módulos internos (`src/smart_router_llm/`)

| Paquete / Módulo | Responsabilidad |
|---|---|
| `api/routes.py`, `api/auth.py` | Endpoints HTTP OpenAI y `/v1/router/*`, autenticación por API key (`admin`/`client`), extracción de metadatos `smart_router` y cabecera `x-local-only`. |
| `analyzer/request_analyzer.py` | Estima tokens de entrada/salida (con rango), idioma, requisitos de formato (`json_object`, `json_schema`, `tools`, `vision`), complejidad y tipo de tarea. |
| `policy/hard_rules.py` | Reglas duras no negociables: privacidad, capacidades, ventana de contexto, presupuesto, cuotas y estado de salud (`ModelHealthTracker`). |
| `policy/engine.py` | Orquesta análisis, resolución de alias (`auto*`) vs *passthrough*, reglas duras y puntuación (`HeuristicScorer` / `LearnedScorer`). |
| `policy/shadow.py` | *Shadow mode*: evalúa políticas candidatas en segundo plano sin alterar la respuesta de producción. |
| `estimator/cost_latency.py` | Estima rangos `{min, expected, max}` de coste EUR y latencia (modelando *prefill*, *decode* y *cold load* por separado). |
| `dispatcher/queue.py` | `ModelAwareScheduler`: cola con prioridades (`interactive > normal > batch`) que agrupa peticiones del mismo modelo en Ollama. |
| `dispatcher/rate_limit.py` | Límite local `requests_per_minute` por modelo (espera corta o escalado sin consumir cuota). |
| `dispatcher/health.py` | *Circuit breaker* en memoria que bloquea temporalmente modelos con fallos repetidos. |
| `dispatcher/warmup.py` | Precarga automática al arranque (`SMART_ROUTER_OLLAMA_PRELOAD_ON_STARTUP`) y *watchdog* periódico *keep-warm* (`SMART_ROUTER_OLLAMA_KEEP_WARM_INTERVAL_S`) para mantener el modelo Ollama cargado con `keep_alive=-1`. |
| `dispatcher/executor.py` | Ejecuta las llamadas, aplica backoff exponencial ante `429`/`503`, coordina el escalado entre candidatos y añade respaldo local garantizado (`always_fallback_to_local`, respetando reglas duras y *passthrough*). |
| `validation/validator.py` | Valida JSON estricto, JSON Schema, longitud mínima, ausencia de respuesta vacía y comprobaciones del cliente. |
| `providers/ollama.py` | Adaptador nativo a Ollama `POST /api/chat` con métricas exactas, `think: false` por defecto en familias con razonamiento, soporte de `keep_alive`, consulta de `/api/ps` y precarga con `/api/generate`. |
| `providers/openai_compatible.py` | Adaptador genérico para APIs cloud compatibles con OpenAI (ej.: Gemini, OpenAI, etc.) y cualquier gateway propio. |
| `config/catalog.py`, `config/secrets.py` | Catálogo dinámico de API gateways y modelos en SQLite, cifrado Fernet de claves de proveedor y descubrimiento en vivo. |
| `config/pricing_sync.py` | Sincronización de tarifas y especificaciones desde catálogo público con caché local offline. |
| `ledger/budget.py`, `ledger/quota.py` | Contabilidad de gasto por app/modelo/periodo, presupuestos con bloqueo y seguimiento de cuotas. |
| `telemetry/store.py` | Persistencia SQLite (`providers`, `registered_models`, `discovered_models`, `api_keys`, `routing_decisions`, `execution_attempts`, `pending_confirmations`, `feedback_labels`, `shadow_evaluations`). |
| `learning/` | Calibración empírica de velocidades/calidades (`calibrator.py`), clasificador entrenable (`classifier.py`) y evaluación de *golden sets* (`golden_eval.py`). |
| `ui/__init__.py` | Panel web integrado (`/ui`) en HTML/CSS/JS puro (0 dependencias externas). |

---

## 4. Referencia rápida de endpoints (quién llama, qué envía, qué recibe)

| Endpoint | Rol mínimo | Quién lo suele llamar | Qué devuelve |
|---|---|---|---|
| `GET /v1/models` | `client` | Apps, scripts, humanos | Alias virtuales (`auto*`) y lista de `model_id` exactos habilitados. |
| `POST /v1/chat/completions` | `client` | Apps, SDK OpenAI, chat | `200 OK` (o stream SSE) + cabeceras `X-SmartRouter-*`; `202` si `mode: "confirm"` supera umbral; `403`/`429` si viola regla dura. |
| `POST /v1/router/estimate` | `client` | Apps antes de lanzar, `/ui` | `200 OK` con `recommended_model`, `summary_es`, `options[]` y `rejected[]` (**sin ejecutar ningún LLM**). |
| `POST /v1/router/estimate/batch` | `client` | CLI `smart-router-eval`, lotes | `200 OK` con resumen acumulado de coste/latencia y desglose por modelo. |
| `POST /v1/router/confirm/{decision_id}` | `client` | Apps/usuarios tras un `202` | Ejecuta el modelo aprobado (permite cambiar `model_id`) o cancela (`status: "cancelled"`). |
| `POST /v1/router/decisions/{id}/feedback` | `client` | Apps, `/ui` | Registra etiqueta bueno/malo para aprendizaje y calibración. |
| `GET /v1/router/usage` | `client` | Apps, `/ui` | Resumen de gasto, tokens y peticiones por app, modelo y periodo. |
| `GET /v1/router/alerts` | `client` | Monitorización, `/ui` | Alertas activas (presupuesto, cuotas, tasa de escalado, datos `unverified`). |
| `GET /ui` | Navegador | Admin / operador | Panel web de control (la sesión pide API key `admin` para cambios). |
| `GET /metrics` | `client` | Prometheus | Métricas en formato texto plano Prometheus. |
| `GET /healthz` | Público | Docker healthcheck | `{"status":"ok","db_ok":true,"enabled_models_count":...,"queue":...}`. |
| `/v1/router/providers/*`, `/v1/router/models/*`, `/v1/router/keys/*` | `admin` | Operador / `/ui` | Alta/edición/borrado de gateways, modelos, sondas `probe` y claves API. |

---

## 5. Seguridad, privacidad y resiliencia

- **Privacidad no negociable:** cualquier petición con `model: "auto-private"`, `privacy: "private"`/`"restricted"` o cabecera `x-local-only: true` **nunca** se envía a un proveedor cloud, ni en modo automático, ni al escalar, ni al forzar un modelo concreto.
- **Claves cifradas:** las API keys de los clientes se guardan como hash **SHA-256** en SQLite; las claves de los proveedores cloud se cifran con **Fernet** usando la clave maestra `SMART_ROUTER_API_KEY`. Ninguna clave aparece en logs.
- **Degradación controlada:** si un modelo falla con `429`/`503`, se reintenta en el mismo modelo con backoff antes de escalar al siguiente candidato (salvo en *passthrough*, donde no se cambia de modelo sin permiso del cliente). En enrutado automático (`escalation.always_fallback_to_local: true`), si los candidatos cloud agotan `max_escalations`, se añade automáticamente al final el mejor modelo local (`free_local`) elegible como último respaldo, siempre respetando todas las reglas duras (contexto, capacidades, `min_quality` y `max_latency_s`).

---

## 6. Documentación relacionada

- [Guía de Integración](integration-guide.md) — ejemplos paso a paso en `curl` y Python (incluyendo `estimate`, `confirm` y forzar modelo).
- [Decisiones de Arquitectura (ADRs)](decisions/README.md) — historial de decisiones de diseño.
