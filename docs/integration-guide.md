# Guía de Integración — Smart Router LLM

Smart Router LLM expone una API compatible con OpenAI (`POST /v1/chat/completions`, `GET /v1/models`) y un conjunto de endpoints de control (`/v1/router/*`) y panel web (`/ui`).

> Para ver el mapa visual de componentes y diagramas de secuencia (*quién llama a quién y qué devuelve qué*), consulta [docs/architecture.md](architecture.md).

---

## 1. Endpoints de conexión

- **Desde aplicaciones Docker en DACNAS (red `proxy-network`):**
  - Base URL OpenAI: `http://smart-router-llm:8088/v1`
  - Panel web (LAN): `http://192.168.1.147:8088/ui`
- **Desde tu red local (LAN):**
  - Base URL OpenAI: `http://192.168.1.147:8088/v1`

---

## 2. Integración rápida con el SDK oficial de OpenAI (Python)

Cualquier app existente (`market-advisor`, `professional-advisor`, `crowd-radar`, scripts propios o clientes de chat) se conecta cambiando solo `base_url` y `api_key`:

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url=os.environ.get("SMART_ROUTER_URL", "http://smart-router-llm:8088/v1"),
    api_key=os.environ["SMART_ROUTER_API_KEY"],
)

# 1. Enrutado automático (equilibrado)
resp = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Resume los riesgos principales en 3 puntos."}],
)
print(resp.choices[0].message.content)

# 2. Datos privados (garantizado 100 % local en Ollama; nunca sale a cloud)
resp_priv = client.chat.completions.create(
    model="auto-private",
    messages=[{"role": "user", "content": "Extrae fechas clave de este contrato interno."}],
    extra_body={
        "smart_router": {
            "app": "professional-advisor",
            "privacy": "private",
            "traffic_class": "batch",
        }
    },
)
```

---

## 3. Modelos virtuales y cabeceras

| Modelo virtual | Comportamiento |
|---|---|
| `auto` | Equilibrio entre calidad, coste y velocidad |
| `auto-cheap` | Prioriza modelos gratuitos locales o menor coste EUR |
| `auto-fast` | Prioriza menor latencia estimada |
| `auto-best` | Prioriza mayor calidad esperada dentro del presupuesto |
| `auto-private` | Fuerza privacidad `private` (solo modelos locales autorizados) |

Si tu cliente no soporta `extra_body`, puedes enviar los controles por cabeceras HTTP:

- `X-SmartRouter-App`, `X-SmartRouter-Tag`
- `X-SmartRouter-Privacy`: `public` | `private` | `restricted`
- `X-SmartRouter-Priority`: `cost` | `speed` | `quality` | `balanced`
- `X-SmartRouter-Traffic-Class`: `interactive` | `normal` | `batch`
- `X-SmartRouter-Mode`: `auto` | `estimate` | `confirm`
- `x-local-only: true` (alias `X-SmartRouter-Local-Only`): atajo que fuerza como mínimo `privacy=private` (**nunca sale a cloud**), incluso si el cuerpo dice `public`. Una petición *passthrough* a un modelo cloud con esta cabecera devuelve `403`.

> **Aviso capa gratuita de Gemini:** Google puede usar los prompts del free tier para mejorar sus productos. No envíes datos reales a modelos cloud: usa `x-local-only: true` o `auto-private`.

### Reintentos y límite de peticiones/min

- Ante `429`/`503` del proveedor, el router reintenta el **mismo** modelo hasta 2 veces con backoff exponencial (1 s → 2 s, con *jitter*) antes de pasar al siguiente candidato (`escalation.same_model_retries`, `backoff_base_s`, `backoff_max_s`, `retry_same_model_on_status`).
- Cada modelo puede tener `limits.requests_per_minute` (YAML o `/ui` → *Editar*, `0` = sin límite). Si se alcanza, el router espera hasta `escalation.rate_limit_max_wait_s` (5 s) y si no hay hueco escala al siguiente candidato **sin gastar cuota**; con un modelo concreto (*passthrough*) responde `429`.

```bash
# Forzar ejecución local (comprueba X-SmartRouter-Provider: ollama)
curl -s http://192.168.1.147:8088/v1/chat/completions -H "Authorization: Bearer $SMART_ROUTER_API_KEY" \
  -H "Content-Type: application/json" -H "x-local-only: true" \
  -d '{"model":"auto","messages":[{"role":"user","content":"Hola"}]}' -D - | grep -i x-smartrouter
```

Cada respuesta incluye cabeceras explicativas (`X-SmartRouter-Decision-Id`, `X-SmartRouter-Model`, `X-SmartRouter-Provider`, `X-SmartRouter-Reason`, `X-SmartRouter-Escalations`, `X-SmartRouter-Cost-Eur`).

---

## 4. Consultar primero qué modelo elegirá SRL (sin ejecutarlo)

Si antes de lanzar una petición quieres saber **dónde se ejecutaría, cuánto costaría y cuánto tardaría**, llama a **`POST /v1/router/estimate`** (o envía `"smart_router": {"mode": "estimate"}` / cabecera `X-SmartRouter-Mode: estimate` a `/v1/chat/completions`). **No llama a ningún LLM** y cuesta `0,00 EUR`.

```bash
curl -s -X POST http://192.168.1.147:8088/v1/router/estimate \
  -H "Authorization: Bearer $SMART_ROUTER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "messages": [{"role": "user", "content": "Extrae los importes de este PDF en JSON."}],
    "response_format": {"type": "json_object"},
    "smart_router": {"task_type": "extraction", "traffic_class": "batch"}
  }'
```

**Qué devuelve (`200 OK`):**

```json
{
  "decision_id": "dec_...",
  "status": "estimated",
  "recommended_model": "ollama-local:mimo-v2.6-9b",
  "summary_es": "Recomendado 'ollama-local:mimo-v2.6-9b': coste ~0.0000–0.0000 EUR, latencia ~40–75 s...",
  "options": [
    {
      "model_id": "ollama-local:mimo-v2.6-9b",
      "provider": "ollama",
      "cost_type": "free_local",
      "estimated_cost_eur": {"min": 0.0, "expected": 0.0, "max": 0.0},
      "estimated_latency_s": {"min": 38.0, "expected": 52.0, "max": 75.0},
      "expected_quality": 0.84,
      "score": 0.81,
      "reason": "Prioridad 'balanced', tarea 'extraction'..."
    }
  ],
  "rejected": [
    {
      "model_id": "gemini-default:gemini-4-helium",
      "rule": "privacy",
      "reason": "Privacidad 'private' no autorizada..."
    }
  ]
}
```

- Con Python (`httpx`), solo cambia la URL a `http://smart-router-llm:8088/v1/router/estimate`.
- Para estimar un lote completo de peticiones: **`POST /v1/router/estimate/batch`**.
- También puedes probarlo de forma visual desde `/ui` → pestaña **Probador (Estimate)**.

### Confirmación en 2 pasos (`mode: "confirm"`)

Si prefieres enviar el prompt una sola vez y decidir **al vuelo** si aprobar, cambiar de modelo o cancelar cuando supere un umbral de coste o latencia:

1. Envía `POST /v1/chat/completions` con `"smart_router": {"mode": "confirm"}`.
2. Si supera el umbral, SRL responde **`202 Accepted`** con `decision_id`, `options[]` y `confirm_url`.
3. Ejecuta o cancela **sin reenviar el prompt**:

```bash
# Aprobar el modelo recomendado:
curl -s -X POST http://192.168.1.147:8088/v1/router/confirm/<decision_id> \
  -H "Authorization: Bearer $SMART_ROUTER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"action": "approve"}'

# O cambiar de modelo sobre la marcha (o cancelar con {"action": "cancel"}):
curl -s -X POST http://192.168.1.147:8088/v1/router/confirm/<decision_id> \
  -H "Authorization: Bearer $SMART_ROUTER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"action": "approve", "model_id": "ollama-local:mimo-v2.6-9b"}'
```

---

## 5. Forzar un modelo concreto (saltarse el evaluador — *passthrough*)

Si quieres comparar modelos, hacer pruebas controladas o exigir uno concreto, **no uses `auto`**: pasa el **`id` exacto** del modelo en el campo `"model"`.

**Paso 1 — Consultar qué modelos están disponibles:**

```bash
curl -s http://192.168.1.147:8088/v1/models \
  -H "Authorization: Bearer $SMART_ROUTER_API_KEY"
```

**Paso 2 — Invocar ese modelo directamente (`curl` o SDK OpenAI):**

```bash
curl -s -X POST http://192.168.1.147:8088/v1/chat/completions \
  -H "Authorization: Bearer $SMART_ROUTER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ollama-local:mimo-v2.6-9b",
    "messages": [{"role": "user", "content": "Responde en una frase qué es Docker."}]
  }'
```

```python
resp = client.chat.completions.create(
    model="ollama-local:mimo-v2.6-9b",  # o p. ej. "gemini-3.8-flash"
    messages=[{"role": "user", "content": "Responde en una frase qué es Docker."}],
)
```

> **Qué se salta y qué sigue activo en modo *passthrough*:**
> - **Sí se salta:** el evaluador/*scorer* y el *fallback* a otros modelos (SRL invoca **únicamente** el modelo que pediste; si falla, te devuelve el error en lugar de cambiar de modelo a tus espaldas).
> - **Sigue activo por seguridad (reglas duras):** si la petición lleva `privacy: "private"` o `x-local-only: true` e intentas forzar un modelo cloud, SRL la bloquea con **`403`**; también comprueba contexto máximo, capacidades (`json`, `tools`, `vision`), presupuesto y límite `requests_per_minute` (`429`).

---

## 6. Claves API multiusuario / por aplicación

- **Clave maestra (`.env`):** `SMART_ROUTER_API_KEY` tiene rol `admin`.
- **Claves por aplicación (SQLite):** desde el panel web (`/ui` → pestaña **Claves API**) o mediante:

```bash
curl -X POST http://192.168.1.147:8088/v1/router/keys \
  -H "Authorization: Bearer $SMART_ROUTER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"app_name": "market-advisor", "role": "client"}'
```

La clave en claro se devuelve **una única vez** (en SQLite solo se almacena el hash SHA-256). Las claves `client` pueden llamar a `/v1/chat/completions`, `/v1/models` y endpoints de lectura, pero no pueden crear ni revocar otras claves.

---

## 7. Evaluación de *golden sets*, calibración y *shadow mode*

```bash
# 1. Estimar presupuesto de un lote antes de gastar tokens
smart-router-eval --url http://192.168.1.147:8088 estimate config/golden_set.example.jsonl

# 2. Ejecutar el lote (pide confirmación interactiva tras mostrar el presupuesto)
smart-router-eval --url http://192.168.1.147:8088 run config/golden_set.example.jsonl

# 3. Calibrar velocidades reales del N150 y calidades bayesianas desde SQLite
smart-router-eval --url http://192.168.1.147:8088 calibrate

# 4. Entrenar el clasificador ligero LearnedScorer
smart-router-eval --url http://192.168.1.147:8088 train
```

---

## 8. Observabilidad y alertas

- **Panel web:** `GET /ui` (resumen, gasto, decisiones, etiquetado en 1 clic, modelos, probador `estimate` y gestión de claves).
- **Alertas activas:** `GET /v1/router/alerts` (presupuesto, cuotas, tasa alta de escalados, datos `unverified`).
- **Métricas Prometheus:** `GET /metrics` (requiere `Authorization: Bearer <API_KEY>`).
- **Salud:** `GET /healthz`.

---

## 9. Plantilla de contexto para agentes (`AGENTS.md`)

La regla global aplicable a todos los proyectos está configurada en `~/.gemini/config/rules/smart-router-llm.md`. En el `AGENTS.md` de cada aplicación cliente solo hace falta documentar sus particularidades (sus `tag`s, qué datos son privados y qué flujos son `batch` vs `interactive`).

Ejemplo listo para copiar y adaptar (caso `professional-advisor`):

```markdown
## Integración con LLM (Smart Router LLM)

Todas las llamadas a modelos de lenguaje de esta aplicación **deben pasar por Smart Router LLM** (API compatible con OpenAI). No integrar SDKs propietarios ni claves directas de Gemini/OpenAI/Anthropic en esta app.

- **Endpoint:** variable de entorno `SMART_ROUTER_URL`
  - Producción (Docker en DACNAS, red externa `proxy-network`): `http://smart-router-llm:8088/v1`
  - Desarrollo local (LAN): `http://192.168.1.147:8088/v1`
- **Autenticación:** `Authorization: Bearer $SMART_ROUTER_API_KEY` (clave `client` dedicada a `professional-advisor`, nunca la clave maestra ni hardcodeada).
- **Cliente:** SDK oficial de OpenAI (o `httpx`) contra `POST /v1/chat/completions`, con timeout amplio (`>= 300 s` en tareas batch o privadas por posible ejecución en Ollama CPU).
- **Selección de modelo y metadatos (`extra_body={"smart_router": {...}}` o cabeceras `X-SmartRouter-*`):**
  - No fijar nombres concretos de modelo salvo excepción justificada; usar los alias `auto`, `auto-cheap`, `auto-fast`, `auto-best` o `auto-private`.
  - **Privacidad obligatoria:** cualquier prompt que incluya CV, datos personales, salarios privados o notas del usuario debe usar `model="auto-private"` (o cabecera `x-local-only: true`). Solo textos públicos de ofertas pueden usar `privacy: "public"`.
  - **Cola:** indicar `traffic_class: "batch"` en procesos en segundo plano y `"interactive"` cuando haya un usuario esperando.
  - **Trazabilidad:** rellenar `tag` con el caso de uso (p. ej. `job_scoring`, `cv_match`, `cover_letter`) y `task_type` (`extraction`, `reasoning`, `summarization`, `writing`, `classification`).
  - **Salidas JSON:** usar `response_format` y `smart_router.validation.require_valid_json: true` para habilitar escalado automático si el modelo falla el formato.
- **Limitación actual:** Smart Router LLM no expone `/v1/embeddings`; si se requieren embeddings, gestionarlos fuera del router.
```
