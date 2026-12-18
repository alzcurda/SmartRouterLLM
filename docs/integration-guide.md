# Guía de Integración — Smart Router LLM

Smart Router LLM expone una API compatible con OpenAI (`POST /v1/chat/completions`, `GET /v1/models`) y un conjunto de endpoints de control (`/v1/router/*`) y panel web (`/ui`).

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

## 4. Claves API multiusuario / por aplicación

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

## 5. Evaluación de *golden sets*, calibración y *shadow mode*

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

## 6. Observabilidad y alertas

- **Panel web:** `GET /ui` (resumen, gasto, decisiones, etiquetado en 1 clic, modelos, probador `estimate` y gestión de claves).
- **Alertas activas:** `GET /v1/router/alerts` (presupuesto, cuotas, tasa alta de escalados, datos `unverified`).
- **Métricas Prometheus:** `GET /metrics` (requiere `Authorization: Bearer <API_KEY>`).
- **Salud:** `GET /healthz`.
