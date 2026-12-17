# AGENTS.md — Smart Router LLM

> Router y gateway de modelos de IA: un único endpoint que elige automáticamente el modelo (local, de pago por token o de suscripción) según la petición, el coste, el tiempo y la privacidad.

Este documento es el contexto de inicialización para el agente que va a construir el proyecto. Léelo entero antes de escribir código. Si algo es ambiguo, **pregunta o deja una decisión documentada en `docs/decisions/`** en vez de asumir en silencio.

---

## 1. Visión

El usuario dispone de un **pool de modelos** heterogéneos:

- **Locales** (Ollama en un NAS de bajo consumo): gratis en dinero, lentos, capacidad limitada.
- **De pago por token** (APIs de Gemini, Claude, OpenAI, etc.): rápidos y capaces, con coste variable.
- **De suscripción/cuota** (si aplica): coste marginal cero hasta agotar la cuota.

Hoy, quien llama tiene que elegir el modelo en cada petición. **Smart Router LLM elimina esa decisión**: la aplicación cliente (o una persona) envía la petición a un único endpoint y Smart Router LLM:

1. Analiza la petición (complejidad, tamaño, tipo de tarea, requisitos de formato).
2. Aplica las políticas del usuario (privacidad, presupuesto, preferencia coste/tiempo/calidad).
3. Elige el modelo y lo invoca.
4. Si el resultado no es válido, **escala** automáticamente a un modelo más capaz.
5. Registra la decisión y el resultado para mejorar el router con el tiempo.

La complejidad para el usuario debe reducirse a **declarar qué modelos y licencias/claves tiene**. El resto lo gestiona la herramienta.

### Lo que Smart Router LLM NO es

- No es un proyecto atado a unos casos concretos (extracción de JSON, PDFs, etc.). Esos son solo los primeros usuarios. El diseño debe ser **genérico**: cualquier tarea de texto/chat/herramientas.
- No es un framework de agentes ni un orquestador de flujos. Decide *qué modelo*, no *qué hacer*.
- No entrena modelos de lenguaje. Entrena (como mucho) un **clasificador/política de enrutado**.

---

## 2. Contexto de despliegue (el primer entorno)

Es el entorno inicial, **no una restricción de diseño** más allá de la eficiencia de recursos.

- Mini PC Beelink con Intel N150 (4 núcleos, sin GPU dedicada), 16 GB RAM DDR4 single-channel, Ubuntu headless, Docker + Docker Compose + CasaOS.
- Ya corren ~14 contenedores (Jellyfin, Radarr, Sonarr, qBittorrent, Nginx Proxy Manager, Portainer, etc.). **Smart Router LLM debe ser ligero**: objetivo < 200 MB de RAM en reposo y mínimo uso de CPU. El peso computacional lo llevan Ollama y las APIs externas.
- Ollama local (CPU) con modelos de ~4B y ~9B parámetros cuantizados. Los tiempos por petición larga pueden ir de minutos a decenas de minutos; el router **debe conocer y estimar esa latencia**.
- Clientes iniciales: aplicaciones propias con workers asíncronos (batch) y, más adelante, interfaces de chat.

Todo el despliegue debe ser un `docker-compose.yml` reproducible y compatible con CasaOS (red Docker interna, sin puertos publicados salvo el estrictamente necesario).

---

## 3. Requisitos funcionales

### 3.1 API de inferencia (compatible con OpenAI)

- `POST /v1/chat/completions` y, si procede, `/v1/completions`, `/v1/embeddings`, `/v1/models`.
- Un **modelo virtual `auto`** (y alias configurables, p. ej. `auto-cheap`, `auto-fast`, `auto-best`, `auto-private`). Si el cliente pide un modelo concreto, se respeta (modo *passthrough*) salvo que viole una política dura.
- Soporte de streaming, *structured outputs* / JSON Schema, y *tool calling* donde el modelo destino lo permita. Si el modelo elegido no soporta una capacidad requerida, **no es candidato**.
- Metadatos opcionales de enrutado, enviados en cabeceras o en un campo `smart_router` del cuerpo:
  - `app` / `tag`: aplicación de origen.
  - `privacy`: `public` | `private` | `restricted`.
  - `priority`: `cost` | `speed` | `quality` | `balanced`.
  - `max_cost`, `max_latency_s`, `min_quality`.
  - `task_type`: pista opcional (`extraction`, `summarization`, `reasoning`, `writing`, `code`, `classification`…).
  - `mode`: `auto` | `estimate` | `confirm` (ver 3.3).

### 3.2 Registro de modelos (model registry)

Configuración declarativa (YAML) de cada modelo disponible. Mínimo:

- `id`, `provider` (ollama, google, anthropic, openai, otro compatible OpenAI), `endpoint`, referencia a la credencial (nunca la clave en el fichero).
- **Tipo de coste**: `free_local` | `per_token` | `subscription_quota`.
- Precios por 1M tokens (entrada/salida), o cuota restante y ventana de reinicio.
- **Capacidades**: contexto máximo, JSON estricto, tools, visión, idiomas fuertes.
- **Perfil de rendimiento**: tokens/s de prefill y de decode (medidos o declarados), latencia base.
- **Perfil de calidad por tipo de tarea**: puntuación inicial manual, actualizable con datos reales.
- **Restricciones de privacidad**: si puede recibir datos `private`/`restricted` (los locales sí; los cloud, por defecto no).
- Límites de tasa y concurrencia.

Alta de un modelo nuevo = añadir un bloque YAML (más la credencial), **sin tocar código**.

### 3.3 Estimación y consentimiento (requisito diferencial)

Smart Router LLM debe poder **decir lo que va a pasar antes de hacerlo**:

- `mode: estimate` → devuelve, sin ejecutar, una tabla de opciones: modelo, **coste estimado**, **tiempo estimado**, calidad esperada, y cuál recomienda y por qué.
- `mode: confirm` → si la opción elegida supera un umbral (coste, o tiempo), pide confirmación antes de ejecutar. Para clientes batch, esto se expresa como política (p. ej. "si cuesta más de X €, encolar y notificar").
- Mensajes ejemplo que el sistema debe poder producir: *"Esto costará ~0,03 € con Gemini y tardará 4 s; en local es gratis pero tardará ~12 min. ¿Cuál prefieres?"*
- Las estimaciones deben mostrar su **incertidumbre** (rangos), no cifras falsamente precisas. Contar tokens con el tokenizador adecuado o una aproximación declarada.

### 3.4 Análisis de la petición y decisión de enrutado

El análisis debe ser **modular y sustituible** (interfaz `Scorer`/`Policy`), con varias estrategias que se pueden combinar:

1. **Reglas duras (siempre primero, no negociables):**
   - Privacidad: datos `private`/`restricted` jamás salen a un modelo no autorizado, aunque la tarea sea "compleja".
   - Capacidades: contexto suficiente, JSON/tools si se requieren.
   - Presupuesto: topes diarios/mensuales por app y globales.
2. **Heurísticas de complejidad:** tokens de entrada, tokens de salida esperados, tipo de tarea, requisitos de formato, idioma, presencia de tablas/código.
3. **Clasificador ligero (opcional, fase posterior):** modelo pequeño que puntúa dificultad; puede ser un modelo local diminuto o un clasificador entrenado con los datos propios.
4. **Router aprendido (fase posterior):** política entrenada con los logs de uso (qué modelo resolvió bien qué tipo de petición y a qué coste).

La salida del análisis es una **lista ordenada de candidatos con puntuación y justificación legible** (útil para depurar y para `estimate`).

### 3.5 Escalado y fallback

- Validación de la respuesta (p. ej. JSON conforme a esquema, ausencia de respuesta vacía, longitud, comprobaciones suministradas por el cliente) y **reintento con el siguiente candidato** de la lista.
- Fallback por error del proveedor, timeout o límite de tasa.
- Reglas configurables de escalado (máximo de escalados por petición, techo de coste).
- Opción de **cascada**: probar primero el modelo barato y escalar solo si falla la validación, o decidir de antemano si la tarea es claramente difícil.

### 3.6 Gestión de costes y cuotas

- Contabilidad por petición, app, modelo y periodo (tokens, coste, tiempo).
- Presupuestos con avisos y bloqueo duro configurable.
- Cuotas de suscripción: seguimiento del consumo restante cuando el proveedor lo permita.
- Informe/endpoint de resumen: "gasto de este mes por app y modelo".

### 3.7 Observabilidad y datos para aprendizaje

- Log estructurado de **cada decisión**: petición (con política de retención/ofuscación del contenido, porque puede ser sensible), señales calculadas, candidatos, modelo elegido, resultado, validación, coste, latencia, escalados.
- Almacén local (SQLite al inicio; Postgres si crece). Exportable para entrenamiento.
- Métricas (Prometheus/OpenTelemetry opcional) y un panel mínimo.
- **Bucle de mejora:** posibilidad de etiquetar resultados (bueno/malo) manualmente o por validadores automáticos, y de reentrenar o recalibrar el scorer offline. El *shadow mode* (ejecutar la política nueva sin aplicarla y comparar) es un objetivo explícito.

### 3.8 Cola y concurrencia

- Los modelos locales son lentos y de ejecución casi serie: Smart Router LLM debe tener una **cola con prioridades** y agrupar por modelo para evitar recargas innecesarias en Ollama.
- Peticiones interactivas tienen prioridad sobre batch; las batch pueden diferirse a franjas horarias configurables.
- Timeouts largos, reintentos idempotentes y cancelación.

---

## 4. Requisitos no funcionales

- **Ligero y robusto:** un solo contenedor principal, arranque rápido, bajo consumo.
- **Seguridad:** autenticación por API key propia de Smart Router LLM (con identidad por aplicación), claves de proveedores solo por variables de entorno/secrets, nada en logs. Sin exposición pública por defecto.
- **Privacidad por diseño:** lo `private` nunca va a cloud; el log de contenido es configurable (completo, hash, solo metadatos).
- **Extensibilidad:** nuevos proveedores, nuevos scorers y nuevas políticas como plugins/interfaces claras.
- **Determinismo y explicabilidad:** toda decisión debe poder explicarse ("elegí X porque…"). Sin cajas negras no auditables en el camino crítico.
- **Degradación elegante:** si el scorer falla, caer a reglas simples; si falla un proveedor, caer al siguiente.
- **Idioma:** documentación y mensajes al usuario en español; código, identificadores y commits en inglés.

---

## 5. Arquitectura sugerida (a validar en la fase 0)

```
Clientes (apps, chat, scripts)
        │  API OpenAI-compatible (model: "auto")
        ▼
┌────────────────────────────────────────────┐
│ Smart Router LLM                                    │
│  ├─ API layer (auth, validación, streaming)│
│  ├─ Request analyzer (señales de la tarea) │
│  ├─ Policy engine (reglas duras + scoring) │
│  ├─ Estimator (coste / tiempo / calidad)   │
│  ├─ Dispatcher + cola con prioridades      │
│  ├─ Validator + escalado/fallback          │
│  ├─ Ledger (costes, cuotas, presupuestos)  │
│  └─ Telemetry store (logs para aprendizaje)│
└────────────────────────────────────────────┘
        │ adaptadores de proveedor
        ▼
 Ollama local · Gemini · Claude · OpenAI · otros
```

**Stack sugerido (decisión final de la fase 0):** Python + FastAPI + Pydantic, SQLite, `httpx` asíncrono. Valorar **usar LiteLLM como librería de conexión a proveedores** (para no reescribir adaptadores) manteniendo el motor de decisión como código propio. Evaluar también proyectos existentes antes de reinventar: LiteLLM, RouteLLM, Semantic Router. **No asumas que siguen mantenidos ni que su API es la que recuerdas: verifica su estado actual.** Documenta en una ADR por qué se reutiliza o se descarta cada uno.

---

## 6. Hoja de ruta por fases

**Fase 0 — Investigación y decisiones (sin código de producto)**
- Revisar el estado actual de LiteLLM, RouteLLM, Semantic Router y alternativas.
- Redactar ADRs: stack, uso de LiteLLM, formato del registro, esquema de logs.
- Prototipar el esquema YAML del registro y los metadatos de petición.

**Fase 1 — MVP determinista**
- Endpoint OpenAI-compatible con `auto`.
- Registro de modelos YAML; adaptadores para Ollama y al menos un proveedor cloud.
- Reglas duras (privacidad, capacidades, presupuesto) + heurísticas simples de complejidad.
- Fallback básico y log estructurado de decisiones.
- Docker Compose con Smart Router LLM + Ollama.

**Fase 2 — Estimación, costes y cola**
- Modo `estimate`/`confirm`, estimador de coste y tiempo con rangos.
- Ledger de costes, presupuestos y cuotas.
- Cola con prioridades y agrupación por modelo.
- Validación con esquemas y escalado automático.

**Fase 3 — Aprendizaje**
- Herramientas de etiquetado y exportación de datos.
- Evaluación offline y *shadow mode* para comparar políticas.
- Clasificador de complejidad entrenable; calibración de perfiles de calidad con datos reales.

**Fase 4 — Producto**
- Panel web mínimo (decisiones, gasto, modelos), alertas, multiusuario si procede.
- Documentación para terceros y plantilla de configuración.

---

## 7. Criterios de aceptación del MVP (Fase 1)

- Una petición con `model: "auto"` llega a un modelo local o cloud según las reglas, y la respuesta incluye (cabecera o campo) **qué modelo se usó y por qué**.
- Una petición marcada `privacy: private` **nunca** se envía a un proveedor cloud, con test automático que lo demuestre.
- Si el modelo elegido devuelve JSON inválido, Smart Router LLM reintenta con el siguiente candidato y lo registra.
- Añadir un modelo nuevo requiere solo editar YAML.
- El consumo en reposo cumple el objetivo de memoria indicado.
- Cada decisión queda en el log con las señales usadas.

---

## 8. Convenciones de trabajo para el agente

- **Estructura sugerida:** `src/smart_router_llm/` (api, analyzer, policy, estimator, dispatcher, providers, ledger, telemetry), `config/` (ejemplos YAML), `tests/`, `docs/decisions/` (ADRs), `docker/`.
- **Tests primero en lo crítico:** reglas de privacidad, presupuestos, escalado y estimador deben tener tests unitarios y de integración (con proveedores simulados).
- **Calidad:** tipado estático, linter y formateador configurados desde el inicio; CI sencillo.
- **Commits pequeños y descriptivos;** una ADR por decisión no trivial.
- **Sin secretos en el repositorio.** Proporciona un `.env.example`.
- **No inventes datos de rendimiento ni precios.** Si un dato no está medido o verificado (precios de API, velocidades de modelos, nombres de modelos vigentes), márcalo como `unverified` en el registro y avisa. Los precios y modelos cambian con frecuencia.
- **Al terminar cada fase:** resume qué se hizo, qué quedó pendiente y qué decisiones requieren al usuario.

---

## 9. Preguntas abiertas (resolver con el usuario antes o durante la Fase 0)

1. ¿Qué proveedores y claves/licencias tendrá disponibles inicialmente (Gemini, Claude, OpenAI, otros) y de qué tipo (pago por token o suscripción)?
2. ¿Qué retención de contenido es aceptable en los logs de aprendizaje (contenido completo, hash, solo metadatos)?
3. ¿Cómo se quiere gestionar la confirmación de coste en clientes batch: bloqueo, cola con notificación o aprobación por umbral?
4. ¿Se necesita también el uso interactivo (chat) desde el primer día, o solo integración por API?
5. ¿Qué canal de notificación prefiere para avisos de presupuesto y confirmaciones (correo, Telegram, panel)?
6. ¿Algún requisito de licencia para el código (uso personal, abierto)?

---

## 10. Contexto adicional heredado de la conversación previa

Estas ideas motivaron el proyecto y pueden reutilizarse:

- Para tareas de extracción, conviene que el modelo cite evidencia literal verificable por código (campo `evidence` antes del veredicto). El validador de Smart Router LLM debería poder soportar este tipo de comprobaciones suministradas por el cliente.
- Con modelos locales en CPU, el **prefill** (procesar el prompt) suele dominar el tiempo en documentos largos; el estimador debe modelar prefill y decode por separado.
- Los cambios de modelo cargado en Ollama son costosos: agrupar peticiones por modelo en la cola.
- La elección de modelo debe basarse en **evaluación con datos propios** (golden sets), no en opinión; la Fase 3 debe facilitar eso.
- Para reglas de escalado útiles de partida: JSON inválido tras reintento, citas no verificables, exceso de respuestas vacías o "no consta", documento por encima de un umbral de tokens, o importe de decisión por encima de un umbral.
