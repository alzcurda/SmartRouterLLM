# ADR-002: Evaluación de LiteLLM, RouteLLM, Semantic Router y estrategia de adaptadores

- **Estado:** Aceptada *(proveedores iniciales priorizados en Fase 1: `OllamaAdapter` + `OpenAICompatibleAdapter` para Gemini API; `AnthropicAdapter` queda diseñado para añadirse sin cambios de arquitectura)*
- **Fecha:** 2026-12-17
- **Fase:** Fase 0 — Investigación y decisiones

## Contexto

`AGENTS.md` pide verificar el estado actual de los proyectos existentes antes de reutilizarlos o reinventar la rueda —en particular **LiteLLM**, **RouteLLM**, **Semantic Router** y alternativas ligeras— y documentar por qué se reutiliza o se descarta cada uno, teniendo en cuenta:

1. Límite de RAM en reposo **< 200 MB** en un servidor de bajo consumo.
2. Necesidad de métricas de rendimiento detalladas en local (separando **tiempo de carga**, **prefill** y **decode** en Ollama).
3. Necesidad de reglas duras auditables (privacidad, capacidades, presupuesto), estimación previa con rangos (`estimate`/`confirm`) y escalado automático por validación.

## Análisis del estado actual (verificado en diciembre de 2026)

### 1. LiteLLM (`BerriAI/litellm`)
- **Estado:** Activo y muy extendido; cubre >100 proveedores como librería y como proxy.
- **Problemas críticos verificados para este proyecto:**
  - **Huella base de RAM:** solo importar `litellm` consume aproximadamente **140–200 MB de RAM** en arranque (issues documentados como `#6058`, `#24398`), debido a la carga masiva de dependencias, mapas de precios y componentes auxiliares (en modo proxy supera fácilmente los 400–500 MB con dependencias como Prisma). Esto agotaría prácticamente todo el presupuesto de memoria (< 200 MB) antes de atender una petición.
  - **Fugas de memoria en servicios de larga duración:** historial recurrente de crecimiento progresivo de RAM en procesos FastAPI/gateway y en llamadas con `stream=True` (issues `#12685`, `#15128`, `#27954`, `#31073`), que en producción suele mitigarse con reinicios programados del contenedor.
  - **Pérdida de control sobre datos nativos:** abstrae en exceso metadatos específicos del proveedor (como los tiempos en nanosegundos de Ollama) y mantiene tablas internas de precios/modelos que pueden desalinearse de nuestro registro declarativo YAML.
- **Veredicto:** **Descartado** como dependencia de ejecución.

### 2. RouteLLM (`lm-sys/RouteLLM`)
- **Estado:** Repositorio público de investigación de LMSYS, con mantenimiento esporádico y actividad principalmente comunitaria.
- **Encaje con el proyecto:**
  - Diseñado para enrutado binario (un modelo fuerte frente a un modelo débil) entrenado con preferencias tipo Chatbot Arena (p. ej., *matrix factorization*, clasificador BERT).
  - No cubre pools heterogéneos con reglas duras de privacidad, capacidades (JSON estricto, tools, ventana de contexto), presupuestos por aplicación, estimación de latencia prefill/decode ni escalado por validación.
- **Veredicto:** **Descartado** como librería de runtime. Se conserva únicamente como **referencia académica/algorítmica** para la Fase 3 (política aprendida con datos propios).

### 3. Semantic Router (`aurelio-labs/semantic-router`)
- **Estado:** Activamente mantenido bajo licencia MIT; línea `1.x` (`v1.3.x`) reconstruida alrededor de confianza calibrada, *decision models*, routers híbridos y encoders dispersos (BM25/TF-IDF) además de embeddings densos.
- **Encaje con el proyecto:**
  - Resuelve clasificación semántica rápida de intención/tema a partir de ejemplos (*utterances*).
  - No es un gateway de proveedores ni un motor de políticas de coste/privacidad/latencia/escalado.
  - Usar embeddings locales densos añadiría peso en RAM/CPU en hardware modesto; sin embargo, su soporte disperso o híbrido puede resultar útil en Fase 3 para inferir `task_type` o complejidad sin invocar un LLM.
- **Veredicto:** **Descartado para Fases 1 y 2.** Reconsiderable como componente **opcional** dentro de un `Scorer` enchufable en Fase 3.

### 4. Gateways alternativos (Bifrost, Respan OSS, Portkey, Helicone, Kong/APISIX)
- **Estado:** Varias alternativas modernas destacan en 2025–2026 por bajo consumo y alta concurrencia (p. ej. **Bifrost** en Go, **Respan** binario único, **Helicone** con núcleo en Rust, **Portkey** en TypeScript).
- **Encaje con el proyecto:**
  - Son excelentes como proxies de balanceo, failover, caching o gobernanza de claves, pero **no implementan el valor diferencial** de Smart Router LLM: estimación pre-ejecución con rangos (`estimate`/`confirm`) modelando prefill/decode en CPU, cola con prioridades agrupada por modelo para evitar recargas en Ollama, validación de salida suministrada por el cliente (p. ej. verificación de evidencias literales) ni bucle propio de aprendizaje sobre decisiones locales.
  - Extender un gateway externo para añadir esa lógica obligaría a acoplarse a su arquitectura interna o mantener dos servicios separados.
- **Veredicto:** **Descartados** como base del producto.

### 5. `any-llm` (`mozilla-ai/any-llm` / `any-llm-sdk`)
- **Estado:** Activo, ligero y modular (extras opcionales por proveedor), enfocado en envolver los SDKs oficiales de cada proveedor.
- **Encaje con el proyecto:**
  - Mucho más limpio y ligero que LiteLLM.
  - Sin embargo, arrastra los SDKs oficiales por cada proveedor habilitado y normaliza las respuestas ocultando métricas nativas de Ollama (`load_duration`, `prompt_eval_duration`, `eval_duration`).
- **Veredicto:** **Descartado para el núcleo inicial.** Si en el futuro el usuario necesita integrar decenas de proveedores con APIs muy dispares, podrá incorporarse detrás de nuestra interfaz `ProviderAdapter` sin cambiar el resto del sistema.

## Decisión

Implementar **adaptadores propios y delgados sobre `httpx.AsyncClient`** detrás de una interfaz común `ProviderAdapter` (`src/smart_router_llm/providers/base.py`):

1. **`OllamaAdapter` (API nativa `POST /api/chat`):**
   - Aunque Ollama expone `/v1/chat/completions`, elegimos su endpoint nativo `/api/chat` porque:
     - Soporta igualmente mensajes de chat, `stream`, `tools` y `format` con **JSON Schema** estricto.
     - Devuelve además métricas exactas en nanosegundos: `load_duration`, `prompt_eval_duration`, `eval_duration`, `prompt_eval_count` y `eval_count`.
   - Estas métricas permiten **medir y calibrar automáticamente** la velocidad real de prefill, decode y carga en frío del servidor local sin instrumentación externa.
2. **`OpenAICompatibleAdapter` (`POST /chat/completions`):**
   - Cubre con un único adaptador: **OpenAI**, **Google Gemini** (vía su endpoint oficial OpenAI-compatible `https://generativelanguage.googleapis.com/v1beta/openai/`), **Mistral**, **DeepSeek**, **Groq**, **OpenRouter**, **vLLM**, **llama.cpp server**, etc.
   - Permite añadir nuevos proveedores compatibles únicamente declarando su `endpoint` y variable de entorno en YAML.
3. **`AnthropicAdapter` (API nativa `POST /v1/messages`):**
   - Aunque Anthropic ofrece una capa de compatibilidad OpenAI, la propia documentación la posiciona como ayuda de pruebas/evaluación con posibles parámetros ignorados silenciosamente.
   - Un adaptador nativo delgado sobre `httpx` (~150–200 líneas) garantiza fidelidad en `system`, *tool calling*, streaming SSE, conteo de tokens y cabeceras de cuota/rate-limit.

## Consecuencias

- **Positivas:**
  - Consumo base muy bajo (solo `httpx` + FastAPI + Pydantic), protegiendo el objetivo de **< 200 MB RAM**.
  - Control total sobre timeouts largos (minutos/decenas de minutos en Ollama CPU), cancelación, cabeceras de rate-limit y métricas de prefill/decode.
  - Cero riesgo de fugas de memoria o cambios disruptivos por dependencias monolíticas.
  - Alta de nuevos modelos en cualquier proveedor ya soportado sigue siendo 100 % declarativa en YAML.
- **Negativas / Coste asumido:**
  - Mantenemos nosotros 3 adaptadores pequeños (`ollama`, `openai_compatible`, `anthropic`) y sus tests de contrato con respuestas simuladas (`respx`). Dado que el alcance inicial son los principales proveedores y que casi todos convergen al formato OpenAI, el coste de mantenimiento es bajo y predecible.
