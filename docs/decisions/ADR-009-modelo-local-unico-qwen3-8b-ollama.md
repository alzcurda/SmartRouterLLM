# ADR-009: Modelo local único `qwen3:8b` en Ollama y `think=false` por defecto

- **Estado:** Reemplazada por [ADR-010](ADR-010-migracion-modelo-local-mimo-v2-6-9b.md)
- **Fecha:** 2026-12-19
- **Fase:** Post-Fase 4 (operación y calibración real en entorno de referencia)
- **Evidencia empírica:** [Estudio de modelos locales en CPU de bajo consumo](../benchmarks/cpu-ollama-benchmark-2026-12.md)

## Contexto

El modelo local inicial (`qwen2.5:3b`) resultaba insuficiente para tareas con listas filtradas, JSON estricto o razonamiento en español. Tras auditar el servidor local de referencia (CPU de 4 núcleos sin GPU dedicada, `14,89 GiB` RAM utilizables, `12,6 GiB` libres), se probaron de forma aislada **8 modelos (3B a 14B)** con `num_ctx=8192` y una batería ligera adicional comparando `qwen2.5:3b` frente a `qwen3:4b`.

Mantener dos modelos locales distintos (p. ej. `qwen3:4b` + `qwen3:8b`) con `OLLAMA_MAX_LOADED_MODELS=1` introduce recargas en frío de **8–16 s** cada vez que el router alterna entre ambos modelos. Además, en `qwen3`, Ollama activa cadenas de razonamiento ocultas (*thinking*) por defecto, lo que encarece la latencia en CPU y puede dejar `message.content` vacío en sondas cortas o salidas JSON acotadas.

## Decisión

1. **Modelo local único en el entorno de referencia:** conservar únicamente **`qwen3:8b`** (`5,2 GB` en disco) en `smart-router-ollama` y eliminar los otros 7 modelos probados.
   - `10/10` en la Batería 1 (`think=false`), `5,85 GiB` de RAM real (`6,73 GiB` libres), `0` swap real (`1,25 MiB`) y tiempos manejables en batch/privado (`33 s` corta, `137 s` media, `265 s` larga).
   - Se descartan `gemma3:12b` y `qwen2.5:14b` por empezar a usar swap (`143–152 MiB`), dejar solo `3,1–3,6 GiB` libres y duplicar el tiempo de carga térmica sin superar a `qwen3:8b`.
2. **Guardrails en [docker/docker-compose.yml](../../docker/docker-compose.yml):**
   - `OLLAMA_MAX_LOADED_MODELS=1`
   - `OLLAMA_FLASH_ATTENTION=1`
   - `OLLAMA_KV_CACHE_TYPE=q8_0`
   - `OLLAMA_CONTEXT_LENGTH=8192`
   - `OLLAMA_KEEP_ALIVE=5m`
   - `mem_limit: 11g`
   - Sin límite de núcleos CPU por defecto (volumen esperado bajo/nocturno).
3. **Desactivar *thinking* por defecto en `OllamaAdapter`:** en [ollama.py](../../src/smart_router_llm/providers/ollama.py), `_build_payload` establece `"think": False` para modelos cuyo `provider_model` comienza por `qwen3`, garantizando respuestas deterministas en `content` y evitando consumo innecesario de tokens en CPU.

## Consecuencias

- **Positivas:** cero recargas por alternancia de modelos locales, máxima fiabilidad local en español/JSON, `~35 GB` recuperados en `/`, RAM predecible con >6,5 GiB de margen para el resto del homelab y sondas de salud (`probe_model`) fiables.
- **Compromisos:** las peticiones locales cortas tardan ~`33 s` en frío (~`17 s` en caliente) frente a ~`9–20 s` de un 3B, lo cual es aceptable al enrutar tráfico `private` o `batch` y reservar cloud (`gemini-3.8-flash`) para tareas públicas interactivas.
- **Seguimiento térmico:** si en el futuro se encadenan lotes nocturnos largos sin pausa, priorizar espaciado temporal entre tareas (*cooldown* / `requests_per_minute`) o evaluar `OLLAMA_NUM_THREADS=2`/`3` para reducir el pico de `90 °C` de la CPU.
