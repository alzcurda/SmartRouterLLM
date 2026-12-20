# ADR-010: Migración del modelo local único de Ollama a `mimo-v2.6:9b`

- **Estado:** Aceptada
- **Fecha:** 2026-12-20
- **Fase:** Post-Fase 4 (operación y calibración real en entorno de referencia)
- **Reemplaza a:** [ADR-009](ADR-009-modelo-local-unico-qwen3-8b-ollama.md)
- **Evidencia empírica:** [Estudio de modelos locales en CPU de bajo consumo](../benchmarks/cpu-ollama-benchmark-2026-12.md)

## Contexto

Tras elegir `qwen3:8b` en [ADR-009](ADR-009-modelo-local-unico-qwen3-8b-ollama.md), se **listó el catálogo de modelos de Ollama ordenado de más nuevos a más antiguos** filtrando por cuantización Q4 viable en CPU con `16 GB` de RAM (`<= 12B`). De esa revisión sistemática aparecieron cuatro candidatos (entre ellos **`mimo-v2.6:9b`**, que no figuraba en recomendaciones genéricas): `ministral-3:8b`, `qwen3.5:9b`, `mimo-v2.6:9b` y `gemma4:12b-it-qat`. No se asumió ningún resultado a partir de reseñas externas: se ejecutó una **Ronda 2** completa reutilizando el módulo exacto de la Batería 1 (`T1/T2/T3/T3_think`, `num_ctx=8192`, `temperature=0`, `ollama 0.40.23`) y un **desempate final** con la Batería 2 (`L1–L5`, 34 puntos) entre `qwen3:8b`, `qwen3.5:9b` y `mimo-v2.6:9b`.

El usuario validó además el perfil de carga real que absorberá el modelo local para descargar las APIs gratuitas (evitando timeouts y límites de cuota): **extracción desde PDFs**, **análisis de ofertas de empleo, correos y HTML** y **tareas pequeñas/masivas** compatibles con el margen de CPU del servidor local.

## Decisión

1. **Modelo local único en el entorno de referencia:** sustituir `qwen3:8b` por **`mimo-v2.6:9b`** (`6,6 GB` en disco, arquitectura `qwen35` + proyector CLIP de visión, `256K` de contexto nativo) y eliminar `qwen3:8b`, `qwen3.5:9b`, `ministral-3:8b` y `gemma4:12b-it-qat`.
   - **Batería 3 (Ronda 2, `think=false`):** **`10/10`** (`T1 2/2`, `T2 5/5`, `T3 3/3`), `T2 112,7 s` (`-17,5 %` vs `qwen3:8b`) y `T3 213,7 s` (`-19,3 %`).
   - **`T3_think` (`think=true`, `num_predict=768`):** **`3/3`** en `242,2 s` (`stop`, más rápido que `qwen3:8b` con `257,7 s`), acertando ambos motivos de descalificación y el cálculo exacto `88,0 vs 76,5`.
   - **Batería 4 (desempate L1–L5):** único finalista con **`34/34`** en **`284,7 s`** (más rápido en las 5 tareas gracias a JSON compacto: `86` tokens en L1 frente a `154` de `qwen3:8b`).
   - **Recursos:** `7,0 GiB` de RAM real (`5,50 GiB` libres), **`0 MiB` de crecimiento de swap**, `90 °C` pico térmico (protección hardware normal de la CPU).
2. **Guardrails de Ollama en [docker/docker-compose.yml](../../docker/docker-compose.yml):** `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_CONTEXT_LENGTH=8192`, `OLLAMA_KEEP_ALIVE=-1` (antes `5m`, actualizado el 2026-12-21), `mem_limit: 11g`, junto con precarga automática al arranque (`SMART_ROUTER_OLLAMA_PRELOAD_ON_STARTUP=true`) y watchdog periódico (`SMART_ROUTER_OLLAMA_KEEP_WARM_INTERVAL_S=300`).
3. **Ampliar `_OLLAMA_THINKING_PREFIXES` en [ollama.py](../../src/smart_router_llm/providers/ollama.py):** añadir `"mimo-v2.6"` y `"gemma4"` junto a `"qwen3"` para enviar `"think": false` por defecto y evitar cadenas de razonamiento ocultas o `content` vacío en JSON estricto y sondas `probe_model`.
4. **Registro en vivo en Smart Router LLM:** `ollama-local:mimo-v2.6-9b` con `vision: true`, `cost.type: free_local`, `max_context_tokens: 8192`, `timeout_s: 2400`, `quality_profile.default: 0.80` y calibración por `probe` (`prefill 9,44 tok/s`, `decode 2,67 tok/s`, `cold_load 17,43 s`, `healthy`, `unverified_fields: []`).

## Consecuencias

- **Positivas:** mejora de puntuación en tareas cortas (`34/34` vs `33/34`), reducción del 10–19 % en latencia total de CPU, soporte nativo de **visión** (útil para PDFs escaneados/capturas si se habilita en clientes) y contexto arquitectónico ampliado (`256K`), con `0` alertas en `/v1/router/alerts` y `~38 GB` ocupados en `/`.
- **Compromisos:** `+1,15 GiB` de RAM real frente a `qwen3:8b` (`5,50 GiB` libres en vez de `6,73 GiB`) y `+1,4 GB` en disco; ambos márgenes siguen siendo amplios para el homelab actual. En razonamiento multi-restricción con `think=false`, puede introducir errores menores en explicaciones textuales (`reason_short`), por lo que las tareas críticas de cálculo/reglas deberían activar `think=true` o enrutar a cloud (`gemini-3.8-flash`).
- **Compatibilidad:** cualquier cliente que use los alias virtuales (`auto`, `auto-private`) o `x-local-only: true` migra automáticamente sin cambios.
- **Portabilidad de la conclusión:** esta decisión es válida **únicamente para este entorno de referencia** (CPU de bajo consumo de 4 núcleos, `16 GB` RAM *single-channel*, `ollama 0.40.23`, `num_ctx=8192`, carga en español de PDFs/HTML/JSON). En cualquier otro hardware, runtime o conjunto de tareas deben **repetirse baterías empíricas con varios candidatos** en lugar de dar por válidos estos resultados sin probarlos.

## Actualización (2026-12-21): residencia permanente en RAM y precarga al arranque

- Se cambia `OLLAMA_KEEP_ALIVE` de `5m` a `-1` para mantener `mimo-v2.6:9b` residente indefinidamente en RAM (evitando los ~`17,4–18,2 s` de carga en frío en cada pausa de más de 5 minutos).
- `smart-router-llm` envía `keep_alive: -1` en las llamadas a Ollama (`SMART_ROUTER_OLLAMA_KEEP_ALIVE=-1`), precarga el modelo habilitado al arrancar (`SMART_ROUTER_OLLAMA_PRELOAD_ON_STARTUP=true`) y ejecuta un watchdog cada `300 s` (`SMART_ROUTER_OLLAMA_KEEP_WARM_INTERVAL_S=300`) que lo recarga si `/api/ps` queda vacío tras un reinicio de Ollama.
- Impacto aceptado: `~7,0 GiB` ocupados de forma permanente en RAM (`~5,5 GiB` libres en el host de referencia, `0 MiB` de swap y uso de CPU en reposo prácticamente nulo). `OLLAMA_MAX_LOADED_MODELS=1` evita que coexistan dos modelos en memoria si en el futuro se añade otro.
