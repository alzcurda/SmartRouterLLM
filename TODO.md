# TODO.md — Estado actual y próximos pasos de Smart Router LLM

> **Última actualización:** 20/12/2026 · **Rama:** `main` · **Entorno:** `smart-router-llm` + `smart-router-ollama` (`mimo-v2.6:9b`, `num_ctx=8192`)
> **Entorno en vivo (DACNAS):** `http://192.168.1.147:8088/ui` (contenedor `smart-router-llm`, ~47,6 MiB RAM / 256 MiB, `healthy`, `0` alertas)

---

## 1. Dónde nos hemos quedado

El proyecto tiene **completadas las Fases 0, 1, 2, 3 y 4** de `AGENTS.md`, la arquitectura de **API Gateways dinámicos en SQLite con credenciales cifradas** y las **mejoras del apartado 2 (*Modelos registrados*)** desplegadas y verificadas en vivo en DACNAS (**34/34 tests en verde**, `ruff` y `mypy --strict` a 0 errores).

### Estado de revisión del panel `/ui`
- **Pestaña *Modelos y Aprendizaje*:**
  - **1. API Gateways:** ✅ **Cerrado** (alta/edición/rotación de API keys cifradas con Fernet en SQLite, descubrimiento en vivo y conteos).
  - **2. Modelos registrados:** ✅ **Desplegado y verificado en DACNAS:**
    - `POST /v1/router/models/sync-pricing` probado en vivo: emparejó los 3 modelos de Gemini (`gemini-3.8-flash` `$0.75/$3.75`, `gemini-flash-fallback` `$0.30/$2.50`, `gemini-pro` `$2.00/$12.00` USD/1M, `1,048,576` ctx / `65,536` max_out) y generó la caché local `data/pricing_catalog_cache.json` (`4.4 MB`). *(Si usas capa gratuita en alguno, se puede marcar `0/0` verificado desde `Editar`.)*
    - **Probar SSE en cloud (`gemini-flash-fallback`):** ✅ `ok`, TTFT `3.726 s`, `decode 19.35 tok/s`, estado `measured` y `unverified=[]`.
    - **Probar con `nonce` sin caché en Ollama (`ollama-qwen-3b`):** ✅ `ok`, `prefill 24.0 tok/s`, `decode 8.87 tok/s`, `cold_load 2.56 s`, estado `measured` y `unverified=[]`.
    - **Pendiente menor:** re-ejecutar **Probar** en `gemini-3.8-flash` cuando pase el pico temporal `503 UNAVAILABLE` de Google para calibrar su velocidad y dejar `unverified_model_data` a `0` alertas.
  - **3. Shadow Mode y Cola en vivo:** pendiente de revisar.
- **Resto de pestañas de `/ui`:** pendientes de revisar (*Resumen y Gasto*, *Decisiones*, *Probador (Estimate)*, *Claves API*).

### Estado actual desplegado en DACNAS (`192.168.1.147:8088`)
- **Clave maestra única en `.env`:** `SMART_ROUTER_API_KEY` (autenticación admin + derivación de clave Fernet para cifrar en SQLite). Ya se eliminaron `GEMINI_API_KEY`, `ANTHROPIC_API_KEY` y `OPENAI_API_KEY` del `.env` de DACNAS (`0` claves de proveedor en variables de entorno).
- **API Gateways configurados en SQLite:**
  1. `ollama-local` (**Ollama Local**): `http://ollama:11434`, sin clave, `1 disponible / 1 registrado` (`mimo-v2.6:9b`, `vision=true`, `think=false` por defecto, `num_ctx=8192`, KV `q8_0`, `mem_limit: 11g`, `probe` `healthy` `9,44`/`2,67 tok/s` `cold_load 17,43 s`, `unverified_fields=[]`). Ver [estudio empírico en DACNAS](docs/benchmarks/dacnas-n150-ollama-2026-12.md) y [ADR-010](docs/decisions/ADR-010-migracion-modelo-local-mimo-v2-6-9b.md).
  2. `gemini-default` (**Gemini API**): `https://generativelanguage.googleapis.com/v1beta/openai`, clave cifrada en SQLite (`Cifrada SQLite`, prefijo `AQ.Ab...Kw`), `73 disponibles / 3 registrados` (principal `gemini-3.8-flash` + respaldo `gemini-flash-fallback`).

---

## 2. Completado hasta hoy

- [x] **Fase 0:** ADRs (`ADR-001` a `ADR-006`), licencia dual (`AGPL-3.0` + comercial en `LICENSE.md`), esquemas YAML y JSON Schema.
- [x] **Fase 1 (MVP):** API OpenAI-compatible (`/v1/chat/completions`, `/v1/models`), reglas duras de privacidad (`private`/`restricted` nunca salen a cloud), heurísticas de complejidad, validación JSON + escalado/fallback, Docker Compose CasaOS en puerto `8088` y CI.
- [x] **Fase 2:** Cola con prioridades y agrupación por modelo en Ollama, modo `estimate` y `confirm`, ledger de costes/presupuestos/cuotas y validador de ratio de "no consta".
- [x] **Fase 3:** Feedback humano/automático, exportación JSONL, calibración empírica de velocidades y calidad, `LearnedScorer`, `ShadowEvaluator` y CLI `smart-router-eval`.
- [x] **Fase 4:** Panel web sin dependencias (`/ui`), claves API multi-app en SQLite (`admin`/`client`), alertas y métricas Prometheus (`/metrics`).
- [x] **Consola dinámica de API Gateways (ADR-006):** Arranque cero-YAML, descubrimiento en vivo, `ollama pull`, `probe`, IDs `gateway:modelo`, conteo de modelos disponibles vs registrados, cifrado Fernet en SQLite con `SMART_ROUTER_API_KEY` y botón `Editar` para sobrescribir la API Key en caliente.
- [x] **Edición de modelos, desglose `unverified`, tarifas online/offline y `Probar` por SSE (`ed7a0e7`):** desplegado y verificado en DACNAS (`34/34` tests).
- [x] **Optimización de `docker/Dockerfile`:** capa de dependencias separada antes de `COPY src` para rebuilds de código en ~2 s sin tocar PyPI.
- [x] **Regla global de Antigravity:** `gemini-3.8-flash` fijado como modelo por defecto para cualquier llamada a la API de Gemini.
- [x] **ADR-007 (revisión frente a propuesta externa "router ligero"):** backoff exponencial en el mismo modelo ante `429`/`503`, límite local `requests_per_minute` aplicado (editable en `/ui`) y cabecera `x-local-only: true` (**46/46 tests**). ✅ Desplegado y verificado en DACNAS (18/12: `x-local-only` → Ollama, passthrough cloud → `403`, valor inválido → `400`, ~46.6 MiB RAM).
- [x] **ADR-008 (histórico de descubrimiento, salud de modelos y circuit breaker):** tabla `discovered_models` + Bandeja en `/ui`, filtrado Gemini nativo sin no-chat, auto-deshabilitado en `404` / `429` sin cuota, timeouts descriptivos, probe thinking-friendly y `ModelHealthTracker` en memoria (**50/50 tests**). ✅ Desplegado y verificado en DACNAS (18/12: ~46.95 MiB RAM, `36` chat / `39` no-chat filtrados, `31` en Bandeja, `argon` `404` y `carbon` `429` auto-deshabilitados, `helium` y `hydrogen` `healthy`).
- [x] **ADR-010 (Benchmark local Ronda 2 + desempate → migración a `mimo-v2.6:9b`):** evaluados `ministral-3:8b`, `qwen3.5:9b`, `mimo-v2.6:9b` y `gemma4:12b-it-qat` + desempate L1–L5 frente a `qwen3:8b`. Ganador **`mimo-v2.6:9b`** (`10/10`, `T3_think 3/3` exacto `88,0 vs 76,5`, `34/34` en tareas cortas, `-10 %` a `-19 %` más rápido, `vision=true`, `5,50 GiB` libres, `0` swap nuevo). Actualizado `_OLLAMA_THINKING_PREFIXES` (`52/52` tests), desplegado y verificado en vivo en DACNAS (`auto-private` + `probe` `healthy`, `0` alertas, `38 GB` usados en `/`).

---

## 3. Próximos pasos (por orden de prioridad)

### Benchmark local Ollama — Ronda 2 (completado)
- [x] **Evaluar nuevos candidatos locales en DACNAS (cuantización Q4):** evaluados `ministral-3:8b` (`9/10`), `qwen3.5:9b` (`10/10`, `T3_think 0/3`, `33/34` L1–L5), `gemma4:12b-it-qat` (`10/10`, `3,83 GiB` libres, timeout en `T3_think`) y **`mimo-v2.6:9b`** (**`10/10`**, **`T3_think 3/3`** exacto `88,0 vs 76,5`, **`34/34`** L1–L5, `-10 %` a `-19 %` en tiempos, `vision=true`, `5,50 GiB` libres, `0` swap nuevo). Migrado en producción a **`mimo-v2.6:9b`**, eliminados los modelos descartados (`38 GB` usados / `409 GB` libres en `/`), ampliado `_OLLAMA_THINKING_PREFIXES` y documentado en [docs/benchmarks/dacnas-n150-ollama-2026-12.md](docs/benchmarks/dacnas-n150-ollama-2026-12.md) y [ADR-010](docs/decisions/ADR-010-migracion-modelo-local-mimo-v2-6-9b.md).

### En la UI y gestión de modelos
- [ ] **Fijar en `/ui` → *Editar* el **límite peticiones/min** de cada modelo Gemini según el límite vigente de tu tier en AI Studio (no verificado en el repo).
- [ ] **Opcional:** aplicar `tokens_per_minute`, respetar `Retry-After`/`retryDelay` de Gemini y reducir la imagen Docker (multi-stage).
- [ ] **Re-ejecutar `Probar` en `gemini-3.8-flash`** en cuanto remita el pico `503 UNAVAILABLE` de Google para dejar `0` alertas de `unverified_model_data` (y revisar en `/ui` si quieres ajustar alguna tarifa a `0/0` capa gratuita).
- [ ] **Revisar apartado 3 de *Modelos y Aprendizaje*** (*Shadow Mode y Cola en vivo*) y el **resto de pestañas de `/ui`**: *Resumen y Gasto*, *Decisiones*, *Probador (Estimate)* y *Claves API*.
- [ ] **Siguiente mejora pendiente que comentaste:** *"De momento hacemos esto (API Gateways + selección de modelos), luego quiero hacer otra cosa"* — retomar esa idea nueva que querías añadir al router/panel.
- [x] **Descargar y probar modelos locales adicionales en Ollama (N150):** auditado hardware/térmica de DACNAS y probados 8 modelos (3B–14B) + cara a cara ligero (`qwen2.5:3b` vs `qwen3:4b`). Elegido **`qwen3:8b`** como modelo local único (`think=false` en `OllamaAdapter`, `OLLAMA_CONTEXT_LENGTH=8192`, `q8_0`, `11g`), eliminados los 7 modelos descartados (~35 GB liberados) y archivado en [docs/benchmarks/dacnas-n150-ollama-2026-12.md](docs/benchmarks/dacnas-n150-ollama-2026-12.md) y [ADR-009](docs/decisions/ADR-009-modelo-local-unico-qwen3-8b-ollama.md).

### Integración y operación
- [ ] **Conectar el primer cliente real del homelab:** crear una API key con rol `client` en la pestaña *Claves API* y apuntar `market-advisor`, `professional-advisor` o `crowd-radar` a `http://smart-router-llm:8088/v1` (por `proxy-network`).
- [ ] **Opcional — limpiar `.env` local:** en `c:\Proyectos\SmartRouterLLM\.env` todavía están las variables antiguas `GEMINI_API_KEY`, `ANTHROPIC_API_KEY` y `OPENAI_API_KEY`; ya pueden eliminarse si no necesitas conservar copia (en DACNAS ya se limpiaron).
- [ ] **Opcional — subir cambios a un remoto Git** si quieres respaldo fuera del PC local.
- [ ] **Opcional — calibrar y entrenar con datos reales:** tras acumular tráfico real, etiquetar decisiones y ejecutar `Calibrar desde SQLite` + `Entrenar LearnedScorer` en modo sombra (*shadow mode*).

---

## 4. Comandos útiles para retomar

```powershell
# Calidad y tests locales (Windows)
.\.venv\Scripts\ruff.exe check src tests
.\.venv\Scripts\mypy.exe src
.\.venv\Scripts\pytest.exe -v
```

- **Ruta en DACNAS:** `/home/dacnas/homelab/smart-router-llm` (`dacnas@192.168.1.147`)
- **Panel web:** `http://192.168.1.147:8088/ui`
- **Documentación clave:** [AGENTS.md](AGENTS.md) · [ADR-006](docs/decisions/ADR-006-catalogo-dinamico-gateways-sqlite.md) · [ADR-009](docs/decisions/ADR-009-modelo-local-unico-qwen3-8b-ollama.md) · [ADR-010](docs/decisions/ADR-010-migracion-modelo-local-mimo-v2-6-9b.md) · [Estudio Ollama N150](docs/benchmarks/dacnas-n150-ollama-2026-12.md) · [Guía de integración](docs/integration-guide.md)
