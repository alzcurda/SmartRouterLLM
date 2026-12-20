# TODO.md — Estado actual y próximos pasos de Smart Router LLM

> **Última actualización:** 20/12/2026 · **Rama:** `main` · **Entorno de referencia:** `smart-router-llm` + `smart-router-ollama` (`mimo-v2.6:9b`, `num_ctx=8192`)
> **Panel web:** `http://<host>:8088/ui` (`healthy`, `0` alertas)

---

## 1. Dónde nos hemos quedado

El proyecto tiene **completadas las Fases 0, 1, 2, 3 y 4** de `AGENTS.md`, la arquitectura de **API Gateways dinámicos en SQLite con credenciales cifradas**, la **migración del modelo local a `mimo-v2.6:9b`** y la **documentación visual genérica** ([docs/architecture.md](docs/architecture.md)). Tests actuales: **52/52 en verde**, `ruff` y `mypy` a 0 errores.

### Estado de revisión del panel `/ui`
- **Pestaña *Modelos y Aprendizaje*:**
  - **1. API Gateways:** ✅ **Cerrado** (alta/edición/rotación de API keys cifradas con Fernet en SQLite, descubrimiento en vivo y conteos).
  - **2. Modelos registrados:** ✅ **Verificado:**
    - `POST /v1/router/models/sync-pricing` probado con caché local `data/pricing_catalog_cache.json`. *(Si usas capa gratuita en algún modelo cloud, se puede marcar `0/0` verificado desde `Editar`.)*
    - **Probar SSE en cloud y con `nonce` sin caché en Ollama:** ✅ `ok`, estado `measured` y `unverified_fields=[]`.
  - **3. Shadow Mode y Cola en vivo:** pendiente de revisar.
- **Resto de pestañas de `/ui`:** pendientes de revisar (*Resumen y Gasto*, *Decisiones*, *Probador (Estimate)*, *Claves API*).

---

## 2. Completado hasta hoy

- [x] **Fase 0:** ADRs (`ADR-001` a `ADR-006`), licencia dual (`AGPL-3.0` + comercial en `LICENSE.md`), esquemas YAML y JSON Schema.
- [x] **Fase 1 (MVP):** API OpenAI-compatible (`/v1/chat/completions`, `/v1/models`), reglas duras de privacidad (`private`/`restricted` nunca salen a cloud), heurísticas de complejidad, validación JSON + escalado/fallback, Docker Compose en puerto `8088` y CI.
- [x] **Fase 2:** Cola con prioridades y agrupación por modelo en Ollama, modo `estimate` y `confirm`, ledger de costes/presupuestos/cuotas y validador de ratio de "no consta".
- [x] **Fase 3:** Feedback humano/automático, exportación JSONL, calibración empírica de velocidades y calidad, `LearnedScorer`, `ShadowEvaluator` y CLI `smart-router-eval`.
- [x] **Fase 4:** Panel web sin dependencias (`/ui`), claves API multi-app en SQLite (`admin`/`client`), alertas y métricas Prometheus (`/metrics`).
- [x] **Consola dinámica de API Gateways (ADR-006):** Arranque cero-YAML, descubrimiento en vivo, `ollama pull`, `probe`, IDs `gateway:modelo`, conteo de modelos disponibles vs registrados, cifrado Fernet en SQLite con `SMART_ROUTER_API_KEY` y botón `Editar` para sobrescribir la API Key en caliente.
- [x] **Edición de modelos, desglose `unverified`, tarifas online/offline y `Probar` por SSE.**
- [x] **Optimización de `docker/Dockerfile`:** capa de dependencias separada antes de `COPY src` para rebuilds rápidos.
- [x] **ADR-007:** backoff exponencial en el mismo modelo ante `429`/`503`, límite local `requests_per_minute` aplicado (editable en `/ui`) y cabecera `x-local-only: true`.
- [x] **ADR-008:** tabla `discovered_models` + Bandeja en `/ui`, filtrado Gemini nativo sin no-chat, auto-deshabilitado en `404` / `429` sin cuota, timeouts descriptivos, probe thinking-friendly y `ModelHealthTracker` en memoria.
- [x] **ADR-009 → ADR-010 (Benchmark local en CPU de referencia + migración a `mimo-v2.6:9b`):** evaluados 12 modelos en 4 baterías aisladas; ganador **`mimo-v2.6:9b`** (`10/10`, `T3_think 3/3` exacto, `34/34` en tareas cortas, `vision=true`, `5,50 GiB` libres, `0` swap nuevo). Ampliado `_OLLAMA_THINKING_PREFIXES` (`52/52` tests), desplegado y verificado en vivo (`auto-private` + `probe` `healthy`, `0` alertas).
- [x] **Documentación de arquitectura y uso humano genérica:** [docs/architecture.md](docs/architecture.md) con diagramas PNG y Mermaid, [docs/integration-guide.md](docs/integration-guide.md) con secciones claras de `estimate`/`confirm` y *passthrough* (forzar modelo concreto), y saneamiento de datos personales/locales del repositorio público.

---

## 3. Próximos pasos (por orden de prioridad)

### En la UI y gestión de modelos
- [ ] **Fijar en `/ui` → *Editar* el límite de peticiones/min** de cada modelo cloud según el límite vigente de tu tier.
- [ ] **Opcional:** aplicar `tokens_per_minute`, respetar `Retry-After`/`retryDelay` de Gemini y reducir la imagen Docker (multi-stage).
- [ ] **Revisar apartado 3 de *Modelos y Aprendizaje*** (*Shadow Mode y Cola en vivo*) y el **resto de pestañas de `/ui`**: *Resumen y Gasto*, *Decisiones*, *Probador (Estimate)* y *Claves API*.
- [ ] **Retomar la siguiente mejora pendiente** de UI/gestión del router que quedó aparcada.

### Integración y operación
- [ ] **Conectar el primer cliente real:** crear una API key con rol `client` en la pestaña *Claves API* y apuntar las aplicaciones cliente a `http://smart-router-llm:8088/v1`.
- [ ] **Opcional — limpiar `.env` local:** eliminar variables antiguas de proveedores si ya se gestionan cifradas en SQLite.
- [ ] **Opcional — calibrar y entrenar con datos reales:** tras acumular tráfico real, etiquetar decisiones y ejecutar `Calibrar desde SQLite` + `Entrenar LearnedScorer` en modo sombra (*shadow mode*).

---

## 4. Comandos útiles para retomar

```powershell
# Calidad y tests locales (Windows)
.\.venv\Scripts\ruff.exe check src tests
.\.venv\Scripts\mypy.exe src
.\.venv\Scripts\pytest.exe -v
```

- **Panel web:** `http://<host>:8088/ui`
- **Documentación clave:** [AGENTS.md](AGENTS.md) · [docs/architecture.md](docs/architecture.md) · [Guía de integración](docs/integration-guide.md) · [ADRs](docs/decisions/README.md) · [Estudio Ollama CPU](docs/benchmarks/cpu-ollama-benchmark-2026-12.md)
