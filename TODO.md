# TODO.md — Estado actual y próximos pasos de Smart Router LLM

> **Última actualización:** 18/12/2026 · **Rama:** `main` · **Último commit de código:** `ed7a0e7` (pendiente de desplegar en DACNAS cuando vuelva internet)
> **Entorno en vivo (DACNAS):** `http://192.168.1.147:8088/ui` (contenedor `smart-router-llm`, ~46 MiB RAM / 256 MiB, corriendo commit `99309c9`)

---

## 1. Dónde nos hemos quedado

El proyecto tiene **completadas las Fases 0, 1, 2, 3 y 4** de `AGENTS.md`, la arquitectura de **API Gateways dinámicos en SQLite con credenciales cifradas** (desplegada en DACNAS) y las **nuevas mejoras del apartado 2 (*Modelos registrados*)** ya programadas y verificadas en local (**34/34 tests en verde**, `ruff` y `mypy --strict` a 0 errores), pendientes de desplegar en DACNAS en cuanto haya internet en casa.

### Estado de revisión del panel `/ui`
- **Pestaña *Modelos y Aprendizaje*:**
  - **1. API Gateways:** ✅ **Cerrado** (alta/edición/rotación de API keys cifradas con Fernet en SQLite, descubrimiento en vivo y conteos).
  - **2. Modelos registrados:** 🔧 **Mejorado en local (`ed7a0e7`), pendiente de desplegar en DACNAS y probar en vivo:**
    - Columna **Tarifa (in / out)** con estado y tooltip de fuente/fecha.
    - Desglose exacto de **`unverified`** (sub-etiqueta y tooltip flotante indicando qué bloque falta: `tarifa`, `velocidad`, `capacidades`, etc.).
    - Botón **`Editar`** por modelo (tarifas —incl. `0/0` capa gratuita marcada como verificada—, modalidad de coste, contexto máx., capacidades, privacidad, calidad y timeout con recarga en caliente).
    - Sincronización opcional de tarifas y contexto de referencia (`POST /v1/router/models/sync-pricing`, botón **Sincronizar tarifas** y **Sugerir tarifa online** dentro de Editar, con caché local `data/pricing_catalog_cache.json` para uso offline).
    - **Probar** mejorado: medición real de **TTFT** y **`decode tok/s`** en cloud vía streaming SSE (`complete_with_stream_timing`), y prompt con `nonce` único sin caché en Ollama para evitar lecturas artificiales de prefill.
  - **3. Shadow Mode y Cola en vivo:** pendiente de revisar.
- **Resto de pestañas de `/ui`:** pendientes de revisar (*Resumen y Gasto*, *Decisiones*, *Probador (Estimate)*, *Claves API*).

### Estado actual desplegado en DACNAS (`192.168.1.147:8088`, commit `99309c9`)
- **Clave maestra única en `.env`:** `SMART_ROUTER_API_KEY` (autenticación admin + derivación de clave Fernet para cifrar en SQLite). Ya se eliminaron `GEMINI_API_KEY`, `ANTHROPIC_API_KEY` y `OPENAI_API_KEY` del `.env` de DACNAS (`0` claves de proveedor en variables de entorno).
- **API Gateways configurados en SQLite:**
  1. `ollama-local` (**Ollama Local**): `http://ollama:11434`, sin clave, `1 disponible / 1 registrado` (`qwen2.5:3b`).
  2. `gemini-default` (**Gemini API**): `https://generativelanguage.googleapis.com/v1beta/openai`, clave cifrada en SQLite (`Cifrada SQLite`, prefijo `AQ.Ab...Kw`), `73 disponibles / 3 registrados` (principal `gemini-3.8-flash` + respaldo `gemini-flash-fallback`).

---

## 2. Completado hasta hoy

- [x] **Fase 0:** ADRs (`ADR-001` a `ADR-006`), licencia dual (`AGPL-3.0` + comercial en `LICENSE.md`), esquemas YAML y JSON Schema.
- [x] **Fase 1 (MVP):** API OpenAI-compatible (`/v1/chat/completions`, `/v1/models`), reglas duras de privacidad (`private`/`restricted` nunca salen a cloud), heurísticas de complejidad, validación JSON + escalado/fallback, Docker Compose CasaOS en puerto `8088` y CI.
- [x] **Fase 2:** Cola con prioridades y agrupación por modelo en Ollama, modo `estimate` y `confirm`, ledger de costes/presupuestos/cuotas y validador de ratio de "no consta".
- [x] **Fase 3:** Feedback humano/automático, exportación JSONL, calibración empírica de velocidades y calidad, `LearnedScorer`, `ShadowEvaluator` y CLI `smart-router-eval`.
- [x] **Fase 4:** Panel web sin dependencias (`/ui`), claves API multi-app en SQLite (`admin`/`client`), alertas y métricas Prometheus (`/metrics`).
- [x] **Consola dinámica de API Gateways (ADR-006):** Arranque cero-YAML, descubrimiento en vivo, `ollama pull`, `probe`, IDs `gateway:modelo`, conteo de modelos disponibles vs registrados, cifrado Fernet en SQLite con `SMART_ROUTER_API_KEY` y botón `Editar` para sobrescribir la API Key en caliente.
- [x] **Edición de modelos, desglose `unverified`, tarifas online/offline y `Probar` por SSE (`ed7a0e7`):** hecho y probado en local (`34/34` tests); pendiente de desplegar en DACNAS.
- [x] **Regla global de Antigravity:** `gemini-3.8-flash` fijado como modelo por defecto para cualquier llamada a la API de Gemini.

---

## 3. Próximos pasos (por orden de prioridad)

### Prioridad 1 — Desplegar en DACNAS y probar (en cuanto vuelva internet)
- [ ] **Desplegar `ed7a0e7` en DACNAS** (`/home/dacnas/homelab/smart-router-llm`) y reconstruir contenedor `smart-router-llm`.
- [ ] **Probar en vivo las nuevas funciones del apartado 2 (*Modelos registrados*):**
  - Pulsar **Sincronizar tarifas** (y/o **Editar** → **Sugerir tarifa online**) en `gemini-3.8-flash` y `gemini-flash-fallback` (o marcar `0/0` como verificado si es capa gratuita).
  - Ejecutar **Probar** en `gemini-3.8-flash` y `gemini-flash-fallback` para medir **TTFT** y **`decode tok/s`** reales por streaming SSE.
  - Ejecutar **Probar** en `ollama-qwen-3b` con el nuevo prompt con `nonce` sin caché y comprobar prefill/decode realistas en N150.
  - Confirmar que el estado pasa a `verified` y desaparece la alerta `unverified_model_data`.

### En la UI y gestión de modelos
- [ ] **Revisar apartado 3 de *Modelos y Aprendizaje*** (*Shadow Mode y Cola en vivo*) y el **resto de pestañas de `/ui`**: *Resumen y Gasto*, *Decisiones*, *Probador (Estimate)* y *Claves API*.
- [ ] **Siguiente mejora pendiente que comentaste:** *"De momento hacemos esto (API Gateways + selección de modelos), luego quiero hacer otra cosa"* — retomar esa idea nueva que querías añadir al router/panel.
- [ ] **Descargar y probar modelos locales adicionales en Ollama (N150):** probar desde el botón `Descubrir modelos` → `ollama pull` los modelos comentados (`4B`, `8B`, `9B`, p. ej. `qwen3:4b`, `gemma3:4b`, `qwen3:8b`), registrarlos y ejecutar `Probar` para medir sus velocidades reales en CPU.
- [ ] **Opcional — optimizar `docker/Dockerfile` para rebuilds rápidos/offline:** instalar dependencias antes de copiar `src/` para que cambios solo en Python/HTML no necesiten acceso a PyPI.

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
- **Documentación clave:** [AGENTS.md](AGENTS.md) · [ADR-006](docs/decisions/ADR-006-catalogo-dinamico-gateways-sqlite.md) · [Guía de integración](docs/integration-guide.md)
