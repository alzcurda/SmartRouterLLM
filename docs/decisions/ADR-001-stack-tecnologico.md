# ADR-001: Stack tecnológico y modelo de despliegue

- **Estado:** Aceptada
- **Fecha:** 2026-12-17
- **Fase:** Fase 0 — Investigación y decisiones

## Contexto

Smart Router LLM actuará como gateway y motor de decisión de modelos de IA. Su primer entorno de despliegue es un mini PC Beelink con Intel N150 (4 núcleos, sin GPU dedicada), 16 GB de RAM DDR4 single-channel y ~14 contenedores Docker ya en ejecución bajo Ubuntu headless + CasaOS.

Restricciones clave de `AGENTS.md`:

- **Objetivo de memoria:** < 200 MB de RAM en reposo y mínimo uso de CPU.
- **Despliegue:** un solo contenedor principal reproducible en `docker-compose.yml`, compatible con CasaOS.
- **Hoja de ruta:** el MVP es determinista (reglas duras + heurísticas), pero la Fase 3 introduce evaluación con *golden sets*, *shadow mode*, calibración estadística y clasificadores ligeros entrenables.
- **Entorno de desarrollo local detectado:** Python 3.13, Node.js, Git 2.56 y Docker 29.10 disponibles en la máquina de desarrollo.

## Opciones evaluadas

### Opción A: Python 3.12+/3.13 + FastAPI + Pydantic v2 + `httpx` + SQLite (`aiosqlite`)
- **Pros:**
  - Un único lenguaje desde el MVP (Fase 1) hasta el bucle de aprendizaje offline y clasificadores ligeros (Fase 3).
  - Ecosistema maduro para validación JSON Schema, tokenización, análisis de texto y pruebas (`pytest`).
  - Sin dependencias pesadas (en especial sin LiteLLM ni ORMs como Prisma/SQLAlchemy), un proceso Uvicorn con 1 worker consume típicamente ~45–80 MB RSS en reposo, muy por debajo del límite de 200 MB.
  - `asyncio` + `httpx.AsyncClient` maneja con holgura peticiones concurrentes hacia APIs externas y streaming SSE con consumo mínimo de CPU.
- **Contras:**
  - Mayor consumo de RAM que un binario estático en Go o Rust (~15–35 MB), aunque cómodamente dentro del presupuesto.
  - Exige disciplina en las dependencias instaladas para no inflar la imagen Docker ni el consumo base.

### Opción B: Go (o Rust) para el gateway + Python aparte para Fase 3
- **Pros:**
  - Consumo mínimo de RAM (~15–35 MB) y latencia de proxy prácticamente nula.
  - Binario único muy fácil de empaquetar.
- **Contras:**
  - Duplica el stack técnico (mantener lógica de scoring/features idéntica entre Go en producción y Python en evaluación/entrenamiento de Fase 3, riesgo de *training-serving skew*).
  - Menor velocidad de iteración para validadores dinámicos, esquemas JSON complejos y experimentación de políticas.

### Opción C: TypeScript / Node.js (Fastify / Hono)
- **Pros:**
  - Buen rendimiento I/O y tipado con Zod.
- **Contras:**
  - Misma fractura de ecosistema respecto a Fase 3 (análisis de datos, calibración, clasificadores ligeros en Python).
  - Consumo de RAM en reposo similar al de Python ligero.

## Decisión

Adoptar **Opción A**:

- **Lenguaje:** Python 3.12+ (compatible con 3.13 en desarrollo y `python:3.12-slim` o `3.13-slim` en Docker).
- **API HTTP:** FastAPI + Uvicorn (**1 solo worker**).
  - Un único proceso asíncrono es deliberado: evita multiplicar la memoria base por N workers y permite coordinar en memoria la cola con prioridades y agrupación por modelo para Ollama (Fase 2) sin necesitar Redis ni un broker externo.
- **Validación y configuración:** Pydantic v2 + `pydantic-settings` + PyYAML + `jsonschema`.
- **Cliente HTTP:** `httpx` asíncrono con *connection pooling* y soporte nativo de streaming.
- **Persistencia:** SQLite en modo `WAL` vía `aiosqlite` y SQL explícito con migraciones versionadas (sin ORM pesado).
- **Calidad y empaquetado:** `pyproject.toml`, `ruff` (linter + formateador), `mypy` (tipado estático estricto en el core), `pytest` + `pytest-asyncio` + `respx` (mocking de `httpx`).

## Consecuencias

- **Positivas:**
  - Un único contenedor principal sin servicios auxiliares obligatorios (sin Postgres ni Redis).
  - Mismo código de extracción de señales (`analyzer`) y políticas (`policy`) en tiempo real y en evaluación offline / *shadow mode* (Fase 3).
  - Arranque rápido y despliegue directo en CasaOS vía `docker-compose.yml`.
- **Negativas / Riesgos a vigilar:**
  - Habrá que medir el consumo real de RAM RSS dentro del contenedor al cerrar la Fase 1 (criterio de aceptación del MVP) y añadir un control en CI/documentación antes de incorporar nuevas dependencias pesadas.
  - Con 1 solo worker, cualquier cómputo CPU-intensivo futuro (p. ej., tokenización masiva o inferencia de un clasificador local en Fase 3) deberá ejecutarse en `asyncio.to_thread` para no bloquear el *event loop*.
