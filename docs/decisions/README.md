# Registro de Decisiones de Arquitectura (ADRs)

Este directorio recoge las decisiones técnicas no triviales de **Smart Router LLM**. Cada ADR documenta el contexto, las alternativas evaluadas, la decisión adoptada, sus consecuencias y los puntos abiertos pendientes de validación.

## Índice

| ID | Título | Estado | Fase |
|---|---|---|---|
| [ADR-001](ADR-001-stack-tecnologico.md) | Stack tecnológico y modelo de despliegue | Aceptada | Fase 0 |
| [ADR-002](ADR-002-evaluacion-librerias-y-adaptadores.md) | Evaluación de LiteLLM, RouteLLM, Semantic Router y estrategia de adaptadores | Aceptada | Fase 0 |
| [ADR-003](ADR-003-registro-de-modelos-yaml.md) | Formato declarativo del registro de modelos y políticas (YAML) | Aceptada | Fase 0 |
| [ADR-004](ADR-004-esquema-de-logs-y-telemetria.md) | Esquema de persistencia, telemetría y retención de contenido | Aceptada | Fase 0 |
| [ADR-005](ADR-005-contrato-api-y-metadatos.md) | Contrato de API OpenAI-compatible, metadatos de enrutado y modos `estimate`/`confirm` | Aceptada | Fase 0 |
| [ADR-006](ADR-006-catalogo-dinamico-gateways-sqlite.md) | Gestión dinámica de API Gateways (proveedores) y modelos en SQLite | Aceptada | Post-Fase 4 |
| [ADR-007](ADR-007-backoff-rate-limit-local-only.md) | Backoff en el mismo modelo, límite local de peticiones/min y cabecera `x-local-only` | Aceptada | Post-Fase 4 |
| [ADR-008](ADR-008-historico-descubrimiento-salud-circuit-breaker.md) | Histórico de descubrimiento por gateway, salud de modelos y circuit breaker | Aceptada | Post-Fase 4 |
| [ADR-009](ADR-009-modelo-local-unico-qwen3-8b-ollama.md) | Modelo local único `qwen3:8b` en Ollama y `think=false` por defecto | Reemplazada | Post-Fase 4 |
| [ADR-010](ADR-010-migracion-modelo-local-mimo-v2-6-9b.md) | Migración del modelo local único de Ollama a `mimo-v2.6:9b` | Aceptada | Post-Fase 4 |

## Estados posibles

- **Propuesta**: redactada durante la fase de diseño; pendiente de revisión o confirmación del usuario.
- **Aceptada**: vigente y aplicada en la implementación.
- **Reemplazada**: sustituida por una ADR posterior (se enlaza la nueva).
