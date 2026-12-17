# ADR-006: Gestión dinámica de API Gateways (proveedores) y modelos en SQLite

- **Estado:** Aceptada
- **Fecha:** 2026-12-17
- **Fase:** Evolución post-Fase 4 (Consola de Administración)

## Contexto

En las Fases 1–4, el catálogo de modelos se cargaba únicamente desde `config/models.yaml` al arrancar el contenedor (montado como solo lectura `:ro`). Sin embargo, en la operación diaria del NAS todos los orígenes de modelos (Ollama local, Gemini API, OpenAI, Anthropic, servidores OpenAI-compatible) actúan de forma uniforme como **API Gateways / Proveedores**.

Tener que editar YAML por SSH, ejecutar `ollama pull` a mano y reiniciar el contenedor dificulta:
- Arrancar una instalación nueva vacía y configurarla desde la web.
- Dar de alta un API Gateway una sola vez y descubrir qué modelos ofrece en vivo (`/api/tags` en Ollama, `/models` en Gemini/OpenAI).
- Activar, desactivar, probar y calibrar modelos en caliente desde `/ui`.

## Decisión

1. **Modelo de dos niveles persistido en SQLite (`data/smart_router.db`):**
   - Tabla **`providers`** (API Gateways): `provider_id`, `name`, `adapter_type` (`ollama` | `gemini` | `openai` | `openai_compatible` | `anthropic`), `endpoint`, `auth_type`, `auth_env_var`, `auth_header_name`, `default_privacy_levels_json`, `is_enabled`, `created_at`, `updated_at`.
   - Tabla **`registered_models`**: `model_id`, `provider_id` (FK a `providers`), `enabled`, `config_json` (serialización Pydantic completa de `ModelEntry`), `created_at`, `updated_at`.
2. **Seguridad de credenciales sin concesiones:**
   - Las claves de proveedores **nunca se guardan en claro en SQLite**: cada gateway referencia únicamente el nombre de una variable de entorno (`auth_env_var`, p. ej. `GEMINI_API_KEY`). La UI muestra qué variables `*_API_KEY` están presentes (`SET`) sin exponer jamás su valor.
3. **Recarga en caliente y arranque sin YAML obligatorio:**
   - Si no existe `config/models.yaml`, el servicio arranca igualmente limpio (0 modelos) listo para administrarse desde `/ui`.
   - Si existe `config/models.yaml` y las tablas `providers` / `registered_models` están vacías en el primer arranque, se importa automáticamente como semilla inicial a SQLite.
   - Cualquier alta, edición, activación/desactivación o borrado desde `/v1/router/providers/*` o `/v1/router/models/*` actualiza en caliente el `ModelRegistryConfig` en memoria sin reiniciar Docker.
4. **Descubrimiento, descarga en Ollama y micro-calibración (`probe`):**
   - `GET /v1/router/providers/{provider_id}/discover`: consulta en vivo `/api/tags` (Ollama) o `/models` (Gemini/OpenAI-compatible) devolviendo los modelos disponibles e indicando cuáles ya están registrados.
   - `POST /v1/router/providers/{provider_id}/ollama/pull`: descarga un tag de Ollama desde la consola de administración.
   - `POST /v1/router/models/{model_id}/probe`: ejecuta una comprobación rápida real contra el modelo para verificar conectividad y medir latencia / `prefill` / `decode` / `cold_load`.

## Consecuencias

- **Positivas:**
  - Administración integral desde `/ui` sin reiniciar el contenedor ni tocar YAML.
  - Descubrimiento real de modelos vigentes en cada gateway (elimina errores por modelos obsoletos).
  - Mantiene las credenciales 100 % fuera de la base de datos y de los logs.
- **Negativas:**
  - `config/models.yaml` pasa a ser una semilla opcional de arranque; una vez inicializado SQLite, la fuente de verdad operativa es `data/smart_router.db` (respaldado en el volumen persistente `/app/data`).
