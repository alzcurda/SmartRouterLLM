# Estudio empírico de modelos locales Ollama en DACNAS (Intel N150)

> **Fecha:** 18–19 de diciembre de 2026  
> **Host:** DACNAS (`192.168.1.147`) — Beelink mini PC con Intel N150  
> **Runtime:** Docker `smart-router-ollama` (`ollama 0.40.23`), inferencia 100 % CPU  
> **Decisión derivada:** [ADR-009](../decisions/ADR-009-modelo-local-unico-qwen3-8b-ollama.md)

Este documento archiva la auditoría de hardware, las dos baterías reales de pruebas (con un solo modelo cargado en memoria cada vez) y el análisis térmico que motivaron la elección de **`qwen3:8b`** como modelo local único en **Smart Router LLM**.

---

## 1. Auditoría de hardware y recursos de DACNAS

| Recurso | Total / Especificación | Uso en reposo | Disponible real | Notas |
| :--- | :--- | :---: | :---: | :--- |
| **CPU** | Intel N150 (4 núcleos / 4 hilos, 0,7–3,6 GHz) | 2–3 % (`load avg: 0,12`) | ~97–98 % | Instrucciones `AVX2`, `AVX-VNNI`, `FMA`, `F16C`. Caché L2 `2M` / L3 `6M`. Gobernador `powersave`, `no_turbo=0`, `max_perf_pct=100`. |
| **Energía (RAPL)** | `intel-rapl:0` | — | — | TDP nominal `6 W`, pero Beelink lo configura con **`PL1 = 15 W`** sostenidos, **`PL2 = 20 W`** pico y `peak_power = 78 W`. |
| **Térmica** | `thermal_zone2` (`x86_pkg_temp`) | `39–40 °C` | — | Techo de throttling del firmware: **`90,0 °C`**. `TjMax` oficial Intel N150: **`105 °C`**. |
| **RAM** | `14,89 GiB` utilizables (`16 GB` DDR4 *single-channel*) | `2,3 GiB` (~15 %) | **`12,6 GiB`** (`MemAvailable`) | ~`10 GiB` en caché de disco reclamable; PSI memoria `0,00`. |
| **Swap** | `4,0 GiB` (`/swap.img`) | `24 KiB` (0 %) | `4,0 GiB` | Sin presión de swapping en reposo. |
| **Disco `/`** | `466 GB` | `33 GB` (8 %) antes de pruebas | `414 GB` | Aloja `/var/lib/docker/volumes/smart-router-llm_ollama_models`. Con los 8 modelos subió a `69 GB` (`378 GB` libres); tras dejar solo `qwen3:8b`, quedó en **`36 GB` usados / `410 GB` libres (9 %)**. |
| **Disco `/DATA`** | `916 GB` | `278 GB` (31 %) | `639 GB` | Almacenamiento multimedia/datos. |
| **iGPU** | Intel Alder Lake-N (`/dev/dri/renderD128`) | 0 % | Presente en host | Sin *passthrough* al contenedor `smart-router-ollama`. |
| **Docker** | 16 contenedores activos | ~`1,23 GiB` RAM | — | Mayores en reposo: `jellyfin` (`230 MiB`), `sonarr` (`178 MiB`), `smart-router-ollama` (`173 MiB`), `radarr` (`124 MiB`), `npm` (`98 MiB`), `smart-router-llm` (`52 MiB / 256 MiB`). |

---

## 2. Configuración aplicada en Ollama y Smart Router LLM

En [docker/docker-compose.yml](../../docker/docker-compose.yml) (servicio `ollama`):

```yaml
environment:
  TZ: Europe/Madrid
  OLLAMA_MAX_LOADED_MODELS: "1"
  OLLAMA_FLASH_ATTENTION: "1"
  OLLAMA_KV_CACHE_TYPE: "q8_0"
  OLLAMA_CONTEXT_LENGTH: "8192"
  OLLAMA_KEEP_ALIVE: "5m"
mem_limit: 11g
```

- **`OLLAMA_MAX_LOADED_MODELS=1`**: garantiza aislamiento en RAM (nunca coexisten dos modelos).
- **`OLLAMA_FLASH_ATTENTION=1` + `OLLAMA_KV_CACHE_TYPE=q8_0`**: reduce drásticamente la memoria del *KV cache* en contextos de hasta 8K.
- **`OLLAMA_CONTEXT_LENGTH=8192`**: acota el contexto efectivo por defecto para mantener la RAM predecible.
- **`mem_limit: 11g`**: red de seguridad frente a OOM global en el homelab.
- **`think: false` por defecto en `OllamaAdapter`** ([ollama.py](../../src/smart_router_llm/providers/ollama.py)): para familias `qwen3*`, evita que el modelo consuma cientos/miles de tokens ocultos de razonamiento en CPU o devuelva `content` vacío en salidas JSON estrictas y sondas cortas (`probe_model`).

---

## 3. Batería 1 — Comparativa de 8 modelos (3B a 14B, `num_ctx=8192`)

- **Metodología:** ejecución secuencial aislada (descarga explícita con `keep_alive: 0` + `ollama stop` y espera hasta `ollama ps` vacío antes y después de cada modelo). `temperature: 0`, salidas JSON estrictas por esquema (`format`). Muestreo cada `1,5 s` de `/proc/meminfo`, swap y `x86_pkg_temp`. Duración total: **1 h 02 min 24 s**.
- **Estabilidad global:** `0` reinicios, `0` OOMs en los 8 modelos.
- **Pruebas:**
  - **T1 (carga fría + clasificación, ~90–115 tokens entrada, `/2`):** ticket urgente con error 500 → `sentimiento: "negativo"`, `prioridad: "alta"`.
  - **T2 (extracción JSON + cita literal + trampa `null`, ~750–890 tokens, `/5`):** propuesta comercial en español con cifras distractoras y sin cláusula de penalización por retraso (`penalizacion_retraso: null` + subcadena exacta de `14850.50 EUR`).
  - **T3 (razonamiento multi-restricción, ~1.620–1.850 tokens, `/3`):** selección entre 3 proveedores (`A` descalificado por ISO 27001 en trámite y backups fuera de la UE; `C` ganador con `88,0` vs `B` con `76,5`).
  - **T3_think (extra solo `qwen3*`):** misma tarea T3 con `think: true` y `num_predict: 768`.

| Modelo | Disco | RAM real *(Δ `MemAvail`)* | `MemAvail` mín. | Swap pico | Temp. pico CPU | Carga fría | Prefill *(T2)* | Decode *(T2)* | T1 | T2 | T3 | Calidad *(T1 / T2 / T3)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen2.5:3b`** | 1,9 GB | 2,25 GiB | 10,35 GiB | 1,25 MiB | 82,0 °C *(base 46)* | 2,56 s | 23,1 tok/s | 7,9 tok/s | 9,11 s | 52,68 s | 106,36 s | `2/2` · `4/5`¹ · `3/3` |
| **`qwen3:4b`** *(no-think)* | 2,5 GB | 3,40 GiB | 9,18 GiB | 1,25 MiB | 90,0 °C *(base 60)* | 8,09 s | 16,17 tok/s | 5,59 tok/s | 16,99 s | 85,19 s | 159,72 s | `2/2` · `4/5`² · `3/3`² |
| **`gemma3:4b`** | 3,4 GB | 3,82 GiB | 8,75 GiB | 1,25 MiB | 90,0 °C *(base 65)* | 10,41 s | 20,02 tok/s | 6,1 tok/s | 18,91 s | 56,98 s | 106,63 s | `1/2`³ · `5/5` · `3/3`³ |
| **`qwen2.5:7b`** | 4,7 GB | 4,97 GiB | 7,58 GiB | 1,25 MiB | 90,0 °C *(base 65)* | 14,41 s | 9,99 tok/s | 3,56 tok/s | 29,56 s | 120,64 s | 224,56 s | `2/2` · `4/5`¹ · `3/3` |
| **`qwen3:8b`** *(no-think)* | 5,2 GB | **5,85 GiB** | **6,73 GiB** | **1,25 MiB** | 90,0 °C *(base 65)* | **16,16 s** | **8,91 tok/s** | **3,09 tok/s** | **33,47 s** | **136,63 s** | **264,91 s** | **`2/2` · `5/5` · `3/3`** |
| **`gemma2:9b`** | 5,4 GB | 6,98 GiB | 5,62 GiB | 1,25 MiB | 90,0 °C *(base 66)* | 16,66 s | 8,29 tok/s | 2,68 tok/s | 34,48 s | 137,27 s | 255,98 s | **`2/2` · `5/5` · `3/3`** |
| **`gemma3:12b`** | 8,2 GB | 9,02 GiB | 3,56 GiB | 151,5 MiB | 90,0 °C *(base 66)* | 25,53 s | 5,95 tok/s | 2,08 tok/s | 51,67 s | 192,13 s | 343,96 s | **`2/2` · `5/5` · `3/3`**⁴ |
| **`qwen2.5:14b`** | 9,0 GB | 9,63 GiB | 3,09 GiB | 142,71 MiB | 90,0 °C *(base 65)* | 29,52 s | 4,75 tok/s | 1,75 tok/s | 61,86 s | 271,06 s | 483,72 s | **`2/2` · `5/5` · `3/3`** |

**Detalle real de los fallos y alucinaciones:**
- **¹ `qwen2.5:3b` y `qwen2.5:7b` (T2):** acertaron todos los campos y `penalizacion_retraso: null`; solo perdieron 1 punto por capitalizar `"El importe..."` en lugar de la subcadena literal `"el importe..."`.
- **² `qwen3:4b` (T2 y T3):** en T2 **sí falló** la trampa `null`, copiando la cláusula de renovación automática en `penalizacion_retraso`. En T3 acertó las letras, pero inventó las cifras `"94.2"` y `"39.200 EUR"` en la explicación.
- **³ `gemma3:4b` (T1 y T3):** en T1 clasificó un error 500 urgente con cierre fiscal como `"sentimiento": "positivo"`. En T3 afirmó erróneamente *"datos primarios en EEUU"* cuando los primarios estaban en Alemania (UE) y solo las copias frías iban a Virginia.
- **⁴ `gemma3:12b` (T3):** acertó `winner`/`disqualified`, pero escribió puntuación `"89.4"` en vez de `"88.0"`.

*(Nota sobre tokenización: sobre el mismo texto exacto de T3, Gemma generó `1.622–1.666` tokens de entrada frente a `1.844–1.852` en Qwen, lo que explica tiempos totales algo menores a igual velocidad tok/s.)*

### Comparativa `think: true` (T3, `num_predict=768`)

| Modelo | Resultado | Tiempo | Tokens salida | Motivo parada | `thinking_chars` | Observación |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`qwen3:4b`** | `0/3` | `179,23 s` | `768` | `length` | `2.478` | Agotó el presupuesto de tokens razonando y no emitió JSON. |
| **`qwen3:8b`** | **`3/3`** | `257,69 s` | `677` | `stop` | `1.770` | **Único modelo de toda la batería** que calculó exactamente **`88 vs 76.5`** en su justificación. |

*(En el muestreo `ollama_ps` de la Batería 1, `qwen3:8b` ocupó `5.833 MiB` en `context_length: 8192` con `size_vram: 0`; `qwen2.5:14b` alcanzó `9.664 MiB`.)*

---

## 4. Batería 2 — Cara a cara ligero (`qwen2.5:3b` vs `qwen3:4b`, 5 tareas cortas)

Para comprobar si `qwen2.5:3b` fallaba solo por el peso de la Batería 1, se ejecutó una segunda batería aislada de **5 tareas cortas en español (175–347 tokens)** con JSON estricto (`34` puntos totales, `num_ctx=8192`, `think=false` en `qwen3:4b`, `thinking_chars=0` en todos los casos):

| Tarea | `qwen2.5:3b` | `qwen3:4b` *(no-think)* | Detalle |
| :--- | :---: | :---: | :--- |
| **L1 — Clasificación lote** *(4 tickets)* | `11/12` (`34,16 s`) | **`12/12`** (`45,22 s`) | `3b` marcó una pregunta de horario como prioridad `media` (esperada `baja`). |
| **L2 — Extracción factura corta** *(+ `null`)* | `6/6` (`23,15 s`) | `6/6` (`31,45 s`) | Ambos perfectos (incluido `numero_pedido: null`). |
| **L3 — Oferta laboral** *(estilo `crowd-radar`)* | `7/7` (`26,03 s`) | `7/7` (`36,06 s`) | Ambos perfectos. |
| **L4 — Resumen fiel en 3 puntos** | `5/5` (`26,26 s`) | `5/5` (`42,91 s`) | Ambos cumplen; `4b` redactó un resumen más completo. |
| **L5 — Filtro negativo + suma exacta** | **`1/4`** (`13,89 s`) | **`4/4`** (`20,99 s`) | **`3b` omitió en silencio el 4.º ítem válido** (`Cable red Cat6: 10.50 EUR`) tras descartar `Teclado USB (CANCELADO)`, devolviendo `49.50` en vez de `60.00`. |
| **TOTAL** | **`30/34`** | **`34/34`** | |
| **Tiempo total / RAM / Temp.** | `123,49 s` · `2,14 GiB` · `76 °C` *(base 40)* | `176,63 s` · `3,13 GiB` · `86 °C` *(base 57)* | `load_s`: `6,09 s` (`3b`) vs `8,15 s` (`4b`). |

---

## 5. Análisis térmico: ¿riesgo de incendio? Limitación por tiempo vs por núcleos

- **Seguridad física:** el Intel N150 consume `15 W` sostenidos (`PL1`) bajo carga extrema y dispone de doble protección hardware: **throttling a `90 °C`** (por eso 7 modelos se clavaron exactamente en `90,0 °C`) y **apagado automático a `105 °C` (`TjMax`)**. No supone riesgo de incendio, y en reposo vuelve rápidamente a `~40 °C`.
- **Causa real de los 90 °C:** Beelink desbloquea el chip a `15 W` (2,5× su TDP nominal de `6 W`) y la Batería 1 mantuvo los 4 núcleos al 100 % con `AVX2` durante más de 1 hora sin pausa.
- **Limitación por tiempo (*cooldown* / espaciado) vs limitación de núcleos:**
  - **Limitar por tiempo** (encolar procesos nocturnos con pausa/enfriamiento entre peticiones, p. ej. `requests_per_minute` o ventana batch) **no reduce** el pico instantáneo de `90 °C` *dentro* de una sola petición de 3–4 minutos, pero **sí evita** el calor acumulado durante horas seguidas, sin sacrificar velocidad por petición.
  - **Limitar núcleos/hilos** (`OLLAMA_NUM_THREADS=2` o `3`, o `cpus` en Docker) o bajar `PL1` en el host es lo único que reduce el **pico instantáneo** durante una inferencia larga (a costa de algo de velocidad de *prefill*; en *decode* afecta menos por el cuello de banda *single-channel*).
  - **Decisión actual:** dado el bajo volumen esperado (procesos nocturnos puntuales), **no se limita por núcleos ni se añaden topes artificiales en Docker**. Si en el futuro los lotes nocturnos encadenan decenas de documentos seguidos, bastará con aplicar una pausa entre tareas o probar `OLLAMA_NUM_THREADS=2`/`3`.

---

## 6. Decisión final y lecciones aprendidas

1. **Modelo local único: `qwen3:8b` (`5,2 GB` en disco).**
   - Aunque `qwen3:4b` ganó a `qwen2.5:3b` en tareas cortas (`34/34` vs `30/34`), mantener dos modelos locales en un NAS con `OLLAMA_MAX_LOADED_MODELS=1` provoca **recargas en frío de `8–16 s`** cada vez que el router alterna entre peticiones ligeras y pesadas.
   - `qwen3:8b` obtuvo **pleno (`10/10`)** en la Batería 1 con `think=false`, deja **`6,73 GiB` libres** con **`0` swap real** (`1,25 MiB`), ofrece **32K** de contexto nativo (limitado a `8192` en Ollama) y permite activar `think=true` si un caso puntual exige cálculo o razonamiento exacto (`88 vs 76.5`).
2. **Descartados y eliminados de DACNAS (~35 GB liberados):**
   - `qwen2.5:3b`: errores silenciosos al filtrar listas (L5: `1/4`).
   - `qwen3:4b`: falló `null` e inventó cifras en documentos de ~850–1.850 tokens.
   - `gemma3:4b`: errores graves de comprensión (`positivo` en error 500) y fidelidad en T3.
   - `qwen2.5:7b`: menos fiable en cita exacta que `qwen3:8b` sin ventaja clara de RAM/velocidad.
   - `gemma2:9b`: calidad idéntica a `qwen3:8b`, pero `+1,1 GiB` RAM, tope arquitectónico `8K` y sin modo `think` conmutable.
   - `gemma3:12b` y `qwen2.5:14b`: rozan la RAM segura (`3,1–3,6 GiB` libres), activan swap (`143–152 MiB`), tardan `5,7–8,1 min` por petición larga y no superaron a `qwen3:8b` en la batería.
3. **Valores empíricos iniciales para `SmartRouterLLM` (`qwen3:8b`, `think=false`, `num_ctx=8192`):**
   - `prefill_tokens_per_s`: `min 6.5` / `expected 8.9` / `max 11.0`
   - `decode_tokens_per_s`: `min 2.2` / `expected 3.1` / `max 4.0`
   - `cold_load_s`: `min 12.0` / `expected 16.2` / `max 22.0`
