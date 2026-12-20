# Estudio empírico de modelos locales Ollama en DACNAS (Intel N150)

> **Fecha:** 18–20 de diciembre de 2026  
> **Host:** DACNAS (`192.168.1.147`) — Beelink mini PC con Intel N150  
> **Runtime:** Docker `smart-router-ollama` (`ollama 0.40.23`), inferencia 100 % CPU  
> **Decisiones derivadas:** [ADR-009](../decisions/ADR-009-modelo-local-unico-qwen3-8b-ollama.md) (reemplazada) y [ADR-010](../decisions/ADR-010-migracion-modelo-local-mimo-v2-6-9b.md) (vigente)

Este documento archiva la auditoría de hardware, las cuatro baterías reales de pruebas (con un solo modelo cargado en memoria cada vez) y el análisis térmico que motivaron primero la elección de `qwen3:8b` y, tras la Ronda 2 y el desempate final, la migración a **`mimo-v2.6:9b`** como modelo local único en **Smart Router LLM**.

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
- **`think: false` por defecto en `OllamaAdapter`** ([ollama.py](../../src/smart_router_llm/providers/ollama.py)): para familias `qwen3*`, `mimo-v2.6*` y `gemma4*`, evita que el modelo consuma cientos/miles de tokens ocultos de razonamiento en CPU o devuelva `content` vacío en salidas JSON estrictas y sondas cortas (`probe_model`).

---

## 3. Metodología de selección y principios de evaluación empírica

### Cómo se descubrieron los candidatos (por qué apareció `mimo-v2.6:9b`)
- El modelo ganador (**`mimo-v2.6:9b`**) **no salía en recomendaciones genéricas, listas populares ni comentarios habituales**.
- Surgió al **listar el catálogo completo de modelos de Ollama ordenado de más nuevos a más antiguos** y filtrar por los que tuvieran cuantización Q4 viable para `16 GB` de RAM en CPU (`<= 12B` de parámetros, tamaño en disco `<= 7,2 GB`). De esa revisión sistemática salieron los cuatro candidatos de la Ronda 2: `ministral-3:8b`, `qwen3.5:9b`, `mimo-v2.6:9b` y `gemma4:12b-it-qat`.

### Principio clave: no dar nada por supuesto ni fiarse de comentarios externos
- **Nunca elegir un modelo solo por reseñas, benchmarks públicos o reputación.** El rendimiento y la calidad real varían significativamente según el hardware (CPU vs GPU, canales de RAM, throttling térmico), la versión exacta de Ollama, la cuantización, el valor de `num_ctx`, el idioma (español), si el parámetro `think` se desactiva o no, y el tipo de tarea concreta.
- **Regla para futuros entornos:** en cualquier otro servidor, NAS, GPU o actualización mayor de Ollama/modelos, **hay que repetir baterías de pruebas reales con varios candidatos** bajo las mismas condiciones del entorno destino antes de tomar decisiones.

### Qué se probó y cómo se validó
- **Condiciones controladas:** ejecución secuencial estricta con **un solo modelo cargado a la vez** (`keep_alive: 0` + `ollama stop` + espera a `ollama ps` vacío antes y después), `num_ctx=8192`, `temperature=0` (determinista), esquema JSON estricto por parámetro `format` y `think=false` verificado con `thinking_chars=0` en los modelos con razonamiento.
- **Telemetría real cada `1,5 s`:** `MemAvailable` real en `/proc/meminfo`, uso de `swap`, memoria reportada por `ollama ps`/cgroup, temperatura del paquete CPU (`x86_pkg_temp`) y métricas nativas de Ollama (`load_duration`, `prompt_eval_duration`, `eval_duration`).
- **Dos baterías complementarias enfocadas en el uso real del homelab** (extracción desde PDFs en `market-advisor` / `crowd-radar`, ofertas de empleo/correos/HTML en `professional-advisor`, y tareas pequeñas/masivas descargadas de APIs gratuitas):
  - **Baterías 1 y 3 (largas, `10` puntos + `T3_think`):** `T1` (carga fría + clasificación de ticket urgente), `T2` (extracción contractual JSON con cifras distractoras, cita literal exacta carácter por carácter y trampa `null`) y `T3` (razonamiento multi-restricción entre 3 proveedores, probada tanto con `think=false` como con `think=true`).
  - **Baterías 2 y 4 (cortas, `34` puntos, `L1`–`L5`):** clasificación en lote de 4 tickets (`L1`), factura con trampa `null` (`L2`), oferta laboral (`L3`), resumen fiel en 3 puntos (`L4`) y filtrado de ítems cancelados + suma exacta (`L5`).
- **Inspección cualitativa obligatoria:** la puntuación automática no basta (por ejemplo, en `T3` valida solo `winner`/`disqualified`). Siempre se revisan a mano `evidence_importe` (detectando negritas Markdown `**...**` en `ministral-3:8b`) y `reason_short` (detectando cifras inventadas o interpretaciones erróneas de reglas).

---

## 4. Batería 1 — Comparativa de 8 modelos (3B a 14B, `num_ctx=8192`)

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

## 5. Batería 2 — Cara a cara ligero (`qwen2.5:3b` vs `qwen3:4b`, 5 tareas cortas)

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

## 6. Batería 3 — Ronda 2: nuevos candidatos Q4 (8B–12B, `num_ctx=8192`)

Tras aparecer nuevos modelos Q4 con capacidades multimodales y 256K de contexto nativo, se ejecutó la **misma batería T1/T2/T3/`T3_think`**, reutilizando el módulo exacto de la Batería 1 (`ollama 0.40.23`, `keep_alive: 0` + espera a `ollama ps` vacío entre modelos, `temperature: 0`, JSON estricto por esquema, `think: false` en los modelos con razonamiento comprobando `thinking_chars=0`). Duración total: **47 min 21 s**. Estabilidad global: `0` reinicios, `0` OOMs y **`0 MiB` de crecimiento de swap** en los 4 candidatos (línea base de swap previa al arranque: `15,89–15,90 MiB`).

| Modelo | Disco | `ollama_ps` *(8K)* | RAM real *(Δ `MemAvail`)* | `MemAvail` mín. | Swap *(pico / base)* | Temp. pico *(base)* | Carga fría | Prefill *(T2)* | Decode *(T2)* | T1 | T2 | T3 | Calidad *(T1 / T2 / T3)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen3:8b`** *(ctrl B1)* | 5,2 GB | 5.833 MiB | **5,85 GiB** | **6,73 GiB** | 1,25 MiB | 90,0 °C *(65)* | **16,16 s** | 8,91 tok/s | 3,09 tok/s | 33,47 s | 136,63 s | 264,91 s | **`2/2` · `5/5` · `3/3`** |
| **`ministral-3:8b`** | 6,0 GB | 6.043 MiB | 6,59 GiB | 5,89 GiB | 15,90 / 15,90 MiB | 87,0 °C *(45)* | 17,16 s | 8,86 tok/s | **3,21 tok/s** | **33,34 s** | 133,58 s | 256,47 s | `2/2` · `4/5`¹ · `3/3`¹ |
| **`qwen3.5:9b`** *(no-think)* | 6,6 GB | 6.035 MiB | 7,10 GiB | 5,39 GiB | 15,90 / 15,90 MiB | 90,0 °C *(64)* | 18,20 s | **9,68 tok/s** | 3,07 tok/s | 36,23 s | 122,55 s | 218,30 s | **`2/2` · `5/5` · `3/3`**² |
| **`mimo-v2.6:9b`** *(no-think)* | 6,6 GB | 6.035 MiB | 7,00 GiB | 5,50 GiB | 15,89 / 15,89 MiB | 90,0 °C *(66)* | 18,19 s | 9,33 tok/s | 3,08 tok/s | 33,93 s | **112,71 s** | **213,72 s** | **`2/2` · `5/5` · `3/3`**³ |
| **`gemma4:12b-it-qat`** *(no-think)* | 7,2 GB | 7.323 MiB | 8,68 GiB | 3,83 GiB | 15,89 / 15,89 MiB | 90,0 °C *(67)* | 21,02 s | 6,32 tok/s | 2,18 tok/s | 45,54 s | 174,59 s | 331,11 s | **`2/2` · `5/5` · `3/3`**⁴ |

**Detalle cualitativo (`parsed` / `reason_short`):**
- **¹ `ministral-3:8b` (T2 y T3):** en T2 rodeó `14850.50 EUR` con negritas Markdown (`**14850.50 EUR**`) dentro de `evidence_importe`, rompiendo la verificación de cita literal exacta. En T3 omitió el motivo de copias fuera de la UE y calculó `88.4` en lugar de `88.0`. Sin modo `thinking`.
- **² `qwen3.5:9b` (T3 no-think):** acertó ambos motivos de descalificación, pero escribió puntuaciones aproximadas (`86,4` frente a `75,3` en vez de `88,0` vs `76,5`).
- **³ `mimo-v2.6:9b` (T3 no-think):** acertó `winner="C"` / `disqualified="A"`, pero en `reason_short` sin razonamiento listó erróneamente *"SLA P1 de 25 min"* como incumplimiento (el límite era `<= 30 min`) y escribió `85,6 vs 78,5`. Se corrigió por completo al activar `think=true`.
- **⁴ `gemma4:12b-it-qat` (T3 no-think):** acertó ambos motivos de descalificación pero escribió `88,4` en vez de `88,0`; además baja `MemAvail` a `3,83 GiB` y tarda `5,5 min` en T3.

*(Nota técnica de `ollama show`: tanto `qwen3.5:9b` como `mimo-v2.6:9b` comparten arquitectura **`qwen35` (9,0B)** con proyector CLIP de **visión (`456M`)**, `tools`, `thinking` y **`256K`** de contexto nativo — frente a `40K` sin visión en `qwen3:8b` —; de ahí su tamaño idéntico en memoria `6.035 MiB`.)*

### Comparativa `think: true` (T3, `num_predict=768`, `timeout=600 s`)

| Modelo | Resultado | Tiempo | Tokens salida | Motivo parada | `thinking_chars` | Observación |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`qwen3:8b`** *(ctrl B1)* | **`3/3`** | `257,69 s` | `677` | `stop` | `1.770` | Calculó exactamente **`88 vs 76.5`**. |
| **`qwen3.5:9b`** | `0/3` | `260,12 s` | `768` | `length` | `2.394` | Agotó los 768 tokens razonando y no emitió JSON. |
| **`mimo-v2.6:9b`** | **`3/3`** | **`242,18 s`** | `713` | `stop` | `1.343` | **Más rápido que `qwen3:8b`**, ambos motivos exactos (ISO 27001 en trámite + Virginia/EE. UU.) y cálculo exacto **`88,0 vs 76,5`**. |
| **`gemma4:12b-it-qat`** | `0/3` | `600,10 s` | — | `timeout` | — | Expiró el timeout de `600 s` sin completar respuesta. |

---

## 7. Batería 4 — Desempate final (`qwen3:8b` vs `qwen3.5:9b` vs `mimo-v2.6:9b`, tareas cortas L1–L5)

Descartados `ministral-3:8b` y `gemma4:12b-it-qat`, se ejecutó exactamente la misma batería ligera de **5 tareas cortas en español** (`34` puntos, `think=false`, `num_ctx=8192`, `thinking_chars=0` en todos los casos) para desempatar los 3 finalistas en casos cotidianos (`crowd-radar`, facturas, ofertas de empleo, resúmenes, filtro negativo + suma):

| Tarea | `qwen3:8b` *(no-think)* | `qwen3.5:9b` *(no-think)* | **`mimo-v2.6:9b`** *(no-think)* | Detalle |
| :--- | :---: | :---: | :---: | :--- |
| **L1 — Clasificación lote** *(4 tickets)* | `11/12` (`83,7 s` · 154 tok) | `11/12` (`99,1 s` · 181 tok) | **`12/12`** (**`68,1 s`** · 86 tok) | `qwen3:8b` y `qwen3.5:9b` marcaron la consulta de horario (`id=3`) como `media` en vez de `baja`. |
| **L2 — Extracción factura corta** *(+ `null`)* | `6/6` (`59,7 s`) | `6/6` (`62,8 s`) | `6/6` (**`58,1 s`**) | Los 3 perfectos (`numero_pedido: null`). |
| **L3 — Oferta laboral** *(estilo `professional-advisor`)* | `7/7` (`64,7 s`) | `7/7` (`70,6 s`) | `7/7` (**`61,1 s`**) | Los 3 perfectos. |
| **L4 — Resumen fiel en 3 puntos** | `5/5` (`74,4 s`) | `5/5` (`77,0 s`) | `5/5` (**`68,3 s`**) | Los 3 fieles y concisos. |
| **L5 — Filtro negativo + suma exacta** | `4/4` (`32,8 s`) | `4/4` (`30,2 s`) | `4/4` (**`29,2 s`**) | Los 3 devolvieron `60.0`. |
| **TOTAL** | `33/34` | `33/34` | **`34/34`** | |
| **Tiempo total / RAM Δ / Min avail / Temp.** | `315,2 s` · **5,69 GiB** · **6,74 GiB** · **88 °C** *(base 47)* | `339,7 s` · 6,99 GiB · 5,50 GiB · 90 °C *(base 65)* | **`284,7 s`** · 6,98 GiB · 5,51 GiB · 90 °C *(base 66)* | `0 MiB` de crecimiento de swap en los 3 (`15,86 MiB`). |

Además de un *prefill* más ágil en documentos largos, **`mimo-v2.6:9b` emite JSON compacto** sin espacios ni saltos innecesarios (`86` tokens en L1 frente a `154` de `qwen3:8b` y `181` de `qwen3.5:9b`), reduciendo el tiempo total en CPU en un **`-10 %` en tareas cortas** y un **`-18 %` a `-19 %` en documentos largos**.

---

## 8. Análisis térmico: ¿riesgo de incendio? Limitación por tiempo vs por núcleos

- **Seguridad física:** el Intel N150 consume `15 W` sostenidos (`PL1`) bajo carga extrema y dispone de doble protección hardware: **throttling a `90 °C`** (por eso 7 modelos se clavaron exactamente en `90,0 °C`) y **apagado automático a `105 °C` (`TjMax`)**. No supone riesgo de incendio, y en reposo vuelve rápidamente a `~40 °C`.
- **Causa real de los 90 °C:** Beelink desbloquea el chip a `15 W` (2,5× su TDP nominal de `6 W`) y la Batería 1 mantuvo los 4 núcleos al 100 % con `AVX2` durante más de 1 hora sin pausa.
- **Limitación por tiempo (*cooldown* / espaciado) vs limitación de núcleos:**
  - **Limitar por tiempo** (encolar procesos nocturnos con pausa/enfriamiento entre peticiones, p. ej. `requests_per_minute` o ventana batch) **no reduce** el pico instantáneo de `90 °C` *dentro* de una sola petición de 3–4 minutos, pero **sí evita** el calor acumulado durante horas seguidas, sin sacrificar velocidad por petición.
  - **Limitar núcleos/hilos** (`OLLAMA_NUM_THREADS=2` o `3`, o `cpus` en Docker) o bajar `PL1` en el host es lo único que reduce el **pico instantáneo** durante una inferencia larga (a costa de algo de velocidad de *prefill*; en *decode* afecta menos por el cuello de banda *single-channel*).
  - **Decisión actual:** dado el bajo volumen esperado (procesos nocturnos puntuales), **no se limita por núcleos ni se añaden topes artificiales en Docker**. Si en el futuro los lotes nocturnos encadenan decenas de documentos seguidos, bastará con aplicar una pausa entre tareas o probar `OLLAMA_NUM_THREADS=2`/`3`.

---

## 9. Decisión final y lecciones aprendidas

1. **Modelo local único vigente: `mimo-v2.6:9b` (`6,6 GB` en disco, [ADR-010](../decisions/ADR-010-migracion-modelo-local-mimo-v2-6-9b.md)).**
   - Validado específicamente para las cargas reales del homelab: **extracción desde PDFs** (`market-advisor`, `crowd-radar`), **ofertas de empleo/correos/HTML** (`professional-advisor`) y **descarga de tareas pequeñas/masivas** fuera de las cuotas gratuitas de APIs cloud.
   - Único modelo de las cuatro baterías en obtener **pleno absoluto**: **`10/10`** en Batería 3 (con `think=false`, `-17,5 %` en T2 y `-19,3 %` en T3 frente a `qwen3:8b`), **`3/3` exacto (`88,0 vs 76,5`)** en `T3_think` (`242,2 s`, más rápido que `qwen3:8b`) y **`34/34`** en Batería 4 (`284,7 s`, más rápido en las 5 tareas).
   - Añade **`vision`** nativa (proyector CLIP 456M) y **`256K`** de contexto nativo (acotado a `8192` en Ollama para preservar RAM).
   - Deja **`5,50 GiB` libres** en DACNAS con **`0` swap nuevo**, manteniendo el resto del homelab con amplio margen.
   - *Nota práctica:* en razonamiento complejo con `think=false` puede cometer pequeños lapsus en la explicación textual; cuando una tarea exija aritmética o reglas encadenadas estrictas, conviene activar `think=true` o escalar a cloud (`gemini-3.8-flash`).
2. **Descartados y eliminados de DACNAS (quedando `/` en `38 GB` usados / `409 GB` libres, `9 %`):**
   - `qwen2.5:3b`: errores silenciosos al filtrar listas (L5: `1/4`).
   - `qwen3:4b`: falló `null` e inventó cifras en documentos de ~850–1.850 tokens.
   - `gemma3:4b`: errores graves de comprensión (`positivo` en error 500) y fidelidad en T3.
   - `qwen2.5:7b`: menos fiable en cita exacta sin ventaja clara de RAM/velocidad.
   - `gemma2:9b`: calidad inferior en flexibilidad (`8K` nativo, sin `think` ni `vision`).
   - `gemma3:12b` y `qwen2.5:14b`: rozan la RAM segura (`3,1–3,6 GiB` libres), activan swap (`143–152 MiB`), tardan `5,7–8,1 min` en T3.
   - `ministral-3:8b`: `9/10` (metió Markdown `**...**` dentro de la cita literal en T2), `88,4` en T3 y sin modo `thinking`.
   - `gemma4:12b-it-qat`: baja `MemAvail` a `3,83 GiB`, `331 s` en T3, timeout `600 s` en `T3_think` y `88,4` en T3.
   - `qwen3.5:9b`: `33/34` en L1–L5 (más lento que ambos rivales), `0/3` en `T3_think` (`length`) y cifras erróneas en T3 no-think.
   - `qwen3:8b` *(anterior ganador, ADR-009)*: superado por `mimo-v2.6:9b` en Batería 4 (`33/34` vs `34/34`), velocidad (`-10 %` a `-19 %`), `T3_think` (`257,7 s` vs `242,2 s`), ausencia de `vision` y menor contexto nativo (`40K` vs `256K`). Sigue siendo la opción más ligera (`5,85 GiB` RAM) si algún día la RAM se vuelve crítica.
3. **Valores empíricos registrados en `SmartRouterLLM` (`mimo-v2.6:9b`, `think=false`, `num_ctx=8192`):**
   - **Benchmark (T2 / T3):** `prefill ~9,2–9,4 tok/s`, `decode ~3,05–3,19 tok/s`, `cold_load ~18,2 s`.
   - **Probe en vivo (`/v1/router/models/ollama-local:mimo-v2.6-9b/probe`, 20/12/2026):** `prefill 9,44 tok/s` (`min 6,61 / max 12,27`), `decode 2,67 tok/s` (`min 1,87 / max 3,47`), `cold_load 17,43 s` (`min 13,07 / max 23,53`), estado `measured`, `healthy`, `unverified_fields=[]`.
