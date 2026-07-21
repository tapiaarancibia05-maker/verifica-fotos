# Bitácora — Verifica Fotos

Registro cronológico de trabajo. **Actualizar en cada sesión/cambio** junto con `PROMPT_MAESTRO.md`.

Formato por entrada:

```
## YYYY-MM-DD — título breve
- Qué se hizo
- Decisiones / desviaciones
- Tests / verificación
- Pendiente inmediato
```

---

## 2026-07-20 — Guarda todo: informes cliente + técnico

### Qué se hizo
- Creado `INFORME_TECNICO_HANDOFF.md` (handoff técnico bloques 4–6 + BD).
- Creado `INFORME_CLIENTE.md` + `INFORME_CLIENTE.pdf` (avance simple para mostrar al cliente).
- Documentación viva actualizada; commit + push ("Guarda todo").

### Pendiente inmediato
- Usuario: fotos en `bench_real/BD2/`.
- Decidir integración ORB / GUI.

---

## 2026-07-20 — Guarda todo + carpeta BD2

### Qué se hizo
- Creada `bench_real/BD2/` (vacía, gitignored) para el próximo lote de fotos de prueba.
- Usuario validó matches de BD: los 34 pares OK (incl. 2945↔2957).
- Documentación viva actualizada; commit + push ("Guarda todo").

### Estado técnico consolidado
- ORB all-pairs sobre montón único funciona bien en este set.
- CLIP solo / CLIP→ORB no alcanzan el techo ORB (cobertura).
- `core/comparador.py` default aún sin ORB integrado.

### Pendiente inmediato
- Usuario: copiar 2º grupo de fotos a `bench_real/BD2/`.
- Luego: `python experimentos/exp_bd_matches.py` adaptado a BD2 (o parámetro carpeta).
- Decidir integración ORB en producción / GUI.

---

## 2026-07-20 — Prueba operacional: carpeta BD (montón único)

- `bench_real/BD/`: 39 fotos mezcladas (28 JPG + 11 HEIC), sin etiquetas.
- `experimentos/exp_bd_matches.py`: ORB all-pairs, umbral ≥15.
- **34 pares** match; **11 clusters**; **11/11** pares de `pares.csv` recuperados.
- ~68 s (741 cmp, ~92 ms/cmp).
- Salidas: `resultados_bd_matches.csv`, `resumen_bd_matches.md`

---

## 2026-07-20 — Bloque 6: pipeline CLIP→ORB

### Resultado
| Config | Recall | FP |
|--------|--------|-----|
| (a) CLIP solo | 0% | 50% |
| (b) ORB brute @≥15 | **100%** | **0%** |
| (c) CLIP top-10 → ORB @≥15 | **72.7%** | **0%** |

- Cobertura CLIP: k=3/5 **63.6%**, k=10 **81.8%**. pHash-amplio no ayuda.
- Fuera de top-10: IMG_2946, IMG_2951.
- Criterio pipeline ≥90%: **NO** (techo = cobertura CLIP).
- Lectura: no integrar CLIP→ORB aún; ORB brute sí es viable con base chica; hay que mejorar retrieval de candidatos.

### Archivos
- `experimentos/exp_pipeline_candidatos.py`, `resultados_pipeline.csv`, `resumen_pipeline.md`

---

## 2026-07-20 — GT final: 2946→183135 → ORB 100%/FP0

- Confirmado usuario: IMG_2946 = `20260720_183135.jpg` (no 182606).
- Quitado `183135` de `originales_nuevas` (duplicado; queda en `archivo_base`).
- **ORB @ inliers≥15: recall 100% (11/11), FP=0/4.** SIFT top1 también 11/11 pero FP altos en nuevas.

---

## 2026-07-20 — Corrección GT: 2954→180819 (distinta de 2952→180834)

- Usuario: 2954 ≠ 2952; pares reales 2954↔180819 y 2952↔180834.
- Re-corrida features: **ORB≥15 → recall 90.9% (10/11), FP=0**. Único FN: IMG_2946.

---

## 2026-07-20 — Bloque 5b+: pares.csv corregido por visual matches

### Corrección GT (usuario confirmó visualmente matches_visual/)
| Recaptura | Antes | Ahora |
|-----------|-------|-------|
| IMG_2945 | 182659 | **181544** |
| IMG_2949 | 181056 | **181102** |
| IMG_2951 | 182628 | **180902** |
| IMG_2952 | 180902 | **180834** |
| IMG_2955 | 181102 | **181252** |

2954 se dejó en 180834 (misma escena que 2952); border↔180819 sigue siendo DEGEN, no se cambió.

### Re-corrida features
- **ORB @ inliers≥15: recall 81.8% (9/11), FP=0/5 → criterio éxito CUMPLIDO**
- SIFT: mismo recall top1 pero FP altos en nuevas
- FN: 2946, 2954
- Lectura: justifica pipeline candidatos → verificador geométrico

---

## 2026-07-20 — Bloque 5b: diagnóstico anomalías inliers

### Qué se hizo
- `experimentos/exp_diagnostico_matches.py`
- Visuales solo-inliers en `experimentos/matches_visual/` (10 casos)
- CSV: `resultados_diagnostico.csv`, `resultados_features_sanos.csv`
- MD: `resumen_diagnostico.md`
- **`pares.csv` no modificado** (usuario corrige mirando visuals)

### Hallazgo clave
Las 5 anomalías (910/484/399/305/252) pasan anti-degeneración (dispersión + det H OK). Visualmente los matches conectan estructuras reales (cables/mufas), no cielo caótico → **probable error de etiquetado o misma escena**, no homografía degenerada.

| Caso | inl | sanos | degen? |
|------|-----|-------|--------|
| 2952↔180834 | 910 | 910 | NO |
| 2955↔181252 | 484 | 484 | NO |
| 2949↔181102 | 399 | 399 | NO |
| 2945↔181544 | 305 | 305 | NO |
| 2951↔180902 | 252 | 252 | NO |
| TP 2947/2950/2957 | altos | altos | NO |
| TP 2948 | 207 | 0 | SI (frac_b=0.18&lt;0.2) |
| border 2954↔180819 | 59 | 0 | SI (frac_b baja) |

### Curva sanos (SIFT)
- Raw: recall 36.4%, FP 80–100%
- Sanos: recall **27.3%** (3/11), FP **0%** @≥15 (pierde TP 2948 por umbral de dispersión estricto)

### Pendiente usuario
Revisar `matches_visual/anomalia_*.jpg` y corregir `pares.csv` donde corresponda.

---

## 2026-07-20 — Bloque 5: SIFT/ORB+RANSAC + dedup base

### Qué se hizo
- `experimentos/exp_features_locales.py` (sin CLIP/torch; CLAHE + SIFT/ORB + Lowe 0.75 + RANSAC).
- `experimentos/exp_dedup_base.py` → `clusters_base.csv`.
- Salidas: `resultados_features.csv`, `resumen_features.md`.

### Dedup
- 23 fotos → **22 clusters**; único multi: `181544`↔`181547` (pHash≤10).

### Features — resultado clave
| Detector | Mejor umbral (FP=0 priorizado) | Recall | FP |
|----------|--------------------------------|--------|-----|
| ORB | ≥15 | **36.4%** (4/11) | **0/5** |
| SIFT | — | 36.4% top1 OK | FP altos (80–100%) |

Éxitos fuertes (sep≫0): 2947, 2948, 2950, 2957. Fallos: verdadero con 0–26 inliers y falso con cientos.

### Criterio éxito (≥70% recall, FP=0)
**NO alcanzado.**

### Lectura
Señal útil como verificador parcial (casi binaria cuando hay match), insuficiente sola como ranker. No integrar aún a `comparador` default. Siguiente: OCR TOA o pipeline candidatos→verificador medido explícitamente.

### Tiempos
- SIFT ~134 ms/cmp mediana; ORB ~93 ms/cmp.

### Archivos
- `experimentos/exp_features_locales.py`, `exp_dedup_base.py`, CSVs/MD, `PROMPT_MAESTRO.md`, `BITACORA.md`

---

## 2026-07-20 — Informe handoff Bloque 4 guardado en repo

- Creado `INFORME_BLOQUE4_HANDOFF.md` (informe autocontenido para pegar a otro agente / Claude).

---

## 2026-07-20 — Revisión pares media + acierto hermano en experimentos

### Qué se hizo
- Revisión visual de las 6 filas `confianza=media` en `bench_real/pares.csv`.
- **Única corrección:** `IMG_2951.HEIC` → `20260720_182628.jpg` (antes 182650; CLIP y sospecha del usuario apuntaban mal).
- Resto medias **confirmadas:** 2947→181547, 2948→181126, 2952→180902, 2955→181102, 2957→181544.
- Grupo escalera-roja: `181544`↔`181547` pHash=**8** (hermanos reales); `181546` más lejana (28–32).
- Métrica nueva: acierto si top1 = original **o** casi-duplicado (pHash≤10 o cos≥0.97) — `experimentos/_util.es_acierto_hermano` + tablas en `exp_combinacion.py`.

### Tabla 4 (pares corregidos)
| config | recall det. | top1 hermano | TP_op (pos+hermano) | FP |
|--------|-------------|--------------|---------------------|-----|
| actual | 0% | 45.5% (5/11) | 0% | 40% |
| rectif | 0% | 45.5% | 0% | 40% |
| margen | 9.1% | 45.5% | 9.1% (IMG_2957) | 40% |
| ambos | 9.1% | 45.5% | 9.1% | 40% |

### Lectura
- CLIP top1 acierta el grupo correcto ~45% (exacto+hermano); el resto son confusiones poste/mufa (causa B).
- Detección por umbrales sigue ~0%: el fallo no es solo el mapeo del par.
- Rectificación sigue 0/11. No integrar aún.

### Archivos
- `bench_real/pares.csv`, `experimentos/_util.py`, `experimentos/exp_combinacion.py`, docs

---

## 2026-07-20 — Bloque 4: experimentos rectificación + margen (pares reales)

### Qué se hizo
- Guardado `bench_real/pares.csv` (11 pares ground-truth del usuario: HEIC ↔ JPG).
- Añadido `opencv-python-headless` y carpeta `experimentos/`:
  - `exp_rectificacion.py` → `resultados_rectificacion.csv`
  - `exp_margen_robusto.py` → `resultados_margen.csv`
  - `exp_combinacion.py` → `resultados_combinacion.csv`
- **Sin cambiar** el comportamiento default de `core/comparador.py`.

### Resultados (tabla 4 configs)
| config | recall | prec | FP |
|--------|--------|------|-----|
| (a) actual | 0.0% | 0.0% | 40% (TP 0/11, FP 2/5) |
| (b) solo rectificación | 0.0% | 0.0% | 40% |
| (c) solo margen robusto | 9.1% | 33.3% | 40% (TP 1/11 = IMG_2957) |
| (d) ambos | 9.1% | 33.3% | 40% |

### Hallazgos
- **Rectificación 0/11:** las HEIC llenan el frame (4032×3024); no hay bisel de pantalla; densidad de bordes Canny casi nula en nocturnas. Fallback = imagen original → métricas idénticas.
- **crop_resistant_hash:** 0/11 matches.
- **Margen robusto:** solo 1 recaptura pasa a `sólo_cnn`; no corrige los 2 FP de originales nuevas.
- Problema de fondo intacto: casi-duplicados en base + cosenos CLIP solapados (recaps ~0.85–0.91; nuevas también altas) + márgenes 1º–2º ~0.003–0.029.

### Decisión
- **No integrar** rectificación ni margen robusto al comparador de producción todavía.
- Siguiente vía prioritaria: OCR overlay TOA / features locales / desduplicar base antes de calibrar umbrales.

### Archivos tocados
- `requirements.txt`, `experimentos/*`, `bench_real/pares.csv` (gitignored datos), `PROMPT_MAESTRO.md`, `BITACORA.md`

### Pendiente inmediato
- Decidir siguiente experimento (OCR TOA vs ORB/SIFT vs clustering de casi-duplicados).
- No tocar umbrales de producción hasta tener señal más separadora.

---

## 2026-07-16 — Carpetas bench_real listas para fotos de campo

### Qué se hizo
- Creadas carpetas locales (gitignored) para el bench real:
  - `verifica_fotos/bench_real/archivo_base/`
  - `verifica_fotos/bench_real/recapturas/`
  - `verifica_fotos/bench_real/originales_nuevas/`
- Pendiente del usuario: copiar ~15 / ~10 / ~5 fotos y correr `python bench_real.py --datos ./bench_real`.

### Nota
Las fotos **no** se versionan (`.gitignore`: `**/bench_real/`).

---

## 2026-07-15 — Convención "Guarda todo"

### Qué se hizo
- Definido protocolo: al decir **"Guarda todo"** → actualizar bitácora + prompt maestro → commit → **push** a GitHub.
- Regla Cursor: `.cursor/rules/guarda-todo.mdc` (`alwaysApply: true`).
- Documentado en `PROMPT_MAESTRO.md` §15.

### Diferencia vs commits de bloque
- En un bloque (ej. "no hagas push todavía") se puede dejar commits locales.
- **"Guarda todo"** siempre publica en remoto.

---

## 2026-07-15 — Bloque 3: higiene + tests comparador + bench listo

### Qué se hizo
1. **Higiene:** `.gitignore` ampliado (`_tmp_*`, artefactos, caches, coverage). Sin carpetas temporales. Commit local (sin push).
2. **bench_real.py:** `--help` OK; smoke 5+3+2 exit 0 con CSV/métricas/histograma 1400×500; temps borrados. Firmas ya adaptadas a APIs reales.
3. **tests/test_comparador.py:** 3 escenarios con embedder mock — sospechosa / falso_positivo / original. **3 passed en 0.60 s**.

### Deuda técnica (NO refactorizado — para bloque 4)
- En `comparador._combinar_scores` hay umbrales hardcodeados (0.95 idéntica, 0.90 CNN, márgenes 0.03/0.04, `umbral_fp`) que no viven en `CONFIG_DEFAULTS` / tab Configuración.
- Unitarios formales de `indice_vectorial` siguen pendientes.

### Tests
- `python -m pytest tests/test_comparador.py -v` → 3 passed < 1 s

### Archivos tocados
- `.gitignore`, `tests/test_comparador.py`, `PROMPT_MAESTRO.md`, `BITACORA.md`

### Pendiente usuario
- Correr `python bench_real.py --datos ./bench_real` con fotos reales.
- Revisar commits locales y hacer **push** cuando corresponda.

---

## 2026-07-15 — Origen de negocio: Informe Auditoría Terreno TOA/TIGO

### Qué se hizo
- Analizado `Informe_Auditoria_Terreno_TOA_TIGO_100726.docx` (caso INC000002626965, Elecnor, Santa Rosa con Progreso).
- Incorporado el contexto al §1 de `PROMPT_MAESTRO.md` como razón de ser del proyecto.

### Hallazgo del informe (resumen)
- Sistema TOA: fotos de mufa + remate como cierre.
- Terreno (08/07/26): **sin mufa**; cableado no conforme (bandejas sobre árbol).
- Impacto: trazabilidad, calidad, presupuesto, control EEAA.

### Relación con Verifica Fotos
El informe documenta **evidencia vs realidad**. El app ataca un vector relacionado: **evidencia reciclada/recapturada** que permite cierres falsos sin ir a terreno. No reemplaza la auditoría física; la complementa como control preventivo/detectivo sobre el banco de fotos.

### Archivos tocados
- `PROMPT_MAESTRO.md`, `BITACORA.md`

---

## 2026-07-15 — Respaldo GitHub (checkpoint post-bench)

### Qué se hizo
- Commit + push de `bench_real.py`, requirements canónico, docs y gitignore.
- Incluye `requirements.lock.txt`, backup pins 3.14 y `resultado_tests.txt` (13 passed en 3.12).

### Repo
https://github.com/critapiaa-beep/verifica-fotos  
Commit: `dc27a26`

### Actualizado también
- [x] PROMPT_MAESTRO.md (§10 paso 6c, §14–15)

---

## 2026-07-15 — bench_real.py (validación con fotos reales)

### Qué se hizo
- Añadido `bench_real.py` en la raíz del proyecto (herramienta operativa, no pytest).
- Adaptado a APIs reales del core (ver abajo); **core no modificado**.
- `.gitignore`: `bench_real/`, `bench_smoke/`.
- README: sección "Bench con fotos reales".
- `requirements.txt`: matplotlib opcional.

### Ajustes de firmas (script vs prompt original)
| Esperado en el prompt | Real en el core | Uso en bench |
|-----------------------|-----------------|--------------|
| `db.crear_conexion` / `crear_schema` | `BaseDatos(ruta)` | `bd = BaseDatos(...)` |
| `db.obtener_foto_por_id` | `bd.obtener_foto(id)` | igual |
| `indexar_carpeta(..., conn, ...)` | `indexar_carpeta(..., bd: BaseDatos, ...)` | con `bd` |
| `comparador.verificar_foto` → tupla | `Comparador.verificar` → `ResultadoVerificacion` | dataclass |
| conteo manual de veredictos | `es_match_positivo(...)` | helper existente |

### Smoke test
- `python bench_real.py --help` OK.
- `bench_smoke/` (5+3+2 sintéticas): exit 0; generó `resultados.csv`, `metricas.txt`, `histograma.png` (1400×500).
- Carpetas temporales eliminadas.

### Archivos tocados
- `bench_real.py`, `.gitignore`, `requirements.txt`, `README.md`, `PROMPT_MAESTRO.md`, `BITACORA.md`

### Pendiente
- Correr con set real de campo (`./bench_real` con ~30 fotos).

---

## 2026-07-15 — requirements.txt canónico (pins estables)

### Qué se hizo
- Sobrescrito `verifica_fotos/requirements.txt` con pins acordados (imagen, open-clip, faiss, GUI, tests).
- **torch/torchvision fuera** del archivo: se instalan aparte con índice CPU (Paso 8).
- Añadidos `darkdetect==0.8.0` y `pytest-cov==6.0.0`; quitados tkinterdnd2/pyinstaller del requirements actual.

### Decisiones
- Pins orientados a entorno estable (p. ej. Python 3.12), no a los wheels ad-hoc de 3.14 usados en la sesión anterior.

### Archivos tocados
- `requirements.txt`, `PROMPT_MAESTRO.md` (§3), `BITACORA.md`

### Pendiente
- Instalar deps en venv 3.12 + Paso 8 (torch CPU) cuando se retome.

---

## 2026-07-14 — Inicio del proyecto y core híbrido

### Contexto
- Prompt inicial: app escritorio verificación híbrida pHash + CLIP (`prompt_cursor_verifica_fotos_hibrido.md`).
- Usuario: técnico de campo telecom; hardware ThinkPad T14s Gen 4 (i7-1365U, 32GB, Iris Xe, sin GPU NVIDIA).
- Entorno: Windows 11, **Python 3.14** único instalado.

### Paso 1 — Estructura y dependencias
- Creada carpeta `verifica_fotos/` con `core/`, `ui/`, `tests/`.
- Propuesto y aprobado `requirements.txt` con versiones fijas.
- Ajuste posterior de pins por wheels en Python 3.14:
  - `numpy==2.5.1`, `Pillow==12.3.0`, `pillow-heif==1.4.0`
  - `torch==2.9.0`, `torchvision==0.24.0` (2.7.1 no disponible en 3.14)
  - `faiss-cpu==1.12.0` (1.11.0 no disponible)
- Instalados torch/open_clip/faiss con éxito en el entorno del usuario.

### Paso 2 — modelos + db
- `core/modelos.py`: `Foto`, `Coincidencia`, `ResultadoVerificacion`, constantes, `CONFIG_DEFAULTS`.
- `core/db.py`: schema fotos/verificaciones/configuración, CRUD, candidatos pHash, integridad.
- Tests: `tests/test_db.py` — **6 passed**.

### Paso 3 — hasher
- `core/hasher.py`: pHash, SHA-256, Hamming, EXIF (fecha/GPS/cámara), thumbnail JPEG 200×200, serializar/deserializar embedding, `procesar_archivo`.
- Tests: `tests/test_hasher.py` — **2 passed** (fixtures con patrones distintos: pHash de colores sólidos no discrimina).

### Paso 4 — embedder
- `core/embedder.py`: singleton lazy, carga en primer encode, batch, L2-norm, `estado_texto()`.
- Tests con mock completo de torch/open_clip (sin descargar pesos): **3 passed**.
- Luego se instaló torch real 2.9.0+cpu + open_clip (import OK).

### Paso 5–6 — FAISS, comparador, indexador
- `core/indice_vectorial.py`: IndexFlatIP + IndexIDMap2, buscar/buscar_entre, guardar/cargar, reconstruir desde BD.
- `core/comparador.py`: pipeline híbrido, reglas de veredicto, margen CLIP 1º vs 2º, `es_match_positivo`.
- `core/indexador.py`: listar imágenes e indexar carpeta en batches hacia BD+FAISS.

### Dataset + integración E2E
- Incorporado `tests/dataset/generar_dataset.py` (desde script del usuario).
- Mejoras al generador:
  - Semillas fijas (evitar `hash()` no reproducible).
  - `sellar_identidad` (banda + código OT + barras + forma) para separar embeddings.
  - Originales nuevas = escenas distractor/paisaje (no misma temática telecom).
  - Ambiguos con overlay agresivo.
  - Recaptura “extremo” algo suavizada.
  - Prints ASCII (`OK`) por encoding Windows cp1252.
- `tests/test_integracion.py`: genera dataset → indexa 18 → verifica 23 → métricas vs `ground_truth.csv`.
- Ajustes en comparador tras calibración en sintético: margen, umbral `sólo_cnn`, zona gris → `falso_positivo`.

### Métricas integración (última corrida)
| Métrica | Valor | Meta |
|---------|-------|------|
| Recall recapturas | 91.7% (11/12) | ≥ 85% |
| Precisión | 100% | ≥ 90% |
| Tasa FP | 0% | ≤ 10% |

Comando: `python -m pytest tests/test_integracion.py -v -s`  
(Nota: el exe `pytest` no está en PATH; usar siempre `python -m pytest`.)

### Documentación
- `README.md`: instalación, dataset, calibración de umbrales, tests.
- `PROMPT_MAESTRO.md` y `BITACORA.md` creados (esta sesión) como documentos vivos obligatorios.

### Decisiones / desviaciones del prompt original
1. Adelantar pipeline core + integración antes de la GUI.
2. Pins actualizados por Python 3.14.
3. Margen CLIP no estaba en el prompt original; se añadió por FP temáticos en sintético.
4. Unitarios formales de índice (2) y comparador (3) aún no escritos como archivos dedicados.

### Pendiente inmediato
1. GUI CustomTkinter (app + 3 tabs + widgets).
2. Unitarios `test_indice_vectorial.py` y `test_comparador.py`.
3. Validar umbrales con fotos **reales** de campo.
4. Evaluar venv Python 3.12 antes de PyInstaller.
5. Mantener actualizados PROMPT_MAESTRO + BITACORA en cada cambio.

---

## 2026-07-14 — Respaldo en GitHub

### Qué se hizo
- Inicializado git en `red-neuronal/` con `.gitignore` (venv, db, faiss, datasets, caches).
- Commit inicial del core, tests, docs y reglas Cursor.
- Creado repo **privado** en GitHub y push a `main`.

### URL
https://github.com/critapiaa-beep/verifica-fotos

### Cómo respaldar de nuevo
```powershell
cd C:\Users\tapia\Documentos\red-neuronal
git add -A
git commit -m "descripcion del cambio"
git push
```

### Actualizado también
- [x] PROMPT_MAESTRO.md (sección 14)

### Pendiente
- GUI y siguientes pasos del plan (sin cambio).

---

## 2026-07-14 — Checkpoint: guardar y pausar

### Qué se hizo
- Confirmado repo al día con `origin/main`.
- Renombrado borrador `Untitled` → `HANDOFF.md` (resumen para segunda opinión).
- Push de checkpoint antes de pausar sesión.

### Pendiente al retomar
- GUI CustomTkinter (pasos 7–10 del prompt maestro).
- Unitarios índice + comparador.
- Validar umbrales con fotos reales.

---

## Plantilla para nuevas entradas

```markdown
## YYYY-MM-DD — título

### Qué se hizo
- ...

### Decisiones
- ...

### Tests
- ...

### Archivos tocados
- ...

### Actualizado también
- [ ] PROMPT_MAESTRO.md

### Pendiente
- ...
```
