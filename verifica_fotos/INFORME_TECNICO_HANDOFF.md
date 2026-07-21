# Informe técnico de handoff — Verifica Fotos

**Audiencia:** Claude / agente siguiente  
**Fecha:** 2026-07-20  
**Repo:** https://github.com/critapiaa-beep/verifica-fotos (privado, `main`)  
**Commit actual:** `fd8754bc5090baf9e38015f6a6da1f9314cf3b74`  
**Ruta local:** `c:\Users\tapia\Documentos\red-neuronal\verifica_fotos`  
**Python:** 3.12 en `.venv` (no usar 3.14 para pins actuales)

---

## 0. Resumen ejecutivo (1 párrafo)

Sistema desktop Python para detectar **fotos recicladas / recapturas de pantalla** en cierres TOA (telecom, TIGO/Elecnor). El pipeline de producción actual (`core/comparador.py`: pHash → CLIP/FAISS → umbrales) **falla en campo** (recall detección ~0%, FP ~40–50%). Tras calibrar ground truth visualmente, **ORB + RANSAC (inliers ≥ 15)** alcanza **100% recall / 0% FP** vs base etiquetada, y en modo operacional (carpeta `BD` montón único, 39 fotos) recupera **11/11** pares GT y produce **34 matches / 11 clusters** validados por el usuario. CLIP como *retrieval* solo cubre ~82% del original en top-10; por eso **CLIP→ORB no sustituye** al all-pairs ORB en bases chicas. **`core/comparador.py` aún no integra ORB** (solo experimentos). Siguiente set de fotos: `bench_real/BD2/` (vacía).

---

## 1. Contexto de negocio

- Origen: auditoría terreno TOA TIGO, incidente INC000002626965 (Elecnor).
- Problema: fotos del sistema mostraban empalme/mufa; inspección física encontró instalación no conforme (bandejas en árbol, sin mufa real) → fotos recicladas / de pantalla.
- Objetivo producto: app local CPU (ThinkPad T14s Gen 4, i7-1365U, 32 GB, Iris Xe, **sin CUDA**) que, ante un lote de fotos, marque pares/grupos sospechosos de ser la misma captura.

Comando usuario **"Guarda todo"** = actualizar `PROMPT_MAESTRO.md` + `BITACORA.md` + commit + **push**.

---

## 2. Arquitectura de código (producción)

```
verifica_fotos/
├── core/
│   ├── modelos.py          # dataclasses, CONFIG_DEFAULTS, veredictos
│   ├── db.py               # SQLite
│   ├── hasher.py           # pHash, SHA256, EXIF, HEIC via pillow-heif
│   ├── embedder.py         # CLIP open_clip lazy singleton
│   ├── indice_vectorial.py # FAISS
│   ├── comparador.py       # pipeline híbrido (DEFAULT PRODUCCIÓN)
│   └── indexador.py
├── experimentos/           # Bloques 4–6 + BD (NO cambia default comparador)
├── bench_real/             # LOCAL gitignored
│   ├── archivo_base/       # JPG “sistema”
│   ├── recapturas/         # HEIC
│   ├── originales_nuevas/
│   ├── BD/                 # montón único (39 fotos) — prueba operacional
│   ├── BD2/                # vacío — próximo lote
│   └── pares.csv           # GT (local)
├── bench_real.py
├── PROMPT_MAESTRO.md
└── BITACORA.md
```

### Pipeline producción (`Comparador.verificar`)

1. pHash → candidatos Hamming ≤ `umbral_phash_amplio` (18)  
2. Si hay candidatos: CLIP refine FAISS `buscar_entre`; si no: FAISS global top-k  
3. `_combinar_scores`: veredictos `idéntica` | `sospechosa` | `sospechosa_cnn` | `sólo_cnn` | `falso_positivo` | `original`  
4. Umbrales hardcodeados adicionales en `_combinar_scores` (0.95, 0.90, márgenes 0.03/0.04) **fuera** de `CONFIG_DEFAULTS` (deuda técnica)

### Defaults relevantes (`CONFIG_DEFAULTS`)

| Clave | Valor |
|-------|-------|
| `umbral_phash` | 12 |
| `umbral_phash_amplio` | 18 |
| `umbral_coseno` | 0.85 |
| `top_k_candidatos` | 5 |
| `modo_verificacion` | `hibrido` |

### Dependencias clave

- `opencv-python-headless==4.10.0.84` (SIFT/ORB; `cv2.SIFT_create` OK)  
- `open-clip-torch`, `faiss-cpu==1.9.0`, `numpy==1.26.4`, `pillow-heif`  
- `openpyxl==3.1.5` (reportes Excel)  
- Env: `KMP_DUPLICATE_LIB_OK=TRUE` antes de torch/faiss

---

## 3. Ground truth (`bench_real/pares.csv`) — estado final

Tras corrección visual (Bloque 5b) + confirmación usuario:

| Recaptura | Original | Notas de corrección |
|-----------|----------|---------------------|
| IMG_2945.HEIC | 20260720_181544.jpg | era 182659; SIFT/visual |
| IMG_2946.HEIC | 20260720_183135.jpg | era 182606; 301 inliers |
| IMG_2947.HEIC | 20260720_181547.jpg | escalera-roja |
| IMG_2948.HEIC | 20260720_181126.jpg | CFD 01/92/20 |
| IMG_2949.HEIC | 20260720_181102.jpg | era 181056 |
| IMG_2950.HEIC | 20260720_180912.jpg | | 
| IMG_2951.HEIC | 20260720_180902.jpg | era 182628 |
| IMG_2952.HEIC | 20260720_180834.jpg | era 180902 |
| IMG_2954.HEIC | 20260720_180819.jpg | **≠** 180834 (escena distinta de 2952) |
| IMG_2955.HEIC | 20260720_181252.jpg | era 181102 |
| IMG_2957.HEIC | 20260720_181544.jpg | hermano pHash=8 de 181547 |

**Casi-duplicados base:** `181544`↔`181547` pHash=8 (único cluster multi pHash≤10 en 23–24 JPG).  
**Métrica operacional de acierto:** match exacto **o** hermano (pHash≤10 o cos≥0.97 con el esperado).

**Lección metodológica:** CLIP top-1 confundía postes/mufas (causa B). Varias “anomalías” de cientos de inliers SIFT **no eran degeneración**: eran GT mal etiquetado. Validar siempre con `drawMatches` de inliers.

---

## 4. Cronología experimental y métricas

### 4.1 Bench inicial CLIP/pHash (pre-GT limpio)

- Recapturas HEIC vs archivo_base: cosenos CLIP ~0.85–0.91; pHash ~22–44; margen 1º–2º ~0.003–0.029.  
- Originales nuevas con cosenes igual de altos → **FP ~40%**.  
- Recall detección umbrales actuales: **~0%**.

### 4.2 Bloque 4 — Rectificación + margen robusto

Scripts: `exp_rectificacion.py`, `exp_margen_robusto.py`, `exp_combinacion.py`.

| Config | Recall | FP |
|--------|--------|-----|
| Actual | 0% | 40% |
| Solo rectificación | 0% | 40% |
| Solo margen robusto | 9.1% (1/11) | 40% |
| Ambos | 9.1% | 40% |

- Detección cuadrilátero pantalla: **0/11** (HEIC full-frame 4032×3024, sin bisel; Canny casi nulo en nocturnas).  
- `crop_resistant_hash`: 0/11.  
- **Decisión:** no integrar.

### 4.3 Bloque 5 — SIFT/ORB + RANSAC (consulta×base)

Script: `exp_features_locales.py`.  
Preproceso: RGB→gris→resize máx 1600→CLAHE(2.0, 8×8).  
ORB/SIFT nfeatures=4000, BFMatcher + Lowe 0.75, RANSAC reproj=5.0, `cv2.setRNGSeed(42)`.

**Con GT final:**

| Detector | Umbral inliers | Recall (top1=esperado\|hermano ∧ score≥u) | FP (nuevas) |
|----------|----------------|-------------------------------------------|-------------|
| **ORB** | **≥15** | **100% (11/11)** | **0/4** |
| SIFT | ≥50 | 100% top1 | FP altos 75–100% |

Tiempos (mediana): ORB ~98 ms/cmp; SIFT ~135 ms/cmp.

Dedup: `exp_dedup_base.py` → 22–23 clusters / fotos base.

### 4.4 Bloque 5b — Diagnóstico anomalías

Script: `exp_diagnostico_matches.py` + `matches_visual/`.  
Chequeos anti-degen: bbox inliers ≥20% área (ambos lados); `det(H[:2,:2]) ∈ (0.1, 10]` y >0.  

Hallazgo: anomalías con 252–910 inliers **pasaban** anti-degen y conectaban estructuras reales → GT mal.  
Efecto secundario: anti-degen **tumbaba TPs** (p.ej. 2948 frac_b=0.18). En pipeline posterior se usaron **inliers crudos**.

### 4.5 Bloque 6 — Pipeline candidatos CLIP → verificador ORB

Script: `exp_pipeline_candidatos.py`.

| Config | Recall | FP | Tiempo mediana |
|--------|--------|-----|----------------|
| (a) CLIP/`Comparador` solo | **0%** | **50%** (2/4) | ~1170 ms |
| (b) ORB brute vs base @≥15 | **100%** | **0%** | ~2650 ms |
| (c) CLIP top-10 → ORB @≥15 | **72.7%** (8/11) | **0%** | ~1550 ms |

**Cobertura** (original|hermano ∈ top-k CLIP):

| k | Cobertura |
|---|-----------|
| 3 | 63.6% |
| 5 | 63.6% |
| 10 | 81.8% |

pHash-amplio ∪ CLIP **no mejora** cobertura.  
Fuera de top-10: `IMG_2946` (CLIP insiste 182606), `IMG_2951` (insiste 182650).  
Criterio pipeline ≥90% recall + FP=0: **NO**.  
**Cuello:** retrieval CLIP, no el verificador ORB.

### 4.6 Prueba operacional — carpeta `BD` (montón único)

**Escenario realista:** no hay carpetas “recaptura” vs “original”; solo un directorio con todas las imágenes.

- Path: `bench_real/BD/` — **39 archivos** (28 JPG + 11 HEIC).  
- Script: `exp_bd_matches.py` — all-pairs ORB, umbral ≥15, union-find → clusters.  
- Comparaciones: C(39,2)=**741**; ~67–68 s (~91–92 ms/cmp).

| Métrica | Valor |
|---------|-------|
| Pares match | **34** |
| Clusters multi (≥2) | **11** |
| Singletons | **8** |
| GT `pares.csv` recuperados | **11/11 (100%)** |
| Validación usuario | **34/34 matches correctos** (incl. 2945↔2957) |

#### Clusters resultantes

| Grupo | N | Miembros |
|------:|--:|----------|
| 1 | 6 | 181544, 181546, 181547, IMG_2945, IMG_2947, IMG_2957 |
| 2 | 4 | 180902, 180912, IMG_2950, IMG_2951 |
| 3 | 3 | 181056, 181102, IMG_2949 |
| 4 | 3 | 181117, 181126, IMG_2948 |
| 5 | 3 | 183058, 183120, 183124 (JPG “nuevas” entre sí) |
| 6 | 2 | 180819, IMG_2954 |
| 7 | 2 | 180834, IMG_2952 |
| 8 | 2 | 181252, IMG_2955 |
| 9 | 2 | 182650, 182659 |
| 10 | 2 | 183009, 183019 |
| 11 | 2 | 183135, IMG_2946 |

**Sin match:** 181301, 181314, 181323, 182606, 182628, 183003, 183037, 183241.

#### Pares HEIC↔JPG de GT (inliers en BD all-pairs)

| HEIC | JPG | Inliers (aprox. última corrida) |
|------|-----|--------------------------------:|
| 2955 | 181252 | 690 |
| 2952 | 180834 | 687 |
| 2957 | 181544 | 383 |
| 2951 | 180902 | 365 |
| 2947 | 181547 | 335 |
| 2950 | 180912 | 325 |
| 2945 | 181544 | 279 |
| 2949 | 181102 | 274 |
| 2948 | 181126 | 265 |
| 2946 | 183135 | 202 |
| 2954 | 180819 | 81 |

Reportes: `experimentos/reporte_matches_BD.xlsx` (hojas Resumen / Matches / Clusters / Sin match), `matches_BD.xlsx`, `resultados_bd_matches.csv`, `resumen_bd_matches.md`.

---

## 5. Conclusiones técnicas firmes

1. **Dominio postes/mufas/noche:** embeddings CLIP globales **no discriminan** bien; confunden escenas distintas con cosenos altos y márgenes ínfimos.  
2. **Recapturas de este set** son degradación fotométrica + crop/zoom full-frame, **no** perspectiva con bisel de monitor → rectificación geométrica de pantalla inútil.  
3. **ORB+RANSAC inliers** es señal casi binaria cuando el par es verdadero (decenas–cientos) vs falsos (típicamente &lt;15 en nuevas; umbral 15 calibra FP=0 en este set).  
4. **All-pairs ORB** es viable para **N ≲ 100** (~O(N²)·100 ms). Para N grandes hace falta mejor índice de candidatos **que no sea solo CLIP**.  
5. **No cambiar default de `comparador.py`** hasta decidir: (A) ORB brute para bases chicas, (B) nuevo retrieval, (C) OCR overlay TOA.  
6. GT debe validarse con matches visuales; confiar en CLIP top-1 para etiquetar pares **sesga** los experimentos hacia recall artificialmente bajo.

---

## 6. Estado del plan / pendientes

| # | Ítem | Estado |
|---|------|--------|
| Core pHash/CLIP/FAISS/comparador | HECHO |
| GUI (tabs Base/Verificar/Config) | PENDIENTE |
| PyInstaller | PENDIENTE |
| Integrar ORB en `core/` | **NO** (solo `experimentos/`) |
| Unitarios formales `indice_vectorial` | PENDIENTE |
| `bench_real/BD2/` | Creada, **vacía** — pendiente fotos usuario |
| Umbrales hardcodeados en `_combinar_scores` | Deuda |

### Próximos pasos recomendados (prioridad)

1. Usuario llena `BD2/` → re-correr `exp_bd_matches.py` (ideal: parámetro `--carpeta BD2`).  
2. Si BD2 confirma: diseñar integración producción (`verificador_orb`, umbral configurable, modo `all_pairs` vs `vs_base`).  
3. En paralelo o después: GUI mínima + OCR TOA como canal auxiliar.  
4. No invertir más en calibrar umbrales CLIP solos para este dominio.

---

## 7. Cómo reproducir

```powershell
cd c:\Users\tapia\Documentos\red-neuronal\verifica_fotos
$env:KMP_DUPLICATE_LIB_OK='TRUE'

# Matching montón único (actualmente hardcodea bench_real/BD)
.venv\Scripts\python.exe experimentos\exp_bd_matches.py

# Features consulta×base con pares.csv
.venv\Scripts\python.exe experimentos\exp_features_locales.py

# Pipeline CLIP→ORB
.venv\Scripts\python.exe experimentos\exp_pipeline_candidatos.py

# Tests unitarios
.venv\Scripts\python.exe -m pytest tests/ -q
```

**Nota:** `pares.csv` y fotos viven en `bench_real/` (**gitignored**). El código/resultados tabulares sí están en el repo bajo `experimentos/`.

---

## 8. Archivos clave para el siguiente agente

| Path | Rol |
|------|-----|
| `PROMPT_MAESTRO.md` / `BITACORA.md` | Estado vivo |
| `INFORME_TECNICO_HANDOFF.md` | Este documento |
| `INFORME_BLOQUE4_HANDOFF.md` | Handoff parcial (pre-ORB) |
| `experimentos/exp_bd_matches.py` | Prueba operacional montón |
| `experimentos/exp_features_locales.py` | ORB/SIFT vs base |
| `experimentos/exp_pipeline_candidatos.py` | CLIP→ORB |
| `experimentos/reporte_matches_BD.xlsx` | Reporte validado usuario |
| `core/comparador.py` | Producción — **no modificar default sin experimento** |
| `bench_real/pares.csv` | GT local |
| `bench_real/BD/`, `BD2/` | Datos locales |

---

## 9. Restricciones para el siguiente agente

- No tocar comportamiento default de `core/comparador.py` sin evidencia nueva y acuerdo del usuario.  
- No versionar fotos de `bench_real/`.  
- Mantener Python 3.12 + pins de `requirements.txt`.  
- Al **"Guarda todo"**: bitácora + prompt maestro + commit + push.  
- Semilla RANSAC: `cv2.setRNGSeed(42)` en experimentos geométricos.

---

*Fin del informe — consolidado 2026-07-20 tras validación BD (34/34) y Guarda todo `fd8754b`.*
