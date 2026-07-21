# Informe handoff — Verifica Fotos (Bloque 4)

**Fecha:** 2026-07-20  
**Proyecto:** `c:\Users\tapia\Documentos\red-neuronal\verifica_fotos`  
**Repo:** https://github.com/critapiaa-beep/verifica-fotos (privado, rama `main`)  
**Objetivo de negocio:** detectar fotos recicladas / recapturas de pantalla antes de validar cierres TOA (origen: auditoría Elecnor / TIGO INC000002626965).

---

## 1. Qué es el sistema

Pipeline híbrido local (CPU, ThinkPad T14s Gen 4, sin CUDA):

1. **pHash** (ImageHash) → candidatos  
2. **CLIP** (open_clip, lazy) → similitud coseno vía FAISS  
3. **Comparador** → veredictos: `idéntica` | `sospechosa` | `sospechosa_cnn` | `sólo_cnn` | `falso_positivo` | `original`

Código en `core/` (`hasher`, `embedder`, `indice_vectorial`, `comparador`, `db`, `indexador`). GUI aún stub. Python **3.12** en `.venv`.

Docs vivas: `PROMPT_MAESTRO.md`, `BITACORA.md`. Comando usuario **"Guarda todo"** = docs + commit + push.

---

## 2. Bench real (datos locales, gitignored)

```
bench_real/
  archivo_base/     ~23 JPG de campo
  recapturas/       11 HEIC (fotos de pantalla)
  originales_nuevas/ ~5 JPG nuevas (no deben matchear)
  pares.csv         ground truth revisado
```

### `pares.csv` (revisado visualmente)

| Recaptura | Original | Confianza | Nota |
|-----------|----------|-----------|------|
| IMG_2945 | 182659 | alta | CLIP dijo 181252 (error) |
| IMG_2946 | 182606 | alta | top1 CLIP OK |
| IMG_2947 | 181547 | media | grupo escalera-roja |
| IMG_2948 | 181126 | media | CLIP dijo 181117 (error) |
| IMG_2949 | 181056 | alta | top1 OK |
| IMG_2950 | 180912 | alta | top1 OK |
| IMG_2951 | **182628** | media | **corregido** (antes 182650) |
| IMG_2952 | 180902 | media | CLIP dijo 180834 |
| IMG_2954 | 180834 | alta | CLIP confunde con 180912 |
| IMG_2955 | 181102 | media | CLIP dijo 181056 |
| IMG_2957 | 181544 | media | hermano de 181547 (pHash=8) |

**Única corrección vs CSV del usuario:** 2951 → `182628`.

**Grupo casi-duplicados escalera-roja:** `181544`↔`181547` pHash=**8**; `181546` más lejana (28–32).

---

## 3. Causa raíz del recall 0% (validada)

Dos fallos distintos:

**A — Umbrales / margen no separan clases**  
Recapturas: pHash ~22–44, cos CLIP ~0.85–0.91, margen 1º–2º ~0.003–0.029.  
Originales nuevas: cosenes igual de altos → FP ~40%.

**B — CLIP confunde postes/mufas distintas** (confirmado con ground truth visual)  
Ejemplo: IMG_2945 (poste + muro rojo + charcos = 182659) → CLIP top1 = 181252 (otra mufa/casas).  
Top1 exacto o hermano del original esperado: solo **5/11 (45.5%)**.  
En varios casos el sistema ni siquiera “mira” el original correcto.

---

## 4. Bloque 4 — experimentos (sin tocar producción)

Carpeta `experimentos/` (no cambia `core/comparador.py` por defecto):

- `exp_rectificacion.py` — detectar cuadrilátero de pantalla + warp  
- `exp_margen_robusto.py` — margen 1º–2º saltando casi-duplicados (pHash≤10 o cos≥0.97)  
- `exp_combinacion.py` — tabla 4 configs + métrica hermano  

**Métrica operacional pedida:** acierto si top1 = original de `pares.csv` **o** casi-duplicado suyo (pHash≤10 o cos≥0.97).

### Tabla 4 configs (post-corrección pares)

| Config | Recall detección | Top1 hermano | TP_op (pos ∧ hermano) | FP |
|--------|------------------|--------------|------------------------|-----|
| (a) actual | **0%** | **45.5%** (5/11) | 0% | **40%** (2/5) |
| (b) solo rectificación | 0% | 45.5% | 0% | 40% |
| (c) solo margen robusto | 9.1% | 45.5% | 9.1% | 40% |
| (d) ambos | 9.1% | 45.5% | 9.1% | 40% |

### Detalle por recaptura (config actual)

| HEIC | Esperado | Top1 CLIP | ¿Hermano? | Veredicto |
|------|----------|-----------|-----------|-----------|
| 2945 | 182659 | 181252 | FALLA | original |
| 2946 | 182606 | 182606 | EXACTO | original |
| 2947 | 181547 | 181547 | EXACTO | original |
| 2948 | 181126 | 181117 | FALLA | original |
| 2949 | 181056 | 181056 | EXACTO | original |
| 2950 | 180912 | 180912 | EXACTO | original |
| 2951 | 182628 | 182650 | FALLA | original |
| 2952 | 180902 | 180834 | FALLA | original |
| 2954 | 180834 | 180912 | FALLA | original |
| 2955 | 181102 | 181056 | FALLA | original |
| 2957 | 181544 | 181547 | **HERMANO** | original → con margen: `sólo_cnn` (único TP) |

FP en nuevas: `183058` (`sólo_cnn`), `183124` (`sospechosa_cnn`).

### Rectificación

- Detección pantalla: **0/11** (fallback total).  
- HEIC ~4032×3024 llenan el frame; sin bisel; nocturnas con Canny casi nulo.  
- `crop_resistant_hash`: 0/11.  
- Antes = después en métricas → **no aporta**.

### Margen robusto

- Solo IMG_2957 pasa a positivo (`sólo_cnn`).  
- No corrige los 2 FP.  
- **No vale integrar solo.**

---

## 5. Decisión tomada

**No integrar** rectificación ni margen robusto al comparador de producción todavía.

El cuello de botella no se arregla con warp geométrico ni con un margen más “inteligente” sobre CLIP: CLIP no discrimina bien este dominio (postes/mufas/noche) y hay casi-duplicados en la base.

---

## 6. Deuda / pendientes

1. Umbrales hardcodeados en `comparador._combinar_scores` (0.95, 0.90, márgenes 0.03/0.04) fuera de `CONFIG_DEFAULTS`.  
2. GUI (tabs Base / Verificar / Config) — pendiente.  
3. PyInstaller — pendiente.  
4. Unitarios formales de `indice_vectorial` — pendientes.  
5. **Siguiente experimento a decidir** (prioridad sugerida):  
   - OCR overlay TOA (texto/fecha/OT en la foto del sistema)  
   - Features locales (ORB/SIFT) como 3er canal  
   - Clustering/desdup de casi-duplicados en `archivo_base` antes de calibrar  
   - Otro backbone / fine-tune (más costoso)

---

## 7. Cómo reproducir

```powershell
cd c:\Users\tapia\Documentos\red-neuronal\verifica_fotos
$env:KMP_DUPLICATE_LIB_OK='TRUE'
.venv\Scripts\python.exe experimentos\exp_combinacion.py
# CSVs: experimentos/resultados_{rectificacion,margen,combinacion}.csv
# Bench operativo: python bench_real.py --datos ./bench_real
```

Tests unitarios: `python -m pytest tests/ -q` (venv 3.12).

---

## 8. Qué se espera de la siguiente conversación

Analizar la tabla 4 y **decidir qué pasa (o no) al comparador de producción**, y/o diseñar el siguiente experimento con señal más separadora que CLIP puro en este dominio.

**Restricción:** no cambiar el default de `core/comparador.py` hasta que un experimento demuestre mejora clara en recall operacional **sin** subir FP.

---

## 9. Archivos clave

| Path | Rol |
|------|-----|
| `PROMPT_MAESTRO.md` / `BITACORA.md` | Estado y historial |
| `bench_real/pares.csv` | GT (gitignored datos de imagen) |
| `experimentos/` | Bloque 4 |
| `core/comparador.py` | Producción (no tocar aún) |
| `HANDOFF.md` | Handoff previo del repo |
| `INFORME_BLOQUE4_HANDOFF.md` | Este informe |

---

*Fin del informe — generado 2026-07-20 tras Bloque 4 + revisión visual de pares media.*
