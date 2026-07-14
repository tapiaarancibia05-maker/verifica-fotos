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
