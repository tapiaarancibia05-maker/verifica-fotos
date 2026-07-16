# Verifica Fotos

App de escritorio (Python) para detectar fotos recicladas / recapturas de pantalla
en reportes de campo de telecomunicaciones. Usa verificación **híbrida**:
perceptual hash (pHash) + embeddings CLIP + FAISS.

> Documentos vivos del proyecto (actualizar en cada cambio):
> - [`PROMPT_MAESTRO.md`](PROMPT_MAESTRO.md) — especificación y estado
> - [`BITACORA.md`](BITACORA.md) — historial de trabajo

## Requisitos

- Python **3.12** recomendado (3.14 funciona con pins actuales de torch ≥2.9)
- Windows / Linux / macOS
- ~150 MB para pesos CLIP (ViT-B/32) en la primera carga

```bash
cd verifica_fotos
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

## Estructura

- `core/` — BD SQLite, hasher, embedder CLIP, índice FAISS, comparador híbrido
- `ui/` — CustomTkinter (en progreso)
- `tests/` — unitarios + integración con dataset sintético
- `tests/dataset/generar_dataset.py` — generador de dataset de prueba

## Dataset sintético y calibración de umbrales

El script `tests/dataset/generar_dataset.py` crea un corpus controlado para
probar el pipeline de punta a punta **sin fotos reales de clientes**:

| Carpeta | Cantidad | Expectativa |
|---------|----------|-------------|
| `archivo_base/` | 18 | Fotos “históricas” a indexar |
| `fotos_a_verificar/recapturas/` | 8 | **Deben** matchear |
| `fotos_a_verificar/recapturas_extremas/` | 4 | **Deben** matchear (difícil) |
| `fotos_a_verificar/originales_nuevas/` | 6 | **No** matchear |
| `fotos_a_verificar/casos_ambiguos/` | 5 | **No** matchear (misma temática) |
| `ground_truth.csv` | 23 filas | Verdad esperada |

### Generar el dataset manualmente

```bash
cd verifica_fotos
python tests/dataset/generar_dataset.py --salida ./dataset_prueba
```

### Calibrar umbrales (flujo manual en la app)

1. **Indexar** la carpeta `dataset_prueba/archivo_base/` en el tab *Base de fotos*.
2. Abrir *Configuración* y anotar los valores actuales:
   - Umbral pHash (default `12`, amplio de filtrado `18`)
   - Umbral coseno CLIP (default `0.85`)
   - Modo: `hibrido`
3. En el tab *Verificar*, seleccionar o arrastrar todo `fotos_a_verificar/`
   (o cada subcarpeta por separado).
4. Exportar resultados a CSV y cruzar con `ground_truth.csv`:
   - **Recall en recapturas** = aciertos en `recapturas/` + `recapturas_extremas/`  
     Meta: ≥ 85 %
   - **Precisión** = aciertos entre todos los veredictos “match”  
     Meta: ≥ 90 %
   - **Falsos positivos** = matches erróneos en `originales_nuevas/` + `casos_ambiguos/`  
     Meta: ≤ 10 %
5. Ajustar:
   - Si **pierdes recapturas** (bajo recall): subir umbral pHash amplio o **bajar**
     un poco el coseno (p. ej. `0.82`). El comparador usa margen CLIP (1º vs 2º)
     para evitar matches solo por tematica.
   - Si hay **falsos positivos** en ambiguos: **subir** coseno (p. ej. `0.88–0.90`)
     o exigir modo estricto (solo `idéntica` / `sospechosa` / `sospechosa_cnn`).
   - Recapturas extremas suelen salir como `sólo_cnn`; no bajes el umbral CNN
     demasiado si aparecen ambiguos.

El generador añade un **sello de identidad** (banda + codigo OT + barras) a cada
foto base para que CLIP separe variantes; las originales nuevas usan escenas
distractores (documento/abstracto) para no inflar FP por tematica telecom.

### Test de integración automático

```bash
python -m pytest tests/test_integracion.py -v -s
```

La primera ejecución descarga CLIP y puede tardar varios minutos en CPU
(i7-U / Iris Xe: tipicamente unos minutos para 18+23 fotos).

Criterios assert del test: recall ≥ 85 %, precisión ≥ 90 %, FP ≤ 10 %.

## Tests unitarios

```bash
python -m pytest tests/test_db.py tests/test_hasher.py tests/test_embedder.py -v
```

## Bench con fotos reales

Herramienta operativa (`bench_real.py`) para validar si los umbrales calibrados
con el dataset sintético **generalizan a fotos de campo**. No es un test de
pytest: se corre a mano cuando tengas un set real.

### Estructura de carpetas

```
bench_real/
├── archivo_base/         # ~15 originales a indexar
├── recapturas/           # ~10 recapturas (deben dar match)
└── originales_nuevas/    # ~5 fotos genuinas nuevas (NO deben dar match)
```

`bench_real/` es **local** (fotos reales): no va al repo (está en `.gitignore`).

### Comando

```bash
# Opcional para histograma:
pip install matplotlib

python bench_real.py --datos ./bench_real
```

### Salidas

| Archivo | Contenido |
|---------|-----------|
| `resultados.csv` | Fila por foto (veredicto, pHash, coseno, match) |
| `metricas.txt` | Recall / precisión / tasa FP |
| `histograma.png` | Distribuciones pHash y CLIP (si hay matplotlib) |

La BD e índice del bench viven en `bench_real/.bench_workdir/` y no tocan la
base de producción (`~/.verifica_fotos/`).

## Licencia

Uso interno / técnico de campo.
