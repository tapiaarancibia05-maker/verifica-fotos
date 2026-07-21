# Prompt maestro — Verifica Fotos (híbrido pHash + CLIP)

> Documento vivo. Actualizar en **cada cambio** junto con `BITACORA.md`.
> Última actualización: 2026-07-20 (Guarda todo: INFORME_CLIENTE.md/pdf + INFORME_TECNICO_HANDOFF.md)

---

## 1. Contexto y problema

### Origen del proyecto (caso real — julio 2026)

Documento fuente: `Informe_Auditoria_Terreno_TOA_TIGO_100726.docx`  
**Informe de Auditoría de Terreno** — O&M / Planta Externa TIGO — sistema **TOA**.

| Campo | Valor |
|-------|--------|
| OT / Incidente | INC000002626965 |
| Ubicación | Av. Estación Santa Rosa con Progreso |
| EEAA | Elecnor |
| Técnico | Rafael Antonio Muñoz Soza |
| Revisión sistema | 06/07/26 |
| Inspección terreno | 08/07/26 |
| Elaborado | Sergio Briguez / Jaime Gonzalez Miño (10/07/26) |

**Hallazgo:** la EEAA cerró en TOA una actividad de planta externa con fotos de **mufa instalada** y **remate/ordenamiento de cable**. En terreno **no había mufa**; el cableado estaba en bandejas sobre un árbol — instalación no conforme.

**Impactos del informe (negocio):**
- Riesgo de pago/validación de trabajos no ejecutados conforme a lo informado.
- Pérdida de trazabilidad sistema ↔ evidencia ↔ terreno.
- Reproceso y sobrecosto.
- Indicadores de cierre/calidad distorsionados.
- Debilitamiento del control sobre EEAA y de la evidencia fotográfica.

**Acciones recomendadas en el informe** (entre otras): nueva evidencia georreferenciada, corregir cierre en TOA, registrar incumplimiento, escalamiento a Administración de Contrato, seguimiento de reincidencias.

### Problema técnico que ataca Verifica Fotos

Además del caso “trabajo no hecho”, en operaciones es frecuente que técnicos **reciclen fotos viejas** o hagan **recapturas de pantalla** (foto del celular de otro mostrando una foto antigua del OT) para cerrar actividades en TOA.

Verifica Fotos ayuda a detectar **evidencia fotográfica reciclada / no original** antes de validar el cierre, reforzando la trazabilidad y el control sobre EEAA — alineado con el foco del informe: *“asegurar calidad, cumplimiento y correcto uso de recursos”*.

**Alcance del informe de auditoría (importante):** el documento **no** describe el método interno de detección; solo evidencia sistema vs terreno. Verifica Fotos es la herramienta operativa/técnica para prevenir y auditar reciclaje de fotos a escala.

Escenario típico a detectar: el técnico fotografía la pantalla de un compañero que tiene abierta una foto antigua del OT.

## 2. Objetivo del producto

Aplicación de **escritorio** en Python (sin web) con:

1. Base SQLite: pHash, SHA-256, embedding CLIP (512 dims), thumbnail, EXIF.
2. Pipeline híbrido: pHash (filtro) → CLIP + FAISS (confirmación).
3. GUI CustomTkinter con scores duales y razón del match.
4. Gestión de base y exportación de reportes CSV.
5. Empaquetado con PyInstaller.

## 3. Stack (versiones actuales)

Fuente de verdad: `requirements.txt` (2026-07-15).

| Paquete | Versión | Notas |
|---------|---------|--------|
| Pillow | 11.0.0 | Imágenes |
| imagehash | 4.3.1 | pHash |
| piexif | 1.1.3 | EXIF |
| pillow-heif | 0.20.0 | HEIC |
| open-clip-torch | 2.30.0 | CLIP ViT-B/32 |
| faiss-cpu | 1.9.0 | Búsqueda vectorial |
| numpy | 1.26.4 | Vectores |
| customtkinter | 5.2.2 | GUI |
| darkdetect | 0.8.0 | Tema sistema |
| pytest | 8.3.4 | Tests |
| pytest-cov | 6.0.0 | Cobertura |
| torch / torchvision | (aparte) | **No** van en requirements.txt; instalar con índice CPU (Paso 8) |

**Hardware objetivo:** ThinkPad T14s Gen 4 — i7-1365U, 32 GB RAM, Iris Xe (**sin CUDA**). Dispositivo default: CPU/`auto`.

**Python:** preferir **3.12** en venv (pins `numpy==1.26.4` / `faiss-cpu==1.9.0` no encajan bien en 3.14).

## 4. Estructura del proyecto

```
verifica_fotos/
├── main.py                      # Entry (stub hasta GUI)
├── bench_real.py                # Bench fotos reales (operativo)
├── experimentos/                # Bloques 4–6 + BD matching (no producción aún)
├── bench_real/                  # LOCAL (gitignored): archivo_base, recapturas, BD, BD2, …
├── requirements.txt
├── README.md
├── PROMPT_MAESTRO.md            # Este documento
├── BITACORA.md                  # Historial de trabajo
├── INFORME_CLIENTE.md / .pdf    # Avance simple para cliente
├── INFORME_TECNICO_HANDOFF.md   # Handoff técnico (bloques 4–6 + BD)
├── pytest.ini
├── core/
│   ├── modelos.py               # Dataclasses y constantes
│   ├── db.py                    # SQLite schema + CRUD
│   ├── hasher.py                # pHash, SHA256, EXIF, thumbnail
│   ├── embedder.py              # CLIP lazy singleton
│   ├── indice_vectorial.py      # FAISS wrapper
│   ├── comparador.py            # Pipeline híbrido + veredictos
│   └── indexador.py             # Indexar carpetas en batch
├── ui/                          # PENDIENTE
│   ├── app.py
│   ├── tab_base.py
│   ├── tab_verificar.py
│   ├── tab_configuracion.py
│   └── widgets/
└── tests/
    ├── test_db.py
    ├── test_hasher.py
    ├── test_embedder.py
    ├── test_integracion.py
    └── dataset/generar_dataset.py
```

## 5. Modelo de datos (SQLite)

Tablas: `fotos`, `verificaciones`, `configuracion`.

- BD default: `~/.verifica_fotos/base.db`
- Índice FAISS: `indice.faiss` junto a la BD
- Embedding: `BLOB` float32 512 dims; modelo id `open_clip:ViT-B-32:openai`
- UNIQUE en `hash_sha256`

Config esperada: `umbral_phash`, `umbral_coseno`, `umbral_phash_amplio`, `modo_verificacion` (`solo_phash`|`hibrido`), `top_k_candidatos`, `dispositivo`, `batch_size`, `tema`.

## 6. Pipeline híbrido (regla de oro)

```
Foto sospechosa
  → pHash
  → candidatos Hamming ≤ umbral_phash_amplio (18)
  → si vacío: búsqueda CLIP global (no descartar)
  → embedding CLIP + FAISS top-K
  → combinar scores + margen (1º vs 2º coseno)
  → guardar en verificaciones
```

### Reglas de veredicto (aprox., configurable)

| Condición | Veredicto |
|-----------|-----------|
| pHash ≤ 5 y cos ≥ ~0.95 | `idéntica` |
| pHash ≤ umbral y cos ≥ umbral_coseno (+ margen si aplica) | `sospechosa` |
| pHash > umbral y cos ≥ ~0.90 (+ margen) | `sospechosa_cnn` |
| pHash ≤ umbral y cos bajo | `falso_positivo` |
| pHash lejos y cos ≥ umbral_solo_cnn (+ margen) | `sólo_cnn` |
| resto | `original` |

**Margen CLIP:** si el 1º y 2º candidato están muy cerca, no afirmar match “temático” (útil en dataset sintético; validar con fotos reales).

**Fallback:** sin CLIP → modo `solo_phash`.

## 7. Criterios de aceptación

1. `pip install -r requirements.txt` y app arranca.
2. Indexar N fotos → cada una con pHash + SHA256 + embedding + thumbnail.
3. Recaptura leve → `sospechosa` con razón clara.
4. Foto nueva → `original`.
5. Falso positivo típico de pHash → CLIP descarta → `falso_positivo`.
6. Fallback solo pHash sin CLIP.
7. FAISS persiste y se recarga.
8. Tests unitarios + integración.
9. PyInstaller produce `.exe` usable.

### Metas integración (dataset sintético)

- Recall recapturas ≥ **85%**
- Precisión ≥ **90%**
- Tasa FP ≤ **10%**

**Último resultado (2026-07-14):** recall 91.7%, precisión 100%, FP 0%.

## 8. Dataset de prueba

`tests/dataset/generar_dataset.py` genera:

- `archivo_base/` — 18 fotos (sello de identidad OT)
- `fotos_a_verificar/recapturas/` — 8 (deben matchear)
- `recapturas_extremas/` — 4 (difíciles)
- `originales_nuevas/` — 6 distractores (NO matchear)
- `casos_ambiguos/` — 5 misma temática + overlay (NO matchear)
- `ground_truth.csv`

```bash
python tests/dataset/generar_dataset.py --salida ./dataset_prueba
python -m pytest tests/test_integracion.py -v -s
```

## 9. Convenciones de código

- Comentarios y nombres en **español** (excepto términos técnicos: hash, thumbnail, embedding, batch).
- Type hints en APIs públicas.
- Operaciones bloqueantes en hilos (`ThreadPoolExecutor`) cuando haya GUI.
- Sin deps extra sin justificar.
- **Cada cambio relevante actualiza `PROMPT_MAESTRO.md` y `BITACORA.md`.**

## 10. Plan de trabajo (pasos)

| # | Paso | Estado |
|---|------|--------|
| 1 | requirements + estructura | HECHO |
| 2 | modelos + db + tests | HECHO |
| 3 | hasher + tests | HECHO |
| 4 | embedder + tests mock | HECHO |
| 5 | indice_vectorial | HECHO (unitarios formales pendientes) |
| 6 | comparador + reglas | HECHO + unitarios 3 escenarios |
| 6b | indexador + test integración | HECHO |
| 6c | bench_real.py (fotos campo) | HECHO (herramienta + set real corrió) |
| 6d | Bloque 3 higiene + tests comparador | HECHO |
| 6e | Bloque 4 experimentos (rectif / margen) | HECHO — **no integrar aún** |
| 6f | Bloque 5 features locales + dedup base | HECHO — ORB≥15 **100% recall, FP=0** (GT final) |
| 6g | Bloque 6 pipeline CLIP→ORB | HECHO — techo 72.7%@k=10 (cobertura CLIP); brute ORB sigue 100% |
| 6h | Prueba BD montón único (ORB all-pairs) | HECHO — 34 matches / 11 clusters / 11/11 GT; usuario validó |
| 6i | Carpeta `bench_real/BD2/` para 2º set | HECHO (vacía; pendiente fotos del usuario) |
| 7 | UI stub 3 tabs | PENDIENTE |
| 8 | Tab Base | PENDIENTE |
| 9 | Tab Verificar | PENDIENTE |
| 10 | Tab Configuración | PENDIENTE |
| 11 | PyInstaller + docs | PENDIENTE |

## 11. UX previstas (GUI)

- Modo oscuro por defecto.
- Primer uso: ofrecer descarga CLIP (~150 MB).
- Barra estado: fotos en base | modelo CLIP | modo.
- Bordes por severidad: rojo idéntica, naranja sospechosa, amarillo sólo_*, verde original.
- Drag & drop en Verificar.

## 12. Rendimiento objetivo

- Indexar 500 fotos CPU < 5 min
- Verificar 1 foto vs 10K < 3 s CPU
- Arranque sin CLIP < 2 s
- RAM reposo < 300 MB; con CLIP < 1 GB

## 13. Preguntas abiertas

1. ¿Margen CLIP y umbrales generalizan a fotos reales de campo? → **No con set actual** (recall 0%; FP ~40%). Experimentos rectif/margen no resuelven.
2. Python 3.12 en venv: **hecho** (tests 13/13). Mantener 3.12 como estándar.
3. ¿`sólo_cnn` cuenta como match positivo en operación real?
4. ¿Priorizar GUI, integrar ORB a `core/`, o más sets en `BD2/`?
5. **Señal ganadora actual:** ORB+RANSAC (inliers≥15) all-pairs sobre montón BD: 34 matches validados por usuario; CLIP solo no alcanza. Pipeline CLIP→ORB limitado por cobertura (~82%@k=10).
6. `bench_real/BD2/` creada para segundo lote de fotos (pendiente usuario).

## 14. Respaldo GitHub

- Repo **privado**: https://github.com/critapiaa-beep/verifica-fotos
- Rama: `main`
- Último checkpoint: ver `git log -1` tras "Guarda todo" 2026-07-20 (informes cliente/técnico)
- Local: `c:\Users\tapia\Documentos\red-neuronal` (incluye `verifica_fotos/`)
- Datos de campo: `verifica_fotos/bench_real/{archivo_base,recapturas,originales_nuevas,BD,BD2}/` (local, no en repo)
- Para respaldar: comando usuario **"Guarda todo"** → docs + commit + push
- Cliente: [`INFORME_CLIENTE.md`](INFORME_CLIENTE.md) / PDF; técnico: [`INFORME_TECNICO_HANDOFF.md`](INFORME_TECNICO_HANDOFF.md)

## 15. Documentación viva (obligatorio)

En **cada** cambio relevante del proyecto:

1. Actualizar este archivo (`PROMPT_MAESTRO.md`): estado del plan, stack, decisiones.
2. Añadir entrada en [`BITACORA.md`](BITACORA.md) con fecha, qué se hizo, tests y archivos.
3. Si cambia el flujo de uso → también `README.md`.

### Comando "Guarda todo"

Cuando el usuario diga **"Guarda todo"**, el agente debe:

1. Actualizar `PROMPT_MAESTRO.md` + `BITACORA.md` (y README si aplica).
2. Commit de todo lo relevante.
3. **`git push`** a https://github.com/critapiaa-beep/verifica-fotos
4. Confirmar commit + estado limpio.

No cerrar una tarea sin dejar rastro en bitácora + prompt maestro.
