Resumen de handoff — Verifica Fotos (verificación híbrida pHash + CLIP)
Copia esto a Claude si quieres una segunda opinión.

Problema
Soy técnico de campo en telecomunicaciones. Recibo fotos de reportes de instalación/mantenimiento y necesito detectar fotos recicladas, en especial recapturas de pantalla (foto de otro celular mostrando la original).

Ya existía la idea de un CLI con pHash. El objetivo es una app de escritorio con pipeline híbrido en 2 etapas.

Solución diseñada
Etapa 1 (rápida): pHash → candidatos con Hamming ≤ umbral amplio (default 18).
Etapa 2 (precisa): embedding CLIP (ViT-B/32, 512 dims) + FAISS (coseno).
Combinación de scores → veredictos: idéntica, sospechosa, sospechosa_cnn, falso_positivo, original, sólo_phash, sólo_cnn.
Persistencia en SQLite + índice FAISS (indice.faiss).
GUI CustomTkinter (aún no implementada).
Fallback a solo pHash si CLIP no está disponible.
Stack: Python, CustomTkinter, SQLite, Pillow/imagehash/piexif/pillow-heif, PyTorch CPU, open_clip, faiss-cpu, PyInstaller.

Hardware del usuario
Lenovo ThinkPad T14s Gen 4:

i7-1365U, 32 GB RAM, Iris Xe (sin NVIDIA) → solo CPU
Windows 11 Home
Python 3.14 (única versión instalada) — forzaron pins más nuevos (torch>=2.9, faiss-cpu>=1.12, numpy 2.5)
Estado del repo (verifica_fotos/)
Implementado (core)
Módulo	Rol
core/modelos.py
Dataclasses + constantes + defaults de config
core/db.py
Schema SQLite, CRUD fotos/verificaciones/config, candidatos pHash
core/hasher.py
pHash, SHA-256, EXIF, thumbnail 200×200, serialización embeddings
core/embedder.py
CLIP lazy singleton, batch encode L2-normalizado
core/indice_vectorial.py
FAISS IndexFlatIP + IndexIDMap2
core/comparador.py
Pipeline híbrido + reglas de veredicto + margen CLIP (1º vs 2º)
core/indexador.py
Indexar carpeta → BD + FAISS en batches
Tests
Unitarios: test_db, test_hasher, test_embedder (mock sin pesos)
Integración: test_integracion.py + tests/dataset/generar_dataset.py
Resultado integración (última corrida): recall 91.7 %, precisión 100 %, FP 0 % (metas: ≥85 / ≥90 / ≤10)
NO implementado aún
GUI (ui/app.py, tabs Base / Verificar / Configuración, widgets)
Empaquetado PyInstaller documentado al detalle (solo previsto)
Unitarios dedicados de indice_vectorial / comparador (criterios originales pedían 2+2+3)
main.py sigue siendo stub
Decisiones / desviaciones respecto al prompt original
Pins de deps subieron por Python 3.14 (torch==2.9.0, faiss-cpu==1.12.0, etc.).
Dataset sintético reforzado: sello de identidad por foto (banda + OT + barras), semillas fijas, originales nuevas = distractores (no misma escena telecom), ambiguos con overlay fuerte.
Comparador añadió margen entre 1º y 2º score CLIP para reducir FP “por temática”. Zona gris pHash-sin-CLIP-confirmado → falso_positivo (no sólo_phash) en modo híbrido.
Integración E2E se adelantó respecto al plan por pasos (GUI pendiente).
Cómo correr
cd verifica_fotos
python -m pytest tests/test_integracion.py -v -s
# (pytest no está en PATH; usar python -m pytest)
Generar dataset manual:

python tests/dataset/generar_dataset.py --salida ./dataset_prueba
Preguntas abiertas para una segunda opinión
¿El margen CLIP + umbrales actuales generalizan a fotos reales de campo, o solo al dataset sintético?
¿Conviene exigir Python 3.12 + venv antes de seguir (GUI + PyInstaller), o seguir en 3.14?
Prioridad siguiente: ¿GUI completa, o más hardening del comparador + tests unitarios del pipeline?
¿El veredicto sólo_cnn debería contar como “match positivo” en operación real, o solo en modo permisivo?
Alternativas: modelo CLIP más fuerte, o un clasificador binario “recaptura vs original” encima de scores.
Criterios de aceptación originales (checklist)

 DB + hasher + embedder + FAISS + comparador básico
Resumen de handoff — Verifica Fotos (verificación híbrida pHash + CLIP)
Copia esto a Claude si quieres una segunda opinión.

Problema
Soy técnico de campo en telecomunicaciones. Recibo fotos de reportes de instalación/mantenimiento y necesito detectar fotos recicladas, en especial recapturas de pantalla (foto de otro celular mostrando la original).

Ya existía la idea de un CLI con pHash. El objetivo es una app de escritorio con pipeline híbrido en 2 etapas.

Solución diseñada
Etapa 1 (rápida): pHash → candidatos con Hamming ≤ umbral amplio (default 18).
Etapa 2 (precisa): embedding CLIP (ViT-B/32, 512 dims) + FAISS (coseno).
Combinación de scores → veredictos: idéntica, sospechosa, sospechosa_cnn, falso_positivo, original, sólo_phash, sólo_cnn.
Persistencia en SQLite + índice FAISS (indice.faiss).
GUI CustomTkinter (aún no implementada).
Fallback a solo pHash si CLIP no está disponible.
Stack: Python, CustomTkinter, SQLite, Pillow/imagehash/piexif/pillow-heif, PyTorch CPU, open_clip, faiss-cpu, PyInstaller.

Hardware del usuario
Lenovo ThinkPad T14s Gen 4:

i7-1365U, 32 GB RAM, Iris Xe (sin NVIDIA) → solo CPU
Windows 11 Home
Python 3.14 (única versión instalada) — forzaron pins más nuevos (torch>=2.9, faiss-cpu>=1.12, numpy 2.5)
Estado del repo (verifica_fotos/)
Implementado (core)
Módulo	Rol
core/modelos.py
Dataclasses + constantes + defaults de config
core/db.py
Schema SQLite, CRUD fotos/verificaciones/config, candidatos pHash
core/hasher.py
pHash, SHA-256, EXIF, thumbnail 200×200, serialización embeddings
core/embedder.py
CLIP lazy singleton, batch encode L2-normalizado
core/indice_vectorial.py
FAISS IndexFlatIP + IndexIDMap2
core/comparador.py
Pipeline híbrido + reglas de veredicto + margen CLIP (1º vs 2º)
core/indexador.py
Indexar carpeta → BD + FAISS en batches
Tests
Unitarios: test_db, test_hasher, test_embedder (mock sin pesos)
Integración: test_integracion.py + tests/dataset/generar_dataset.py
Resultado integración (última corrida): recall 91.7 %, precisión 100 %, FP 0 % (metas: ≥85 / ≥90 / ≤10)
NO implementado aún
GUI (ui/app.py, tabs Base / Verificar / Configuración, widgets)
Empaquetado PyInstaller documentado al detalle (solo previsto)
Unitarios dedicados de indice_vectorial / comparador (criterios originales pedían 2+2+3)
main.py sigue siendo stub
Decisiones / desviaciones respecto al prompt original
Pins de deps subieron por Python 3.14 (torch==2.9.0, faiss-cpu==1.12.0, etc.).
Dataset sintético reforzado: sello de identidad por foto (banda + OT + barras), semillas fijas, originales nuevas = distractores (no misma escena telecom), ambiguos con overlay fuerte.
Comparador añadió margen entre 1º y 2º score CLIP para reducir FP “por temática”. Zona gris pHash-sin-CLIP-confirmado → falso_positivo (no sólo_phash) en modo híbrido.
Integración E2E se adelantó respecto al plan por pasos (GUI pendiente).
Cómo correr
cd verifica_fotos
python -m pytest tests/test_integracion.py -v -s
# (pytest no está en PATH; usar python -m pytest)
Generar dataset manual:

python tests/dataset/generar_dataset.py --salida ./dataset_prueba
Preguntas abiertas para una segunda opinión
¿El margen CLIP + umbrales actuales generalizan a fotos reales de campo, o solo al dataset sintético?
¿Conviene exigir Python 3.12 + venv antes de seguir (GUI + PyInstaller), o seguir en 3.14?
Prioridad siguiente: ¿GUI completa, o más hardening del comparador + tests unitarios del pipeline?
¿El veredicto sólo_cnn debería contar como “match positivo” en operación real, o solo en modo permisivo?
Alternativas: modelo CLIP más fuerte, o un clasificador binario “recaptura vs original” encima de scores.
Criterios de aceptación originales (checklist)

 DB + hasher + embedder + FAISS + comparador básico

 Integración dataset con recall/precisión/FP

 python main.py con GUI usableResumen de handoff — Verifica Fotos (verificación híbrida pHash + CLIP)
Copia esto a Claude si quieres una segunda opinión.

Problema
Soy técnico de campo en telecomunicaciones. Recibo fotos de reportes de instalación/mantenimiento y necesito detectar fotos recicladas, en especial recapturas de pantalla (foto de otro celular mostrando la original).

Ya existía la idea de un CLI con pHash. El objetivo es una app de escritorio con pipeline híbrido en 2 etapas.

Solución diseñada
Etapa 1 (rápida): pHash → candidatos con Hamming ≤ umbral amplio (default 18).
Etapa 2 (precisa): embedding CLIP (ViT-B/32, 512 dims) + FAISS (coseno).
Combinación de scores → veredictos: idéntica, sospechosa, sospechosa_cnn, falso_positivo, original, sólo_phash, sólo_cnn.
Persistencia en SQLite + índice FAISS (indice.faiss).
GUI CustomTkinter (aún no implementada).
Fallback a solo pHash si CLIP no está disponible.
Stack: Python, CustomTkinter, SQLite, Pillow/imagehash/piexif/pillow-heif, PyTorch CPU, open_clip, faiss-cpu, PyInstaller.

Hardware del usuario
Lenovo ThinkPad T14s Gen 4:

i7-1365U, 32 GB RAM, Iris Xe (sin NVIDIA) → solo CPU
Windows 11 Home
Python 3.14 (única versión instalada) — forzaron pins más nuevos (torch>=2.9, faiss-cpu>=1.12, numpy 2.5)
Estado del repo (verifica_fotos/)
Implementado (core)
Módulo	Rol
core/modelos.py
Dataclasses + constantes + defaults de config
core/db.py
Schema SQLite, CRUD fotos/verificaciones/config, candidatos pHash
core/hasher.py
pHash, SHA-256, EXIF, thumbnail 200×200, serialización embeddings
core/embedder.py
CLIP lazy singleton, batch encode L2-normalizado
core/indice_vectorial.py
FAISS IndexFlatIP + IndexIDMap2
core/comparador.py
Pipeline híbrido + reglas de veredicto + margen CLIP (1º vs 2º)
core/indexador.py
Indexar carpeta → BD + FAISS en batches
Tests
Unitarios: test_db, test_hasher, test_embedder (mock sin pesos)
Integración: test_integracion.py + tests/dataset/generar_dataset.py
Resultado integración (última corrida): recall 91.7 %, precisión 100 %, FP 0 % (metas: ≥85 / ≥90 / ≤10)
NO implementado aún
GUI (ui/app.py, tabs Base / Verificar / Configuración, widgets)
Empaquetado PyInstaller documentado al detalle (solo previsto)
Unitarios dedicados de indice_vectorial / comparador (criterios originales pedían 2+2+3)
main.py sigue siendo stub
Decisiones / desviaciones respecto al prompt original
Pins de deps subieron por Python 3.14 (torch==2.9.0, faiss-cpu==1.12.0, etc.).
Dataset sintético reforzado: sello de identidad por foto (banda + OT + barras), semillas fijas, originales nuevas = distractores (no misma escena telecom), ambiguos con overlay fuerte.
Comparador añadió margen entre 1º y 2º score CLIP para reducir FP “por temática”. Zona gris pHash-sin-CLIP-confirmado → falso_positivo (no sólo_phash) en modo híbrido.
Integración E2E se adelantó respecto al plan por pasos (GUI pendiente).
Cómo correr
cd verifica_fotos
python -m pytest tests/test_integracion.py -v -s
# (pytest no está en PATH; usar python -m pytest)
Generar dataset manual:

python tests/dataset/generar_dataset.py --salida ./dataset_prueba
Preguntas abiertas para una segunda opinión
¿El margen CLIP + umbrales actuales generalizan a fotos reales de campo, o solo al dataset sintético?
¿Conviene exigir Python 3.12 + venv antes de seguir (GUI + PyInstaller), o seguir en 3.14?
Prioridad siguiente: ¿GUI completa, o más hardening del comparador + tests unitarios del pipeline?
¿El veredicto sólo_cnn debería contar como “match positivo” en operación real, o solo en modo permisivo?
Alternativas: modelo CLIP más fuerte, o un clasificador binario “recaptura vs original” encima de scores.
Criterios de aceptación originales (checklist)

 DB + hasher + embedder + FAISS + comparador básico

 Integración dataset con recall/precisión/FP

 python main.py con GUI usable

 Modo solo pHash graceful en UI

 Export CSV / gestión base en tabs

 PyInstaller .exe

 Unitarios formalizados índice (2) + comparador (3)

 Modo solo pHash graceful en UI

 Export CSV / gestión base en tabs

 PyInstaller .exe

 Unitarios formalizados índice (2) + comparador (3)
 Integración dataset con recall/precisión/FP

 python main.py con GUI usable

 Modo solo pHash graceful en UI

 Export CSV / gestión base en tabs

 PyInstaller .exe

 Unitarios formalizados índice (2) + comparador (3)