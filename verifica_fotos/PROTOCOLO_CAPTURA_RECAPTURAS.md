# Protocolo de captura — dataset de recapturas

**Para qué:** entrenar el detector intrínseco, el que decide si una foto es la
foto de una pantalla **sin necesitar la original**.

---

## Dato que condiciona todo

Las fotos operativas llegan desde **TOA**, que las reduce a **~0.3 MP**
(410×700, 586×1000...). Esa es la calidad de trabajo **definitiva**: el técnico
fotografía, sube al sistema, y de ahí salen los respaldos. No hay acceso al
archivo original del celular en el flujo real.

Todo lo que sigue asume esa resolución. Una versión anterior de este documento
recomendaba trabajar con los originales del celular y **estaba equivocada**.

### Qué sobrevive al downscale y qué no

Medido sobre 25 fotos de 4 grupos de reutilización confirmados:

| Señal | AUC | Estado |
|---|---:|---|
| Moiré (interferencia de rejilla) | 0.39 | **Destruida.** No usar. |
| Nitidez / energía de alta frecuencia | ~0.70 | Débil pero real: la recaptura es más borrosa |
| Contraste global | 0.35 | Débil |
| Marco de pantalla en el borde | 0.49 | No sirve como score poblacional; sí como indicio raro de alta precisión |

**Implicación:** las features espectrales a mano se quedan sin material. En
cambio 400×700 es un tamaño de entrada normal para una CNN, así que la vía
neuronal pasa a ser la apropiada — puede aprender indicios de contexto (reflejos,
brillo de pantalla, bordes, encuadre) que no se pueden escribir a mano.

---

## Regla de oro: los positivos deben pasar por TOA

> **Fotografía la pantalla, sube esa foto a TOA, y descárgala desde ahí.**

Si los positivos se guardan directo del celular y los negativos vienen de TOA,
el modelo aprende a distinguir **procesamientos**, no pantallas. Es el mismo
error que ya inutilizó `bench_real/` (positivos HEIC de iPhone contra negativos
JPEG de otro equipo: separables por dimensiones, AUC 1.000 sin mirar la imagen).

Ambas clases tienen que recorrer el mismo camino.

---

## Qué capturar

### Positivos (recapturas)

Para cada foto original disponible: mostrarla en una pantalla, fotografiarla con
un celular de terreno, **y subirla a TOA**.

Variar entre repeticiones:

| Variable | Valores a cubrir |
|---|---|
| Pantalla | notebook, celular, monitor externo (mínimo 2 modelos) |
| Cámara | todos los modelos del parque (hoy casi todo SM-A146M) |
| Distancia | cerca y lejos (que se vea el borde en algunas) |
| Ángulo | frontal y 10–25° |
| Brillo de pantalla | bajo, medio, máximo |
| Luz ambiente | día, interior, noche |

Meta: **≥ 10 recapturas por original**.

### Negativos (originales)

Fotos genuinas de terreno bajadas de TOA. Ya hay ~369 disponibles de mayo y
junio. **Incluir fotos de pantallas de instrumento** (OTDR VIAVI): son legítimas
y aparecen en 13 de 26 OTs. Sin ellas el detector marcaría cada medición.

---

## Cómo se valida

1. **Split por escena.** Recaptura y original son la misma escena; si caen en
   folds distintos el modelo memoriza postes. Implementado en
   `recaptura/datos.py::construir_grupos`.
2. **Dejar una pantalla completa fuera** del entrenamiento y medir sobre ella.
3. **Auditoría de atajos.** `exp_recaptura_baseline.py` avisa si las clases se
   separan por formato o dimensiones. Debe salir limpia antes de creer nada.

---

## Semilla de positivos ya disponible

Los 4 grupos de reutilización confirmados (`experimentos/auditoria_ots/`)
aportan ~15 fotos reutilizadas a la resolución correcta. La etiqueta se infiere
de la fecha del overlay (la OT más antigua tendría la original), así que es una
etiqueta **débil**: la más antigua podría ser a su vez recaptura de algo previo.
Sirve para arrancar, no para medir.
