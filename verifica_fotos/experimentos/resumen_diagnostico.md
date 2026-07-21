# Resumen diagnóstico matches (Bloque 5b)

Imágenes en `experimentos/matches_visual/` (solo inliers RANSAC dibujados).

## Casos visualizados

| etiqueta | consulta | base | inl | sanos | fracQ | fracB | det | degen | motivo |
|---|---|---|---:|---:|---:|---:|---:|:---:|---|
| anomalia_910 | IMG_2952.HEIC | 20260720_180834.jpg | 910 | 910 | 0.5868 | 0.344 | 0.1722 | NO | ok |
| anomalia_484 | IMG_2955.HEIC | 20260720_181252.jpg | 484 | 484 | 0.4219 | 0.2882 | 0.4091 | NO | ok |
| anomalia_399 | IMG_2949.HEIC | 20260720_181102.jpg | 399 | 399 | 0.8837 | 0.3948 | 0.2203 | NO | ok |
| anomalia_305 | IMG_2945.HEIC | 20260720_181544.jpg | 305 | 305 | 0.5742 | 0.2101 | 0.2077 | NO | ok |
| anomalia_252 | IMG_2951.HEIC | 20260720_180902.jpg | 252 | 252 | 0.6267 | 0.2478 | 0.2844 | NO | ok |
| tp | IMG_2947.HEIC | 20260720_181547.jpg | 479 | 479 | 0.6908 | 0.3293 | 0.2655 | NO | ok |
| tp | IMG_2948.HEIC | 20260720_181126.jpg | 207 | 0 | 0.452 | 0.1806 | 0.2245 | SI | dispersion(frac_q=0.452,frac_b=0.181<0.2) |
| tp | IMG_2950.HEIC | 20260720_180912.jpg | 266 | 266 | 0.4316 | 0.2084 | 0.239 | NO | ok |
| tp | IMG_2957.HEIC | 20260720_181544.jpg | 702 | 702 | 0.9644 | 0.4807 | 0.259 | NO | ok |
| border_59 | IMG_2954.HEIC | 20260720_180819.jpg | 59 | 0 | 0.3022 | 0.1122 | 0.2658 | SI | dispersion(frac_q=0.302,frac_b=0.112<0.2) |

## Separación raw vs sanos (SIFT)

| consulta | inl_v | san_v | inl_f | san_f | top1_raw OK | top1_sanos OK |
|---|---:|---:|---:|---:|:---:|:---:|
| IMG_2945.HEIC | 9 | 0 | 305 | 305 | NO | NO |
| IMG_2946.HEIC | 8 | 0 | 15 | 5 | NO | NO |
| IMG_2947.HEIC | 479 | 479 | 55 | 5 | SI | SI |
| IMG_2948.HEIC | 207 | 0 | 42 | 0 | SI | NO |
| IMG_2949.HEIC | 14 | 0 | 399 | 399 | NO | NO |
| IMG_2950.HEIC | 266 | 266 | 62 | 0 | SI | SI |
| IMG_2951.HEIC | 26 | 0 | 252 | 252 | NO | NO |
| IMG_2952.HEIC | 5 | 0 | 910 | 910 | NO | NO |
| IMG_2954.HEIC | 0 | 0 | 59 | 0 | NO | NO |
| IMG_2955.HEIC | 131 | 0 | 484 | 484 | NO | NO |
| IMG_2957.HEIC | 702 | 702 | 99 | 99 | SI | SI |

## Curvas de decisión

### SIFT inliers RAW (sin filtro)

| umbral | recall | FP | detalle |
|---:|---:|---:|---|
| 10 | 36.4% | 100.0% | TP=4/11 FP=5/5 |
| 15 | 36.4% | 100.0% | TP=4/11 FP=5/5 |
| 20 | 36.4% | 100.0% | TP=4/11 FP=5/5 |
| 25 | 36.4% | 100.0% | TP=4/11 FP=5/5 |
| 30 | 36.4% | 100.0% | TP=4/11 FP=5/5 |
| 40 | 36.4% | 80.0% | TP=4/11 FP=4/5 |
| 50 | 36.4% | 80.0% | TP=4/11 FP=4/5 |

### SIFT inliers SANOS (anti-degeneración)

| umbral | recall | FP | detalle |
|---:|---:|---:|---|
| 10 | 27.3% | 20.0% | TP=3/11 FP=1/5 |
| 15 | 27.3% | 0.0% | TP=3/11 FP=0/5 |
| 20 | 27.3% | 0.0% | TP=3/11 FP=0/5 |
| 25 | 27.3% | 0.0% | TP=3/11 FP=0/5 |
| 30 | 27.3% | 0.0% | TP=3/11 FP=0/5 |
| 40 | 27.3% | 0.0% | TP=3/11 FP=0/5 |
| 50 | 27.3% | 0.0% | TP=3/11 FP=0/5 |

## Criterios anti-degeneración

- Dispersión: bbox inliers ≥ 20% del área (consulta y base).
- Homografía: det(H[:2,:2]) ∈ [0.1, 10.0] y det > 0 (sin reflexión).
- Si falla alguno → `inliers_sanos = 0` y se marca degenerado.

- Comparaciones totales: 368; con inl>0 marcadas degeneradas: 318.

**Nota:** `pares.csv` no fue modificado. Revisar las imágenes en `matches_visual/` para corregir etiquetas a mano.

