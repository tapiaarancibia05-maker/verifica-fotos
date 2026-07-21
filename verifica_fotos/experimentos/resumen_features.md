# Resumen — Features locales (Bloque 5)

- Base: 24 | Recapturas: 11 | Nuevas: 4
- Comparaciones totales (filas CSV): 720

## Separación — SIFT

| consulta | inliers_v | inliers_falso | sep | top1 OK | base_v | mejor_falso |
|---|---:|---:|---:|:---:|---|---|
| IMG_2945.HEIC | 305 | 244 | 61 | SI | 20260720_181544.jpg | 20260720_181546.jpg |
| IMG_2946.HEIC | 301 | 15 | 286 | SI | 20260720_183135.jpg | 20260720_181102.jpg |
| IMG_2947.HEIC | 479 | 55 | 424 | SI | 20260720_181547.jpg | 20260720_181546.jpg |
| IMG_2948.HEIC | 207 | 42 | 165 | SI | 20260720_181126.jpg | 20260720_181117.jpg |
| IMG_2949.HEIC | 399 | 14 | 385 | SI | 20260720_181102.jpg | 20260720_181056.jpg |
| IMG_2950.HEIC | 266 | 62 | 204 | SI | 20260720_180912.jpg | 20260720_181117.jpg |
| IMG_2951.HEIC | 252 | 64 | 188 | SI | 20260720_180902.jpg | 20260720_180912.jpg |
| IMG_2952.HEIC | 910 | 6 | 904 | SI | 20260720_180834.jpg | 20260720_182650.jpg |
| IMG_2954.HEIC | 59 | 5 | 54 | SI | 20260720_180819.jpg | 20260720_181323.jpg |
| IMG_2955.HEIC | 484 | 131 | 353 | SI | 20260720_181252.jpg | 20260720_181102.jpg |
| IMG_2957.HEIC | 702 | 99 | 603 | SI | 20260720_181544.jpg | 20260720_181546.jpg |

## Separación — ORB

| consulta | inliers_v | inliers_falso | sep | top1 OK | base_v | mejor_falso |
|---|---:|---:|---:|:---:|---|---|
| IMG_2945.HEIC | 346 | 264 | 82 | SI | 20260720_181544.jpg | 20260720_181546.jpg |
| IMG_2946.HEIC | 248 | 9 | 239 | SI | 20260720_183135.jpg | 20260720_182606.jpg |
| IMG_2947.HEIC | 434 | 80 | 354 | SI | 20260720_181547.jpg | 20260720_181546.jpg |
| IMG_2948.HEIC | 271 | 7 | 264 | SI | 20260720_181126.jpg | 20260720_183135.jpg |
| IMG_2949.HEIC | 378 | 6 | 372 | SI | 20260720_181102.jpg | 20260720_181547.jpg |
| IMG_2950.HEIC | 392 | 99 | 293 | SI | 20260720_180912.jpg | 20260720_180902.jpg |
| IMG_2951.HEIC | 411 | 37 | 374 | SI | 20260720_180902.jpg | 20260720_180912.jpg |
| IMG_2952.HEIC | 709 | 5 | 704 | SI | 20260720_180834.jpg | 20260720_181544.jpg |
| IMG_2954.HEIC | 100 | 8 | 92 | SI | 20260720_180819.jpg | 20260720_182659.jpg |
| IMG_2955.HEIC | 737 | 8 | 729 | SI | 20260720_181252.jpg | 20260720_180819.jpg |
| IMG_2957.HEIC | 437 | 117 | 320 | SI | 20260720_181544.jpg | 20260720_181546.jpg |

## Distribuciones de inliers

- **SIFT verdaderos:** n=14 min=59 med=303 max=910 mean=360.9
- **SIFT falsos:** n=346 min=0 med=8 max=244 mean=13.1
- **ORB verdaderos:** n=14 min=100 med=373 max=737 mean=374.5
- **ORB falsos:** n=346 min=0 med=5 max=264 mean=7.2

## Curva de decisión (umbrales de inliers)

### SIFT

| umbral | recall | FP | detalle |
|---:|---:|---:|---|
| 10 | 100.0% | 100.0% | TP=11/11 FP=4/4 |
| 15 | 100.0% | 100.0% | TP=11/11 FP=4/4 |
| 20 | 100.0% | 100.0% | TP=11/11 FP=4/4 |
| 25 | 100.0% | 100.0% | TP=11/11 FP=4/4 |
| 30 | 100.0% | 100.0% | TP=11/11 FP=4/4 |
| 40 | 100.0% | 75.0% | TP=11/11 FP=3/4 |
| 50 | 100.0% | 75.0% | TP=11/11 FP=3/4 |

### ORB

| umbral | recall | FP | detalle |
|---:|---:|---:|---|
| 10 | 100.0% | 25.0% | TP=11/11 FP=1/4 |
| 15 | 100.0% | 0.0% | TP=11/11 FP=0/4 |
| 20 | 100.0% | 0.0% | TP=11/11 FP=0/4 |
| 25 | 100.0% | 0.0% | TP=11/11 FP=0/4 |
| 30 | 100.0% | 0.0% | TP=11/11 FP=0/4 |
| 40 | 100.0% | 0.0% | TP=11/11 FP=0/4 |
| 50 | 100.0% | 0.0% | TP=11/11 FP=0/4 |

## Tiempos

- **SIFT:** 360 cmp, mediana 135.2 ms, total 47.8s
- **ORB:** 360 cmp, mediana 97.6 ms, total 35.0s

## Veredicto

Mejor bajo criterio (prioriza FP=0, luego recall, luego SIFT): **ORB @ inliers≥15** → recall 100.0% (11/11), FP=0/4. Criterio éxito (≥70% recall, FP=0): SÍ.

**Lectura:** la señal justifica rediseñar el comparador como pipeline candidatos (CLIP/pHash) → verificador geométrico (ORB, umbral 15).
