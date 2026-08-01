# Baseline detección de recaptura (intrínseca)

- Fotos: **39** (11 recapturas / 28 originales)
- Grupos (escena): **27**
- Parches por foto: 16 × 256px a resolución nativa
- Validación: Leave-One-Group-Out

## Auditoría de atajos

- Formatos positivos: `{'HEIF': 11}`
- Formatos negativos: `{'JPEG': 28}`
- Dimensiones positivos: `{'3024x4032': 11}`
- Dimensiones negativos: `{'4032x1816': 28}`
- AUC solo con ancho/alto/aspecto: **1.000** (sano ≈ 0.5)

> **DATASET CONTAMINADO.** Las clases se separan por metadatos sin mirar
> el contenido. Las métricas siguientes miden el atajo, no la detección
> de moiré. No usar como evidencia de que el detector funciona.

## Resultados LOGO

- AUC: **1.000**
- @0.5 → recall **100.0%**, precisión **91.7%**, tasa FP **3.6%**

| score | clase | archivo |
|---:|:--:|---|
| 0.999 | recaptura | `IMG_2949.HEIC` |
| 0.999 | recaptura | `IMG_2951.HEIC` |
| 0.998 | recaptura | `IMG_2955.HEIC` |
| 0.998 | recaptura | `IMG_2952.HEIC` |
| 0.997 | recaptura | `IMG_2946.HEIC` |
| 0.995 | recaptura | `IMG_2945.HEIC` |
| 0.990 | recaptura | `IMG_2954.HEIC` |
| 0.990 | recaptura | `IMG_2957.HEIC` |
| 0.988 | recaptura | `IMG_2947.HEIC` |
| 0.977 | recaptura | `IMG_2950.HEIC` |
| 0.948 | recaptura | `IMG_2948.HEIC` |
| 0.519 | original | `20260720_181544.jpg` |
| 0.482 | original | `20260720_181547.jpg` |
| 0.416 | original | `20260720_183003.jpg` |
| 0.362 | original | `20260720_181546.jpg` |
| 0.351 | original | `20260720_183124.jpg` |
| 0.266 | original | `20260720_182628.jpg` |
| 0.113 | original | `20260720_183241.jpg` |
| 0.112 | original | `20260720_181252.jpg` |
| 0.109 | original | `20260720_182659.jpg` |
| 0.063 | original | `20260720_183120.jpg` |
| 0.062 | original | `20260720_181314.jpg` |
| 0.057 | original | `20260720_181301.jpg` |
| 0.054 | original | `20260720_182606.jpg` |
| 0.049 | original | `20260720_183135.jpg` |
| 0.039 | original | `20260720_180819.jpg` |
| 0.038 | original | `20260720_180902.jpg` |
| 0.034 | original | `20260720_181323.jpg` |
| 0.027 | original | `20260720_181117.jpg` |
| 0.027 | original | `20260720_183019.jpg` |
| 0.014 | original | `20260720_180912.jpg` |
| 0.008 | original | `20260720_181056.jpg` |
| 0.006 | original | `20260720_181102.jpg` |
| 0.003 | original | `20260720_182650.jpg` |
| 0.002 | original | `20260720_181126.jpg` |
| 0.001 | original | `20260720_180834.jpg` |
| 0.001 | original | `20260720_183009.jpg` |
| 0.000 | original | `20260720_183037.jpg` |
| 0.000 | original | `20260720_183058.jpg` |

## Features más pesadas (modelo global)

| feature | peso |
|---|---:|
| `fft_radial_2` | -1.164 |
| `fft_radial_0` | +1.144 |
| `fft_radial_1` | -0.984 |
| `contraste_local` | +0.822 |
| `fft_pico_anillo` | +0.667 |
| `fft_radial_5` | +0.638 |
| `residuo_std` | -0.623 |
| `fft_radial_4` | +0.611 |
| `blockiness_8` | -0.512 |
| `saturacion_std` | +0.403 |

## Poder discriminante por feature (nivel foto)

| feature | AUC | media recapturas | media originales |
|---|---:|---:|---:|
| `fft_radial_2` | 0.000 | 0.126 | 0.139 |
| `fft_radial_1` | 0.010 | 0.137 | 0.155 |
| `fft_radial_5` | 0.961 | 0.114 | 0.103 |
| `fft_pico_anillo` | 0.955 | 1.635 | 1.338 |
| `fft_radial_6` | 0.945 | 0.106 | 0.095 |
| `fft_energia_hf` | 0.945 | 0.437 | 0.401 |
| `fft_radial_4` | 0.886 | 0.119 | 0.114 |
| `fft_radial_7` | 0.864 | 0.098 | 0.089 |
| `blockiness_8` | 0.162 | 1.060 | 1.132 |
| `fft_radial_3` | 0.188 | 0.123 | 0.126 |
| `contraste_local` | 0.782 | 66.190 | 54.168 |
| `fft_pendiente_hf` | 0.773 | -0.331 | -0.423 |
| `saturacion_std` | 0.750 | 52.683 | 40.489 |
| `residuo_std` | 0.338 | 2.290 | 2.945 |
| `residuo_curtosis` | 0.338 | 8.564 | 11.168 |
| `laplaciano_var` | 0.409 | 161.392 | 218.467 |
| `saturacion_media` | 0.578 | 124.452 | 110.594 |
| `fft_radial_0` | 0.464 | 0.178 | 0.178 |

**`fft_pico_anillo`**: AUC=0.955, pero **no interpretable**: positivos y negativos vienen de cámaras y formatos distintos, así que cualquier diferencia espectral se explica igual de bien por el pipeline de cámara que por la pantalla. Se necesita el set controlado para decidir.

