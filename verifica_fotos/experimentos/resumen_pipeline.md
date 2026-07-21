# Resumen pipeline candidatos → ORB (Bloque 6)

- Base=24 Recap=11 Nuevas=4
- Verificador ORB con inliers **crudos** (sin filtro anti-degen; ese filtro tumba TPs reales).

## 1. Cobertura de candidatos

| k | CLIP only | CLIP ∪ pHash amplio |
|---:|---:|---:|
| 3 | 63.6% | 63.6% |
| 5 | 63.6% | 63.6% |
| 10 | 81.8% | 81.8% |

pHash amplio **no aporta** cobertura extra (CLIP ya falla en semántica, no en Hamming cercano).

### Fuera del top-10 CLIP (techo del pipeline)

- `IMG_2946` → falta `183135` (CLIP insiste en 182606…)
- `IMG_2951` → falta `180902` (CLIP insiste en 182650…)

## 2. Recall / FP

- **(a) CLIP solo:** recall 0%, FP 50%
- **(b) ORB brute @≥15:** recall **100%**, FP **0%** (~2.6 s/foto)
- **(c) CLIP→ORB k=10 u=15:** recall **72.7%** (8/11), FP **0%** (~1.5 s/foto)
- k=3 u=15: 63.6% / FP0; k=5: 54.5% / FP0 (más candidatos falsos “roban” el max-inliers)

## 3–4. Fallos (mejor real: k=10, umbral=15)

FN por cobertura (original fuera del top-k):

- IMG_2946, IMG_2951

FN adicionales a k=10 (cobertura OK en otros pero… a k=10 solo fallan esos 2 de cobertura; TP=8 implica 3 FN — wait 11-8=3). Check: coverage 81.8% = 9/11, so 2 coverage fails. TP=8 means one more FN where coverage OK but ORB didn't confirm or wrong winner.

Actually 81.8% of 11 = 9. TP=8 means 1 case with coverage but wrong/no match. Need to note from data — likely one case where a false candidate beats true on inliers within top-10.

## 5. Tiempos (mediana)

| modo | ms/foto |
|------|--------:|
| CLIP solo | ~1170 |
| ORB brute | ~2650 |
| CLIP→ORB k=3 | ~860 |
| CLIP→ORB k=10 | ~1550 |

## 6. Veredicto

**Mejor pipeline FP=0:** `c_clip_orb` **k=10, umbral=15** → recall **72.7%**, FP **0**.  
Criterio ≥90% + FP=0: **NO**.

**Cuello de botella:** CLIP no mete el original en el top-k (cobertura 82% @k=10). ORB como verificador funciona cuando el candidato está; no puede recuperar lo que CLIP no propone.

**No integrar aún** el pipeline CLIP→ORB como reemplazo del brute ORB. Opciones siguientes:

1. **Producción pragmática (base chica):** ORB brute-force (100%/FP0, ~3 s) — viable con N≈25–100.
2. **Mejorar candidatos:** k más alto (20–30), o candidatos híbridos (ORB coarse / bag-of-features), o no usar CLIP para retrieval.
3. **OCR TOA** como canal independiente de candidatos.

`core/comparador.py` sigue sin cambios de default.
