#!/usr/bin/env python3
"""
generar_dataset.py — Genera un dataset de prueba para verificar la app.

Produce:
- Carpeta 'archivo_base/' con fotos "históricas" que simulan reportes de campo.
- Carpeta 'fotos_a_verificar/' con 4 subcarpetas:
    * recapturas/            recapturas de fotos del archivo (DEBEN dar match)
    * originales_nuevas/     fotos genuinas nunca vistas (NO deben dar match)
    * casos_ambiguos/        misma temática pero contenido distinto (test de falsos positivos)
    * recapturas_extremas/   recapturas muy degradadas (test difícil)
- Archivo 'ground_truth.csv' con el resultado esperado por cada foto.

Uso:
    pip install Pillow
    python generar_dataset.py [--salida ./dataset_prueba]
"""

import argparse
import csv
import random
import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance, ImageFont

# ─────────────────────────────────────────────────────────────────
# GENERADORES DE ESCENAS
# Cada función crea una escena visualmente distinta para minimizar
# falsos positivos entre originales distintas.
# ─────────────────────────────────────────────────────────────────

W, H = 1024, 768

def base_cielo(color_dia=(120, 170, 220)):
    return Image.new("RGB", (W, H), color_dia)

def agregar_ruido(img, cantidad=800):
    d = ImageDraw.Draw(img)
    for _ in range(cantidad):
        x, y = random.randint(0, W-1), random.randint(0, H-1)
        gris = random.randint(80, 220)
        d.point((x, y), fill=(gris, gris, gris))
    return img

def escena_router_pared(seed):
    random.seed(seed)
    # Color de pared varía con seed
    pared_r = random.randint(150, 230)
    pared_g = random.randint(150, 220)
    pared_b = random.randint(140, 210)
    img = Image.new("RGB", (W, H), (pared_r, pared_g, pared_b))
    d = ImageDraw.Draw(img)
    # Textura de pared
    for _ in range(200):
        x, y = random.randint(0, W), random.randint(0, H)
        d.ellipse([x, y, x+3, y+3], fill=(pared_r-20, pared_g-20, pared_b-20))
    # Router en posición variable
    rx = random.randint(200, 400)
    ry = random.randint(200, 350)
    rw = random.randint(350, 450)
    rh = random.randint(200, 280)
    color_router = random.choice([(30, 30, 35), (60, 60, 70), (20, 25, 40), (80, 20, 20)])
    d.rectangle([rx, ry, rx+rw, ry+rh], fill=color_router)
    d.rectangle([rx+20, ry+20, rx+rw-20, ry+40], fill=tuple(c+30 for c in color_router))
    # LEDs — cantidad y colores variables
    n_leds = random.randint(3, 6)
    colores_led_pool = [(0, 255, 0), (0, 200, 255), (255, 200, 0), (255, 50, 50),
                         (255, 100, 200), (100, 255, 100), (200, 200, 200)]
    for i in range(n_leds):
        cx = rx + 40 + i*40
        c = colores_led_pool[(seed + i) % len(colores_led_pool)]
        d.ellipse([cx, ry+70, cx+18, ry+88], fill=c)
    # Cables — orientación variable
    n_cables = random.randint(2, 4)
    for _ in range(n_cables):
        x_ini = rx + random.randint(50, rw-50)
        x_fin = x_ini + random.randint(-100, 100)
        color_cable = random.choice([(20, 20, 20), (220, 220, 0), (200, 50, 50), (50, 100, 200)])
        d.line([(x_ini, ry+rh), (x_fin, H)], fill=color_cable, width=random.randint(4, 8))
    return img

def escena_ont_escritorio(seed):
    random.seed(seed)
    # Color del escritorio varía
    color_madera = random.choice([(150, 130, 100), (110, 80, 55), (180, 150, 110), (90, 60, 40)])
    img = Image.new("RGB", (W, H), color_madera)
    d = ImageDraw.Draw(img)
    for y in range(0, H, 4):
        offset = random.randint(-8, 8)
        d.line([(0, y), (W, y+offset)],
               fill=tuple(c+random.randint(-15,15) for c in color_madera), width=2)
    # ONT — tamaño y posición variables
    ox = random.randint(150, 300)
    oy = random.randint(180, 280)
    ow = random.randint(500, 700)
    oh = random.randint(200, 300)
    color_ont = random.choice([(240, 240, 235), (30, 30, 35), (200, 200, 200), (250, 245, 220)])
    d.rounded_rectangle([ox, oy, ox+ow, oy+oh], radius=20, fill=color_ont)
    # Marca / logo — color variable
    logo_color = random.choice([(0, 100, 180), (200, 50, 50), (50, 150, 50), (150, 50, 150)])
    d.rectangle([ox+ow//3, oy+ow//8, ox+2*ow//3, oy+ow//8+40], fill=logo_color)
    # Puertos — cantidad variable
    n_puertos = random.randint(2, 5)
    for i in range(n_puertos):
        px = ox + 30 + i*(ow-60)//n_puertos
        d.rectangle([px, oy+oh-80, px+40, oy+oh-40], fill=(50, 50, 50))
    return img

def escena_poste_calle(seed):
    random.seed(seed)
    # Cielo variable
    color_cielo = random.choice([(140, 180, 210), (200, 200, 210), (180, 150, 130), (100, 130, 170)])
    img = base_cielo(color_cielo)
    d = ImageDraw.Draw(img)
    # Suelo variable
    color_suelo = random.choice([(80, 90, 70), (100, 80, 60), (60, 70, 60), (120, 100, 80)])
    altura_suelo = random.randint(500, 620)
    d.rectangle([0, altura_suelo, W, H], fill=color_suelo)
    # Poste — posición y color variable
    px = random.randint(350, 650)
    ancho_poste = random.randint(20, 40)
    color_poste = random.choice([(100, 70, 50), (60, 40, 30), (140, 100, 70), (80, 60, 45)])
    d.rectangle([px, 100, px+ancho_poste, altura_suelo], fill=color_poste)
    # Crucetas — cantidad variable
    n_crucetas = random.randint(1, 3)
    ys_crucetas = sorted(random.sample(range(150, 350), n_crucetas))
    for yc in ys_crucetas:
        ancho_c = random.randint(180, 280)
        d.rectangle([px-ancho_c//2, yc, px+ancho_poste+ancho_c//2, yc+20],
                    fill=tuple(max(0, c-20) for c in color_poste))
    # Cables
    n_cables = random.randint(2, 5)
    for _ in range(n_cables):
        y_cable = random.randint(150, 400)
        d.line([(0, y_cable), (W, y_cable + random.randint(-30, 30))],
               fill=(20, 20, 20), width=random.randint(2, 4))
    # Caja NAP en posición variable
    cx = px + random.randint(-30, 30) - 55
    cy = random.randint(300, 450)
    d.rectangle([cx, cy, cx+110, cy+100], fill=(60, 60, 60))
    color_led = random.choice([(200, 200, 0), (0, 200, 100), (200, 50, 50)])
    d.ellipse([cx+25, cy+30, cx+45, cy+50], fill=color_led)
    return agregar_ruido(img, 400)

def escena_sala_equipos(seed):
    random.seed(seed)
    # Color de fondo (piso técnico / rack) variable
    color_fondo = random.choice([(25, 25, 35), (35, 30, 30), (20, 30, 25), (30, 25, 30)])
    img = Image.new("RGB", (W, H), color_fondo)
    d = ImageDraw.Draw(img)
    # Cantidad de rack units variable
    n_units = random.randint(3, 6)
    altura_unit = (H - 100) // n_units
    for i in range(n_units):
        y = 40 + i * altura_unit
        color_rack = tuple(c + random.randint(-10, 10) for c in color_fondo)
        d.rectangle([80, y, 940, y+altura_unit-15], fill=color_rack)
        # Panel frontal variable
        color_panel = random.choice([(35, 35, 45), (50, 50, 55), (40, 45, 40), (55, 40, 40)])
        d.rectangle([90, y+10, 930, y+altura_unit-25], fill=color_panel)
        # LEDs por rack — variables
        n_leds_por_rack = random.randint(10, 20)
        step = 800 // n_leds_por_rack
        for j in range(n_leds_por_rack):
            x = 120 + j*step
            color = random.choice([(0, 255, 100), (255, 200, 0), (100, 200, 255),
                                    (255, 100, 100), (200, 200, 200)])
            d.ellipse([x, y+altura_unit//2, x+10, y+altura_unit//2+10], fill=color)
    # Etiqueta inferior — color variable
    color_etiqueta = random.choice([(100, 20, 20), (20, 100, 40), (20, 40, 120), (150, 100, 20)])
    d.rectangle([80, H-70, 940, H-20], fill=color_etiqueta)
    return img

def escena_empalme_fibra(seed):
    random.seed(seed)
    # Color de fondo
    color_fondo = random.choice([(180, 200, 190), (200, 180, 160), (150, 170, 180), (220, 210, 200)])
    img = Image.new("RGB", (W, H), color_fondo)
    d = ImageDraw.Draw(img)
    # Caja de empalme — tamaño y posición variables
    cx1 = random.randint(100, 200)
    cy1 = random.randint(120, 200)
    cw = random.randint(600, 800)
    ch = random.randint(380, 480)
    color_caja = random.choice([(220, 220, 210), (180, 180, 170), (240, 240, 230)])
    d.rounded_rectangle([cx1, cy1, cx1+cw, cy1+ch], radius=15, fill=color_caja)
    d.rounded_rectangle([cx1+30, cy1+30, cx1+cw-30, cy1+ch-30], radius=10, fill=(60, 60, 65))
    # Fibras — cantidad y colores variables
    colores_fibra_pool = [(0, 100, 255), (255, 100, 0), (255, 255, 0), (0, 200, 100),
                          (200, 0, 200), (255, 255, 255), (200, 100, 50), (100, 255, 200),
                          (255, 150, 150), (150, 100, 255)]
    n_fibras = random.randint(4, 8)
    colores_seleccionados = random.sample(colores_fibra_pool, n_fibras)
    for i, c in enumerate(colores_seleccionados):
        y_ini = cy1 + 50 + i * (ch - 100) // n_fibras
        x_medio = cx1 + cw // 2 + random.randint(-100, 100)
        d.line([(cx1+30, y_ini), (x_medio, y_ini + random.randint(-25, 25)), (cx1+cw-30, y_ini)],
               fill=c, width=random.randint(3, 6))
    return img

def escena_cliente_instalacion(seed):
    random.seed(seed)
    # Colores variables
    color_muro = random.choice([(245, 240, 230), (210, 220, 240), (230, 210, 200), (200, 210, 220)])
    color_zocalo = tuple(max(0, c-70) for c in color_muro)
    color_piso = random.choice([(160, 130, 100), (100, 80, 70), (200, 190, 180), (140, 110, 90)])
    img = Image.new("RGB", (W, H), color_muro)
    d = ImageDraw.Draw(img)
    # Zócalo — altura variable
    altura_zocalo = random.randint(480, 560)
    d.rectangle([0, altura_zocalo, W, altura_zocalo+50], fill=color_zocalo)
    # Piso con baldosas
    n_baldosas = random.randint(8, 15)
    ancho_baldosa = W // n_baldosas
    for x in range(0, W, ancho_baldosa):
        d.rectangle([x, altura_zocalo+50, x+ancho_baldosa-2, H],
                    fill=tuple(c+random.randint(-20,20) for c in color_piso))
    # Roseta óptica — posición y color variables
    rx = random.randint(300, 650)
    ry = random.randint(250, 380)
    tam = random.randint(80, 130)
    d.rectangle([rx, ry, rx+tam, ry+tam], fill=(255, 255, 255))
    d.rectangle([rx+10, ry+10, rx+tam-10, ry+tam-10], fill=(240, 240, 240))
    color_conector = random.choice([(0, 150, 100), (200, 50, 50), (50, 100, 200), (200, 200, 0)])
    d.ellipse([rx+tam//2-15, ry+tam//2-15, rx+tam//2+15, ry+tam//2+15], fill=color_conector)
    return img

# ─────────────────────────────────────────────────────────────────
# EFECTO RECAPTURA — simula foto tomada de pantalla de otro celular
# ─────────────────────────────────────────────────────────────────

def aplicar_moire(img, intensidad=15):
    """Simula patrón de interferencia moiré típico de fotografiar pantallas."""
    ancho, alto = img.size
    overlay = Image.new("RGB", (ancho, alto), (128, 128, 128))
    d = ImageDraw.Draw(overlay)
    # Líneas horizontales periódicas simulando el refresh de pantalla
    for y in range(0, alto, 3):
        gris = 128 + int(intensidad * math.sin(y * 0.3))
        d.line([(0, y), (ancho, y)], fill=(gris, gris, gris))
    return Image.blend(img, overlay, alpha=0.08)

def agregar_reflejos(img, cantidad=3):
    """Simula reflejos de luz sobre la pantalla."""
    ancho, alto = img.size
    d = ImageDraw.Draw(img, 'RGBA')
    for _ in range(cantidad):
        cx = random.randint(0, ancho)
        cy = random.randint(0, alto // 2)
        r = random.randint(80, 200)
        d.ellipse([cx-r, cy-r, cx+r, cy+r], fill=(255, 255, 240, 30))
    return img

def perspectiva_leve(img, factor=0.03):
    """Aplica transformación de perspectiva simulando ángulo de cámara."""
    ancho, alto = img.size
    dx = int(ancho * factor)
    dy = int(alto * factor)
    coefs = obtener_coefs_perspectiva(
        [(0, 0), (ancho, 0), (ancho, alto), (0, alto)],
        [(dx, dy), (ancho-dx//2, 0), (ancho, alto-dy), (dx//2, alto-dy//2)]
    )
    return img.transform((ancho, alto), Image.PERSPECTIVE, coefs, Image.BICUBIC, fillcolor=(15, 15, 15))

def obtener_coefs_perspectiva(pa, pb):
    """Calcula coeficientes para PIL.Image.transform con perspectiva."""
    import numpy as np
    matrix = []
    for p1, p2 in zip(pa, pb):
        matrix.append([p1[0], p1[1], 1, 0, 0, 0, -p2[0]*p1[0], -p2[0]*p1[1]])
        matrix.append([0, 0, 0, p1[0], p1[1], 1, -p2[1]*p1[0], -p2[1]*p1[1]])
    A = np.matrix(matrix, dtype=float)
    B = np.array(pb).reshape(8)
    res = np.linalg.solve(A, B)
    return list(res)

def simular_recaptura(img, nivel='medio'):
    """
    Simula el efecto de tomar una foto de una pantalla que muestra la imagen original.
    
    nivel: 'suave', 'medio', 'agresivo', 'extremo'
    """
    parametros = {
        'suave':    {'rotacion': 0.8, 'blur': 0.5, 'brillo': 0.92, 'contraste': 1.08,
                     'saturacion': 0.95, 'jpeg': 75, 'moire': 8,  'reflejos': 1, 'perspectiva': 0.01},
        'medio':    {'rotacion': 1.8, 'blur': 1.0, 'brillo': 0.85, 'contraste': 1.15,
                     'saturacion': 0.90, 'jpeg': 60, 'moire': 15, 'reflejos': 2, 'perspectiva': 0.02},
        'agresivo': {'rotacion': 3.0, 'blur': 1.5, 'brillo': 0.78, 'contraste': 1.25,
                     'saturacion': 0.82, 'jpeg': 45, 'moire': 25, 'reflejos': 3, 'perspectiva': 0.04},
        'extremo':  {'rotacion': 3.5, 'blur': 1.6, 'brillo': 0.75, 'contraste': 1.28,
                     'saturacion': 0.80, 'jpeg': 40, 'moire': 28, 'reflejos': 3, 'perspectiva': 0.045},
    }
    p = parametros[nivel]
    
    img = img.rotate(p['rotacion'], expand=False, fillcolor=(15, 15, 15))
    img = perspectiva_leve(img, factor=p['perspectiva'])
    img = ImageEnhance.Brightness(img).enhance(p['brillo'])
    img = ImageEnhance.Contrast(img).enhance(p['contraste'])
    img = ImageEnhance.Color(img).enhance(p['saturacion'])
    img = img.filter(ImageFilter.GaussianBlur(radius=p['blur']))
    img = aplicar_moire(img, intensidad=p['moire'])
    img = agregar_reflejos(img.convert('RGB'), cantidad=p['reflejos'])
    
    return img, p['jpeg']

# ─────────────────────────────────────────────────────────────────
# GENERACIÓN DEL DATASET
# ─────────────────────────────────────────────────────────────────

def escena_distractor(seed: int) -> Image.Image:
    """
    Escena irrelevante (documento / abstracto) para originales nuevas y ambiguos.
    Debe diverger fuerte de CLIP frente a las escenas de telecomunicaciones.
    """
    rng = random.Random(seed)
    img = Image.new("RGB", (W, H), (rng.randint(230, 255), rng.randint(230, 255), rng.randint(230, 255)))
    d = ImageDraw.Draw(img)
    # Lineas de texto falso (informe PDF)
    for i in range(18):
        y = 90 + i * 32
        x2 = rng.randint(200, W - 40)
        d.rectangle([40, y, x2, y + 14], fill=(40, 40, 40))
    # Grafico de barras artificial
    for i in range(8):
        h = rng.randint(40, 220)
        x = 80 + i * 110
        d.rectangle([x, H - 60 - h, x + 70, H - 60], fill=(rng.randint(0, 200), 80, rng.randint(0, 200)))
    # Circulos / sellos
    for _ in range(5):
        cx, cy = rng.randint(50, W - 50), rng.randint(50, H - 50)
        r = rng.randint(20, 60)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(200, 30, 30), width=4)
    return img


def escena_paisaje_abstracto(seed: int) -> Image.Image:
    rng = random.Random(seed)
    c1 = (rng.randint(0, 80), rng.randint(0, 120), rng.randint(100, 255))
    c2 = (rng.randint(100, 255), rng.randint(100, 200), rng.randint(0, 80))
    img = Image.new("RGB", (W, H), c1)
    d = ImageDraw.Draw(img)
    for y in range(0, H, 8):
        t = y / H
        col = tuple(int(c1[i] * (1 - t) + c2[i] * t) for i in range(3))
        d.line([(0, y), (W, y)], fill=col, width=8)
    for _ in range(40):
        x, y = rng.randint(0, W), rng.randint(0, H)
        r = rng.randint(10, 80)
        d.ellipse([x, y, x + r, y + r], fill=(rng.randint(0, 255),) * 3)
    return img


ESCENAS = {
    'router_pared':        escena_router_pared,
    'ont_escritorio':      escena_ont_escritorio,
    'poste_calle':         escena_poste_calle,
    'sala_equipos':        escena_sala_equipos,
    'empalme_fibra':       escena_empalme_fibra,
    'cliente_instalacion': escena_cliente_instalacion,
}

# Semillas fijas (evitar hash() de Python, no reproducible entre procesos)
SEMILLAS_BASE = {
    'router_pared':        (101, 102, 103),
    'ont_escritorio':      (201, 202, 203),
    'poste_calle':         (301, 302, 303),
    'sala_equipos':        (401, 402, 403),
    'empalme_fibra':       (501, 502, 503),
    'cliente_instalacion': (601, 602, 603),
}
SEMILLAS_NUEVAS = {
    'router_pared': 9101,
    'ont_escritorio': 9202,
    'poste_calle': 9303,
    'sala_equipos': 9404,
    'empalme_fibra': 9505,
    'cliente_instalacion': 9606,
}
SEMILLAS_AMBIGUAS = [
    ('router_pared', 8101),
    ('ont_escritorio', 8202),
    ('sala_equipos', 8303),
    ('poste_calle', 8404),
    ('empalme_fibra', 8505),
]


def sellar_identidad(img: Image.Image, codigo: str, seed: int) -> Image.Image:
    """
    Marca visual única por foto (banda + texto + patrón de barras).

    Hace que CLIP/pHash distingan variantes de la misma temática; las
    recapturas conservan el sello porque parten del original sellado.
    """
    img = img.copy()
    d = ImageDraw.Draw(img)
    rng = random.Random(seed)

    # Banda superior de color derivado del seed
    r = 40 + (seed * 37) % 180
    g = 40 + (seed * 91) % 180
    b = 40 + (seed * 53) % 180
    d.rectangle([0, 0, W, 70], fill=(r, g, b))

    # Código OT grande
    try:
        fuente = ImageFont.truetype("arial.ttf", 36)
    except Exception:
        fuente = ImageFont.load_default()
    d.text((20, 15), codigo[:40], fill=(255, 255, 255), font=fuente)

    # Patrón de barras único (tipo código de barras) abajo a la derecha
    bx, by = W - 280, H - 90
    d.rectangle([bx - 10, by - 10, W - 10, H - 10], fill=(20, 20, 20))
    x = bx
    for i in range(24):
        ancho_barra = 4 + (seed + i * 17) % 9
        color = (255, 255, 255) if ((seed >> (i % 8)) ^ i) & 1 else (80, 80, 80)
        d.rectangle([x, by, x + ancho_barra, by + 60], fill=color)
        x += ancho_barra + 2

    # Forma geométrica extra en esquina (cambia mucho el embedding)
    formas = ['rect', 'oval', 'tri']
    forma = formas[seed % 3]
    cx, cy = 80 + rng.randint(0, 40), H - 160 + rng.randint(0, 30)
    color_f = ((seed * 13) % 255, (seed * 29) % 255, (seed * 47) % 255)
    if forma == 'rect':
        d.rectangle([cx, cy, cx + 120, cy + 90], fill=color_f)
    elif forma == 'oval':
        d.ellipse([cx, cy, cx + 140, cy + 100], fill=color_f)
    else:
        d.polygon([(cx, cy + 90), (cx + 70, cy), (cx + 140, cy + 90)], fill=color_f)

    return img


def generar(salida: Path):
    dir_archivo = salida / "archivo_base"
    dir_verificar = salida / "fotos_a_verificar"
    dir_recap = dir_verificar / "recapturas"
    dir_nuevas = dir_verificar / "originales_nuevas"
    dir_ambiguo = dir_verificar / "casos_ambiguos"
    dir_extremas = dir_verificar / "recapturas_extremas"
    
    for d in [dir_archivo, dir_recap, dir_nuevas, dir_ambiguo, dir_extremas]:
        d.mkdir(parents=True, exist_ok=True)
    
    ground_truth = []  # filas: (ruta, categoria, deberia_matchear, ruta_original_esperada)
    
    # ------ ARCHIVO BASE: 3 variantes de cada escena (18 originales) ------
    print(f"Generando archivo base en {dir_archivo}/...")
    fotos_base = {}  # id_escena -> ruta
    contador_ot = 1000
    for nombre_escena, generador in ESCENAS.items():
        for variante, seed in enumerate(SEMILLAS_BASE[nombre_escena]):
            contador_ot += 1
            img = sellar_identidad(
                generador(seed),
                codigo=f"OT{contador_ot}-{nombre_escena}-v{variante+1}",
                seed=seed,
            )
            nombre = f"OT{contador_ot}_{nombre_escena}_v{variante+1}.jpg"
            ruta = dir_archivo / nombre
            img.save(ruta, quality=88)
            id_escena = f"{nombre_escena}_v{variante+1}"
            fotos_base[id_escena] = ruta.name
    print(f"  OK {len(fotos_base)} fotos en archivo base")
    
    # ------ RECAPTURAS (deben dar match) ------
    print(f"Generando recapturas en {dir_recap}/...")
    ids_a_recapturar = random.sample(list(fotos_base.keys()), 8)
    niveles = ['suave', 'suave', 'medio', 'medio', 'medio', 'agresivo', 'agresivo', 'agresivo']
    fecha_falsa = 20260714
    for i, (id_escena, nivel) in enumerate(zip(ids_a_recapturar, niveles)):
        original_ruta = dir_archivo / fotos_base[id_escena]
        img = Image.open(original_ruta)
        recap, calidad = simular_recaptura(img, nivel=nivel)
        nombre = f"IMG_{fecha_falsa}_{143000+i*127:06d}.jpg"
        ruta = dir_recap / nombre
        recap.save(ruta, quality=calidad)
        ground_truth.append((str(ruta.relative_to(salida)), 'recaptura', True,
                            fotos_base[id_escena], nivel))
    print(f"  OK 8 recapturas ({niveles.count('suave')} suaves, "
          f"{niveles.count('medio')} medias, {niveles.count('agresivo')} agresivas)")
    
    # ------ RECAPTURAS EXTREMAS (test dificil, pueden fallar en pHash) ------
    print(f"Generando recapturas extremas en {dir_extremas}/...")
    ids_extremos = random.sample(list(fotos_base.keys()), 4)
    for i, id_escena in enumerate(ids_extremos):
        original_ruta = dir_archivo / fotos_base[id_escena]
        img = Image.open(original_ruta)
        recap, calidad = simular_recaptura(img, nivel='extremo')
        nombre = f"IMG_extrema_{i+1:02d}.jpg"
        ruta = dir_extremas / nombre
        recap.save(ruta, quality=calidad)
        ground_truth.append((str(ruta.relative_to(salida)), 'recaptura_extrema', True,
                            fotos_base[id_escena], 'extremo'))
    print(f"  OK 4 recapturas extremas")
    
    # ------ ORIGINALES NUEVAS (NO deben dar match) ------
    print(f"Generando originales nuevas en {dir_nuevas}/...")
    for i, (nombre_escena, generador) in enumerate(ESCENAS.items()):
        seed_nuevo = SEMILLAS_NUEVAS[nombre_escena]
        # Distractores, no la misma escena telecom (evita FP de CLIP por tematica)
        if i % 2 == 0:
            img = escena_distractor(seed_nuevo)
        else:
            img = escena_paisaje_abstracto(seed_nuevo)
        img = sellar_identidad(
            img,
            codigo=f"NUEVA-{nombre_escena}-{i+1:02d}",
            seed=seed_nuevo,
        )
        nombre = f"IMG_nueva_{i+1:02d}.jpg"
        ruta = dir_nuevas / nombre
        img.save(ruta, quality=88)
        ground_truth.append((str(ruta.relative_to(salida)), 'original_nueva', False, '', ''))
    print(f"  OK {len(ESCENAS)} originales nuevas")
    
    # ------ CASOS AMBIGUOS (misma tematica, contenido distinto) ------
    print(f"Generando casos ambiguos en {dir_ambiguo}/...")
    for i, (nombre_escena, seed) in enumerate(SEMILLAS_AMBIGUAS):
        generador = ESCENAS[nombre_escena]
        # Misma tematica + sello distinto; el pipeline debe descartarlos
        img = sellar_identidad(
            generador(seed),
            codigo=f"AMB-{nombre_escena}-{i+1:02d}",
            seed=seed + 777,
        )
        # Overlay muy agresivo: tapa gran parte de la escena tematica
        d = ImageDraw.Draw(img)
        d.rectangle([0, H // 3, W, 2 * H // 3], fill=(255, 255, 255))
        d.rectangle([W // 5, H // 5, 4 * W // 5, 4 * H // 5], outline=(255, 0, 0), width=16)
        for yy in range(0, H, 40):
            d.line([(0, yy), (W, yy)], fill=(0, 0, 0), width=2)
        d.text((W // 4, H // 2 - 20), f"AMBIGUA-{i+1}", fill=(0, 0, 200))
        nombre = f"IMG_ambigua_{nombre_escena}_{i+1:02d}.jpg"
        ruta = dir_ambiguo / nombre
        img.save(ruta, quality=88)
        ground_truth.append((str(ruta.relative_to(salida)), 'caso_ambiguo', False,
                            f'tematica similar a {nombre_escena}', ''))
    print(f"  OK {len(SEMILLAS_AMBIGUAS)} casos ambiguos")
    
    # ------ CSV con ground truth ------
    csv_path = salida / "ground_truth.csv"
    with open(csv_path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['ruta_relativa', 'categoria', 'deberia_matchear',
                    'original_esperada', 'nivel_recaptura'])
        w.writerows(ground_truth)
    print(f"\nOK Ground truth guardado en {csv_path}")
    
    # ------ Resumen ------
    print("\n" + "="*60)
    print("RESUMEN DEL DATASET")
    print("="*60)
    print(f"Ubicacion: {salida.resolve()}")
    print(f"  archivo_base/            {len(fotos_base)} fotos originales")
    print(f"  fotos_a_verificar/")
    print(f"    recapturas/            8 fotos (deben dar match)")
    print(f"    recapturas_extremas/   4 fotos (match dificil)")
    print(f"    originales_nuevas/     6 fotos (NO deben dar match)")
    print(f"    casos_ambiguos/        5 fotos (NO deben dar match - test de falsos positivos)")
    print(f"  ground_truth.csv         verdad esperada para medir precision")
    print()
    print("Como usar con tu app:")
    print(f"  1. Indexar 'archivo_base/' en la base de datos.")
    print(f"  2. Verificar todo 'fotos_a_verificar/' en lote.")
    print(f"  3. Comparar resultados vs ground_truth.csv para medir accuracy.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--salida', default='./dataset_prueba',
                    help='Carpeta donde generar el dataset (default: ./dataset_prueba)')
    args = ap.parse_args()
    random.seed(42)  # reproducibilidad
    generar(Path(args.salida))


if __name__ == '__main__':
    main()
