"""Módulo 3 · Descriptores de forma, color y textura de los núcleos (un valor por imagen)."""
import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import measure, segmentation
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from .preprocesamiento import preprocesar
from .segmentacion import segmentar_componentes

FORMA = ['area', 'perimetro', 'circularidad', 'excentricidad', 'solidez', 'n_nucleos', 'frac_nuclear']
COLOR = ['H_media', 'H_desvio', 'S_media', 'S_desvio', 'a_media', 'a_desvio', 'b_media', 'b_desvio', 'S_rel']
NIVELES = 32                                         # 32 niveles: GLCM estable con núcleos de pocos cientos de px
DISTANCIAS = [1, 3]
ANGULOS = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]   # se promedian: textura invariante a la rotación
PROPS = {'contrast': 'contraste', 'homogeneity': 'homogeneidad', 'energy': 'energia', 'correlation': 'correlacion'}
TEXTURA = [f'glcm_{v}_d{d}' for d in DISTANCIAS for v in PROPS.values()] + \
          ['lbp_entropia', 'lbp_plano', 'lbp_borde', 'lbp_no_uniforme']
FEATURES = FORMA + COLOR + TEXTURA


def _nucleos_internos(nucleos):
    """Núcleos que no tocan el borde (cortados = forma y textura falsas); si no queda ninguno, todos."""
    internos = segmentation.clear_border(nucleos)
    return internos if internos.max() > 0 else nucleos


def descriptores_forma(nucleos):
    """Mediana por núcleo (robusta a núcleos mal segmentados) + cantidad de núcleos + fracción nuclear."""
    d = dict(n_nucleos=int(nucleos.max()), frac_nuclear=(nucleos > 0).mean())
    filas = [dict(area=p.area, perimetro=p.perimeter,
                  circularidad=4 * np.pi * p.area / p.perimeter ** 2 if p.perimeter > 0 else np.nan,
                  excentricidad=p.eccentricity, solidez=p.solidity)
             for p in measure.regionprops(_nucleos_internos(nucleos))]
    if not filas:
        return {**{k: np.nan for k in FORMA}, **d}
    return {**pd.DataFrame(filas).median().to_dict(), **d}


def media_desvio_circular(h):
    """Media y desvío circulares del tono de OpenCV (H en [0, 180)): 179 y 1 son vecinos, no extremos."""
    ang = h.astype(float) * 2 * np.pi / 180
    c, s = np.cos(ang).mean(), np.sin(ang).mean()
    R = np.hypot(c, s)
    return (np.arctan2(s, c) % (2 * np.pi)) * 180 / (2 * np.pi), np.sqrt(-2 * np.log(max(R, 1e-12))) * 180 / (2 * np.pi)


def descriptores_color(rgb, nucleos, tenido):
    """Color del núcleo en HSV y Lab; S_rel = saturación del núcleo relativa al resto de la célula."""
    nuc = nucleos > 0
    if not nuc.any():
        return {k: np.nan for k in COLOR}
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(float) - [0, 128, 128]
    h_m, h_d = media_desvio_circular(hsv[..., 0][nuc])
    s, a, b = hsv[..., 1][nuc].astype(float), lab[..., 1][nuc], lab[..., 2][nuc]
    resto = tenido & ~nuc
    s_resto = hsv[..., 1][resto].mean() if resto.any() else np.nan
    return dict(H_media=h_m, H_desvio=h_d, S_media=s.mean(), S_desvio=s.std(),
                a_media=a.mean(), a_desvio=a.std(), b_media=b.mean(), b_desvio=b.std(),
                S_rel=s.mean() / s_resto if s_resto and s_resto > 0 else np.nan)


def gris_normalizado(rgb, nuc):
    """Gris reescalado con los percentiles 1–99 del núcleo de ESTA imagen: la textura no depende del brillo."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(float)
    lo, hi = np.percentile(g[nuc], [1, 99])
    return np.clip((g - lo) / max(hi - lo, 1), 0, 1)


def glcm_nucleo(q, region):
    """GLCM de un núcleo: niveles 1..NIVELES adentro y 0 afuera (los pares con 0 se descartan)."""
    r0, c0, r1, c1 = region.bbox
    parche = np.where(region.image, q[r0:r1, c0:c1], 0).astype(np.uint8)
    P = graycomatrix(parche, DISTANCIAS, ANGULOS, levels=NIVELES + 1, symmetric=True)[1:, 1:].astype(float)
    if (P.sum(axis=(0, 1)) == 0).any():
        return None
    fila = {}
    with np.errstate(all='ignore'):
        for prop, nombre in PROPS.items():
            valores = graycoprops(P, prop)                  # [n_distancias × n_ángulos]
            for k, d in enumerate(DISTANCIAS):
                fila[f'glcm_{nombre}_d{d}'] = np.nanmean(valores[k])
    return fila


def descriptores_textura(rgb, nucleos):
    """GLCM por núcleo (mediana) + histograma LBP uniforme del interior de los núcleos."""
    nuc = nucleos > 0
    if not nuc.any():
        return {k: np.nan for k in TEXTURA}
    gn = gris_normalizado(rgb, nuc)
    q = (gn * (NIVELES - 1)).round().astype(np.uint8) + 1
    filas = [f for f in (glcm_nucleo(q, reg) for reg in measure.regionprops(_nucleos_internos(nucleos))) if f]
    d = pd.DataFrame(filas).median().to_dict() if filas else {k: np.nan for k in TEXTURA if k.startswith('glcm')}
    lbp = local_binary_pattern((gn * 255).astype(np.uint8), P=8, R=1, method='uniform')
    interior = ndi.binary_erosion(nuc)                  # sin el borde: el contorno no es textura
    codigos = (lbp[interior] if interior.any() else lbp[nuc]).astype(int)
    h = np.bincount(codigos, minlength=10) / len(codigos)
    hp = h[h > 0]
    d.update(lbp_entropia=-(hp * np.log2(hp)).sum(), lbp_plano=h[8], lbp_borde=h[3:6].sum(), lbp_no_uniforme=h[9])
    return d


def analizar(rgb_crudo, metodo_pre='cierre'):
    """Imagen RGB tal como se leyó -> (imagen corregida, núcleos etiquetados, dict con los 28 descriptores)."""
    rgb = preprocesar(rgb_crudo, metodo_pre)
    nucleos, tenido = segmentar_componentes(rgb)
    d = {**descriptores_forma(nucleos), **descriptores_color(rgb, nucleos, tenido), **descriptores_textura(rgb, nucleos)}
    return rgb, nucleos, d


def pipeline(rgb_crudo, metodo_pre='cierre'):
    """Versión corta de analizar(): (máscara de núcleos, descriptores). La usa el análisis de compresión."""
    _, nucleos, d = analizar(rgb_crudo, metodo_pre)
    return nucleos > 0, d
