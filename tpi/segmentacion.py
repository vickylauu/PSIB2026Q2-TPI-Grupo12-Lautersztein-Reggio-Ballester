"""Módulo 2 · Segmentación de núcleos (y célula completa) sin depender de la referencia del dataset."""
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import measure

from .datos import leer

AREA_MIN_NUC = 100        # px²: componentes más chicas son restos o ruido (histograma de áreas, Módulo 3)
SEMILLA_KMEANS = 42       # la inicialización de k-means es aleatoria: semilla fija = resultados reproducibles


def limpiar(mask, area_min=25):
    """Apertura morfológica 3×3 + descarte de componentes conexas más chicas que area_min."""
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, etq, stats, _ = cv2.connectedComponentsWithStats(m)
    return np.isin(etq, [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= area_min])


def sin_marca(mask):
    """Descarta la esquina inferior derecha, donde está la marca de agua / barra de escala."""
    m = mask.copy()
    h, w = m.shape
    m[int(h * 0.88):, int(w * 0.75):] = False
    return m


def mascara_celula(ruta_seg):
    """Célula completa según la segmentación de referencia del dataset (sólo para diagnóstico/validación)."""
    return cv2.cvtColor(leer(ruta_seg), cv2.COLOR_RGB2GRAY) > 10


def dice(a, b):
    """Coeficiente de Dice entre dos máscaras binarias."""
    return 2 * (a & b).sum() / (a.sum() + b.sum() + 1e-9)


def _kmeans_ab(ab, k):
    cv2.setRNGSeed(SEMILLA_KMEANS)
    _, etq, centros = cv2.kmeans(ab, k, None, (cv2.TERM_CRITERIA_EPS, 20, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    return etq.ravel(), centros


def segmentar_hsv(rgb, roi):
    """Núcleo = alta saturación dentro de la ROI (Otsu calculado sólo con esos píxeles)."""
    s = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1]
    umbral, _ = cv2.threshold(s[roi], 0, 255, cv2.THRESH_OTSU)
    return limpiar((s > umbral) & roi)


def segmentar_kmeans(rgb, roi, k=2):
    """k-means en (a*, b*) restringido a la ROI; el cluster de mayor croma es el núcleo."""
    etq, centros = _kmeans_ab(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)[..., 1:][roi] - 128, k)
    mask = np.zeros(roi.shape, bool)
    mask[roi] = etq == np.argmax(np.linalg.norm(centros, axis=1))
    return limpiar(mask)


def segmentar_hsv_global(rgb):
    """Otsu sobre S con toda la imagen (sin ROI de referencia)."""
    s = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1]
    umbral, _ = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return sin_marca(ndi.binary_fill_holes(limpiar(s > umbral, AREA_MIN_NUC)))


def kmeans_clusters(rgb, k=3):
    """k-means en (a*, b*) sobre todos los píxeles, etiquetas ordenadas por croma: 0 = fondo … k-1 = núcleo.

    Se usa (a*, b*) y no la intensidad porque el tono de la tinción separa núcleo/citoplasma/fondo
    aunque cambie el brillo (Pro-B es mucho más pálido y ahí fallaba la referencia del dataset).
    """
    ab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)[..., 1:].reshape(-1, 2) - 128
    etq, centros = _kmeans_ab(ab, k)
    orden = np.argsort(np.argsort(np.linalg.norm(centros, axis=1)))       # rango de croma de cada cluster
    return orden[etq].reshape(rgb.shape[:2])


def segmentar_kmeans_global(rgb, k=3):
    """Máscara de núcleos con k-means global (cluster de mayor croma)."""
    return sin_marca(ndi.binary_fill_holes(limpiar(kmeans_clusters(rgb, k) == k - 1, AREA_MIN_NUC)))


def segmentar_componentes(rgb):
    """Núcleos etiquetados (1..N) y máscara de píxeles teñidos (todo lo que no es fondo)."""
    cl = kmeans_clusters(rgb)
    nuc = sin_marca(ndi.binary_fill_holes(limpiar(cl == 2, AREA_MIN_NUC)))
    # Teñido = no es fondo por color O es más oscuro que el fondo (Otsu sobre L*): el citoplasma es
    # celeste muy pálido y por croma sólo puede confundirse con el fondo, pero es más oscuro.
    L = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0]
    umbral_L, _ = cv2.threshold(L, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return measure.label(nuc), sin_marca(limpiar((cl >= 1) | (L < umbral_L))) | nuc


def crecer_celulas(nucleos, tenido, F):
    """Célula de cada núcleo: píxeles teñidos más cercanos a él, dentro de un anillo de ancho (F-1)·r_eq."""
    if nucleos.max() == 0:
        return np.zeros_like(nucleos)
    dist, (iy, ix) = ndi.distance_transform_edt(nucleos == 0, return_indices=True)
    cercano = nucleos[iy, ix]
    r_eq = np.sqrt(np.bincount(nucleos.ravel()) / np.pi)
    celulas = np.where(tenido & (dist <= (F - 1) * r_eq[cercano]), cercano, 0)
    celulas[nucleos > 0] = nucleos[nucleos > 0]
    salida = np.zeros_like(celulas)
    for i in range(1, nucleos.max() + 1):                 # sólo la parte conectada al núcleo, sin huecos
        comp = measure.label(celulas == i)
        ids = np.unique(comp[nucleos == i])
        salida[ndi.binary_fill_holes(np.isin(comp, ids[ids > 0]))] = i
    return salida
