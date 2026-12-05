"""Módulo 1 · Corrección de iluminación sobre el canal V (H y S no se tocan para no alterar la tinción)."""
import cv2
import numpy as np

TAM_EE = 1 / 3                    # elemento estructurante = 1/3 del lado: más grande que cualquier célula
METODOS = ['ninguno', 'gauss', 'cierre', 'clahe']


def estimar_campo(v, metodo='cierre', tam_ee=None, sigma_gauss=None, sigma_cierre=None):
    """Campo de iluminación del canal V.

    cierre: el cierre morfológico "borra" las células (oscuras) y deja el fondo; luego se suaviza.
    gauss: suavizado de escala amplia (más simple, pero las células oscurecen el campo).
    """
    v = v.astype(np.float32)
    n = max(v.shape)
    tam_ee = int(n * TAM_EE) | 1 if tam_ee is None else tam_ee
    if metodo == 'gauss':
        return cv2.GaussianBlur(v, (0, 0), sigmaX=n / 4 if sigma_gauss is None else sigma_gauss)
    if metodo == 'cierre':
        ee = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(tam_ee) | 1),) * 2)
        return cv2.GaussianBlur(cv2.morphologyEx(v, cv2.MORPH_CLOSE, ee), (0, 0),
                                sigmaX=n / 16 if sigma_cierre is None else sigma_cierre)
    raise ValueError(f'Método no reconocido: {metodo}')


def preprocesar(rgb, metodo='cierre', clip_limit=2.0, tile_grid=(8, 8), **kw_campo):
    """Corrige la iluminación en V con el método elegido (por defecto 'cierre', elegido en el Módulo 1)."""
    if metodo not in METODOS:
        raise ValueError(f'Método no reconocido: {metodo}')
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    if metodo == 'clahe':
        v = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid).apply(v)
    elif metodo != 'ninguno':
        campo = np.maximum(estimar_campo(v, metodo, **kw_campo), 1.0)
        v = np.clip(v.astype(np.float32) / campo * campo.mean(), 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge([h, s, v]), cv2.COLOR_HSV2RGB)


def estadisticas_lab(rgb):
    """Media y desvío por canal en L*a*b* (lo que usa la normalización de Reinhard)."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32).reshape(-1, 3)
    return lab.mean(0), lab.std(0)


def normalizar_tincion(rgb, media_ref, desvio_ref):
    """Normalización de Reinhard: lleva media y desvío de cada canal Lab a los de una referencia.

    Se trabaja en Lab porque separa luminosidad (L*) de color (a*, b*): igualar sus estadísticas
    corrige un frotis más pálido o más teñido sin crear colores que no existen.
    """
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    m, s = estadisticas_lab(rgb)
    lab = (lab - m) / np.maximum(s, 1e-6) * desvio_ref + media_ref
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def centro_borde(campo):
    """Cociente entre el brillo medio del centro y el de un marco de 1/8 del lado."""
    b = max(campo.shape) // 8
    marco = np.ones(campo.shape, bool)
    marco[b:-b, b:-b] = False
    h, w = campo.shape
    return campo[h // 2 - b:h // 2 + b, w // 2 - b:w // 2 + b].mean() / campo[marco].mean()


def regiones(rgb, p_fondo=30, p_nucleo=95):
    """Fondo y núcleo aproximados por percentiles de S (criterio exploratorio para comparar métodos)."""
    s = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1].astype(np.float32)
    fondo, nucleo = s <= np.percentile(s, p_fondo), s >= np.percentile(s, p_nucleo)
    if not fondo.any() or not nucleo.any():
        raise ValueError('Región de evaluación vacía')
    return fondo, nucleo


def metricas(rgb, fondo, nucleo):
    """Uniformidad del fondo, contraste fondo/núcleo y detalle nuclear, con máscaras fijas."""
    v = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 2].astype(np.float64)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    gf, gn, eps = g[fondo].mean(), g[nucleo].mean(), 1e-8
    return dict(cv_fondo=v[fondo].std() / max(v[fondo].mean(), eps),
                contraste=(gf - gn) / max(gf + gn, eps),
                detalle_nuclear=g[nucleo].std() / max(gn, eps))
