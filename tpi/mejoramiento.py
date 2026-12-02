"""Mejoramiento · descriptores wavelet de la cromatina y modelos de ML con validación anidada agrupada."""
import cv2
import numpy as np
import pywt
from scipy import ndimage as ndi
from sklearn.model_selection import GridSearchCV, cross_val_predict

from .clasificacion import umbral_roc
from .descriptores import gris_normalizado

WAVELET, NIVELES = 'db2', 3
WAVELET_FEATURES = [f'wav_E{n}' for n in range(1, NIVELES + 1)]


def descriptores_wavelet(rgb, nucleos, wavelet=WAVELET, niveles=NIVELES):
    """Energía de los detalles de la DWT 2D dentro del núcleo, una por escala.

    Nivel 1 ≈ detalles de 2–4 px (grano fino de la cromatina), nivel 3 ≈ 8–16 px (grumos grandes).
    Se suman las tres orientaciones (H, V, D) porque un núcleo no tiene una orientación preferida:
    así el descriptor es aproximadamente invariante a la rotación de la célula.
    """
    interior = ndi.binary_erosion(nucleos > 0, iterations=2)     # el contorno no es textura
    if not interior.any():
        return dict.fromkeys(WAVELET_FEATURES, np.nan)
    gn = gris_normalizado(rgb, nucleos > 0)                       # mismo gris que GLCM/LBP: no depende del brillo
    coefs = pywt.wavedec2(gn, wavelet, level=niveles)            # [A_n, (H_n, V_n, D_n), ..., (H_1, V_1, D_1)]
    fila = {}
    for n, detalles in zip(range(niveles, 0, -1), coefs[1:]):
        m = cv2.resize(interior.astype(np.uint8), detalles[0].shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        fila[f'wav_E{n}'] = float(sum((c[m] ** 2).mean() for c in detalles)) if m.any() else np.nan
    return fila


def cv_anidada(modelo, grilla, X, y, grupos, cv_ext, cv_int, modo='youden'):
    """Puntaje y predicción fuera de partición con validación cruzada anidada y agrupada.

    Bucle externo: estima el desempeño (cada partición de prueba se usa una sola vez).
    Bucle interno (sólo con la parte de ajuste): elige los hiperparámetros por AUC y el umbral de decisión
    con las probabilidades fuera de partición internas. Así ni la grilla ni el umbral ven la prueba.
    """
    X, y = np.asarray(X), np.asarray(y)
    grupos = np.asarray(grupos) if grupos is not None else None          # None: partición por imagen
    # Puntaje continuo: probabilidad si el modelo la da; si no (SVM), la distancia con signo a la frontera.
    # El AUC y el umbral de Youden sólo necesitan ordenar las imágenes, no una probabilidad calibrada.
    metodo = 'predict_proba' if hasattr(modelo, 'predict_proba') else 'decision_function'
    puntaje = lambda m, X: getattr(m, metodo)(X)[:, 1] if metodo == 'predict_proba' else m.decision_function(X)
    prob, pred, elegidos = np.zeros(len(y)), np.zeros(len(y), int), []
    for ent, pru in cv_ext.split(X, y, grupos):
        busq = GridSearchCV(modelo, grilla, cv=cv_int, scoring='roc_auc', n_jobs=-1)
        g = grupos[ent] if grupos is not None else None
        busq.fit(X[ent], y[ent], groups=g)
        p_int = cross_val_predict(busq.best_estimator_, X[ent], y[ent], groups=g, cv=cv_int, method=metodo)
        p_int = p_int[:, 1] if p_int.ndim == 2 else p_int
        prob[pru] = puntaje(busq.best_estimator_, X[pru])
        pred[pru] = prob[pru] >= umbral_roc(y[ent], p_int, modo)
        elegidos.append(busq.best_params_)
    return prob, pred, elegidos
