"""Revisión de la validación (correcciones del TPI): pseudo-pacientes, evaluación agrupada e IC por bootstrap.

El dataset no trae el identificador de paciente. Las imágenes de un mismo paciente comparten frotis y
tinción, así que se las aproxima con bloques de numeración correlativa que tienen una firma de tinción
parecida. Evaluar por bloques (y no por imagen) evita que el mismo paciente quede en ajuste y en prueba.
"""
import cv2
import numpy as np
import pandas as pd

from .segmentacion import kmeans_clusters

FIRMA = ['L_fondo', 'a_fondo', 'b_fondo', 'L_nucleo', 'a_nucleo', 'b_nucleo']


def firma_tincion(rgb):
    """Color medio (L*, a*, b*) del fondo y del núcleo: resume el lote de tinción/adquisición de la imagen."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(float) - [0, 128, 128]
    cl = kmeans_clusters(rgb)
    fondo, nucleo = lab[cl == 0], lab[cl == 2]
    return dict(zip(FIRMA, [*np.median(fondo, 0), *np.median(nucleo, 0)]))


def distancias_vecinas(tabla, cols=FIRMA, n_azar=2000, semilla=0):
    """Distancia (z-scores) entre imágenes de número consecutivo vs. pares al azar del mismo subtipo."""
    z = (tabla[cols] - tabla[cols].mean()) / tabla[cols].std()
    rng = np.random.default_rng(semilla)
    filas = []
    for st, g in tabla.assign(**{c: z[c] for c in cols}).sort_values('numero').groupby('subtipo'):
        v = g[cols].to_numpy()
        filas += [dict(subtipo=st, tipo='consecutivas', d=d) for d in np.linalg.norm(np.diff(v, axis=0), axis=1)]
        i, j = rng.integers(0, len(v), (2, n_azar))
        filas += [dict(subtipo=st, tipo='al azar', d=d) for d in np.linalg.norm(v[i] - v[j], axis=1)[i != j]]
    return pd.DataFrame(filas)


def grupos_por_cambio(tabla, cols=FIRMA, cuantil=0.90):
    """Pseudo-pacientes: se corta un bloque nuevo cuando la firma cambia más que el cuantil dado.

    Misma idea que la segmentación adaptativa del EEG: se recorre la numeración y un salto grande de la
    firma (Δ > η) marca el comienzo de otro "segmento" (otro frotis / otro paciente).
    """
    z = (tabla[cols] - tabla[cols].mean()) / tabla[cols].std()
    grupo = pd.Series('', index=tabla.index)
    for st, g in tabla.sort_values('numero').groupby('subtipo'):
        d = np.r_[0, np.linalg.norm(np.diff(z.loc[g.index].to_numpy(), axis=0), axis=1)]
        grupo[g.index] = [f'{st}-{k}' for k in np.cumsum(d > np.quantile(d[1:], cuantil))]
    return grupo


def grupos_por_bloques(tabla, tam):
    """Alternativa sin firma: bloques fijos de 'tam' números correlativos por subtipo (análisis de sensibilidad)."""
    return tabla.subtipo + '-' + ((tabla.numero - 1) // tam).astype(str)


def bootstrap_ic(y, pred, grupos, metrica, B=2000, nivel=0.95, semilla=0):
    """IC por bootstrap de grupos: se remuestrean pseudo-pacientes enteros, no imágenes sueltas.

    Remuestrear imágenes daría un IC demasiado angosto, porque las imágenes de un mismo paciente
    no son observaciones independientes.
    """
    y, pred, grupos = map(np.asarray, (y, pred, grupos))
    ids = np.unique(grupos)
    idx = {g: np.flatnonzero(grupos == g) for g in ids}
    rng = np.random.default_rng(semilla)
    vals = [metrica(y[s], pred[s]) for s in
            (np.concatenate([idx[g] for g in rng.choice(ids, len(ids))]) for _ in range(B))]
    return np.nanquantile(vals, [(1 - nivel) / 2, (1 + nivel) / 2])


def sensibilidad(y, pred):
    return np.mean(pred[y == 1]) if (y == 1).any() else np.nan


def especificidad(y, pred):
    return 1 - np.mean(pred[y == 0]) if (y == 0).any() else np.nan


def pseudo_pacientes(tabla, n=89, cols=FIRMA):
    """Elige el cuantil η de grupos_por_cambio que deja n bloques (89 = pacientes reales del dataset)."""
    cuantiles = np.linspace(0.80, 0.995, 200)
    n_bloques = np.array([grupos_por_cambio(tabla, cols, q).nunique() for q in cuantiles])
    q = cuantiles[np.argmin(np.abs(n_bloques - n))]
    return grupos_por_cambio(tabla, cols, q), q
