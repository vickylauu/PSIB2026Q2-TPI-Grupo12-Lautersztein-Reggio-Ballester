"""Tabla de trabajo por imagen que comparten los Módulos 6 y 7 (se calcula una vez y queda en un CSV)."""
from pathlib import Path

import numpy as np
import pandas as pd

from .datos import leer
from .descriptores import analizar
from .mejoramiento import descriptores_wavelet
from .preprocesamiento import estadisticas_lab, normalizar_tincion
from .validacion import firma_tincion


def construir_tabla(org, cache='tabla_descriptores.csv'):
    """Por imagen: firma de tinción + 28 descriptores + 3 wavelet, sobre la imagen original y normalizada (sufijo _norm).

    La normalización es la de Reinhard con la media de todo el dataset como referencia (no usa etiquetas).
    """
    if Path(cache).exists():
        return pd.read_csv(cache)
    stats = np.array([np.concatenate(estadisticas_lab(leer(r))) for r in org.ruta])
    ref_m, ref_s = stats[:, :3].mean(0), stats[:, 3:].mean(0)
    filas = []
    for r in org.ruta:
        rgb = leer(r)
        fila = firma_tincion(rgb)
        for sufijo, img in [('', rgb), ('_norm', normalizar_tincion(rgb, ref_m, ref_s))]:
            corregida, nucleos, d = analizar(img)
            fila.update({f'{k}{sufijo}': v for k, v in {**d, **descriptores_wavelet(corregida, nucleos)}.items()})
        filas.append(fila)
    tabla = pd.concat([org[['archivo', 'subtipo', 'clase', 'numero']], pd.DataFrame(filas)], axis=1)
    tabla['y'] = (tabla.clase == 'patológica').astype(int)
    tabla.to_csv(cache, index=False)
    return tabla
