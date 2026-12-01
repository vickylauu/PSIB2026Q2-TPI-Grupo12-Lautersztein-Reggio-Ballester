"""Carga del dataset: índice de imágenes originales con su segmentación de referencia."""
import glob
import os
import re

import cv2
import numpy as np
import pandas as pd


def leer(ruta):
    """Lee una imagen como RGB (OpenCV la lee en BGR)."""
    return cv2.cvtColor(cv2.imread(ruta), cv2.COLOR_BGR2RGB)


def cargar_indice(ruta=None, solo_con_referencia=True):
    """Tabla con una fila por imagen original: ruta, subtipo, clase, archivo, número y ruta de la referencia.

    ruta=None: usa la variable de entorno TPI_DATASET si existe (copia local) o descarga con kagglehub (Colab).
    """
    ruta = ruta or os.environ.get('TPI_DATASET')
    if ruta is None:
        import kagglehub
        ruta = kagglehub.dataset_download('mehradaria/leukemia')
    df = pd.DataFrame({'ruta': sorted(glob.glob(f'{ruta}/**/*.jp*g', recursive=True))})
    df['tipo'] = np.where(df.ruta.str.contains('segment', case=False), 'segmentada', 'original')
    df['subtipo'] = df.ruta.map(lambda p: os.path.basename(os.path.dirname(p)))
    df['clase'] = np.where(df.subtipo.str.contains('benign', case=False), 'no patológica', 'patológica')
    df['archivo'] = df.ruta.map(os.path.basename)
    # Número correlativo del archivo (WBC-Malignant-Pre-380.jpg -> 380): se usa para agrupar por bloques.
    df['numero'] = df.archivo.map(lambda a: int(re.findall(r'(\d+)\.', a)[-1]))
    org = df[df.tipo == 'original'].drop(columns='tipo').reset_index(drop=True)
    seg = df[df.tipo == 'segmentada'].set_index(['subtipo', 'archivo']).ruta
    org['ruta_seg'] = org.set_index(['subtipo', 'archivo']).index.map(seg.get)
    return org[org.ruta_seg.notna()].reset_index(drop=True) if solo_con_referencia else org
