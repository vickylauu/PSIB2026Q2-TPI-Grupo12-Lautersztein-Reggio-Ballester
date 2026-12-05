"""Prepara los archivos del modelo final de la interfaz (SVM del Módulo 7).

Genera, en esta carpeta:
  entrenamiento_svm.csv  los 28 descriptores y la clase de las 3.256 imágenes (la app entrena la SVM con esto al abrir)
  modelo_svm.json        hiperparámetros, umbral de decisión y desempeño del Módulo 7

La SVM usa los hiperparámetros que eligió la validación anidada del Módulo 7 en las 5 particiones
(C = 1, gamma = 'scale'). El umbral sobre la distancia a la frontera se fija con el índice de Youden
sobre predicciones fuera de partición, con las mismas 5 particiones agrupadas por pseudo-paciente:
ninguna imagen se usa para elegir el umbral con un modelo que la vio en el entrenamiento.

Uso (desde la raíz del repo, con el dataset disponible):  python interfaz/entrenar_svm.py
"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from tpi.datos import cargar_indice
from tpi.descriptores import FEATURES
from tpi.tabla import construir_tabla
from tpi.validacion import pseudo_pacientes

AQUI = Path(__file__).resolve().parent
SEMILLA = 42
PARAMS = dict(C=1, gamma='scale')


def svm():
    return make_pipeline(StandardScaler(), SVC(kernel='rbf', class_weight='balanced', **PARAMS))


tabla = construir_tabla(cargar_indice())
tabla['grupo'], _ = pseudo_pacientes(tabla, n=89)
tabla = tabla.dropna(subset=FEATURES).reset_index(drop=True)
X, y, grupos = tabla[FEATURES].to_numpy(), tabla.y.to_numpy(), tabla.grupo.to_numpy()

# Distancias a la frontera fuera de partición (5 particiones agrupadas, como en el Módulo 7)
oof = np.empty(len(y))
for ent, pru in StratifiedGroupKFold(5, shuffle=True, random_state=SEMILLA).split(X, y, grupos):
    oof[pru] = svm().fit(X[ent], y[ent]).decision_function(X[pru])
fpr, tpr, umbrales = roc_curve(y, oof)
validos = np.isfinite(umbrales)
umbral = float(umbrales[validos][np.argmax((tpr - fpr)[validos])])

tabla[['subtipo', 'archivo'] + FEATURES + ['y']].to_csv(AQUI / 'entrenamiento_svm.csv', index=False)
modelo = {
    'modelo': 'SVM (kernel RBF) sobre los 28 descriptores, escalado estándar, clases balanceadas',
    'parametros': PARAMS,
    'umbral_distancia': umbral,
    'n_imagenes': int(len(y)),
    'n_pseudo_pacientes': int(len(np.unique(grupos))),
    'desempeno_modulo7': {
        'validacion': 'CV de 5 particiones agrupadas por pseudo-paciente, anidada; IC 95 % por bootstrap de pacientes',
        'modelos': [
            {'modelo': 'Reglas ROC + votación (TP)', 'AUC': '0,922 [0,886–0,946]',
             'sensibilidad': '0,910 [0,865–0,936]', 'especificidad': '0,774 [0,696–0,815]'},
            {'modelo': 'SVM (RBF) · modelo de esta interfaz', 'AUC': '0,997 [0,995–0,999]',
             'sensibilidad': '0,975 [0,951–0,989]', 'especificidad': '0,974 [0,960–0,988]'},
            {'modelo': 'ResNet18 + PCA + reg. logística', 'AUC': '0,983 [0,972–0,994]',
             'sensibilidad': '0,936 [0,893–0,962]', 'especificidad': '0,958 [0,918–0,984]'},
        ],
    },
}
(AQUI / 'modelo_svm.json').write_text(json.dumps(modelo, ensure_ascii=False, indent=2), encoding='utf-8')
print(f'{len(y)} imágenes · umbral de distancia {umbral:.4f}')
