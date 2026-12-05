# %% [markdown]
# # TPI · Módulo 7 — Mejoramiento: de reglas univariadas a aprendizaje automático
#
# **Punto de partida.** El clasificador del TP son 5 reglas univariadas (umbral ROC) con votación. Es
# interpretable, pero cada regla mira un descriptor por separado: no aprovecha combinaciones (por ejemplo,
# "núcleo grande **y** cromatina homogénea") ni relaciones no lineales. El Módulo 6 mostró además que las características de tinción están asociadas con la clase; no se conoce cuánto corresponde al lote o a la biología.
#
# **Qué se prueba** (lo declarado en la propuesta del final; cada técnica con una pregunta concreta):
#
# | Rol | Modelo o técnica | Qué se evalúa |
# |---|---|---|
# | Línea de base | Reglas ROC + votación (Módulo 4) | — |
# | **Modelo principal 1** | **SVM (kernel RBF)** sobre los 28 descriptores | ¿Combinar los descriptores, con una frontera no lineal, mejora a las reglas univariadas? |
# | **Modelo principal 2** | **ResNet18** preentrenada (transfer learning) + reg. logística, con **CAM** | ¿Las características aprendidas de los píxeles superan a las diseñadas? ¿Qué regiones mira la red? |
# | Referencia | Regresión logística y Random Forest | Justificar la elección del SVM: ¿hace falta una frontera no lineal? ¿sirve otro tipo de frontera? |
# | Técnica avanzada | Wavelet 2D (DWT) | ¿La textura de la cromatina en varias escalas agrega información a GLCM/LBP? |
# | Técnica avanzada | PCA | ¿Reducir los 512 valores de la ResNet antes del clasificador mejora el desempeño? |
# | Acondicionamiento | Normalización de color de Reinhard | ¿Cuánto cambian los descriptores y el desempeño al normalizar la distribución de color? |
#
# **Alcance.** Se mantienen los dos modelos principales comprometidos en el mail (SVM y ResNet18). LR y RF son referencias. La red congelada limita la cantidad de parámetros entrenables; no se ensayan fine-tuning, otras redes ni segmentación neuronal. El dataset no dispone de identificadores individuales de pacientes; los grupos son estimados.
#
# **Protocolo común (para que la comparación sea justa).** Todos los modelos se evalúan con las **mismas 5
# particiones agrupadas por pseudo-paciente** del Módulo 6. Dentro de cada partición de ajuste hay una
# validación cruzada **interna**, también agrupada, que elige los hiperparámetros y el umbral de decisión
# (Youden, igual que el TP). La partición de prueba no participa de ninguna decisión. El escalado y el PCA
# van **dentro** del `Pipeline`. Para Reinhard, la referencia se estima exclusivamente con el entrenamiento de cada partición interna y externa; las imágenes retenidas sólo se transforman con esa referencia. Las estadísticas propias de cada imagen no se comparten entre muestras.
# Métrica principal: **AUC** (no depende del umbral) con IC 95 % por bootstrap de pseudo-pacientes.
#
# **Versión revisada.** Respecto de la primera versión del módulo: (1) la referencia de Reinhard se estima sólo con el entrenamiento de cada partición (antes era el promedio de todo el dataset, incluidas las imágenes de prueba); (2) el modelo analizado en §5 queda fijado de antemano (el SVM de la propuesta) en lugar de elegirse mirando la prueba externa; (3) CAM, importancia por permutación y comparación por imagen se presentan como análisis exploratorios. Todas las salidas son de esta versión (3.256 imágenes, CPU; §5.1 tarda alrededor de una hora porque normaliza y vuelve a medir las imágenes en cada partición, con GPU es más rápido). Con la referencia por partición, las cifras de los modelos sin normalizar no cambian; las de Reinhard cambian en la sección 5.1 (por ejemplo, la ResNet18 normalizada pasa de AUC 0,989 a 0,979). La validación de la segmentación contra máscaras manuales está en el Módulo 6.

# %%
import sys
import subprocess
from pathlib import Path

# Colab: instalar el paquete tpi/ desde la rama del final (Módulos 1–7, incluye tpi/cnn.py).
# Local: usar el paquete del repositorio (carpeta padre de notebooks/).
REPO = 'https://github.com/vickylauu/PSIB2026Q2-TPI-Grupo12-Lautersztein-Reggio-Ballester.git'
REVISION = 'correcciones-final'
if 'google.colab' in sys.modules:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q',
                           'kagglehub', f'tpi[cnn] @ git+{REPO}@{REVISION}'])
else:
    sys.path.insert(0, str(Path('..').resolve()))
    try:
        import tpi.mejoramiento
        import tpi.tabla
        import tpi.cnn
    except ModuleNotFoundError:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q',
                               'kagglehub', f'tpi[cnn] @ git+{REPO}@{REVISION}'])

import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from tpi.datos import cargar_indice, leer
from tpi.descriptores import FEATURES, FORMA, COLOR, analizar, pipeline as pipeline_descriptores
from tpi.tabla import construir_tabla
from tpi.clasificacion import reglas_cv
from tpi.validacion import pseudo_pacientes, bootstrap_ic, sensibilidad, especificidad
from tpi.mejoramiento import WAVELET_FEATURES, cv_anidada

SEMILLA = 42
org = cargar_indice()
# Se reutiliza la tabla original (Módulo 6). Las columnas *_norm previas son
# exploratorias y NO se utilizan para ningún ajuste/evaluación en el Módulo 7.
tabla = construir_tabla(org)
tabla = tabla.drop(columns=[f'{c}_norm' for c in FEATURES], errors='ignore')
tabla['grupo'], _ = pseudo_pacientes(tabla, n=89)
datos = tabla.drop(columns=['ruta'], errors='ignore').merge(
    org[['subtipo', 'archivo', 'ruta']], on=['subtipo', 'archivo'], validate='one_to_one'
).dropna(subset=FEATURES + WAVELET_FEATURES).reset_index(drop=True)
y, grupos = datos.y.to_numpy(), datos.grupo.to_numpy()
cv_ext = StratifiedGroupKFold(5, shuffle=True, random_state=SEMILLA)
cv_int = StratifiedGroupKFold(3, shuffle=True, random_state=SEMILLA)
assert set(np.unique(y)) == {0, 1}
assert len(datos) == len(org), 'La tabla en caché no coincide con el dataset: borrar tabla_descriptores.csv y volver a correr.'
assert datos.ruta.astype(str).is_unique, 'Hay rutas repetidas: revisar el índice antes de validar.'
print(f'{len(datos)} imágenes · {datos.grupo.nunique()} pseudo-grupos · '
      f'{(y == 0).sum()} no patológicas / {(y == 1).sum()} patológicas')

# %% [markdown]
# **Resumen de cada modelo.** AUC, sensibilidad y especificidad fuera de partición, cada una con su IC 95 %
# por bootstrap de pseudo-grupos completos. Los grupos son aproximados; los IC no garantizan independencia entre pacientes reales.

# %%
def auc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan

resultados, puntajes, predicciones = [], {}, {}
def registrar(nombre, prob, pred, y=y, grupos=grupos):
    puntajes[nombre], predicciones[nombre] = prob, pred
    fila = dict(modelo=nombre)
    for m, f, x in [('AUC', auc, prob), ('sensibilidad', sensibilidad, pred), ('especificidad', especificidad, pred)]:
        lo, hi = bootstrap_ic(y, x, grupos, f)
        fila[m] = f'{f(y, x):.3f} [{lo:.3f}–{hi:.3f}]'
    resultados.append(fila)
    return pd.DataFrame([fila])

# %% [markdown]
# ## 1. Línea de base: las reglas del TP
# Misma receta que el Módulo 4 (FDR, descorrelación, 5 reglas con umbral de Youden) reajustada dentro de cada
# partición. Para poder calcular un AUC se usa como puntaje la **fracción de reglas que votan patológica**
# (0, 0,2, …, 1); la predicción es la votación por mayoría de siempre.

# %%
registrar('Reglas ROC + votación (TP)', *reglas_cv(datos, FEATURES, cv_ext, grupos))

# %% [markdown]
# ## 2. Modelos de ML sobre los 28 descriptores del TP
# - **Escalado** (`StandardScaler`): la regresión logística y el SVM son sensibles a la escala (el área está en
#   cientos de px², la entropía LBP entre 0 y 4). RF no lo necesita, pero no le molesta y así los tres
#   pipelines son iguales.
# - **`class_weight='balanced'`**: hay ~6 patológicas por cada no patológica; sin ponderar, los modelos
#   minimizan el error favoreciendo la clase mayoritaria y la especificidad cae.
# - **Grillas chicas** a propósito: con 89 pseudo-pacientes, una grilla grande sobreajusta la propia elección
#   de hiperparámetros. Se busca el parámetro que controla la complejidad de cada modelo: `C` (regularización)
#   en LR y SVM, `gamma` (ancho del kernel) en SVM, y profundidad / tamaño mínimo de hoja en RF.

# %%
MODELOS = {
    'Regresión logística': (make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=5000)),
                            {'logisticregression__C': [0.01, 0.1, 1, 10]}),
    'SVM (RBF)': (make_pipeline(StandardScaler(), SVC(kernel='rbf', class_weight='balanced')),
                  {'svc__C': [0.1, 1, 10], 'svc__gamma': ['scale', 0.01, 0.1]}),
    'Random Forest': (make_pipeline(StandardScaler(), RandomForestClassifier(300, class_weight='balanced', random_state=SEMILLA, n_jobs=-1)),
                      {'randomforestclassifier__max_depth': [None, 8], 'randomforestclassifier__min_samples_leaf': [1, 5]}),
}
elegidos = {}
for nombre, (modelo, grilla) in MODELOS.items():
    prob, pred, elegidos[nombre] = cv_anidada(modelo, grilla, datos[FEATURES], y, grupos, cv_ext, cv_int)
    registrar(f'{nombre} · 28 desc.', prob, pred)
pd.DataFrame(resultados)

# %% [markdown]
# Los hiperparámetros elegidos en cada partición externa muestran si la elección es estable (si cambia en cada
# partición, el modelo está en el límite de lo que los datos permiten distinguir).

# %%
pd.DataFrame(elegidos)

# %% [markdown]
# ## 3. Descriptores wavelet de la cromatina (DWT 2D)
# GLCM mira pares de píxeles a distancias fijas (1 y 3 px) y LBP vecindarios de radio 1: usan escalas/vecindarios prefijados. La transformada wavelet discreta 2D (clase de Procesamiento avanzado) separa la imagen del
# núcleo en detalles horizontales, verticales y diagonales a escalas que se duplican (2–4 px, 4–8 px, 8–16 px),
# como un banco de filtros pasa-altos / pasa-bajos con submuestreo por 2. Por escala se toma la energía de
# los detalles dentro del núcleo (sumando las tres orientaciones: un núcleo no tiene orientación preferida).
#
# - **Wavelet `db2`**: soporte corto (4 coeficientes), así cada coeficiente mira una zona chica del núcleo
#   (que mide ~40–80 px), y es más suave que Haar, que deja artefactos en bloque.
# - **3 niveles**: un cuarto nivel tendría detalles de 16–32 px, del tamaño del núcleo entero; eso ya es forma.
# - **Relación con la corrección de los 224 px**: las imágenes fueron reescaladas, y la escala más fina
#   (nivel 1) es la más afectada por la interpolación. Mirar por separado cada escala permite ver si la
#   información útil está en el nivel 1 (que sería sospechosa) o en los niveles 2–3.
#
# *Implementación:* `tpi/mejoramiento.py` (`descriptores_wavelet`).

# %%
from tpi.clasificacion import evaluar_descriptores
display(evaluar_descriptores(datos, WAVELET_FEATURES)[['descriptor', 'auc_orientado', 'q_fdr', 'mediana_benigna', 'mediana_patologica']].round(4))
corr = datos[WAVELET_FEATURES + [c for c in FEATURES if c.startswith(('glcm', 'lbp'))]].corr('spearman').loc[WAVELET_FEATURES]
print('Máxima |correlación| de Spearman de cada wavelet con un descriptor GLCM/LBP del TP:')
corr.drop(columns=WAVELET_FEATURES).abs().max(axis=1).round(2)

# %% [markdown]
# Si un descriptor wavelet tiene buen AUC pero **no** está casi perfectamente correlacionado con GLCM/LBP,
# podría aportar información complementaria; la contribución predictiva se evalúa al combinarlo con los demás. Se re-evalúan los tres modelos con los 28 + 3 descriptores. Si no mejoran, se
# descartan (a igual desempeño, menos descriptores: más simple de explicar y menos riesgo de sobreajuste).

# %%
CON_WAVELET = FEATURES + WAVELET_FEATURES
for nombre, (modelo, grilla) in MODELOS.items():
    registrar(f'{nombre} · 28 + wavelet', *cv_anidada(modelo, grilla, datos[CON_WAVELET], y, grupos, cv_ext, cv_int)[:2])
pd.DataFrame(resultados)

# %% [markdown]
# ## 4. Transfer learning: ResNet18 preentrenada como extractor de características
#
# Se conserva ResNet18 preentrenada en ImageNet con los mismos pesos especificados en el `cnn.py` original del grupo. Las capas convolucionales permanecen congeladas y en modo evaluación: las imágenes se representan mediante 512 valores obtenidos por promedio global de los mapas de la última capa. Sólo se ajusta la cabeza logística al dataset de frotis; no se realiza fine-tuning.
#
# - **ResNet18:** representación de 512 características; las imágenes del dataset son de 224 × 224 px.
# - **PCA (95 % de la varianza):** se evalúa su efecto sobre la dimensionalidad y el desempeño. Se ajusta dentro de cada partición junto con el escalado.
# - **Cabeza lineal:** permite obtener CAM directamente a partir de los pesos efectivos de la regresión logística.
#
# *Implementación:* `tpi/cnn.py` (carga de la red, embeddings, pesos efectivos de la cabeza y CAM). Usa GPU si está disponible, sin cambiar los pesos ni el preprocesamiento de la red. Los embeddings originales se calculan una vez; los de Reinhard se calculan por partición en §5.1.

# %%
from tpi.cnn import cargar_resnet18, mapas, embeddings, pesos_efectivos, cam, concentracion
from tpi.preprocesamiento import estadisticas_lab, normalizar_tincion
red = cargar_resnet18()
print('Dispositivo ResNet18:', next(red.parameters()).device)
# No se reutiliza embeddings_resnet18.npz: contenía embeddings con referencia global
# y no registraba el orden de las rutas. Los pesos preentrenados sí se cachean en torch.hub.
emb = embeddings(red, list(datos.ruta), leer)
assert emb.shape == (len(datos), 512) and np.isfinite(emb).all()
print('Embeddings:', emb.shape)

cabeza = make_pipeline(StandardScaler(), PCA(0.95, random_state=SEMILLA), LogisticRegression(class_weight='balanced', max_iter=5000))
grilla_cabeza = {'logisticregression__C': [0.001, 0.01, 0.1, 1]}
prob_cnn, pred_cnn, elegidos['ResNet18'] = cv_anidada(cabeza, grilla_cabeza, emb, y, grupos, cv_ext, cv_int)
registrar('ResNet18 + PCA + reg. logística', prob_cnn, pred_cnn)

# %% [markdown]
# **¿Sirve el PCA?** Se repite la misma cabeza sin PCA (escalado y regresión logística regularizada). El número de componentes calculado con todo el conjunto se reporta únicamente como descripción de la dimensionalidad: no se usa para entrenar ni evaluar las particiones. El PCA predictivo continúa dentro del `Pipeline`.

# %%
n_pc = PCA(0.95).fit(StandardScaler().fit_transform(emb)).n_components_
print(f'El PCA conserva el 95 % de la varianza con {n_pc} de las 512 características')
sin_pca = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=5000))
registrar('ResNet18 sin PCA + reg. logística', *cv_anidada(sin_pca, grilla_cabeza, emb, y, grupos, cv_ext, cv_int)[:2])

# %% [markdown]
# ## 5. ¿Qué miran los modelos? Tinción vs. célula
#
# **5.0 Comparación de partición por imagen y por pseudo-grupo.** Se compara el SVM, definido como modelo principal en la propuesta, utilizando los mismos 28 descriptores. La diferencia observada muestra sensibilidad al esquema de partición, pero no cuantifica por sí sola la fuga entre pacientes reales: los grupos reconstruidos pueden dividir las imágenes de un mismo paciente o reunir pacientes distintos.

# %%
from sklearn.model_selection import StratifiedKFold
mejor = 'SVM (RBF)'  # modelo principal preespecificado, no seleccionado con la prueba externa
modelo, grilla = MODELOS[mejor]
clave = f'{mejor} · 28 desc.'
p_img = cv_anidada(modelo, grilla, datos[FEATURES], y, None, StratifiedKFold(5, shuffle=True, random_state=SEMILLA),
                   StratifiedKFold(3, shuffle=True, random_state=SEMILLA))
print(f'{clave}: AUC por imagen = {auc(y, p_img[0]):.3f} · por pseudo-paciente = {auc(y, puntajes[clave]):.3f}')
print(f'Especificidad por imagen = {especificidad(y, p_img[1]):.3f} · por pseudo-paciente = {especificidad(y, predicciones[clave]):.3f}')

# %% [markdown]
# **5.1 Normalización de tinción (Reinhard).** Se mantiene la transformación de color del trabajo original. La referencia compartida (media de las medias y media de los desvíos de cada canal Lab) se estima exclusivamente con las imágenes de entrenamiento de cada partición. En validación interna se vuelve a estimar con el entrenamiento interno; después se reajusta con el entrenamiento externo y se aplica a la prueba externa. No se utilizan columnas `*_norm` ni `emb_norm` globales.
#
# Se comparan el SVM y ResNet18 + PCA con sus variantes normalizadas, conservando los mismos grupos, grillas, ponderación y criterio de selección (AUC interna, umbral Youden con predicciones internas fuera de partición). La normalización puede cambiar color, contraste, segmentación y características: mide sensibilidad al acondicionamiento, no demuestra la eliminación de la tinción ni separa por sí sola biología y lote.
#
# Para no recalcular las imágenes por cada hiperparámetro, se generan ambas representaciones una única vez por referencia de partición y se reutilizan dentro de esa partición. Si alguna segmentación normalizada no produce todos los descriptores, se conserva la imagen en la comparación mediante imputación mediana ajustada únicamente con el entrenamiento correspondiente; se reportan los faltantes. No se descartan muestras de prueba según el resultado de la segmentación. La ejecución de esta sección puede ser considerablemente más costosa que la original.
#
# Se utiliza el margen de decisión continuo de SVM y el logit de la cabeza logística para estimar AUC y ajustar Youden; el PCA, escalado y, si corresponde, imputación se reajustan en cada entrenamiento. Las estadísticas de referencia y los faltantes por partición se reportan para permitir auditar el procedimiento.

# %%
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.model_selection import ParameterGrid
from joblib import Parallel, delayed

# Cada fila sólo contiene estadísticas de SU imagen. No hay aquí una referencia
# global, ni se utilizan etiquetas para normalizar.
rutas = datos.ruta.astype(str).to_numpy()
lab_por_imagen = np.asarray([
    np.concatenate(estadisticas_lab(leer(r))) for r in rutas
], dtype=float)
assert lab_por_imagen.shape == (len(datos), 6) and np.isfinite(lab_por_imagen).all()


def referencia_reinhard(indices_ent, indices_retenidos):
    """Ajuste de la referencia exclusivamente con el entrenamiento del split."""
    indices_ent = np.asarray(indices_ent, dtype=int)
    indices_retenidos = np.asarray(indices_retenidos, dtype=int)
    assert len(indices_ent) and len(indices_retenidos)
    assert not np.intersect1d(indices_ent, indices_retenidos).size
    assert not np.intersect1d(grupos[indices_ent], grupos[indices_retenidos]).size
    ref = lab_por_imagen[indices_ent].mean(axis=0)
    return ref[:3], ref[3:]


def _descriptores_normalizados(ruta, ref_m, ref_s):
    """28 descriptores de UNA imagen normalizada con la referencia dada (se corre en paralelo)."""
    _, d = pipeline_descriptores(normalizar_tincion(leer(ruta), ref_m, ref_s))
    return [d.get(c, np.nan) for c in FEATURES]


def extraer_normalizadas(indices, referencia, lote=64):
    """Mismo Reinhard, pipeline de descriptores y extractor CNN; una vez por split.

    Los descriptores se calculan en paralelo en todos los núcleos del procesador (el resultado es
    el mismo que en serie); la CNN procesa lotes de imágenes normalizadas.
    """
    indices = np.asarray(indices, dtype=int)
    ref_m, ref_s = referencia
    desc = np.asarray(Parallel(n_jobs=-1, batch_size=16)(
        delayed(_descriptores_normalizados)(rutas[j], ref_m, ref_s) for j in indices), dtype=float)
    emb_split = np.empty((len(indices), 512), dtype=np.float32)
    for inicio in range(0, len(indices), lote):
        ii = indices[inicio:inicio + lote]
        imgs = [normalizar_tincion(leer(rutas[j]), ref_m, ref_s) for j in ii]
        emb_split[inicio:inicio + len(ii)] = mapas(red, imgs).mean(axis=(2, 3))
    # Valores no finitos del descriptor se tratan como faltantes, no como etiquetas.
    desc[~np.isfinite(desc)] = np.nan
    assert np.isfinite(emb_split).all(), 'Embeddings no finitos; revisar las imágenes.'
    return {'SVM': desc, 'ResNet18': emb_split}


# Se añade imputación sólo para los descriptores normalizados. Si no hay faltantes,
# la transformación es identidad. Se ajusta dentro de cada entrenamiento.
svm_reinhard = make_pipeline(SimpleImputer(strategy='median'),
                             *[clone(paso) for _, paso in modelo.steps])
config_reinhard = {'SVM': (svm_reinhard, grilla),
                   'ResNet18': (cabeza, grilla_cabeza)}


def puntaje_continuo(m, X):
    return np.asarray(m.decision_function(X) if hasattr(m, 'decision_function')
                      else m.predict_proba(X)[:, 1], dtype=float).ravel()


def umbral_youden(y_ent, p_ent):
    fpr, tpr, umbrales = roc_curve(y_ent, p_ent)
    validos = np.flatnonzero(np.isfinite(umbrales))
    return float(umbrales[validos[np.argmax((tpr - fpr)[validos])]])


def validar_reinhard_anidada(y, grupos, cv_ext, cv_int, configs,
                              ajustar_referencia, extraer):
    """CV anidada sobre representaciones dependientes de la partición.

    La grilla maximiza AUC media de las particiones internas. Youden se calcula
    sobre los puntajes OOF internos de la configuración seleccionada. Sólo
    después se ajusta el modelo con todo el entrenamiento externo y se predice
    la prueba externa. Los datos de prueba no intervienen en ninguna elección.
    """
    y, grupos = np.asarray(y), np.asarray(grupos)
    n = len(y)
    candidatos = {k: list(ParameterGrid(g)) for k, (_, g) in configs.items()}
    salidas = {k: {'p': np.full(n, np.nan), 'pred': np.full(n, -1, dtype=int),
                   'params': [], 'umbrales': []} for k in configs}
    vistos = np.zeros(n, dtype=int)
    auditoria = []
    desc_oof = np.full((n, len(FEATURES)), np.nan)
    fold_oof = np.full(n, -1, dtype=int)

    def comprobar_descriptores(X):
        if np.isnan(X).all(axis=0).any():
            raise ValueError('Hay un descriptor sin valores válidos en todo el entrenamiento de una partición.')

    for f, (ent, pru) in enumerate(cv_ext.split(np.zeros((n, 1)), y, grupos), 1):
        assert not np.intersect1d(grupos[ent], grupos[pru]).size
        internos = list(cv_int.split(np.zeros((len(ent), 1)), y[ent], grupos[ent]))
        oof = {k: np.full((len(v), len(ent)), np.nan) for k, v in candidatos.items()}
        aucs = {k: np.full((len(v), len(internos)), np.nan) for k, v in candidatos.items()}
        vistos_int = np.zeros(len(ent), dtype=int)
        print(f'Reinhard: partición externa {f}/{cv_ext.get_n_splits()}', flush=True)
        for i, (a, b) in enumerate(internos):
            tr, va = ent[a], ent[b]  # índices absolutos; NO incluir la prueba externa
            assert not np.intersect1d(np.r_[tr, va], pru).size
            assert not np.intersect1d(grupos[tr], grupos[va]).size
            assert len(np.unique(y[tr])) == len(np.unique(y[va])) == 2
            ref = ajustar_referencia(tr, va)
            Xtr, Xva = extraer(tr, ref), extraer(va, ref)
            comprobar_descriptores(Xtr['SVM'])
            auditoria.append(dict(externa=f, interna=i+1, entrenamiento=len(tr),
                                  retenidas=len(va),
                                  faltantes_ent=int(np.isnan(Xtr['SVM']).any(axis=1).sum()),
                                  faltantes_retenidas=int(np.isnan(Xva['SVM']).any(axis=1).sum()),
                                  ref_L=float(ref[0][0]), ref_a=float(ref[0][1]), ref_b=float(ref[0][2]),
                                  ref_sd_L=float(ref[1][0]), ref_sd_a=float(ref[1][1]), ref_sd_b=float(ref[1][2])))
            for k, (estimador, _) in configs.items():
                for h, param in enumerate(candidatos[k]):
                    m = clone(estimador).set_params(**param).fit(Xtr[k], y[tr])
                    p = puntaje_continuo(m, Xva[k])
                    oof[k][h, b] = p
                    aucs[k][h, i] = roc_auc_score(y[va], p)
            vistos_int[b] += 1
            print(f'  interna {i+1}/{len(internos)} completa', flush=True)
        assert (vistos_int == 1).all()
        assert all(np.isfinite(oof[k]).all() and np.isfinite(aucs[k]).all() for k in configs)
        # Fijar hiperparámetros y umbrales antes de acceder a la prueba externa.
        seleccion = {}
        for k in configs:
            h = int(np.argmax(aucs[k].mean(axis=1)))
            seleccion[k] = (candidatos[k][h], umbral_youden(y[ent], oof[k][h]))
        ref = ajustar_referencia(ent, pru)
        Xent = extraer(ent, ref)
        comprobar_descriptores(Xent['SVM'])
        modelos_ajustados = {k: clone(estimador).set_params(**seleccion[k][0]).fit(Xent[k], y[ent])
                             for k, (estimador, _) in configs.items()}
        Xpru = extraer(pru, ref)
        auditoria.append(dict(externa=f, interna='prueba', entrenamiento=len(ent),
                              retenidas=len(pru),
                              faltantes_ent=int(np.isnan(Xent['SVM']).any(axis=1).sum()),
                              faltantes_retenidas=int(np.isnan(Xpru['SVM']).any(axis=1).sum()),
                              ref_L=float(ref[0][0]), ref_a=float(ref[0][1]), ref_b=float(ref[0][2]),
                              ref_sd_L=float(ref[1][0]), ref_sd_a=float(ref[1][1]), ref_sd_b=float(ref[1][2])))
        for k, m in modelos_ajustados.items():
            param, umbral = seleccion[k]
            p = puntaje_continuo(m, Xpru[k])
            salidas[k]['p'][pru] = p
            salidas[k]['pred'][pru] = (p >= umbral).astype(int)
            salidas[k]['params'].append(param)
            salidas[k]['umbrales'].append(umbral)
        desc_oof[pru] = Xpru['SVM']
        fold_oof[pru] = f
        vistos[pru] += 1
        print(f'  prueba externa {f} completa', flush=True)
    assert (vistos == 1).all() and (fold_oof > 0).all()
    for k in configs:
        assert np.isfinite(salidas[k]['p']).all()
        assert np.isin(salidas[k]['pred'], [0, 1]).all()
    return salidas, desc_oof, fold_oof, pd.DataFrame(auditoria)


reinhard, desc_norm_oof, fold_norm_oof, auditoria_reinhard = validar_reinhard_anidada(
    y, grupos, cv_ext, cv_int, config_reinhard, referencia_reinhard, extraer_normalizadas
)
display(registrar(f'{clave} · Reinhard', reinhard['SVM']['p'], reinhard['SVM']['pred']))
display(registrar('ResNet18 · Reinhard', reinhard['ResNet18']['p'], reinhard['ResNet18']['pred']))
display(auditoria_reinhard)
print('Hiperparámetros y umbrales elegidos (Reinhard):')
display(pd.DataFrame({k: v['params'] for k, v in reinhard.items()}))
display(pd.DataFrame({k: v['umbrales'] for k, v in reinhard.items()}))
print('Imágenes OOF con algún descriptor normalizado faltante:', np.isnan(desc_norm_oof).any(axis=1).sum())

# Variante sin las cuatro medias de color (sin Reinhard); se conserva el análisis original.
SIN_MEDIAS = [c for c in FEATURES if c not in ('H_media', 'S_media', 'a_media', 'b_media')]
registrar(f'{mejor} · sin medias de color', *cv_anidada(modelo, grilla, datos[SIN_MEDIAS], y, grupos, cv_ext, cv_int)[:2])

# %% [markdown]
# **Influencia de Reinhard sobre las características.** Se calcula la AUC univariada orientada de cada descriptor (máximo entre AUC y 1 − AUC) sobre las imágenes de prueba de cada partición externa. Original y Reinhard se comparan sobre las mismas imágenes con valores finitos para ese descriptor. Se promedian las AUC por partición, sin combinar escalas provenientes de referencias cromáticas diferentes. Es un análisis descriptivo de discriminación, no una métrica de un clasificador univariado ajustado; no se usa para seleccionar modelos ni inferir causalidad de la tinción.

# %%
def auc_orientada(y, x):
    a = roc_auc_score(y, x)
    return max(a, 1 - a)

filas_desc = []
original = datos[FEATURES].to_numpy(dtype=float)
for f in np.unique(fold_norm_oof):
    for j, c in enumerate(FEATURES):
        ok = (fold_norm_oof == f) & np.isfinite(original[:, j]) & np.isfinite(desc_norm_oof[:, j])
        if len(np.unique(y[ok])) != 2:
            continue
        filas_desc.append(dict(particion=int(f), descriptor=c, n=int(ok.sum()),
                              **{'AUC original': auc_orientada(y[ok], original[ok, j]),
                                 'AUC Reinhard': auc_orientada(y[ok], desc_norm_oof[ok, j])}))
auc_por_fold = pd.DataFrame(filas_desc)
cambio = auc_por_fold.groupby('descriptor')[['AUC original', 'AUC Reinhard']].mean()
cambio['cambio'] = cambio['AUC Reinhard'] - cambio['AUC original']
cambio['particiones'] = auc_por_fold.groupby('descriptor').size()
cambio['n_pares'] = auc_por_fold.groupby('descriptor').n.sum()
cambio['familia'] = cambio.index.map(lambda c: 'forma' if c in FORMA else 'color' if c in COLOR else 'textura')
display(cambio.groupby('familia')[['AUC original', 'AUC Reinhard']].mean().round(3))
cambio.reindex(cambio.cambio.abs().sort_values(ascending=False).index).head(8).round(3)

# %% [markdown]
# **5.2 Mapas de activación (CAM).** Para una cabeza lineal sobre el promedio global de los mapas, el logit es $s=\sum_k w_k\overline{A_k}+b$, donde los pesos $w$ son los de la regresión logística expresados en las 512 características originales mediante el PCA y el escalado. Entonces $\mathrm{CAM}(i,j)=\sum_k w_k A_k(i,j)$; su promedio espacial, más el intercepto efectivo, reproduce el logit. El gradiente de la salida respecto de cada activación es $w_k/Z$ (siendo $Z$ la cantidad de posiciones espaciales); CAM y Grad-CAM son proporcionales antes del ReLU final de Grad-CAM.
#
# Se conserva el CAM firmado (rojo: contribución positiva hacia patológica; azul: negativa) y la concentración relativa de $|CAM|$ en núcleo y fondo. Una concentración de 1 indica que la fracción de magnitud del mapa coincide con la fracción de área. El análisis es **exploratorio**, con 50 imágenes por subtipo que también participaron en el ajuste de la cabeza final. No es una evaluación independiente ni permite identificar por sí solo qué atributo cromático o biológico utiliza el modelo. El fondo corresponde al cluster de menor croma estimado por k-means, no a una referencia manual.

# %%
from tpi.segmentacion import kmeans_clusters
from sklearn.base import clone
mas_elegido = lambda k: max(elegidos[k], key=elegidos[k].count)       # hiperparámetros más elegidos en las 5 particiones
final = clone(cabeza).set_params(**mas_elegido('ResNet18')).fit(emb, y)
w = pesos_efectivos(final)

muestra = datos.groupby('subtipo', group_keys=False).sample(50, random_state=SEMILLA)
filas = []
for r in muestra.itertuples():
    rgb = leer(r.ruta)
    c = cam(mapas(red, [rgb])[0], w)
    _, nucleos, _ = analizar(rgb)
    filas.append(dict(subtipo=r.subtipo, nucleo=concentracion(c, nucleos > 0), fondo=concentracion(c, kmeans_clusters(rgb) == 0)))
conc = pd.DataFrame(filas)
display(conc.groupby('subtipo').median().round(2))

fig, ax = plt.subplots(2, 4, figsize=(14, 7))
for k, (st, g) in enumerate(muestra.groupby('subtipo')):
    rgb = leer(g.ruta.iloc[0]); c = cam(mapas(red, [rgb])[0], w)
    ax[0, k].imshow(rgb); ax[0, k].set_title(st)
    ax[1, k].imshow(rgb); ax[1, k].imshow(c, cmap='RdBu_r', alpha=0.5, vmin=-np.abs(c).max(), vmax=np.abs(c).max())
for a in ax.flat: a.axis('off')
plt.suptitle('CAM exploratorio (rojo = contribución positiva, azul = negativa)'); plt.tight_layout()

# %% [markdown]
# **5.3 Importancia por permutación del SVM.** Importancia por permutación: cuánto cae el AUC en
# la partición de prueba (agrupada) al mezclar al azar un descriptor. Sirve para cualquier modelo (el SVM no tiene
# coeficientes por descriptor). Si dos descriptores están muy correlacionados se "cubren" entre sí y ambos
# pueden presentar poca importancia individual. La suma por familia es descriptiva y no mide el efecto conjunto ni establece causalidad.

# %%
from sklearn.inspection import permutation_importance
imp = []
for i, (ent, pru) in enumerate(cv_ext.split(datos, y, grupos)):
    m = clone(modelo).set_params(**elegidos[mejor][i]).fit(datos.iloc[ent][FEATURES], y[ent])
    imp.append(permutation_importance(m, datos.iloc[pru][FEATURES], y[pru], scoring='roc_auc', n_repeats=5, random_state=SEMILLA).importances_mean)
imp = pd.Series(np.mean(imp, axis=0), FEATURES).sort_values(ascending=False)
familia = imp.index.map(lambda c: 'forma' if c in FORMA else 'color' if c in COLOR else 'textura')
display(imp.groupby(familia).sum().round(4))
imp.head(10).round(4)

# %% [markdown]
# ## 6. Comparación final
# **6.1 Tabla.** Todos los modelos con la misma partición agrupada. Los IC de AUC se solapan casi siempre,
# así que para decir que un modelo mejora a la línea de base se calcula la **diferencia pareada** de AUC con
# bootstrap de pseudo-pacientes (en cada remuestreo se comparan los dos modelos sobre los mismos pseudo-grupos).

# %%
base = puntajes['Reglas ROC + votación (TP)']
def dif_auc(y, P):
    return auc(y, P[:, 0]) - auc(y, P[:, 1])
tabla_res = pd.DataFrame(resultados).set_index('modelo')
for nombre, p in puntajes.items():
    assert len(p) == len(y), f'Muestras no alineadas en {nombre}'
    if nombre != 'Reglas ROC + votación (TP)':
        lo, hi = bootstrap_ic(y, np.c_[p, base], grupos, dif_auc)
        tabla_res.loc[nombre, 'ΔAUC vs. reglas'] = f'{dif_auc(y, np.c_[p, base]):+.3f} [{lo:+.3f}, {hi:+.3f}]'
tabla_res.fillna('')

# %% [markdown]
# **6.2 Por subtipo.** El promedio puede esconder que un modelo mejora a costa de un subtipo (por ejemplo, que
# la sensibilidad difiera entre subtipos).

# %%
pd.DataFrame({k: pd.Series(p == y).groupby(datos.subtipo).mean()
              for k, p in predicciones.items() if len(p) == len(y)}).T.round(3)

# %% [markdown]
# **6.3 Curvas ROC** (fuera de partición, agrupadas).

# %%
fig, ax = plt.subplots(figsize=(6, 5.5))
for nombre in ['Reglas ROC + votación (TP)', clave, 'ResNet18 + PCA + reg. logística']:
    fpr, tpr, _ = roc_curve(y, puntajes[nombre]); ax.plot(fpr, tpr, label=f'{nombre} (AUC {auc(y, puntajes[nombre]):.3f})')
ax.plot([0, 1], [0, 1], 'k:', lw=0.8); ax.set(xlabel='1 − especificidad', ylabel='sensibilidad', title='ROC, validación agrupada por pseudo-paciente')
ax.legend(fontsize=8, loc='lower right'); plt.tight_layout()

# %% [markdown]
# ## 7. Conclusiones del módulo (3.256 imágenes, 89 pseudo-pacientes)
#
# - **Clasificadores.** Los tres modelos sobre los 28 descriptores superan a las reglas (AUC 0,922 [0,886–0,946]) y la diferencia pareada de AUC tiene un IC que no incluye el 0. El **SVM (RBF)**, modelo principal, alcanza AUC 0,997 [0,995–0,999], sensibilidad 0,975 [0,951–0,989] y especificidad 0,974 [0,960–0,988], con ΔAUC +0,075 [+0,052, +0,111] frente a las reglas; la búsqueda interna eligió los mismos hiperparámetros en las 5 particiones (C = 1, γ = 'scale'). La regresión logística (0,990) y el Random Forest (0,993) quedan cerca y sus IC se solapan con los del SVM: el contraste pareado se hizo sólo contra las reglas, así que no demuestra superioridad estadística entre esos tres modelos. La mejora viene de combinar los descriptores, no de agregar información nueva.
# - **ResNet18.** Con la red congelada y sólo la cabeza ajustada al dataset, alcanza AUC 0,983 [0,972–0,994], por debajo del SVM y con menor sensibilidad (0,936).
# - **Wavelets.** Los tres descriptores DWT no separan las clases por sí solos (AUC orientado ≤ 0,53), el nivel 1 repite a la GLCM (|ρ| = 0,92) y agregarlos no cambia ningún modelo (ΔAUC ≈ 0). Se descartan; eso no implica que otras representaciones wavelet carezcan de información.
# - **PCA.** Necesita 323 de las 512 componentes para conservar el 95 % de la varianza y no mejora a la cabeza (AUC 0,983 con PCA y 0,989 sin PCA, IC solapados): la regularización de la regresión logística ya controla la complejidad.
# - **Reinhard (referencia estimada sólo con entrenamiento).** El SVM normalizado mantiene AUC 0,992 [0,986–0,996] (−0,006), con sensibilidad 0,931 y especificidad 0,964; por subtipo, lo que más baja es Pre-B (0,994 → 0,936) y Pro-B (0,998 → 0,953). La ResNet18 queda prácticamente igual (0,983 → 0,979). Sin las cuatro medias de color, el SVM da 0,987. A nivel de descriptor la información se redistribuye: pierden los desvíos de color (b\* 0,917 → 0,857; S 0,910 → 0,863; a\* 0,861 → 0,797) y ganan el tono medio (0,670 → 0,755) y `S_rel` (0,794 → 0,831), mientras que el AUC medio de la familia de color casi no cambia (0,762 → 0,760). Estas cifras miden sensibilidad al acondicionamiento cromático; no demuestran que se haya eliminado la influencia de la tinción ni separan biología y lote. (Las caídas de las reglas con Reinhard del Módulo 6 usan la referencia global y son exploratorias.)
# - **Qué miran los modelos (exploratorio).** La importancia por permutación del SVM está dominada por el color (`a_media` en primer lugar). En la ResNet18, el CAM se concentra en el núcleo en las imágenes benignas (concentración 1,72) pero no en las patológicas (0,83–0,98, con el fondo en ≈ 1).
# - **Independencia.** Partir por imagen o por pseudo-grupo da casi lo mismo para el SVM (AUC 0,998 contra 0,997). Eso muestra poca sensibilidad al esquema de partición, pero no descarta dependencia residual entre imágenes de pacientes reales.
# - **Limitaciones:** pseudo-grupos estimados, desbalance de clases y un solo laboratorio. Los resultados constituyen una evaluación interna, no una validación clínica; el paso siguiente sería una validación externa con imágenes de otro laboratorio.
#
# La celda siguiente recalcula las comparaciones principales a partir de esta ejecución.

# %%
# Resumen numérico generado por la ejecución actual, sin cifras heredadas.
comparaciones = [
    ('SVM frente a reglas', 'Reglas ROC + votación (TP)', clave),
    ('ResNet18 frente a reglas', 'Reglas ROC + votación (TP)', 'ResNet18 + PCA + reg. logística'),
    ('PCA (sin PCA frente a con PCA)', 'ResNet18 + PCA + reg. logística', 'ResNet18 sin PCA + reg. logística'),
    ('Reinhard sobre SVM', clave, f'{clave} · Reinhard'),
    ('Reinhard sobre ResNet18 + PCA', 'ResNet18 + PCA + reg. logística', 'ResNet18 · Reinhard'),
    ('SVM sin medias de color', clave, f'{mejor} · sin medias de color'),
]
comparaciones += [(f'Wavelet sobre {k}', f'{k} · 28 desc.', f'{k} · 28 + wavelet') for k in MODELOS]
filas = []
for nombre, a, b in comparaciones:
    P = np.c_[puntajes[b], puntajes[a]]
    filas.append({'comparación': nombre, 'AUC referencia': auc(y, puntajes[a]),
                  'AUC variante': auc(y, puntajes[b]), 'ΔAUC': dif_auc(y, P)})
display(pd.DataFrame(filas).set_index('comparación').round(3))
print('Mayor AUC observada entre modelos con 28 descriptores:',
      max(MODELOS, key=lambda k: auc(y, puntajes[f'{k} · 28 desc.'])))
print(f'AUC SVM por imagen: {auc(y, p_img[0]):.3f}; por pseudo-grupo: {auc(y, puntajes[clave]):.3f}.')
print('La similitud de estas cifras no demuestra independencia entre pacientes reales.')
