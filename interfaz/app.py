"""Módulo 5. Interfaz de clasificación de frotis sanguíneos con el modelo final (SVM del Módulo 7)."""
import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import streamlit as st
from PIL import Image, UnidentifiedImageError
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tpi.descriptores import FEATURES, analizar      # mismas funciones que los notebooks (paquete tpi/)

st.set_page_config(page_title='Análisis de frotis | Grupo 12', page_icon='🔬', layout='wide')
BASE = Path(__file__).resolve().parent
st.title('Análisis de frotis sanguíneo')
st.caption('Final de Procesamiento de Señales e Imágenes Biomédicas · Grupo 12 · Clasificación binaria con una SVM sobre 28 descriptores')
st.info('Herramienta académica de análisis de imágenes. La clasificación no constituye un diagnóstico médico y no está validada para uso clínico.')

GRUPOS = {'Forma': ['area', 'perimetro', 'circularidad', 'excentricidad', 'solidez', 'n_nucleos', 'frac_nuclear'],
          'Color': ['H_media', 'H_desvio', 'S_media', 'S_desvio', 'a_media', 'a_desvio', 'b_media', 'b_desvio', 'S_rel'],
          'Textura': [k for k in FEATURES if k.startswith(('glcm_', 'lbp_'))]}


@st.cache_resource(show_spinner='Entrenando la SVM con las 3.256 imágenes…')
def cargar_svm():
    """SVM final: mismos hiperparámetros y umbral que el Módulo 7, entrenada con todo el dataset.

    Se entrena al abrir la app (menos de un segundo) a partir de los descriptores guardados en
    entrenamiento_svm.csv, en lugar de cargar un modelo serializado, para no depender de la versión de
    scikit-learn. Ambos archivos los genera interfaz/entrenar_svm.py.
    """
    ruta_modelo, ruta_datos = BASE / 'modelo_svm.json', BASE / 'entrenamiento_svm.csv'
    faltan = [r.name for r in (ruta_modelo, ruta_datos) if not r.exists()]
    if faltan:
        return None, f'Faltan {", ".join(faltan)} en la carpeta interfaz/ (se generan con interfaz/entrenar_svm.py).'
    try:
        meta = json.loads(ruta_modelo.read_text(encoding='utf-8'))
        datos = pd.read_csv(ruta_datos)
        if not set(FEATURES + ['y']).issubset(datos.columns) or datos[FEATURES].isna().any().any():
            return None, 'entrenamiento_svm.csv no tiene los 28 descriptores completos del pipeline.'
        svm = make_pipeline(StandardScaler(), SVC(kernel='rbf', class_weight='balanced', **meta['parametros']))
        svm.fit(datos[FEATURES].to_numpy(), datos['y'].to_numpy())
        medianas = datos.groupby('y')[FEATURES].median().rename(index={0: 'benigna', 1: 'patologica'})
        return dict(svm=svm, umbral=float(meta['umbral_distancia']), meta=meta, medianas=medianas), None
    except (ValueError, OSError, KeyError, TypeError) as exc:
        return None, f'No se pudo preparar el modelo: {exc}'


def cargar_reglas():
    """Reglas del TP (Módulo 4), sólo como referencia interpretable. Si no están, la app funciona igual."""
    ruta = BASE / 'modulo4_reglas_finales.json'
    try:
        reglas = json.loads(ruta.read_text(encoding='utf-8')).get('reglas', [])
        ok = (reglas and len(reglas) % 2 == 1 and
              all(r.get('descriptor') in FEATURES and r.get('signo') in (-1, 1) and
                  isinstance(r.get('umbral'), (int, float)) for r in reglas))
        return reglas if ok else None
    except (ValueError, OSError):
        return None


def leer_imagen(contenido):
    with Image.open(io.BytesIO(contenido)) as im:
        return np.array(im.convert('RGB'), dtype=np.uint8)


def votar(descriptores, reglas):
    detalles = []
    for regla in reglas:
        nombre, signo, umbral = regla['descriptor'], int(regla['signo']), float(regla['umbral'])
        valor = float(descriptores[nombre])
        voto = int(signo * valor >= umbral)
        detalles.append({'Descriptor': nombre, 'Valor': valor,
                         'Condición patológica': f'{"≥" if signo == 1 else "≤"} {umbral/signo:.5g}',
                         'Voto': 'Patológica' if voto else 'No patológica', '_voto': voto})
    votos = sum(t['_voto'] for t in detalles)
    return int(votos > len(detalles) // 2), votos, pd.DataFrame(detalles)


modelo, error_modelo = cargar_svm()
if error_modelo:
    st.error(error_modelo)
    st.stop()
reglas = cargar_reglas()

with st.sidebar:
    st.header('Navegación')
    opcion = st.radio('Sección', ['Clasificación', 'Procesamiento', 'Descriptores', 'Evaluación'])
    st.divider()
    st.caption(f'Modelo: SVM (RBF), C = {modelo["meta"]["parametros"]["C"]}, γ = {modelo["meta"]["parametros"]["gamma"]}, '
               f'entrenada con {modelo["meta"]["n_imagenes"]} imágenes')
    st.caption('Referencia: ' + (f'{len(reglas)} reglas del TP (Módulo 4)' if reglas else 'reglas del TP no disponibles'))
    st.caption('Procesamiento diseñado y evaluado sobre imágenes de 224 × 224 píxeles.')

subido = st.file_uploader('Cargar imagen de frotis (JPG o PNG)', type=['jpg', 'jpeg', 'png'])
if opcion == 'Evaluación':
    st.subheader('Desempeño del modelo')
    d = modelo['meta']['desempeno_modulo7']
    st.dataframe(pd.DataFrame(d['modelos']).rename(columns={'modelo': 'Modelo', 'sensibilidad': 'Sensibilidad',
                                                           'especificidad': 'Especificidad'}),
                 hide_index=True, width='stretch')
    st.caption(f'{d["validacion"]} (Módulo 7, {modelo["meta"]["n_imagenes"]} imágenes, '
               f'{modelo["meta"]["n_pseudo_pacientes"]} pseudo-pacientes).')
    st.markdown('**Cómo se usa la SVM en esta interfaz:** se entrena con todas las imágenes con los hiperparámetros '
                'que eligió la validación anidada en las cinco particiones (C = 1, γ = scale). El umbral sobre la '
                f'distancia a la frontera ({modelo["umbral"]:.3f}) se fijó con el índice de Youden sobre predicciones '
                'fuera de partición, con las mismas particiones agrupadas.')
    st.markdown('**Interpretación:** un falso negativo es una imagen patológica clasificada como no patológica; un falso '
                'positivo es una imagen no patológica clasificada como patológica. Los pseudo-pacientes son una '
                'estimación y todas las imágenes provienen de un solo laboratorio: no es una validación externa.')
    st.info('Estas métricas no cambian al cargar imágenes nuevas.')
    st.stop()

if subido is None:
    st.info('Cargá una imagen para habilitar la clasificación, la visualización y la exportación CSV.')
    st.stop()

try:
    rgb = leer_imagen(subido.getvalue())
except (UnidentifiedImageError, OSError, ValueError) as exc:
    st.error(f'No se pudo abrir la imagen: {exc}')
    st.stop()

if rgb.shape[:2] != (224, 224):
    st.error(f'La imagen tiene dimensiones {rgb.shape[1]} × {rgb.shape[0]} píxeles. El pipeline se evaluó para 224 × 224. '
             'No se redimensiona automáticamente para evitar alterar los descriptores.')
    st.stop()

try:
    corregida, nucleos, desc = analizar(rgb)
except Exception as exc:
    st.error(f'No se pudo completar el procesamiento: {type(exc).__name__}: {exc}')
    st.stop()

if int(nucleos.max()) == 0:
    st.warning('No se detectaron núcleos; no se emite clasificación.')
    st.stop()

no_finitos = [k for k in FEATURES if k not in desc or not np.isfinite(desc[k])]
if no_finitos:
    st.warning('No se emite clasificación porque hay descriptores inválidos: ' + ', '.join(no_finitos))
    st.stop()

x = np.array([[float(desc[k]) for k in FEATURES]])
distancia = float(modelo['svm'].decision_function(x)[0])
pred = int(distancia >= modelo['umbral'])
etiqueta = 'Patológica' if pred else 'No patológica'
if reglas:
    pred_reglas, votos, detalle = votar(desc, reglas)

if opcion == 'Clasificación':
    st.subheader('Resultado del análisis')
    izquierda, derecha = st.columns([1, 1])
    with izquierda:
        st.image(rgb, caption='Imagen original', width='stretch')
    with derecha:
        st.metric('Clasificación (SVM)', etiqueta)
        st.metric('Distancia a la frontera de decisión', f'{distancia:+.2f}',
                  help=f'Positiva hacia patológica. Umbral de decisión: {modelo["umbral"]:.3f}.')
        st.metric('Núcleos detectados', int(nucleos.max()))
        st.metric('Fracción nuclear', f'{100*float(desc["frac_nuclear"]):.2f} %')
        st.caption('La distancia a la frontera indica cuán lejos está la imagen del límite entre clases; no es una probabilidad '
                   'de enfermedad. Cerca del umbral, la clasificación es menos segura.')
    if reglas:
        with st.expander(f'Referencia: reglas del TP (Módulo 4) · {votos}/{len(reglas)} votos por patológica → '
                         f'{"Patológica" if pred_reglas else "No patológica"}'):
            st.dataframe(detalle.drop(columns='_voto'), hide_index=True, width='stretch')
            st.caption('Las reglas miran cada descriptor por separado y fueron superadas por la SVM (AUC 0,922 contra 0,997). '
                       'Se muestran porque se pueden leer una por una.')

elif opcion == 'Procesamiento':
    st.subheader('Etapas del procesamiento')
    mascara = (nucleos > 0).astype(np.uint8)
    overlay = rgb.copy()
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contornos, -1, (0, 255, 0), 1)
    cols = st.columns(2)
    cols[0].image(rgb, caption='1. Imagen original (RGB)', width='stretch')
    cols[1].image(corregida, caption='2. Corrección de iluminación en V', width='stretch')
    cols = st.columns(2)
    cols[0].image((mascara * 255), caption='3. Máscara nuclear obtenida con k-means en Lab', clamp=True, width='stretch')
    cols[1].image(overlay, caption='4. Contornos de núcleos sobre la imagen original', width='stretch')
    st.write(f'Núcleos detectados: **{int(nucleos.max())}** · Fracción nuclear: **{100*desc["frac_nuclear"]:.2f} %**')
    st.caption('Los núcleos contiguos pueden identificarse como una única componente. No se utilizan máscaras de referencia del dataset.')

elif opcion == 'Descriptores':
    st.subheader('Descriptores calculados')
    st.caption('Para cada descriptor se muestran las medianas de las imágenes benignas y patológicas con las que se entrenó la '
               'SVM, para ubicar el valor de esta imagen.')
    for nombre, cols in GRUPOS.items():
        with st.expander(nombre, expanded=nombre == 'Forma'):
            st.dataframe(pd.DataFrame({'Descriptor': cols, 'Valor': [desc[k] for k in cols],
                                       'Mediana benigna': modelo['medianas'].loc['benigna', cols].to_numpy(),
                                       'Mediana patológica': modelo['medianas'].loc['patologica', cols].to_numpy()}),
                         hide_index=True, width='stretch')
    st.caption('La SVM combina los 28 descriptores estandarizados con un kernel gaussiano: ningún descriptor decide solo.')

st.divider()
st.subheader('Exportar resultado en CSV')
registro = {'archivo': subido.name, 'clasificacion_svm': etiqueta.lower(),
            'distancia_frontera': distancia, 'umbral': modelo['umbral']}
registro.update({k: float(desc[k]) for k in FEATURES})
if reglas:
    registro.update({'votos_reglas_tp': votos, 'n_reglas_tp': len(reglas)})
csv = pd.DataFrame([registro]).to_csv(index=False).encode('utf-8-sig')
st.download_button('Descargar CSV del análisis', data=csv, file_name='resultado_frotis.csv', mime='text/csv')
st.caption('El CSV incluye la clasificación de la SVM, la distancia a la frontera, los 28 descriptores y, como referencia, los votos de las reglas del TP.')
