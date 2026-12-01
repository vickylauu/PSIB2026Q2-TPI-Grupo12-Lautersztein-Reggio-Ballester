"""Módulo 5. Interfaz exploratoria de clasificación de frotis sanguíneos."""
import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import streamlit as st
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import confusion_matrix
from tpi.descriptores import FEATURES, analizar      # mismas funciones que los notebooks (paquete tpi/)

st.set_page_config(page_title='Análisis de frotis | Grupo 12', page_icon='🔬', layout='wide')
BASE = Path(__file__).resolve().parent
st.title('Análisis de frotis sanguíneo')
st.caption('TP de Procesamiento de Señales e Imágenes Biomédicas · Grupo 12 · Clasificación binaria basada en descriptores')
st.info('Herramienta académica de análisis de imágenes. La clasificación no constituye un diagnóstico médico y no está validada para uso clínico.')


def cargar_modelo():
    ruta = BASE / 'modulo4_reglas_finales.json'
    if not ruta.exists():
        return None, f'Falta {ruta.name}: ejecutá el Módulo 4 y subí el JSON en Colab.'
    try:
        modelo = json.loads(ruta.read_text(encoding='utf-8'))
        reglas = modelo.get('reglas', [])
        if (not isinstance(reglas, list) or not reglas or len(reglas) % 2 == 0 or
            any(r.get('descriptor') not in FEATURES or
                r.get('signo') not in [-1,1] or
                not isinstance(r.get('umbral'), (float,int)) for r in reglas)):
            return None, 'El JSON no contiene reglas válidas para el pipeline de los Módulos 1–3.'
        if modelo.get('clase_positiva') != 'patológica':
            return None, 'Clase positiva incompatible con el Módulo 4.'
        if modelo.get('n_reglas') != len(reglas):
            return None, 'Número de reglas inconsistente en el archivo JSON.'
        return modelo, None
    except (ValueError, OSError, TypeError) as exc:
        return None, f'No se pudo leer el modelo: {exc}'


def leer_imagen(contenido):
    with Image.open(io.BytesIO(contenido)) as im:
        return np.array(im.convert('RGB'), dtype=np.uint8)


def votar(descriptores, reglas):
    detalles = []
    for regla in reglas:
        nombre = regla['descriptor']
        valor = float(descriptores[nombre])
        signo = int(regla['signo'])
        umbral = float(regla['umbral'])
        voto = int(signo * valor >= umbral)
        detalles.append({'Descriptor': nombre, 'Valor': valor,
                         'Condición patológica': f'{"≥" if signo == 1 else "≤"} {umbral/signo:.5g}',
                         'Voto': 'Patológica' if voto else 'No patológica',
                         '_voto': voto})
    votos = sum(t['_voto'] for t in detalles)
    pred = int(votos > len(detalles) // 2)
    return pred, votos, pd.DataFrame(detalles)


def datos_prueba():
    ruta = BASE / 'modulo4_predicciones_prueba.csv'
    if not ruta.exists():
        return None, 'No se cargó modulo4_predicciones_prueba.csv. Las métricas se habilitan al subirlo en Colab.'
    try:
        tabla = pd.read_csv(ruta)
        if not {'clase','prediccion'}.issubset(tabla.columns):
            raise ValueError('Faltan las columnas clase y prediccion.')
        etiquetas = {'patológica','no patológica'}
        if not set(tabla['clase'].dropna()).issubset(etiquetas) or not set(tabla['prediccion'].dropna()).issubset(etiquetas):
            raise ValueError('Las etiquetas no coinciden con las del Módulo 4.')
        if tabla[['clase','prediccion']].isna().any().any():
            raise ValueError('Existen etiquetas vacías.')
        return tabla, None
    except (OSError, ValueError) as exc:
        return None, str(exc)


def evaluar_prueba(tabla):
    y = (tabla['clase'] == 'patológica').astype(int)
    yp = (tabla['prediccion'] == 'patológica').astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0,1]).ravel()
    return {'Sensibilidad': tp/(tp+fn) if tp+fn else np.nan,
            'Especificidad': tn/(tn+fp) if tn+fp else np.nan,
            'Exactitud': (tp+tn)/len(tabla),
            'Precisión positiva': tp/(tp+fp) if tp+fp else np.nan}, (tn,fp,fn,tp)

modelo, error_modelo = cargar_modelo()
if error_modelo:
    st.error(error_modelo)
    st.stop()

with st.sidebar:
    st.header('Navegación')
    opcion = st.radio('Sección', ['Clasificación','Procesamiento','Descriptores','Evaluación'])
    st.divider()
    st.caption(f'Modelo cargado: {len(modelo["reglas"])} reglas')
    st.caption('Procesamiento diseñado y evaluado sobre imágenes de 224 × 224 píxeles.')

subido = st.file_uploader('Cargar imagen de frotis (JPG o PNG)', type=['jpg','jpeg','png'])
if opcion == 'Evaluación':
    st.subheader('Desempeño sobre el conjunto de prueba')
    tabla, err = datos_prueba()
    if err:
        st.warning(err)
    else:
        metricas, (tn,fp,fn,tp) = evaluar_prueba(tabla)
        cols = st.columns(4)
        for col,(nombre,valor) in zip(cols,metricas.items()):
            col.metric(nombre, f'{100*valor:.1f} %')
        st.markdown('**Matriz de confusión** · Filas: clase real; columnas: clase predicha')
        cm = pd.DataFrame([[tn,fp],[fn,tp]], index=['Real: no patológica','Real: patológica'],
                          columns=['Pred.: no patológica','Pred.: patológica'])
        st.dataframe(cm, use_container_width=True)
        st.caption(f'{len(tabla)} imágenes de prueba. Partición por imagen (no por paciente); las métricas no corresponden a la imagen cargada.')
        st.markdown('**Interpretación:** un falso negativo es una imagen patológica clasificada como no patológica; un falso positivo es una imagen no patológica clasificada como patológica.')
    st.info('Estas métricas se calcularon a partir de las predicciones exportadas por el Módulo 4 y no cambian al cargar imágenes nuevas.')
    st.stop()

if subido is None:
    st.info('Cargá una imagen para habilitar la clasificación, la visualización y la exportación CSV.')
    st.stop()

try:
    rgb = leer_imagen(subido.getvalue())
except (UnidentifiedImageError, OSError, ValueError) as exc:
    st.error(f'No se pudo abrir la imagen: {exc}')
    st.stop()

if rgb.shape[:2] != (224,224):
    st.error(f'La imagen tiene dimensiones {rgb.shape[1]} × {rgb.shape[0]} píxeles. El pipeline original se evaluó para 224 × 224. No se redimensiona automáticamente para evitar alterar los descriptores y los umbrales.')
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
    st.warning('No se emite clasificación porque hay descriptores inválidos: '+', '.join(no_finitos))
    st.stop()

pred, votos, detalle = votar(desc, modelo['reglas'])
etiqueta = 'Patológica' if pred else 'No patológica'

if opcion == 'Clasificación':
    st.subheader('Resultado del análisis')
    izquierda,derecha = st.columns([1,1])
    with izquierda:
        st.image(rgb, caption='Imagen original', use_container_width=True)
    with derecha:
        st.metric('Clasificación mediante votación mayoritaria', etiqueta)
        st.metric('Votos por la clase patológica', f'{votos}/{len(modelo["reglas"])}')
        st.metric('Núcleos detectados', int(nucleos.max()))
        st.metric('Fracción nuclear', f'{100*float(desc["frac_nuclear"]):.2f} %')
        st.caption('La cantidad de votos no representa una probabilidad de enfermedad.')
    st.markdown('**Detalle de las reglas aplicadas**')
    st.dataframe(detalle.drop(columns='_voto'), hide_index=True, use_container_width=True)

elif opcion == 'Procesamiento':
    st.subheader('Etapas del procesamiento')
    mascara = (nucleos > 0).astype(np.uint8)
    overlay = rgb.copy()
    contornos,_ = cv2.findContours(mascara,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay,contornos,-1,(0,255,0),1)
    cols=st.columns(2)
    cols[0].image(rgb, caption='1. Imagen original (RGB)', use_container_width=True)
    cols[1].image(corregida, caption='2. Corrección de iluminación en V', use_container_width=True)
    cols=st.columns(2)
    cols[0].image((mascara*255), caption='3. Máscara nuclear obtenida con k-means en Lab', clamp=True, use_container_width=True)
    cols[1].image(overlay, caption='4. Contornos de núcleos sobre la imagen original', use_container_width=True)
    st.write(f'Núcleos detectados: **{int(nucleos.max())}** · Fracción nuclear: **{100*desc["frac_nuclear"]:.2f} %**')
    st.caption('Los núcleos contiguos pueden identificarse como una única componente. No se utilizan máscaras de referencia del dataset.')

elif opcion == 'Descriptores':
    st.subheader('Descriptores calculados')
    grupos = {'Forma':['area','perimetro','circularidad','excentricidad','solidez','n_nucleos','frac_nuclear'],
              'Color':['H_media','H_desvio','S_media','S_desvio','a_media','a_desvio','b_media','b_desvio','S_rel'],
              'Textura':[k for k in FEATURES if k.startswith(('glcm_','lbp_'))]}
    for nombre,cols in grupos.items():
        with st.expander(nombre,expanded=nombre=='Forma'):
            st.dataframe(pd.DataFrame({'Descriptor':cols,'Valor':[desc[k] for k in cols]}),hide_index=True,use_container_width=True)
    st.markdown('**Reglas finales del clasificador**')
    st.dataframe(detalle.drop(columns='_voto'),hide_index=True,use_container_width=True)
    st.caption('Regla original del Módulo 4: signo × descriptor ≥ umbral. Una mayoría de votos define la clase patológica.')

st.divider()
st.subheader('Exportar resultado en CSV')
registro = {'archivo': subido.name, 'clasificacion': etiqueta.lower(),
            'votos_patologica': votos, 'n_reglas': len(modelo['reglas'])}
registro.update({k: float(desc[k]) for k in FEATURES})
for row in detalle.to_dict('records'):
    registro['voto_'+row['Descriptor']] = row['_voto']
csv = pd.DataFrame([registro]).to_csv(index=False).encode('utf-8-sig')
st.download_button('Descargar CSV del análisis', data=csv, file_name='resultado_frotis.csv', mime='text/csv')
st.caption('El CSV incluye todos los descriptores, los votos individuales y la clasificación de esta imagen.')
