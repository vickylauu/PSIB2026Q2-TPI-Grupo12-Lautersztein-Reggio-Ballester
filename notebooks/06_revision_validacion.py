# %% [markdown]
# # TPI · Módulo 6 — Revisión de la validación (correcciones de la devolución)
#
# La devolución marcó cuatro problemas de la evaluación del Módulo 4. Este notebook responde a cada uno
# **sin cambiar el clasificador**: se usa la misma receta (5 reglas ROC con umbral de Youden, límite de
# correlación 0,8, votación) para que cualquier cambio en las cifras se deba sólo a cómo se valida.
#
# | Corrección | Qué se hace acá |
# |---|---|
# | Faltan intervalos de confianza | IC 95 % de Wilson para el resultado original y por subtipo (§1) |
# | Partición por imagen, no por paciente | Se reconstruyen pseudo-pacientes con la numeración + firma de tinción y se re-evalúa agrupando (§2–3) |
# | Posible confusión clase–lote de tinción | Cuánto predice la tinción sola, normalización de Reinhard y evaluación sin Pro-B (§4) |
# | Validación de la segmentación sin GT manual | Muestra de 40 imágenes para anotar a mano y código que calcula el Dice (§5) |

# %%
import sys
if 'google.colab' in sys.modules:
    !pip -q install kagglehub git+https://github.com/vickylauu/PSIB2026Q2-TPI-Grupo12-Lautersztein-Reggio-Ballester.git
else:
    sys.path.insert(0, '..')

from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
from sklearn.model_selection import train_test_split, StratifiedKFold, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from tpi.datos import cargar_indice, leer
from tpi.tabla import construir_tabla
from tpi.descriptores import FEATURES
from tpi.clasificacion import evaluar_descriptores, elegir_features, ajustar_reglas, predecir_votacion, tabla_con_ic, ic_wilson, reglas_cv
from tpi.validacion import FIRMA, firma_tincion, distancias_vecinas, pseudo_pacientes, grupos_por_bloques, bootstrap_ic, sensibilidad, especificidad

SEMILLA, N_REGLAS, LIMITE_CORR, MODO = 42, 5, 0.8, 'youden'     # configuración elegida en el Módulo 4
org = cargar_indice()

# %% [markdown]
# ## 0. Tabla de trabajo
# Por imagen: los 28 descriptores (mismo pipeline de los Módulos 1–3), la **firma de tinción** (L\*, a\*, b\*
# medianos del fondo y del núcleo) y los mismos descriptores recalculados después de **normalizar la tinción**
# (Reinhard, con la media de todo el dataset como referencia: no usa etiquetas). Tarda unos minutos; queda
# guardada en `tabla_descriptores.csv`, que reutiliza el Módulo 7. *Implementación:* `tpi/tabla.py`.

# %%
tabla = construir_tabla(org)
NORM = [f'{c}_norm' for c in FEATURES]
print(f'{len(tabla)} imágenes · faltantes en descriptores: {tabla[FEATURES].isna().any(axis=1).sum()}')

# %% [markdown]
# ## 1. Intervalos de confianza del resultado original
# Se repite exactamente la partición 70/30 del Módulo 4 (misma semilla, mismo orden) y se reajustan las reglas
# en el 70 %. Si la reorganización del código en `tpi/` no cambió nada, tienen que salir las mismas cifras
# (sensibilidad 0,937 y especificidad 0,781). El IC de **Wilson** se prefiere al de Wald porque la
# sensibilidad está cerca de 1, donde el de Wald se sale de [0, 1] y queda mal centrado.

# %%
datos = tabla.dropna(subset=FEATURES).reset_index(drop=True)
ajuste, prueba = train_test_split(datos, test_size=0.30, stratify=datos.y, random_state=SEMILLA)
reglas = ajustar_reglas(ajuste, elegir_features(ajuste, evaluar_descriptores(ajuste, FEATURES), N_REGLAS, LIMITE_CORR), MODO)
pred = predecir_votacion(prueba, reglas)
print('Reglas:', [r['descriptor'] for r in reglas])
display(tabla_con_ic(prueba.y.to_numpy(), pred).round(3))

por_subtipo = pd.DataFrame([dict(subtipo=st, metrica='especificidad' if st == 'Benign' else 'sensibilidad',
                                 aciertos=int((pred[m] == prueba.y.to_numpy()[m]).sum()), n=int(m.sum()))
                            for st in sorted(prueba.subtipo.unique()) for m in [(prueba.subtipo == st).to_numpy()]])
por_subtipo['valor'] = por_subtipo.aciertos / por_subtipo.n
por_subtipo[['ic_inf', 'ic_sup']] = [ic_wilson(a, n) for a, n in zip(por_subtipo.aciertos, por_subtipo.n)]
por_subtipo.round(3)

# %% [markdown]
# ## 2. ¿Las imágenes con números consecutivos vienen del mismo paciente?
# El dataset no trae el paciente, pero tiene 89 pacientes y 3256 imágenes (~37 por paciente), numeradas en
# forma correlativa dentro de cada subtipo. Si cada paciente aporta un bloque de números seguidos, dos
# imágenes consecutivas deberían tener una tinción mucho más parecida que dos imágenes al azar.

# %%
dist = distancias_vecinas(tabla)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw=dict(width_ratios=[1, 2]))
dist.boxplot('d', by=['tipo'], ax=ax[0], showfliers=False); ax[0].set(title='Distancia de firma de tinción', xlabel='', ylabel='distancia (z)')
g = tabla[tabla.subtipo == 'Early'].sort_values('numero')
ax[1].plot(g.numero, g.L_fondo, lw=0.8); ax[1].set(title='Early: L* del fondo a lo largo de la numeración', xlabel='número de archivo', ylabel='L* fondo')
plt.suptitle(''); plt.tight_layout()
a, b = dist[dist.tipo == 'consecutivas'].d, dist[dist.tipo == 'al azar'].d
print(f'Mediana consecutivas = {a.median():.2f} · al azar = {b.median():.2f} · Mann-Whitney p = {mannwhitneyu(a, b).pvalue:.1e}')

# %% [markdown]
# **Pseudo-pacientes.** Se recorre la numeración de cada subtipo y se corta un bloque cuando la firma de
# tinción salta más que un umbral η (la misma lógica que la segmentación adaptativa del EEG). η no se fija
# a ojo: se elige el cuantil de los saltos que deja **89 bloques en total**, la cantidad real de pacientes.
# Como análisis de sensibilidad se prueban también bloques fijos de 37 números.

# %%
tabla['grupo'], q89 = pseudo_pacientes(tabla, n=89)
tabla['grupo_fijo'] = grupos_por_bloques(tabla, 37)
print(f'Cuantil elegido: {q89:.3f} → {tabla.grupo.nunique()} pseudo-pacientes')
tabla.groupby('subtipo').agg(imagenes=('archivo', 'size'), pseudo_pacientes=('grupo', 'nunique'), bloques_fijos=('grupo_fijo', 'nunique'))

# %% [markdown]
# ## 3. Misma receta, partición por imagen vs. por pseudo-paciente
# Validación cruzada de 5 particiones con la receta completa del Módulo 4 **dentro** de cada partición
# (selección por FDR, descorrelación, umbrales ROC): la partición de prueba nunca participa del ajuste.
# Se compara `StratifiedKFold` (por imagen, como el TP) con `StratifiedGroupKFold` (todas las imágenes de un
# pseudo-paciente quedan del mismo lado). La diferencia entre ambas es el **optimismo** que introducía
# partir por imagen. Los IC se calculan con bootstrap de pseudo-pacientes.

# %%
def receta_cv(datos, cols, cv, grupos=None):
    """Predicción fuera de partición de la receta del Módulo 4 (implementación: `tpi.clasificacion.reglas_cv`)."""
    return reglas_cv(datos, cols, cv, grupos, N_REGLAS, LIMITE_CORR, MODO)[1]

def resumir(nombre, y, pred, grupos):
    fila = dict(validacion=nombre)
    for m, f in [('sensibilidad', sensibilidad), ('especificidad', especificidad)]:
        lo, hi = bootstrap_ic(y, pred, grupos, f)
        fila[m] = f'{f(y, pred):.3f} [{lo:.3f}–{hi:.3f}]'
    return fila

datos = tabla.dropna(subset=FEATURES + NORM).reset_index(drop=True)
y, grupos = datos.y.to_numpy(), datos.grupo.to_numpy()
por_imagen = StratifiedKFold(5, shuffle=True, random_state=SEMILLA)
por_paciente = StratifiedGroupKFold(5, shuffle=True, random_state=SEMILLA)
preds = {'por imagen (como el TP)': receta_cv(datos, FEATURES, por_imagen),
         'por pseudo-paciente': receta_cv(datos, FEATURES, por_paciente, grupos),
         'por bloques fijos de 37': receta_cv(datos, FEATURES, por_paciente, datos.grupo_fijo)}
pd.DataFrame([resumir(k, y, p, grupos) for k, p in preds.items()])

# %% [markdown]
# ## 4. ¿La clase está confundida con la tinción?
# **4.1 La tinción sola.** Si un modelo que sólo ve la firma de tinción (6 números de color de fondo y núcleo,
# nada de forma ni textura) distingue patológica de no patológica, una parte de lo que "aprenden" los
# clasificadores puede ser el lote de tinción y no la célula. Se usa una regresión logística, el modelo más
# simple posible, con validación agrupada.

# %%
modelo_firma = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
p_firma = cross_val_predict(modelo_firma, datos[FIRMA], y, groups=grupos, cv=por_paciente, method='predict_proba')[:, 1]
print(f'AUC de la firma de tinción sola (agrupado): {roc_auc_score(y, p_firma):.3f}')
datos.groupby('subtipo')[FIRMA].median().round(1)

# %% [markdown]
# **4.2 Normalizando la tinción.** Se repite la receta con los descriptores calculados sobre imágenes
# normalizadas (Reinhard). Si el desempeño se mantiene, las reglas no dependían del lote de tinción; si cae,
# sí dependían. **4.3 Sin Pro-B.** Pro-B es el subtipo más pálido: se evalúa también la sensibilidad por
# subtipo y el desempeño benigno vs. Early + Pre, sin Pro-B.

# %%
preds['pseudo-paciente + Reinhard'] = receta_cv(datos, NORM, por_paciente, grupos)
sin_pro = datos[datos.subtipo != 'Pro'].reset_index(drop=True)
p_sin_pro = receta_cv(sin_pro, FEATURES, por_paciente, sin_pro.grupo.to_numpy())
filas = [resumir(k, y, preds[k], grupos) for k in ['por pseudo-paciente', 'pseudo-paciente + Reinhard']]
filas.append(resumir('pseudo-paciente, sin Pro-B', sin_pro.y.to_numpy(), p_sin_pro, sin_pro.grupo.to_numpy()))
display(pd.DataFrame(filas))
pd.DataFrame({k: pd.Series(p == y).groupby(datos.subtipo).mean() for k, p in preds.items()}).round(3)

# %% [markdown]
# ## 5. Segmentación contra una referencia manual
# La segmentación sólo se había comparado con la referencia automática del dataset (que además falla en
# Pro-B). Para validarla de verdad hace falta una referencia **manual**. Se sortearon 40 imágenes (10 por
# subtipo, `gt_manual/lista.csv`) y se repartieron entre las tres integrantes. Cada una dibujó a mano el contorno
# de cada núcleo como un polígono en makesense.ai, con un criterio común (cromatina violeta de todos los núcleos
# leucocitarios, sin citoplasma, eritrocitos, plaquetas ni marca de agua). `gt_manual/coco_a_mascaras.py`
# convierte las anotaciones exportadas (`gt_manual/anotaciones/*.json`, formato COCO) en máscaras PNG binarias
# en `gt_manual/mascaras/`. Esta celda calcula el Dice de nuestra segmentación (*k*-means), del Otsu dentro de la
# célula (método inicial) y de la segmentación que trae el dataset contra esas máscaras.

# %%
from tpi.preprocesamiento import preprocesar
from tpi.segmentacion import segmentar_componentes, mascara_celula, segmentar_hsv, dice
import cv2
lista = org.groupby('subtipo', group_keys=False).sample(10, random_state=SEMILLA)[['subtipo', 'archivo', 'ruta', 'ruta_seg']]
carpeta = Path('gt_manual/mascaras'); carpeta.mkdir(parents=True, exist_ok=True)
lista[['subtipo', 'archivo']].to_csv('gt_manual/lista.csv', index=False)
filas = []
for r in lista.itertuples():
    m = carpeta / r.archivo.replace('.jpg', '.png')
    if m.exists():
        gt = cv2.imread(str(m), cv2.IMREAD_GRAYSCALE) > 127
        rgb = preprocesar(leer(r.ruta))
        roi = mascara_celula(r.ruta_seg)
        filas.append(dict(subtipo=r.subtipo, dice_nuestra=dice(segmentar_componentes(rgb)[0] > 0, gt),
                          dice_otsu_roi=dice(segmentar_hsv(rgb, roi), gt) if roi.sum() > 10 else 0.0,
                          dice_ref_dataset=dice(roi, gt)))
print(f'Máscaras manuales encontradas: {len(filas)} de {len(lista)}')
dice_manual = pd.DataFrame(filas)
display(dice_manual.groupby('subtipo').agg(['mean', 'std']).round(2))
dice_manual.drop(columns='subtipo').agg(['mean', 'std']).round(3)

# %% [markdown]
# ## 6. Conclusiones del módulo (dataset completo, 3256 imágenes)
# - **El resultado original se reproduce exacto** (sensibilidad 0,937, especificidad 0,781): mover el código a
#   `tpi/` no cambió nada. Con IC de Wilson: sensibilidad 0,937 [0,918–0,952] y especificidad 0,781
#   [0,709–0,840]. La especificidad es la cifra más incierta porque se estima con sólo 151 imágenes benignas.
# - **Las imágenes consecutivas vienen del mismo frotis.** La firma de tinción de dos imágenes con número
#   consecutivo se parece mucho más que la de dos al azar del mismo subtipo (mediana 0,96 vs. 1,54; p ≈ 10⁻⁹⁴).
#   Eso permite estimar **89 pseudo-pacientes**. Es una aproximación y no coincide exactamente con los pacientes
#   reales: el dataset tiene 25 pacientes benignos y 64 con LLA, y acá quedan 14 grupos benignos (varios
#   pacientes juntos en un mismo grupo). Juntar pacientes no genera fuga (solo hace la validación más exigente);
#   lo que sí la generaría es partir un paciente en dos grupos, y eso no se puede descartar sin el identificador
#   real. Por eso se informa como estimación, con esta limitación.
# - **Partir por imagen inflaba la sensibilidad unos 3 puntos** (0,938 → 0,910); la especificidad casi no cambia
#   (0,772 → 0,774). Con bloques fijos de 37 el resultado es parecido al de partir por imagen: los bloques fijos
#   cortan pacientes por la mitad, así que no alcanzan a separarlos.
# - **Hay confusión entre la clase y la tinción.** La firma de tinción sola, sin mirar la célula, separa las
#   clases con AUC 0,87. Al normalizar la tinción (Reinhard), la sensibilidad de las reglas cae de 0,91 a 0,78 y,
#   sobre todo, la de **Pro-B cae de 0,89 a 0,55**: las reglas detectaban Pro-B en buena parte porque es pálido.
#   Este es el principal límite del clasificador del TP, y el punto de partida del mejoramiento (Módulo 7).
# - **Segmentación:** contra la referencia manual de 40 imágenes, el *k*-means alcanza un Dice medio de
#   0,82 ± 0,09, frente a 0,52 ± 0,30 del Otsu dentro de la célula (método inicial) y 0,63 ± 0,27 de la
#   segmentación del dataset. En Pro-B la diferencia es máxima: 0,87 contra 0,23. Las máscaras las dibujaron las
#   integrantes (no un especialista en hematología) y cada imagen tiene una sola anotadora.
