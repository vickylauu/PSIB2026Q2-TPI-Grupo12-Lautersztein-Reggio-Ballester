# PSIB2026Q2 · TPI · Grupo 12

**Detección de leucemia linfoblástica aguda (LLA) en imágenes de frotis de sangre periférica**

16.63 Procesamiento de Señales e Imágenes Biomédicas · ITBA · 2026 Q2

Integrantes: Victoria Lautersztein (62437), María Reggio (62303), Rosario Ballester (62648)

---

## Descripción

Pipeline de procesamiento de imágenes + aprendizaje automático que:

1. corrige la iluminación de cada imagen (mejoramiento: cierre morfológico, misma idea que el *rolling ball*),
2. segmenta los núcleos de los leucocitos (*k*-means en el plano a\*b\*),
3. extrae 28 descriptores de forma, color y textura (GLCM, LBP) de esos núcleos, y
4. clasifica la imagen como **patológica (LLA)** o **no patológica**.

Durante la cursada (Módulos 1–4) el clasificador eran 5 reglas de umbral con votación. Para el final se corrigió
la validación (Módulo 6: partición por pseudo-paciente, IC, análisis de la tinción) y se reemplazó el
clasificador por modelos de aprendizaje automático (Módulo 7: regresión logística, SVM, Random Forest,
descriptores wavelet y una ResNet18 preentrenada con mapas de activación).

**Resultado (validación cruzada de 5 particiones agrupadas por pseudo-paciente, 3.256 imágenes, IC 95 % por
bootstrap de pacientes):**

| Modelo | AUC | Sensibilidad | Especificidad |
|---|:---:|:---:|:---:|
| Reglas ROC + votación (TP de la cursada) | 0,922 [0,886–0,946] | 0,910 [0,865–0,936] | 0,774 [0,696–0,815] |
| **SVM (RBF) sobre los 28 descriptores** | **0,997 [0,995–0,999]** | **0,975 [0,951–0,989]** | **0,974 [0,960–0,988]** |
| ResNet18 preentrenada + PCA + reg. logística | 0,983 [0,972–0,994] | 0,936 [0,893–0,962] | 0,958 [0,918–0,984] |

Todas las imágenes provienen de un único laboratorio y el paciente se reconstruyó de forma aproximada: no es una
validación clínica (ver [Limitaciones](#limitaciones)).

## Pipeline

```
 imagen RGB (224×224)
        │
        ▼
 ┌──────────────────────────┐
 │ Módulo 1 · Preprocesam.  │  corrección de iluminación en V (cierre morfológico)
 └──────────────────────────┘
        │  preprocesar()
        ▼
 ┌──────────────────────────┐
 │ Módulo 2 · Segmentación  │  k-means (k = 3) en (a*, b*) sobre toda la imagen
 └──────────────────────────┘
        │  máscara de núcleos
        ▼
 ┌──────────────────────────┐
 │ Módulo 3 · Descriptores  │  28 descriptores: forma, color, textura (GLCM/LBP)
 └──────────────────────────┘
        │  modulo3_descriptores.csv
        ▼
 ┌──────────────────────────┐
 │ Módulo 4 · Clasificación │  cursada: 5 reglas de umbral (ROC/Youden) + votación mayoritaria
 │ Módulo 7 · Mejoramiento  │  final: SVM (RBF) sobre los 28 descriptores; comparado con LR, RF y ResNet18
 └──────────────────────────┘
        │  validación agrupada por pseudo-paciente (Módulo 6)
        ▼
  patológica / no patológica
```

## Datos

*Acute Lymphoblastic Leukemia (ALL) Image Dataset* (Aria et al., 2021, Kaggle, doi:10.34740/kaggle/dsv/2175623): **3.256 imágenes JPG de 224 × 224 px** de 89 pacientes, con su segmentación de referencia.

| Subtipo | Clase del proyecto | Imágenes |
|---|---|---:|
| Benign | no patológica | 504 (15,5 %) |
| Early Pre-B | patológica | 985 |
| Pre-B | patológica | 963 |
| Pro-B | patológica | 804 |

Los datos **no se incluyen en el repositorio**. Los notebooks 01–03 los descargan automáticamente con `kagglehub` (si pide credenciales, configurar el `kaggle.json` de una cuenta de Kaggle).

---

## Módulos

### Módulo 1 · Contextualización y preprocesamiento
`notebooks/01_contextualizacion_preprocesamiento.ipynb`

- **Caracteriza el dataset:** resolución y formato, ejemplos por subtipo, histogramas RGB/HSV por clase, uniformidad de la iluminación (campo de iluminación del canal V: coeficiente de variación y cociente centro/borde) y variabilidad de la tinción (medias de H, S, a\*, b\* por subtipo).
- **Compara tres correcciones de iluminación**, todas aplicadas **sólo sobre V** (H y S quedan intactos para no alterar el color de la tinción):

  | Método | Qué hace |
  |---|---|
  | `gauss` | estima el campo con un gaussiano de escala amplia y normaliza V / campo |
  | `cierre` | estima el campo con un cierre morfológico (borra las células, deja el fondo) y normaliza V / campo |
  | `clahe` | ecualización adaptativa de histograma con límite de contraste |

- Las evalúa con tres métricas (dispersión del fondo, contraste núcleo–fondo en gris y detalle nuclear) sobre una muestra estratificada de 300 imágenes y sobre las imágenes con iluminación menos uniforme, y hace un **análisis de sensibilidad** de los parámetros de cada método.

**Hallazgos clave**
- Desbalance marcado: 15,5 % benignas vs. 84,5 % patológicas.
- Muchas imágenes tienen una marca de agua o barra de escala en la esquina inferior derecha.
- **El núcleo no se distingue en V** (V = máx(R, G, B), y el violeta del núcleo tiene el azul alto): se separa por **saturación y tono**. Esto orienta la segmentación del Módulo 2.
- Pro-B está teñido notablemente más pálido que los demás subtipos.

**Decisión:** corrección por **cierre morfológico** (`preprocesar(rgb, 'cierre')`): reduce la dispersión del fondo sin perder contraste ni detalle nuclear.

**Salidas:** `modulo1_descriptores_globales.csv`, `modulo1_barrido_parametros.csv`.

---

### Módulo 2 · Segmentación de núcleos
`notebooks/02_segmentacion.ipynb`

- **Secciones 1–4 (segmentación dentro de la referencia del dataset):** usa la segmentación de referencia como región de interés y compara dos métodos:
  1. **Otsu sobre S** (saturación) + apertura morfológica + descarte de componentes chicas.
  2. ***k*-means (k = 2) en el plano (a\*, b\*)** de CIE Lab; el cluster de mayor croma es el núcleo.

  Mide concordancia entre ambos (Dice), área relativa del núcleo y tiempo de cómputo. Concuerdan muy bien en Benign, Early y Pre (Dice ≈ 0,95–0,98), pero **mal en Pro-B** (Dice 0,63 ± 0,43).

- **Sección 5 (segmentación sin la referencia):** la referencia del dataset **falla en Pro-B** (vacía en el 18 % de las imágenes) y además no va a estar disponible en casos nuevos. Se prueban dos métodos sobre la imagen completa, con relleno de huecos y descarte de la esquina con marca de agua:
  1. **Otsu sobre S global**: sobre-segmenta, marca también glóbulos rojos.
  2. ***k*-means global (k = 3)** en (a\*, b\*): núcleo / glóbulos rojos + citoplasma / fondo.

  | | Benign | Early | Pre | Pro |
  |---|---|---|---|---|
  | Dice vs. con referencia — Otsu S global | 0,69 | 0,84 | 0,74 | 0,22 |
  | Dice vs. con referencia — *k*-means global | **0,72** | **0,91** | **0,82** | 0,29 |
  | % imágenes sin núcleo — con referencia | 0 | 0 | 0 | 30 % |
  | % imágenes sin núcleo — *k*-means global | 0 | 0 | 0 | **0 %** |

**Decisión:** ***k*-means global (k = 3) en (a\*, b\*)** (`segmentar(rgb, metodo='kmeans_global')`). Separa los núcleos de los eritrocitos, no depende de la referencia y recupera los núcleos de Pro-B.

**Salidas:** `modulo2_comparacion_segmentacion.csv`.

---

### Módulo 3 · Extracción de descriptores
`notebooks/03_descriptores.ipynb`

1. **Diagnóstico de la referencia del dataset:** en Pro-B ocupa una mediana de 1,1 % de la imagen (vs. 8–21 % en el resto) y está vacía en 146 imágenes. Justifica la segmentación sin referencia del Módulo 2.
2. **Intento de segmentar la célula completa** (núcleo + citoplasma) para medir la relación núcleo/citoplasma, haciendo crecer cada núcleo sobre los píxeles teñidos dentro de un anillo proporcional a su radio. **No cumple el criterio de aceptación fijado de antemano** (Dice ≥ 0,70 y Spearman ≥ 0,6): la referencia del dataset marca prácticamente sólo el núcleo, así que no hay contra qué validar el citoplasma. **Se descarta** la relación núcleo/citoplasma y se usan `n_nucleos` y `frac_nuclear` en su lugar.
3. **Calcula 28 descriptores por imagen** (forma: mediana por núcleo, excluyendo los que tocan el borde):

   | Grupo | Descriptores |
   |---|---|
   | **Forma** (7) | `area`, `perimetro`, `circularidad`, `excentricidad`, `solidez`, `n_nucleos`, `frac_nuclear` |
   | **Color** (9) | `H_media`, `H_desvio` (estadística circular), `S_media`, `S_desvio`, `a_media`, `a_desvio`, `b_media`, `b_desvio`, `S_rel` (saturación del núcleo / saturación del resto teñido de la misma imagen) |
   | **Textura GLCM** (8) | `glcm_contraste`, `glcm_homogeneidad`, `glcm_energia`, `glcm_correlacion`, cada uno a distancia *d* = 1 y *d* = 3 (32 niveles, 4 direcciones promediadas, gris normalizado por los percentiles del propio núcleo) |
   | **Textura LBP** (4) | `lbp_entropia`, `lbp_plano`, `lbp_borde`, `lbp_no_uniforme` |

4. **Experimento de compresión JPEG:** recomprime una muestra estratificada (25 imágenes por subtipo) con calidades 95, 75, 50, 25 y 10 y pasa cada versión por el pipeline completo. Mide tasa de compresión, PSNR, SSIM, Dice de la segmentación y cambio relativo de los descriptores.
5. **Control de integridad** de la tabla final (una fila por imagen, sin duplicados, sin faltantes ni infinitos) antes de exportarla.

La semilla de *k*-means está fija (42), así que el notebook es reproducible.

**Hallazgos clave**
- **Área:** núcleos más grandes en las patológicas (~430 vs. ~350 px²).
- **Circularidad y solidez:** al revés de lo esperado (menores en las benignas), probablemente por la presencia de otros leucocitos de núcleo lobulado.
- **Las medias de color reflejan el lote de tinción (Pro-B), no la biología**, así que no se proponen para clasificar. Los **desvíos de color** y `S_rel` sí diferencian las clases: las benignas tienen núcleos más heterogéneos, coherente con cromatina condensada en grumos.
- **GLCM:** las benignas tienen más contraste y mucha menos correlación entre vecinos (d = 3: ≈ 0,18 vs. ≈ 0,35).
- **LBP (R = 1) prácticamente no distingue** entre clases.
- **JPEG:** forma y color se mantienen estables hasta calidad ~50–75 (cambios < 5 %); la textura GLCM es lo más afectado. Recomendación: no recomprimir (o calidad ≥ 95) si se usan descriptores de textura.

**Salida:** `modulo3_descriptores.csv` (3.256 filas × 28 descriptores + `archivo`, `subtipo`, `clase`). **Es la entrada del Módulo 4.**

### Módulo 3b · Reconstrucción tomográfica (simulación)
`notebooks/03b_reconstruccion.ipynb`

**Fuera del algoritmo final** (la devolución señaló que reconstruir cada canal RGB no tiene sentido físico; se conserva sólo como prueba de robustez, como la compresión JPEG). Como los frotis no se adquieren por proyecciones, la etapa de reconstrucción se evalúa con una **simulación**: a cada canal RGB se le calcula la transformada de Radon (sinograma), se reconstruye con **SBP** (retroproyección simple), **FBP** (filtro rampa) y **SART** (2 iteraciones, λ = 0,15) usando 180, 90, 45 y 18 proyecciones, y la imagen reconstruida (con calibración lineal de intensidad) pasa por el pipeline completo del Módulo 3. Mide PSNR, SSIM, Dice de núcleos y cambio relativo de los descriptores clave, sobre 32 imágenes (8 por subtipo). No genera archivos que usen otros módulos.

**Hallazgos clave**
- **SBP** deja la imagen borrosa con cualquier cantidad de proyecciones y destruye la segmentación (Dice ≈ 0,16).
- **FBP con 180 proyecciones** es casi transparente para forma y color (Dice 0,985, cambios ~1–2 %); con menos proyecciones aparecen rayas y todo se degrada (Dice 0,43 con 18).
- **SART** (2 iteraciones) no supera a FBP con muestreo completo; con pocas proyecciones altera menos la forma y el color, pero suaviza más la textura.
- **La textura GLCM es lo más sensible** (cambio de contraste ~34 % incluso con FBP y 180 proyecciones), igual que en el experimento de compresión.

---

### Módulo 4 · Clasificación y evaluación
`notebooks/04_clasificacion_evaluacion.ipynb`

1. Carga `modulo3_descriptores.csv` (en Colab lo pide para subir si no está) y lo divide **70 % ajuste (2.279) / 30 % prueba (977)**, estratificado por clase. **La prueba no se usa para nada hasta la evaluación final.**
2. **Análisis estadístico en ajuste:** prueba de Mann–Whitney bilateral para cada descriptor, corrección por FDR de Benjamini–Hochberg (α = 0,05) y AUC univariado. 22 de los 28 descriptores resultan significativos.
3. **Selección de descriptores:** ordena por AUC y descarta los redundantes (|Spearman| por encima de un límite).
4. **Reglas de umbral:** para cada descriptor elegido, una regla *patológica si valor ≥ umbral* (o ≤, según la dirección), con umbral por **índice de Youden** o por **sensibilidad objetivo** (0,90 / 0,95). La imagen es patológica si la mayoría de las reglas lo indica.
5. **Barrido con validación cruzada (3 particiones, sólo en ajuste)** sobre número de reglas (3, 5, 7), límite de redundancia (0,80, 0,90) y criterio de umbral. Se elige, entre las configuraciones con sensibilidad CV ≥ 0,90, la de mayor especificidad.
6. **Reajuste final** de las reglas con todo el conjunto de ajuste y **evaluación única sobre prueba**.

**Clasificador final** (5 reglas, umbral por Youden, límite de Spearman 0,80). Una imagen es **patológica si se cumplen al menos 3 de 5**:

| Descriptor | Regla → patológica | Interpretación |
|---|---|---|
| `b_desvio` | ≤ 9,28 | color del núcleo más homogéneo |
| `glcm_correlacion_d3` | ≥ 0,25 | gris que varía de forma gradual (cromatina fina) |
| `S_rel` | ≤ 2,76 | núcleo menos saturado respecto del resto de la imagen |
| `H_desvio` | ≤ 2,88 | tono del núcleo más homogéneo |
| `glcm_energia_d3` | ≤ 0,095 | textura menos ordenada |

**Desempeño en prueba:**

| | Predicho no patológica | Predicho patológica |
|---|---:|---:|
| **Real no patológica** | 118 (VN) | 33 (FP) |
| **Real patológica** | 52 (FN) | 774 (VP) |

Sensibilidad 0,937 · especificidad 0,781 · exactitud 0,913 · precisión positiva 0,959.

**Salidas:** `modulo4_particiones.csv`, `modulo4_estadistica_ajuste.csv`, `modulo4_barrido_ajuste.csv`, `modulo4_predicciones_prueba.csv` y **`modulo4_reglas_finales.json`** (descriptores, signos y umbrales del clasificador; para una imagen nueva basta con calcular los mismos descriptores y aplicar estas reglas, sin reentrenar).

---

### Módulo 6 · Revisión de la validación (correcciones)
`notebooks/06_revision_validacion.ipynb` (fuente: `06_revision_validacion.py`)

Responde a la devolución del TPI **sin cambiar el clasificador**, para que cualquier cambio en las cifras se deba
sólo a cómo se valida:

- **IC 95 % de Wilson** del resultado original: sensibilidad 0,937 [0,918–0,952] y especificidad 0,781
  [0,709–0,840] (se reproduce exacto tras mover el código a `tpi/`).
- **Pseudo-pacientes.** El dataset no trae el paciente. Las imágenes con número de archivo consecutivo tienen una
  tinción mucho más parecida que dos al azar (p ≈ 10⁻⁹⁴), así que se agrupan cortando la numeración donde la
  firma de tinción salta (como la segmentación adaptativa de EEG), con el umbral que deja 89 grupos (los
  pacientes reales).
- **Partir por imagen inflaba la sensibilidad** ~3 puntos (0,938 → 0,910 por pseudo-paciente).
- **Confusión clase–tinción:** la tinción sola predice la clase (AUC 0,87); con normalización de Reinhard la
  sensibilidad de las reglas para Pro-B cae de 0,89 a 0,55.
- **Referencia manual de segmentación:** 40 imágenes (10 por subtipo, `gt_manual/lista.csv`) con los núcleos
  dibujados a mano en makesense.ai (`gt_manual/anotaciones/`, convertidas a PNG con `gt_manual/coco_a_mascaras.py`).
  Dice del *k*-means 0,82 ± 0,09, contra 0,52 del Otsu inicial y 0,63 de la segmentación del dataset; en Pro-B,
  0,87 contra 0,23.

### Módulo 7 · Mejoramiento: aprendizaje automático
`notebooks/07_mejoramiento.ipynb` (fuente: `07_mejoramiento.py`)

Todos los modelos con las **mismas 5 particiones por pseudo-paciente**; hiperparámetros y umbral elegidos con
una validación cruzada **interna** (anidada), escalado y PCA dentro del `Pipeline`.

- **Modelos principales: SVM (RBF) sobre los 28 descriptores y ResNet18**; regresión logística y Random Forest
  como referencia. Combinar los descriptores es lo que más mejora (AUC 0,92 → 0,99). El **SVM** es el mejor
  (AUC 0,997; ΔAUC pareado vs. reglas +0,075 [+0,052, +0,111]).
- **Wavelet (DWT 2D, db2, 3 niveles):** energía de la cromatina por escala. No aporta (AUC univariado ≤ 0,53;
  el nivel 1 repite la GLCM). Se descarta.
- **Transfer learning:** ResNet18 preentrenada en ImageNet, congelada, como extractor (512 características) →
  PCA (95 % de la varianza) → regresión logística. AUC 0,983. Sin PCA da 0,989: el PCA conserva 323 de 512
  componentes y no mejora (la regularización ya controla la complejidad).
- **Explicabilidad y tinción:** CAM exacto de la cabeza lineal, que en esta arquitectura equivale a Grad-CAM
  (la red mira el núcleo en las benignas, pero no en las patológicas); importancia por permutación del SVM; y
  re-evaluación con tinción normalizada (referencia de Reinhard estimada sólo con el entrenamiento de cada
  partición): Reinhard redistribuye la información entre descriptores, el SVM conserva AUC 0,992 (Pro-B 0,95,
  contra 0,55 de las reglas en el Módulo 6) y la ResNet18 queda en 0,979. Partir por imagen o por paciente da
  casi lo mismo para el SVM (0,998 contra 0,997).

---

## Estructura del repositorio

```
tpi/                     Paquete con todo el pipeline (una sola copia de cada función; lo usan notebooks e interfaz)
  datos.py               carga del dataset (índice de imágenes, número correlativo, referencia)
  preprocesamiento.py    corrección de iluminación, CLAHE, normalización de tinción (Reinhard)
  segmentacion.py        k-means en (a*, b*), limpieza morfológica, Dice
  descriptores.py        28 descriptores de forma, color y textura; analizar() / pipeline()
  clasificacion.py       reglas ROC + votación, métricas, IC de Wilson, reglas_cv()
  validacion.py          firma de tinción, pseudo-pacientes, bootstrap por grupos
  mejoramiento.py        descriptores wavelet (DWT 2D), validación cruzada anidada y agrupada
  cnn.py                 ResNet18 preentrenada (extractor fijo), CAM   [requiere torch]
  tabla.py               tabla por imagen que comparten los Módulos 6 y 7
notebooks/
  01_contextualizacion_preprocesamiento.ipynb   Módulo 1: dataset y corrección de iluminación
  02_segmentacion.ipynb                         Módulo 2: segmentación de núcleos (k-means global en a*, b*)
  03_descriptores.ipynb                         Módulo 3: descriptores de forma, color y textura + compresión JPEG
  03b_reconstruccion.ipynb                      Módulo 3b: reconstrucción tomográfica simulada (fuera del algoritmo final)
  04_clasificacion_evaluacion.ipynb             Módulo 4: reglas de umbral, votación y evaluación
  05_interfaz.ipynb                             Lanza la interfaz (Streamlit) desde Colab
  06_revision_validacion.ipynb (+ .py)          Módulo 6: correcciones de la validación (pseudo-pacientes, IC, tinción)
  07_mejoramiento.ipynb (+ .py)                 Módulo 7: ML (LR, SVM, RF), wavelet, transfer learning (ResNet18) y CAM
interfaz/app.py                                 Interfaz: clasifica una imagen nueva con la SVM final (reglas del TP como referencia)
interfaz/entrenar_svm.py                        Genera los datos de entrenamiento y el umbral de la SVM de la interfaz
pyproject.toml · requirements.txt               Dependencias (el paquete se instala con pip install -e .)
```

Los `.py` de los Módulos 6 y 7 son la fuente legible (formato *percent*, se abren como notebook en VS Code o
con jupytext); los `.ipynb` son la misma versión ejecutada, con las salidas. Los CSV, NPZ y JSON generados no se
suben al repositorio (ver `.gitignore`), salvo los de `interfaz/`, que la app necesita para entrenar la SVM y
mostrar las reglas del TP sin pedir archivos.

## Instalación y ejecución

**Local:**

```bash
pip install -e ".[cnn]"          # paquete tpi + dependencias (el extra cnn agrega torch/torchvision)
pip install -r requirements.txt  # jupyter, matplotlib, kagglehub, streamlit
export TPI_DATASET=/ruta/al/dataset   # carpeta con Original/ y Segmented/ (si no se define, se descarga con kagglehub)
cd notebooks && jupyter lab
```

**Colab:** cada notebook detecta Colab e instala el paquete desde este repositorio en la primera celda; el dataset
se descarga con `kagglehub`.

**Orden:** 01 → 02 → 03 → 04 → 06 → 07 (03b y 05 son independientes). Dependencias entre notebooks: el 04 lee
`modulo3_descriptores.csv` (del 03); el 06 genera `tabla_descriptores.csv`, que reutiliza el 07 (si no existe,
el 07 la calcula). Todas las semillas están
fijas (42), así que los resultados son reproducibles.

## Limitaciones

- **Pacientes estimados, no reales:** el dataset no trae el identificador de paciente; los 89 pseudo-pacientes
  son una estimación por numeración y tinción. No coinciden exactamente (el dataset tiene 25 pacientes benignos y
  quedan 14 grupos benignos); juntar pacientes no genera fuga, partir uno sí, y eso no se puede descartar.
- **Un solo laboratorio:** todas las imágenes tienen la misma tinción y el mismo microscopio. Parte de la señal
  que usan los modelos es color del lote (Módulos 6 y 7); hace falta una validación externa.
- **Desbalance de clases** (15,5 % benignas): la especificidad es la cifra más incierta.
- **Referencia manual de la segmentación** dibujada por las integrantes (no por un especialista), con una sola
  anotadora por imagen: no se pudo medir la variabilidad entre observadoras.
- **Relación núcleo/citoplasma no medida** y núcleos que se tocan contados como uno.
- Las métricas son indicadores internos del trabajo, **no una estimación de rendimiento clínico**.

## Referencias

- Aria M, Ghaderzadeh M, Bashash D, et al. *Acute Lymphoblastic Leukemia (ALL) image dataset*. Kaggle, 2021. doi:10.34740/kaggle/dsv/2175623.
- Mann HB, Whitney DR. On a test of whether one of two random variables is stochastically larger than the other. *Ann Math Stat*. 1947;18(1):50–60.
- Benjamini Y, Hochberg Y. Controlling the false discovery rate. *J R Stat Soc B*. 1995;57(1):289–300.
- Youden WJ. Index for rating diagnostic tests. *Cancer*. 1950;3(1):32–35.
- Reinhard E, Ashikhmin M, Gooch B, Shirley P. Color transfer between images. *IEEE Comput Graph Appl*. 2001;21(5):34–41.
- Cortes C, Vapnik V. Support-vector networks. *Mach Learn*. 1995;20(3):273–297.
- Breiman L. Random forests. *Mach Learn*. 2001;45(1):5–32.
- Mallat SG. A theory for multiresolution signal decomposition: the wavelet representation. *IEEE Trans Pattern Anal Mach Intell*. 1989;11(7):674–693.
- He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. *CVPR*. 2016:770–778.
- Wightman R, Touvron H, Jégou H. ResNet strikes back: an improved training procedure in timm. arXiv:2110.00476, 2021.
- Zhou B, Khosla A, Lapedriza A, Oliva A, Torralba A. Learning deep features for discriminative localization. *CVPR*. 2016:2921–2929.
- Bussola N, Marcolini A, Maggio V, Jurman G, Furlanello C. AI slipping on tiles: data leakage in digital pathology. *ICPR Workshops*. 2021. doi:10.1007/978-3-030-68763-2_13.
