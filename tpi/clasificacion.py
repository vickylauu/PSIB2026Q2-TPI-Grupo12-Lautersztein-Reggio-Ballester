"""Módulo 4 · Reglas univariadas con umbral ROC + votación mayoritaria, y métricas con intervalos de confianza."""
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, norm, spearmanr
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, roc_auc_score, roc_curve
from statsmodels.stats.multitest import multipletests


def evaluar_descriptores(datos, columnas):
    """Mann-Whitney + AUC orientado por descriptor, con corrección FDR (Benjamini-Hochberg)."""
    y = datos['y'].to_numpy()
    filas = []
    for c in columnas:
        x = datos[c].to_numpy(dtype=float)
        _, p = mannwhitneyu(x[y == 1], x[y == 0], alternative='two-sided')
        auc = roc_auc_score(y, x)
        filas.append(dict(descriptor=c, p=p, auc_orientado=max(auc, 1 - auc), direccion=1 if auc >= 0.5 else -1,
                          mediana_benigna=float(np.median(x[y == 0])), mediana_patologica=float(np.median(x[y == 1]))))
    t = pd.DataFrame(filas)
    t['q_fdr'] = multipletests(t['p'], alpha=0.05, method='fdr_bh')[1]
    return t.sort_values(['q_fdr', 'auc_orientado'], ascending=[True, False]).reset_index(drop=True)


def elegir_features(datos, tabla, n, limite_corr):
    """Los n descriptores significativos de mayor AUC, salteando los muy correlacionados con uno ya elegido."""
    seleccion = []
    for c in tabla[tabla.q_fdr < 0.05].sort_values('auc_orientado', ascending=False)['descriptor']:
        if all(abs(spearmanr(datos[c], datos[prev]).statistic) < limite_corr for prev in seleccion):
            seleccion.append(c)
        if len(seleccion) == n:
            break
    return seleccion


def umbral_roc(y, x, modo):
    """Umbral por Youden, o el de máxima especificidad que alcance la sensibilidad pedida (0.90 / 0.95)."""
    fpr, tpr, thr = roc_curve(y, x, drop_intermediate=False)
    validos = np.isfinite(thr)
    if modo == 'youden':
        return float(thr[np.argmax(np.where(validos, tpr - fpr, -np.inf))])
    posibles = np.flatnonzero(validos & (tpr >= float(modo)))
    if not len(posibles):
        raise ValueError('No existe umbral que alcance la sensibilidad solicitada.')
    return float(thr[min(posibles, key=lambda i: (fpr[i], -tpr[i]))])


def ajustar_reglas(datos, seleccion, modo):
    """Una regla por descriptor: signo (dirección patológica) + umbral."""
    y = datos['y'].to_numpy()
    reglas = []
    for c in seleccion:
        x = datos[c].to_numpy(dtype=float)
        signo = 1 if roc_auc_score(y, x) >= 0.5 else -1
        reglas.append(dict(descriptor=c, signo=int(signo), umbral=umbral_roc(y, signo * x, modo)))
    return reglas


def votos(datos, reglas):
    """Matriz [imágenes × reglas] con el voto patológico de cada regla."""
    return np.column_stack([r['signo'] * datos[r['descriptor']].to_numpy(dtype=float) >= r['umbral'] for r in reglas])


def predecir_votacion(datos, reglas):
    """Patológica si vota a favor la mayoría (número impar de reglas: no hay empates)."""
    if len(reglas) == 0 or len(reglas) % 2 == 0:
        raise ValueError('La votación necesita un número impar y no nulo de reglas.')
    return (votos(datos, reglas).sum(axis=1) > len(reglas) // 2).astype(int)


def metricas(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(sensibilidad=tp / (tp + fn) if tp + fn else np.nan, especificidad=tn / (tn + fp) if tn + fp else np.nan,
                exactitud=accuracy_score(y, pred), precision_positiva=precision_score(y, pred, zero_division=0),
                f1=f1_score(y, pred, zero_division=0), TP=int(tp), TN=int(tn), FP=int(fp), FN=int(fn))


def ic_wilson(aciertos, n, nivel=0.95):
    """IC de Wilson para una proporción: mejor que el de Wald cuando p está cerca de 0 o 1 (sens. 0,94)."""
    if n == 0:
        return np.nan, np.nan
    z, p = norm.ppf(0.5 + nivel / 2), aciertos / n
    centro, ancho = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n), z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return centro - ancho, centro + ancho


def tabla_con_ic(y, pred):
    """Sensibilidad, especificidad, exactitud y VPP con su IC 95 % de Wilson."""
    m = metricas(y, pred)
    conteos = {'sensibilidad': (m['TP'], m['TP'] + m['FN']), 'especificidad': (m['TN'], m['TN'] + m['FP']),
               'exactitud': (m['TP'] + m['TN'], len(y)), 'precision_positiva': (m['TP'], m['TP'] + m['FP'])}
    return pd.DataFrame([dict(metrica=k, valor=a / n, ic_inf=ic_wilson(a, n)[0], ic_sup=ic_wilson(a, n)[1], n=n)
                         for k, (a, n) in conteos.items()])


def reglas_cv(datos, cols, cv, grupos=None, n=5, limite_corr=0.8, modo='youden'):
    """Receta completa del Módulo 4 dentro de cada partición (FDR, descorrelación y umbrales sólo con la parte de ajuste).

    Devuelve (fracción de reglas que votan patológica, predicción por mayoría) fuera de partición.
    La fracción de votos sirve como puntaje continuo para calcular un AUC comparable con los modelos de ML.
    """
    d, nombres = datos[list(cols) + ['y']].reset_index(drop=True), list(cols)
    frac, pred = np.zeros(len(d)), np.zeros(len(d), int)
    for ent, val in cv.split(d, d.y, grupos):
        e = d.iloc[ent]
        r = ajustar_reglas(e, elegir_features(e, evaluar_descriptores(e, nombres), n, limite_corr), modo)
        frac[val], pred[val] = votos(d.iloc[val], r).mean(axis=1), predecir_votacion(d.iloc[val], r)
    return frac, pred
