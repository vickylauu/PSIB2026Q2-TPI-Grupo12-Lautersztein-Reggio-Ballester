"""Mejoramiento · transfer learning: ResNet18 preentrenada en ImageNet como extractor fijo + mapas de activación (CAM).

Se importa aparte del resto del paquete para que los Módulos 1–6 no necesiten PyTorch.
"""
import cv2
import numpy as np
import torch
import torchvision

# Pesos ImageNet-1k de ResNet18 (receta "ResNet strikes back" A1, timm), publicados en GitHub: se descargan
# igual en Colab y en una máquina local, así todos los integrantes usan exactamente los mismos pesos.
URL_PESOS = ('https://github.com/huggingface/pytorch-image-models/releases/download/'
             'v0.1-rsb-weights/resnet18_a1_0-d63eafa0.pth')
MEDIA = torch.tensor([0.485, 0.456, 0.406])[:, None, None]     # normalización con la que se preentrenó
DESVIO = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def cargar_resnet18():
    """ResNet18 sin la capa de clasificación de ImageNet, congelada (modo evaluación, sin gradientes)."""
    red = torchvision.models.resnet18()
    red.load_state_dict(torch.hub.load_state_dict_from_url(URL_PESOS, map_location='cpu'))
    red = torch.nn.Sequential(*list(red.children())[:-2]).eval()    # hasta layer4: 512 mapas de 7×7
    red.requires_grad_(False)
    return red.to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))   # GPU si hay (Colab)


@torch.no_grad()
def mapas(red, rgbs):
    """Lote de imágenes RGB uint8 de 224×224 → activaciones de la última capa convolucional [n, 512, 7, 7]."""
    x = torch.from_numpy(np.stack(rgbs)).permute(0, 3, 1, 2).float() / 255
    dispositivo = next(red.parameters()).device
    return red(((x - MEDIA) / DESVIO).to(dispositivo)).cpu().numpy()


def embeddings(red, rutas, leer, lote=64):
    """Vector de 512 por imagen = promedio global de cada mapa (lo mismo que hace ResNet antes de su capa final)."""
    return np.concatenate([mapas(red, [leer(r) for r in rutas[i:i + lote]]).mean(axis=(2, 3))
                           for i in range(0, len(rutas), lote)])


def pesos_efectivos(pipe):
    """Pesos de la cabeza Escalado → PCA → Regresión logística expresados sobre los 512 promedios originales.

    Toda la cabeza es lineal, así que logit = Σ_k w_k · mean(A_k) + b, con w = Pᵀ·β / σ.
    """
    esc, pca, lr = pipe.named_steps.values()
    return (pca.components_.T @ lr.coef_[0]) / esc.scale_


def cam(mapa, w, tam=224):
    """CAM = Σ_k w_k · A_k: aporte de cada posición de la imagen al logit (exacto para una cabeza lineal)."""
    return cv2.resize(np.tensordot(w, mapa, axes=1), (tam, tam), interpolation=cv2.INTER_CUBIC)


def concentracion(c, region):
    """Fracción de la evidencia (|CAM|, a favor o en contra) que cae en la región, dividida por su fracción de área.

    Se usa el valor absoluto porque en una imagen benigna la evidencia útil es la que empuja hacia "no patológica".
    1 = el modelo mira la región como a cualquier otra parte de la imagen; > 1 = se concentra en ella.
    """
    a = np.abs(c)
    return (a[region].sum() / a.sum()) / region.mean() if a.sum() > 0 and region.any() else np.nan
