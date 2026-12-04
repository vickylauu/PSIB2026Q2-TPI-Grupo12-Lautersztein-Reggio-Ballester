"""Convierte las anotaciones COCO de makesense.ai (polígonos 'nucleo') en máscaras PNG binarias (255 = núcleo)."""
import json, sys, cv2, numpy as np
from pathlib import Path
def convertir(json_path, carpeta):
    d = json.load(open(json_path)); carpeta = Path(carpeta); carpeta.mkdir(parents=True, exist_ok=True)
    imgs = {i['id']: i for i in d['images']}
    masks = {i: np.zeros((im['height'], im['width']), np.uint8) for i, im in imgs.items()}
    for a in d['annotations']:
        for seg in a['segmentation']:
            pts = np.round(np.array(seg, float).reshape(-1, 2)).astype(np.int32)
            cv2.fillPoly(masks[a['image_id']], [pts], 255)
    for i, m in masks.items():
        cv2.imwrite(str(carpeta / imgs[i]['file_name'].rsplit('.', 1)[0]) + '.png', m)
    return len(masks)
if __name__ == '__main__':
    print(convertir(sys.argv[1], sys.argv[2]), 'máscaras')
