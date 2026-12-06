"""
Passo 8: roda um modelo já treinado em fotos ou escaneamentos reais e salva as páginas com as
caixas desenhadas. Não precisa de GPU nem de anotação: serve para um teste qualitativo rápido,
por exemplo com páginas impressas e marcadas à mão, fotografadas com o celular.

Uso:
  python 08_testar_fotos.py --modelo runs/yolo_marcado/weights/best.pt --fotos ../../dados/fotos_marcadas \\
      --saida ../../saida/teste_fotos --classificador runs/digital_ou_escaneada/modelo.pth
Aceita .jpg, .png e .heic (iPhone). Também aceita um PDF: cada página vira uma imagem.
"""
import argparse, subprocess, tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


def carregar(caminho):
    if caminho.suffix.lower() == ".heic":
        from pillow_heif import register_heif_opener
        register_heif_opener()
    img = ImageOps.exif_transpose(Image.open(caminho)).convert("RGB")
    img.thumbnail((1600, 1600))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def paginas(pasta, tmp):
    for p in sorted(Path(pasta).iterdir()):
        suf = p.suffix.lower()
        if suf in (".jpg", ".jpeg", ".png", ".heic"):
            yield p.stem, carregar(p)
        elif suf == ".pdf":
            prefixo = Path(tmp) / p.stem
            subprocess.run(["pdftoppm", "-png", "-r", "110", str(p), str(prefixo)], check=True)
            for img in sorted(Path(tmp).glob(p.stem + "-*.png")):
                yield img.stem, cv2.imread(str(img))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--fotos", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--classificador", default=None,
                    help="modelo.pth do passo 9, para dizer se cada página é digital ou escaneada")
    a = ap.parse_args()
    from ultralytics import YOLO, RTDETR
    modelo = (RTDETR if "rtdetr" in a.modelo else YOLO)(a.modelo)
    saida = Path(a.saida); saida.mkdir(parents=True, exist_ok=True)
    classif = None
    if a.classificador:
        import importlib, sys, torch
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        passo9 = importlib.import_module("09_digital_ou_escaneada")
        classif = passo9.criar_modelo(pre_treinado=False)
        classif.load_state_dict(torch.load(a.classificador, map_location="cpu"))
        classif.eval()
    with tempfile.TemporaryDirectory() as tmp:
        for nome, img in paginas(a.fotos, tmp):
            r = modelo.predict(img, imgsz=1024, conf=a.conf, max_det=300, verbose=False, device="cpu")[0]
            cv2.imwrite(str(saida / f"{nome}_detectado.jpg"), r.plot(line_width=2, font_size=10))
            contagem = {}
            for c in r.boxes.cls.tolist():
                contagem[r.names[int(c)]] = contagem.get(r.names[int(c)], 0) + 1
            tipo = ""
            if classif is not None:
                classe, prob = passo9.classificar(classif, img)
                tipo = f"[{classe}, {prob:.0%}] "
            print(nome, tipo, contagem)
    print("Imagens com as caixas em", saida)


if __name__ == "__main__":
    main()
