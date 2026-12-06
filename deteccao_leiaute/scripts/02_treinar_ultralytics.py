"""
Passo 2: treina YOLO ou RT-DETR (detector baseado em Transformer) com a biblioteca Ultralytics.

Uso:
  python 02_treinar_ultralytics.py --modelo yolov8s.pt  --dados /content/dados/yolo/data.yaml --epocas 30
  python 02_treinar_ultralytics.py --modelo rtdetr-l.pt --dados /content/dados/yolo/data.yaml --epocas 30

Os pesos finais ficam em runs/<nome>/weights/best.pt.
Atenção: a Ultralytics usa licença AGPL. Para a disciplina e a tese não há problema;
para um produto, avalie outra implementação.
"""
import argparse
from pathlib import Path
from ultralytics import YOLO, RTDETR


def escolher_dispositivo():
    import torch
    if torch.cuda.is_available():
        return 0
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="yolov8s.pt")
    ap.add_argument("--dados", required=True)
    ap.add_argument("--epocas", type=int, default=30)
    ap.add_argument("--img", type=int, default=1024)  # páginas da DocLayNet têm 1025x1025
    ap.add_argument("--lote", type=int, default=8)
    ap.add_argument("--nome", default=None)
    ap.add_argument("--dispositivo", default=None, help="cuda, mps (Mac) ou cpu; vazio escolhe sozinho")
    a = ap.parse_args()

    Classe = RTDETR if "rtdetr" in a.modelo else YOLO
    modelo = Classe(a.modelo)
    nome = a.nome or a.modelo.replace(".pt", "")
    modelo.train(data=a.dados, epochs=a.epocas, imgsz=a.img, batch=a.lote,
                 project=str(Path("runs").resolve()), name=nome, exist_ok=True, device=a.dispositivo or escolher_dispositivo(),
                 # Páginas não devem ser espelhadas: o texto ficaria ao contrário.
                 fliplr=0.0, mosaic=0.0,
                 seed=0)   # mesma semente: quem rodar de novo obtém o mesmo resultado
    print(modelo.val(data=a.dados, split="val"))


if __name__ == "__main__":
    main()
