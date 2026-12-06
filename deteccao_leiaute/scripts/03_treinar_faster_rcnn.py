"""
Passo 3: treina o Faster R-CNN (ResNet-50 + FPN) do torchvision nos arquivos COCO do passo 1.

Uso:
  python 03_treinar_faster_rcnn.py --coco /content/dados/coco --png /content/DocLayNet/PNG --epocas 12
Saída: runs/faster_rcnn/modelo.pth
"""
import argparse, json
from pathlib import Path

import torch
import torchvision
from torchvision.io import read_image
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


class PaginasCOCO(torch.utils.data.Dataset):
    def __init__(self, arquivo_json, pasta_png):
        coco = json.loads(Path(arquivo_json).read_text())
        self.imagens = coco["images"]
        self.pasta = Path(pasta_png)
        ids_cat = sorted(c["id"] for c in coco["categories"])
        self.rotulo = {cid: i + 1 for i, cid in enumerate(ids_cat)}  # 0 é o fundo
        self.anots = {}
        for a in coco["annotations"]:
            self.anots.setdefault(a["image_id"], []).append(a)

    def __len__(self):
        return len(self.imagens)

    def __getitem__(self, i):
        im = self.imagens[i]
        img = read_image(str(self.pasta / im["file_name"]), torchvision.io.ImageReadMode.RGB).float() / 255
        caixas, rotulos = [], []
        for a in self.anots.get(im["id"], []):
            x, y, w, h = a["bbox"]
            if w > 1 and h > 1:
                caixas.append([x, y, x + w, y + h])
                rotulos.append(self.rotulo[a["category_id"]])
        alvo = {
            "boxes": torch.tensor(caixas, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(rotulos, dtype=torch.int64),
            "image_id": im["id"],
        }
        return img, alvo


def juntar_lote(lote):
    # Função com nome (e não lambda): no Mac, o carregamento em paralelo não aceita lambda.
    return tuple(zip(*lote))


def criar_modelo(n_classes):
    import os
    if os.environ.get("SEM_PRE_TREINO"):      # só para testar o código sem internet
        modelo = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None)
    else:
        modelo = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
    entrada = modelo.roi_heads.box_predictor.cls_score.in_features
    modelo.roi_heads.box_predictor = FastRCNNPredictor(entrada, n_classes + 1)
    # Páginas têm muitas caixas (linhas de lista, parágrafos): aumenta o limite de detecções.
    modelo.roi_heads.detections_per_img = 300
    return modelo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--png", required=True)
    ap.add_argument("--epocas", type=int, default=12)
    ap.add_argument("--lote", type=int, default=4)
    ap.add_argument("--saida", default="runs/faster_rcnn")
    a = ap.parse_args()

    disp = torch.device("cuda" if torch.cuda.is_available()
                        else "mps" if torch.backends.mps.is_available() else "cpu")
    treino = PaginasCOCO(Path(a.coco) / "train.json", a.png)
    n_classes = len(treino.rotulo)
    carregador = torch.utils.data.DataLoader(treino, batch_size=a.lote, shuffle=True,
                                             num_workers=2, collate_fn=juntar_lote)
    modelo = criar_modelo(n_classes).to(disp)
    params = [p for p in modelo.parameters() if p.requires_grad]
    otim = torch.optim.SGD(params, lr=0.01, momentum=0.9, weight_decay=1e-4)
    agenda = torch.optim.lr_scheduler.MultiStepLR(otim, milestones=[int(a.epocas * 0.7)], gamma=0.1)

    for epoca in range(a.epocas):
        modelo.train()
        total = 0.0
        for imgs, alvos in carregador:
            imgs = [i.to(disp) for i in imgs]
            alvos = [{k: (v.to(disp) if torch.is_tensor(v) else v) for k, v in t.items()} for t in alvos]
            perdas = modelo(imgs, alvos)
            perda = sum(perdas.values())
            otim.zero_grad()
            perda.backward()
            otim.step()
            total += perda.item()
        agenda.step()
        print(f"época {epoca + 1}/{a.epocas}: perda média {total / len(carregador):.4f}")

    Path(a.saida).mkdir(parents=True, exist_ok=True)
    torch.save({"estado": modelo.state_dict(), "n_classes": n_classes}, Path(a.saida) / "modelo.pth")
    print("Modelo salvo em", Path(a.saida) / "modelo.pth")


if __name__ == "__main__":
    main()
