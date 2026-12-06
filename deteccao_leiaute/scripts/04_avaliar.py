"""
Passo 4: avalia os três modelos com as mesmas métricas (COCO mAP por classe) e mede o tempo por página.

Uso (base de teste da DocLayNet):
  python 04_avaliar.py --gt /content/dados/coco/test.json --png /content/DocLayNet/PNG \
      --yolo runs/yolov8s/weights/best.pt --rtdetr runs/rtdetr-l/weights/best.pt \
      --frcnn runs/faster_rcnn/modelo.pth --classes-treino /content/dados/coco/train.json

Uso (fórmulas geradas a partir do LaTeX, passo 5), comparando a classe Formula dos modelos
com as fórmulas dentro da linha e com as fórmulas separadas:
  python 04_avaliar.py --gt /content/latex/rotulos.json --png /content/latex/paginas \
      --yolo ... --classes-treino /content/dados/coco/train.json \
      --mapa Formula:formula_inline
  (repita com --mapa Formula:formula_display)

Saída: tabela no terminal e resultados.json.
"""
import argparse, json, time
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def nomes_treino(arquivo):
    coco = json.loads(Path(arquivo).read_text())
    return [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])]


def prever_ultralytics(caminho, imagens, pasta, nomes, rtdetr, cpu, img):
    from ultralytics import YOLO, RTDETR
    modelo = (RTDETR if rtdetr else YOLO)(caminho)
    saida, tempos = [], []
    for im in imagens:
        t = time.perf_counter()
        r = modelo.predict(str(Path(pasta) / im["file_name"]), imgsz=img, conf=0.001,
                           max_det=300, verbose=False, device="cpu" if cpu else None)[0]
        tempos.append(time.perf_counter() - t)
        for (x1, y1, x2, y2), s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
            saida.append((im["id"], nomes[int(c)], [x1, y1, x2 - x1, y2 - y1], s))
    return saida, tempos


def prever_frcnn(caminho, imagens, pasta, nomes, cpu):
    import torch, torchvision
    from torchvision.io import read_image
    import importlib, sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    treino = importlib.import_module("03_treinar_faster_rcnn")
    pacote = torch.load(caminho, map_location="cpu")
    modelo = treino.criar_modelo(pacote["n_classes"])
    modelo.load_state_dict(pacote["estado"])
    disp = torch.device("cpu" if cpu or not torch.cuda.is_available() else "cuda")
    modelo.to(disp).eval()
    modelo.roi_heads.score_thresh = 0.001
    saida, tempos = [], []
    with torch.no_grad():
        for im in imagens:
            img = read_image(str(Path(pasta) / im["file_name"]), torchvision.io.ImageReadMode.RGB).float() / 255
            t = time.perf_counter()
            r = modelo([img.to(disp)])[0]
            tempos.append(time.perf_counter() - t)
            for (x1, y1, x2, y2), s, c in zip(r["boxes"].tolist(), r["scores"].tolist(), r["labels"].tolist()):
                saida.append((im["id"], nomes[c - 1], [x1, y1, x2 - x1, y2 - y1], s))
    return saida, tempos


def avaliar(gt, previsoes, mapa):
    nome_para_id = {c["name"]: c["id"] for c in gt.loadCats(gt.getCatIds())}
    dets = []
    for img_id, nome, caixa, s in previsoes:
        nome = mapa.get(nome, nome) if mapa else nome
        if nome in nome_para_id:
            dets.append({"image_id": img_id, "category_id": nome_para_id[nome], "bbox": caixa, "score": s})
    if not dets:
        return {}
    ev = COCOeval(gt, gt.loadRes(dets), "bbox")
    ev.params.maxDets = [1, 10, 300]
    ev.evaluate(); ev.accumulate(); ev.summarize()
    # O mAP é calculado direto da tabela de precisão, com até 300 detecções por imagem (as páginas
    # têm muitas caixas). Não usamos ev.stats: em algumas versões do pycocotools ele fixa 100
    # detecções e devolve -1 quando esse valor não está em maxDets.
    prec = ev.eval["precision"]  # [T (limiares de IoU), R (recall), K (classes), A (áreas), M (maxDets)]

    def media(x):
        x = x[x > -1]
        return float(x.mean()) if x.size else float("nan")

    res = {"mAP@[.5:.95]": media(prec[:, :, :, 0, -1]), "mAP@.5": media(prec[0, :, :, 0, -1])}
    for k, cid in enumerate(ev.params.catIds):
        # gt.cats em vez de gt.loadCats: o loadCats devolve None quando o id vem como inteiro do numpy
        res["AP " + gt.cats[int(cid)]["name"]] = media(prec[:, :, k, 0, -1])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--png", required=True)
    ap.add_argument("--classes-treino", required=True, help="train.json do passo 1, para os nomes das classes")
    ap.add_argument("--yolo"); ap.add_argument("--rtdetr"); ap.add_argument("--frcnn")
    ap.add_argument("--mapa", action="append", default=[], help="ClassePrevista:ClasseDoGabarito")
    ap.add_argument("--cpu", action="store_true", help="mede o tempo na CPU, como num tablet ou notebook")
    ap.add_argument("--max-imagens", type=int, default=0, help="avalia só as N primeiras imagens (0 = todas)")
    ap.add_argument("--img", type=int, default=1024,
                    help="tamanho da imagem na previsão: o mesmo do treino (1024 nas páginas, 640 nos gráficos)")
    a = ap.parse_args()

    gt = COCO(a.gt)
    imagens = gt.loadImgs(gt.getImgIds())
    if a.max_imagens:
        imagens = imagens[:a.max_imagens]
    nomes = nomes_treino(a.classes_treino)
    mapa = dict(m.split(":", 1) for m in a.mapa)

    resultados = {}
    for nome, caminho in [("YOLO", a.yolo), ("RT-DETR", a.rtdetr), ("Faster R-CNN", a.frcnn)]:
        if not caminho:
            continue
        if not Path(caminho).exists():
            print(f"{nome}: {caminho} não existe (ainda não treinado?), pulando")
            continue
        print(f"\n=== {nome} ===")
        if nome == "Faster R-CNN":
            prev, tempos = prever_frcnn(caminho, imagens, a.png, nomes, a.cpu)
        else:
            prev, tempos = prever_ultralytics(caminho, imagens, a.png, nomes, nome == "RT-DETR", a.cpu, a.img)
        r = avaliar(gt, prev, mapa)
        r["segundos por página (mediana)"] = float(np.median(tempos[1:] if len(tempos) > 1 else tempos))
        resultados[nome] = r

    chaves = sorted({k for r in resultados.values() for k in r})
    print("\n" + "métrica".ljust(36) + "".join(n.rjust(14) for n in resultados))
    for k in chaves:
        print(k.ljust(36) + "".join(f"{resultados[n].get(k, float('nan')):14.3f}" for n in resultados))
    Path("resultados.json").write_text(json.dumps(resultados, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
