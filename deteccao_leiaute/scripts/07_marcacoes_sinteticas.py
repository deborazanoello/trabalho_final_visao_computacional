"""
Passo 7: desenha marcações de estudo sobre as páginas e, se pedido, simula a digitalização.

Para cada página do passo 1, acrescenta por programa:
  - marca_texto  faixas semitransparentes (amarelo, verde, rosa, laranja) sobre linhas de texto
  - sublinhado   traços de caneta, um pouco tortos, sob linhas de texto
  - circulo      elipses de caneta em volta de um trecho
  - escrita_mao  notas curtas nas margens, com fontes de letra de mão
Como o programa sabe onde desenhou, as caixas saem prontas. As caixas originais da DocLayNet
são mantidas.

Com --digitalizar, a página também passa por uma simulação de escaneamento: leve rotação,
tom de papel, sombra, borrão, ruído e compressão JPEG (as caixas acompanham a rotação).

Fontes de letra de mão: na primeira execução, o script tenta baixar fontes livres (licença OFL)
do repositório do Google Fonts para --fontes. Sem internet, usa as fontes cursivas do OpenCV.

Uso:
  python 07_marcacoes_sinteticas.py --coco /kaggle/working/dados/coco --png /tmp/DocLayNet/PNG \\
      --saida /kaggle/working/marcado --digitalizar
Saída: <saida>/coco/{train,val,test}.json, <saida>/png/, <saida>/yolo/ (com data.yaml)
"""
import argparse, importlib, json, math, random, sys, urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
preparar = importlib.import_module("01_preparar_doclaynet")

NOVAS = ["marca_texto", "sublinhado", "circulo", "escrita_mao"]
CORES_MARCA = [(255, 235, 59), (129, 230, 120), (255, 128, 191), (255, 183, 77)]   # RGB
CORES_CANETA = [(20, 40, 160), (25, 25, 25), (190, 30, 30)]
NOTAS = ["importante!", "revisar", "ver cap. 3", "definição?", "não entendi", "cai na prova",
         "comparar com fig. 2", "exemplo", "por quê?", "resumo", "ok", "fórmula chave",
         "rever amanhã", "ideia principal", "dúvida", "conferir fonte", "?", "!!"]
URL_FONTES = "https://github.com/google/fonts/raw/main/ofl/"
FONTES = ["caveat/Caveat%5Bwght%5D.ttf", "indieflower/IndieFlower-Regular.ttf",
          "shadowsintolight/ShadowsIntoLight.ttf", "kalam/Kalam-Regular.ttf",
          "patrickhand/PatrickHand-Regular.ttf", "homemadeapple/HomemadeApple-Regular.ttf"]


def obter_fontes(pasta):
    pasta.mkdir(parents=True, exist_ok=True)
    for f in FONTES:
        destino = pasta / Path(f).name.replace("%5Bwght%5D", "")
        if not destino.exists():
            try:
                with urllib.request.urlopen(URL_FONTES + f, timeout=20) as r:
                    destino.write_bytes(r.read())
                ImageFont.truetype(str(destino), 20)
            except Exception:
                destino.unlink(missing_ok=True)
    fontes = sorted(pasta.glob("*.ttf"))
    print(f"{len(fontes)} fontes de letra de mão" + ("" if fontes else "; usando as cursivas do OpenCV"))
    return fontes


def linhas_de_texto(cinza, caixa):
    """Acha as faixas horizontais com tinta dentro de uma caixa de texto (as linhas)."""
    x, y, w, h = [int(v) for v in caixa]
    recorte = cinza[y:y + h, x:x + w]
    if recorte.size == 0:
        return []
    tem_tinta = (recorte < 140).mean(axis=1) > 0.02
    linhas, ini = [], None
    for i, t in enumerate(list(tem_tinta) + [False]):
        if t and ini is None:
            ini = i
        elif not t and ini is not None:
            if i - ini >= 6:
                linhas.append((x, y + ini, w, i - ini))
            ini = None
    return linhas


def marca_texto(img, linha, rng):
    x, y, w, h = linha
    x0 = x + rng.randint(0, max(1, w // 4)); x1 = x + w - rng.randint(0, max(1, w // 4))
    y0, y1 = y - 2, y + h + 2
    cor = np.array(rng.choice(CORES_MARCA)[::-1], dtype=np.float32)   # BGR
    faixa = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = (faixa * (cor / 255.0)).clip(0, 255).astype(np.uint8)   # como tinta: multiplica
    return [x0, y0, x1 - x0, y1 - y0]


def sublinhado(img, linha, rng):
    x, y, w, h = linha
    x0 = x + rng.randint(0, max(1, w // 3)); x1 = x + w - rng.randint(0, max(1, w // 4))
    base = y + h + 2
    pts = [(int(xx), int(base + 2 * math.sin(xx / rng.uniform(20, 60)) + rng.uniform(-1, 1)))
           for xx in np.linspace(x0, x1, 25)]
    cor = rng.choice(CORES_CANETA)[::-1]
    cv2.polylines(img, [np.array(pts)], False, cor, rng.choice([1, 2, 2, 3]), cv2.LINE_AA)
    ys = [p[1] for p in pts]
    return [x0, min(ys) - 2, x1 - x0, max(ys) - min(ys) + 5]


def circulo(img, linha, rng):
    x, y, w, h = linha
    largura = rng.randint(min(40, w), max(41, min(w, 220)))
    cx = x + rng.randint(largura // 2, max(largura // 2 + 1, w - largura // 2)); cy = y + h // 2
    eixos = (largura // 2 + 6, h // 2 + rng.randint(5, 10))
    cor = rng.choice(CORES_CANETA)[::-1]
    ini = rng.randint(0, 40)
    cv2.ellipse(img, (cx, cy), eixos, rng.uniform(-6, 6), ini, ini + rng.randint(330, 370), cor,
                rng.choice([1, 2, 2]), cv2.LINE_AA)
    return [cx - eixos[0] - 2, cy - eixos[1] - 2, 2 * eixos[0] + 4, 2 * eixos[1] + 4]


def espaco_livre(cinza, rng, w_nota, h_nota, tentativas=40):
    H, W = cinza.shape
    for _ in range(tentativas):
        x = rng.randint(5, max(6, W - w_nota - 5)); y = rng.randint(5, max(6, H - h_nota - 5))
        if (cinza[y:y + h_nota, x:x + w_nota] < 200).mean() < 0.002:
            return x, y
    return None


def escrita_mao(img, rng, fontes):
    cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    texto = rng.choice(NOTAS)
    cor = rng.choice(CORES_CANETA)
    if fontes:
        fonte = ImageFont.truetype(str(rng.choice(fontes)), rng.randint(18, 30))
        l, t, r, b = fonte.getbbox(texto)
        tw, th = r - l + 8, b - t + 8
        camada = Image.new("L", (tw, th), 0)
        ImageDraw.Draw(camada).text((4 - l, 4 - t), texto, font=fonte, fill=255)
        camada = camada.rotate(rng.uniform(-8, 8), expand=True, resample=Image.BICUBIC)
        mascara = np.array(camada)
    else:
        fonte = rng.choice([cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, cv2.FONT_HERSHEY_SCRIPT_COMPLEX])
        escala = rng.uniform(0.55, 0.9)
        (tw, th), base = cv2.getTextSize(texto, fonte, escala, 1)
        mascara = np.zeros((th + base + 8, tw + 8), np.uint8)
        cv2.putText(mascara, texto, (4, th + 4), fonte, escala, 255, rng.choice([1, 2]), cv2.LINE_AA)
    hh, ww = mascara.shape
    lugar = espaco_livre(cinza, rng, ww, hh)
    if lugar is None:
        return None
    x, y = lugar
    alfa = (mascara.astype(np.float32) / 255.0)[..., None]
    regiao = img[y:y + hh, x:x + ww].astype(np.float32)
    img[y:y + hh, x:x + ww] = (regiao * (1 - alfa) + np.array(cor[::-1], np.float32) * alfa).astype(np.uint8)
    ys, xs = np.nonzero(mascara > 60)
    return [x + int(xs.min()), y + int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]


def digitalizar(img, caixas, rng):
    """Simula um escaneamento e devolve a imagem e as caixas transformadas."""
    H, W = img.shape[:2]
    ang = rng.uniform(-2.0, 2.0)
    M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(245, 245, 240))
    novas = []
    for x, y, w, h in caixas:
        cantos = np.array([[x, y, 1], [x + w, y, 1], [x, y + h, 1], [x + w, y + h, 1]]) @ M.T
        x0, y0 = cantos.min(axis=0); x1, y1 = cantos.max(axis=0)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        novas.append([float(x0), float(y0), float(x1 - x0), float(y1 - y0)])
    f = img.astype(np.float32)
    f = f * np.array([rng.uniform(0.88, 0.97), rng.uniform(0.93, 1.0), 1.0])       # tom de papel (BGR)
    gx = np.linspace(rng.uniform(0.75, 1.0), rng.uniform(0.9, 1.05), W)[None, :, None]
    gy = np.linspace(rng.uniform(0.85, 1.0), rng.uniform(0.9, 1.05), H)[:, None, None]
    f = f * gx * gy                                                                 # sombra suave
    f = (f - 128) * rng.uniform(0.75, 1.0) + 128 + rng.uniform(-10, 10)             # contraste e brilho
    f = f + np.random.default_rng(rng.randint(0, 10**6)).normal(0, rng.uniform(2, 8), f.shape)
    img = f.clip(0, 255).astype(np.uint8)
    if rng.random() < 0.7:
        k = rng.choice([3, 3, 5]); img = cv2.GaussianBlur(img, (k, k), 0)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(40, 85)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR), novas


def processar(coco, pasta_png, saida_png, rng, fontes, digit, por_pagina):
    cat_nome = {c["id"]: c["name"] for c in coco["categories"]}
    prox_cat = max(cat_nome) + 1
    novas_cats = {n: prox_cat + i for i, n in enumerate(NOVAS)}
    cats = coco["categories"] + [{"id": i, "name": n} for n, i in novas_cats.items()]
    id_texto = {k for k, v in cat_nome.items() if v in ("Text", "List-item")}
    por_img = {}
    for a in coco["annotations"]:
        por_img.setdefault(a["image_id"], []).append(a)
    anots, prox, imagens = [], 1, []
    for im in coco["images"]:
        img = cv2.imread(str(pasta_png / im["file_name"]))
        cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        linhas = [l for a in por_img.get(im["id"], []) if a["category_id"] in id_texto
                  for l in linhas_de_texto(cinza, a["bbox"])]
        rng.shuffle(linhas)
        caixas = [(a["bbox"], a["category_id"]) for a in por_img.get(im["id"], [])]
        n = rng.randint(*por_pagina)
        for linha in linhas[:n]:
            tipo = rng.choice(["marca_texto", "marca_texto", "sublinhado", "circulo"])
            b = {"marca_texto": marca_texto, "sublinhado": sublinhado, "circulo": circulo}[tipo](img, linha, rng)
            caixas.append((b, novas_cats[tipo]))
        for _ in range(rng.randint(0, 3)):
            b = escrita_mao(img, rng, fontes)
            if b:
                caixas.append((b, novas_cats["escrita_mao"]))
        if digit:
            img, bbs = digitalizar(img, [c[0] for c in caixas], rng)
            caixas = [(b, c[1]) for b, c in zip(bbs, caixas)]
        # JPG para caber no disco com milhares de páginas (o escaneamento já tem compressão).
        im = dict(im, file_name=Path(im["file_name"]).stem + ".jpg")
        imagens.append(im)
        cv2.imwrite(str(saida_png / im["file_name"]), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        for b, cid in caixas:
            if b[2] > 1 and b[3] > 1:
                anots.append({"id": prox, "image_id": im["id"], "category_id": cid, "bbox": [float(v) for v in b],
                              "area": float(b[2] * b[3]), "iscrowd": 0})
                prox += 1
    return {"images": imagens, "annotations": anots, "categories": cats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True, help="pasta coco/ do passo 1")
    ap.add_argument("--png", required=True, help="pasta com as páginas originais")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--digitalizar", action="store_true")
    ap.add_argument("--marcas-por-pagina", type=int, nargs=2, default=[2, 8])
    ap.add_argument("--fontes", default=str(Path(__file__).resolve().parents[1] / "fontes_mao"))
    ap.add_argument("--semente", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.semente)
    fontes = obter_fontes(Path(a.fontes))
    saida = Path(a.saida); (saida / "coco").mkdir(parents=True, exist_ok=True); (saida / "png").mkdir(exist_ok=True)
    nomes = None
    for split in ["train", "val", "test"]:
        coco = json.loads((Path(a.coco) / f"{split}.json").read_text())
        novo = processar(coco, Path(a.png), saida / "png", rng, fontes, a.digitalizar, tuple(a.marcas_por_pagina))
        (saida / "coco" / f"{split}.json").write_text(json.dumps(novo))
        nomes = preparar.para_yolo(novo, saida / "png", saida / "yolo", split)
        n_novas = sum(1 for x in novo["annotations"] if x["category_id"] > max(c["id"] for c in coco["categories"]))
        print(f"{split}: {len(novo['images'])} páginas, {n_novas} marcações desenhadas")
    yaml = [f"path: {(saida / 'yolo').resolve()}", "train: images/train", "val: images/val", "test: images/test",
            "names:"] + [f"  {i}: {n}" for i, n in enumerate(nomes)]
    (saida / "yolo" / "data.yaml").write_text("\n".join(yaml) + "\n")


if __name__ == "__main__":
    main()
