"""
Passo 1: prepara um subconjunto da DocLayNet, com os tipos de documento e a fração do treino escolhidos.

Entrada: a pasta da DocLayNet descompactada (DocLayNet_core.zip), com
  COCO/train.json, COCO/val.json, COCO/test.json e PNG/.
Saída (em --saida):
  coco/{train,val,test}.json   subconjunto no formato COCO (para Faster R-CNN e avaliação)
  yolo/images/{split}/*.png     links para as imagens
  yolo/labels/{split}/*.txt     rótulos no formato YOLO
  yolo/data.yaml                arquivo de configuração para YOLO e RT-DETR

Tipos de documento (--categoria): um, vários separados por vírgula, ou "todas".
Com vários tipos, grava também coco/test_<tipo>.json, para avaliar cada tipo à parte.

Uso:
  python 01_preparar_doclaynet.py --doclaynet /content/DocLayNet --saida /content/dados \
      --categoria todas --frac-train 0.05 --max-val 500
  (--frac-train 0.05 = 5% do treino oficial; o teste oficial é usado inteiro)

Sem espaço para descompactar tudo (Kaggle): passe o .zip com --zip. O script lê as
anotações de dentro do zip e extrai para --doclaynet só as páginas sorteadas.
  python 01_preparar_doclaynet.py --zip /kaggle/tmp/DocLayNet_core.zip \
      --doclaynet /kaggle/tmp/DocLayNet --saida /kaggle/working/dados
"""
import argparse, json, os, random, shutil, zipfile
from pathlib import Path


TIPOS = ["financial_reports", "manuals", "scientific_articles", "laws_and_regulations",
         "government_tenders", "patents"]


def filtrar(coco, categoria, maximo, semente, fracao=None):
    """categoria: um tipo, vários separados por vírgula, ou "todas".
    fracao: parte das páginas filtradas a manter (0.01 = 1%); tem prioridade sobre maximo."""
    tipos = set(TIPOS) if categoria == "todas" else set(categoria.split(","))
    imagens = [im for im in coco["images"] if im.get("doc_category") in tipos]
    random.Random(semente).shuffle(imagens)
    if fracao:
        maximo = max(1, round(fracao * len(imagens)))
    if maximo:
        imagens = imagens[:maximo]
    ids = {im["id"] for im in imagens}
    anots = [a for a in coco["annotations"] if a["image_id"] in ids]
    return {"images": imagens, "annotations": anots, "categories": coco["categories"]}


def ler_coco(base, split, arquivo_zip):
    if not arquivo_zip:
        return json.loads((base / "COCO" / f"{split}.json").read_text())
    nome = next(n for n in arquivo_zip.namelist() if n.endswith(f"COCO/{split}.json"))
    return json.loads(arquivo_zip.read(nome))


def extrair_paginas(arquivo_zip, imagens, pasta_png):
    pasta_png.mkdir(parents=True, exist_ok=True)
    nomes = {Path(n).name: n for n in arquivo_zip.namelist() if "/PNG/" in "/" + n and n.endswith(".png")}
    for im in imagens:
        destino = pasta_png / im["file_name"]
        if not destino.exists():
            destino.write_bytes(arquivo_zip.read(nomes[im["file_name"]]))


def para_yolo(coco, pasta_png, pasta_saida, split):
    # A YOLO usa classes de 0 a N-1, na ordem dos ids da COCO.
    ids_cat = sorted(c["id"] for c in coco["categories"])
    idx = {cid: i for i, cid in enumerate(ids_cat)}
    dir_img = pasta_saida / "images" / split
    dir_lab = pasta_saida / "labels" / split
    # Começa do zero: se a pasta já tinha páginas de uma rodada anterior (por exemplo, com outra
    # fração), elas entrariam no treino sem você perceber.
    shutil.rmtree(dir_img, ignore_errors=True); shutil.rmtree(dir_lab, ignore_errors=True)
    dir_img.mkdir(parents=True, exist_ok=True)
    dir_lab.mkdir(parents=True, exist_ok=True)
    por_imagem = {}
    for a in coco["annotations"]:
        por_imagem.setdefault(a["image_id"], []).append(a)
    for im in coco["images"]:
        origem = Path(pasta_png) / im["file_name"]
        destino = dir_img / im["file_name"]
        if not destino.exists():
            os.symlink(origem.resolve(), destino)
        w, h = im["width"], im["height"]
        linhas = []
        for a in por_imagem.get(im["id"], []):
            x, y, bw, bh = a["bbox"]
            # recorta a caixa para dentro da página (algumas passam da borda)
            x0, y0 = max(0.0, x), max(0.0, y)
            x1, y1 = min(float(w), x + bw), min(float(h), y + bh)
            x, y, bw, bh = x0, y0, x1 - x0, y1 - y0
            if bw <= 1 or bh <= 1:
                continue
            cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
            linhas.append(f"{idx[a['category_id']]} {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}")
        (dir_lab / (Path(im["file_name"]).stem + ".txt")).write_text("\n".join(linhas))
    return [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--doclaynet", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--categoria", default="scientific_articles",
                    help='um tipo, vários separados por vírgula ou "todas": ' + ", ".join(TIPOS))
    ap.add_argument("--max-train", type=int, default=3000)
    ap.add_argument("--max-val", type=int, default=500)
    ap.add_argument("--max-test", type=int, default=0, help="0 = teste oficial completo (o padrão)")
    ap.add_argument("--frac-train", type=float, default=None,
                    help="fração do treino oficial, por exemplo 0.01, 0.05 ou 0.10 (tem prioridade sobre --max-train)")
    ap.add_argument("--semente", type=int, default=42)
    ap.add_argument("--zip", default=None, help="DocLayNet_core.zip, para extrair só as páginas usadas")
    a = ap.parse_args()

    base, saida = Path(a.doclaynet), Path(a.saida)
    (saida / "coco").mkdir(parents=True, exist_ok=True)
    nomes = None
    arquivo_zip = zipfile.ZipFile(a.zip) if a.zip else None
    for split, maximo in [("train", a.max_train), ("val", a.max_val), ("test", a.max_test)]:
        fracao = a.frac_train if split == "train" else None
        coco = ler_coco(base, split, arquivo_zip)
        sub = filtrar(coco, a.categoria, maximo, a.semente, fracao)
        if arquivo_zip:
            extrair_paginas(arquivo_zip, sub["images"], base / "PNG")
        (saida / "coco" / f"{split}.json").write_text(json.dumps(sub))
        nomes = para_yolo(sub, base / "PNG", saida / "yolo", split)
        por_tipo = {}
        for im in sub["images"]:
            por_tipo[im.get("doc_category")] = por_tipo.get(im.get("doc_category"), 0) + 1
        print(f"{split}: {len(sub['images'])} páginas, {len(sub['annotations'])} caixas  {por_tipo}")
        # Um arquivo de teste por tipo, para avaliar cada tipo de documento separadamente.
        if split == "test":
            for tipo in por_tipo:
                ims = [im for im in sub["images"] if im.get("doc_category") == tipo]
                ids = {im["id"] for im in ims}
                (saida / "coco" / f"test_{tipo}.json").write_text(json.dumps(
                    {"images": ims, "annotations": [x for x in sub["annotations"] if x["image_id"] in ids],
                     "categories": sub["categories"]}))

    yaml = [f"path: {(saida / 'yolo').resolve()}", "train: images/train", "val: images/val",
            "test: images/test", "names:"] + [f"  {i}: {n}" for i, n in enumerate(nomes)]
    (saida / "yolo" / "data.yaml").write_text("\n".join(yaml) + "\n")
    print("Classes:", nomes)


if __name__ == "__main__":
    main()
