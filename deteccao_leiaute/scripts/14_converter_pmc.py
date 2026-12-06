"""
Passo 14: converte a ChartDete-PMC2022 (gráficos reais) para as classes do nosso gerador.

A base real tem 18 classes; o gerador sintético (passo 10) tem 9. Só entram na comparação as
classes que existem nas duas, com o mesmo nome e o mesmo número, para que um modelo treinado no
sintético possa ser testado direto no real:

  chart_title           -> titulo
  x_title, y_title      -> rotulo_eixo
  xlabel, ylabel        -> numero_eixo   (na base, xlabel e ylabel são os números/rótulos das marcas)
  legend_area           -> legenda
  plot_area             -> area_grafico
  bar (se houver)       -> barra         (só no arquivo baronly, se ele tiver as barras)

As outras (x_tick, legend_patch, value_label...) ficam de fora. ponto, linha e fatia não têm
anotação na base real, então não entram na nota do teste real.

Uso:
  python 14_converter_pmc.py --pmc bases_reais/pmc --saida dados_pmc
Saída: dados_pmc/imagens/ (atalhos para as imagens), dados_pmc/coco/{train,val,test}.json
e, se existir, dados_pmc/coco/test_barras.json.
"""
import argparse, json, os, random, sys
from pathlib import Path

# mesma lista e mesma ordem do gerador (CLASSES em 10_graficos_sinteticos.py)
CLASSES = ["titulo", "rotulo_eixo", "numero_eixo", "legenda", "area_grafico", "barra", "ponto", "linha", "fatia"]

MAPA = {"chart_title": "titulo", "x_title": "rotulo_eixo", "y_title": "rotulo_eixo",
        "xlabel": "numero_eixo", "ylabel": "numero_eixo", "legend_area": "legenda",
        "plot_area": "area_grafico", "bar": "barra", "bars": "barra", "bar_mark": "barra"}


def qual_split(nome):
    nome = nome.lower()
    if "baronly" in nome or "bar_only" in nome:
        return "test_barras" if "test" in nome else None
    for s in ("train", "val", "test"):
        if s in nome:
            return s
    return None


def indexar_imagens(pasta):
    """Nome do arquivo -> todos os caminhos com esse nome (pode repetir entre splits)."""
    idx = {}
    for arq in pasta.rglob("*"):
        if arq.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            idx.setdefault(arq.name, []).append(arq)
    return idx


def achar_imagem(idx, file_name, split):
    caminhos = idx.get(Path(file_name).name, [])
    if len(caminhos) > 1:   # mesmo nome em mais de um split: prefere o da pasta do split
        preferidos = [c for c in caminhos if split.split("_")[0] in str(c).lower()]
        caminhos = preferidos or caminhos
    return caminhos[0] if caminhos else None


def converter(coco, split, idx, pasta_img):
    cats = [{"id": i + 1, "name": n} for i, n in enumerate(CLASSES)]
    cid = {n: i + 1 for i, n in enumerate(CLASSES)}
    nome_real = {c["id"]: c["name"] for c in coco["categories"]}
    novo = {"images": [], "annotations": [], "categories": cats}
    faltando, ids_ok = 0, set()
    for im in coco["images"]:
        origem = achar_imagem(idx, im["file_name"], split)
        if origem is None:
            faltando += 1
            continue
        nome = f"{split}_{Path(im['file_name']).name}"
        destino = pasta_img / nome
        if not destino.exists():
            os.symlink(origem.resolve(), destino)
        novo["images"].append({"id": im["id"], "file_name": nome, "width": im["width"], "height": im["height"]})
        ids_ok.add(im["id"])
    ignoradas = {}
    for a in coco["annotations"]:
        if a["image_id"] not in ids_ok:
            continue
        classe = MAPA.get(nome_real[a["category_id"]])
        if classe is None:
            ignoradas[nome_real[a["category_id"]]] = ignoradas.get(nome_real[a["category_id"]], 0) + 1
            continue
        x, y, w, h = a["bbox"]
        novo["annotations"].append({"id": len(novo["annotations"]) + 1, "image_id": a["image_id"],
                                    "category_id": cid[classe], "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0})
    return novo, faltando, ignoradas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pmc", required=True, help="pasta baixada pelo passo 13")
    ap.add_argument("--saida", default="dados_pmc")
    ap.add_argument("--frac-val", type=float, default=0.1, help="se não houver validação, separa do treino")
    a = ap.parse_args()
    pasta, saida = Path(a.pmc), Path(a.saida)
    (saida / "coco").mkdir(parents=True, exist_ok=True)
    pasta_img = saida / "imagens"; pasta_img.mkdir(exist_ok=True)
    idx = indexar_imagens(pasta)
    print(f"{sum(len(v) for v in idx.values())} imagens encontradas em {pasta}")

    convertidos = {}
    for js in sorted(pasta.rglob("*.json")):
        split = qual_split(js.name)
        if split is None or split in convertidos:
            continue
        try:
            coco = json.loads(js.read_text())
        except Exception:
            continue
        if "categories" not in coco:
            continue
        print(f"{js.relative_to(pasta)} -> {split}; classes da base: {[c['name'] for c in coco['categories']]}")
        novo, faltando, ignoradas = converter(coco, split, idx, pasta_img)
        convertidos[split] = novo
        print(f"  {len(novo['images'])} imagens, {len(novo['annotations'])} caixas mantidas"
              + (f", {faltando} imagens não encontradas" if faltando else ""))
        if ignoradas:
            print("  classes que ficaram de fora:", ignoradas)

    if "train" not in convertidos or "test" not in convertidos:
        sys.exit("Não achei os JSON de treino e teste. Rode o passo 13 e me mande a listagem que ele mostra.")
    if "val" not in convertidos:   # separa uma parte do treino para validação
        tr = convertidos["train"]
        imgs = list(tr["images"]); random.Random(0).shuffle(imgs)
        n = max(1, int(len(imgs) * a.frac_val))
        for split, lista in (("val", imgs[:n]), ("train", imgs[n:])):
            ids = {im["id"] for im in lista}
            convertidos[split] = {"images": lista, "categories": tr["categories"],
                                  "annotations": [x for x in tr["annotations"] if x["image_id"] in ids]}
        print(f"Sem validação na base: separei {n} imagens do treino")
    for split, coco in convertidos.items():
        (saida / "coco" / f"{split}.json").write_text(json.dumps(coco))
    resumo = {s: {"imagens": len(c["images"]), "caixas": len(c["annotations"])} for s, c in convertidos.items()}
    print("Pronto:", resumo)


if __name__ == "__main__":
    main()
