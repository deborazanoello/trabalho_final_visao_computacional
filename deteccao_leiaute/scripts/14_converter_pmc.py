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

Uso (direto do Hugging Face, no formato parquet em que a base está publicada):
  python 14_converter_pmc.py --hf Pengyu965/ChartDete-PMC2022 --saida dados_pmc
  python 14_converter_pmc.py --hf Pengyu965/ChartDete-PMC2022 --inspecionar   # mostra a estrutura
Uso com os arquivos COCO já baixados (versão do GitHub dos autores):
  python 14_converter_pmc.py --pmc bases_reais/pmc --saida dados_pmc
Saída: dados_pmc/imagens/ (atalhos para as imagens), dados_pmc/coco/{train,val,test}.json
e, se existir, dados_pmc/coco/test_barras.json.
"""
import argparse, json, os, random, sys
from pathlib import Path

# mesma lista e mesma ordem do gerador (CLASSES em 10_graficos_sinteticos.py)
CLASSES = ["titulo", "rotulo_eixo", "numero_eixo", "legenda", "area_grafico", "barra", "ponto", "linha", "fatia"]

# As 18 classes da ChartDete, na ordem dos números usados pela base (0 a 17)
CLASSES_CHARTDETE = ["x_title", "y_title", "plot_area", "other", "xlabel", "ylabel", "chart_title", "x_tick",
                     "y_tick", "legend_patch", "legend_label", "legend_title", "legend_area", "mark_label",
                     "value_label", "y_axis_area", "x_axis_area", "tick_grouping"]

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


# ---------------------------------------------------------------- leitura direto do Hugging Face (parquet)
def _achar(d, nomes):
    """Procura, numa linha (inclusive dentro de 'objects'), a primeira chave com um dos nomes."""
    for k in nomes:
        if k in d:
            return d[k]
    for v in d.values():
        if isinstance(v, dict):
            r = _achar(v, nomes)
            if r is not None:
                return r
    return None


def _nomes_das_classes(features):
    """Nomes das classes guardados no próprio formato (ClassLabel), se houver."""
    from datasets import ClassLabel, Sequence
    def busca(f):
        if isinstance(f, ClassLabel):
            return f.names
        if isinstance(f, Sequence):
            return busca(f.feature)
        if isinstance(f, dict):
            for k, v in f.items():
                if "categor" in k or "label" in k:
                    r = busca(v)
                    if r:
                        return r
            for v in f.values():
                r = busca(v)
                if r:
                    return r
        if isinstance(f, list) and f:
            return busca(f[0])
        return None
    return busca(dict(features))


def carregar_hf(repo, config, token=None):
    from datasets import load_dataset, load_from_disk
    if Path(repo).exists():                         # uma cópia salva em disco (usada nos testes)
        return load_from_disk(str(Path(repo) / config))
    return load_dataset(repo, config, token=token)


def converter_hf(ds, split_saida, pasta_img, xyxy, nomes):
    cats = [{"id": i + 1, "name": n} for i, n in enumerate(CLASSES)]
    cid = {n: i + 1 for i, n in enumerate(CLASSES)}
    coco = {"images": [], "annotations": [], "categories": cats}
    ignoradas = {}
    col_img = next(k for k, f in ds.features.items() if f.__class__.__name__ == "Image")
    for i, linha in enumerate(ds):
        img = linha[col_img].convert("RGB")
        nome = f"{split_saida}_{i:05d}.png"
        img.save(pasta_img / nome)
        W, H = img.size
        iid = i + 1
        coco["images"].append({"id": iid, "file_name": nome, "width": W, "height": H})
        caixas = _achar(linha, ["bbox", "bboxes", "boxes"]) or []
        cats_linha = _achar(linha, ["category", "categories", "category_id", "label", "labels"]) or []
        for b, c in zip(caixas, cats_linha):
            nome_c = c if isinstance(c, str) else (nomes[int(c)] if int(c) < len(nomes) else str(c))
            classe = MAPA.get(nome_c)
            if classe is None:
                ignoradas[nome_c] = ignoradas.get(nome_c, 0) + 1
                continue
            x, y, w, h = [float(v) for v in b]
            if xyxy:
                w, h = w - x, h - y
            x, y = max(0.0, x), max(0.0, y)
            w, h = min(w, W - x), min(h, H - y)
            if w > 1 and h > 1:
                coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": iid, "category_id": cid[classe],
                                            "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0})
    return coco, ignoradas


def main_hf(a):
    import os
    token = os.environ.get("HF_TOKEN")
    saida = Path(a.saida); (saida / "coco").mkdir(parents=True, exist_ok=True)
    pasta_img = saida / "imagens"; pasta_img.mkdir(exist_ok=True)
    dd = carregar_hf(a.hf, "element_detection", token)
    print("Partes da base:", {k: len(v) for k, v in dd.items()})
    primeiro = next(iter(dd.values()))
    nomes = _nomes_das_classes(primeiro.features)
    if a.inspecionar:
        print("Formato:", primeiro.features)
        linha = primeiro[0]
        print("Primeira linha (sem a imagem):", {k: v for k, v in linha.items() if k != "image"})
        print("Nomes das classes no formato:", nomes)
        return
    if not nomes:
        nomes = CLASSES_CHARTDETE
        print("Aviso: a base guarda só os números das classes; usando a ordem do artigo da ChartDete.")
    convertidos = {}
    for split, ds in dd.items():
        nome = {"validation": "val", "valid": "val"}.get(split, split)
        coco, ign = converter_hf(ds, nome, pasta_img, a.xyxy, nomes)
        convertidos[nome] = coco
        print(f"{split}: {len(coco['images'])} imagens, {len(coco['annotations'])} caixas mantidas; fora: {ign}")
    try:
        bars = carregar_hf(a.hf, "bar_detection", token)
        teste = bars.get("test") or next(iter(bars.values()))
        nomes_b = _nomes_das_classes(teste.features) or ["bar"]
        coco, ign = converter_hf(teste, "test_barras", pasta_img, a.xyxy, nomes_b)
        convertidos["test_barras"] = coco
        print(f"bar_detection: {len(coco['images'])} imagens, {len(coco['annotations'])} barras; fora: {ign}")
    except Exception as e:
        print("Sem as barras (bar_detection):", e)
    return convertidos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pmc", default=None, help="pasta com os arquivos COCO já baixados")
    ap.add_argument("--hf", default=None, help="repositório no Hugging Face, por exemplo Pengyu965/ChartDete-PMC2022")
    ap.add_argument("--inspecionar", action="store_true", help="só mostra a estrutura da base (com --hf)")
    ap.add_argument("--xyxy", action="store_true", help="se as caixas da base vierem como x0, y0, x1, y1")
    ap.add_argument("--saida", default="dados_pmc")
    ap.add_argument("--frac-val", type=float, default=0.1, help="se não houver validação, separa do treino")
    a = ap.parse_args()
    if a.hf:
        convertidos = main_hf(a)
        if not convertidos:
            return
        finalizar(convertidos, Path(a.saida), a.frac_val)
        return
    if not a.pmc:
        sys.exit("Informe --hf (direto do Hugging Face) ou --pmc (pasta com os arquivos COCO).")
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

    finalizar(convertidos, saida, a.frac_val)


def finalizar(convertidos, saida, frac_val):
    if "train" not in convertidos or "test" not in convertidos:
        sys.exit("Não achei as partes de treino e teste. Rode com --inspecionar e me mande o que aparecer.")
    if "val" not in convertidos:   # separa uma parte do treino para validação
        tr = convertidos["train"]
        imgs = list(tr["images"]); random.Random(0).shuffle(imgs)
        n = max(1, int(len(imgs) * frac_val))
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
