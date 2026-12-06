"""
Passo 18: PlotQA, outro gerador sintético, convertido para as classes do nosso gerador.

O PlotQA tem 224 mil gráficos gerados por programa a partir de dados reais (barras, linhas e
pontos), com as caixas de cada parte. Ele faz o papel de um segundo gerador sintético: com ele,
o passo 15 compara o nosso gerador com um gerador sintético grande e publicado.

Baixa do Hugging Face (cópia em Dodon/plotqa-dataset) só o necessário: o arquivo de anotações
do treino (cerca de 1,2 GB) e o pacote de imagens do treino (cerca de 4 GB), do qual extrai só
as imagens sorteadas. Precisa de bastante memória para ler as anotações: rode no Kaggle.

  python 18_converter_plotqa.py --saida dados_plotqa --n 3000
  python 18_converter_plotqa.py --inspecionar        # só mostra a estrutura do primeiro gráfico

Classes (mesmas do passo 10):
  title -> titulo; x_axis.label e y_axis.label -> rotulo_eixo; major_labels -> numero_eixo;
  legend -> legenda; plot_info -> area_grafico; models: barras -> barra, pontos -> ponto,
  linhas -> linha (uma caixa por série).
Depois, use a pasta no lugar do gerador no passo 15:
  python 15_real_vs_sintetico.py --sint dados_plotqa --real dados_pmc --n-real 50 200 0
Licença: CC BY 4.0 (segundo a cópia no Hugging Face); confira no repositório original do PlotQA.
"""
import argparse, json, random, tarfile
from pathlib import Path

CLASSES = ["titulo", "rotulo_eixo", "numero_eixo", "legenda", "area_grafico", "barra", "ponto", "linha", "fatia"]
REPO = "Dodon/plotqa-dataset"


def baixar(nome, pasta):
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(REPO, nome, repo_type="dataset", local_dir=pasta))


def para_xywh(b):
    """Aceita as formas de caixa mais comuns: {x,y,w,h}, {x0,y0,x1,y1}, [x,y,w,h]."""
    if b is None:
        return None
    if isinstance(b, dict):
        if {"x", "y", "w", "h"} <= set(b):
            return [float(b["x"]), float(b["y"]), float(b["w"]), float(b["h"])]
        if {"x", "y", "width", "height"} <= set(b):
            return [float(b["x"]), float(b["y"]), float(b["width"]), float(b["height"])]
        if {"x0", "y0", "x1", "y1"} <= set(b):
            return [float(b["x0"]), float(b["y0"]), float(b["x1"]) - float(b["x0"]), float(b["y1"]) - float(b["y0"])]
        if "bbox" in b:
            return para_xywh(b["bbox"])
    if isinstance(b, (list, tuple)) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b):
        return [float(v) for v in b]
    return None


def caixas_do_grafico(g):
    """Lista (classe, [x, y, w, h]) de um gráfico do PlotQA."""
    info = g.get("general_figure_info", {})
    out = []

    def add(classe, b):
        c = para_xywh(b)
        if c and c[2] > 1 and c[3] > 1:
            out.append((classe, c))

    add("titulo", info.get("title"))
    add("area_grafico", info.get("plot_info"))
    add("legenda", info.get("legend"))
    for eixo in ("x_axis", "y_axis"):
        e = info.get(eixo, {}) or {}
        add("rotulo_eixo", e.get("label"))
        for b in (e.get("major_labels", {}) or {}).get("bboxes", []) or []:
            add("numero_eixo", b)
    tipo = str(g.get("type", "")).lower()
    for m in g.get("models", []) or []:
        bbs = [para_xywh(b) for b in m.get("bboxes", []) or []]
        bbs = [b for b in bbs if b]
        if not bbs:
            continue
        if "bar" in tipo:
            for b in bbs:
                add("barra", b)
        elif "dot" in tipo or "scatter" in tipo:
            for b in bbs:
                add("ponto", b)
        elif "line" in tipo:
            x0 = min(b[0] for b in bbs); y0 = min(b[1] for b in bbs)
            x1 = max(b[0] + b[2] for b in bbs); y1 = max(b[1] + b[3] for b in bbs)
            add("linha", [x0, y0, x1 - x0, y1 - y0])
    return out


def nome_imagem(g, i):
    for k in ("image_index", "image_id", "id"):
        if k in g:
            return f"{g[k]}.png"
    return f"{i}.png"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default="dados_plotqa")
    ap.add_argument("--n", type=int, default=3000, help="gráficos sorteados (o nosso gerador usa 3.000 no treino)")
    ap.add_argument("--frac-val", type=float, default=0.1)
    ap.add_argument("--anotacoes", default=None, help="arquivo de anotações já baixado")
    ap.add_argument("--imagens", default=None, help="png_train.tar.gz já baixado, ou pasta com os PNG")
    ap.add_argument("--inspecionar", action="store_true")
    ap.add_argument("--semente", type=int, default=0)
    a = ap.parse_args()
    saida = Path(a.saida); bruto = saida / "bruto"
    bruto.mkdir(parents=True, exist_ok=True)

    arq = Path(a.anotacoes) if a.anotacoes else baixar("annotations_train.json", bruto)
    print("Lendo", arq, "(pode levar alguns minutos)")
    dados = json.loads(arq.read_text())
    if isinstance(dados, dict):   # algumas versões guardam a lista dentro de uma chave
        dados = next(v for v in dados.values() if isinstance(v, list))
    print(f"{len(dados)} gráficos nas anotações")
    if a.inspecionar:
        g = dados[0]
        print(json.dumps(g, indent=1)[:3000])
        print("\nCaixas reconhecidas no primeiro gráfico:", caixas_do_grafico(g))
        return

    rng = random.Random(a.semente)
    idx = rng.sample(range(len(dados)), min(a.n, len(dados)))
    escolhidos = {nome_imagem(dados[i], i): dados[i] for i in idx}

    pasta_png = saida / "png"; pasta_png.mkdir(exist_ok=True)
    origem = Path(a.imagens) if a.imagens else baixar("png_train.tar.gz", bruto)
    if origem.is_dir():
        for nome in escolhidos:
            if (origem / nome).exists() and not (pasta_png / nome).exists():
                (pasta_png / nome).symlink_to((origem / nome).resolve())
    else:
        print("Extraindo só as imagens sorteadas de", origem.name)
        with tarfile.open(origem) as t:
            for m in t:
                base = Path(m.name).name
                if base in escolhidos and m.isfile():
                    with t.extractfile(m) as f:
                        (pasta_png / base).write_bytes(f.read())

    from PIL import Image
    cats = [{"id": i + 1, "name": n} for i, n in enumerate(CLASSES)]
    cid = {n: i + 1 for i, n in enumerate(CLASSES)}
    nomes = sorted(n for n in escolhidos if (pasta_png / n).exists())
    print(f"{len(nomes)} imagens encontradas de {len(escolhidos)} sorteadas")
    rng.shuffle(nomes)
    n_val = max(1, int(len(nomes) * a.frac_val))
    (saida / "coco").mkdir(exist_ok=True)
    for split, lista in (("val", nomes[:n_val]), ("train", nomes[n_val:])):
        coco = {"images": [], "annotations": [], "categories": cats}
        for nome in lista:
            W, H = Image.open(pasta_png / nome).size
            iid = len(coco["images"]) + 1
            g = escolhidos[nome]
            coco["images"].append({"id": iid, "file_name": nome, "width": W, "height": H,
                                   "tipo_grafico": str(g.get("type", ""))})
            for classe, (x, y, w, h) in caixas_do_grafico(g):
                x, y = max(0.0, x), max(0.0, y)
                w, h = min(w, W - x), min(h, H - y)
                if w > 1 and h > 1:
                    coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": iid,
                                                "category_id": cid[classe], "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0})
        (saida / "coco" / f"{split}.json").write_text(json.dumps(coco))
        por = {n: sum(1 for x in coco["annotations"] if x["category_id"] == cid[n]) for n in CLASSES}
        print(f"{split}: {len(coco['images'])} gráficos, caixas por classe {por}")
    print("Confira algumas imagens com as caixas: python 00_explorar_dados.py (ARQ_COCO e PASTA_IMG desta pasta)")


if __name__ == "__main__":
    main()
