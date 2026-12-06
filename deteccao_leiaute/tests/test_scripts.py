"""
Testes que rodam sem GPU e sem baixar a DocLayNet:
  - o passo 1 converte uma DocLayNet em miniatura (sintética) para COCO e YOLO;
  - o passo 5 gera as caixas de fórmulas a partir de um artigo LaTeX de exemplo;
  - o passo 6 mede concordância 1,0 entre uma anotação e ela mesma.
Os passos de treino (2 e 3) e a avaliação (4) precisam de torch e são testados no Colab.
"""
import json, shutil, subprocess, sys
from pathlib import Path

import cv2
import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def rodar(script, *args):
    return subprocess.run([sys.executable, str(SCRIPTS / script), *map(str, args)],
                          check=True, capture_output=True, text=True).stdout


def test_preparar_doclaynet(tmp_path):
    base = tmp_path / "DocLayNet"
    (base / "COCO").mkdir(parents=True); (base / "PNG").mkdir()
    cats = [{"id": i + 1, "name": n} for i, n in enumerate(["Formula", "Table", "Text"])]
    for split in ["train", "val", "test"]:
        imgs, anots = [], []
        for i in range(4):
            nome = f"{split}{i}.png"
            cv2.imwrite(str(base / "PNG" / nome), np.full((100, 200, 3), 255, np.uint8))
            cat = "scientific_articles" if i < 3 else "patents"
            imgs.append({"id": i, "file_name": nome, "width": 200, "height": 100, "doc_category": cat})
            anots.append({"id": i, "image_id": i, "category_id": 2, "bbox": [20, 10, 100, 50]})
        (base / "COCO" / f"{split}.json").write_text(json.dumps({"images": imgs, "annotations": anots, "categories": cats}))
    saida = tmp_path / "dados"
    rodar("01_preparar_doclaynet.py", "--doclaynet", base, "--saida", saida, "--max-train", 2)
    treino = json.loads((saida / "coco" / "train.json").read_text())
    assert len(treino["images"]) == 2
    assert all(im["doc_category"] == "scientific_articles" for im in treino["images"])
    assert len(json.loads((saida / "coco" / "test.json").read_text())["images"]) == 3
    # Fração do treino: 50% das 3 páginas de artigos = 2 (arredondado).
    rodar("01_preparar_doclaynet.py", "--doclaynet", base, "--saida", tmp_path / "frac", "--frac-train", 0.5)
    assert len(json.loads((tmp_path / "frac" / "coco" / "train.json").read_text())["images"]) == 2
    # Rodar de novo na mesma pasta com menos páginas não deixa imagens velhas para o treino.
    rodar("01_preparar_doclaynet.py", "--doclaynet", base, "--saida", tmp_path / "frac", "--max-train", 1)
    assert len(list((tmp_path / "frac" / "yolo" / "images" / "train").iterdir())) == 1
    rotulo = next((saida / "yolo" / "labels" / "train").glob("*.txt")).read_text().split()
    # Table é a classe 1; centro (70, 35) e tamanho (100, 50) normalizados por 200 x 100.
    assert rotulo == ["1", "0.350000", "0.350000", "0.500000", "0.500000"]
    assert "2: Text" in (saida / "yolo" / "data.yaml").read_text()


ARTIGO = r"""
\documentclass{article}
\usepackage[utf8]{inputenc}
\usepackage{amsmath,amssymb}
\usepackage[colorlinks=true,linkcolor=red]{hyperref}
\usepackage{xcolor}
\begin{document}
\section{Introdução}\label{sec:a}
Seja $x \in \mathbb{R}$ um número e $f(x) = x^2 + 1$ uma função. Veja a Seção~\ref{sec:a}.
Um texto em \textcolor{red}{vermelho que não é fórmula} não deve virar caixa.
\begin{equation}
E = mc^2 + \sum_{i=1}^{n} \alpha_i
\end{equation}
Mais texto com $\alpha$ e $\beta$ no meio da frase, e depois
\[ \int_0^1 g(t)\,dt = 1. \]
\end{document}
"""


@pytest.mark.skipif(not shutil.which("pdflatex") or not shutil.which("pdftoppm"),
                    reason="precisa de pdflatex e pdftoppm")
def test_rotulos_latex(tmp_path):
    (tmp_path / "fontes" / "artigo1").mkdir(parents=True)
    (tmp_path / "fontes" / "artigo1" / "main.tex").write_text(ARTIGO)
    rodar("05_rotulos_latex.py", "--artigos", tmp_path / "fontes", "--saida", tmp_path / "saida", "--amostra", 1)
    coco = json.loads((tmp_path / "saida" / "rotulos.json").read_text())
    n_inline = sum(a["category_id"] == 1 for a in coco["annotations"])
    n_display = sum(a["category_id"] == 2 for a in coco["annotations"])
    # 4 fórmulas na linha; o texto vermelho, o link vermelho e o número "(1)" não contam.
    assert (n_inline, n_display) == (4, 2)


def test_concordancia_identica(tmp_path):
    coco = {"images": [{"id": 1, "file_name": "a.png"}],
            "categories": [{"id": 1, "name": "formula_inline"}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 30, 12]}]}
    arq = tmp_path / "a.json"; arq.write_text(json.dumps(coco))
    saida = rodar("06_concordancia.py", "--a", arq, "--b", arq)
    assert "1.000" in saida


def test_preparar_a_partir_do_zip(tmp_path):
    import zipfile
    cats = [{"id": 1, "name": "Table"}]
    arq = tmp_path / "DocLayNet_core.zip"
    _, png = cv2.imencode(".png", np.full((50, 50, 3), 255, np.uint8))
    with zipfile.ZipFile(arq, "w") as z:
        for split in ["train", "val", "test"]:
            imgs = [{"id": i, "file_name": f"{split}{i}.png", "width": 50, "height": 50,
                     "doc_category": "scientific_articles"} for i in range(3)]
            z.writestr(f"COCO/{split}.json", json.dumps({"images": imgs, "annotations": [], "categories": cats}))
            for im in imgs:
                z.writestr(f"PNG/{im['file_name']}", png.tobytes())
    base = tmp_path / "DocLayNet"
    rodar("01_preparar_doclaynet.py", "--zip", arq, "--doclaynet", base, "--saida", tmp_path / "dados", "--max-train", 2)
    assert len(list((base / "PNG").glob("train*.png"))) == 2       # só as sorteadas
    assert len(list((tmp_path / "dados" / "yolo" / "images" / "test").glob("*.png"))) == 3


def test_varios_tipos(tmp_path):
    base = tmp_path / "DocLayNet"
    (base / "COCO").mkdir(parents=True); (base / "PNG").mkdir()
    cats = [{"id": 1, "name": "Text"}]
    tipos = ["scientific_articles", "manuals", "patents"]
    for split in ["train", "val", "test"]:
        imgs = []
        for i, tipo in enumerate(tipos):
            nome = f"{split}{i}.png"
            cv2.imwrite(str(base / "PNG" / nome), np.full((20, 20, 3), 255, np.uint8))
            imgs.append({"id": i, "file_name": nome, "width": 20, "height": 20, "doc_category": tipo})
        (base / "COCO" / f"{split}.json").write_text(json.dumps({"images": imgs, "annotations": [], "categories": cats}))
    saida = tmp_path / "dados"
    rodar("01_preparar_doclaynet.py", "--doclaynet", base, "--saida", saida, "--categoria", "todas")
    assert len(json.loads((saida / "coco" / "train.json").read_text())["images"]) == 3
    assert (saida / "coco" / "test_manuals.json").exists()
    rodar("01_preparar_doclaynet.py", "--doclaynet", base, "--saida", tmp_path / "d2", "--categoria", "manuals,patents")
    assert len(json.loads((tmp_path / "d2" / "coco" / "train.json").read_text())["images"]) == 2


def test_marcacoes_sinteticas(tmp_path):
    base = tmp_path / "DocLayNet"; (base / "PNG").mkdir(parents=True)
    coco_dir = tmp_path / "coco"; coco_dir.mkdir()
    cats = [{"id": 1, "name": "Text"}]
    for split in ["train", "val", "test"]:
        img = np.full((600, 600, 3), 255, np.uint8)
        for l in range(8):
            cv2.putText(img, "texto de exemplo na linha", (60, 80 + 30 * l), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        cv2.imwrite(str(base / "PNG" / f"{split}.png"), img)
        coco = {"images": [{"id": 1, "file_name": f"{split}.png", "width": 600, "height": 600}],
                "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [55, 60, 400, 240]}],
                "categories": cats}
        (coco_dir / f"{split}.json").write_text(json.dumps(coco))
    rodar("07_marcacoes_sinteticas.py", "--coco", coco_dir, "--png", base / "PNG", "--saida", tmp_path / "m",
          "--digitalizar", "--fontes", tmp_path / "sem_fontes", "--marcas-por-pagina", "3", "3")
    novo = json.loads((tmp_path / "m" / "coco" / "train.json").read_text())
    nomes = {c["id"]: c["name"] for c in novo["categories"]}
    tipos = [nomes[a["category_id"]] for a in novo["annotations"]]
    assert tipos.count("Text") == 1                         # a caixa original continua
    assert sum(t in ("marca_texto", "sublinhado", "circulo") for t in tipos) == 3
    assert "escrita_mao" in (tmp_path / "m" / "yolo" / "data.yaml").read_text()


def test_graficos_e_leitura(tmp_path):
    if not shutil.which("tesseract"):
        pytest.skip("precisa do tesseract")
    saida = tmp_path / "graf"
    rodar("10_graficos_sinteticos.py", "--saida", saida, "--n-train", 2, "--n-val", 1, "--n-test", 30, "--semente", 5)
    coco = json.loads((saida / "coco" / "test.json").read_text())
    assert {im["tipo_grafico"] for im in coco["images"]} <= {"barras", "linhas", "dispersao", "pizza"}
    assert "numero_eixo" in (saida / "yolo" / "data.yaml").read_text()
    subprocess.run([sys.executable, str(SCRIPTS / "11_ler_grafico.py"), "--coco", str(saida / "coco" / "test.json"),
                    "--png", str(saida / "png"), "--usar-gabarito"], check=True, cwd=tmp_path, capture_output=True)
    res = json.loads((tmp_path / "resultados_leitura_graficos_gabarito.json").read_text())
    assert res["acuracia_tipo_grafico"] == 1.0
    if res["graficos_de_barras_lidos"]:
        assert res["erro_relativo_mediano"] < 0.05     # com as caixas certas, a leitura erra pouco


def test_defeitos_e_robustez(tmp_path):
    saida = tmp_path / "graf"
    rodar("10_graficos_sinteticos.py", "--saida", saida, "--n-train", 6, "--n-val", 1, "--n-test", 4,
          "--defeitos", 1.0, "--robustez", "--semente", 2)
    for nivel in ["sem_defeito", "sombra_forte", "corte_30", "cobertura", "escaneamento"]:
        coco = json.loads((saida / "coco" / f"test_{nivel}.json").read_text())
        assert len(coco["images"]) == 4
        for im in coco["images"]:
            img = cv2.imread(str(saida / "png_robustez" / im["file_name"]))
            assert img.shape[:2] == (im["height"], im["width"])
        # nenhuma caixa sai da imagem depois do defeito
        tam = {im["id"]: (im["width"], im["height"]) for im in coco["images"]}
        for a in coco["annotations"]:
            x, y, w, h = a["bbox"]; W, H = tam[a["image_id"]]
            assert x >= -1 and y >= -1 and x + w <= W + 1 and y + h <= H + 1
    sem = json.loads((saida / "coco" / "test_sem_defeito.json").read_text())
    cortado = json.loads((saida / "coco" / "test_corte_30.json").read_text())
    assert len(cortado["annotations"]) < len(sem["annotations"])      # o corte tira partes


def test_avaliacao_com_o_gabarito_da_map_1(tmp_path):
    pytest.importorskip("pycocotools")
    import importlib
    sys.path.insert(0, str(SCRIPTS))
    avaliacao = importlib.import_module("04_avaliar")
    from pycocotools.coco import COCO
    rodar("10_graficos_sinteticos.py", "--saida", tmp_path / "g", "--n-train", 1, "--n-val", 1, "--n-test", 5)
    gt = COCO(str(tmp_path / "g" / "coco" / "test.json"))
    nomes = {c["id"]: c["name"] for c in gt.loadCats(gt.getCatIds())}
    prev = [(a["image_id"], nomes[a["category_id"]], a["bbox"], 1.0) for a in gt.loadAnns(gt.getAnnIds())]
    res = avaliacao.avaliar(gt, prev, {})
    assert res["mAP@[.5:.95]"] > 0.99
