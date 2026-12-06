"""
Passo 10: gera gráficos sintéticos com o matplotlib, já com as caixas de cada parte.

Mesma ideia das marcações do passo 7: como o programa desenha o gráfico, ele sabe onde ficou
cada parte e quais valores foram usados, então as caixas e as respostas saem prontas.

Tipos de gráfico: barras, linhas, dispersão e pizza, com cores, tamanhos, número de séries,
escalas (inclusive logarítmica) e estilos sorteados.
Classes detectadas:
  titulo, rotulo_eixo (nome do eixo), numero_eixo (os números das marcas), legenda,
  area_grafico, barra, ponto, linha, fatia
Cada imagem guarda também, no COCO, o tipo do gráfico e os dados verdadeiros (para o passo 11).

Defeitos (para o modelo aprender a lidar com gráficos reais, que não são perfeitos):
  corte        recorta um lado do gráfico (as caixas são recortadas junto; partes que somem saem)
  cobertura    cobre pedaços com retângulos (como algo colado por cima)
  sombra       escurece parte da imagem com um gradiente ou uma mancha irregular
  escaneamento a simulação de escaneamento do passo 7 (rotação, papel, borrão, ruído, JPEG)
--defeitos 0.5 aplica uma mistura sorteada desses defeitos em 50% das imagens de treino e validação.
--robustez gera também testes em níveis, com as mesmas imagens: test_<nivel>.json, para medir até onde
o modelo aguenta (sem defeito, sombra leve e forte, corte de 10% e 30%, cobertura, escaneamento).

Uso:
  python 10_graficos_sinteticos.py --saida /kaggle/working/graficos --n-train 3000 --n-val 300 --n-test 500
  python 10_graficos_sinteticos.py --saida ... --defeitos 0.5 --robustez
Saída: <saida>/coco/{train,val,test}.json, <saida>/png/, <saida>/yolo/ (com data.yaml)
"""
import argparse, importlib, json, random, string, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
preparar = importlib.import_module("01_preparar_doclaynet")

CLASSES = ["titulo", "rotulo_eixo", "numero_eixo", "legenda", "area_grafico", "barra", "ponto", "linha", "fatia"]
TIPOS = ["barras", "linhas", "dispersao", "pizza"]
PALETAS = ["tab10", "Set2", "Dark2", "viridis", "plasma", "Paired"]
NOMES_EIXO_X = ["Ano", "Época", "Tamanho da amostra", "Grupo", "Tempo (s)", "Mês", "Método", "Nível"]
NOMES_EIXO_Y = ["Acurácia (%)", "Tempo (ms)", "Erro", "Número de casos", "Custo (R$)", "Perda", "F1", "Valor"]
TITULOS = ["Resultados por método", "Desempenho ao longo do tempo", "Comparação entre grupos",
           "Distribuição dos casos", "Evolução do erro", "Figura 3", "Custo por cenário", ""]


def nome_categoria(rng):
    return rng.choice([rng.choice(string.ascii_uppercase) + str(rng.randint(1, 9)),
                       rng.choice(["Base", "Novo", "Ctrl", "Exp", "GPT", "SVM", "RF", "CNN", "Alfa", "Beta"]),
                       str(rng.randint(2010, 2026))])


def caixa(bb, altura):
    """Converte uma caixa do matplotlib (origem embaixo) para [x, y, w, h] da imagem (origem em cima)."""
    x0, y0, x1, y1 = bb.x0, bb.y0, bb.x1, bb.y1
    return [float(x0), float(altura - y1), float(x1 - x0), float(y1 - y0)]


def gerar_grafico(rng, caminho):
    tipo = rng.choice(TIPOS)
    largura, alt = rng.uniform(4.5, 8), rng.uniform(3.2, 5.5)
    dpi = rng.choice([90, 100, 120])
    fig, ax = plt.subplots(figsize=(largura, alt), dpi=dpi)
    tamanho_fonte = rng.uniform(8, 13)
    plt.rcParams.update({"font.size": tamanho_fonte})
    cores = plt.get_cmap(rng.choice(PALETAS))(np.linspace(0, 0.9, 6))
    n_series = rng.randint(1, 3)
    escala = rng.choice([1, 10, 100, 1000])
    dados = {"tipo": tipo, "series": []}
    partes = []   # (classe, artista ou bbox)

    if tipo == "barras":
        n_cat = rng.randint(3, 7)
        cats = [nome_categoria(rng) for _ in range(n_cat)]
        x = np.arange(n_cat)
        w = 0.8 / n_series
        for s in range(n_series):
            vals = [round(rng.uniform(0.15, 1.0) * escala, 2) for _ in range(n_cat)]
            barras = ax.bar(x + s * w - 0.4 + w / 2, vals, w * rng.uniform(0.8, 1.0), color=cores[s],
                            label=f"Série {s + 1}", edgecolor=rng.choice([None, "black"]))
            partes += [("barra", b) for b in barras]
            dados["series"].append({"nome": f"Série {s + 1}", "valores": vals})
        ax.set_xticks(x); ax.set_xticklabels(cats)
        dados["categorias"] = cats
    elif tipo in ("linhas", "dispersao"):
        n_pts = rng.randint(5, 15)
        xs = np.sort(np.round(np.random.default_rng(rng.randint(0, 10**6)).uniform(0, 10, n_pts), 2))
        log = rng.random() < 0.2
        for s in range(n_series):
            base = rng.uniform(0.2, 1.0) * escala
            inclin = rng.uniform(-0.08, 0.15) * escala
            ys = np.abs(base + inclin * xs + np.random.default_rng(rng.randint(0, 10**6)).normal(0, 0.05 * escala, n_pts)) + 0.01 * escala
            if tipo == "linhas":
                (linha,) = ax.plot(xs, ys, color=cores[s], marker=rng.choice(["o", "s", "^", None]),
                                   linewidth=rng.uniform(1, 2.5), label=f"Série {s + 1}")
                partes.append(("linha", linha))
            else:
                pts = ax.scatter(xs, ys, color=cores[s], s=rng.uniform(15, 60), label=f"Série {s + 1}",
                                 marker=rng.choice(["o", "s", "^"]))
                partes.append(("pontos", (pts, xs, ys)))
            dados["series"].append({"nome": f"Série {s + 1}", "x": xs.tolist(), "y": ys.round(3).tolist()})
        if log:
            ax.set_yscale("log")
        dados["escala_y"] = "log" if log else "linear"
    else:  # pizza
        n_fatias = rng.randint(3, 6)
        vals = [round(rng.uniform(5, 40), 1) for _ in range(n_fatias)]
        cats = [nome_categoria(rng) for _ in range(n_fatias)]
        com_rotulos = rng.random() < 0.6
        fatias, *_ = ax.pie(vals, labels=cats if com_rotulos else None, colors=cores[:n_fatias],
                            autopct="%1.0f%%" if rng.random() < 0.5 else None, startangle=rng.randint(0, 360))
        partes += [("fatia", f) for f in fatias]
        dados["series"].append({"nome": "Série 1", "valores": vals}); dados["categorias"] = cats
        # pizza às vezes com legenda, mas só quando as fatias têm nome (senão a legenda sai vazia)
        n_series = 2 if com_rotulos and rng.random() < 0.5 else 1

    if tipo != "pizza":
        if dados.get("escala_y") != "log":
            ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        if rng.random() < 0.85:
            ax.set_xlabel(rng.choice(NOMES_EIXO_X))
        if rng.random() < 0.85:
            ax.set_ylabel(rng.choice(NOMES_EIXO_Y))
        if rng.random() < 0.5:
            ax.grid(alpha=rng.uniform(0.2, 0.6))
        if rng.random() < 0.4:
            ax.spines[["top", "right"]].set_visible(False)
    titulo = rng.choice(TITULOS)
    if titulo:
        ax.set_title(titulo)
    legenda = ax.legend(loc=rng.choice(["best", "upper left", "upper right", "lower right"])) if n_series > 1 else None
    fig.tight_layout()
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.canvas.get_width_height()
    anots = []

    def add(classe, bb):
        x, y, w, h = caixa(bb, H)
        x, y = max(0.0, x), max(0.0, y)
        w, h = min(w, W - x), min(h, H - y)
        if w > 1 and h > 1:
            anots.append((classe, [x, y, w, h]))

    if titulo:
        add("titulo", ax.title.get_window_extent(r))
    if tipo != "pizza":
        add("area_grafico", ax.get_window_extent(r))
        for rot in (ax.xaxis.label, ax.yaxis.label):
            if rot.get_text():
                add("rotulo_eixo", rot.get_window_extent(r))
        limites = ax.get_window_extent(r)
        for eixo, marcas_eixo in (("x", ax.get_xticklabels()), ("y", ax.get_yticklabels())):
            for marca in marcas_eixo:
                if not (marca.get_visible() and marca.get_text().strip()):
                    continue
                bb = marca.get_window_extent(r)
                # só as marcas que ficam ao longo da área do gráfico (o matplotlib cria algumas fora dela)
                centro = (bb.x0 + bb.x1) / 2 if eixo == "x" else (bb.y0 + bb.y1) / 2
                ini, fim = (limites.x0, limites.x1) if eixo == "x" else (limites.y0, limites.y1)
                if ini - 3 <= centro <= fim + 3:
                    add("numero_eixo", bb)
    if legenda is not None:
        add("legenda", legenda.get_window_extent(r))
    for classe, art in partes:
        if classe == "pontos":
            pts, xs, ys = art
            tam = np.sqrt(pts.get_sizes()[0]) * dpi / 72
            for px, py in ax.transData.transform(np.column_stack([xs, ys])):
                bb = matplotlib.transforms.Bbox([[px - tam / 2 - 1, py - tam / 2 - 1], [px + tam / 2 + 1, py + tam / 2 + 1]])
                add("ponto", bb)
        else:
            add(classe, art.get_window_extent(r))
    fig.savefig(caminho, dpi=dpi)
    plt.close(fig)
    return W, H, anots, dados


# ---------------------------------------------------------------- defeitos
def recortar_caixas(anots, x0, y0, x1, y1, minimo=0.3):
    """Ajusta as caixas a um recorte da imagem; descarta as que ficaram com menos de `minimo` da área."""
    novas = []
    for classe, (x, y, w, h) in anots:
        a0, b0 = max(x, x0), max(y, y0)
        a1, b1 = min(x + w, x1), min(y + h, y1)
        if a1 - a0 > 1 and b1 - b0 > 1 and (a1 - a0) * (b1 - b0) >= minimo * w * h:
            novas.append((classe, [a0 - x0, b0 - y0, a1 - a0, b1 - b0]))
    return novas


def corte(img, anots, rng, frac):
    H, W = img.shape[:2]
    lado = rng.choice(["esquerda", "direita", "cima", "baixo"])
    dx, dy = int(W * frac), int(H * frac)
    x0, y0, x1, y1 = {"esquerda": (dx, 0, W, H), "direita": (0, 0, W - dx, H),
                      "cima": (0, dy, W, H), "baixo": (0, 0, W, H - dy)}[lado]
    return img[y0:y1, x0:x1].copy(), recortar_caixas(anots, x0, y0, x1, y1)


def cobertura(img, anots, rng, n=2):
    H, W = img.shape[:2]
    for _ in range(n):
        w, h = int(W * rng.uniform(0.1, 0.25)), int(H * rng.uniform(0.1, 0.25))
        x, y = rng.randint(0, W - w), rng.randint(0, H - h)
        img[y:y + h, x:x + w] = rng.choice([255, 235, 200])
        # parte que ficou coberta em mais de 70% deixa de ser visível
        novas = []
        for classe, (a, b, c, d) in anots:
            ix = max(0, min(a + c, x + w) - max(a, x)); iy = max(0, min(b + d, y + h) - max(b, y))
            if ix * iy < 0.7 * c * d:
                novas.append((classe, [a, b, c, d]))
        anots = novas
    return img, anots


def sombra(img, rng, forca):
    H, W = img.shape[:2]
    if rng.random() < 0.5:     # gradiente, como luz vindo de um lado
        g = np.linspace(1 - forca, 1, W) if rng.random() < 0.5 else np.linspace(1, 1 - forca, W)
        mascara = np.tile(g, (H, 1))
    else:                      # mancha irregular, como a sombra de uma mão
        mascara = np.ones((H, W), np.float32)
        cx, cy = rng.randint(0, W), rng.randint(0, H)
        cv2.ellipse(mascara, (cx, cy), (int(W * rng.uniform(0.2, 0.5)), int(H * rng.uniform(0.2, 0.5))),
                    rng.uniform(0, 180), 0, 360, 1 - forca, -1)
        mascara = cv2.GaussianBlur(mascara, (0, 0), sigmaX=max(W, H) / 12)
    return (img.astype(np.float32) * mascara[..., None]).clip(0, 255).astype(np.uint8)


NIVEIS = {   # nome: lista de (defeito, intensidade)
    "sem_defeito": [],
    "sombra_leve": [("sombra", 0.25)], "sombra_forte": [("sombra", 0.55)],
    "corte_10": [("corte", 0.10)], "corte_30": [("corte", 0.30)],
    "cobertura": [("cobertura", 2)],
    "escaneamento": [("escaneamento", None)],
}


def aplicar(img, anots, defeitos, rng, marcas):
    for defeito, intensidade in defeitos:
        if defeito == "corte":
            img, anots = corte(img, anots, rng, intensidade)
        elif defeito == "cobertura":
            img, anots = cobertura(img, anots, rng, intensidade)
        elif defeito == "sombra":
            img = sombra(img, rng, intensidade)
        elif defeito == "escaneamento":
            img, caixas = marcas.digitalizar(img, [b for _, b in anots], rng)
            anots = [(c, b) for (c, _), b in zip(anots, caixas)]
    return img, anots


def sortear_defeitos(rng):
    opcoes = [("sombra", rng.uniform(0.15, 0.6)), ("corte", rng.uniform(0.05, 0.35)),
              ("cobertura", rng.randint(1, 3)), ("escaneamento", None)]
    rng.shuffle(opcoes)
    return opcoes[:rng.randint(1, 2)]


def gerar_niveis(saida, nome, anots, dados, rng, marcas, img_id, niveis_coco, cats, cid):
    """A mesma imagem de teste em cada nível de defeito, para comparar só o efeito do defeito."""
    pasta = saida / "png_robustez"; pasta.mkdir(exist_ok=True)
    original = cv2.imread(str(saida / "png" / nome))
    for nivel, defeitos in NIVEIS.items():
        img, novas = aplicar(original.copy(), list(anots), defeitos, rng, marcas)
        arquivo = f"{nivel}_{nome}"
        cv2.imwrite(str(pasta / arquivo), img)
        coco = niveis_coco[nivel]
        coco["images"].append({"id": img_id, "file_name": arquivo, "width": img.shape[1], "height": img.shape[0],
                               "tipo_grafico": dados["tipo"], "dados": dados, "nivel": nivel})
        for classe, b in novas:
            coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": img_id,
                                        "category_id": cid[classe], "bbox": b, "area": b[2] * b[3], "iscrowd": 0})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--digitalizar", action="store_true", help="simula escaneamento em metade das imagens")
    ap.add_argument("--defeitos", type=float, default=0.0,
                    help="fração das imagens de treino e validação com defeitos sorteados (ex.: 0.5)")
    ap.add_argument("--robustez", action="store_true", help="gera também os testes em níveis de defeito")
    ap.add_argument("--semente", type=int, default=3)
    a = ap.parse_args()
    rng = random.Random(a.semente)
    saida = Path(a.saida); (saida / "png").mkdir(parents=True, exist_ok=True); (saida / "coco").mkdir(exist_ok=True)
    cats = [{"id": i + 1, "name": n} for i, n in enumerate(CLASSES)]
    cid = {n: i + 1 for i, n in enumerate(CLASSES)}
    marcas = importlib.import_module("07_marcacoes_sinteticas")
    niveis_coco = {nivel: {"images": [], "annotations": [], "categories": cats} for nivel in NIVEIS}
    for split, n in [("train", a.n_train), ("val", a.n_val), ("test", a.n_test)]:
        coco = {"images": [], "annotations": [], "categories": cats}
        for i in range(n):
            nome = f"{split}_{i:05d}.png"
            W, H, anots, dados = gerar_grafico(rng, saida / "png" / nome)
            if split == "test" and a.robustez:
                gerar_niveis(saida, nome, anots, dados, rng, marcas, i + 1, niveis_coco, cats, cid)
            if split != "test" and a.defeitos and rng.random() < a.defeitos:
                img = cv2.imread(str(saida / "png" / nome))
                defeitos = sortear_defeitos(rng)
                img, anots = aplicar(img, anots, defeitos, rng, marcas)
                cv2.imwrite(str(saida / "png" / nome), img)
                H, W = img.shape[:2]
                dados["defeitos"] = [d for d, _ in defeitos]
            if a.digitalizar and rng.random() < 0.5:
                img = cv2.imread(str(saida / "png" / nome))
                img, caixas = marcas.digitalizar(img, [b for _, b in anots], rng)
                anots = [(c, b) for (c, _), b in zip(anots, caixas)]
                cv2.imwrite(str(saida / "png" / nome), img)
                dados["digitalizado"] = True
            coco["images"].append({"id": i + 1, "file_name": nome, "width": W, "height": H,
                                   "tipo_grafico": dados["tipo"], "dados": dados})
            for classe, b in anots:
                coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": i + 1,
                                            "category_id": cid[classe], "bbox": b, "area": b[2] * b[3], "iscrowd": 0})
        (saida / "coco" / f"{split}.json").write_text(json.dumps(coco))
        nomes = preparar.para_yolo(coco, saida / "png", saida / "yolo", split)
        tipos = {}
        for im in coco["images"]:
            tipos[im["tipo_grafico"]] = tipos.get(im["tipo_grafico"], 0) + 1
        print(f"{split}: {n} gráficos {tipos}, {len(coco['annotations'])} caixas")
    if a.robustez:
        for nivel, coco in niveis_coco.items():
            (saida / "coco" / f"test_{nivel}.json").write_text(json.dumps(coco))
        print("Testes em níveis:", ", ".join(f"test_{n}.json" for n in NIVEIS), "(imagens em png_robustez/)")
    yaml = [f"path: {(saida / 'yolo').resolve()}", "train: images/train", "val: images/val", "test: images/test",
            "names:"] + [f"  {i}: {n}" for i, n in enumerate(nomes)]
    (saida / "yolo" / "data.yaml").write_text("\n".join(yaml) + "\n")


if __name__ == "__main__":
    main()
