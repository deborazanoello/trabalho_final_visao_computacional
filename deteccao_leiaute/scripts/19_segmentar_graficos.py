"""
Passo 19: segmentação dos gráficos, ponto a ponto, com U-Net e SegNet.

A detecção (YOLO) desenha caixas; a segmentação diz, para cada pixel, o que ele é. Isso importa
para as partes que uma caixa descreve mal, como a linha de um gráfico de linhas ou os pontos de
uma dispersão, e é o que permitiria ao assistente destacar exatamente a região de uma imagem que
a pessoa precisa olhar.

As máscaras de treino saem de graça do gerador: cada gráfico é desenhado uma vez normal e, depois,
uma vez para cada grupo de partes, só com aquele grupo visível, em preto sobre branco. Classes:
  0 fundo   1 dados (linhas, pontos e barras)   2 texto (título, nomes e números dos eixos, legenda)
  3 estrutura (eixos, marcas, grade, moldura e símbolos da legenda)

Compara duas arquiteturas do programa da disciplina, treinadas e testadas nos mesmos gráficos:
  U-Net   codificador e decodificador com conexões de atalho (skip connections)
  SegNet  codificador e decodificador que reaproveita os índices do max pooling
Mede o IoU por classe no teste limpo e no teste com defeitos (sombra, ruído, compressão) e salva
exemplos em gráficos reais (sem gabarito, para ver a olho).

Uso:
  python 19_segmentar_graficos.py --saida seg_graficos --n-train 3000 --n-test 300 --epocas 25
  python 19_segmentar_graficos.py ... --reais dados_pmc/imagens graficos_arxiv/png   # exemplos reais
Saída: resultados_segmentacao.json, curva_segmentacao.png, exemplos_segmentacao/ e os modelos em
runs/segmentacao/.
"""
import argparse, io, json, random, time
from pathlib import Path

import numpy as np

CLASSES = ["fundo", "dados", "texto", "estrutura"]
CORES = np.array([[255, 255, 255], [220, 40, 40], [40, 90, 220], [60, 170, 60]], np.uint8)
TAM = (384, 256)   # largura, altura das imagens de treino


# ------------------------------------------------------------------ gerador com máscaras
def desenhar(rng):
    """Desenha um gráfico e devolve (imagem RGB, máscara de classes), do mesmo tamanho."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, FancyBboxPatch
    from matplotlib.spines import Spine
    from matplotlib.text import Text
    from matplotlib.collections import Collection

    tipo = rng.choice(["barras", "linhas", "dispersao"])
    fig, ax = plt.subplots(figsize=(rng.uniform(4.5, 7.5), rng.uniform(3.2, 5)), dpi=rng.choice([80, 100]))
    plt.rcParams.update({"font.size": rng.uniform(8, 12)})
    cores = plt.get_cmap(rng.choice(["tab10", "Set2", "Dark2", "viridis"]))(np.linspace(0, 0.9, 6))
    n_series = rng.randint(1, 3)
    dados = []
    if tipo == "barras":
        n = rng.randint(3, 7); x = np.arange(n); w = 0.8 / n_series
        for s in range(n_series):
            barras = ax.bar(x + s * w - 0.4 + w / 2, [rng.uniform(0.15, 1) for _ in range(n)], w * 0.9,
                            color=cores[s], label=f"S{s + 1}")
            dados += list(barras)
        ax.set_xticks(x); ax.set_xticklabels([f"C{i + 1}" for i in range(n)])
    else:
        xs = np.sort(np.array([rng.uniform(0, 10) for _ in range(rng.randint(6, 15))]))
        for s in range(n_series):
            ys = np.abs(rng.uniform(0.2, 1) + rng.uniform(-0.08, 0.15) * xs + np.array([rng.gauss(0, 0.05) for _ in xs]))
            if tipo == "linhas":
                (l,) = ax.plot(xs, ys, color=cores[s], marker=rng.choice(["o", "s", None]), linewidth=rng.uniform(1, 2.5), label=f"S{s + 1}")
                dados.append(l)
            else:
                dados.append(ax.scatter(xs, ys, color=cores[s], s=rng.uniform(15, 60), label=f"S{s + 1}"))
    if rng.random() < 0.85: ax.set_xlabel(rng.choice(["Ano", "Tempo (s)", "Época", "Grupo"]))
    if rng.random() < 0.85: ax.set_ylabel(rng.choice(["Valor", "Acurácia", "Custo (R$)", "Taxa"]))
    if rng.random() < 0.6: ax.set_title(rng.choice(["Resultados", "Comparação", "Evolução"]))
    if rng.random() < 0.5: ax.grid(alpha=rng.uniform(0.2, 0.6))
    if rng.random() < 0.4: ax.spines[["top", "right"]].set_visible(False)
    if n_series > 1: ax.legend(loc=rng.choice(["best", "upper left", "upper right"]))
    fig.tight_layout()

    def render():
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()

    img = render()
    # as folhas desenháveis (não os contêineres), menos os fundos da figura e dos eixos
    folhas = [a for a in fig.findobj() if isinstance(a, (Line2D, Patch, Text, Collection))
              and a is not fig.patch and a is not ax.patch]
    visivel = {a: a.get_visible() for a in folhas}
    texto = [a for a in folhas if isinstance(a, Text) and a.get_text().strip()]
    ids_dados = {id(a) for a in dados}
    estrutura = [a for a in folhas if id(a) not in ids_dados and not isinstance(a, Text)]
    mascara = np.zeros(img.shape[:2], np.uint8)
    for classe, grupo in ((3, estrutura), (2, texto), (1, dados)):   # dados por último: têm prioridade
        for a in folhas:
            a.set_visible(False)
        for a in grupo:
            if not visivel.get(a, True):
                continue
            a.set_visible(True)
            if isinstance(a, Text):
                a.set_color("black")
            elif isinstance(a, Line2D):
                a.set_color("black"); a.set_markerfacecolor("black"); a.set_markeredgecolor("black")
            elif isinstance(a, (FancyBboxPatch, Spine)):
                a.set_facecolor("none"); a.set_edgecolor("black")      # moldura da legenda e eixos: só o contorno
            else:
                a.set_facecolor("black"); a.set_edgecolor("black")
        m = render().mean(axis=2) < 200
        mascara[m] = classe
    plt.close(fig)
    return img, mascara


def defeitos(img, rng):
    """Sombra em gradiente, ruído e compressão JPEG: o que um escaneamento ou uma foto produzem."""
    from PIL import Image
    f = img.astype(np.float32)
    H, W = f.shape[:2]
    forca = rng.uniform(0.2, 0.5)
    g = np.linspace(1 - forca, 1, W) if rng.random() < 0.5 else np.linspace(1, 1 - forca, W)
    f = f * g[None, :, None]
    f = f + np.random.default_rng(rng.randint(0, 10**6)).normal(0, rng.uniform(3, 10), f.shape)
    b = io.BytesIO()
    Image.fromarray(np.clip(f, 0, 255).astype(np.uint8)).save(b, "JPEG", quality=rng.randint(30, 70))
    return np.asarray(Image.open(b).convert("RGB"))


def gerar_conjunto(n, semente, com_defeitos):
    from PIL import Image
    rng = random.Random(semente)
    X = np.zeros((n, TAM[1], TAM[0], 3), np.uint8); Y = np.zeros((n, TAM[1], TAM[0]), np.uint8)
    for i in range(n):
        img, m = desenhar(rng)
        if com_defeitos == "metade" and rng.random() < 0.5 or com_defeitos == "todos":
            img = defeitos(img, rng)
        X[i] = np.asarray(Image.fromarray(img).resize(TAM, Image.BILINEAR))
        Y[i] = np.asarray(Image.fromarray(m).resize(TAM, Image.NEAREST))
    return X, Y


# ------------------------------------------------------------------ arquiteturas
def criar_modelo(nome, n_classes=len(CLASSES), base=32):
    import torch
    from torch import nn

    def bloco(e, s):
        return nn.Sequential(nn.Conv2d(e, s, 3, padding=1), nn.BatchNorm2d(s), nn.ReLU(inplace=True),
                             nn.Conv2d(s, s, 3, padding=1), nn.BatchNorm2d(s), nn.ReLU(inplace=True))

    class UNet(nn.Module):
        """Codificador desce 4 níveis; o decodificador sobe juntando, em cada nível, o mapa do codificador."""
        def __init__(self):
            super().__init__()
            c = [base, base * 2, base * 4, base * 8, base * 16]
            self.desce = nn.ModuleList([bloco(3, c[0])] + [bloco(c[i], c[i + 1]) for i in range(4)])
            self.sobe = nn.ModuleList([nn.ConvTranspose2d(c[i + 1], c[i], 2, stride=2) for i in reversed(range(4))])
            self.junta = nn.ModuleList([bloco(c[i] * 2, c[i]) for i in reversed(range(4))])
            self.saida = nn.Conv2d(c[0], n_classes, 1)
            self.pool = nn.MaxPool2d(2)

        def forward(self, x):
            atalhos = []
            for i, b in enumerate(self.desce):
                x = b(x if i == 0 else self.pool(x))
                atalhos.append(x)
            atalhos.pop()
            for up, j in zip(self.sobe, self.junta):
                x = j(torch.cat([up(x), atalhos.pop()], 1))
            return self.saida(x)

    class SegNet(nn.Module):
        """Codificador com max pooling que guarda os índices; o decodificador desfaz o pooling neles."""
        def __init__(self):
            super().__init__()
            c = [base, base * 2, base * 4, base * 8]
            self.desce = nn.ModuleList([bloco(3, c[0])] + [bloco(c[i], c[i + 1]) for i in range(3)])
            self.sobe = nn.ModuleList([bloco(c[i], c[i - 1] if i > 0 else c[0]) for i in reversed(range(4))])
            self.pool = nn.MaxPool2d(2, return_indices=True)
            self.unpool = nn.MaxUnpool2d(2)
            self.saida = nn.Conv2d(c[0], n_classes, 1)

        def forward(self, x):
            indices, tamanhos = [], []
            for b in self.desce:
                x = b(x)
                tamanhos.append(x.shape)
                x, idx = self.pool(x)
                indices.append(idx)
            for b in self.sobe:
                x = self.unpool(x, indices.pop(), output_size=tamanhos.pop())
                x = b(x)
            return self.saida(x)

    return {"unet": UNet, "segnet": SegNet}[nome]()


# ------------------------------------------------------------------ treino e avaliação
def iou_por_classe(pred, alvo, n=len(CLASSES)):
    res = {}
    for k in range(n):
        inter = np.logical_and(pred == k, alvo == k).sum()
        uniao = np.logical_or(pred == k, alvo == k).sum()
        res[CLASSES[k]] = float(inter / uniao) if uniao else float("nan")
    validos = [v for v in res.values() if v == v]
    res["mIoU"] = float(np.mean(validos)) if validos else float("nan")
    return res


def prever(modelo, X, disp, lote=16):
    import torch
    modelo.eval(); saida = []
    with torch.no_grad():
        for i in range(0, len(X), lote):
            x = torch.from_numpy(np.ascontiguousarray(X[i:i + lote]).copy()).permute(0, 3, 1, 2).float().div(255).to(disp)
            saida.append(modelo(x).argmax(1).cpu().numpy())
    return np.concatenate(saida)


def treinar(nome, Xtr, Ytr, Xva, Yva, a, disp):
    import torch
    from torch import nn
    torch.manual_seed(a.semente)
    modelo = criar_modelo(nome).to(disp)
    opt = torch.optim.AdamW(modelo.parameters(), lr=a.lr, weight_decay=1e-4)
    agenda = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epocas)
    # o fundo ocupa a maior parte da imagem: pesos maiores para as classes raras
    freq = np.bincount(Ytr.ravel(), minlength=len(CLASSES)) / Ytr.size
    pesos = torch.tensor(1 / np.sqrt(freq + 1e-6), dtype=torch.float32, device=disp)
    perda_ce = nn.CrossEntropyLoss(weight=pesos / pesos.mean())
    historico, melhor, estado = [], -1, None
    for ep in range(a.epocas):
        modelo.train()
        ordem = np.random.default_rng(ep).permutation(len(Xtr))
        t0, soma = time.time(), 0.0
        for i in range(0, len(ordem), a.lote):
            j = ordem[i:i + a.lote]
            x = torch.from_numpy(Xtr[j]).permute(0, 3, 1, 2).float().div(255).to(disp)
            y = torch.from_numpy(Ytr[j]).long().to(disp)
            if np.random.rand() < 0.5:   # brilho e contraste aleatórios
                x = (x * np.random.uniform(0.8, 1.2) + np.random.uniform(-0.1, 0.1)).clamp(0, 1)
            logits = modelo(x)
            # perda de entropia cruzada + Dice (ajuda nas classes finas, como as linhas)
            prob = logits.softmax(1)
            um = nn.functional.one_hot(y, len(CLASSES)).permute(0, 3, 1, 2).float()
            dice = 1 - ((2 * (prob * um).sum((0, 2, 3)) + 1) / (prob.sum((0, 2, 3)) + um.sum((0, 2, 3)) + 1)).mean()
            perda = perda_ce(logits, y) + dice
            opt.zero_grad(); perda.backward(); opt.step()
            soma += perda.item()
        agenda.step()
        val = iou_por_classe(prever(modelo, Xva, disp), Yva)
        historico.append(val["mIoU"])
        if val["mIoU"] > melhor:
            melhor, estado = val["mIoU"], {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
        print(f"  {nome} época {ep + 1}/{a.epocas}: perda {soma / max(1, len(ordem) // a.lote):.3f}, "
              f"mIoU validação {val['mIoU']:.3f} ({time.time() - t0:.0f} s)")
    modelo.load_state_dict(estado)
    return modelo, historico


def colorir(m):
    return CORES[m]


def exemplos_reais(modelos, pastas, saida, disp, n=8):
    from PIL import Image
    arquivos = []
    for p in pastas:
        arquivos += sorted(Path(p).glob("*.png"))[:n] + sorted(Path(p).glob("*.jpg"))[:n]
    for arq in arquivos[: 2 * n]:
        img = np.asarray(Image.open(arq).convert("RGB").resize(TAM, Image.BILINEAR))
        linhas = [img]
        for nome, m in modelos.items():
            pred = prever(m, img[None], disp)[0]
            linhas.append((0.5 * img + 0.5 * colorir(pred)).astype(np.uint8))
        Image.fromarray(np.concatenate(linhas, 1)).save(saida / f"real_{arq.stem}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default="seg_graficos")
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--arquiteturas", nargs="+", default=["unet", "segnet"])
    ap.add_argument("--epocas", type=int, default=25)
    ap.add_argument("--lote", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--reais", nargs="*", default=[], help="pastas com gráficos reais para exemplos (sem gabarito)")
    ap.add_argument("--semente", type=int, default=0)
    a = ap.parse_args()
    import torch
    disp = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    saida = Path(a.saida); saida.mkdir(parents=True, exist_ok=True)
    pasta_ex = Path("exemplos_segmentacao"); pasta_ex.mkdir(exist_ok=True)

    cache = saida / "dados.npz"
    if cache.exists():
        d = np.load(cache); Xtr, Ytr, Xva, Yva, Xte, Yte, Xtd, Ytd = (d[k] for k in ["Xtr", "Ytr", "Xva", "Yva", "Xte", "Yte", "Xtd", "Ytd"])
        print("Gráficos e máscaras carregados de", cache)
    else:
        print("Gerando gráficos e máscaras ...")
        Xtr, Ytr = gerar_conjunto(a.n_train, a.semente + 1, "metade")
        Xva, Yva = gerar_conjunto(a.n_val, a.semente + 2, "metade")
        Xte, Yte = gerar_conjunto(a.n_test, a.semente + 3, "nenhum")
        Xtd, Ytd = gerar_conjunto(a.n_test, a.semente + 3, "todos")   # os mesmos gráficos do teste, com defeitos
        np.savez_compressed(cache, Xtr=Xtr, Ytr=Ytr, Xva=Xva, Yva=Yva, Xte=Xte, Yte=Yte, Xtd=Xtd, Ytd=Ytd)
    freq = np.bincount(Ytr.ravel(), minlength=len(CLASSES)) / Ytr.size
    print("Proporção de pixels por classe no treino:", {c: round(float(f), 3) for c, f in zip(CLASSES, freq)})

    resultados, historicos, modelos = {}, {}, {}
    Path("runs/segmentacao").mkdir(parents=True, exist_ok=True)
    for nome in a.arquiteturas:
        print(f"\n########## {nome}")
        t0 = time.time()
        m, hist = treinar(nome, Xtr, Ytr, Xva, Yva, a, disp)
        torch.save(m.state_dict(), f"runs/segmentacao/{nome}.pth")
        modelos[nome], historicos[nome] = m, hist
        resultados[nome] = {"teste_limpo": iou_por_classe(prever(m, Xte, disp), Yte),
                            "teste_com_defeitos": iou_por_classe(prever(m, Xtd, disp), Ytd),
                            "parametros": int(sum(p.numel() for p in m.parameters())),
                            "minutos_treino": round((time.time() - t0) / 60, 1)}
        print(json.dumps(resultados[nome], indent=1, ensure_ascii=False))
        Path("resultados_segmentacao.json").write_text(json.dumps(resultados, indent=2, ensure_ascii=False))

    # exemplos sintéticos: imagem, gabarito e previsão de cada arquitetura
    from PIL import Image
    for i in range(6):
        partes = [Xtd[i], colorir(Ytd[i])] + [colorir(prever(m, Xtd[i:i + 1], disp)[0]) for m in modelos.values()]
        Image.fromarray(np.concatenate(partes, 1)).save(pasta_ex / f"sintetico_{i}.png")
    if a.reais:
        exemplos_reais(modelos, a.reais, pasta_ex, disp)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, eixos = plt.subplots(1, 2, figsize=(11, 4))
    for nome, h in historicos.items():
        eixos[0].plot(range(1, len(h) + 1), h, "o-", ms=3, label=nome)
    eixos[0].set_xlabel("época"); eixos[0].set_ylabel("mIoU na validação"); eixos[0].grid(alpha=.3); eixos[0].legend()
    largura = 0.8 / max(1, len(resultados))
    for k, (nome, r) in enumerate(resultados.items()):
        for desloc, chave, alfa in ((0, "teste_limpo", 1.0), (0.4, "teste_com_defeitos", 0.5)):
            vals = [r[chave][c] for c in CLASSES]
            eixos[1].bar(np.arange(len(CLASSES)) + k * largura / 2 + desloc * largura / 2 - 0.3, vals, largura / 2,
                         alpha=alfa, label=f"{nome}, {chave.replace('_', ' ')}")
    eixos[1].set_xticks(range(len(CLASSES))); eixos[1].set_xticklabels(CLASSES); eixos[1].set_ylabel("IoU no teste")
    eixos[1].set_ylim(0, 1); eixos[1].legend(fontsize=7); eixos[1].grid(alpha=.3, axis="y")
    plt.savefig("curva_segmentacao.png", dpi=150, bbox_inches="tight")
    print("Resultados em resultados_segmentacao.json, curva_segmentacao.png e exemplos_segmentacao/ "
          "(cores: vermelho = dados, azul = texto, verde = estrutura)")


if __name__ == "__main__":
    main()
