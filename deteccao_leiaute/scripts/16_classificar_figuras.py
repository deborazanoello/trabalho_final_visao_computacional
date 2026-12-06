"""
Passo 16: que tipo de figura é esta? Classificador de qualquer imagem de artigo (ResNet-18).

Antes de ajudar a ler uma figura, o assistente precisa saber o que ela é: gráfico de barras,
de linhas, diagrama, foto, tabela, mapa, matriz de confusão... A base real é a ACL-Fig
(19 tipos, figuras de artigos). O gerador sintético (passo 10) só cobre quatro tipos
(barras, linhas, dispersão e pizza), então a pergunta aqui é:

  Juntar gráficos sintéticos às figuras reais melhora o classificador, principalmente quando há
  poucas figuras reais? E um modelo treinado só no sintético reconhece os gráficos reais?

Condições (todas testadas nas MESMAS figuras reais de teste):
  real_F            ResNet-18 treinada com a fração F das figuras reais de treino
  real_F_mais_sint  a mesma fração F + gráficos sintéticos (--n-sint por tipo)
  so_sintetico      só sintético; testada apenas nas figuras reais dos quatro tipos que o gerador faz

Uso (depois dos passos 10 e 13):
  python 16_classificar_figuras.py --figuras bases_reais/aclfig --sint dados_graficos \\
      --fracoes 0.1 0.25 0.5 1.0 --n-sint 200 --epocas 10 --sementes 0 1 2
Retomar: cada condição terminada fica salva em resultados_classificacao.json; rodar de novo pula o
que já foi feito.
Saída: resultados_classificacao.json, resumo_classificacao.csv, curva_classificacao.png e confusao_*.png
"""
import argparse, json, random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image

EXTS = {".png", ".jpg", ".jpeg"}
# tipo do gerador -> pedaço do nome da pasta da classe real
SINT_PARA_REAL = {"barras": "bar", "linhas": "line", "dispersao": "scatter", "pizza": "pie"}


def listar_reais(pasta):
    """Cada pasta com imagens é uma classe (formato 'imagefolder'). Se o caminho tiver train/val/test,
    usa essa divisão; senão divide depois. Devolve lista de (caminho, classe, split ou None)."""
    itens = []
    for arq in pasta.rglob("*"):
        if arq.suffix.lower() not in EXTS:
            continue
        partes = [p.lower() for p in arq.relative_to(pasta).parts[:-1]]
        split = next((s for s in ("train", "val", "test") if s in partes), None)
        itens.append((arq, arq.parent.name, split))
    return itens


def dividir(itens, semente, frac_teste=0.2, frac_val=0.1):
    """Divisão estratificada por classe, só se a base não trouxer a sua."""
    if all(s is not None for _, _, s in itens) and {"train", "test"} <= {s for _, _, s in itens}:
        return itens
    rng, por_classe, saida = random.Random(semente), {}, []
    for arq, c, _ in itens:
        por_classe.setdefault(c, []).append(arq)
    for c, arqs in por_classe.items():
        rng.shuffle(arqs)
        nt, nv = max(1, round(len(arqs) * frac_teste)), max(1, round(len(arqs) * frac_val))
        saida += [(x, c, "test") for x in arqs[:nt]] + [(x, c, "val") for x in arqs[nt:nt + nv]] + \
                 [(x, c, "train") for x in arqs[nt + nv:]]
    return saida


def listar_sinteticos(pasta_sint, classes, n_por_tipo, semente):
    coco = json.loads((Path(pasta_sint) / "coco" / "train.json").read_text())
    por_tipo = {}
    for im in coco["images"]:
        por_tipo.setdefault(im["tipo_grafico"], []).append(Path(pasta_sint) / "png" / im["file_name"])
    rng, itens = random.Random(semente), []
    for tipo, chave in SINT_PARA_REAL.items():
        alvo = [c for c in classes if chave in c.lower()]
        if not alvo:
            print(f"  aviso: nenhuma classe real com '{chave}' no nome; gráficos de {tipo} ficam de fora")
            continue
        arqs = por_tipo.get(tipo, []); rng.shuffle(arqs)
        itens += [(x, alvo[0], "train") for x in arqs[:n_por_tipo]]
    return itens


class Figuras(Dataset):
    def __init__(self, itens, classes, treino):
        self.itens, self.idx = itens, {c: i for i, c in enumerate(classes)}
        base = [transforms.Resize((224, 224)), transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
        extra = [transforms.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.8, 1.25)),
                 transforms.ColorJitter(0.2, 0.2)] if treino else []
        self.t = transforms.Compose(extra + base)

    def __len__(self):
        return len(self.itens)

    def __getitem__(self, i):
        arq, c, _ = self.itens[i]
        return self.t(Image.open(arq).convert("RGB")), self.idx[c]


def dispositivo():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def treinar(treino, val, classes, a, disp):
    modelo = resnet18(weights=None if a.sem_pre_treino else ResNet18_Weights.DEFAULT)   # começa do ImageNet
    modelo.fc = nn.Linear(modelo.fc.in_features, len(classes))
    modelo.to(disp)
    opt = torch.optim.AdamW(modelo.parameters(), lr=a.lr, weight_decay=1e-4)
    dl = DataLoader(Figuras(treino, classes, True), batch_size=a.lote, shuffle=True, num_workers=a.workers)
    melhor, estado = -1, None
    for ep in range(a.epocas):
        modelo.train()
        for x, y in dl:
            opt.zero_grad()
            perda = nn.functional.cross_entropy(modelo(x.to(disp)), y.to(disp))
            perda.backward(); opt.step()
        acc = metricas(*prever(modelo, val, classes, a, disp), len(classes))["acuracia"]
        if acc > melhor:     # guarda a época com melhor acurácia na validação real
            melhor, estado = acc, {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
        print(f"    época {ep + 1}: acurácia na validação {acc:.3f}")
    modelo.load_state_dict(estado)
    return modelo


@torch.no_grad()
def prever(modelo, itens, classes, a, disp, so_classes=None):
    modelo.eval()
    dl = DataLoader(Figuras(itens, classes, False), batch_size=a.lote, num_workers=a.workers)
    ys, ps = [], []
    for x, y in dl:
        logits = modelo(x.to(disp))
        if so_classes is not None:   # escolhe só entre as classes permitidas
            mascara = torch.full_like(logits, float("-inf")); mascara[:, so_classes] = 0
            logits = logits + mascara
        ps += logits.argmax(1).cpu().tolist(); ys += y.tolist()
    return np.array(ys), np.array(ps)


def metricas(y, p, n, nomes=None):
    m = np.zeros((n, n), int)
    for a_, b_ in zip(y, p):
        m[a_, b_] += 1
    f1 = []
    for k in range(n):
        if m[k].sum() == 0:
            continue
        tp = m[k, k]; prec = tp / max(m[:, k].sum(), 1); rec = tp / m[k].sum()
        f1.append(0.0 if tp == 0 else 2 * prec * rec / (prec + rec))
    r = {"acuracia": float((y == p).mean()) if len(y) else float("nan"), "f1_macro": float(np.mean(f1)) if f1 else float("nan")}
    if nomes is not None:
        r["confusao"] = m.tolist()
    return r


def desenhar_confusao(m, classes, arquivo, titulo):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = np.array(m, float); m = m / np.maximum(m.sum(1, keepdims=True), 1)
    plt.figure(figsize=(9, 8)); plt.imshow(m, cmap="Blues", vmin=0, vmax=1)
    plt.xticks(range(len(classes)), classes, rotation=90, fontsize=7); plt.yticks(range(len(classes)), classes, fontsize=7)
    plt.xlabel("previsto"); plt.ylabel("verdadeiro"); plt.title(titulo); plt.colorbar(fraction=.046)
    plt.savefig(arquivo, dpi=150, bbox_inches="tight"); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figuras", required=True, help="pasta da ACL-Fig (passo 13)")
    ap.add_argument("--sint", required=True, help="pasta do passo 10")
    ap.add_argument("--fracoes", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0])
    ap.add_argument("--n-sint", type=int, default=200, help="gráficos sintéticos por tipo")
    ap.add_argument("--epocas", type=int, default=10)
    ap.add_argument("--lote", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--min-por-classe", type=int, default=10, help="classes menores que isso ficam de fora")
    ap.add_argument("--semente", type=int, default=0, help="fixa a divisão treino/validação/teste")
    ap.add_argument("--sementes", type=int, nargs="+", default=[0], help="repetições do treino (para o artigo: 0 1 2)")
    ap.add_argument("--sem-pre-treino", action="store_true", help="começa do zero (só para testar sem internet)")
    a = ap.parse_args()
    torch.manual_seed(a.semente)
    disp = dispositivo()

    itens = listar_reais(Path(a.figuras))
    if not itens:
        raise SystemExit(f"Nenhuma imagem em {a.figuras}. Rode o passo 13 e confira a listagem.")
    # Se a base tem pastas train/val/test, usa só o que está dentro delas: evita contar como
    # "classe" alguma pasta solta com cópias de todas as figuras.
    if any(s is not None for _, _, s in itens):
        itens = [x for x in itens if x[2] is not None]
    contagem = {}
    for _, c, _ in itens:
        contagem[c] = contagem.get(c, 0) + 1
    if {"train", "val", "test"} & set(contagem):
        print("Aviso: há imagens soltas numa pasta train/val/test, sem pasta de classe; elas ficam de fora.")
    classes = sorted(c for c, n in contagem.items()
                     if n >= a.min_por_classe and c.lower() not in {"train", "val", "test"})
    itens = dividir([x for x in itens if x[1] in classes], a.semente)
    treino = [x for x in itens if x[2] == "train"]
    val = [x for x in itens if x[2] == "val"] or treino[:max(1, len(treino) // 10)]
    teste = [x for x in itens if x[2] == "test"]
    print(f"{len(classes)} classes: {contagem}")
    print(f"treino {len(treino)}, validação {len(val)}, teste {len(teste)} figuras reais")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arq_res = Path("resultados_classificacao.json")
    res = json.loads(arq_res.read_text()) if arq_res.exists() else {}
    if res.get("classes") not in (None, classes):
        raise SystemExit("resultados_classificacao.json é de outra base/classes; apague-o ou rode em outra pasta.")
    res["classes"] = classes

    def salvar(cond, sem, r):
        res.setdefault(cond, {})[str(sem)] = r
        arq_res.write_text(json.dumps(res, indent=2, ensure_ascii=False))

    def avaliar(modelo, nome):
        y, p = prever(modelo, teste, classes, a, disp)
        r = {"todas": metricas(y, p, len(classes), classes)}
        y, p = prever(modelo, teste_graficos, classes, a, disp)
        r["so_graficos"] = metricas(y, p, len(classes))
        print(f"  {nome}: acurácia {r['todas']['acuracia']:.3f}, F1 macro {r['todas']['f1_macro']:.3f}, "
              f"acurácia nos gráficos {r['so_graficos']['acuracia']:.3f}")
        return r

    # O teste é sempre o mesmo (--semente fixa a divisão). Cada semente de --sementes muda quais
    # figuras reais entram em cada fração, quais sintéticos são sorteados e a inicialização do treino.
    for sem in a.sementes:
        print(f"\n########## semente {sem}")
        torch.manual_seed(sem)
        sint = listar_sinteticos(a.sint, classes, a.n_sint, sem)
        graficos = sorted({c for _, c, _ in sint})
        res["classes_graficos"] = graficos
        idx_graficos = [classes.index(c) for c in graficos]
        teste_graficos = [x for x in teste if x[1] in graficos]
        embaralhado = list(treino); random.Random(sem).shuffle(embaralhado)

        if str(sem) not in res.get("so_sintetico", {}):
            # só sintético: só sabe os quatro tipos; avaliado só nas figuras reais desses tipos
            print(f"Treinando só com {len(sint)} sintéticos ...")
            val_graf = [x for x in val if x[1] in graficos] or sint[:50]
            m = treinar(sint, val_graf, classes, a, disp)
            y, p = prever(m, teste_graficos, classes, a, disp, so_classes=idx_graficos)
            salvar("so_sintetico", sem, {"so_graficos": metricas(y, p, len(classes))})
            print(f"  só sintético: acurácia nos gráficos reais {res['so_sintetico'][str(sem)]['so_graficos']['acuracia']:.3f}")

        for f in a.fracoes:
            # frações encaixadas por classe: os 10% estão dentro dos 25%, e todas as classes aparecem
            escolhidas = []
            for c in classes:
                da_classe = [x for x in embaralhado if x[1] == c]
                escolhidas += da_classe[:max(1, round(len(da_classe) * f))]
            for cond, dados, nome in ((f"real_{f}", escolhidas, f"real {f}"),
                                      (f"real_{f}_mais_sint", escolhidas + sint, f"real {f} + sintético")):
                if str(sem) in res.get(cond, {}):
                    continue
                print(f"{nome}: {len(escolhidas)} figuras reais")
                r = avaliar(treinar(dados, val, classes, a, disp), nome)
                r["n_reais"] = len(escolhidas)
                salvar(cond, sem, r)

    def media_dp(valores):
        v = np.array([x for x in valores if x == x], float)
        return (float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0) if v.size else (float("nan"), float("nan"))

    linhas = ["condicao,n_sementes,medida,media,desvio"]
    for cond in [k for k in res if k not in ("classes", "classes_graficos")]:
        for grupo in ("todas", "so_graficos"):
            for medida in ("acuracia", "f1_macro"):
                vals = [r[grupo][medida] for r in res[cond].values() if grupo in r]
                if vals:
                    mu, dp = media_dp(vals)
                    linhas.append(f"{cond},{len(vals)},{grupo}_{medida},{mu:.4f},{dp:.4f}")
    Path("resumo_classificacao.csv").write_text("\n".join(linhas) + "\n")

    fig, eixos = plt.subplots(1, 2, figsize=(11, 4))
    for chave, rotulo in (("", "só real"), ("_mais_sint", "real + sintético")):
        xs = [np.mean([r["n_reais"] for r in res[f"real_{f}"].values()]) for f in a.fracoes]
        for e, grupo, medida in ((eixos[0], "todas", "f1_macro"), (eixos[1], "so_graficos", "acuracia")):
            md = [media_dp([r[grupo][medida] for r in res[f"real_{f}{chave}"].values()]) for f in a.fracoes]
            e.errorbar(xs, [m for m, _ in md], yerr=[d for _, d in md], fmt="o-", capsize=3, label=rotulo)
    mu, dp = media_dp([r["so_graficos"]["acuracia"] for r in res["so_sintetico"].values()])
    eixos[1].axhline(mu, ls="--", c="gray", label="só sintético"); eixos[1].axhspan(mu - dp, mu + dp, color="gray", alpha=.15)
    eixos[0].set_title("Todos os tipos de figura (F1 macro, média ± desvio)")
    eixos[1].set_title("Só os gráficos que o gerador faz (acurácia)")
    for e in eixos:
        e.set_xlabel("figuras reais no treino"); e.grid(alpha=.3); e.legend()
    plt.savefig("curva_classificacao.png", dpi=150, bbox_inches="tight")
    # matriz de confusão somada entre as sementes, com todas as figuras reais
    for chave in (f"real_{a.fracoes[-1]}", f"real_{a.fracoes[-1]}_mais_sint"):
        soma = np.sum([r["todas"]["confusao"] for r in res[chave].values()], axis=0)
        desenhar_confusao(soma, classes, f"confusao_{chave}.png", chave)
    print("Resultados em resultados_classificacao.json, resumo_classificacao.csv, curva_classificacao.png e confusao_*.png")


if __name__ == "__main__":
    main()
