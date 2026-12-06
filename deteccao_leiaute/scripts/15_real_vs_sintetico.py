"""
Passo 15: só real, só sintético ou os dois? Detecção das partes dos gráficos.

Todos os modelos são testados nos MESMOS gráficos reais (teste da ChartDete-PMC2022), que nenhum
deles viu no treino. Varia a quantidade de gráficos reais (por exemplo 50, 100, 200, 500 e todos):

  so_sintetico      treinado só com os gráficos do gerador (passo 10); nenhum gráfico real
  so_real_N         parte do modelo pré-treinado padrão e treina com N gráficos reais
  sint_mais_real_N  parte do modelo sintético e ajusta com os mesmos N gráficos reais
  misturado_N       (opcional, --misturar) treina com sintético e N reais juntos desde o início

Pergunta: com poucos gráficos reais, começar do sintético ajuda? A partir de quantos reais o
sintético deixa de fazer diferença?

Para o artigo, cada condição é repetida com várias sementes (--sementes 0 1 2): a semente muda
quais gráficos reais entram e a inicialização do treino. A curva mostra média e desvio padrão.

Retomar: cada condição terminada é salva na hora em resultados_real_vs_sintetico.json. Se a sessão
cair, rode o mesmo comando de novo (com esse JSON e a pasta runs/ no lugar) e ele pula o que já
foi feito. Dá para dividir em várias sessões, por exemplo uma semente por sessão.

Uso (depois dos passos 10, 13 e 14):
  python 15_real_vs_sintetico.py --sint dados_graficos --real dados_pmc \\
      --n-real 50 100 200 500 0 --sementes 0 1 2 --epocas 30
  (n-real 0 = todos os gráficos reais de treino)
  --modelo-sintetico runs/yolo_graficos/weights/best.pt reaproveita um modelo sintético pronto
  para todas as sementes (mais rápido; bom para a apresentação). Sem ele, treina um por semente.
Saída: resultados_real_vs_sintetico_<gerador>.json, resumo_..._<gerador>.csv e curva_..._<gerador>.png,
  em que <gerador> é o nome da pasta --sint (ou --rotulo). Os modelos "só real" não dependem do
  gerador e são reaproveitados entre as rodadas.
"""
import argparse, importlib, json, random, shutil, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
preparar = importlib.import_module("01_preparar_doclaynet")
avaliacao = importlib.import_module("04_avaliar")


def subconjunto(coco, imagens):
    ids = {im["id"] for im in imagens}
    return {"images": imagens, "annotations": [a for a in coco["annotations"] if a["image_id"] in ids],
            "categories": coco["categories"]}


def montar(pasta, treinos, val, png_val):
    """treinos: lista de (coco, pasta_png). Cada um vira uma pasta de treino; a YOLO aceita várias."""
    shutil.rmtree(pasta, ignore_errors=True)
    splits = []
    for i, (coco, png) in enumerate(treinos):
        nomes = preparar.para_yolo(coco, png, pasta, f"train{i}")
        splits.append(f"images/train{i}")
    preparar.para_yolo(val, png_val, pasta, "val")
    yaml = [f"path: {pasta.resolve()}", f"train: [{', '.join(splits)}]", "val: images/val", "names:"] + \
           [f"  {i}: {n}" for i, n in enumerate(nomes)]
    (pasta / "data.yaml").write_text("\n".join(yaml) + "\n")
    return pasta / "data.yaml"


def avaliar(modelo, coco_teste, png, img):
    from pycocotools.coco import COCO
    gt = COCO(str(coco_teste))
    nomes = [c["name"] for c in sorted(gt.dataset["categories"], key=lambda c: c["id"])]
    prev, _ = avaliacao.prever_ultralytics(str(modelo), gt.loadImgs(gt.getImgIds()), png, nomes, False, False, img)
    return avaliacao.avaliar(gt, prev, {})


def treinar(inicio, yaml, nome, a, semente):
    from ultralytics import YOLO
    pronto = Path("runs") / nome / "weights" / "best.pt"
    if pronto.exists() and (Path("runs") / nome / "terminou").exists():
        return pronto                      # já treinado numa sessão anterior
    m = YOLO(inicio)
    m.train(data=str(yaml), epochs=a.epocas, imgsz=a.img, batch=a.lote, project=str(Path("runs").resolve()),
            name=nome, exist_ok=True, fliplr=0.0, mosaic=0.0, seed=semente, deterministic=True, verbose=False)
    (Path("runs") / nome / "terminou").write_text("ok")
    return pronto


def media_dp(valores):
    v = np.array([x for x in valores if x == x], float)   # x == x tira os NaN
    if v.size == 0:
        return float("nan"), float("nan")
    return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sint", required=True, help="pasta do passo 10 (com coco/ e png/)")
    ap.add_argument("--real", required=True, help="pasta do passo 14 (com coco/ e imagens/)")
    ap.add_argument("--modelo-sintetico", default=None, help="best.pt já treinado no sintético; vazio treina um por semente")
    ap.add_argument("--base", default="yolov8s.pt", help="ponto de partida de quem não usa o sintético")
    ap.add_argument("--n-real", type=int, nargs="+", default=[50, 100, 200, 500, 0])
    ap.add_argument("--sementes", type=int, nargs="+", default=[0])
    ap.add_argument("--misturar", action="store_true")
    ap.add_argument("--epocas", type=int, default=30)
    ap.add_argument("--img", type=int, default=640)
    ap.add_argument("--lote", type=int, default=16)
    ap.add_argument("--n-validacao", type=int, default=100)
    ap.add_argument("--rotulo", default=None, help="nome do gerador nos arquivos de saída; vazio usa o nome da pasta --sint")
    a = ap.parse_args()

    sint, real = Path(a.sint), Path(a.real)
    rot_g = a.rotulo or sint.name   # cada gerador (o nosso, o PlotQA...) tem os próprios resultados
    sint_train = json.loads((sint / "coco" / "train.json").read_text())
    sint_val = json.loads((sint / "coco" / "val.json").read_text())
    real_train = json.loads((real / "coco" / "train.json").read_text())
    real_val = json.loads((real / "coco" / "val.json").read_text())
    teste = real / "coco" / "test.json"
    teste_barras = real / "coco" / "test_barras.json"
    png_sint, png_real = sint / "png", real / "imagens"

    # a validação (escolha da melhor época) é sempre real, pequena e igual para todos
    imgs_val = list(real_val["images"]); random.Random(0).shuffle(imgs_val)
    val = subconjunto(real_val, imgs_val[:a.n_validacao])

    def notas(modelo):
        r = {"teste": avaliar(modelo, teste, png_real, a.img)}
        if teste_barras.exists():
            r["teste_barras"] = avaliar(modelo, teste_barras, png_real, a.img)
        return r

    arq_res = Path(f"resultados_real_vs_sintetico_{rot_g}.json")
    res = json.loads(arq_res.read_text()) if arq_res.exists() else {}
    if res:
        print("Retomando: já feito ->", {k: sorted(v) for k, v in res.items()})

    def rodar(cond, sem, fazer):
        """Roda uma condição para uma semente, se ainda não foi feita, e salva na hora."""
        if str(sem) in res.get(cond, {}):
            return
        r = fazer()
        res.setdefault(cond, {})[str(sem)] = r
        arq_res.write_text(json.dumps(res, indent=2, ensure_ascii=False))
        print(f"  {cond}, semente {sem}: mAP {r['teste'].get('mAP@[.5:.95]', float('nan')):.3f}")

    n_real_total = len(real_train["images"])
    for sem in a.sementes:
        print(f"\n########## semente {sem}")
        if a.modelo_sintetico:
            modelo_sint = a.modelo_sintetico
        else:
            yaml = montar(Path("dados_comparacao") / f"so_sintetico_{rot_g}", [(sint_train, png_sint)], sint_val, png_sint)
            modelo_sint = treinar(a.base, yaml, f"so_sintetico_{rot_g}_s{sem}", a, sem)
        rodar("so_sintetico", sem, lambda: notas(modelo_sint))

        # subconjuntos encaixados: os 50 estão dentro dos 100, que estão dentro dos 200...
        imgs_real = list(real_train["images"]); random.Random(sem).shuffle(imgs_real)
        for n in a.n_real:
            rot = "todos" if n == 0 else str(n)
            reais = subconjunto(real_train, imgs_real if n == 0 else imgs_real[:n])
            pasta = Path("dados_comparacao") / f"real_{rot}_s{sem}"
            yaml = lambda: montar(pasta, [(reais, png_real)], val, png_real)
            rodar(f"so_real_{rot}", sem, lambda: notas(treinar(a.base, yaml(), f"so_real_{rot}_s{sem}", a, sem)))
            rodar(f"sint_mais_real_{rot}", sem,
                  lambda: notas(treinar(modelo_sint, yaml(), f"sint_mais_real_{rot_g}_{rot}_s{sem}", a, sem)))
            if a.misturar:
                yaml_m = lambda: montar(Path("dados_comparacao") / f"misturado_{rot_g}_{rot}_s{sem}",
                                        [(sint_train, png_sint), (reais, png_real)], val, png_real)
                rodar(f"misturado_{rot}", sem,
                      lambda: notas(treinar(a.base, yaml_m(), f"misturado_{rot_g}_{rot}_s{sem}", a, sem)))

    # resumo: média e desvio padrão entre as sementes, por condição e por parte do gráfico
    linhas = ["condicao,n_sementes,medida,media,desvio"]
    for cond, por_sem in res.items():
        medidas = sorted({m for r in por_sem.values() for m in r["teste"]})
        for m in medidas:
            mu, dp = media_dp([r["teste"].get(m, float("nan")) for r in por_sem.values()])
            linhas.append(f"{cond},{len(por_sem)},{m},{mu:.4f},{dp:.4f}")
    Path(f"resumo_real_vs_sintetico_{rot_g}.csv").write_text("\n".join(linhas) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = [n_real_total if n == 0 else n for n in a.n_real]
    rots = ["todos" if n == 0 else str(n) for n in a.n_real]
    ordem = sorted(range(len(xs)), key=lambda i: xs[i])
    plt.figure(figsize=(7, 4))
    series = [("so_real", "só real"), ("sint_mais_real", "sintético + real (ajuste)")]
    if a.misturar:
        series.append(("misturado", "sintético e real juntos"))
    for chave, rotulo in series:
        mu_dp = [media_dp([r["teste"].get("mAP@[.5:.95]", float("nan"))
                           for r in res.get(f"{chave}_{rots[i]}", {}).values()]) for i in ordem]
        plt.errorbar([xs[i] for i in ordem], [m for m, _ in mu_dp], yerr=[d for _, d in mu_dp],
                     fmt="o-", capsize=3, label=rotulo)
    mu, dp = media_dp([r["teste"].get("mAP@[.5:.95]", float("nan")) for r in res.get("so_sintetico", {}).values()])
    plt.axhline(mu, ls="--", c="gray", label="só sintético")
    plt.axhspan(mu - dp, mu + dp, color="gray", alpha=.15)
    plt.xscale("log")
    plt.xticks(sorted(xs), [str(x) for x in sorted(xs)]); plt.minorticks_off()   # números de verdade no eixo
    plt.xlabel("gráficos reais no treino (escala log)")
    plt.ylabel("mAP no teste real (média ± desvio)")
    plt.title(f"Gráficos reais: o sintético ({rot_g}) ajuda?")
    plt.grid(alpha=.3); plt.legend()
    plt.savefig(f"curva_real_vs_sintetico_{rot_g}.png", dpi=150, bbox_inches="tight")
    print(f"Resultados em resultados_real_vs_sintetico_{rot_g}.json, resumo_real_vs_sintetico_{rot_g}.csv e curva_real_vs_sintetico_{rot_g}.png")


if __name__ == "__main__":
    main()
