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

Uso (depois dos passos 10, 13 e 14):
  python 15_real_vs_sintetico.py --sint dados_graficos --real dados_pmc \\
      --modelo-sintetico runs/yolo_graficos/weights/best.pt --n-real 50 100 200 500 0 --epocas 30
  (n-real 0 = todos os gráficos reais de treino)
Saída: resultados_real_vs_sintetico.json e curva_real_vs_sintetico.png
"""
import argparse, importlib, json, random, shutil, sys
from pathlib import Path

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


def treinar(inicio, yaml, nome, a):
    from ultralytics import YOLO
    m = YOLO(inicio)
    m.train(data=str(yaml), epochs=a.epocas, imgsz=a.img, batch=a.lote, project="runs", name=nome,
            exist_ok=True, fliplr=0.0, mosaic=0.0, seed=a.semente, verbose=False)
    return Path("runs") / nome / "weights" / "best.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sint", required=True, help="pasta do passo 10 (com coco/ e png/)")
    ap.add_argument("--real", required=True, help="pasta do passo 14 (com coco/ e imagens/)")
    ap.add_argument("--modelo-sintetico", default=None, help="best.pt já treinado no sintético; vazio treina aqui")
    ap.add_argument("--base", default="yolov8s.pt", help="ponto de partida de quem não usa o sintético")
    ap.add_argument("--n-real", type=int, nargs="+", default=[50, 100, 200, 500, 0])
    ap.add_argument("--misturar", action="store_true")
    ap.add_argument("--epocas", type=int, default=30)
    ap.add_argument("--img", type=int, default=640)
    ap.add_argument("--lote", type=int, default=16)
    ap.add_argument("--n-validacao", type=int, default=100)
    ap.add_argument("--semente", type=int, default=0)
    a = ap.parse_args()

    sint, real = Path(a.sint), Path(a.real)
    sint_train = json.loads((sint / "coco" / "train.json").read_text())
    sint_val = json.loads((sint / "coco" / "val.json").read_text())
    real_train = json.loads((real / "coco" / "train.json").read_text())
    real_val = json.loads((real / "coco" / "val.json").read_text())
    teste = real / "coco" / "test.json"
    teste_barras = real / "coco" / "test_barras.json"
    png_sint, png_real = sint / "png", real / "imagens"

    # a validação (escolha da melhor época) é sempre real e pequena, igual para todos
    imgs_val = list(real_val["images"]); random.Random(a.semente).shuffle(imgs_val)
    val = subconjunto(real_val, imgs_val[:a.n_validacao])
    # subconjuntos encaixados: os 50 estão dentro dos 100, que estão dentro dos 200...
    imgs_real = list(real_train["images"]); random.Random(a.semente).shuffle(imgs_real)

    def notas(modelo):
        r = {"teste": avaliar(modelo, teste, png_real, a.img)}
        if teste_barras.exists():
            r["teste_barras"] = avaliar(modelo, teste_barras, png_real, a.img)
        return r

    res = {}
    modelo_sint = a.modelo_sintetico
    if modelo_sint is None:
        yaml = montar(Path("dados_comparacao") / "so_sintetico", [(sint_train, png_sint)], sint_val, png_sint)
        modelo_sint = treinar(a.base, yaml, "so_sintetico", a)
    res["so_sintetico"] = notas(modelo_sint)
    print("só sintético:", round(res["so_sintetico"]["teste"].get("mAP@[.5:.95]", 0), 3))

    for n in a.n_real:
        escolhidas = imgs_real if n == 0 else imgs_real[:n]
        rot = "todos" if n == 0 else str(n)
        reais = subconjunto(real_train, escolhidas)
        yaml = montar(Path("dados_comparacao") / f"real_{rot}", [(reais, png_real)], val, png_real)
        res[f"so_real_{rot}"] = notas(treinar(a.base, yaml, f"so_real_{rot}", a))
        res[f"sint_mais_real_{rot}"] = notas(treinar(modelo_sint, yaml, f"sint_mais_real_{rot}", a))
        if a.misturar:
            yaml_m = montar(Path("dados_comparacao") / f"misturado_{rot}",
                            [(sint_train, png_sint), (reais, png_real)], val, png_real)
            res[f"misturado_{rot}"] = notas(treinar(a.base, yaml_m, f"misturado_{rot}", a))
        linha = {k: round(v["teste"].get("mAP@[.5:.95]", 0), 3) for k, v in res.items() if k.endswith("_" + rot)}
        print(f"{len(escolhidas)} gráficos reais:", linha)
        Path("resultados_real_vs_sintetico.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))

    # curva: eixo x = quantidade de gráficos reais no treino
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = [len(imgs_real) if n == 0 else n for n in a.n_real]
    rots = ["todos" if n == 0 else str(n) for n in a.n_real]
    ordem = sorted(range(len(xs)), key=lambda i: xs[i])
    plt.figure(figsize=(7, 4))
    series = [("so_real", "só real"), ("sint_mais_real", "sintético + real (ajuste)")]
    if a.misturar:
        series.append(("misturado", "sintético e real juntos"))
    for chave, rotulo in series:
        plt.plot([xs[i] for i in ordem], [res[f"{chave}_{rots[i]}"]["teste"].get("mAP@[.5:.95]", 0) for i in ordem],
                 "o-", label=rotulo)
    plt.axhline(res["so_sintetico"]["teste"].get("mAP@[.5:.95]", 0), ls="--", c="gray", label="só sintético")
    plt.xscale("log")
    plt.xlabel("gráficos reais no treino (escala log)")
    plt.ylabel("mAP no teste real")
    plt.title("Gráficos reais: o sintético ajuda?")
    plt.grid(alpha=.3); plt.legend()
    plt.savefig("curva_real_vs_sintetico.png", dpi=150, bbox_inches="tight")
    print("Resultados em resultados_real_vs_sintetico.json e curva_real_vs_sintetico.png")


if __name__ == "__main__":
    main()
