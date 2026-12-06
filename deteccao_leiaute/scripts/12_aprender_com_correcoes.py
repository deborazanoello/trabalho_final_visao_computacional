"""
Passo 12: o modelo começa com o que já existe e melhora com as correções das pessoas.

Simula um leitor que começa com um modelo treinado em outro contexto (dados sintéticos, ou outro
tipo de documento) e vai recebendo correções das pessoas. Cada imagem anotada do contexto novo faz
o papel da correção de uma pessoa. A pergunta: quantas correções são necessárias para o modelo
ficar bom no contexto novo, e escolher as correções pelo aprendizado ativo ajuda?

Estratégias para escolher o que pedir às pessoas:
  aleatoria   imagens ao acaso, como se as pessoas corrigissem qualquer coisa
  incerteza   primeiro as imagens em que o modelo está menos seguro (aprendizado ativo)

Para cada orçamento (por exemplo, 25, 50, 100 e 200 correções), o modelo inicial é ajustado com
todas as correções acumuladas e avaliado no teste do contexto novo. O orçamento 0 é o modelo inicial.

Exemplo com a DocLayNet (de artigos científicos para relatórios financeiros):
  python 12_aprender_com_correcoes.py --modelo-inicial runs/yolo_artigos/weights/best.pt \\
      --coco-pool dados_financeiro/coco/train.json --coco-teste dados_financeiro/coco/test.json \\
      --png /tmp/DocLayNet/PNG --orcamentos 25 50 100 200 --estrategia ambas
Saída: resultados_correcoes.json e curva_correcoes.png.
"""
import argparse, importlib, json, random, shutil, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
preparar = importlib.import_module("01_preparar_doclaynet")
avaliacao = importlib.import_module("04_avaliar")


def incerteza(modelo, caminho, img):
    """Quanto o modelo está em dúvida numa imagem: média de 1 - |2*conf - 1| nas detecções.
    Perto de 1 quando as confianças ficam perto de 0,5; perto de 0 quando são todas altas."""
    r = modelo.predict(str(caminho), imgsz=img, conf=0.05, max_det=300, verbose=False)[0]
    conf = r.boxes.conf.cpu().numpy()
    if conf.size == 0:
        return 1.0          # não achou nada: provavelmente não conhece esse tipo de página
    return float(np.mean(1 - np.abs(2 * conf - 1)))


def subconjunto(coco, imagens):
    ids = {im["id"] for im in imagens}
    return {"images": imagens, "annotations": [a for a in coco["annotations"] if a["image_id"] in ids],
            "categories": coco["categories"]}


def montar_dados(pasta, coco_pool, escolhidas, validacao, png):
    shutil.rmtree(pasta, ignore_errors=True)
    nomes = preparar.para_yolo(subconjunto(coco_pool, escolhidas), png, pasta, "train")
    preparar.para_yolo(subconjunto(coco_pool, validacao), png, pasta, "val")
    yaml = [f"path: {pasta.resolve()}", "train: images/train", "val: images/val", "names:"] + \
           [f"  {i}: {n}" for i, n in enumerate(nomes)]
    (pasta / "data.yaml").write_text("\n".join(yaml) + "\n")
    return pasta / "data.yaml"


def avaliar_modelo(caminho, coco_teste, png, img):
    from pycocotools.coco import COCO
    gt = COCO(str(coco_teste))
    nomes = [c["name"] for c in sorted(json.loads(Path(coco_teste).read_text())["categories"], key=lambda c: c["id"])]
    prev, _ = avaliacao.prever_ultralytics(str(caminho), gt.loadImgs(gt.getImgIds()), png, nomes, False, False, img)
    return avaliacao.avaliar(gt, prev, {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo-inicial", required=True, help="best.pt treinado no contexto de origem")
    ap.add_argument("--coco-pool", required=True, help="imagens do contexto novo que as pessoas poderiam corrigir")
    ap.add_argument("--coco-teste", required=True, help="teste do contexto novo (nunca usado no ajuste)")
    ap.add_argument("--png", required=True)
    ap.add_argument("--orcamentos", type=int, nargs="+", default=[25, 50, 100, 200])
    ap.add_argument("--estrategia", choices=["aleatoria", "incerteza", "ambas"], default="ambas")
    ap.add_argument("--epocas", type=int, default=10)
    ap.add_argument("--img", type=int, default=1024)
    ap.add_argument("--n-validacao", type=int, default=50)
    ap.add_argument("--semente", type=int, default=0)
    a = ap.parse_args()
    from ultralytics import YOLO

    coco_pool = json.loads(Path(a.coco_pool).read_text())
    imagens = list(coco_pool["images"])
    random.Random(a.semente).shuffle(imagens)
    validacao, pool = imagens[:a.n_validacao], imagens[a.n_validacao:]
    print(f"{len(pool)} imagens disponíveis para correção, {len(validacao)} para validação")

    base = avaliar_modelo(a.modelo_inicial, a.coco_teste, a.png, a.img)
    print("Modelo inicial, sem correções: mAP", round(base.get("mAP@[.5:.95]", 0), 3))
    resultados = {"orcamentos": [0] + a.orcamentos}
    estrategias = ["aleatoria", "incerteza"] if a.estrategia == "ambas" else [a.estrategia]

    for estrategia in estrategias:
        curva = [base]
        escolhidas, restantes = [], list(pool)
        modelo_atual = a.modelo_inicial
        for orc in a.orcamentos:
            faltam = orc - len(escolhidas)
            if estrategia == "aleatoria":
                novas = restantes[:faltam]
            else:
                # pergunta às pessoas sobre as páginas de que o modelo atual está menos seguro
                m = YOLO(modelo_atual)
                notas = [(incerteza(m, Path(a.png) / im["file_name"], a.img), im) for im in restantes]
                notas.sort(key=lambda t: -t[0])
                novas = [im for _, im in notas[:faltam]]
            ids_novas = {im["id"] for im in novas}
            escolhidas += novas
            restantes = [im for im in restantes if im["id"] not in ids_novas]

            nome = f"correcoes_{estrategia}_{orc}"
            yaml = montar_dados(Path("dados_correcoes") / nome, coco_pool, escolhidas, validacao, a.png)
            modelo = YOLO(a.modelo_inicial)          # sempre a partir do modelo inicial, com tudo o que já foi corrigido
            modelo.train(data=str(yaml), epochs=a.epocas, imgsz=a.img, batch=8, project=str(Path("runs").resolve()), name=nome,
                         exist_ok=True, fliplr=0.0, mosaic=0.0, seed=a.semente, verbose=False)
            modelo_atual = f"runs/{nome}/weights/best.pt"
            r = avaliar_modelo(modelo_atual, a.coco_teste, a.png, a.img)
            curva.append(r)
            print(f"{estrategia}, {orc} correções: mAP {r.get('mAP@[.5:.95]', 0):.3f}")
        resultados[estrategia] = curva

    Path("resultados_correcoes.json").write_text(json.dumps(resultados, indent=2, ensure_ascii=False))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 4))
    for estrategia in estrategias:
        plt.plot(resultados["orcamentos"], [r.get("mAP@[.5:.95]", 0) for r in resultados[estrategia]], "o-",
                 label={"aleatoria": "correções ao acaso", "incerteza": "aprendizado ativo (incerteza)"}[estrategia])
    plt.xlabel("número de correções das pessoas (páginas anotadas)")
    plt.ylabel("mAP no contexto novo")
    plt.title("O modelo melhora com as correções das pessoas")
    plt.grid(alpha=.3); plt.legend()
    plt.savefig("curva_correcoes.png", dpi=150, bbox_inches="tight")
    print("Curva em curva_correcoes.png")


if __name__ == "__main__":
    main()
