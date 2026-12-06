"""
Passo 11: lê os gráficos a partir das partes detectadas.

Para cada gráfico:
  1. Tipo do gráfico, a partir das partes encontradas: fatias = pizza, barras = barras,
     linha = linhas, só pontos = dispersão.
  2. Nos gráficos de barras, lê os números do eixo Y com OCR (Tesseract), calibra o eixo
     (relação entre a altura em pixels e o valor) e calcula o valor de cada barra.
  3. Compara com os valores verdadeiros guardados pelo passo 10.

As partes podem vir do modelo treinado (--modelo) ou do gabarito (--usar-gabarito). Rodar os dois
mostra quanto do erro vem da detecção e quanto vem do OCR e da calibração.

Uso:
  python 11_ler_grafico.py --coco /kaggle/working/graficos/coco/test.json --png /kaggle/working/graficos/png \\
      --modelo runs/yolo_graficos/weights/best.pt
  python 11_ler_grafico.py --coco ... --png ... --usar-gabarito
Saída: resultados_leitura_graficos.json e exemplos_leitura/ (gráficos com os valores lidos).
"""
import argparse, json, re
from pathlib import Path

import cv2
import numpy as np
import pytesseract

TIPO_POR_PARTE = [("fatia", "pizza"), ("barra", "barras"), ("linha", "linhas"), ("ponto", "dispersao")]


def partes_do_gabarito(coco):
    nome = {c["id"]: c["name"] for c in coco["categories"]}
    por_img = {}
    for a in coco["annotations"]:
        por_img.setdefault(a["image_id"], []).append((nome[a["category_id"]], a["bbox"], 1.0))
    return por_img


def partes_do_modelo(caminho_modelo, imagens, pasta, conf):
    from ultralytics import YOLO
    modelo = YOLO(caminho_modelo)
    por_img = {}
    for im in imagens:
        r = modelo.predict(str(Path(pasta) / im["file_name"]), conf=conf, max_det=300, verbose=False)[0]
        por_img[im["id"]] = [(r.names[int(c)], [x1, y1, x2 - x1, y2 - y1], s)
                             for (x1, y1, x2, y2), s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]
    return por_img


def tipo_do_grafico(partes):
    contagem = {}
    for nome, _, _ in partes:
        contagem[nome] = contagem.get(nome, 0) + 1
    for parte, tipo in TIPO_POR_PARTE:
        if contagem.get(parte, 0) >= (1 if parte != "ponto" else 3):
            return tipo
    return "desconhecido"


def ler_numero(img, caixa):
    x, y, w, h = [int(round(v)) for v in caixa]
    recorte = img[max(0, y - 2):y + h + 2, max(0, x - 2):x + w + 2]
    if recorte.size == 0:
        return None
    cinza = cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY)
    cinza = cv2.resize(cinza, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    _, bin_ = cv2.threshold(cinza, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    texto = pytesseract.image_to_string(bin_, config="--psm 7 -c tessedit_char_whitelist=0123456789.,-")
    texto = texto.strip().replace(",", "")
    if not re.fullmatch(r"-?\d+(\.\d+)?", texto):
        return None
    return float(texto)


def calibrar_eixo_y(img, partes):
    """Relação valor = a * y_pixel + b, a partir dos números à esquerda da área do gráfico."""
    areas = [b for n, b, _ in partes if n == "area_grafico"]
    numeros = [b for n, b, _ in partes if n == "numero_eixo"]
    if not numeros:
        return None
    x_area = areas[0][0] if areas else min(b[0] for b in numeros) + 40
    eixo_y = [b for b in numeros if b[0] + b[2] <= x_area + 3]      # à esquerda da área
    pontos = []
    for b in eixo_y:
        v = ler_numero(img, b)
        if v is not None:
            pontos.append((b[1] + b[3] / 2, v))
    if len(pontos) < 2:
        return None
    ys, vs = np.array(pontos).T
    a, b_ = np.polyfit(ys, vs, 1)
    # descarta leituras do OCR muito fora da reta e ajusta de novo
    resid = np.abs(a * ys + b_ - vs)
    ok = resid <= max(np.median(resid) * 3, 1e-9)
    if ok.sum() >= 2 and ok.sum() < len(ys):
        a, b_ = np.polyfit(ys[ok], vs[ok], 1)
    return a, b_


def valores_das_barras(img, partes):
    cal = calibrar_eixo_y(img, partes)
    if cal is None:
        return None
    a, b_ = cal
    barras = sorted([b for n, b, _ in partes if n == "barra"], key=lambda b: b[0] + b[2] / 2)
    return [float(a * b[1] + b_) for b in barras], barras    # topo da barra


def verdadeiros_em_ordem(dados):
    """Valores verdadeiros na ordem em que as barras aparecem da esquerda para a direita."""
    series = dados["series"]
    n_cat = len(series[0]["valores"])
    return [series[s]["valores"][c] for c in range(n_cat) for s in range(len(series))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--png", required=True)
    ap.add_argument("--modelo", default=None)
    ap.add_argument("--usar-gabarito", action="store_true")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--exemplos", type=int, default=6)
    a = ap.parse_args()
    coco = json.loads(Path(a.coco).read_text())
    imagens = coco["images"]
    if a.usar_gabarito:
        partes, fonte = partes_do_gabarito(coco), "gabarito"
    else:
        partes, fonte = partes_do_modelo(a.modelo, imagens, a.png, a.conf), "modelo"

    acertos_tipo, erros_rel, barras_ok, graficos_lidos, graficos_barras = 0, [], 0, 0, 0
    pasta_ex = Path("exemplos_leitura"); pasta_ex.mkdir(exist_ok=True)
    for im in imagens:
        p = partes.get(im["id"], [])
        tipo = tipo_do_grafico(p)
        acertos_tipo += tipo == im["tipo_grafico"]
        if im["tipo_grafico"] != "barras":
            continue
        graficos_barras += 1
        img = cv2.imread(str(Path(a.png) / im["file_name"]))
        lido = valores_das_barras(img, p)
        verdade = verdadeiros_em_ordem(im["dados"])
        if lido is None or len(lido[0]) != len(verdade):
            continue
        graficos_lidos += 1
        vals, caixas = lido
        for v, t in zip(vals, verdade):
            e = abs(v - t) / max(abs(t), 1e-9)
            erros_rel.append(e); barras_ok += e <= 0.05
        if graficos_lidos <= a.exemplos:
            for v, (x, y, w, h) in zip(vals, caixas):
                cv2.putText(img, f"{v:.0f}", (int(x), max(12, int(y) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 200), 1)
            cv2.imwrite(str(pasta_ex / f"{fonte}_{im['file_name']}"), img)

    res = {
        "fonte_das_partes": fonte,
        "graficos": len(imagens),
        "acuracia_tipo_grafico": acertos_tipo / max(len(imagens), 1),
        "graficos_de_barras": graficos_barras,
        "graficos_de_barras_lidos": graficos_lidos,
        "erro_relativo_mediano": float(np.median(erros_rel)) if erros_rel else None,
        "barras_com_erro_ate_5pct": barras_ok / max(len(erros_rel), 1),
    }
    print(json.dumps(res, indent=2, ensure_ascii=False))
    Path(f"resultados_leitura_graficos_{fonte}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
