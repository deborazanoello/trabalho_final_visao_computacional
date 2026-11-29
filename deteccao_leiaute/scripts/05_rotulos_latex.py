r"""
Passo 5: gera automaticamente as caixas das fórmulas a partir do código-fonte LaTeX
(a ideia da base DocBank), sem anotação manual.

Como funciona:
  1. Compila o artigo duas vezes: a versão original e uma versão em que toda fórmula
     dentro da linha ($...$) sai em vermelho e toda fórmula separada (\[...\], equation,
     align...) sai em azul. A cor não muda a posição de nada na página.
  2. Renderiza as duas versões como imagens.
  3. Os pixels que ficaram vermelhos ou azuis na versão colorida, e não eram dessa cor na
     original, são as fórmulas. Isso evita confundir com figuras que já eram vermelhas.
  4. Junta os pixels próximos em caixas e grava tudo no formato COCO, sobre as imagens
     da versão original (a que os modelos vão ver).

Entrada: uma pasta com um subdiretório por artigo, cada um com o código-fonte já extraído.
  Para baixar do arXiv: https://arxiv.org/e-print/<id> (é um .tar.gz); extraia em <pasta>/<id>/.

Uso:
  python 05_rotulos_latex.py --artigos /content/latex/fontes --saida /content/latex \
      --amostra 20

Saída:
  <saida>/paginas/*.png        páginas originais
  <saida>/rotulos.json         caixas no formato COCO (formula_inline, formula_display)
  <saida>/conferir/*.png       amostra com as caixas desenhadas, para conferência manual
"""
import argparse, json, random, re, shutil, subprocess, tempfile
from pathlib import Path

import cv2
import numpy as np

CORES = r"""
\makeatletter
\everymath\expandafter{\the\everymath\color[RGB]{255,0,0}}
\everydisplay\expandafter{\the\everydisplay\color[RGB]{0,0,255}}
\@ifpackageloaded{hyperref}{\hypersetup{hidelinks}}{}
\makeatother
"""
CATEGORIAS = [{"id": 1, "name": "formula_inline"}, {"id": 2, "name": "formula_display"}]


def achar_principal(pasta):
    candidatos = [t for t in pasta.rglob("*.tex")
                  if "\\documentclass" in t.read_text(errors="ignore")
                  and "\\begin{document}" in t.read_text(errors="ignore")]
    return candidatos[0] if candidatos else None


def compilar(pasta, arquivo, tempo=180):
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", arquivo.name],
                       cwd=arquivo.parent, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=tempo)
    pdf = arquivo.with_suffix(".pdf")
    return pdf if pdf.exists() else None


def renderizar(pdf, prefixo, largura):
    subprocess.run(["pdftoppm", "-png", "-scale-to", str(largura), str(pdf), str(prefixo)], check=True)
    return sorted(prefixo.parent.glob(prefixo.name + "-*.png"))


def mascara_cor(img, canal):
    # img em BGR. canal "r" = vermelho puro, "b" = azul puro (com tolerância para a suavização).
    b, g, r = [img[..., i].astype(int) for i in range(3)]
    if canal == "r":
        return (r - np.maximum(g, b) > 80)
    return (b - np.maximum(g, r) > 80)


def caixas(mascara, kernel, area_min):
    m = (mascara * 255).astype(np.uint8)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_RECT, kernel))
    n, _, stats, _ = cv2.connectedComponentsWithStats(m)
    saida = []
    kx, ky = kernel[0] // 2, kernel[1] // 2
    for x, y, w, h, area in stats[1:]:
        if area < area_min:
            continue
        # desfaz a dilatação para a caixa ficar justa
        saida.append([int(x + kx), int(y + ky), int(max(w - 2 * kx, 1)), int(max(h - 2 * ky, 1))])
    return saida


def processar(pasta_artigo, saida, largura, coco, prox_img, prox_anot):
    principal = achar_principal(pasta_artigo)
    if principal is None:
        print("sem .tex principal:", pasta_artigo.name); return prox_img, prox_anot
    with tempfile.TemporaryDirectory() as tmp:
        orig = Path(tmp) / "orig"; cor = Path(tmp) / "cor"
        shutil.copytree(pasta_artigo, orig); shutil.copytree(pasta_artigo, cor)
        rel = principal.relative_to(pasta_artigo)
        arq_cor = cor / rel
        texto = arq_cor.read_text(errors="ignore")
        texto = re.sub(r"(\\begin\{document\})", lambda m: "\\usepackage{xcolor}\n" + m.group(1) + CORES, texto, count=1)
        arq_cor.write_text(texto)
        try:
            pdf_o = compilar(orig, orig / rel); pdf_c = compilar(cor, arq_cor)
        except subprocess.TimeoutExpired:
            print("tempo esgotado:", pasta_artigo.name); return prox_img, prox_anot
        if not pdf_o or not pdf_c:
            print("não compilou:", pasta_artigo.name); return prox_img, prox_anot
        pags_o = renderizar(pdf_o, Path(tmp) / "o", largura)
        pags_c = renderizar(pdf_c, Path(tmp) / "c", largura)
        if len(pags_o) != len(pags_c):
            print("número de páginas diferente, descartado:", pasta_artigo.name); return prox_img, prox_anot
        for i, (po, pc) in enumerate(zip(pags_o, pags_c), 1):
            io, ic = cv2.imread(str(po)), cv2.imread(str(pc))
            if io.shape != ic.shape:
                continue
            inline = mascara_cor(ic, "r") & ~mascara_cor(io, "r")
            display = mascara_cor(ic, "b") & ~mascara_cor(io, "b")
            cx_di = []
            for x, y, w, h in caixas(display, (31, 15), 60):
                # Inclui as partes da fórmula separada que saíram vermelhas (índices, limites)
                # e as retira da máscara das fórmulas na linha.
                y0, y1 = max(0, y - 12), min(io.shape[0], y + h + 12)
                x0, x1 = max(0, x - 12), min(io.shape[1], x + w + 12)
                regiao = display[y0:y1, x0:x1] | inline[y0:y1, x0:x1]
                ys, xs = np.nonzero(regiao)
                if len(xs):
                    x, y = int(x0 + xs.min()), int(y0 + ys.min())
                    w, h = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
                inline[y0:y1, x0:x1] = False
                # Limites de somatórios e integrais às vezes não recebem a cor: estende a caixa
                # para a tinta escura logo acima e abaixo, dentro da mesma faixa horizontal.
                ya, yb = max(0, y - 14), min(io.shape[0], y + h + 14)
                tinta = cv2.cvtColor(io[ya:yb, x:x + w], cv2.COLOR_BGR2GRAY) < 160
                ys = np.nonzero(tinta.any(axis=1))[0]
                if len(ys):
                    novo_y0, novo_y1 = min(y, ya + int(ys.min())), max(y + h, ya + int(ys.max()) + 1)
                    y, h = novo_y0, novo_y1 - novo_y0
                cx_di.append([x, y, w, h])
            # Fórmulas na linha nunca dividem a linha com uma fórmula separada: o que sobrou
            # nessa faixa é o número da equação, por exemplo "(1)".
            cx_in = [b for b in caixas(inline, (9, 3), 20)
                     if not any(d[1] <= b[1] + b[3] / 2 <= d[1] + d[3] for d in cx_di)]
            if not cx_in and not cx_di:
                continue
            nome = f"{pasta_artigo.name}_p{i:02d}.png"
            shutil.copy(po, saida / "paginas" / nome)
            h, w = io.shape[:2]
            coco["images"].append({"id": prox_img, "file_name": nome, "width": w, "height": h})
            for cat, lista in [(1, cx_in), (2, cx_di)]:
                for bx in lista:
                    coco["annotations"].append({"id": prox_anot, "image_id": prox_img, "category_id": cat,
                                                "bbox": bx, "area": bx[2] * bx[3], "iscrowd": 0})
                    prox_anot += 1
            prox_img += 1
    print("ok:", pasta_artigo.name)
    return prox_img, prox_anot


def desenhar_amostra(coco, saida, n):
    pasta = saida / "conferir"; pasta.mkdir(exist_ok=True)
    por_img = {}
    for a in coco["annotations"]:
        por_img.setdefault(a["image_id"], []).append(a)
    for im in random.Random(0).sample(coco["images"], min(n, len(coco["images"]))):
        img = cv2.imread(str(saida / "paginas" / im["file_name"]))
        for a in por_img.get(im["id"], []):
            x, y, w, h = a["bbox"]
            cor = (0, 0, 255) if a["category_id"] == 1 else (255, 0, 0)
            cv2.rectangle(img, (x, y), (x + w, y + h), cor, 2)
        cv2.imwrite(str(pasta / im["file_name"]), img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artigos", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--largura", type=int, default=1025)
    ap.add_argument("--amostra", type=int, default=20)
    a = ap.parse_args()
    saida = Path(a.saida); (saida / "paginas").mkdir(parents=True, exist_ok=True)
    coco = {"images": [], "annotations": [], "categories": CATEGORIAS}
    prox_img, prox_anot = 1, 1
    for pasta in sorted(p for p in Path(a.artigos).iterdir() if p.is_dir()):
        prox_img, prox_anot = processar(pasta, saida, a.largura, coco, prox_img, prox_anot)
    (saida / "rotulos.json").write_text(json.dumps(coco))
    desenhar_amostra(coco, saida, a.amostra)
    n_in = sum(1 for x in coco["annotations"] if x["category_id"] == 1)
    n_di = len(coco["annotations"]) - n_in
    print(f"\n{len(coco['images'])} páginas, {n_in} fórmulas na linha, {n_di} fórmulas separadas")


if __name__ == "__main__":
    main()
