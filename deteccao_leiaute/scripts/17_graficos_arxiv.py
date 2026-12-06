"""
Passo 17: gráficos reais de artigos de computação (arXiv), com caixas extraídas do próprio PDF.

Muitos gráficos em artigos de computação são vetoriais (feitos no matplotlib e embutidos no PDF):
a posição de cada texto e de cada traço está no arquivo. Este script aproveita isso, como o
passo 5 faz com as fórmulas do LaTeX:
  1. baixa artigos do arXiv de uma categoria (ou usa PDFs que você já tem);
  2. acha as figuras pela legenda ("Figure 3:", "Fig. 2.");
  3. nas figuras com eixos desenhados como vetor, acha a área do gráfico e classifica os textos
     ao redor pela posição: números das marcas, nomes dos eixos, título e legenda; e as barras
     pelos retângulos preenchidos;
  4. salva a imagem de cada gráfico, as caixas em COCO (com as mesmas classes do gerador) e uma
     cópia com as caixas desenhadas para você conferir.

As classes seguem as mesmas regras do gerador (passo 10): todo rótulo de marca vira numero_eixo
(números ou categorias), a caixa dos eixos vira area_grafico, e a caixa da legenda, legenda.
Gráficos em imagem (PNG dentro do PDF) e pizzas são ignorados, porque não têm vetores para ler.

Os rótulos são automáticos e podem errar (sobretudo título e legenda). Confira uma amostra:
abra a pasta revisao/, marque em conferencia.csv as caixas erradas e informe a taxa de erro.

Uso no Kaggle (com internet):
  python 17_graficos_arxiv.py --busca "cat:cs.LG" --n-artigos 40 --saida graficos_arxiv
Uso com PDFs que você já tem:
  python 17_graficos_arxiv.py --pdfs pasta_com_pdfs --saida graficos_arxiv
Depois, avalie o modelo já treinado, sem treinar de novo:
  python 04_avaliar.py --gt graficos_arxiv/coco/test.json --png graficos_arxiv/png \\
      --classes-treino dados_graficos/coco/train.json --yolo runs/yolo_graficos/weights/best.pt --img 640
Licença: os artigos do arXiv têm licenças variadas; use as imagens só para avaliação na pesquisa
e não as redistribua.
"""
import argparse, csv, json, re, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

CLASSES = ["titulo", "rotulo_eixo", "numero_eixo", "legenda", "area_grafico", "barra", "ponto", "linha", "fatia"]
CORES = {"titulo": "red", "rotulo_eixo": "orange", "numero_eixo": "blue", "legenda": "green",
         "area_grafico": "purple", "barra": "brown"}
NUMERO = re.compile(r"^[−\-+]?\(?\d+([.,]\d+)?([eE][−\-+]?\d+)?\)?[%kKMB×x]?$|^10[−\-]?\d+$")
LEGENDA_FIG = re.compile(r"^(Figure|Fig\.?|Figura)$", re.I)


# ---------------------------------------------------------------- arXiv
def buscar_arxiv(busca, n):
    """Lista ids de artigos recentes pela API pública do arXiv."""
    q = urllib.parse.urlencode({"search_query": busca, "start": 0, "max_results": n,
                                "sortBy": "submittedDate", "sortOrder": "descending"})
    with urllib.request.urlopen("https://export.arxiv.org/api/query?" + q, timeout=60) as r:
        raiz = ET.fromstring(r.read())
    ns = {"a": "http://www.w3.org/2005/Atom"}
    return [e.find("a:id", ns).text.rsplit("/abs/", 1)[1] for e in raiz.findall("a:entry", ns)]


def baixar(ids, pasta):
    pasta.mkdir(parents=True, exist_ok=True)
    for i in ids:
        destino = pasta / (i.replace("/", "_") + ".pdf")
        if destino.exists():
            continue
        try:
            urllib.request.urlretrieve(f"https://arxiv.org/pdf/{i}", destino)
            print("  baixado", i)
        except Exception as e:
            print("  falhou", i, e)
        time.sleep(3)   # o arXiv pede no máximo uma requisição a cada 3 segundos


# ---------------------------------------------------------------- geometria
def uniao(caixas):
    return (min(c[0] for c in caixas), min(c[1] for c in caixas), max(c[2] for c in caixas), max(c[3] for c in caixas))


def dentro(c, r, folga=0.0):
    return c[0] >= r[0] - folga and c[1] >= r[1] - folga and c[2] <= r[2] + folga and c[3] <= r[3] + folga


def caixa(o):
    return (o["x0"], o["top"], o["x1"], o["bottom"])


def juntar_palavras(palavras, folga_fator=0.6):
    """Junta palavras da mesma linha que estão próximas (um rótulo com várias palavras)."""
    grupos = []
    for w in sorted(palavras, key=lambda w: (round(w["top"]), w["x0"])):
        if grupos:
            g = grupos[-1]
            ult = g[-1]
            mesma_linha = abs(w["top"] - ult["top"]) < 0.5 * w["size"]
            perto = w["x0"] - ult["x1"] < folga_fator * w["size"]
            if mesma_linha and perto:
                g.append(w)
                continue
        grupos.append([w])
    return [(uniao([caixa(w) for w in g]), " ".join(w["text"] for w in g)) for g in grupos]


# ---------------------------------------------------------------- figuras e gráficos
def legendas_de_figura(palavras):
    """Palavras que começam uma legenda de figura: 'Figure' seguido de um número."""
    achadas = []
    ordem = sorted(palavras, key=lambda w: (round(w["top"]), w["x0"]))
    for a, b in zip(ordem, ordem[1:]):
        if LEGENDA_FIG.match(a["text"]) and re.match(r"^\d+[:.]?$", b["text"]) and abs(a["top"] - b["top"]) < 2:
            achadas.append(a)
    return achadas


def regiao_da_figura(pagina, legenda, tracos):
    """A figura fica acima da legenda, na mesma coluna: junta os traços contíguos subindo a partir dela."""
    W = pagina.width
    linha = [w for w in pagina.extract_words() if abs(w["top"] - legenda["top"]) < 2]
    ini, fim = min(w["x0"] for w in linha), max(w["x1"] for w in linha)
    if ini < W / 2 - 20 and fim > W / 2 + 20:
        col = (0, W)          # legenda atravessa o meio da página: figura de largura inteira
    elif ini >= W * 0.45:
        col = (W / 2, W)
    else:
        col = (0, W / 2)
    candidatos = [c for c in tracos if c[3] <= legenda["top"] + 1 and c[0] >= col[0] - 5 and c[2] <= col[1] + 5]
    candidatos.sort(key=lambda c: -c[3])
    if not candidatos:
        return None
    regiao, base = None, legenda["top"]
    for c in candidatos:
        if base - c[3] > 40:      # um vão grande acima: acabou a figura
            break
        regiao = c if regiao is None else uniao([regiao, c])
        base = min(base, c[1])
    return regiao


def achar_eixos(linhas, regiao):
    """Pares de linha vertical e horizontal que se encontram no canto inferior esquerdo."""
    hs = [l for l in linhas if abs(l[3] - l[1]) < 1.5 and l[2] - l[0] > 40 and dentro(l, regiao, 2)]
    vs = [l for l in linhas if abs(l[2] - l[0]) < 1.5 and l[3] - l[1] > 30 and dentro(l, regiao, 2)]
    areas = []
    for v in vs:
        for h in hs:
            if abs(h[0] - v[0]) < 3 and abs(h[1] - v[3]) < 3:
                a = (v[0], v[1], h[2], h[1])
                if not any(dentro(a, b, 3) and dentro(b, a, 3) for b in areas):
                    areas.append(a)
    return areas


def rotular_grafico(area, palavras, retangulos, regiao, linhas_curtas=()):
    """Classifica os textos e retângulos ao redor de uma área de gráfico pela posição."""
    x0, y0, x1, y1 = area
    anots = [("area_grafico", area)]
    em_volta = [w for w in palavras if dentro(caixa(w), (regiao[0] - 60, regiao[1] - 30, regiao[2] + 10, regiao[3] + 40))]
    usadas = set()

    # números das marcas do eixo x: primeira linha logo abaixo do eixo, ao longo da área
    abaixo = [w for w in em_volta if 0 <= w["top"] - y1 < 1.6 * w["size"] and x0 - 10 <= (w["x0"] + w["x1"]) / 2 <= x1 + 10]
    for c, t in juntar_palavras(abaixo, 0.4):
        anots.append(("numero_eixo", c))
    usadas |= {id(w) for w in abaixo}
    fim_marcas_x = max([w["bottom"] for w in abaixo], default=y1)

    # números das marcas do eixo y: à esquerda do eixo, alinhados à direita, ao longo da altura
    esquerda = [w for w in em_volta if w["upright"] and 0 <= x0 - w["x1"] < 2.0 * w["size"]
                and y0 - 5 <= (w["top"] + w["bottom"]) / 2 <= y1 + 5]
    for w in esquerda:
        anots.append(("numero_eixo", caixa(w)))
    usadas |= {id(w) for w in esquerda}
    ini_marcas_y = min([w["x0"] for w in esquerda], default=x0)

    # nome do eixo x: a linha seguinte, abaixo das marcas
    nome_x = [w for w in em_volta if id(w) not in usadas and 0 <= w["top"] - fim_marcas_x < 1.8 * w["size"]
              and x0 - 10 <= (w["x0"] + w["x1"]) / 2 <= x1 + 10]
    if nome_x:
        anots.append(("rotulo_eixo", uniao([caixa(w) for w in nome_x])))
        usadas |= {id(w) for w in nome_x}

    # nome do eixo y: texto girado à esquerda das marcas
    nome_y = [w for w in em_volta if id(w) not in usadas and not w["upright"] and w["x1"] <= ini_marcas_y + 2
              and ini_marcas_y - w["x1"] < 3 * w["size"]]
    if nome_y:
        anots.append(("rotulo_eixo", uniao([caixa(w) for w in nome_y])))
        usadas |= {id(w) for w in nome_y}

    # título: linha logo acima da área, centrada sobre ela
    titulo = [w for w in em_volta if id(w) not in usadas and 0 <= y0 - w["bottom"] < 2.0 * w["size"]
              and x0 <= (w["x0"] + w["x1"]) / 2 <= x1]
    if titulo:
        anots.append(("titulo", uniao([caixa(w) for w in titulo])))
        usadas |= {id(w) for w in titulo}

    # legenda: moldura desenhada dentro da área que contém texto; se não houver, o texto não numérico dentro da área
    dentro_area = [w for w in em_volta if id(w) not in usadas and dentro(caixa(w), area) and not NUMERO.match(w["text"])]
    # moldura: retângulo com contorno ou forma fechada e preenchida de branco (a da legenda do matplotlib);
    # uma curva de dados só com contorno não é moldura, mesmo que a caixa dela contenha o texto
    def eh_moldura(r):
        c = r["caixa"]
        pequena = (c[2] - c[0]) * (c[3] - c[1]) < 0.6 * (x1 - x0) * (y1 - y0)
        fechada = (r["traco"] and not r["curva"]) or (r["curva"] and r.get("preenchida"))
        return pequena and fechada and not r["preenchido_cor"]
    molduras = [r for r in retangulos if dentro(r["caixa"], area, 1) and eh_moldura(r)
                and any(dentro(caixa(w), r["caixa"], 1) for w in dentro_area)]
    if molduras:
        leg = max(molduras, key=lambda r: (r["caixa"][2] - r["caixa"][0]) * (r["caixa"][3] - r["caixa"][1]))["caixa"]
        anots.append(("legenda", leg))
    elif dentro_area:
        leg = uniao([caixa(w) for w in dentro_area])
        perto = (leg[0] - 35, leg[1] - 3, leg[2], leg[3] + 3)
        amostras = [r["caixa"] for r in retangulos if r["preenchido_cor"] and dentro(r["caixa"], perto)
                    and r["caixa"][2] - r["caixa"][0] < 25]
        amostras += [l for l in linhas_curtas if dentro(l, perto) and l[2] - l[0] < 35]
        leg = uniao([leg] + amostras)
        anots.append(("legenda", leg))
    else:
        leg = None

    # barras: retângulos preenchidos dentro da área, apoiados no eixo x (ou no eixo y, se horizontais)
    for r in retangulos:
        c = r["caixa"]
        if r["curva"] or not r["preenchido_cor"] or not dentro(c, area, 1.5):   # barras são retângulos; pontos são curvas
            continue
        if leg and dentro(c, leg, 1):
            continue
        w, h = c[2] - c[0], c[3] - c[1]
        if w < 1.5 or h < 1 or (w > 0.9 * (x1 - x0) and h > 0.9 * (y1 - y0)):
            continue
        if abs(c[3] - y1) < 2.5 or abs(c[0] - x0) < 2.5:
            anots.append(("barra", c))
    return anots


def cor_preenchida(r):
    """Retângulo com cor de preenchimento que não é branca (fundo)."""
    if not r.get("fill"):
        return False
    cor = r.get("non_stroking_color")
    if cor is None:
        return True
    if isinstance(cor, (int, float)):
        cor = [cor]
    cor = list(cor)
    return not all(abs(v - 1) < 0.02 for v in cor)


def processar_pdf(caminho, saida, dpi, coco, linhas_csv):
    import pdfplumber
    with pdfplumber.open(caminho) as pdf:
        for npag, pagina in enumerate(pdf.pages):
            try:
                palavras = pagina.extract_words(extra_attrs=["size", "upright"], keep_blank_chars=False)
            except Exception:
                continue
            legendas = legendas_de_figura(palavras)
            if not legendas:
                continue
            linhas = [caixa(l) for l in pagina.lines] + [caixa(r) for r in pagina.rects
                                                       if min(r["width"], r["height"]) < 1.5]
            # retângulos e curvas fechadas (a moldura da legenda do matplotlib tem cantos arredondados)
            formas = list(pagina.rects) + [c for c in pagina.curves if c.get("fill") or c.get("stroke")]
            retangulos = [{"caixa": caixa(r), "traco": bool(r.get("stroke")), "preenchido_cor": cor_preenchida(r),
                           "preenchida": bool(r.get("fill")), "curva": r in pagina.curves} for r in formas]
            # moldura fechada dos eixos (algumas bibliotecas desenham um retângulo em vez de quatro linhas):
            # usa a borda esquerda e a de baixo como eixos
            for r in retangulos:
                x0, y0, x1, y1 = r["caixa"]
                if r["traco"] and not r["curva"] and x1 - x0 > 40 and y1 - y0 > 30:
                    linhas += [(x0, y0, x0, y1), (x0, y1, x1, y1)]
            tracos = linhas + [r["caixa"] for r in retangulos] + [caixa(c) for c in pagina.curves]
            for nfig, leg in enumerate(legendas):
                regiao = regiao_da_figura(pagina, leg, tracos)
                if regiao is None:
                    continue
                areas = achar_eixos(linhas, regiao)
                if not areas:
                    # estilo sem eixos desenhados (seaborn, ggplot): fundo preenchido do tamanho do gráfico
                    areas = [r["caixa"] for r in retangulos if r["preenchido_cor"] and not r["curva"]
                             and dentro(r["caixa"], regiao, 2) and r["caixa"][2] - r["caixa"][0] > 60
                             and r["caixa"][3] - r["caixa"][1] > 40]
                for ngraf, area in enumerate(areas):
                    curtas = [caixa(l) for l in pagina.lines] + [caixa(c) for c in pagina.curves if not c.get('fill')]
                    anots = rotular_grafico(area, palavras, retangulos, regiao, curtas)
                    if sum(1 for c, _ in anots if c == "numero_eixo") < 3:
                        continue    # sem marcas suficientes: provavelmente não é um gráfico
                    salvar(pagina, caminho, npag, nfig, ngraf, area, anots, saida, dpi, coco, linhas_csv)


def salvar(pagina, caminho, npag, nfig, ngraf, area, anots, saida, dpi, coco, linhas_csv):
    from PIL import ImageDraw
    recorte = uniao([c for _, c in anots])
    recorte = (max(0, recorte[0] - 8), max(0, recorte[1] - 8), min(pagina.width, recorte[2] + 8), min(pagina.height, recorte[3] + 8))
    img = pagina.crop(recorte).to_image(resolution=dpi).original.convert("RGB")
    esc = dpi / 72
    nome = f"{caminho.stem}_p{npag + 1}_f{nfig + 1}_g{ngraf + 1}.png"
    img.save(saida / "png" / nome)
    W, H = img.size
    iid = len(coco["images"]) + 1
    coco["images"].append({"id": iid, "file_name": nome, "width": W, "height": H, "origem": caminho.name, "pagina": npag + 1})
    cid = {n: i + 1 for i, n in enumerate(CLASSES)}
    revisao = img.copy()
    d = ImageDraw.Draw(revisao)
    for classe, c in anots:
        x, y = (c[0] - recorte[0]) * esc, (c[1] - recorte[1]) * esc
        w, h = (c[2] - c[0]) * esc, (c[3] - c[1]) * esc
        x, y = max(0.0, x), max(0.0, y)
        w, h = min(w, W - x), min(h, H - y)
        if w <= 1 or h <= 1:
            continue
        coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": iid, "category_id": cid[classe],
                                    "bbox": [round(x, 1), round(y, 1), round(w, 1), round(h, 1)], "area": w * h, "iscrowd": 0})
        d.rectangle([x, y, x + w, y + h], outline=CORES[classe], width=2)
    revisao.save(saida / "revisao" / nome)
    contagem = {c: sum(1 for k, _ in anots if k == c) for c in CORES}
    linhas_csv.append({"arquivo": nome, **contagem, "caixas_erradas": "", "caixas_faltando": "", "observacao": ""})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--busca", default="cat:cs.LG", help="consulta do arXiv, por exemplo cat:cs.CV ou cat:cs.HC")
    ap.add_argument("--n-artigos", type=int, default=40)
    ap.add_argument("--pdfs", default=None, help="pasta com PDFs já baixados (pula o download)")
    ap.add_argument("--saida", default="graficos_arxiv")
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--max-graficos", type=int, default=300)
    a = ap.parse_args()
    saida = Path(a.saida)
    for p in ("png", "revisao", "coco"):
        (saida / p).mkdir(parents=True, exist_ok=True)
    pasta_pdfs = Path(a.pdfs) if a.pdfs else saida / "pdfs"
    if not a.pdfs:
        ids = buscar_arxiv(a.busca, a.n_artigos)
        print(f"{len(ids)} artigos encontrados para {a.busca}")
        baixar(ids, pasta_pdfs)

    coco = {"images": [], "annotations": [], "categories": [{"id": i + 1, "name": n} for i, n in enumerate(CLASSES)]}
    linhas_csv = []
    for pdf in sorted(pasta_pdfs.glob("*.pdf")):
        if len(coco["images"]) >= a.max_graficos:
            break
        try:
            antes = len(coco["images"])
            processar_pdf(pdf, saida, a.dpi, coco, linhas_csv)
            print(f"  {pdf.name}: {len(coco['images']) - antes} gráficos vetoriais")
        except Exception as e:
            print(f"  {pdf.name}: ignorado ({e})")

    (saida / "coco" / "test.json").write_text(json.dumps(coco, ensure_ascii=False))
    with open(saida / "conferencia.csv", "w", newline="") as f:
        campos = ["arquivo"] + list(CORES) + ["caixas_erradas", "caixas_faltando", "observacao"]
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader(); w.writerows(linhas_csv)
    por_classe = {n: sum(1 for x in coco["annotations"] if x["category_id"] == i + 1) for i, n in enumerate(CLASSES)}
    print(f"\n{len(coco['images'])} gráficos, {len(coco['annotations'])} caixas: {por_classe}")
    print(f"Confira as imagens em {saida / 'revisao'} (cores: " + ", ".join(f"{k}={v}" for k, v in CORES.items())
          + f") e anote os erros em {saida / 'conferencia.csv'}.")


if __name__ == "__main__":
    main()
