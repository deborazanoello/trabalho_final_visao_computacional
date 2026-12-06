# %% [markdown]
# # Rodar o trabalho no VS Code
# Clique em **Run Cell** em cada bloco, em ordem. É o mesmo passo a passo do caderno do Kaggle.
#
# **O que roda bem no seu Mac (sem GPU):** preparar e explorar os dados, gerar os gráficos, ler os
# gráficos com o gabarito, avaliar os modelos já treinados e medir o tempo por página na CPU.
#
# **O que precisa de GPU (Kaggle):** os treinos (células marcadas com [GPU]). Na CPU de um Mac com
# Intel, cada treino levaria muitas horas. Treine no Kaggle, baixe o `para_o_mac.zip` da seção 10
# do caderno, descompacte na pasta `trabalho_final_visao_computacional` e pule as células [GPU].
#
# No Mac com Intel, use Python 3.12 ou mais antigo: o PyTorch não tem versões novas para ele.

# %%
import os, subprocess, sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
RAIZ = AQUI.parent                                  # pasta deteccao_leiaute
DOCLAYNET = RAIZ.parent / "dados" / "DocLayNet"     # onde está a DocLayNet (ou a amostra do Kaggle)
DADOS = RAIZ.parent / "saida" / "leiaute"           # o que os scripts geram (fora do git)
GRAF = RAIZ.parent / "saida" / "graficos"
LATEX = RAIZ.parent / "saida" / "latex"

TIPOS = "todas"          # ou "scientific_articles", ou vários separados por vírgula
FRACAO_TREINO = 0.01     # parte do treino oficial: 0.01 = 1%, 0.05 = 5%
PAGINAS_VAL = 500        # a validação é sorteada; o teste oficial é usado inteiro
EPOCAS = 15
YOLO_PAGINA = "yolo_5pct"        # nome do treino das páginas (no Kaggle: yolo_1pct, yolo_5pct...)
YOLO_GRAFICOS = "yolo_graficos"


def rodar(script, *args):
    """Roda um dos scripts e mostra a saída aqui embaixo."""
    cmd = [sys.executable, str(AQUI / script), *map(str, args)]
    print(">", " ".join(cmd[1:]))
    subprocess.run(cmd, check=True, cwd=RAIZ)


def explorar(arq_coco, pasta_img):
    """Abre o 00_explorar_dados.py com os caminhos indicados."""
    os.environ["ARQ_COCO"], os.environ["PASTA_IMG"] = str(arq_coco), str(pasta_img)
    exec(open(AQUI / "00_explorar_dados.py", encoding="utf-8").read(), {})


print("DocLayNet:", DOCLAYNET, "| existe?", DOCLAYNET.exists())

# %% [markdown]
# # Parte A: entender a página
# ## A1. Preparar os dados
# Pule se você trouxe a amostra do Kaggle (ela já vem preparada em `saida/leiaute`).
# Precisa da DocLayNet descompactada em `dados/DocLayNet` (cerca de 28 GB).

# %%
rodar("01_preparar_doclaynet.py", "--doclaynet", DOCLAYNET, "--saida", DADOS, "--categoria", TIPOS,
      "--frac-train", FRACAO_TREINO, "--max-val", PAGINAS_VAL)

# %% [markdown]
# ## A2. Entender os dados

# %%
explorar(DADOS / "coco" / "train.json", DOCLAYNET / "PNG")

# %% [markdown]
# ## A3. [GPU] Treinar o YOLO nas páginas

# %%
rodar("02_treinar_ultralytics.py", "--modelo", "yolov8s.pt", "--dados", DADOS / "yolo" / "data.yaml",
      "--epocas", EPOCAS, "--nome", YOLO_PAGINA)

# %% [markdown]
# ## A4. Avaliar e medir o tempo na CPU
# Com a amostra do Kaggle, isto avalia 200 páginas: serve para ver o tempo no seu computador.
# Os números do trabalho são os do Kaggle, no teste completo.

# %%
rodar("04_avaliar.py", "--gt", DADOS / "coco" / "test.json", "--png", DOCLAYNET / "PNG",
      "--classes-treino", DADOS / "coco" / "train.json",
      "--yolo", RAIZ / "runs" / YOLO_PAGINA / "weights" / "best.pt", "--cpu")

# %% [markdown]
# # Parte B: ler os gráficos
# ## B1. Gerar os gráficos e olhar os dados (roda bem no Mac: poucos minutos)

# %%
rodar("10_graficos_sinteticos.py", "--saida", GRAF, "--n-train", 3000, "--n-val", 300, "--n-test", 500,
      "--defeitos", 0.5, "--robustez")
explorar(GRAF / "coco" / "train.json", GRAF / "png")

# %% [markdown]
# ## B2. Ler os gráficos com as caixas do gabarito (sem modelo, roda no Mac)
# Mostra o melhor que o OCR e a calibração do eixo conseguem.

# %%
rodar("11_ler_grafico.py", "--coco", GRAF / "coco" / "test.json", "--png", GRAF / "png", "--usar-gabarito")

# %% [markdown]
# ## B3. [GPU] Treinar o YOLO nas partes dos gráficos

# %%
rodar("02_treinar_ultralytics.py", "--modelo", "yolov8s.pt", "--dados", GRAF / "yolo" / "data.yaml",
      "--epocas", EPOCAS, "--img", 640, "--nome", YOLO_GRAFICOS)

# %% [markdown]
# ## B4. Avaliar a detecção das partes e ler os gráficos com o modelo

# %%
modelo_graf = RAIZ / "runs" / YOLO_GRAFICOS / "weights" / "best.pt"
rodar("04_avaliar.py", "--gt", GRAF / "coco" / "test.json", "--png", GRAF / "png",
      "--classes-treino", GRAF / "coco" / "train.json", "--yolo", modelo_graf, "--img", 640)
rodar("11_ler_grafico.py", "--coco", GRAF / "coco" / "test.json", "--png", GRAF / "png", "--modelo", modelo_graf)

# %% [markdown]
# ## B5. Robustez: a leitura em cada nível de defeito (com o gabarito, roda no Mac)

# %%
for nivel in ["sem_defeito", "sombra_leve", "sombra_forte", "corte_10", "corte_30", "cobertura", "escaneamento"]:
    print("\n#####", nivel)
    rodar("11_ler_grafico.py", "--coco", GRAF / "coco" / f"test_{nivel}.json", "--png", GRAF / "png_robustez",
          "--usar-gabarito")

# %% [markdown]
# ## B6. Dados reais: baixar as bases (precisa de HF_TOKEN; veja o topo de 13_baixar_bases.py)

# %%
rodar("13_baixar_bases.py", "--base", "scivqa", "--saida", RAIZ / "bases_reais")
rodar("14_converter_pmc.py", "--hf", "Pengyu965/ChartDete-PMC2022", "--saida", RAIZ / "dados_pmc")

# %% [markdown]
# ## B7. [GPU] Só real, só sintético ou os dois (partes dos gráficos, teste real)

# %%
rodar("15_real_vs_sintetico.py", "--sint", GRAF, "--real", RAIZ / "dados_pmc",
      "--modelo-sintetico", RAIZ / "runs" / YOLO_GRAFICOS / "weights" / "best.pt",
      "--n-real", 50, 100, 200, 500, 0, "--sementes", 0, 1, 2, "--epocas", EPOCAS)   # retoma se parar

# %% [markdown]
# ## B8. [GPU] Que tipo de figura é? (ACL-Fig, 19 tipos, com e sem gráficos sintéticos)

# %%
rodar("16_classificar_figuras.py", "--figuras", RAIZ / "bases_reais" / "scivqa" / "por_tipo", "--sint", GRAF,
      "--fracoes", 0.1, 0.25, 0.5, 1.0, "--n-sint", 200, "--epocas", 10, "--sementes", 0, 1, 2)

# %% [markdown]
# ## B9. Gráficos de artigos de computação (só teste; a busca no arXiv precisa de internet)

# %%
rodar("17_graficos_arxiv.py", "--busca", "cat:cs.LG", "--n-artigos", 40, "--saida", RAIZ / "graficos_arxiv")
rodar("04_avaliar.py", "--gt", RAIZ / "graficos_arxiv" / "coco" / "test.json", "--png", RAIZ / "graficos_arxiv" / "png",
      "--classes-treino", GRAF / "coco" / "train.json",
      "--yolo", RAIZ / "runs" / YOLO_GRAFICOS / "weights" / "best.pt", "--img", 640)

# %% [markdown]
# ## B10. [GPU] Outro gerador sintético: PlotQA (depois de terça; download grande, rode no Kaggle)

# %%
rodar("18_converter_plotqa.py", "--saida", RAIZ / "dados_plotqa", "--n", 3000)
rodar("15_real_vs_sintetico.py", "--sint", RAIZ / "dados_plotqa", "--real", RAIZ / "dados_pmc",
      "--n-real", 50, 200, 0, "--sementes", 0, 1, 2, "--epocas", EPOCAS)

# %% [markdown]
# # Extras (opcionais)
# ## Fórmulas na linha, a partir do LaTeX
# Precisa do LaTeX (pdflatex) e do poppler (pdftoppm) instalados.
# Coloque o código-fonte de cada artigo em `dados/latex/<id>/` (do arXiv: https://arxiv.org/e-print/<id>).

# %%
rodar("05_rotulos_latex.py", "--artigos", RAIZ.parent / "dados" / "latex", "--saida", LATEX, "--amostra", 10)
explorar(LATEX / "rotulos.json", LATEX / "paginas")
for alvo in ["formula_inline", "formula_display"]:
    rodar("04_avaliar.py", "--gt", LATEX / "rotulos.json", "--png", LATEX / "paginas",
          "--classes-treino", DADOS / "coco" / "train.json",
          "--yolo", RAIZ / "runs" / YOLO_PAGINA / "weights" / "best.pt", "--mapa", f"Formula:{alvo}")

# %% [markdown]
# ## [GPU] Outros detectores: RT-DETR e Faster R-CNN

# %%
rodar("02_treinar_ultralytics.py", "--modelo", "rtdetr-l.pt", "--dados", DADOS / "yolo" / "data.yaml",
      "--epocas", EPOCAS, "--lote", 4)
rodar("03_treinar_faster_rcnn.py", "--coco", DADOS / "coco", "--png", DOCLAYNET / "PNG", "--epocas", max(EPOCAS // 2, 1))
rodar("04_avaliar.py", "--gt", DADOS / "coco" / "test.json", "--png", DOCLAYNET / "PNG",
      "--classes-treino", DADOS / "coco" / "train.json",
      "--yolo", RAIZ / "runs" / YOLO_PAGINA / "weights" / "best.pt",
      "--rtdetr", RAIZ / "runs" / "rtdetr-l" / "weights" / "best.pt",
      "--frcnn", RAIZ / "runs" / "faster_rcnn" / "modelo.pth")

# %% [markdown]
# # Fase dois (depois da tese): documentos impressos e digitalizados
# Os passos 7 (marcações de estudo), 8 (teste em fotos reais) e 9 (página digital ou digitalizada)
# ficam como protótipo para a segunda fase. Veja o uso de cada um no começo do próprio script.
