# %% [markdown]
# # Rodar o trabalho inteiro no VS Code
# Clique em **Run Cell** em cada bloco, em ordem. É o mesmo passo a passo do caderno do Colab.
#
# Sobre o computador:
# - Com placa NVIDIA ou Mac com chip M1/M2/M3, o treino usa a GPU sozinho.
# - Só com CPU (por exemplo, Mac com Intel), o treino fica muito lento: treine no Colab.
#   A célula "Levar para o Mac" do caderno guarda no Drive os modelos, os arquivos COCO e as
#   imagens de teste nas pastas que este arquivo espera. Aí pule as células 1 e 3 e rode as outras.
# - No Mac com Intel, use Python 3.12 ou mais antigo: o PyTorch não tem versões novas para ele.

# %%
import os, subprocess, sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
RAIZ = AQUI.parent                                  # pasta deteccao_leiaute
DOCLAYNET = RAIZ.parent / "dados" / "DocLayNet"     # onde você descompactou a DocLayNet
DADOS = RAIZ.parent / "saida" / "leiaute"           # o que os scripts geram (fora do git)
LATEX = RAIZ.parent / "saida" / "latex"

TIPOS = "todas"   # ou "scientific_articles", ou vários separados por vírgula
FRACAO_TREINO = 0.01   # parte do treino oficial: 0.01 = 1%, 0.05 = 5%
PAGINAS_VAL = 500     # o teste oficial é usado inteiro
EPOCAS = 15
YOLO_LIMPO = "yolo_5pct"     # nome do treino (no Kaggle: yolo_1pct, yolo_5pct...)


def rodar(script, *args):
    """Roda um dos scripts e mostra a saída aqui embaixo."""
    cmd = [sys.executable, str(AQUI / script), *map(str, args)]
    print(">", " ".join(cmd[1:]))
    subprocess.run(cmd, check=True, cwd=RAIZ)

print("DocLayNet em:", DOCLAYNET, "| existe?", DOCLAYNET.exists())

# %% [markdown]
# ## 1. Preparar o subconjunto de artigos científicos
# Baixe a DocLayNet (DocLayNet_core.zip, em https://github.com/DS4SD/DocLayNet) e descompacte
# em `dados/DocLayNet`, ao lado da pasta `deteccao_leiaute`.

# %%
rodar("01_preparar_doclaynet.py", "--doclaynet", DOCLAYNET, "--saida", DADOS, "--categoria", TIPOS,
      "--frac-train", FRACAO_TREINO, "--max-val", PAGINAS_VAL)

# %% [markdown]
# ## 2. Entender os dados
# Abre o `00_explorar_dados.py` com os caminhos certos. Os gráficos aparecem na janela interativa.

# %%
os.environ["ARQ_COCO"] = str(DADOS / "coco" / "train.json")
os.environ["PASTA_IMG"] = str(DOCLAYNET / "PNG")
exec(open(AQUI / "00_explorar_dados.py", encoding="utf-8").read())

# %% [markdown]
# ## 3. Treinar os três modelos

# %%
rodar("02_treinar_ultralytics.py", "--modelo", "yolov8s.pt", "--dados", DADOS / "yolo" / "data.yaml", "--epocas", EPOCAS,
      "--nome", YOLO_LIMPO)

# %%
rodar("02_treinar_ultralytics.py", "--modelo", "rtdetr-l.pt", "--dados", DADOS / "yolo" / "data.yaml",
      "--epocas", EPOCAS, "--lote", 4)

# %%
rodar("03_treinar_faster_rcnn.py", "--coco", DADOS / "coco", "--png", DOCLAYNET / "PNG", "--epocas", max(EPOCAS // 2, 1))

# %% [markdown]
# ## 4. Comparar os modelos
# Tire do comando os modelos que você ainda não treinou. Acrescente "--cpu" para medir o tempo sem GPU.

# %%
rodar("04_avaliar.py", "--gt", DADOS / "coco" / "test.json", "--png", DOCLAYNET / "PNG",
      "--classes-treino", DADOS / "coco" / "train.json",
      "--yolo", RAIZ / "runs" / YOLO_LIMPO / "weights" / "best.pt",
      "--rtdetr", RAIZ / "runs" / "rtdetr-l" / "weights" / "best.pt",
      "--frcnn", RAIZ / "runs" / "faster_rcnn" / "modelo.pth")

# %% [markdown]
# ## 5. Fórmulas na linha, a partir do LaTeX
# Precisa do LaTeX (pdflatex) e do poppler (pdftoppm) instalados.
# Coloque o código-fonte de cada artigo em `dados/latex/<id>/` (do arXiv: https://arxiv.org/e-print/<id>).

# %%
rodar("05_rotulos_latex.py", "--artigos", RAIZ.parent / "dados" / "latex", "--saida", LATEX, "--amostra", 10)
os.environ["ARQ_COCO"] = str(LATEX / "rotulos.json")
os.environ["PASTA_IMG"] = str(LATEX / "paginas")
exec(open(AQUI / "00_explorar_dados.py", encoding="utf-8").read())

# %%
for alvo in ["formula_inline", "formula_display"]:
    rodar("04_avaliar.py", "--gt", LATEX / "rotulos.json", "--png", LATEX / "paginas",
          "--classes-treino", DADOS / "coco" / "train.json",
          "--yolo", RAIZ / "runs" / YOLO_LIMPO / "weights" / "best.pt", "--mapa", f"Formula:{alvo}")

# %% [markdown]
# ## 6. Testar em fotos reais (não precisa de GPU)
# Imprima algumas páginas, marque com marca-texto, sublinhe e escreva notas à mão, fotografe com o
# celular e ponha as fotos em `dados/fotos_marcadas/`. Também aceita um PDF exportado de app de notas.
# As imagens com as caixas previstas ficam em `saida/teste_fotos/`.

# %%
rodar("08_testar_fotos.py", "--modelo", RAIZ / "runs" / "yolo_marcado" / "weights" / "best.pt",
      "--fotos", RAIZ.parent / "dados" / "fotos_marcadas", "--saida", RAIZ.parent / "saida" / "teste_fotos")
