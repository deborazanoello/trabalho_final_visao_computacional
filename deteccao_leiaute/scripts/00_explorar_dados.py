# %% [markdown]
# # Explorar os dados
# Rode célula por célula (no VS Code: "Run Cell"; no Colab: copie as células).
# Serve tanto para a DocLayNet (depois do passo 1) quanto para os rótulos do LaTeX (passo 5).
# Mude os caminhos abaixo.

# %%
import json, os, random
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

ARQ_COCO = Path(os.environ.get("ARQ_COCO", "../dados/coco/train.json"))   # ou ../saida_latex/rotulos.json
PASTA_IMG = Path(os.environ.get("PASTA_IMG", "../dados/DocLayNet/PNG"))   # ou ../saida_latex/paginas

coco = json.loads(ARQ_COCO.read_text())
cat_nome = {c["id"]: c["name"] for c in coco["categories"]}
print(len(coco["images"]), "páginas,", len(coco["annotations"]), "caixas")
print("Classes:", list(cat_nome.values()))

# %% [markdown]
# ## Quantas caixas de cada classe?
# Classes raras (poucas caixas) costumam ter AP mais baixo. Veja onde estão Formula e Table.

# %%
cont = Counter(cat_nome[a["category_id"]] for a in coco["annotations"])
nomes, valores = zip(*cont.most_common())
plt.figure(figsize=(8, 4)); plt.barh(nomes, valores); plt.gca().invert_yaxis()
plt.xlabel("número de caixas"); plt.title("Caixas por classe"); plt.tight_layout(); plt.show()
for n, v in cont.most_common():
    print(f"{n:18s} {v:7d}  ({100 * v / len(coco['annotations']):.1f}%)")

# %% [markdown]
# ## Quantas caixas por página?
# Páginas com muitas caixas são mais difíceis e pedem um limite alto de detecções (max_det).

# %%
por_pag = Counter(a["image_id"] for a in coco["annotations"])
n = [por_pag.get(im["id"], 0) for im in coco["images"]]
plt.hist(n, bins=40); plt.xlabel("caixas na página"); plt.ylabel("páginas"); plt.show()
print("média", np.mean(n), "máximo", max(n))

# %% [markdown]
# ## Tamanho das caixas de cada classe
# Fórmulas dentro da linha são pequenas: é por isso que são difíceis de detectar.

# %%
def tamanhos(nome):
    cid = [k for k, v in cat_nome.items() if v == nome]
    return [(a["bbox"][2], a["bbox"][3]) for a in coco["annotations"] if a["category_id"] in cid]

plt.figure(figsize=(6, 5))
for nome in ["Formula", "Table", "Text", "formula_inline", "formula_display"]:
    t = tamanhos(nome)
    if t:
        w, h = zip(*t)
        plt.scatter(w, h, s=4, alpha=0.4, label=f"{nome} ({len(t)})")
plt.xscale("log"); plt.yscale("log"); plt.xlabel("largura (px)"); plt.ylabel("altura (px)")
plt.legend(); plt.title("Tamanho das caixas"); plt.show()

# %% [markdown]
# ## Ver páginas com as caixas desenhadas
# Rode várias vezes para ver páginas diferentes. Mude CLASSES para destacar só algumas.

# %%
CLASSES = None            # por exemplo {"Formula", "Table"}; None mostra todas
cores = plt.cm.tab20(np.linspace(0, 1, len(cat_nome)))
cor = {cid: tuple(int(255 * c) for c in cores[i][:3]) for i, cid in enumerate(sorted(cat_nome))}

def mostrar(im):
    img = cv2.cvtColor(cv2.imread(str(PASTA_IMG / im["file_name"])), cv2.COLOR_BGR2RGB)
    for a in coco["annotations"]:
        if a["image_id"] != im["id"]:
            continue
        nome = cat_nome[a["category_id"]]
        if CLASSES and nome not in CLASSES:
            continue
        x, y, w, h = map(int, a["bbox"])
        cv2.rectangle(img, (x, y), (x + w, y + h), cor[a["category_id"]], 2)
        cv2.putText(img, nome, (x, max(y - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, cor[a["category_id"]], 1)
    plt.figure(figsize=(8, 8)); plt.imshow(img); plt.axis("off"); plt.title(im["file_name"]); plt.show()

for im in random.sample(coco["images"], 2):
    mostrar(im)

# %% [markdown]
# ## Páginas com mais fórmulas
# Bom para escolher exemplos para a apresentação.

# %%
cid_formula = {k for k, v in cat_nome.items() if "ormula" in v}
n_form = Counter(a["image_id"] for a in coco["annotations"] if a["category_id"] in cid_formula)
ids = {im["id"]: im for im in coco["images"]}
for img_id, q in n_form.most_common(3):
    print(ids[img_id]["file_name"], q, "fórmulas")
    mostrar(ids[img_id])
