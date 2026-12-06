"""
Passo 9: classifica a página inteira como digital ou escaneada, com uma ResNet-18.

Os dados são gerados a partir das páginas do passo 1, sem anotar nada:
  - cada página recebe, com 50% de chance, marcações de estudo (as mesmas do passo 7);
  - depois, com 50% de chance, passa pela simulação de escaneamento do passo 7.
Assim as marcações aparecem nas duas classes, e o modelo precisa olhar o escaneamento em si
(papel, sombra, borrão, ruído, rotação), e não a presença de marcações.

Uso:
  python 09_digital_ou_escaneada.py --coco /kaggle/working/dados_5pct/coco --png /tmp/DocLayNet/PNG \\
      --saida runs/digital_ou_escaneada --epocas 5
Saída: modelo.pth, resultados_digital_ou_escaneada.json (acurácia e matriz de confusão no teste)
e exemplos.png.
Depois, o 08_testar_fotos.py aceita --classificador para dizer o tipo de cada foto real.
"""
import argparse, importlib, json, random, sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from torchvision.models import resnet18, ResNet18_Weights

sys.path.insert(0, str(Path(__file__).resolve().parent))
marcas = importlib.import_module("07_marcacoes_sinteticas")

CLASSES = ["digital", "escaneada"]
LADO = 512


def gerar(coco, pasta_png, rng, fontes):
    """Devolve uma lista de (imagem BGR, rótulo) a partir das páginas de um arquivo COCO."""
    cat_nome = {c["id"]: c["name"] for c in coco["categories"]}
    id_texto = {k for k, v in cat_nome.items() if v in ("Text", "List-item")}
    por_img = {}
    for a in coco["annotations"]:
        por_img.setdefault(a["image_id"], []).append(a)
    saida = []
    for im in coco["images"]:
        img = cv2.imread(str(Path(pasta_png) / im["file_name"]))
        if rng.random() < 0.5:
            cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            linhas = [l for a in por_img.get(im["id"], []) if a["category_id"] in id_texto
                      for l in marcas.linhas_de_texto(cinza, a["bbox"])]
            rng.shuffle(linhas)
            for linha in linhas[:rng.randint(1, 6)]:
                rng.choice([marcas.marca_texto, marcas.sublinhado, marcas.circulo])(img, linha, rng)
            for _ in range(rng.randint(0, 2)):
                marcas.escrita_mao(img, rng, fontes)
        rotulo = int(rng.random() < 0.5)
        if rotulo == 1:
            img, _ = marcas.digitalizar(img, [], rng)
        saida.append((cv2.resize(img, (LADO, LADO), interpolation=cv2.INTER_AREA), rotulo))
    return saida


def para_tensor(img):
    t = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255
    media = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    desvio = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return (t - media) / desvio


def criar_modelo(pre_treinado=True):
    try:
        modelo = resnet18(weights=ResNet18_Weights.DEFAULT if pre_treinado else None)
    except Exception as erro:   # sem internet para baixar os pesos do ImageNet
        print("Pesos pré-treinados indisponíveis, começando do zero:", erro)
        modelo = resnet18(weights=None)
    modelo.fc = torch.nn.Linear(modelo.fc.in_features, len(CLASSES))
    return modelo


def classificar(modelo, img, disp="cpu"):
    """Para usar em outros scripts: devolve (classe, probabilidade) de uma imagem BGR."""
    x = para_tensor(cv2.resize(img, (LADO, LADO), interpolation=cv2.INTER_AREA))[None].to(disp)
    with torch.no_grad():
        p = torch.softmax(modelo(x), dim=1)[0]
    k = int(p.argmax())
    return CLASSES[k], float(p[k])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True, help="pasta coco/ do passo 1")
    ap.add_argument("--png", required=True)
    ap.add_argument("--saida", default="runs/digital_ou_escaneada")
    ap.add_argument("--epocas", type=int, default=5)
    ap.add_argument("--lote", type=int, default=16)
    ap.add_argument("--max-teste", type=int, default=1000, help="páginas de teste (0 = todas)")
    ap.add_argument("--fontes", default=str(Path(__file__).resolve().parents[1] / "fontes_mao"))
    ap.add_argument("--semente", type=int, default=11)
    a = ap.parse_args()
    rng = random.Random(a.semente); torch.manual_seed(a.semente)
    fontes = marcas.obter_fontes(Path(a.fontes))
    disp = torch.device("cuda" if torch.cuda.is_available()
                        else "mps" if torch.backends.mps.is_available() else "cpu")

    dados = {}
    for split in ["train", "val", "test"]:
        coco = json.loads((Path(a.coco) / f"{split}.json").read_text())
        if split == "test" and a.max_teste:
            coco["images"] = random.Random(0).sample(coco["images"], min(a.max_teste, len(coco["images"])))
        dados[split] = gerar(coco, a.png, rng, fontes)
        print(f"{split}: {len(dados[split])} páginas, {sum(r for _, r in dados[split])} escaneadas")

    modelo = criar_modelo().to(disp)
    otim = torch.optim.AdamW(modelo.parameters(), lr=3e-4, weight_decay=1e-4)
    perda_fn = torch.nn.CrossEntropyLoss()

    def avaliar(lista):
        modelo.eval(); certos, matriz = 0, np.zeros((2, 2), int)
        with torch.no_grad():
            for i in range(0, len(lista), a.lote):
                lote = lista[i:i + a.lote]
                x = torch.stack([para_tensor(im) for im, _ in lote]).to(disp)
                pred = modelo(x).argmax(1).cpu().numpy()
                for (_, r), p in zip(lote, pred):
                    matriz[r, p] += 1
        return float(np.trace(matriz) / matriz.sum()), matriz

    for epoca in range(a.epocas):
        modelo.train(); rng.shuffle(dados["train"]); total = 0.0
        for i in range(0, len(dados["train"]), a.lote):
            lote = dados["train"][i:i + a.lote]
            x = torch.stack([para_tensor(im) for im, _ in lote]).to(disp)
            y = torch.tensor([r for _, r in lote]).to(disp)
            perda = perda_fn(modelo(x), y)
            otim.zero_grad(); perda.backward(); otim.step()
            total += perda.item() * len(lote)
        acc, _ = avaliar(dados["val"])
        print(f"época {epoca + 1}/{a.epocas}: perda {total / len(dados['train']):.4f}, acurácia na validação {acc:.3f}")

    acc, matriz = avaliar(dados["test"])
    print(f"\nTeste: acurácia {acc:.3f}")
    print("matriz de confusão (linhas = real, colunas = previsto):", CLASSES)
    print(matriz)
    saida = Path(a.saida); saida.mkdir(parents=True, exist_ok=True)
    torch.save(modelo.state_dict(), saida / "modelo.pth")
    Path("resultados_digital_ou_escaneada.json").write_text(json.dumps(
        {"acuracia": acc, "matriz_confusao": matriz.tolist(), "classes": CLASSES,
         "paginas_teste": len(dados["test"])}, indent=2))
    ex = [cv2.resize(im, (256, 256)) for im, _ in dados["test"][:8]]
    for im, (_, r) in zip(ex, dados["test"][:8]):
        cv2.putText(im, CLASSES[r], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 200), 2)
    cv2.imwrite(str(saida / "exemplos.png"), np.vstack([np.hstack(ex[:4]), np.hstack(ex[4:8])]))
    print("Modelo em", saida / "modelo.pth")


if __name__ == "__main__":
    main()
