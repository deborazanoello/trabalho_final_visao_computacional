"""
Passo 6: mede a concordância entre duas anotações das mesmas páginas, no formato COCO.
Serve para: (a) comparar os rótulos automáticos do LaTeX com a conferência manual;
(b) comparar duas pessoas que anotaram a mesma amostra.

Duas caixas concordam se forem da mesma classe e tiverem IoU >= limiar (padrão 0,5).
Relata, por classe, precisão, cobertura e F1 de B em relação a A.

Uso:
  python 06_concordancia.py --a rotulos_automaticos.json --b conferencia_manual.json
As imagens são casadas pelo nome do arquivo (file_name).
"""
import argparse, json
from pathlib import Path


def iou(p, q):
    ax, ay, aw, ah = p; bx, by, bw, bh = q
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx)); iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    uniao = aw * ah + bw * bh - inter
    return inter / uniao if uniao else 0.0


def carregar(arq):
    c = json.loads(Path(arq).read_text())
    nome_img = {im["id"]: im["file_name"] for im in c["images"]}
    nome_cat = {k["id"]: k["name"] for k in c["categories"]}
    d = {}
    for a in c["annotations"]:
        d.setdefault((nome_img[a["image_id"]], nome_cat[a["category_id"]]), []).append(a["bbox"])
    return d, set(nome_img.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--limiar", type=float, default=0.5)
    x = ap.parse_args()
    A, imgs_a = carregar(x.a); B, imgs_b = carregar(x.b)
    comuns = imgs_a & imgs_b
    classes = sorted({c for (_, c) in list(A) + list(B)})
    print(f"{len(comuns)} páginas em comum\n")
    print("classe".ljust(20) + "precisão".rjust(10) + "cobertura".rjust(11) + "F1".rjust(8))
    for c in classes:
        vp = n_a = n_b = 0
        for img in comuns:
            ca, cb = A.get((img, c), []), B.get((img, c), [])
            n_a += len(ca); n_b += len(cb)
            usados = set()
            for q in cb:
                melhor, j = 0, None
                for i, p in enumerate(ca):
                    if i not in usados and iou(p, q) > melhor:
                        melhor, j = iou(p, q), i
                if melhor >= x.limiar:
                    usados.add(j); vp += 1
        prec = vp / n_b if n_b else 0; cob = vp / n_a if n_a else 0
        f1 = 2 * prec * cob / (prec + cob) if prec + cob else 0
        print(c.ljust(20) + f"{prec:10.3f}{cob:11.3f}{f1:8.3f}")


if __name__ == "__main__":
    main()
