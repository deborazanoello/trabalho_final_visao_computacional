"""
Passo 13: baixa as bases reais do Hugging Face.

  pmc     ChartDete-PMC2022: gráficos reais de artigos (PubMed Central) com as partes anotadas (COCO)
  aclfig  ACL-Fig: figuras de artigos de 19 tipos (gráficos, diagramas, fotos, tabelas, mapas...)

Por que pelo navegador não dá: a página do Hugging Face mostra os arquivos, mas a ACL-Fig é
"gated" (é preciso aceitar as condições logada) e as bases vêm em vários arquivos. Pelo código
é mais simples:

  1. Crie uma conta em huggingface.co (grátis) e entre nela.
  2. Abra a página de cada base e clique em aceitar as condições, se aparecer o botão
     (https://huggingface.co/datasets/citeseerx/ACL-fig e
      https://huggingface.co/datasets/Pengyu965/ChartDete-PMC2022).
  3. Crie um token de leitura em huggingface.co/settings/tokens (tipo "Read").
  4. No Kaggle: Add-ons > Secrets > adicione HF_TOKEN com o token. No Mac: export HF_TOKEN=hf_...
  5. Rode:  python 13_baixar_bases.py --base pmc aclfig --saida bases_reais

No fim, o script mostra as pastas e os JSON encontrados. Se o conversor (passo 14) reclamar,
é essa listagem que você me manda.
Licenças: as duas são não comerciais (CC BY-NC-SA e CC BY-NC). Servem para a disciplina, a tese
e os artigos; para o produto, só para avaliar.
"""
import argparse, json, os, zipfile, tarfile
from pathlib import Path

REPOS = {"pmc": "Pengyu965/ChartDete-PMC2022", "aclfig": "citeseerx/ACL-fig"}


def pegar_token():
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    try:  # no Kaggle, o token fica nos Secrets
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return None


def extrair_compactados(pasta):
    """Abre os .zip e .tar que vierem dentro da base, ao lado do arquivo original."""
    for arq in list(pasta.rglob("*")):
        destino = arq.with_suffix("")
        if destino.exists():
            continue
        if arq.suffix == ".zip":
            print("  extraindo", arq.name)
            with zipfile.ZipFile(arq) as z:
                z.extractall(destino)
        elif arq.name.endswith((".tar", ".tar.gz", ".tgz")):
            print("  extraindo", arq.name)
            with tarfile.open(arq) as t:
                try:
                    t.extractall(destino, filter="data")
                except TypeError:          # Python antigo, sem o parâmetro filter
                    t.extractall(destino)


def resumir(pasta):
    """Mostra a estrutura: pastas com quantas imagens, e os JSON COCO com as classes."""
    exts = {".png", ".jpg", ".jpeg"}
    contagem = {}
    for arq in pasta.rglob("*"):
        if arq.suffix.lower() in exts:
            contagem[arq.parent] = contagem.get(arq.parent, 0) + 1
    print(f"\nPastas com imagens em {pasta}:")
    for p, n in sorted(contagem.items()):
        print(f"  {p.relative_to(pasta)}: {n} imagens")
    for js in sorted(pasta.rglob("*.json")):
        try:
            d = json.loads(js.read_text())
        except Exception:
            continue
        if isinstance(d, dict) and "categories" in d:
            nomes = [c["name"] for c in d["categories"]]
            print(f"  COCO {js.relative_to(pasta)}: {len(d.get('images', []))} imagens, "
                  f"{len(d.get('annotations', []))} caixas, classes {nomes}")
    for csv in sorted(pasta.rglob("*.csv")):
        print(f"  CSV {csv.relative_to(pasta)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", nargs="+", choices=list(REPOS), default=list(REPOS))
    ap.add_argument("--saida", default="bases_reais")
    a = ap.parse_args()
    from huggingface_hub import snapshot_download
    token = pegar_token()
    falhas = []
    if token is None:
        print("Aviso: sem HF_TOKEN. A ACL-Fig não vai baixar (veja as instruções no topo do arquivo).")
    for base in a.base:
        pasta = Path(a.saida) / base
        print(f"Baixando {REPOS[base]} para {pasta} ...")
        try:
            snapshot_download(repo_id=REPOS[base], repo_type="dataset", local_dir=pasta, token=token)
        except Exception as e:
            print(f"  Não consegui baixar {base}: {e}")
            print("  Confira se aceitou as condições na página da base e se o token está certo.")
            falhas.append(base)
            continue
        extrair_compactados(pasta)
        resumir(pasta)
    if falhas:
        raise SystemExit(f"Não consegui baixar: {', '.join(falhas)}")


if __name__ == "__main__":
    main()
