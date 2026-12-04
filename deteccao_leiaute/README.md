# Detecção de fórmulas e tabelas em artigos científicos

Trabalho final de Visão Computacional (PPGInf/UFPR). O leitor de PDF da tese precisa saber se a pessoa clicou numa palavra do texto ou numa fórmula, numa tabela ou num título. Este trabalho compara três detectores para encontrar esses elementos na página e cria, a partir do código-fonte LaTeX, rótulos automáticos para as fórmulas que ficam no meio da linha, que as bases públicas quase não marcam.

## Perguntas

0. **A pergunta central:** o modelo separa o que é do documento (texto, figura, tabela, fórmula) do que é da pessoa (marca-texto, sublinhado, círculo, escrita à mão), também em páginas escaneadas?

1. Qual detector encontra melhor fórmulas, tabelas e texto em páginas de artigos: Faster R-CNN, YOLO ou RT-DETR (baseado em Transformer)?
2. Qual deles é rápido o bastante para rodar no computador ou no tablet, sem GPU?
3. Os modelos treinados na DocLayNet encontram as fórmulas **dentro da linha**? Quanto erram nelas, comparado às fórmulas separadas do texto?
4. Os rótulos gerados automaticamente a partir do LaTeX concordam com a conferência manual?

## Os dados

- **DocLayNet** ([Pfitzmann et al., 2022](https://github.com/DS4SD/DocLayNet)): cerca de 80 mil páginas anotadas à mão em 11 classes (Caption, Footnote, Formula, List-item, Page-footer, Page-header, Picture, Section-header, Table, Text, Title). Usamos só as páginas de artigos científicos (`doc_category = scientific_articles`).
- **Rótulos do LaTeX** (passo 5): o artigo é compilado duas vezes, uma normal e outra com as fórmulas coloridas (vermelho na linha, azul separadas). Como a cor não muda a posição de nada, os pixels coloridos mostram exatamente onde está cada fórmula. É a ideia da base DocBank.

## Como rodar

**No VS Code (o jeito principal):**

```bash
cd deteccao_leiaute
pip install -r requirements.txt
python -m pytest           # testa os passos 1, 5 e 6 sem GPU
```

Abra `scripts/rodar_tudo.py` e clique em **Run Cell** em cada bloco, em ordem, como nos scripts das fotos. Ele prepara os dados, mostra os gráficos, treina, compara e gera os rótulos do LaTeX. Os caminhos e os tamanhos (`PAGINAS_TREINO`, `EPOCAS`) ficam no topo. Para entender os dados com calma, use o `scripts/00_explorar_dados.py`, que também é dividido em células.

O treino usa sozinho a GPU que houver: placa NVIDIA ou Mac com chip M1, M2 ou M3. Só com CPU (como num Mac com Intel), ele fica muito lento. Nesse caso, treine no **Kaggle** com `kaggle_deteccao_leiaute.ipynb`: no Kaggle, **Create → New Notebook → File → Import Notebook** e escolha esse arquivo (ou cole o link dele no GitHub). Ele tem os mesmos passos, célula por célula, e no fim gera `para_o_mac.zip`, que você descompacta na pasta do projeto para continuar no VS Code. O `colab_deteccao_leiaute.ipynb` faz o mesmo no Colab.

| Script | O que faz | Tópicos da disciplina |
|---|---|---|
| `rodar_tudo.py` | Roda todos os passos em ordem, em células | |
| `00_explorar_dados.py` | Conta as caixas por classe, mostra o tamanho delas e desenha páginas de exemplo | Entender os dados |
| `01_preparar_doclaynet.py` | Separa os artigos científicos e converte para COCO e para YOLO | |
| `02_treinar_ultralytics.py` | Treina YOLO e RT-DETR a partir de pesos pré-treinados | YOLO, Transformers |
| `03_treinar_faster_rcnn.py` | Treina o Faster R-CNN com ResNet-50 e FPN | R-CNN, ResNet |
| `04_avaliar.py` | mAP por classe (pycocotools) e tempo por página, igual para os três | Avaliação de detectores |
| `05_rotulos_latex.py` | Gera as caixas das fórmulas a partir do código-fonte LaTeX | |
| `07_marcacoes_sinteticas.py` | Desenha marca-texto, sublinhados, círculos e notas à mão sobre as páginas e simula o escaneamento | Aumento de dados sintéticos |
| `08_testar_fotos.py` | Roda o modelo em fotos ou PDFs reais e salva as páginas com as caixas (sem GPU) | Teste qualitativo |
| `06_concordancia.py` | Concordância entre duas anotações (IoU ≥ 0,5): automática × manual, ou duas pessoas | |

## Coisas para experimentar

- Aumentar o número de páginas de treino (300 → 1000 → 3000) e ver como o mAP de Formula muda.
- Trocar o tamanho do modelo (`yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`) e comparar precisão e tempo.
- Medir o tempo com `--cpu` no `04_avaliar.py`.
- Treinar o YOLO também com os rótulos do LaTeX e ver se ele passa a achar as fórmulas na linha.
- Olhar os erros: quais fórmulas o modelo perde? As de um símbolo só, como $x$?

## Cuidados

- A Ultralytics (YOLO e RT-DETR) tem licença AGPL: sem problema para a disciplina e a tese, mas importa se virar produto.
- Não espelhe as páginas no aumento de dados: o texto ficaria ao contrário (já está desligado no script 2).
- Os artigos do arXiv têm licenças variadas: use as páginas só para avaliação e não publique as imagens.

## Artigo

A pasta `artigo/` tem o rascunho do artigo no modelo da SBC, para subir no Overleaf. O que está em vermelho, com `\preencher{}`, é para completar com os resultados.
