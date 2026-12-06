# Detecção de fórmulas e tabelas em artigos científicos

Trabalho final de Visão Computacional (PPGInf/UFPR). O leitor de PDF da tese precisa saber se a pessoa clicou numa palavra do texto ou numa fórmula, numa tabela ou num título. Este trabalho compara três detectores para encontrar esses elementos na página e cria, a partir do código-fonte LaTeX, rótulos automáticos para as fórmulas que ficam no meio da linha, que as bases públicas quase não marcam.

## Perguntas

**A ideia que une o trabalho:** começar com o que já existe (dados sintéticos ou de outro contexto) e melhorar com as correções das pessoas, perguntando pouco. O trabalho tem três partes: **entender a página** de um PDF digital (leiaute, fórmulas, tabelas, figuras) **ler os gráficos** (tipo, partes e valores, treinando com gráficos sintéticos), e **aprender com as correções** (quantas correções das pessoas o modelo precisa para funcionar num contexto novo). As marcações de estudo e as páginas digitalizadas (passos 7 a 9) ficaram para a fase dois, depois da tese.

0. **Também:** a página é digital ou escaneada?
0. **A pergunta central:** o modelo separa o que é do documento (texto, figura, tabela, fórmula) do que é da pessoa (marca-texto, sublinhado, círculo, escrita à mão), também em páginas escaneadas?

1. Qual detector encontra melhor fórmulas, tabelas e texto em páginas de artigos: Faster R-CNN, YOLO ou RT-DETR (baseado em Transformer)?
2. Qual deles é rápido o bastante para rodar no computador ou no tablet, sem GPU?
3. Os modelos treinados na DocLayNet encontram as fórmulas **dentro da linha**? Quanto erram nelas, comparado às fórmulas separadas do texto?
4. Os rótulos gerados automaticamente a partir do LaTeX concordam com a conferência manual?

## Os dados

- **DocLayNet** ([Pfitzmann et al., 2022](https://github.com/DS4SD/DocLayNet)): cerca de 80 mil páginas anotadas à mão em 11 classes (Caption, Footnote, Formula, List-item, Page-footer, Page-header, Picture, Section-header, Table, Text, Title). Usamos só as páginas de artigos científicos (`doc_category = scientific_articles`).
- **Rótulos do LaTeX** (passo 5): o artigo é compilado duas vezes, uma normal e outra com as fórmulas coloridas (vermelho na linha, azul separadas). Como a cor não muda a posição de nada, os pixels coloridos mostram exatamente onde está cada fórmula. É a ideia da base DocBank.

## Como rodar

**Onde roda cada coisa.** No seu computador, mesmo sem GPU, rodam bem: preparar e explorar os dados, gerar os gráficos, ler os gráficos com o gabarito, avaliar os modelos já treinados e medir o tempo na CPU. **Os treinos precisam de GPU**: num Mac com Intel, cada um levaria muitas horas. Por isso, treine no Kaggle e faça o resto no VS Code.

**No Kaggle (os treinos):** no Kaggle, **Create → New Notebook → File → Import Notebook**, escolha `kaggle_deteccao_leiaute.ipynb` e ligue **Internet** e **GPU T4 x2** em Session options. Rode a parte A (seções 1 a 6), a parte B (seção G) e a seção 10, que gera o `para_o_mac.zip`. Descompacte esse zip dentro da pasta `trabalho_final_visao_computacional`.

**No VS Code (o resto):**

```bash
cd deteccao_leiaute
pip install -r requirements.txt
python -m pytest           # testa os passos 1, 5, 6, 7, 10 e 11 sem GPU
```

Abra `scripts/rodar_tudo.py` e clique em **Run Cell** em cada bloco. As células marcadas com **[GPU]** são os treinos: pule-as se você trouxe os modelos do Kaggle. Para entender os dados com calma, use o `scripts/00_explorar_dados.py`, que também é dividido em células. No Mac com Intel, use Python 3.12 ou mais antigo.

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
| `09_digital_ou_escaneada.py` | Classifica a página inteira como digital ou escaneada (ResNet-18) | Classificação, ResNet |
| `10_graficos_sinteticos.py` | Gera gráficos de barras, linhas, dispersão e pizza com as caixas de cada parte e os valores verdadeiros | Dados sintéticos |
| `11_ler_grafico.py` | Descobre o tipo do gráfico e lê os valores das barras (OCR dos números do eixo e calibração) | Detecção, OCR, geometria |
| `12_aprender_com_correcoes.py` | Simula o leitor melhorando com as correções das pessoas: correções ao acaso contra aprendizado ativo | Adaptação de domínio, aprendizado ativo |
| `13_baixar_bases.py` | Baixa as bases reais do Hugging Face (ChartDete-PMC2022 e ACL-Fig); precisa de `HF_TOKEN` | Dados reais |
| `14_converter_pmc.py` | Converte as 18 classes da base real de gráficos para as classes do gerador | Preparação de dados |
| `15_real_vs_sintetico.py` | Partes dos gráficos: só sintético, só real e sintético + real, testados nos gráficos reais | Sim-to-real, transferência |
| `16_classificar_figuras.py` | Que tipo de figura é (19 tipos, ResNet-18), com e sem gráficos sintéticos | Classificação, transferência |
| `17_graficos_arxiv.py` | Gráficos reais de artigos de computação (arXiv), com caixas extraídas do PDF vetorial, para teste fora do domínio | Generalização, rotulagem automática |
| `18_converter_plotqa.py` | Amostra do PlotQA (outro gerador sintético) nas classes do gerador, para comparar geradores no passo 15 | Dados sintéticos, transferência |
| `19_segmentar_graficos.py` | Segmentação ponto a ponto dos gráficos (dados, texto, estrutura) com U-Net e SegNet, máscaras geradas pelo próprio gerador | Segmentação semântica |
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


## Rodada da noite

`kaggle_noite.ipynb` roda só o plano da apresentação, na ordem de prioridade, sem parar quando um passo falha. Primeiro com `MODO_TESTE = True` (20 a 30 minutos) e, se o resumo estiver todo ok, com `MODO_TESTE = False` em **Save & Run All (Commit)**.
