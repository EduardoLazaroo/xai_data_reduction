# XAI Data Reduction

![XAI Data Reduction](docs/thumbnail.webp)

Seleção de atributos guiada por explicabilidade (TreeSHAP + `shap-select` Out-of-Fold + LIME), comparada a métodos filter, wrapper e embedded em um benchmark sintético com *ground truth* conhecido.

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForest-F7931E?logo=scikitlearn&logoColor=white)
![SHAP](https://img.shields.io/badge/XAI-SHAP%20%7C%20LIME-8A2BE2)
![Licença](https://img.shields.io/badge/licen%C3%A7a-MIT-green)

> Contexto: projeto de pesquisa desenvolvido no mestrado (Visão Computacional) da UNESP, entre agosto e novembro de 2026. Os entregáveis foram a implementação, um artigo no formato IEEE e uma apresentação.

## Sobre

Modelos com muitas variáveis tendem a ficar mais caros, mais difíceis de explicar e, a partir de certo ponto, menos precisos (fenômeno de Hughes). O projeto investiga se a importância atribuída pelo próprio mecanismo de explicabilidade (valores de Shapley via TreeSHAP) pode guiar a redução de dimensionalidade sem perder desempenho.

Para medir isso com rigor, os dados são gerados com `make_classification` (2.000 amostras, 40 atributos: 10 informativos, 10 redundantes por combinação linear e 20 ruídos). Como se sabe exatamente quais colunas são informativas, é possível verificar se cada método recupera o subespaço correto, e não apenas se o F1 sobe. Os nomes clínicos das colunas são ilustrativos: os resultados não validam uso médico nem inferência causal.

A proposta combina um pré-filtro não supervisionado (variância, correlação de Pearson e VIF ≤ 10) com o `shap-select`: os valores SHAP são calculados *out-of-fold* e usados como regressores de uma regressão logística, aprovando apenas atributos com coeficiente positivo e p-valor < 0,05, sem corte Top-K manual. O subespaço resultante é otimizado com Optuna e auditado localmente com LIME nas instâncias mais próximas da fronteira de decisão (P ≈ 50%).

### Questão de pesquisa e hipóteses

- **H1 (desempenho):** eliminar ao menos 50% dos atributos mantendo o F1 do baseline (queda máxima de 0,05) no holdout e na validação cruzada de 5 folds.
- **H2 (pureza e custo):** recuperar mais atributos informativos e rejeitar 100% do ruído frente aos métodos comparados, avaliando o custo de tempo contra o RFE.
- **H3 (auditoria local):** eliminar atributos redundantes/ruído das regras LIME na fronteira de decisão sem degradar o R² local.

## Funcionalidades

- Pipeline fim a fim em um único script (`pipeline_completo.py`), com semente fixa.
- Baseline Random Forest com os 40 atributos (holdout 75/25 + CV estratificada de 5 folds).
- Explicabilidade global com TreeSHAP (bar plot e beeswarm).
- Pré-filtro híbrido (variância + Pearson + VIF) e `shap-select` Out-of-Fold.
- Comparação com Mutual Information, ANOVA F, RFE, Lasso L1, Tree MDI e TreeSHAP puro.
- Estudo de ablação progressiva (40 → 2 atributos) por família de método.
- Otimização bayesiana de hiperparâmetros com Optuna (TPE, 20 trials).
- Auditoria LIME da observação mais incerta e de uma coorte de 20 instâncias de fronteira.
- Geração automática do artigo IEEE, do relatório técnico e da apresentação (scripts `gerar_*.py`).
- Material didático: 17 cadernos teóricos (`camadas_estudo/`) e 6 aulas para Google Colab (`aulas_colab/`).

## Demonstração

![Dashboard comparativo do pipeline](assets/dashboard_final_comparativo.png)

| Seleção `shap-select` OOF | Ablação progressiva |
|---|---|
| ![shap-select](assets/modulo5_shap_select_analysis.png) | ![Ablação](assets/modulo4_ablation_curves.png) |

| SHAP global | Auditoria LIME na fronteira |
|---|---|
| ![SHAP](assets/modulo2_shap_summary.png) | ![LIME](assets/modulo3_lime_local.png) |

Páginas do artigo IEEE: [página 1](docs/ieee_page_1.png) · [página 2](docs/ieee_page_2.png).

## Tecnologias

| Camada | Tecnologia |
|---|---|
| Linguagem | Python 3 |
| Modelagem | scikit-learn (Random Forest, RFE, Lasso, Mutual Information, ANOVA) |
| Explicabilidade | SHAP (TreeSHAP), LIME |
| Estatística | statsmodels (regressão logística, VIF) |
| Otimização | Optuna (TPE) |
| Visualização | Matplotlib, Seaborn |
| Documentos | python-docx, docx2pdf, PyMuPDF, pypdf |

## Estrutura do projeto

```
xai_data_reduction/
├── pipeline_completo.py          # pipeline científico completo
├── gerar_artigo_ieee.py          # gera o artigo IEEE (.docx/.pdf)
├── gerar_relatorio_tecnico.py    # gera o relatório técnico
├── gerar_apresentacao_pdf.py     # gera a apresentação em PDF
├── gerar_apresentacao_pptx.py    # gera a apresentação em PowerPoint
├── gerar_artigo_word.py          # versão estendida do artigo em Word
├── gerar_notebook_colab.py       # monta o notebook unificado do Colab
├── assets/                       # gráficos (300 DPI) e tabela comparativa (CSV)
├── evidencias/                   # cópia das figuras + log da execução de referência
├── artigo_cientifico_ieee.pdf    # artigo final (IEEE, duas colunas)
├── apresentacao_projeto_xai.pdf  # apresentação final
├── relatorio_tecnico_projeto.pdf # relatório técnico complementar
├── docs/                         # proposta, cópias dos PDFs e roteiro de estudo
├── camadas_estudo/               # 17 cadernos teóricos (ML, SHAP, LIME, RFE, Optuna...)
├── aulas_colab/                  # 6 aulas em notebook para Google Colab
└── notebooks_colab/              # masterclass unificada para Colab
```

## Como executar

### Pré-requisitos

- Python 3.12 ou superior (testado com 3.12 no macOS e 3.13 no Windows)
- Para gerar PDFs a partir dos `.docx`, o `docx2pdf` precisa do Microsoft Word instalado.

### Instalação

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Rodando

```bash
python pipeline_completo.py      # ~3 min; regrava assets/ (figuras e CSV)
python gerar_artigo_ieee.py      # artigo IEEE a partir dos resultados
python gerar_apresentacao_pdf.py # apresentação
```

O pipeline não precisa de dados externos: a base é sintética e gerada com `random_state=42`.

## Resultados

Execução com $N = 2.000$ observações sintéticas e $D = 40$ atributos (10 informativos, 10 redundantes por combinação linear e 20 ruídos puros):

| Método / Abordagem | Família | Inform. | Redund. | Ruído | Rej. Ruído | F1 Holdout | F1 CV (5-Fold) | Acurácia | ROC-AUC | Seleção (s) | Treino (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| **XAI Proposto (shap-select OOF + Optuna)** | **XAI** | **10/10** | **0/10** | **0/20** | **100,0%** | **0,8872** | **0,8864 ± 0,012** | **0,9100** | **0,9734** | 79,30 | 762,2 |
| **XAI Proposto (shap-select OOF Puro)** | **XAI** | **10/10** | **0/10** | **0/20** | **100,0%** | **0,8861** | **0,8873 ± 0,012** | **0,9080** | **0,9686** | 11,04 | 396,0 |
| Wrapper (RFE) | Wrapper | 7/10 | 3/10 | 0/20 | 100,0% | 0,8759 | 0,8533 ± 0,020 | 0,8980 | 0,9580 | 4,55 | 414,3 |
| Embedded (Lasso L1) | Embedded | 6/10 | 3/10 | 1/20 | 95,0% | 0,8689 | 0,8621 ± 0,014 | 0,8920 | 0,9626 | 0,05 | 427,8 |
| Embedded (Tree MDI) | Embedded | 7/10 | 3/10 | 0/20 | 100,0% | 0,8558 | 0,8409 ± 0,025 | 0,8800 | 0,9493 | 0,01 | 355,7 |
| Filter (ANOVA F) | Filter | 7/10 | 3/10 | 0/20 | 100,0% | 0,8550 | 0,8186 ± 0,021 | 0,8840 | 0,9510 | 0,005 | 361,2 |
| XAI (TreeSHAP s/ VIF) | XAI | 7/10 | 3/10 | 0/20 | 100,0% | 0,8465 | 0,8288 ± 0,023 | 0,8760 | 0,9489 | 13,56 | 351,0 |
| Filter (Mutual Info) | Filter | 5/10 | 4/10 | 1/20 | 95,0% | 0,8365 | 0,8229 ± 0,021 | 0,8640 | 0,9378 | 0,41 | 358,5 |
| **Baseline Completo (40 Atributos)** | **Referência** | **10/10** | **10/10** | **20/20** | **0,0%** | **0,8856** | **0,8649 ± 0,016** | **0,9060** | **0,9655** | 0,00 | 558,5 |

### Conclusões registradas no estudo
1. **H1 Confirmada com Superação do Baseline (Mitigação do Fenômeno de Hughes):** A remoção de 75% das variáveis (40 → 10) elevou o F1-Score de `0,8856` para `0,8861` (mesmo estimador padrão, *ceteris paribus*) e `0,8872` (com Optuna) no Holdout, além de saltar de `0,8649` para `0,8873` na validação cruzada de 5 folds.
2. **H2 Confirmada em Recuperação Exata do Subespaço (10/10) e Trade-off de Custo:** O pré-filtro de colinearidade multivariada ($\text{VIF} \le 10$) combinado ao `shap-select` *Out-of-Fold* ($p < 0{,}05$) foi o único método a recuperar **10/10 atributos informativos**, **0/10 redundantes** e **0/20 ruídos** sem corte Top-K manual. Em contrapartida, o tempo de seleção offline (`11,04 s` puro; `79,30 s` com Optuna) é maior que o RFE (`4,55 s`).
3. **H3 Confirmada na Observação Crítica e na Coorte de Fronteira ($N = 20$):** Na observação mais incerta (#295, $P = 50{,}0\%$), o $R^2$ local do LIME subiu de `0,3066` para `0,3851`. Na coorte das 20 instâncias de fronteira, o $R^2$ médio passou de `0,2478` para `0,2555` e a presença de variáveis redundantes/ruído entre as 10 principais regras locais caiu de `3,80/10` para **`0,00/10`**.

---

### Reprodutibilidade

O log da execução de referência (Windows 11, Python 3.13) está em [`evidencias/log_execucao_real.txt`](evidencias/log_execucao_real.txt). Em uma nova execução em dezembro de 2026 (macOS, Python 3.12, versões atuais das bibliotecas; saída em [`evidencias/log_execucao_macos_2026-12.txt`](evidencias/log_execucao_macos_2026-12.txt)), a seleção foi idêntica (10/10 informativos, 0/10 redundantes, 0/20 ruídos) e o F1 no holdout ficou em 0,8856 (baseline), 0,8861 (XAI puro) e 0,8883 (XAI + Optuna). Os números de LIME e de tempo variam ligeiramente entre ambientes, já que o LIME amostra vizinhanças aleatórias e os tempos dependem da máquina; nessa execução o R² médio da coorte ficou estável (0,2506 → 0,2452) em vez de subir, enquanto a presença de ruído nas regras locais caiu para 0,00/10, como na execução de referência.

## Documentos

- [Artigo científico (IEEE)](artigo_cientifico_ieee.pdf)
- [Apresentação do projeto](apresentacao_projeto_xai.pdf)
- [Relatório técnico](relatorio_tecnico_projeto.pdf)
- [Roteiro de estudo](docs/roteiro_de_estudo.txt)

## Autor

**Eduardo Lázaro Roesler de Oliveira**: [GitHub](https://github.com/EduardoLazaroo) · [LinkedIn](https://www.linkedin.com/in/eduardo-lazaroo/)

## Licença

Distribuído sob a licença MIT. Veja [LICENSE](LICENSE).
