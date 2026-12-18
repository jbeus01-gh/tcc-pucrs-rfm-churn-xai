# Segmentação Comportamental RFM e Predição de Churn no Varejo Eletrônico com Aprendizado de Máquina Explicável

Repositório oficial do Trabalho de Conclusão de Curso (Artigo Científico) desenvolvido para a **Pós-Graduação em Ciência de Dados e Inteligência Artificial da PUCRS**.

## Visão Geral do Projeto
A retenção de clientes é um dos principais desafios estratégicos do comércio eletrônico moderno. Este projeto propõe e avalia um pipeline híbrido de Ciência de Dados que combina:
1. **Segmentação Não Supervisionada (RFM + K-Means):** Identificação de perfis comportamentais de consumidores a partir de Recência, Frequência e Valor Monetário.
2. **Predição Supervisionada de Churn:** Comparação entre um modelo de referência (*Regressão Logística*) e algoritmos baseados em árvores (*Random Forest*, *XGBoost* e *LightGBM*) em cenário de classes desbalanceadas (taxa base de churn de **8,94%**).
3. **Inteligência Artificial Explicável (XAI):** Aplicação de valores **SHAP** (*SHapley Additive exPlanations*) para interpretar os fatores globais e individuais que impulsionam ou reduzem o risco de abandono.

---

## Base de Dados
* **Origem:** *E-Commerce Customer Behavior & Sales (2020–2026)* — Kaggle (`customers.csv`).
* **Volumetria:** 8.000 clientes únicos e 20 atributos originais (demográficos, transacionais, engajamento e fidelidade), enriquecidos com 4 variáveis engenheiradas (`taxa_devolucao`, `taxa_engajamento_review`, `tempo_cadastro_dias` e `frequencia_mensal`).
* **Variável Alvo (`churned`):** Binária (`0` = Ativo [91,06%]; `1` = Churn [8,94%]).

---

## Principais Resultados

### 1. Segmentação RFM (K-Means, k = 4)

| Cluster | Perfil Comportamental | % da Base | Recência Média (dias) | Frequência Média | Gasto Médio (USD) | Taxa de Churn |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **3** | Clientes Ativos e Recentes | 19,95% | 7,11 | 16,44 | $ 1.294,03 | **4,57%** |
| **1** | Campeões de Alto Valor | 29,42% | 65,73 | 31,64 | $ 3.518,66 | **6,37%** |
| **0** | Regulares em Atenção | 31,00% | 89,10 | 10,97 | $ 754,72 | **8,43%** |
| **2** | Ocasionais de Alto Risco | 19,62% | 57,10 | 2,82 | $ 158,75 | **18,03%** |

### 2. Comparação dos Modelos Preditivos (Validação Cruzada Estratificada 5-Fold)

| Modelo | PR-AUC (Média ± DP) | ROC-AUC (Média ± DP) | F1-Score | Precisão | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Regressão Logística (*Baseline*) | 0,2200 ± 0,0063 | 0,6978 ± 0,0162 | 0,2654 | 0,1705 | 0,5986 |
| Random Forest | 0,2244 ± 0,0245 | 0,7207 ± 0,0219 | **0,3812** | **0,3166** | 0,4797 |
| XGBoost | 0,2679 ± 0,0143 | 0,7126 ± 0,0213 | 0,3594 | 0,2855 | 0,4853 |
| **LightGBM (Vencedor)** | **0,2805 ± 0,0155** | **0,7242 ± 0,0194** | 0,3690 | 0,2900 | 0,5077 |

*No conjunto de teste isolado (20%), o **LightGBM** atingiu **PR-AUC de 0,302** (mais de 3x acima do baseline aleatório de 0,089) e **ROC-AUC de 0,743**.*

### 3. Explicabilidade (SHAP Values)
Os atributos com maior impacto médio absoluto (`|SHAP value|`) na predição de churn foram:
1. `total_orders` (0,2969) — Baixa frequência acumulada eleva fortemente o risco de abandono.
2. `days_since_last_purchase` (0,2123) — Maior tempo sem comprar atua como gatilho imediato de churn.
3. `avg_order_value_usd` (0,1469) — Tíquete médio histórico.
4. `taxa_engajamento_review` (0,1299) — Avaliar produtos reduz a probabilidade de evasão.
5. `frequencia_mensal` (0,1078) — Cadência de compras ao longo do tempo de cadastro.

![Curvas de Avaliação](figures/fig_curvas_avaliacao.png)
![SHAP Summary Plot](figures/fig_shap_summary.png)

---

## Como Reproduzir os Experimentos

1. Clone este repositório:
   ```bash
   git clone https://github.com/jbeus01-gh/tcc-pucrs-rfm-churn-xai.git
   cd tcc-pucrs-rfm-churn-xai
   ```
2. Instale as dependências:
   ```bash
   pip install -r requirements.txt
   ```
3. Execute o notebook `notebooks/tcc_rfm_churn_shap.ipynb` no Jupyter Notebook ou abra diretamente no Google Colab.

---

## Como Citar este Trabalho
> jbeus01-gh. *Segmentação Comportamental RFM e Predição de Churn no Varejo Eletrônico: Uma Abordagem Híbrida com Aprendizado de Máquina Explicável*. Trabalho de Conclusão de Curso (Especialização em Ciência de Dados e Inteligência Artificial) – Pontifícia Universidade Católica do Rio Grande do Sul (PUCRS), Porto Alegre, 2026.
