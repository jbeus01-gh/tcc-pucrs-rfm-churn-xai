### Segmentação Comportamental RFM e Predição de Churn no Varejo Eletrônico com Aprendizado de Máquina Explicável

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jbeus01-gh/tcc-pucrs-rfm-churn-xai/blob/main/notebooks/tcc_rfm_churn_shap.ipynb)

Repositório do Trabalho de Conclusão de Curso (Artigo Científico) da Pós-Graduação em Ciência de Dados e Inteligência Artificial da PUCRS.

**Aviso importante.** A auditoria da base (Seção 4.1 do artigo e Seção 1 do notebook) indica que ela é **provavelmente sintética**: as tabelas `customers.csv` e `orders.csv` não são coerentes entre si, e o alvo `churned` está concentrado em clientes com mais de 180 dias sem compra (43,0% contra 7,2%). Os resultados são uma **demonstração metodológica** e não evidência sobre consumidores reais.

---

#### Visão geral
Avalia, sob protocolo que evita vazamento de informação, se a segmentação RFM + K-Means e atributos comportamentais derivados aumentam a capacidade de predição de *churn*, e interpreta o melhor modelo com SHAP.

Protocolo:
1. Auditoria da base e da validade do alvo.
2. Partição estratificada treino (80%) / teste (20%) **antes de qualquer ajuste** (semente 42).
    - Detalhe: a base de 8.000 clientes é dividida em 6.400 (treino) e 1.600 (teste) com `train_test_split`, `stratify=y` e `random_state=42`, preservando a taxa de churn de 8,94% nos dois conjuntos. Todos os parâmetros aprendidos são estimados só no treino, e o teste é usado uma única vez na avaliação final.
3. K-Means (RFM) ajustado **dentro do `Pipeline`**; k avaliado só no treino.
4. Quatro modelos (Regressão Logística, Random Forest, XGBoost, LightGBM) por validação cruzada estratificada repetida (5×3) **só no treino**, com testes pareados de Nadeau–Bengio.
5. Ablações do LightGBM (sem cluster, sem atributos derivados, sem recência).
6. Avaliação única no teste independente, com IC 95% por *bootstrap* (1.000 reamostragens).
7. SHAP (`TreeExplainer`) do LightGBM sobre o teste, em leitura associativa.

---

#### Base de dados
* Origem: *E-Commerce Customer Behavior & Sales (2020–2026)* — Kaggle (`customers.csv` e `orders.csv`, em `data/`).
* `customers.csv`: 8.000 clientes, 20 colunas (incluindo identificador, data de cadastro e o alvo). `orders.csv`: 25.000 pedidos.
* Alvo `churned`: 0 = ativo (7.285); 1 = evadido (715), taxa de 8,94%. A fonte não documenta a regra que o define.
* Quatro atributos derivados: `taxa_devolucao`, `taxa_engajamento_review`, `tempo_cadastro_dias`, `frequencia_mensal`.

---

#### Principais resultados (valores gerados por `notebooks/tcc_rfm_churn_shap.ipynb`)

**1. Segmentação RFM (K-Means, k = 4; ajuste e perfil no treino, numeração por gasto médio)**

| Segmento | n (% treino) | Recência (dias) | Frequência | Gasto (US$) | Ticket (US$) | Churn treino | Churn teste |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 1 – Alto valor e alta frequência | 1.848 (28,9%) | 67,6 | 32,0 | 3.530,88 | 121,22 | 6,76% | 4,59% |
| 2 – Recentes de valor intermediário | 1.249 (19,5%) | 7,3 | 17,6 | 1.439,86 | 91,15 | 4,24% | 4,59% |
| 3 – Regulares com recência elevada | 2.008 (31,4%) | 87,8 | 10,8 | 780,97 | 88,42 | 8,22% | 8,70% |
| 4 – Ocasionais de baixo valor | 1.295 (20,2%) | 53,9 | 2,8 | 168,33 | 73,39 | 17,68% | 18,41% |

Silhueta: 0,354 (k=2), 0,342, 0,297 (k=4), 0,288, 0,279. A escolha de k = 4 é por interpretabilidade, não por otimalidade.

**2. Validação cruzada estratificada repetida (5×3, treino; média ± DP; prevalência = 0,0894)**

| Modelo | PR-AUC | ROC-AUC | Precisão@10% | Revocação@10% |
|:---|:---:|:---:|:---:|:---:|
| Regressão Logística | 0,2154 ± 0,0325 | 0,6836 ± 0,0125 | 0,2453 | 0,2744 |
| Random Forest | 0,2286 ± 0,0210 | 0,7073 ± 0,0182 | 0,3135 | 0,3508 |
| XGBoost | 0,2630 ± 0,0314 | 0,6959 ± 0,0232 | 0,3156 | 0,3531 |
| LightGBM | 0,2686 ± 0,0259 | 0,7030 ± 0,0222 | 0,3234 | 0,3619 |

LightGBM − XGBoost: Δ PR-AUC = 0,006 (p = 0,51), indistinguíveis. LightGBM − Regressão Logística: 0,053 (p = 0,014, não ajustado para comparações múltiplas).

**3. Ablação do LightGBM (PR-AUC, CV 5×3):** completo 0,2686; sem segmento RFM 0,2681 (p = 0,94); sem atributos derivados 0,2674 (p = 0,90); sem recência 0,1714. **O segmento RFM e os atributos derivados não melhoram a predição nesta base.**

**4. Teste independente (n = 1.600; 143 evadidos; IC 95% bootstrap)**

| Modelo | PR-AUC [IC 95%] | ROC-AUC [IC 95%] |
|:---|:---:|:---:|
| Regressão Logística | 0,242 [0,182; 0,316] | 0,727 [0,678; 0,772] |
| Random Forest | 0,248 [0,197; 0,320] | 0,738 [0,685; 0,785] |
| XGBoost | 0,307 [0,236; 0,398] | 0,744 [0,687; 0,795] |
| LightGBM | 0,310 [0,242; 0,397] | 0,749 [0,696; 0,801] |

Os 10% de maior risco segundo o LightGBM capturam 41,3% dos evadidos do teste.

**5. SHAP (LightGBM, teste; média do valor absoluto do SHAP, em log-odds)** — leitura associativa, não causal:
`total_orders` (0,294), `days_since_last_purchase` (0,216), `taxa_engajamento_review` (0,131), `avg_order_value_usd` (0,126), `frequencia_mensal` (0,107). O indicador de cluster RFM mais importante ocupa a 31ª posição (0,011).

---

#### Figuras

| | |
|:---:|:---:|
| ![Churn por recência](figures/fig_churn_recencia.png) | ![Cotovelo e silhueta](figures/fig_cotovelo_silhueta.png) |
| *Churn por faixa de recência* | *Método do cotovelo e silhueta (treino)* |
| ![Curvas de avaliação](figures/fig_curvas_avaliacao.png) | ![SHAP importância](figures/fig_shap_bar.png) |
| *Curvas PR e ROC (teste)* | *Importância média global (SHAP)* |

![SHAP summary](figures/fig_shap_summary.png)
*Distribuição dos valores SHAP (LightGBM, teste).*

---

#### Como reproduzir
1. Clone o repositório:
   ```bash
   git clone https://github.com/jbeus01-gh/tcc-pucrs-rfm-churn-xai.git
   cd tcc-pucrs-rfm-churn-xai
   ```
2. Instale as dependências (testado em Python 3.12 e 3.13):
   ```bash
   pip install -r requirements.txt
   ```
3. Execute `notebooks/tcc_rfm_churn_shap.ipynb` (Jupyter ou Google Colab). O notebook localiza `data/` ou baixa os CSVs automaticamente e grava as figuras em `figures/`.

Todas as sementes estão fixadas (`SEED = 42`). Variações de ponto flutuante entre ambientes são possíveis na quarta casa decimal.

---

#### Estrutura
```
data/        customers.csv, orders.csv
figures/     fig_churn_recencia, fig_cotovelo_silhueta, fig_curvas_avaliacao, fig_shap_summary, fig_shap_bar
notebooks/   tcc_rfm_churn_shap.ipynb
requirements.txt
```

#### Limitações
Base provavelmente sintética e alvo sem definição documentada; dados transversais; hiperparâmetros fixos e limiar não otimizado; comparações múltiplas sem ajuste; estrutura de clusters fraca; SHAP afetada por colinearidade e sem valor causal.

#### Como citar
MARTINS, Jorge Alberto Beus. **Segmentação Comportamental RFM e Predição de Churn no Varejo Eletrônico com Aprendizado de Máquina Explicável**. Trabalho de Conclusão de Curso (Pós-Graduação em Ciência de Dados e Inteligência Artificial) – Pontifícia Universidade Católica do Rio Grande do Sul, Porto Alegre, 2026.
