# Comparative Overview of Different Architectures on Churn Dataset

Projeto final da disciplina **IF702** (Centro de Informática, UFPE). O objetivo é comparar sete abordagens de aprendizado de máquina na **previsão de churn** (cancelamento) de clientes de uma operadora de telecomunicações: um modelo de *gradient boosting* (**XGBoost**), redes neurais clássicas e modernas para dados tabulares (**MLP**, **KAN**, **STab**, **TabKAN / ChebyKAN-Mixer**) e dois *foundation models* tabulares pré-treinados (**MITRA** e **TabPFN v2**). A avaliação experimental usa sempre o mesmo protocolo de divisão dos dados, a mesma métrica de seleção (**KS**) e otimização de hiperparâmetros com **Optuna**, com acompanhamento no **Weights & Biases**.

**Equipe 5:** Davi Matoso Torreão, Giovanna Maria de Carvalho Bardi, Heitor Riquelme, Júlia Zovka de Souza e Romero Rêgo Cavalcanti Filho.

---

## Sumário

1. [Objetivo](#objetivo)
2. [Dataset](#dataset)
3. [Estrutura do repositório](#estrutura-do-repositório)
4. [Pipeline de dados](#pipeline-de-dados)
5. [Métricas de avaliação](#métricas-de-avaliação)
6. [Modelos](#modelos)
7. [Treinamento, checkpoints e Early Stopping](#treinamento-checkpoints-e-early-stopping)
8. [Metodologia experimental (Optuna + WandB)](#metodologia-experimental-optuna--wandb)
9. [Resultados — XGBoost](#resultados--xgboost)
10. [Resultados — MLP](#resultados--mlp)
11. [Resultados — KAN](#resultados--kan)
12. [Resultados — STab](#resultados--stab)
13. [Resultados — TabKAN (ChebyKAN-Mixer)](#resultados--tabkan-chebykan-mixer)
14. [Resultados — MITRA](#resultados--mitra)
15. [Resultados — TabPFN v2](#resultados--tabpfn-v2)
16. [Comparação final no conjunto de teste](#comparação-final-no-conjunto-de-teste)
17. [Discussão dos resultados](#discussão-dos-resultados)
18. [Como reproduzir](#como-reproduzir)
19. [Ferramentas utilizadas](#ferramentas-utilizadas)
20. [Conclusão](#conclusão)

---

## Objetivo

Construir, treinar e comparar arquiteturas de famílias diferentes em um problema de **classificação binária tabular e desbalanceado** (churn × não churn), com uma avaliação experimental baseada em:

- Um **baseline** fixo por modelo (hiperparâmetros padrão ou "razoáveis");
- Exploração das variações de hiperparâmetros e **tuning com Optuna** (`TPESampler`);
- Seleção do melhor modelo **somente pelo KS de validação**;
- Avaliação final no **conjunto de teste**, que mantém a distribuição real das classes e nunca é usado na seleção;
- Métricas complementares (AUROC, BCE, MSE, acurácia, precisão, recall, F1, matriz de confusão e tempo de inferência).

## Dataset

**Customer Churn — Telecom Services** (`data/data_raw/customer_churn_telecom_services.csv`): **7.043 clientes** e **19 atributos** mais o alvo `Churn` (`Yes`/`No`).

| Tipo | Atributos |
|------|-----------|
| Numéricos contínuos | `tenure` (meses de contrato), `MonthlyCharges`, `TotalCharges` |
| Binário numérico | `SeniorCitizen` |
| Categóricos | `gender`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod` |

**Desbalanceamento:** 5.174 clientes sem churn (73,5%) e 1.869 com churn (26,5%). Diferente de um dataset balanceado, aqui a **acurácia pura é enganosa**: um modelo que sempre prevê "não churn" já acerta 73,5%. Por isso a métrica principal é o **KS**, que mede a separação entre as distribuições de score das duas classes (ver [Métricas](#métricas-de-avaliação)).

**Achados da análise exploratória** (`src/eda.ipynb`):

- **Valores faltantes:** apenas 11 registros com `TotalCharges` vazio, todos com `tenure = 0`. São clientes novos que ainda não chegaram à primeira cobrança, então o valor correto é **0,0** (imputação por regra de negócio, não por média).
- **Outliers:** nenhum outlier pelo critério do IQR nas três variáveis contínuas, que também não seguem distribuição normal. Por isso usamos `MinMaxScaler` em vez de padronização.
- **Sinais fortes de churn:** clientes que cancelam têm `tenure` mediano de 10 meses (contra 38 de quem fica) e `MonthlyCharges` mais alto. A taxa de churn é de 42,7% em contratos mensais, contra 11,3% (anual) e 2,8% (bienal).

## Estrutura do repositório

```
.
├── requirements.txt / requirements-lock.txt
├── data/
│   ├── data_raw/customer_churn_telecom_services.csv
│   └── data_processed/            # CSVs gerados por src.prepare_data
├── src/
│   ├── data_loader.py             # Leitura, split estratificado 50/25/25 e oversampling
│   ├── preprocess.py              # Imputação, one-hot e MinMax (ajustados só no treino)
│   ├── prepare_data.py            # Gera train/val/test_<variação>.csv
│   ├── metrics.py                 # KS, AUROC, BCE, MSE, F1... + gráficos (ROC, KS, matriz)
│   ├── run_tags.py                # Tags de proveniência (commit/data) no W&B
│   └── eda.ipynb                  # Análise exploratória
├── xgboost/   xgboost_train_baseline.py | xgboost_train.py | xgboost_test.py
├── mlp/       models_mlp.py | mlp_train_baseline.py | mlp_train.py | mlp_test.py | cluster.sh
├── kan/       models_kan.py | kan_train_baseline.py | kan_train.py | kan_test.py | cluster.sh
├── stab/      models_stab.py | stab_train_baseline.py | stab_train.py | stab_test.py
├── tabkan/    models_tabkan.py | tabkan_train_baseline.py | tabkan_train.py | tabkan_test.py
├── mitra/     common.py | prepare_data.py | mitra_train_baseline.py | mitra_train.py | mitra_test.py
├── tabpfn_v2/ common.py | tabpfn_train_baseline.py | tabpfn_train.py | tabpfn_test.py
└── tests/     test_mitra_metrics_and_preprocessing.py
```

Cada pasta de modelo segue o mesmo padrão: `*_train_baseline.py` (configuração fixa), `*_train.py` (estudo Optuna) e `*_test.py` (avaliação no teste, salvando métricas em CSV e matrizes de confusão em `test_results/`).

## Pipeline de dados

Implementado em `src/data_loader.py`, `src/preprocess.py` e `src/prepare_data.py`.

1. **Split estratificado por classe (seed 42):** cada classe é dividida separadamente em **50% treino / 25% validação / 25% teste**, garantindo a mesma proporção de churn em todos os conjuntos.
2. **Oversampling da classe minoritária** (no treino e na validação): exemplos de churn são repetidos (amostragem com reposição) até igualar a classe majoritária. O **teste não recebe oversampling** e mantém a distribuição real.

   | Conjunto | Total | Não churn | Churn |
   |----------|-------|-----------|-------|
   | Treino | 5.174 | 2.587 | 2.587 (com repetições) |
   | Validação | 2.586 | 1.293 | 1.293 (com repetições) |
   | Teste | 1.762 | 1.294 | 468 (distribuição real, 26,6%) |

3. **Pré-processamento** (variação padrão `missing_encode_normalize`), com todos os transformadores **ajustados apenas no treino** para evitar vazamento de dados:
   - `missing`: `TotalCharges` vazio → 0,0 (regra de negócio do EDA);
   - `encode`: `OneHotEncoder(handle_unknown="ignore")` nas colunas categóricas;
   - `normalize`: `MinMaxScaler` apenas nas colunas contínuas (mais de 2 valores distintos), sem tocar nas binárias e nas *dummies*.

   Resultado: **45 features** de entrada.
4. **Alvo:** `Yes`/`No` → 1/0, usado com `BCEWithLogitsLoss` nas redes neurais.
5. **Exceções dos foundation models:** MITRA e TabPFN v2 também foram testados com features brutas e/ou com a distribuição natural das classes no treino (ver seções específicas).

## Métricas de avaliação

Implementadas em `src/metrics.py`.

**Métrica de seleção — KS (Kolmogorov–Smirnov):** distância máxima entre as distribuições acumuladas dos scores previstos para clientes churn e não churn (`scipy.stats.ks_2samp`). Vai de 0 (o modelo não separa as classes) a 1 (separação perfeita). É uma métrica **independente do limiar** e muito usada em problemas de crédito e retenção, adequada para dados desbalanceados.

**Métricas sobre probabilidades (sem limiar):** AUROC, MSE (Brier score) e entropia cruzada binária (BCE / *log loss*).

**Métricas com limiar 0,5:** acurácia, precisão, recall, F1 e matriz de confusão. No MITRA também foi avaliado um limiar escolhido na validação, maximizando TPR − FPR (o ponto de KS máximo).

**Custo computacional:** tempo médio de inferência por *batch* (com `torch.cuda.synchronize()` quando há GPU).


## Treinamento, checkpoints e Early Stopping

| Modelo | Otimizador | Perda | Épocas | Early stopping |
|--------|-----------|-------|--------|----------------|
| MLP | Adam | BCEWithLogits | até 1.000 | paciência 15 |
| KAN | Adam | BCEWithLogits + reg. KAN | até 1.000 | paciência 15 |
| TabKAN | Adam | BCEWithLogits | até 1.000 | paciência 15 |
| STab | AdamW | BCEWithLogits | mín. 50, até 10.000 | paciência 15 (após a época 50) + *pruning* do Optuna |
| MITRA | interno (AutoGluon) | entropia cruzada | até 10.000 *steps* de fine-tuning | paciência 10 |
| XGBoost / TabPFN | — | — | — | — |

**Critério duplo de melhora** uma época conta como melhora se a *loss* de validação cair mais que `1e-4` **ou** se o KS de validação subir mais que `1e-3`. O treino para após 15 épocas sem nenhuma das duas melhoras.

**Dois checkpoints por run:** `best_loss.pth` (menor BCE de validação) e `best_ks.pth` (maior KS de validação). Os resultados de teste deste relatório usam o **checkpoint de KS**, coerente com a métrica de seleção. Em várias trials as duas métricas atingiram o melhor valor em épocas diferentes; por exemplo, na melhor MLP o melhor KS ocorreu na época 50 e a menor *loss* na época 25.


## Metodologia experimental (Optuna + WandB)

1. **Treino do baseline** com hiperparâmetros fixos;
2. **Entendimento das variações de hiperparâmetros** (testes manuais em torno do baseline);
3. **Treino com tuning** integrado ao Optuna (`TPESampler`, `direction="maximize"` sobre o **KS de validação**, estudos persistidos em SQLite ou *journal*);
4. **Avaliação no conjunto de teste** do baseline e das melhores trials (top-k por KS de validação).

Cada trial é registrada como uma run no **W&B** (projeto `IF702-Projeto-Final`), com tags de proveniência (commit e data), curvas de *loss*/KS/AUROC por época, matriz de confusão e tempo de inferência.

| Modelo | Nº de trials |
|--------|-------------|
| XGBoost | 200 |
| MLP | 200 |
| KAN | 200 |
| STab | 150 |
| TabKAN | 200 |
| MITRA | 41 natural e 45 com oversampling |
| TabPFN v2 | 30  |

### Baselines e espaços de busca

**XGBoost**

| Hiperparâmetro | Baseline | Espaço de busca |
|----------------|----------|-----------------|
| `n_estimators` | 100 | 50 a 500 (passo 50) |
| `max_depth` | 6 | 3 a 10 |
| `learning_rate` | 0,1 | log-uniforme 1e-3 a 0,3 |
| `subsample` | 1,0 | 0,5 a 1,0 |
| `colsample_bytree` | 1,0 | 0,5 a 1,0 |
| `min_child_weight` | padrão | 1 a 10 |
| `gamma` | padrão | 0 a 5 |
| `reg_lambda` | padrão | log-uniforme 0,1 a 10 |

**MLP**

| Hiperparâmetro | Baseline | Espaço de busca |
|----------------|----------|-----------------|
| `lr` | 1e-3 | log-uniforme 1e-4 a 1e-1 |
| `batch_size` | 64 | {32, 64, 128, 256} |
| `weight_decay` | 0 | log-uniforme 1e-6 a 1e-2 |
| `num_hidden_layers` | 3 | {1, 2, 3, 4, 5} |
| `hidden_dim` | 16 | {4, 8, 16, 32, 64, 128, 256} |
| `activation` | ReLU | {ReLU, LeakyReLU, GELU, SiLU, Tanh} |
| `dropout` | 0 | 0,0 a 0,5 |
| `batch_norm` | False | {False, True} |

**KAN**

| Hiperparâmetro | Baseline | Espaço de busca |
|----------------|----------|-----------------|
| `lr` | 1e-3 | log-uniforme 1e-4 a 1e-1 |
| `batch_size` | 64 | {32, 64, 128, 256} |
| `weight_decay` | 0 | log-uniforme 1e-6 a 1e-2 |
| `num_hidden_layers` | 1 | {1, 2, 3} |
| `hidden_dim` | 16 | {4, 8, 16, 32, 64} |
| `grid_size` | 5 | {3, 5, 8, 10} |
| `spline_order` | 2 | {2, 3, 4} |
| `activation` (base) | SiLU | {SiLU, ReLU, GELU} |
| `reg_lambda` | 0 | log-uniforme 1e-6 a 1e-2 |

**STab**

| Hiperparâmetro | Baseline | Espaço de busca |
|----------------|----------|-----------------|
| `lr` | 1e-3 | log-uniforme 1e-4 a 3e-3 |
| `weight_decay` | 0 | log-uniforme 1e-6 a 1e-2 |
| `batch_size` | 64 | {32, 64, 128} |
| `d_model` | 16 | {8, 16, 32} |
| `n_heads` | 4 | {1, 2, 4} |
| `n_layers` | 1 | 1 a 3 |
| `dropout` | 0,1 | 0,0 a 0,3 |

**TabKAN (ChebyKAN-Mixer)**

| Hiperparâmetro | Baseline | Espaço de busca |
|----------------|----------|-----------------|
| `lr` | 1e-3 | log-uniforme 1e-4 a 1e-1 |
| `batch_size` | 64 | {32, 64, 128, 256} |
| `weight_decay` | 0 | log-uniforme 1e-6 a 1e-2 |
| `num_layers` | 1 | {1, 2, 3} |
| `token_dim` | 16 | {8, 16, 32, 64} |
| `channel_dim` | 32 | {16, 32, 64, 128} |
| `token_order` | 3 | {2, 3, 4} |
| `channel_order` | 3 | {2, 3, 4} |

**MITRA** — baseline com fine-tuning e configuração padrão. Busca: `lr` (log-uniforme 1e-5 a 1e-3), `n_estimators` {1, 2}, `warmup_steps` {5, 10}, `shuffle_features` e `shuffle_classes` {False, True}.

**TabPFN v2** — baseline com os padrões da biblioteca. Busca: `n_estimators` {4, 8, 16, 32}, `softmax_temperature` (0,5 a 1,2), `average_before_softmax` e `balance_probabilities` {False, True}.

## Resultados — XGBoost

**Validação:** o baseline atingiu KS de validação de **0,5251**. A melhor trial do Optuna (**Trial #136**) chegou a **0,5762**, com:

`max_depth=3`, `n_estimators=500`, `learning_rate≈0,140`, `min_child_weight=10`, `gamma≈3,08`, `reg_lambda≈0,66`, `subsample≈0,64`, `colsample_bytree≈0,53`.

**Padrão observado:** as melhores trials compartilham `max_depth=3` e `n_estimators=500`, ou seja, **muitas árvores rasas** com regularização forte (`gamma` e `min_child_weight` altos), em vez das árvores de profundidade 6 do baseline.

**Teste:**

| Configuração | Val KS | Test KS | AUROC | BCE | Acc. | Precisão | Recall | F1 | Matriz [[TN, FP], [FN, TP]] |
|--------------|--------|---------|-------|-----|------|----------|--------|-----|------------------------------|
| Baseline | 0,5251 | 0,5099 | 0,8291 | **0,4662** | **0,7679** | **0,5492** | 0,7030 | 0,6167 | [[1024, 270], [139, 329]] |
| Trial #136 | **0,5762** | **0,5293** | **0,8376** | 0,4777 | 0,7616 | 0,5364 | **0,7564** | **0,6277** | [[988, 306], [114, 354]] |

Aqui o tuning **funcionou**: o KS de teste subiu ~2 p.p. e o modelo encontrou 25 clientes de churn a mais, em troca de mais falsos positivos.

## Resultados — MLP

**Variações exploradas antes do tuning:** número de camadas ocultas (1 a 3), BatchNorm (com e sem) e batch size (32, 64, 128).

**Validação — top 1 (Trial #197):** KS **0,5715**, AUROC 0,8528, acurácia 0,7711, precisão 0,7829, recall 0,7502, F1 0,7662, com apenas **12.545 parâmetros treináveis**.

| Rank | Trial | Val KS | Test KS | LR | Batch | Camadas | Neurônios | Ativação | Dropout | BatchNorm |
|------|-------|--------|---------|-----|-------|---------|-----------|----------|---------|-----------|
| 1 | #197 | 0,5715 | 0,5288 | ≈2,09e-2 | 256 | 1 | 256 | Tanh | ≈0,037 | True |
| 2 | #60 | 0,5708 | 0,5318 | ≈1,67e-2 | 256 | 1 | 8 | Tanh | ≈0,048 | True |
| 3 | #124 | 0,5708 | 0,5203 | ≈7,79e-2 | 256 | 1 | 16 | Tanh | ≈0,138 | True |
| 4 | #76 | 0,5700 | 0,5081 | ≈9,04e-2 | 256 | 1 | 16 | Tanh | ≈0,064 | True |
| 5 | #132 | 0,5700 | 0,5298 | ≈9,67e-2 | 256 | 1 | 16 | Tanh | ≈0,057 | True |

**Padrão observado:** as cinco melhores trials usaram **1 camada oculta**, `batch_size=256`, ativação **Tanh**, **BatchNorm** e *learning rates* altos (1e-2 a 1e-1). A largura da camada variou de 8 a 256 neurônios com KS de validação praticamente igual.

> **Questionamento importante:** a melhor MLP foi a **mais rasa possível**. Com 45 features, das quais a maioria são *dummies* binárias, o problema é quase linearmente separável, e profundidade extra não ajuda. O fato de uma camada de 8 neurônios empatar com uma de 256 reforça que a capacidade do modelo não é o gargalo.

**Teste:**

| Configuração | Val KS | Test KS | AUROC | BCE | Acc. | Precisão | Recall | F1 |
|--------------|--------|---------|-------|-----|------|----------|--------|-----|
| Baseline (3×16, ReLU) | 0,5646 | **0,5319** | 0,8380 | **0,4747** | **0,7633** | **0,5403** | **0,7308** | **0,6213** |
| Trial #197 | **0,5715** | 0,5288 | **0,8391** | 0,4751 | 0,7622 | 0,5387 | 0,7286 | 0,6194 |

O ganho de validação **não se transferiu para o teste**: baseline e Trial #197 ficam praticamente empatados (diferenças na terceira casa decimal).

## Resultados — KAN

**Variações exploradas antes do tuning:** `num_hidden_layers`, `spline_order` e `grid_size`.

**Validação — top 1 (Trial #62):** KS **0,5808**, AUROC 0,8575, acurácia 0,7807, precisão 0,7788, recall 0,7842, F1 0,7815. Melhor KS na época 86 e menor *loss* na época 62.

| Rank | Trial | Val KS | Test KS | LR | Batch | Camadas | Hidden | Grid | Spline | Ativação |
|------|-------|--------|---------|-----|-------|---------|--------|------|--------|----------|
| 1 | #62 | 0,5808 | 0,5437 | ≈1,26e-4 | 64 | 2 | 16 | 5 | 2 | SiLU |
| 2 | #142 | 0,5754 | 0,5459 | ≈1,45e-4 | 64 | 2 | 16 | 5 | 2 | ReLU |
| 3 | #171 | 0,5754 | 0,5404 | ≈1,08e-3 | 64 | 3 | 16 | 5 | 2 | ReLU |
| 4 | #170 | 0,5739 | 0,5437 | ≈1,54e-4 | 64 | 2 | 16 | 5 | 2 | ReLU |
| 5 | #55 | 0,5731 | 0,5360 | ≈6,10e-4 | 64 | 3 | 16 | 5 | 2 | ReLU |

**Padrão observado:** todas as melhores trials usaram `batch_size=64`, `hidden_dim=16`, `grid_size=5` e `spline_order=2`, com 2 ou 3 camadas e base SiLU ou ReLU. É uma região do espaço muito estável e próxima do baseline (que já usava grid 5, spline 2 e 16 neurônios).

**Teste:**

| Configuração | Val KS | Test KS | AUROC | BCE | Acc. | Precisão | Recall | F1 | Matriz |
|--------------|--------|---------|-------|-----|------|----------|--------|-----|--------|
| Baseline (1×16, SiLU) | 0,5638 | **0,5494** | **0,8469** | **0,4788** | **0,7650** | **0,5397** | **0,7842** | **0,6394** | [[981, 313], [101, 367]] |
| Trial #62 | **0,5808** | 0,5437 | 0,8444 | 0,4806 | 0,7594 | 0,5331 | 0,7564 | 0,6254 | [[984, 310], [114, 354]] |

> **Questionamento importante:** a Trial #62 teve o maior KS de validação entre todas as redes treinadas do zero, mas no teste o **baseline foi melhor em todas as métricas**. Mesmo assim, as KANs (baseline e tunada) estão entre os melhores KS de teste do projeto, acima de XGBoost e MLP.

## Resultados — STab

**Validação:** o baseline atingiu KS de validação de **0,5723**. A melhor trial (**Trial #132**) chegou a **0,5762**, com:

`d_model=8`, `n_heads=4`, `n_layers=1`, `dropout≈0,213`, `batch_size=64`, `lr≈4,07e-4`, `weight_decay≈2,32e-3`.

**Padrão observado (top 3: trials 132, 61 e 112):** todas usam `d_model=8`, `n_heads=4`, `n_layers=1` e `batch_size=64`, ou seja, o **menor transformer possível**, com dropout moderado.

**Teste:**

| Configuração | Val KS | Test KS | AUROC | BCE | Acc. | Precisão | Recall | F1 | Matriz |
|--------------|--------|---------|-------|-----|------|----------|--------|-----|--------|
| Baseline | 0,5723 | **0,5449** | **0,8435** | **0,4771** | **0,7667** | **0,5438** | 0,7564 | **0,6327** | [[997, 297], [114, 354]] |
| Trial #132 | **0,5762** | 0,5330 | 0,8386 | 0,4843 | 0,7497 | 0,5192 | **0,7799** | 0,6234 | [[956, 338], [103, 365]] |

Mesmo padrão da MLP e da KAN: o pequeno ganho de validação (+0,004) virou perda no teste (−0,012 de KS).

## Resultados — TabKAN (ChebyKAN-Mixer)

**Validação — top 1 (Trial #75):** KS de validação **0,5816**, o maior entre todos os modelos treinados do zero. Hiperparâmetros:

`batch_size=32`, `channel_dim=16`, `channel_order=4`, `lr≈1,02e-3`, `num_layers=1`, `token_dim=8`, `token_order=3`.

**Padrão observado (top 3):** `channel_order=4`, `num_layers=1` e `token_dim=8`. Assim como no STab, as melhores configurações são as **menores** (1 camada mixer e dimensões mínimas), com polinômios de ordem mais alta no *channel mixing*.

**Teste:**

| Configuração | Val KS | Test KS | AUROC | BCE | Acc. | Precisão | Recall | F1 | Matriz |
|--------------|--------|---------|-------|-----|------|----------|--------|-----|--------|
| Baseline | 0,5793 | **0,5524** | **0,8448** | 0,4847 | 0,7594 | 0,5313 | **0,7970** | **0,6376** | — |
| Trial #75 | **0,5816** | 0,5204 | 0,8355 | **0,4762** | **0,7736** | **0,5588** | 0,7009 | 0,6218 | [[1035, 259], [140, 328]] |

> **Questionamento importante:** o TabKAN mostra o caso mais extremo de **descolamento entre validação e teste**. A Trial #75 teve o maior KS de validação de todas as redes treinadas do zero e um dos menores KS de teste (0,5204), enquanto o baseline teve o **maior KS de teste entre os modelos treinados do zero (0,5524)** e o maior recall (0,797).

## Resultados — MITRA

Foram comparados dois protocolos de dados para o fine-tuning: **balanceado** (oversampling no treino e na validação, como nos demais modelos) e **natural** (proporção real de ~26,5% de churn).

**Melhor trial por KS de validação** (modo balanceado, one-hot + MinMax, 45 features): KS de validação **0,5816** e KS de teste **0,5398**, com fine-tuning (até 10.000 *steps*, paciência 10), `lr=1e-4`, `n_estimators=1`, `warmup_steps=10`, `shuffle_features=False` e `shuffle_classes=False`.

| Configuração | Val KS | Test KS |
|--------------|--------|---------|
| Selecionado pelo Optuna (balanceado) | **0,582** | 0,540 |
| Baseline natural | 0,567 | **0,557** |
| Baseline balanceado | 0,561 | 0,529 |

**Efeito do limiar** (modelo selecionado, teste):

| Limiar | Acc. | Precisão | Recall | F1 |
|--------|------|----------|--------|-----|
| 0,5 | **0,791** | **0,643** | 0,476 | 0,547 |
| Escolhido na validação (máx. TPR − FPR) | 0,757 | 0,530 | **0,726** | **0,613** |

Com o limiar da validação, a matriz de confusão no teste fica [[993, 301], [128, 340]]: 72,6% dos clientes de churn são identificados.

> **Observação:** a apresentação também mostra a trial com **maior KS no teste** (0,5695, `n_estimators=2`, `shuffle_features=True`). Esse resultado serve apenas como curiosidade: escolher um modelo olhando o teste invalida o teste como estimativa honesta. O número válido para comparação é o da trial selecionada pela validação.

## Resultados — TabPFN v2

O TabPFN foi avaliado em diferentes **arms** (configurações de dados), sempre com o mesmo conjunto de teste:

| Arm | Treino / Validação | Features |
|-----|--------------------|----------|
| `processed` | Oversampling 50/50 | One-hot + MinMax + imputação com zero (igual aos demais modelos) |
| `raw` | Oversampling 50/50 | Features brutas (19 colunas) |
| `raw_natural` | Distribuição natural (~26,5% de churn) | Features brutas (19 colunas) |

**KS e BCE no teste por arm:**

| Arm | KS baseline | KS Optuna top-1 | BCE baseline | BCE Optuna top-1 |
|-----|-------------|-----------------|--------------|------------------|
| raw (oversampled) | 0,487 | 0,484 | 0,510 | 0,541 |
| processed (oversampled) | 0,501 | 0,504 | 0,499 | 0,567 |
| raw_natural (só treino) | 0,544 | 0,544 | **0,416** | 0,462 |
| raw_natural (treino + val como contexto) | **0,555** | **0,556** | **0,415** | 0,466 |

**Comparação no limiar 0,5 (arm `raw_natural`):**

| Configuração | Acc. | Precisão | Recall | F1 | BCE | Matriz |
|--------------|------|----------|--------|-----|-----|--------|
| Baseline (padrões do TabPFN v2) | **0,799** | **0,663** | 0,487 | 0,565 | **0,416** | [[1178, 116], [240, 228]] |
| Optuna top-1 (Trial #19) | 0,790 | 0,590 | **0,675** | **0,630** | 0,462 | [[1074, 220], [152, 316]] |

> **Questionamento importante:** para o TabPFN, o **oversampling atrapalhou**: o KS caiu de ~0,544 (natural) para ~0,49–0,50 (oversampled), e o pré-processamento manual também não ajudou. Faz sentido: o TabPFN foi pré-treinado para inferir a relação entre features e alvo a partir do contexto, e linhas duplicadas distorcem essa inferência. O tuning praticamente não mudou o KS. Ele apenas deslocou o *trade-off* entre precisão e recall (via `balance_probabilities` e temperatura), ao custo de piorar a calibração (BCE subiu de 0,416 para 0,462).

## Comparação final no conjunto de teste

Todos os modelos foram avaliados no mesmo conjunto de teste (**1.762 clientes, 468 com churn**). Métricas com limiar 0,5, exceto quando indicado.

| Modelo | Configuração | Val KS | **Test KS** | AUROC | BCE | Acc. | Precisão | Recall | F1 |
|--------|--------------|--------|-------------|-------|-----|------|----------|--------|-----|
| MITRA | Baseline natural | 0,567 | **0,557** | — | — | — | — | — | — |
| TabPFN v2 | Top-1, raw_natural (treino + val) | — | **0,556** | — | 0,466 | — | — | — | — |
| TabKAN | Baseline | 0,5793 | **0,5524** | 0,8448 | 0,4847 | 0,7594 | 0,5313 | 0,7970 | 0,6376 |
| KAN | Baseline | 0,5638 | 0,5494 | **0,8469** | 0,4788 | 0,7650 | 0,5397 | 0,7842 | **0,6394** |
| STab | Baseline | 0,5723 | 0,5449 | 0,8435 | 0,4771 | 0,7667 | 0,5438 | 0,7564 | 0,6327 |
| TabPFN v2 | Baseline, raw_natural | — | 0,544 | — | **0,416** | **0,799** | **0,663** | 0,487 | 0,565 |
| KAN | Trial #62 | 0,5808 | 0,5437 | 0,8444 | 0,4806 | 0,7594 | 0,5331 | 0,7564 | 0,6254 |
| MITRA | Selecionado (balanceado) | 0,582 | 0,540 | — | — | 0,757\* | 0,530\* | 0,726\* | 0,613\* |
| STab | Trial #132 | 0,5762 | 0,5330 | 0,8386 | 0,4843 | 0,7497 | 0,5192 | 0,7799 | 0,6234 |
| MLP | Baseline | 0,5646 | 0,5319 | 0,8380 | 0,4747 | 0,7633 | 0,5403 | 0,7308 | 0,6213 |
| XGBoost | Trial #136 | 0,5762 | 0,5293 | 0,8376 | 0,4777 | 0,7616 | 0,5364 | 0,7564 | 0,6277 |
| MLP | Trial #197 | 0,5715 | 0,5288 | 0,8391 | 0,4751 | 0,7622 | 0,5387 | 0,7286 | 0,6194 |
| TabKAN | Trial #75 | 0,5816 | 0,5204 | 0,8355 | 0,4762 | 0,7736 | 0,5588 | 0,7009 | 0,6218 |
| XGBoost | Baseline | 0,5251 | 0,5099 | 0,8291 | 0,4662 | 0,7679 | 0,5492 | 0,7030 | 0,6167 |

\* MITRA com o limiar escolhido na validação.

**Tempo de inferência (ordem de grandeza):** MLP ~0,0002–0,0004 s/batch; TabKAN e STab ~0,001 s/batch; KAN ~0,001–0,003 s/batch; XGBoost ~0,02 s para o conjunto de teste inteiro. Esses números **não são diretamente comparáveis** entre modelos, porque foram medidos em máquinas diferentes (CPU, GPU e cluster) e em unidades diferentes (por batch ou por conjunto). Alguns valores isolados (por exemplo, 0,0156 s/batch na MLP Trial #197 e 0,023 s/batch na KAN Trial #62) são bem maiores que os de trials parecidas, o que sugere efeito de aquecimento da GPU, e não custo real da arquitetura. Os foundation models (MITRA e TabPFN) são de longe os mais caros, porque processam o conjunto de treino como contexto a cada previsão.

## Discussão dos resultados

**1. Os modelos ficam muito próximos.** Excluindo o XGBoost baseline, todos os KS de teste ficam entre **0,52 e 0,56**, e todos os AUROCs entre **0,83 e 0,85**. A diferença entre o melhor e o pior modelo é menor que a diferença entre trials do mesmo modelo. Isso indica que o **limite está nos dados** (19 atributos, poucos sinais fortes como contrato, tempo de casa e valor mensal), e não na arquitetura. Diferente do CIFAR-10, onde a CNN superou a MLP em quase 28 p.p., aqui não existe estrutura (espacial ou sequencial) que uma arquitetura específica consiga explorar.

**2. O tuning por KS de validação teve generalização ruim.** Em 4 das 5 redes treinadas do zero (MLP, KAN, STab e TabKAN), **o baseline teve KS de teste maior que a melhor trial do Optuna**. Só o XGBoost se beneficiou claramente do tuning. Três hipóteses explicam o fenômeno:
   - **Validação com oversampling:** metade dos exemplos de churn da validação são repetições. Na prática, o conjunto de validação tem só ~467 clientes de churn distintos, então o KS de validação é uma estimativa **ruidosa**, e acertar ou errar um mesmo cliente repetido pesa várias vezes.
   - **Overfitting da seleção:** com 100–200 trials avaliadas no mesmo conjunto de validação, a trial vencedora tende a ser a que se ajustou melhor ao ruído desse conjunto (o "vencedor da loteria"). As diferenças de KS entre o top 5 (por exemplo, 0,5700 a 0,5715 na MLP) estão bem abaixo do ruído amostral.
   - **Seleção do checkpoint também pelo KS:** o checkpoint `best_ks` escolhe a melhor época no mesmo conjunto, somando mais uma camada de seleção sobre a validação.

**3. Precisão baixa no limiar 0,5 é efeito do balanceamento, não do modelo.** Na validação balanceada, a melhor MLP teve precisão de 0,78. No teste, com a proporção real de 26,6% de churn, a precisão caiu para ~0,54 em todos os modelos treinados com oversampling. O motivo é que esses modelos aprenderam uma taxa *a priori* de 50% de churn e superestimam a probabilidade de cancelamento, gerando muitos falsos positivos (~300 por modelo). Os modelos treinados com a distribuição natural (TabPFN `raw_natural`, MITRA no limiar 0,5) mostram o comportamento oposto: precisão de 0,64–0,66, recall de ~0,48 e **melhor calibração** (BCE de 0,416, a menor do projeto). Como KS e AUROC não dependem do limiar, a comparação justa entre modelos é por essas métricas. Na prática, o limiar deve ser escolhido pelo custo de negócio: perder um cliente custa mais que oferecer um desconto desnecessário, o que favorece um recall alto.

**4. Os foundation models tiveram os melhores KS de teste, mas com ressalvas.** O MITRA (baseline natural, 0,557) e o TabPFN v2 (raw_natural com treino + validação como contexto, 0,556) ficaram no topo **sem nenhum treino por gradiente específico** (TabPFN) ou com fine-tuning curto (MITRA). Ambos funcionaram melhor com os **dados na distribuição natural**, sem oversampling. O ganho sobre as melhores redes treinadas do zero (TabKAN e KAN baseline, ~0,55) é pequeno, e no caso do TabPFN parte vem de usar mais dados como contexto (treino + validação). Em troca, o custo de inferência e de hardware é muito maior.

**5. Modelos pequenos venceram.** Em todas as famílias, as melhores configurações foram as **menores**: MLP com 1 camada, STab com `d_model=8` e 1 camada, TabKAN com 1 camada mixer e `token_dim=8`, XGBoost com árvores de profundidade 3. Com cerca de 5 mil linhas de treino (metade delas, na classe de churn, repetidas), modelos maiores apenas memorizam.

**6. As KANs foram as redes treinadas do zero mais consistentes.** KAN e TabKAN (nos baselines) tiveram os maiores KS, AUROC, recall e F1 entre os modelos treinados do zero. As funções de ativação aprendíveis (splines e polinômios de Chebyshev) parecem capturar bem relações não lineares simples e monotônicas, como "quanto menor o `tenure`, maior o risco".

## Como reproduzir

```bash
# 1. Crie e ative um ambiente virtual
python3 -m venv .venv
source .venv/bin/activate

# 2. Instale as dependências
python -m pip install -r requirements.txt

# 3. Configure o Weights & Biases
wandb login

# 4. Gere os dados processados (split 50/25/25, oversampling e pré-processamento)
python -m src.prepare_data

# 5. Para cada modelo: baseline, tuning e teste (exemplo com a KAN)
python kan/kan_train_baseline.py
python kan/kan_train.py
python kan/kan_test.py

#    O mesmo padrão vale para xgboost/, mlp/, stab/ e tabkan/

# 6. MITRA (GPU recomendada)
python -m mitra.prepare_data
python -m mitra.mitra_train_baseline
python -m mitra.mitra_train --n-trials 20
python -m mitra.mitra_test
#    Protocolo natural: prefixe os comandos com MITRA_DATA_MODE=natural

# 7. TabPFN v2: baseline, tuning e teste para cada arm (raw, processed, raw_natural)
#    scripts em tabpfn_v2/ (há também uma versão para Colab: colab_tabpfn.py)

deactivate
```

Os resultados de teste (CSV com métricas e hiperparâmetros, além das matrizes de confusão) são salvos em `<modelo>/test_results/`. O README original do repositório traz instruções detalhadas para avaliar o STab direto de um checkpoint do W&B e para rodar o MITRA em duas GPUs.

## Ferramentas utilizadas

- **PyTorch**: MLP, KAN, STab e TabKAN, *dataloaders* e loops de treino;
- **XGBoost**: modelo de *gradient boosting*;
- **tabkan**: implementação do `KANMixer` / `ChebyshevKAN`;
- **AutoGluon (`autogluon.tabular[mitra]`)**: carregamento e fine-tuning do MITRA;
- **TabPFN**: *foundation model* tabular v2;
- **Optuna** (`TPESampler`): busca bayesiana de hiperparâmetros, com persistência em SQLite e *journal* (execução paralela em várias GPUs);
- **Weights & Biases**: rastreamento de experimentos, curvas por época, artefatos de modelos e de estudos do Optuna;
- **scikit-learn / SciPy**: pré-processamento (`OneHotEncoder`, `MinMaxScaler`), split estratificado e métricas (KS via `ks_2samp`, AUROC, F1...);
- **pandas / NumPy**: manipulação dos dados;
- **Matplotlib / Seaborn**: EDA, curvas ROC e KS e matrizes de confusão;
- **Cluster (`cluster.sh`)**: execução dos estudos longos de MLP e KAN.

## Conclusão

Diferente do projeto com CIFAR-10, em que a escolha da arquitetura definiu o resultado, no problema de churn **todas as arquiteturas convergem para um desempenho muito parecido** (KS de teste entre 0,52 e 0,56, AUROC entre 0,83 e 0,85). Isso indica que o teto é dado pela informação disponível nos dados. Os *foundation models* tabulares (MITRA e TabPFN v2) e as redes baseadas em KAN obtiveram os melhores KS de teste, mas com margens pequenas.

O resultado metodológico mais importante é que **otimizar muito sobre um conjunto de validação pequeno e com oversampling não garante generalização**: na maioria dos modelos, o baseline superou a trial "campeã" do Optuna no teste. Para trabalhos futuros, as alternativas mais promissoras são: validação cruzada estratificada em vez de um único *holdout*; validação **sem oversampling** (já que KS e AUROC não precisam de classes balanceadas); pesos de classe na *loss* em vez de duplicar linhas; e escolha do limiar de decisão pelo custo de negócio de cada tipo de erro.

**Resumo comparativo final (melhor configuração de cada modelo no teste):**

| Modelo | Melhor configuração no teste | Test KS | Destaque |
|--------|------------------------------|---------|----------|
| MITRA | Baseline natural | **0,557** | Melhor KS; protocolo natural > balanceado |
| TabPFN v2 | raw_natural (treino + val) | 0,556 | Melhor calibração (BCE 0,415); sem treino por gradiente |
| TabKAN | Baseline | 0,552 | Maior recall (0,797) |
| KAN | Baseline | 0,549 | Maior AUROC (0,847) e F1 (0,639) |
| STab | Baseline | 0,545 | Melhor com o menor transformer |
| MLP | Baseline | 0,532 | Mais rápida; tuning não ajudou |
| XGBoost | Trial #136 | 0,529 | Único modelo em que o tuning melhorou claramente o teste |
