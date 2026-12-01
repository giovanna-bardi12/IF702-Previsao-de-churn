# IF702-Previsao-de-churn

## STab: teste com checkpoint do W&B, sem banco do Optuna

Com o ambiente Python do projeto ativado, coloque o `config.yaml` do run e
seu `best_ks.pth` em `stab/checkpoint/`. O `.pth` é um arquivo; se o gerenciador
de arquivos o abrir como um ZIP, preserve o arquivo original ao baixar.

Para um ambiente dedicado ao teste em CPU, as dependências necessárias são:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install pandas scikit-learn matplotlib optuna wandb PyYAML
```

Na raiz do repositório, gere os dados processados e avalie o checkpoint:

```bash
python -m src.prepare_data
python stab/stab_test.py --config stab/checkpoint/config.yaml --weights stab/checkpoint/best_ks.pth --trial-number 132 --checkpoint ks --wandb-mode disabled
```

O número `132` identifica a trial já escolhida por KS de validação no W&B;
o modo direto não faz uma nova seleção de trials. Os pesos e a configuração
devem vir do mesmo run. O processamento usa a divisão com seed 42 e a
variação `missing_encode_normalize`, como no treinamento.

As métricas são salvas em `stab/test_results/stab_trial_132_test_metrics_ks.csv`
e a matriz de confusão em `stab/test_results/confusion_matrix_trial_132_ks.png`.
O `config.yaml` não contém o KS de validação, então esse campo fica vazio no
CSV. `--wandb-mode disabled` salva os resultados localmente; use `online`
para enviá-los ao W&B com sua conta autenticada.

Os modos existentes continuam disponíveis: `--baseline` ou `--top-k 1
--checkpoint ks` (este último exige o banco e os checkpoints do treinamento).

## MITRA (Amazon / AutoGluon)

MITRA is integrated through AutoGluon's official tabular implementation. It
uses MITRA's pretrained weights and supports zero-shot inference and optional
fine-tuning; the Optuna search compares zero-shot runs with several fine-tuning
step counts. The first run may need internet access to download the pretrained
checkpoint from Hugging Face.

```bash
pip install -r requirements.txt
python -m mitra.mitra_train_baseline
python -m mitra.mitra_test --baseline
python -m mitra.mitra_train
python -m mitra.mitra_test --top-k 5
```

Training logs validation metrics and confusion matrices to W&B. Optuna trial
predictors are saved with model artifacts and tracked in the local SQLite
study under `mitra/`. Test metrics and confusion matrix images are written to
`mitra/test_results/` and logged to W&B.
