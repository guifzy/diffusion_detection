**Hiperparâmetros escolhidos na validação interna por origem (folds abertos)**

| Fold | Modelo | Braço | Configuração escolhida | AUROC OOF (treino) |
|---|---|---|---|---|
| HunyuanVideo 1.5 | Regressão logística | Espacial | C=0.1 | 0,918 |
| HunyuanVideo 1.5 | Regressão logística | Espacial + temporal | C=0.1 | 0,941 |
| HunyuanVideo 1.5 | Random Forest | Espacial | max_features=sqrt, min_samples_leaf=1 | 0,900 |
| HunyuanVideo 1.5 | Random Forest | Espacial + temporal | max_features=0.3, min_samples_leaf=1 | 0,977 |
| HunyuanVideo 1.5 | Boosting | Espacial | learning_rate=0.05, max_depth=3 | 0,909 |
| HunyuanVideo 1.5 | Boosting | Espacial + temporal | learning_rate=0.05, max_depth=3 | 0,994 |
| LTX 2.3 | Regressão logística | Espacial | C=1.0 | 0,923 |
| LTX 2.3 | Regressão logística | Espacial + temporal | C=1.0 | 0,931 |
| LTX 2.3 | Random Forest | Espacial | max_features=sqrt, min_samples_leaf=1 | 0,885 |
| LTX 2.3 | Random Forest | Espacial + temporal | max_features=0.3, min_samples_leaf=1 | 0,990 |
| LTX 2.3 | Boosting | Espacial | learning_rate=0.05, max_depth=3 | 0,879 |
| LTX 2.3 | Boosting | Espacial + temporal | learning_rate=0.1, max_depth=3 | 0,997 |
| Wan 2.2 | Regressão logística | Espacial | C=0.1 | 0,918 |
| Wan 2.2 | Regressão logística | Espacial + temporal | C=0.1 | 0,939 |
| Wan 2.2 | Random Forest | Espacial | max_features=sqrt, min_samples_leaf=1 | 0,895 |
| Wan 2.2 | Random Forest | Espacial + temporal | max_features=0.3, min_samples_leaf=1 | 0,998 |
| Wan 2.2 | Boosting | Espacial | learning_rate=0.1, max_depth=3 | 0,893 |
| Wan 2.2 | Boosting | Espacial + temporal | learning_rate=0.05, max_depth=3 | 0,998 |
