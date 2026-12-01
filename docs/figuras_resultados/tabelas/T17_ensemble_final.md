**Ensemble final e membros nos 7 folds (braço combinado; pós-hoc)**

| Fold | Modelo | AUROC | TPR (p ≥ 0,5) | TNR (p < 0,5) | Brier | Reais | Falsos |
|---|---|---|---|---|---|---|---|
| HunyuanVideo 1.5 | Ridge | 0,843 | 0,623 | 0,842 | 0,213 | 57 | 114 |
| HunyuanVideo 1.5 | Random Forest | 0,949 | 0,851 | 0,860 | 0,113 | 57 | 114 |
| HunyuanVideo 1.5 | Boosting | 0,976 | 0,930 | 0,930 | 0,060 | 57 | 114 |
| HunyuanVideo 1.5 | Ensemble final | 0,970 | 0,877 | 0,930 | 0,090 | 57 | 114 |
| LTX 2.3 | Ridge | 0,871 | 0,737 | 0,825 | 0,160 | 57 | 114 |
| LTX 2.3 | Random Forest | 0,964 | 0,868 | 0,947 | 0,086 | 57 | 114 |
| LTX 2.3 | Boosting | 0,978 | 0,921 | 0,965 | 0,059 | 57 | 114 |
| LTX 2.3 | Ensemble final | 0,985 | 0,877 | 0,982 | 0,073 | 57 | 114 |
| Wan 2.2 | Ridge | 0,839 | 0,623 | 0,842 | 0,213 | 57 | 114 |
| Wan 2.2 | Random Forest | 0,661 | 0,018 | 0,947 | 0,664 | 57 | 114 |
| Wan 2.2 | Boosting | 0,855 | 0,009 | 0,930 | 0,652 | 57 | 114 |
| Wan 2.2 | Ensemble final | 0,792 | 0,018 | 0,947 | 0,445 | 57 | 114 |
| Grok Imagine | Ridge | 0,685 | 0,256 | 0,825 | 0,286 | 57 | 43 |
| Grok Imagine | Random Forest | 0,939 | 0,674 | 0,947 | 0,138 | 57 | 43 |
| Grok Imagine | Boosting | 0,953 | 0,837 | 0,965 | 0,085 | 57 | 43 |
| Grok Imagine | Ensemble final | 0,922 | 0,698 | 0,965 | 0,132 | 57 | 43 |
| Kling 3.0 | Ridge | 0,751 | 0,357 | 0,825 | 0,255 | 57 | 42 |
| Kling 3.0 | Random Forest | 0,918 | 0,500 | 0,947 | 0,189 | 57 | 42 |
| Kling 3.0 | Boosting | 0,958 | 0,762 | 0,965 | 0,103 | 57 | 42 |
| Kling 3.0 | Ensemble final | 0,926 | 0,524 | 0,965 | 0,150 | 57 | 42 |
| Veo 3.1 | Ridge | 0,871 | 0,744 | 0,825 | 0,145 | 57 | 43 |
| Veo 3.1 | Random Forest | 0,970 | 0,837 | 0,947 | 0,072 | 57 | 43 |
| Veo 3.1 | Boosting | 0,959 | 0,907 | 0,965 | 0,068 | 57 | 43 |
| Veo 3.1 | Ensemble final | 0,970 | 0,860 | 0,965 | 0,068 | 57 | 43 |
| Wan 2.6 | Ridge | 0,771 | 0,595 | 0,825 | 0,204 | 57 | 42 |
| Wan 2.6 | Random Forest | 0,538 | 0,000 | 0,947 | 0,448 | 57 | 42 |
| Wan 2.6 | Boosting | 0,627 | 0,024 | 0,965 | 0,434 | 57 | 42 |
| Wan 2.6 | Ensemble final | 0,723 | 0,000 | 0,965 | 0,306 | 57 | 42 |
| Média abertas | Ridge | 0,851 | 0,661 | 0,836 | 0,195 |  |  |
| Média abertas | Random Forest | 0,858 | 0,579 | 0,918 | 0,288 |  |  |
| Média abertas | Boosting | 0,936 | 0,620 | 0,942 | 0,257 |  |  |
| Média abertas | Ensemble final | 0,916 | 0,591 | 0,953 | 0,203 |  |  |
| Média comerciais | Ridge | 0,769 | 0,488 | 0,825 | 0,222 |  |  |
| Média comerciais | Random Forest | 0,841 | 0,503 | 0,947 | 0,212 |  |  |
| Média comerciais | Boosting | 0,874 | 0,632 | 0,965 | 0,172 |  |  |
| Média comerciais | Ensemble final | 0,885 | 0,520 | 0,965 | 0,164 |  |  |
