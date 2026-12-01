**Calibração dos escores do braço combinado (calibrador ajustado só no treino; pós-hoc)**

| Fold | Modelo | Calibrador | Prevalência de falsos | Prob. média prevista | Brier | Log-loss | ECE (5 faixas) | AUROC | TPR (p ≥ 0,5) | TNR (p < 0,5) |
|---|---|---|---|---|---|---|---|---|---|---|
| HunyuanVideo 1.5 | Ridge (primário) | platt | 0,667 | 0,453 | 0,213 | 0,685 | 0,222 | 0,843 | 0,623 | 0,842 |
| HunyuanVideo 1.5 | Ridge (primário) | isotonic | 0,667 | 0,449 | 0,216 | 0,920 | 0,231 | 0,841 | 0,614 | 0,842 |
| HunyuanVideo 1.5 | Boosting | platt | 0,667 | 0,592 | 0,060 | 0,214 | 0,075 | 0,976 | 0,930 | 0,930 |
| HunyuanVideo 1.5 | Boosting | isotonic | 0,667 | 0,549 | 0,077 | 0,259 | 0,119 | 0,976 | 0,807 | 0,965 |
| LTX 2.3 | Ridge (primário) | platt | 0,667 | 0,526 | 0,160 | 0,530 | 0,149 | 0,871 | 0,737 | 0,825 |
| LTX 2.3 | Ridge (primário) | isotonic | 0,667 | 0,535 | 0,166 | 0,590 | 0,140 | 0,864 | 0,737 | 0,825 |
| LTX 2.3 | Boosting | platt | 0,667 | 0,554 | 0,059 | 0,291 | 0,113 | 0,978 | 0,921 | 0,965 |
| LTX 2.3 | Boosting | isotonic | 0,667 | 0,430 | 0,140 | 0,418 | 0,236 | 0,980 | 0,711 | 0,982 |
| Wan 2.2 | Ridge (primário) | platt | 0,667 | 0,445 | 0,213 | 0,626 | 0,222 | 0,839 | 0,623 | 0,842 |
| Wan 2.2 | Ridge (primário) | isotonic | 0,667 | 0,461 | 0,217 | 0,646 | 0,206 | 0,840 | 0,500 | 0,860 |
| Wan 2.2 | Boosting | platt | 0,667 | 0,047 | 0,652 | 3,615 | 0,620 | 0,855 | 0,009 | 0,930 |
| Wan 2.2 | Boosting | isotonic | 0,667 | 0,060 | 0,623 | 2,934 | 0,607 | 0,820 | 0,009 | 0,930 |
| Grok Imagine | Ridge (primário) | platt | 0,430 | 0,265 | 0,286 | 0,928 | 0,244 | 0,685 | 0,256 | 0,825 |
| Grok Imagine | Ridge (primário) | isotonic | 0,430 | 0,266 | 0,280 | 1,073 | 0,243 | 0,694 | 0,233 | 0,860 |
| Grok Imagine | Boosting | platt | 0,430 | 0,336 | 0,085 | 0,451 | 0,094 | 0,953 | 0,837 | 0,965 |
| Grok Imagine | Boosting | isotonic | 0,430 | 0,221 | 0,149 | 0,444 | 0,209 | 0,954 | 0,581 | 0,965 |
| Kling 3.0 | Ridge (primário) | platt | 0,424 | 0,291 | 0,255 | 0,742 | 0,226 | 0,751 | 0,357 | 0,825 |
| Kling 3.0 | Ridge (primário) | isotonic | 0,424 | 0,297 | 0,245 | 0,821 | 0,230 | 0,759 | 0,310 | 0,860 |
| Kling 3.0 | Boosting | platt | 0,424 | 0,302 | 0,103 | 0,344 | 0,122 | 0,958 | 0,762 | 0,965 |
| Kling 3.0 | Boosting | isotonic | 0,424 | 0,180 | 0,196 | 0,576 | 0,244 | 0,945 | 0,429 | 0,965 |
| Veo 3.1 | Ridge (primário) | platt | 0,430 | 0,409 | 0,145 | 0,463 | 0,072 | 0,871 | 0,744 | 0,825 |
| Veo 3.1 | Ridge (primário) | isotonic | 0,430 | 0,411 | 0,142 | 0,554 | 0,074 | 0,874 | 0,721 | 0,860 |
| Veo 3.1 | Boosting | platt | 0,430 | 0,350 | 0,068 | 0,299 | 0,080 | 0,959 | 0,907 | 0,965 |
| Veo 3.1 | Boosting | isotonic | 0,430 | 0,221 | 0,148 | 0,434 | 0,209 | 0,957 | 0,628 | 0,965 |
| Wan 2.6 | Ridge (primário) | platt | 0,424 | 0,361 | 0,204 | 0,769 | 0,131 | 0,771 | 0,595 | 0,825 |
| Wan 2.6 | Ridge (primário) | isotonic | 0,424 | 0,365 | 0,200 | 1,047 | 0,117 | 0,774 | 0,595 | 0,860 |
| Wan 2.6 | Boosting | platt | 0,424 | 0,031 | 0,434 | 4,790 | 0,393 | 0,627 | 0,024 | 0,965 |
| Wan 2.6 | Boosting | isotonic | 0,424 | 0,033 | 0,412 | 3,421 | 0,392 | 0,627 | 0,000 | 0,965 |
