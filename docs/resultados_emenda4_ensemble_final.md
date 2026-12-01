# Resultados da Emenda 4: ensemble final (pós-hoc)

Emenda: `docs/emenda_modelo_final_ensemble.md` (registrada em `8fda7c2` antes da avaliação). Saída em `data/df26/release_candidate/ba4934054c01ce9df3739938526fa0f699dbc336/final_model_eval/`. Figura F20 e tabela T17 em `docs/figuras_resultados/`. **Rótulo: pós-hoc.** O Ridge segue como resultado principal.

## Modelo
Média das probabilidades de "Fake" de Ridge, Random Forest e boosting (braço combinado), cada um calibrado por Platt no OOF do treino. Artefato final `artifacts/final_ensemble_v1/` (treinado em 271 reais e 1.626 falsos de Hunyuan, LTX e Wan 2.2).

## AUROC por fold (7 folds, leave-one-generator-out)

| Fold | Ridge | Random Forest | Boosting | Ensemble |
|---|---:|---:|---:|---:|
| Hunyuan 1.5 | 0,843 | 0,949 | 0,976 | 0,970 |
| LTX 2.3 | 0,871 | 0,964 | 0,978 | 0,985 |
| Wan 2.2 | 0,839 | 0,661 | 0,855 | 0,792 |
| Grok Imagine | 0,685 | 0,939 | 0,953 | 0,922 |
| Kling 3.0 | 0,751 | 0,918 | 0,958 | 0,926 |
| Veo 3.1 | 0,871 | 0,970 | 0,959 | 0,970 |
| Wan 2.6 | 0,771 | 0,538 | 0,627 | 0,723 |
| **Média abertas** | 0,851 | 0,858 | **0,936** | 0,916 |
| **Média comerciais** | 0,769 | 0,841 | 0,874 | **0,885** |

## Leitura
- O ensemble supera o Ridge em quase todos os folds, mas não o melhor membro nas abertas (boosting 0,936 contra 0,916). Nos comerciais o ganho sobre o boosting (0,885 contra 0,874) é pequeno e sem IC: não conclusivo.
- Nos folds Wan (16 e 30 fps) o ensemble não resolve: 0,792 e 0,723. Em p = 0,5 o TPR cai a 0,02 e 0,00; o TNR fica em 0,93 a 0,98 em todos os folds. O limiar não transfere.
- O ensemble herda a dependência de codificação vista na Emenda 3. O AUROC interno do artefato (0,993) não mede generalização entre geradores.

## Modelo servido (demonstração)
Galeria pré-computada (escore de Fake): reais 0,04 e 0,001; Hunyuan e Wan 2.2 (vistos) 0,94; Veo 0,98; Grok 0,78; **Kling 0,38 e Wan 2.6 0,03 (erros)**. O escore não é uma probabilidade confiável de autenticidade. Execução: `serving/README.md`.
