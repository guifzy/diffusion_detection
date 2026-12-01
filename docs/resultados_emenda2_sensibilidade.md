# Resultados da Emenda 2: sensibilidade ao classificador (pós-hoc)

Executado uma vez em 01/12/2026, depois do commit `89261a3` (emenda aprovada e script registrado) e do ajuste `b709ad1`. Saídas imutáveis em `data/df26/release_candidate/595b587…/model_sensitivity/` (`metrics.csv`, `arm_deltas.csv`, `confusion.csv`, `thresholds.csv`, `selected_hyperparameters.csv`, `provenance.json`). Ambiente: lock do método + scikit-learn 1.8.0. Mesmos 7 folds, braços, pré-processamento, limiar T-Youden e bootstrap (1.000, semente 26, por origem) da Emenda 1. **O Ridge continua sendo o resultado principal.** Tudo abaixo é descritivo, pós-hoc, sem correção de multiplicidade.

Figuras: F14 (AUROC por fold e modelo) e F15 (Δ por modelo). Tabelas: T10 (macro), T11 (por fold com TPR/TNR), T12 (hiperparâmetros escolhidos), em `docs/figuras_resultados/`.

## 1. AUROC macro e contraste combinado − espacial

| Grupo | Modelo | Espacial | Espacial + temporal | Δ [IC 95%] |
|---|---|---|---|---|
| Abertas | Ridge (primário) | 0,843 | 0,851 | +0,008 [−0,043; +0,055] |
| Abertas | Logística | 0,850 | 0,853 | +0,004 [−0,046; +0,050] |
| Abertas | Random Forest | 0,846 | 0,858 | +0,011 [−0,040; +0,067] |
| Abertas | Boosting | 0,859 | 0,936 | +0,077 [+0,020; +0,130] |
| Comerciais | Ridge | 0,696 | 0,769 | +0,073 [+0,001; +0,144] |
| Comerciais | Logística | 0,657 | 0,763 | +0,107 [+0,035; +0,183] |
| Comerciais | Random Forest | 0,700 | 0,841 | +0,141 [+0,074; +0,214] |
| Comerciais | Boosting | 0,654 | 0,874 | +0,220 [+0,135; +0,297] |

## 2. O que os dados mostram

1. **Modelos lineares e Random Forest concordam nas famílias abertas.** Ridge, logística e RF dão Δ ≈ 0 com IC contendo zero. Para esses três, o resultado "inconclusivo" do primário não depende do classificador.
2. **O boosting no braço combinado é a exceção.** AUROC aberto 0,936 contra 0,859 do espacial (Δ +0,077, IC acima de zero). Nos comerciais, RF e boosting no braço combinado chegam a 0,841 e 0,874, contra 0,769 do Ridge.
3. **O ganho é muito desigual entre famílias** (F14). No braço combinado, RF/boosting ficam entre 0,92 e 0,98 em Hunyuan, LTX, Grok, Kling e Veo, mas caem em **Wan 2.2** (RF 0,661; boosting 0,855) e **Wan 2.6** (RF 0,538; boosting 0,627). O braço espacial não mostra esse padrão: nele os quatro modelos ficam próximos em todas as famílias abertas e Grok/Kling continuam perto do acaso (0,43 a 0,62).
4. **O ponto de operação não acompanha a AUROC.** Com o limiar T-Youden do treino, o boosting combinado tem, nos comerciais, TNR 0,965 e **TPR 0,146** (acurácia balanceada 0,556), apesar de AUROC 0,874. Ou seja, os escores ordenam bem mas o limiar aprendido no OOF do treino (AUROC OOF ≈ 0,99) não transfere. RF combinado: TPR 0,462, TNR 0,947, acurácia balanceada 0,705, a melhor entre os modelos nos comerciais; o MCC dele é 0,420.

## 3. Como ler (e o que não dizer)

- A melhora dos modelos não lineares é compatível com informação temporal explorável de forma não linear, mas o padrão (forte em cinco geradores, fraco nos dois da família Wan) **é uma hipótese, não uma explicação**. Não foi testado se os derivados temporais capturam artefatos faciais ou propriedades de codificação/amostragem do vídeo (taxa de quadros, compressão, reamostragem). Para uma conclusão causal seria preciso um controle de metadados de codificação, que está fora desta emenda.
- Não dizer que o boosting "é o melhor modelo": os resultados são pós-hoc, a escolha de hiperparâmetros usou AUROC OOF que também gera o limiar (otimista), e o primário e a conclusão do artigo continuam os do Ridge.
- Dizer que a ausência de efeito no Ridge **não é universal**: um estimador não linear separa os braços. Isso entra como limitação e trabalho futuro.
- Os mesmos 57 reais reservados aparecem em todos os folds; os ICs não cobrem incerteza de partição.
- Parada antecipada do boosting usa validação aleatória interna (não agrupada por origem); efeito esperado pequeno, declarado.
- Wan 2.6 pode compartilhar arquitetura com Wan 2.2 e Wan 2.2 está no treino dos folds comerciais; ainda assim RF/boosting falham em Wan 2.6, o que reforça que o padrão é específico da família e não simplesmente "novidade".

## 4. Uso nos slides e no artigo

- Slide/seção de resultados: F15 mostra "linear não separa, boosting separa"; F14 mostra a heterogeneidade por gerador. T10 cabe no corpo; T11 e T12 em apêndice.
- Mensagem honesta de uma frase: "o contraste primário inconclusivo se mantém para estimadores lineares e RF; um boosting separa os braços, com ganho concentrado em alguns geradores, e o limiar do treino não transfere para domínios novos."
