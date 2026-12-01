# Emenda 1 ao protocolo congelado: métricas secundárias e regra de limiar

**Status: APROVADA pelo autor em 01/12/2026** (itens da seção 11), registrada no `final_release.json` com o hash deste arquivo e do script `methodology/secondary_metrics.py`. Vale para a pontuação ainda **não executada** de `final_candidate score`. Não altera `methodology/protocol.json`, o endpoint primário, os braços, a janela, as partições nem o estimador. Protocolo-base: `forensic_tabular_candidate_2026_11_15`, liberado no commit `595b587`.

## 1. Escopo e princípios

- O endpoint **primário** continua sendo ΔAUROC (combined − spatial), média não ponderada nas três famílias abertas, IC bootstrap por origem. Esta emenda só acrescenta **métricas secundárias, descritivas e pré-especificadas**. Nenhuma delas é endpoint de decisão, nenhuma é testada formalmente e nenhuma altera a conclusão do primário.
- Hoje o protocolo diz `deployment_threshold: not_selected_no_operational_accuracy_claim`. Esta emenda o substitui por uma regra **fixa, calculada só com dados de treino do fold**, para que as métricas de limiar possam ser reportadas sem alegar acurácia operacional.
- Os escores do Ridge **não são probabilidades**. Por isso **Brier, ECE e curvas de confiabilidade não são reportados** nesta versão (seção 6).
- Nada é escolhido, ajustado ou filtrado com escores dos reais reservados, dos falsos reservados ou dos comerciais.

## 2. Regra do limiar

Um limiar por **fold × braço** (spatial e combined separadamente), definido assim:

1. **Escores de treino fora da dobra (OOF).** Na população de treino do fold, particionar por origem nas 3 dobras internas já definidas (`SHA256("robust-inner:26:" + source_key)`, 8 bytes, módulo 3). Para cada dobra interna, ajustar o pré-processamento e o Ridge (mesmos parâmetros do protocolo) nas outras duas e pontuar a dobra deixada de fora. Escores no próprio treino do modelo final **não** são usados, porque são otimistas.
2. **Candidatos.** Pontos médios entre escores OOF distintos consecutivos, mais um valor acima do máximo.
3. **Limiar primário (T-Youden).** O candidato que maximiza J = TPR − FPR nos escores OOF (Fake positivo). Empate: o de menor FPR e, persistindo, o de maior valor.
4. **Limiar secundário (T-FPR5).** O menor candidato cujo FPR nos reais OOF seja ≤ 0,05 (maximiza o TPR sob essa restrição).
5. **Regra de decisão.** `escore ≥ limiar` ⇒ Fake. O limiar é então **congelado e aplicado, sem alteração**, aos escores do fold. O modelo usado para pontuar o reservado é o ajustado em todo o treino do fold (o do endpoint primário).
6. Nos folds comerciais, o limiar vem do OOF do treino com as três famílias abertas e é só aplicado aos comerciais (evaluation-only).
7. Os limiares, o tamanho do treino OOF e o FPR/TPR OOF correspondentes são publicados por fold e braço.

**Proibido:** escolher, retocar ou re-estimar o limiar com dados reservados ou comerciais; reutilizar um limiar entre versões do método; reportar um limiar como "operacional".

## 3. Métricas

Positivo = Fake. Todas calculadas por **fold × braço**, em vídeos pontuados.

### 3.1. Independentes de limiar

| Métrica | Definição | Observação |
|---|---|---|
| AUROC | Já definida no protocolo (empates valem 0,5) | Primária no contraste combined − spatial |
| AUPRC (AP) | Precisão média da curva precisão–recall | Reportar junto a **prevalência de falsos** do fold (linha de base). Em fold aberto, 114/171 ≈ 0,67; em comercial, 42 ou 43 em 99/100 ≈ 0,42–0,43 |
| EER | Ponto em que FPR = FNR, por interpolação linear da ROC | Descritivo, exigido pela ficha do DF26. O limiar do EER **não** é reutilizado |
| pAUC | Área sob a ROC para FPR ≤ 0,10, padronizada (McClish, escala 0,5–1) | Compatível com a baixa resolução de FPR (seção 5) |

### 3.2. Dependentes de limiar (limiar T-Youden; T-FPR5 como sensibilidade)

Matriz de confusão (VP, FP, VN, FN) e:

- TPR (sensibilidade/recall), TNR (especificidade), FPR, FNR
- precisão (VPP) e VPN
- F1 (classe Fake)
- **acurácia balanceada** = (TPR + TNR)/2
- **MCC** (Matthews)
- acurácia simples **somente em apêndice**, com a linha de base trivial (classe majoritária) ao lado
- TPR@FPR 5% e 10%: o maior TPR entre limiares com FPR ≤ alvo, **sem interpolação** (conservador)
- HTER = (FPR + FNR)/2 no limiar transferido do treino (para comparar com o EER, que usa limiar oráculo)

## 4. Agregação, abstenções e incerteza

- **Por fold** é a unidade principal. **Macro:** média não ponderada sobre as 3 famílias abertas e, separadamente, sobre as 4 comerciais. **Não** somar matrizes de confusão entre folds: os 57 reais reservados se repetem em todos, então a soma contaria os mesmos reais várias vezes.
- **Abstenções** (vídeo planejado sem escore, por exemplo sem rosto): ficam fora das métricas pontuadas, mas o número de abstenções e a cobertura (`pontuados/planejados`) são publicados ao lado de cada tabela. Sensibilidade pior-caso: repetir as métricas de limiar contando cada abstenção como erro da sua classe (real abstido = FP; falso abstido = FN). Abstenção nunca vale zero nem é imputada.
- **IC:** percentil 95%, 1.000 reamostragens de **origens** com a semente 26, a mesma reamostragem para os dois braços e para as famílias (como no endpoint primário). Limiares **não** são reestimados nas réplicas, então o IC é condicional aos modelos e limiares ajustados. Réplicas sem ambas as classes são descartadas e contadas.
- **Contrastes entre braços** nas métricas secundárias (por exemplo Δ pAUC, Δ balanced accuracy) são **descritivos**, com o mesmo IC pareado. Sem valores-p, sem correção de multiplicidade e sem alegar significância.
- **Multiplicidade:** o confirmatório continua sendo só o ΔAUROC primário. Tudo o mais é exploratório.

## 5. Limites de resolução (declarar no artigo)

Com 57 reais reservados, o FPR só assume múltiplos de 1/57 ≈ 1,75%. **TPR@FPR 0,1% é inviável** e fica fora. FPR 5% ≈ 2,85 reais, então o ponto de operação real é 2/57 (3,5%) ou 3/57 (5,3%); o EER e o pAUC têm a mesma granularidade. Os números de falsos por fold (114 aberto; 42–43 comercial) limitam o TPR em passos de ~0,9% e ~2,3%. Os ICs devem ser lidos com isso em mente.

## 6. O que fica fora desta versão

- **Calibração** (Brier, ECE, curva de confiabilidade, Cllr): exigiria um conjunto separado de calibração e produzir probabilidades. Fica como **extensão futura exploratória**, em nova versão do método. Reportar essas métricas sobre os escores do Ridge atual é **[PROIBIDO]**.
- Limiar único para uso real, acurácia "operacional" e qualquer alegação de implantação.
- Comparação formal de significância entre métricas secundárias.

## 7. Resultados comerciais

Mesmas métricas, **por gerador** (Grok, Kling, Veo, Wan 2.6) e separadas do endpoint primário. O limiar é o do treino com abertas. Uma queda de TPR/TNR sob esse limiar é leitura de **deslocamento de limiar entre domínios**, que a AUROC não mostra, e deve ser reportada como tal. Wan 2.6 pode compartilhar arquitetura com Wan 2.2; não tratar como domínio totalmente novo.

## 8. Controle Q (só disponibilidade)

O mesmo conjunto de métricas é calculado para o controle Q (disponibilidade de regiões/descritores), com o mesmo procedimento de OOF e limiar, para que a comparação seja justa. Reportar o resultado de Q junto aos principais.

## 9. Fundamentação (literatura)

- DF26 (Shykula et al.): AUROC primária, EER complementar.
- VidAudit (Cakiroglu et al., 2026): AUC isolada pode enganar; reportar recall em ponto operacional baixo e calibração.
- SynthForensics e Human Action CLIPs: leave-generator-out com queda de AUC por gerador não visto.
- CoCoVideo: acurácia e F1 divergem sob desbalanceamento (aqui os falsos são ~90% do total no desenvolvimento), daí balanced accuracy e MCC.
- Estudo de áudio sobre EER e transferência de limiar (arXiv 2606.21584): EER usa limiar oráculo; reportar HTER com limiar transferido.
- Pontos já citados no registro metodológico: escores Ridge não são probabilidades; macro-AUROC, balanced accuracy, AUPRC, TPR@FPR, Brier e ECE estavam como "planejadas, não implementadas" (esta emenda define as quatro primeiras e adia as duas últimas).

Conferir os números e a redação nas fontes primárias antes de citar.

## 10. Implementação e restrições do executor

Verificado em `src/data_engineering/final_candidate.py` (`release_id`):

1. `materialize` e `score` exigem **worktree totalmente limpa** (`git status --porcelain` vazio, inclusive arquivos não rastreados).
2. O HEAD precisa ser **o último commit que tocou `methodology/final_release.json`**. Qualquer commit posterior (inclusive só de documentação) invalida a liberação.
3. O mapa `sha256` do marcador deve coincidir **exatamente** com os 9 caminhos fixos no código. Não dá para acrescentar esta emenda a esse mapa sem editar o código.
4. A chave de cache das execuções inclui o hash de todos os `src/**/*.py`. Editar o código fonte invalida checkpoints (refazer ~9 h de materialização).

Consequências:

- **Não implementar em `src/`.** As métricas e o limiar OOF devem ser calculados por um script **fora de `src/`** (por exemplo em `eda/` ou `methodology/`), que importa o pré-processador e o Ridge existentes e lê `results/predictions.csv` e o Gold exportado. Isso não altera a chave nem os checkpoints.
- Como o `score` exige HEAD = commit do marcador, a emenda e o script entram por uma **nova liberação**: um commit que inclua a emenda, o script e uma atualização do `final_release.json` (por exemplo o campo `amendments` com o SHA-256 desta emenda e a data), de modo que HEAD volte a ser o último commit a tocar o marcador. Isso reaprova a liberação e exige o seu aval.
- A alternativa, sem nova liberação, é rodar `score` com a árvore limpa (documentação fora do repositório) e só depois commitar a emenda e o script. Nesse caso a regra do limiar não fica registrada em commit **antes** do `score` e perde valor como pré-especificação. **Recomendação:** a nova liberação.

## 11. Aprovação e registro

| Item | Decisão |
|---|---|
| Limiar primário T-Youden e secundário T-FPR5 (OOF interno por origem) | aprovado, 01/12/2026 |
| Conjunto de métricas das seções 3.1 e 3.2 | aprovado, 01/12/2026 |
| Adiar calibração (Brier/ECE) | aprovado, 01/12/2026 |
| Via de registro: nova liberação com commit antes do `score` | aprovada, 01/12/2026 |

**Implementação.** `methodology/secondary_metrics.py` (fora de `src/`), com testes em `tests/research/test_secondary_metrics.py`. Ele só roda com a liberação válida (`release_id`) e recusa executar se o hash desta emenda ou do próprio script divergir do registrado em `final_release.json` (campo `amendments`). Fluxo depois do `score`:

1. Recalcula os escores spatial/combined de cada fold e **aborta** se divergirem de `results/predictions.csv` (rtol 1e-9).
2. Calcula o limiar de cada fold e braço só no treino (OOF interno, seção 2) e o controle Q (seção 8).
3. Aplica os limiares congelados aos reservados e comerciais e publica, de forma imutável, `secondary_metrics/` (`metrics.csv`, `arm_deltas.csv`, `confusion.csv`, `thresholds.csv`, `provenance.json`) ao lado de `results/`.

**Limiar do Q:** o braço Q usa só as 5 frações de disponibilidade por tipo regional; seus limiares seguem a mesma regra.
