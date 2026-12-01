# Relatório da EDA DF26 revisada

> **Status em 01/12/2026: documento histórico.** O método foi congelado (`595b587`), pontuado em 01/12/2026 e complementado pelas Emendas 1 e 2. O texto abaixo preserva o que era verdade na data em que foi escrito; afirmações como "não congelado" ou "ainda não executado" valem só para essa data. **Fonte de verdade atual:** [consolidado_projeto.md](consolidado_projeto.md).

## Estado do processamento

O alvo `df26_validate_data_contracts` terminou com código 0. O relatório `data/reports/pipeline_latest_df26.json` registra `status=passed` e nenhum erro bloqueante. Isso confirma contratos de dados e execução, não a validade científica de cada hipótese.

| Conjunto | Vídeos | Linhas | Colunas |
|---|---:|---:|---:|
| Gold regional | 2.691 | 22.502 | 649 |
| Gold de treino | 1.897 | 15.538 | 649 |

As 649 colunas incluem 285 descritores espaciais, 324 derivados temporais e 40 campos de controle. O conjunto regional contém 271 vídeos reais e 2.420 sintéticos; entre estes, 1.626 são open-weight e 794 comerciais. Os comerciais permanecem fora dos baselines. A Gold regional preserva duas linhas marcadas `review`, enquanto a Gold de treino contém somente linhas elegíveis.

## Revisões metodológicas

A primeira execução exploratória separava IDs de vídeo, mas permitia que versões da mesma origem estivessem em treino e teste. Ela foi substituída pelo protocolo `source_disjoint_v2`, que combina retenção de família de gerador com retenção de origem (`cenário/clip_id`). As AUCs da primeira execução não devem ser usadas na apresentação ou no artigo.

Também foram corrigidos o denominador das taxas de outliers, que agora exclui nulos, e a comparação de distribuições, que agora usa ECDFs da mesma região com escalas comuns. A correlação passa a usar uma observação por vídeo. A seleção de atributos do baseline e o pré-processamento são ajustados somente no treino, independentemente do perfil descritivo calculado para toda a Gold.

## Qualidade e redundância

- Nenhum dos 609 sinais é constante globalmente; isso não implica variabilidade em todas as regiões.
- Nenhum sinal supera 50% de nulos no conjunto global. A mediana de nulos dos derivados temporais de várias famílias é aproximadamente 13,84%; na FFT temporal, aproximadamente 26,17%.
- Há 327 pares com correlação de Spearman absoluta de pelo menos 0,9 na representação agregada por vídeo. O número corresponde a pares, não a 327 atributos que devam ser eliminados.
- Outliers são identificados por limites de 1,5 IQR e 3 IQR, com taxas por sinal, classe e região. São candidatos à auditoria; não foram removidos automaticamente.
- A separação descritiva é heterogênea por família e região. LBP e FFT na região da boca figuram entre os exemplos com maior separação univariada, mas a escolha desses exemplos na própria EDA não valida desempenho fora da amostra.

## Ablação LOGOS com origens disjuntas

Cada fold possui 214 origens de treino e 57 de teste. O treino contém 214 vídeos reais e 856 sintéticos das outras duas famílias; o teste contém 57 reais e 114 sintéticos da família retida. Não há sobreposição de chaves `cenário/clip_id`. São as mesmas origens de teste nos três folds.

O vetor por vídeo usa mediana dentro do tipo de região e depois entre tipos. O baseline ridge tem penalidade fixa 1, ponderação equilibrada entre classes, imputação e escala ajustadas no treino. Não houve busca de hiperparâmetros. A unidade de reamostragem para os intervalos é a origem do clipe, preservando dependência entre real e derivados.

| Gerador retido | AUC espacial | AUC temporal | AUC combinada | IC 95% combinada | Delta combinado − espacial | IC 95% do delta |
|---|---:|---:|---:|---|---:|---|
| HunyuanVideo 1.5 | 0,693 | 0,672 | 0,757 | [0,694; 0,818] | +0,064 | [+0,011; +0,116] |
| LTX 2.3 | 0,807 | 0,775 | 0,827 | [0,765; 0,887] | +0,020 | [−0,029; +0,075] |
| Wan 2.2 | 0,765 | 0,604 | 0,726 | [0,662; 0,794] | −0,039 | [−0,096; +0,022] |

A contribuição temporal não é uniforme. O intervalo do ganho permanece acima de zero em Hunyuan nesta execução, enquanto LTX e Wan incluem zero. Os intervalos usam 500 reamostragens pareadas e não incorporam variação de uma nova amostra de treinamento nem correção por comparações múltiplas. Esses resultados justificam continuar a investigação; não sustentam um ganho universal da temporalidade.

As ablações por família também são heterogêneas. Algumas famílias isoladas têm AUC próxima de 0,5 neste baseline, mesmo quando possuem fundamento como descritores. Isso não autoriza sua remoção automática: complementaridade, redundância e confundidores precisam ser avaliados dentro do treino, com validação independente.

## Evidência visual

Foram gerados dois pares por família open-weight, com o mesmo cenário e `clip_id`. Os painéis incluem RGB, magnitude Sobel, Laplaciano absoluto, LBP uniforme, resíduo bilateral, FFT espacial com janela de Hann e diferença entre frames. O lado máximo é 640 px; a escala de cor é comum ao par. Os CSVs de proveniência registram os vídeos e frames efetivamente utilizados.

Os mapas são representações dos operadores, não mapas de probabilidade de falsificação. A FFT visual usa o frame inteiro e não deve ser confundida com a FFT dos patches da extração. A diferença entre frames não realiza compensação de movimento e não equivale às derivadas dos descritores usadas na Gold. Os exemplos foram selecionados pela ordem do manifesto, sem busca pelos casos visualmente mais favoráveis.

## Limites e próximos passos

1. Preservar os folds avaliados como evidência exploratória; criar validação dentro das origens de treino para seleção de atributos, modelos e hiperparâmetros.
2. Auditar agrupamento por pessoa, canal e vídeo-fonte. A independência atual é por cenário/clip_id, não por identidade.
3. Investigar os nulos temporais e a influência de FPS efetivo, gaps, duração, resolução, compressão e rastreamento.
4. Comparar representação regional explícita e agregação de predições por vídeo com a mediana global usada neste baseline.
5. Comparar baselines lineares e não lineares sem selecionar atributos pelo desempenho nos geradores de teste.
6. Manter os comerciais reservados até congelar seleção, modelo e limiar; avaliar calibração e métricas operacionais posteriormente.

Os CSVs e PNGs completos estão em `data/reports/df26_eda/`; `summary.json` registra a versão da análise e hashes do código e do manifesto de splits. O roteiro de reprodução está em [df26_eda.md](df26_eda.md).
