# Execucao da robustez DF26

> **Status em 01/12/2026: documento histórico.** O método foi congelado (`595b587`), pontuado em 01/12/2026 e complementado pelas Emendas 1 e 2. O texto abaixo preserva o que era verdade na data em que foi escrito; afirmações como "não congelado" ou "ainda não executado" valem só para essa data. **Fonte de verdade atual:** [consolidado_projeto.md](consolidado_projeto.md).

Data: 4 de novembro de 2026. Politica: `robust_candidate_v1`.

Atualizacao posterior: a [auditoria de congelamento](relatorio_auditoria_congelamento_df26.md)
registra os novos controles de cobertura e as falhas de ROI/IDs encontradas.
Este relatorio preserva os resultados da execucao anterior.

## Entrega executada

A Silver por frame foi reutilizada para construir uma candidata separada.
Nao houve download, nova execucao de MediaPipe nem reextracao dos descritores.
Os 2.691 checkpoints foram reaproveitados na verificacao de retomada.
A consolidacao usa lotes pequenos DuckDB e uniao Arrow, evitando carregar
metadados de milhares de Parquets largos simultaneamente em memoria.

| Artefato | Videos | Linhas | Colunas |
| --- | ---: | ---: | ---: |
| Gold regional candidata | 2.691 | 22.502 | 649 |
| Gold candidata apta a treinamento | 1.897 | 15.538 | 649 |

As 649 colunas preservam 285 descritores espaciais, 324 temporais e 40 campos
de controle. A candidata usa mediana espacial, mediana absoluta da primeira
derivada e mediana absoluta da segunda derivada. A projecao B2 mantem desvios
com as mesmas regras de suporte, para comparacao.

Os contratos passaram: nenhuma chave video/regiao duplicada, nenhum infinito,
nenhum temporal preenchido sem suporte, nenhuma linha comercial ou inelegivel
no treinamento e nenhuma inconsistência nas contagens da auditoria.
O hash da Gold original permaneceu inalterado.

## Mudancas implementadas

1. Assinaturas distintas de entrada Silver, agregacao espacial, temporal e
   projecao Gold na trilha candidata. Mudancas temporais nao invalidam seus
   checkpoints espaciais. O pipeline legado e seu cache foram preservados.
2. Auditoria por video/regiao/descritor com observacoes validas, denominadores,
   cobertura do video e do intervalo observado, zeros validos, fallback e
   extremos. Motivos nao recuperaveis permanecem desconhecidos.
3. Derivadas somente sobre pares/triplas observados e admissiveis, sem
   conectar nulos ou pular posicoes ausentes do plano. Duplicatas temporais,
   mudancas conhecidas de track/origem e intervalos invalidos interrompem os
   operadores. Cortes nao anotados nao sao detectados por essa regra.
4. Suporte minimo de seis valores de cada ordem, limite de gap de 1,5 vez o
   intervalo planejado e ausencia como NaN quando o resumo nao pode ser
   estimado. Esses parametros sao escolhas operacionais, nao limites universais.
5. Transformador ajustado somente no treino: cobertura minima 60%, remocao
   de colunas constantes/indefinidas, imputacao pela mediana e escala por IQR.
   Transformacoes e coeficientes sao persistidos e sua reaplicacao foi testada.

## Outliers: parecer e tratamento

Foi adotada a sugestao de flags, preservando os valores. A auditoria gera
`outlier_flags.parquet`, com video, frame, regiao, descritor, valor original,
flag de 1,5 IQR, flag de 3 IQR e indicacao de IQR degenerado. A regra local e
calculada dentro de video/regiao, sem usar classe para definir o limite.

Nos videos elegiveis existem 77.803.813 medicoes finitas dos sinais auditados;
3.352.696 receberam flag de outlier local, aproximadamente 4,31%, e
1.207.983 ultrapassaram 3 IQR, aproximadamente 1,55%. Essas ocorrencias nao sao
quantidades de frames ou videos defeituosos: um frame pode conter varios sinais
sinalizados. Uma flag tampouco identifica causa fisica ou prova falsificacao.

Com IQR zero, uma desviacao pode receber flag mesmo em uma serie quase
constante; `degenerate_iqr` permite separar esses casos. Nao interpretar esses
pontos automaticamente como erros graves. A mediana reduz sensibilidade a
picos, mas tambem pode perder eventos raros relevantes, motivo para conservar
os valores e os comparadores por desvio.

As flags nao entram no detector principal. A validacao tambem registra flags
de extremos com limites aprendidos somente no treino. A limitacao final dos
atributos escalados a [-10,10] e uma politica separada, comparada com um braco
sem limitacao. Nenhum video foi excluido por apresentar outliers.

## Cobertura temporal: principal pendencia antes do congelamento

Na Gold apta a treino, a media de ausencia dos atributos temporais por linha
regional e 28,32%. Ha 3.958 linhas sem qualquer atributo temporal disponivel
entre as 15.538 linhas aptas; 3.652 dessas linhas possuem menos de oito frames.
Isso corresponde a aproximadamente 92,3% das linhas sem temporalidade,
associadas a tracks curtos, sem demonstrar uma causa unica para todas elas.

As linhas sem temporalidade incluem 584 reais e 3.374 sinteticas, com
medianas de tres e dois frames, respectivamente. Todos os 1.897 videos
possuem alguma temporalidade em pelo menos uma regiao. Essa disponibilidade
nao garante representacao temporal adequada de rosto, boca ou olhos.

| Tipo de regiao | Ausencia temporal media |
| --- | ---: |
| Boca | 26,55% |
| Corpo | 33,45% |
| Fundo | 8,49% |
| Olhos | 26,40% |
| Rosto completo | 34,76% |

A cobertura do fundo e maior. Como o baseline agrega por mediana entre tipos
regionais disponiveis, precisamos auditar se a vantagem temporal permanece
quando a cobertura facial e controlada. Nao reduzir o suporte apenas para
obter mais numeros preenchidos, nem ocultar esse problema com imputacao.

## Comparacao interna executada

Foi mantido o Ridge com penalidade fixa 1, sem busca de hiperparametros.
Para cada familia externa excluida, as outras familias e as 214 origens de
desenvolvimento foram divididas em tres folds internos por origem. Cada
observacao recebe uma predicao fora de seu fold de treinamento.

**A familia da primeira coluna foi excluida, nao foi o conjunto de teste
dessas AUCs. Estes resultados nao sao benchmark LOGOS externo.** Os comerciais
e as 57 origens externas reservadas nao foram pontuados nesta execucao.

| Familia excluida do desenvolvimento | B0 historico | B1 espacial mediano | B2 desvios corrigidos | B3 magnitudes robustas |
| --- | ---: | ---: | ---: | ---: |
| HunyuanVideo 1.5 | 0,863 | 0,846 | 0,871 | 0,897 |
| LTX 2.3 | 0,844 | 0,824 | 0,851 | 0,867 |
| Wan 2.2 | 0,882 | 0,857 | 0,903 | 0,917 |

O contraste principal e B3 menos B1, que acrescenta a representacao temporal
robusta ao mesmo espacial mediano. B0 difere tambem no pre-processamento e
nao isola sozinho o efeito da troca de resumos.

| Familia excluida | Delta B3 - B1 | IC 95% pareado por origem |
| --- | ---: | --- |
| HunyuanVideo 1.5 | +0,051 | [+0,030; +0,074] |
| LTX 2.3 | +0,043 | [+0,018; +0,069] |
| Wan 2.2 | +0,060 | [+0,038; +0,083] |

Os intervalos usam 500 reamostragens de origens e sao condicionais aos modelos
internos ajustados. Nao incorporam todas as escolhas exploratorias ou a
variacao de novo treinamento. As tres experiencias compartilham origens e
familias; nao sao tres replicacoes independentes. O resultado apoia priorizar
B3 para a proxima verificacao, sem comprovar generalizacao entre geradores.

Todos os 609 sinais passaram pelo criterio de cobertura/variabilidade de
treino nos ajustes B3. Isso nao demonstra ausencia de redundancia.

## Controles secundarios

| Familia excluida | B3 sem limitacao numerica | Qualidade/disponibilidade isolada |
| --- | ---: | ---: |
| HunyuanVideo 1.5 | 0,887 | 0,543 |
| LTX 2.3 | 0,854 | 0,547 |
| Wan 2.2 | 0,895 | 0,504 |

A limitacao numerica teve resultados pontuais melhores nesta comparacao.
O controle de qualidade tem separacao limitada nas medidas testadas. Isso
nao exclui outros atalhos nem substitui auditoria de movimento/aquisicao.

Um diagnostico de embaralhamento usou 21 videos de tres origens de
desenvolvimento, preservando mascara e segmentos conhecidos. Foram alterados
30.345 dos 33.421 resumos regionais validos, aproximadamente 90,8%.
Isso confirma sensibilidade dos operadores a ordem nessa amostra; nao e uma
medida de desempenho do classificador com videos embaralhados nem evidencia
isolada de inconsistencias fisicas.

## Estado do congelamento e proximo passo

**O metodo permanece candidato, nao congelado.** A implementacao e os contratos
foram verificados e a evidencia interna favorece B3, mas a cobertura temporal
regional exige uma revisao dirigida antes de promover a candidata.

1. Auditar uma amostra das 3.958 linhas sem temporalidade, com foco em tracks
   curtos e disponibilidade facial; distinguir presenca curta da pessoa,
   fragmentacao de tracking, lacunas e insuficiencia do descritor.
2. Comparar B1 e B3 em videos/regioes com cobertura comum e verificar a
   contribuicao de rosto versus fundo, usando somente desenvolvimento.
3. Registrar a decisao sobre B3, suporte, fallback, cobertura, limite numerico
   e agregacao regional. Se uma correcao de tracking for necessaria, estimar
   o subconjunto afetado antes de iniciar nova extracao.
4. Congelar essas decisoes e o procedimento de treinamento; estabelecer
   calibracao/limiar usando validacao permitida, se o sistema precisar de
   probabilidades ou decisoes binarias operacionais.
5. Executar a avaliacao externa por gerador e origem, identificando a exposicao
   historica dos folds, e o benchmark comercial conforme a licenca. Nao
   selecionar configuracoes ou limiares pelos resultados comerciais.

Lags, novas familias e redes sequenciais permanecem fora desta entrega. A
prioridade e resolver a interpretacao da cobertura, nao acrescentar atributos.

## Reproducao e rastreabilidade

- Candidata e auditorias: `data/df26/robust_v1/`.
- Contratos: `data/reports/df26_robust_validation.json`.
- Metricas, predicoes OOF, particoes e modelos: `data/reports/df26_robust_v1/`.
- Notebook: [eda/df26_eda.ipynb](../eda/df26_eda.ipynb).
- Comandos e semantica das tabelas: [eda/README.md](../eda/README.md).
- Pipeline: `pipelines/df26_robust/dvc.yaml`; parametros em `params.yaml`.

Os artefatos consolidados sao registrados no DVC; checkpoints por video e
lotes de consolidacao permanecem locais para retomada. Nao foi executado
`dvc push` para MinIO. A suite executada aprovou 54 testes, incluindo suporte
temporal, preservacao de extremos, cache, contratos, bloqueio de comerciais,
particoes por origem e reaplicacao dos transformadores/modelos persistidos.
