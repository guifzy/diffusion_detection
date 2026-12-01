# P6: controle de disponibilidade em desenvolvimento

> **Status em 01/12/2026: documento histórico.** O método foi congelado (`595b587`), pontuado em 01/12/2026 e complementado pelas Emendas 1 e 2. O texto abaixo preserva o que era verdade na data em que foi escrito; afirmações como "não congelado" ou "ainda não executado" valem só para essa data. **Fonte de verdade atual:** [consolidado_projeto.md](consolidado_projeto.md).

Data: 25 de novembro de 2026.

## Escopo

Incluir uma terceira rodada deterministica, um par real/falso aberto novo
por cenario, sem substituir os seis pares anteriores. A amostra planejada
e de 18 videos em nove origens. A selecao nao consulta escores, origens do
teste reservado, comerciais ou rotulos humanos de ROI. A comparacao
continua exploratoria; nao libera P7 nem constitui benchmark LOGOS.

## Comparacoes

Manter A (pooling), B (colunas por regiao), C (especialistas), D
(especialistas, relacoes e suas flags) e Q (disponibilidade sem valores).
Adicionar E: mesmas relacoes numericas de D, mas sem suas flags de
disponibilidade. E ainda conserva as flags de disponibilidade dos escores
regionais; a imputacao segue ajustada no treino.

Repetir todos os bracos nas mesmas divisoes em dois modos:

1. **Original:** entradas como observadas.
2. **Cobertura igualada:** para cada origem e atributo, manter os valores
   originais somente se ambos os membros do par os tiverem. Caso contrario,
   manter ambos ausentes, sem substituicao por zero. Aplicar antes da
   agregacao dos blocos de modelagem e do ajuste. O ajuste sempre exclui
   a origem avaliada.

A igualacao usa a disponibilidade dos dois membros da origem, inclusive
na avaliacao, para um diagnostico pareado. Nao e uma transformacao de
inferencia para um video isolado. Ela pode descartar valores informativos,
por isso uma mudanca de desempenho nao mede causalmente o efeito das
ausencias. Q deve empatar cada par avaliado no modo igualado; isso verifica
que a disponibilidade explicita nao identifica um membro do par.

Manter concordancia pareada do piloto anterior e denominadores disponivel
e comum. D-C mede o bloco relacional com flags; E-C mede o acrescimo dos
valores sem flags relacionais explicitas; D-E mede o acrescimo das flags
relacionais explicitas nessa arquitetura. Nenhum contraste prova uma causa
nem permite escolher arquitetura nesta amostra.

Os especialistas OOF sao reutilizados entre C, D e E dentro do mesmo fold.
O filtro de cobertura e constantes continua ajustado so no treino.

## Reproducao

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m src.research.regional_development --rounds 3
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m src.research.regional_comparison --rounds 3
```

Artefatos em `data/df26/regional_development_v1/p6_rounds3/`, com cobertura,
quantidade de valores descartados pelo controle, e resultados separados em
`original/` e `matched/`. Os resultados de duas rodadas permanecem separados.

## Cobertura do lote ampliado

Os nove lotes passaram nos contratos da Gold. Todas as cinco regioes e
as tres relacoes tiveram dados utilizaveis nos 18 videos. Por track, 54 de
63 resumos relacionais foram validos; os outros nove ficaram ausentes. A
igualacao retirou 126 de 53.770 valores inicialmente finitos (0,23%):
67 dos falsos e 59 dos reais. Nao foram removidos videos.

No confronto contextual, houve 18 comparacoes com suporte. O maior desvio
por frame entre os contrastes fotometricos rosto-fundo permaneceu 0,2801
unidade codificada de L. Isso motiva avaliar redundancia, nao excluir
um descritor definitivamente.

A suite completa passou com 103 testes.

No modo original, A e C ordenaram 6/9 pares, B ordenou 9/9, D e E
ordenaram 4/9 e Q teve 3 acertos, 3 erros e 3 empates (50%). O lote
inclui os 12 videos anteriores, logo nao e replicacao independente.
Com cobertura igualada, A ordenou 6/9, B 9/9, C 5/9, D e E 4/9,
e Q empatou os nove pares. Todos os modelos pontuaram os 18 videos
nos dois modos. A igualacao descartou poucos valores e preservou
o resultado de B; isso nao demonstra invariancia a outros atalhos.

O delta D-C foi -22,2 pontos percentuais no original e -11,1 com
cobertura igualada. Os respectivos intervalos descritivos condicionais
foram [-55,6; 0] e [-33,3; 0] pontos percentuais. D e E ordenaram
os mesmos pares nos dois modos; as tres relacoes estavam disponiveis
nos 18 videos, portanto o piloto nao testa seu efeito quando essas
flags variam. Nao confundir esse resultado com ausencia de efeito das
relacoes em outras amostras.

Para a proxima ampliacao, priorizar A e B como referencias e manter C,
D e E como comparadores. Incluir origens com maior diversidade de poses
e cobertura, sem selecionar pelo desempenho. A escolha definitiva
aguarda mais origens e a validacao de P1; nao houve congelamento.
