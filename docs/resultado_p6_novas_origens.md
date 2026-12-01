# Rodada prospectiva de desenvolvimento: resultado

> **Status em 01/12/2026: documento histórico.** O método foi congelado (`595b587`), pontuado em 01/12/2026 e complementado pelas Emendas 1 e 2. O texto abaixo preserva o que era verdade na data em que foi escrito; afirmações como "não congelado" ou "ainda não executado" valem só para essa data. **Fonte de verdade atual:** [consolidado_projeto.md](consolidado_projeto.md).

Execução do [protocolo local](protocolo_p6_novas_origens.md), sem usar as
anotações, recalcular a Gold histórica ou consultar resultados da reserva.
São três novas origens, um real e um falso por origem. Dos nove pares históricos,
seis permaneceram no treino de cada comparação após excluir a família avaliada.
O ridge recebeu doze vídeos por ajuste. O pré-processamento foi ajustado
nesse treino, sem incorporar os dois vídeos de avaliação.

| Cenário | Família excluída do treino | A: agrega regiões | B: distingue regiões | Q: apenas disponibilidade |
|---|---|---:|---:|---:|
| Direto à câmera | Wan_2.2 | 1 | 1 | 1 |
| Declaração oficial | HunyuanVideo_1.5 | 1 | 1 | 1 |
| Entrevista em estúdio | LTX_2.3 | 1 | 1 | 0,5 |

Um ponto significa escore maior no falso do que no real da mesma origem; 0,5
significa empate. Todos pontuaram os seis vídeos. Diferença média pareada B−A:
zero. Decisão pré-especificada: **inconclusiva**. O acerto de ordenação de B se
repetiu; sua vantagem sobre A, não. Não se trata de acurácia nem de AUROC, e não
há comparação confirmatória com o piloto retrospectivo. A forte ordenação por
Q motiva controle de disponibilidade: não prova que A ou B usaram o mesmo atalho.

## Cobertura e extremos

- Dos 120 instantes planejados, o fundo segmentado apareceu em 120; rosto com
  malha, olhos e boca em 117 cada. Houve corpo segmentado em 114 e corpo por
  geometria em três instantes de um vídeo. Presença automática não mede acerto
  anatômico; a avaliação humana permanece necessária.
- Nos grupos de descritor/trilha com IQR não degenerado, 6.734 de 151.914
  observações finitas foram marcadas fora das cercas locais de 1,5 IQR; 1.918
  delas também ultrapassaram 3 IQR. São valores de descritores, não frames
  distintos. Nos grupos com IQR degenerado, houve 539 marcações de cada tipo
  em 10.231 observações finitas. Não interpretar essas flags como iluminação
  anormal identificada ou erro de captura. Nenhum frame foi eliminado por elas.
- Para auditoria por vídeo e região: `new_region_sources.csv` e
  `new_region_quality.csv`. A Gold de cada novo par conserva
  `outlier_flags.parquet` por observação, com frame e tempo.

## Rastreabilidade e limites

Saídas: `data/df26/regional_followup_v1/`. O relatório guarda as identidades,
previsões, partições de treino, concordâncias e a decisão. As tabelas
`coverage.csv` e `descriptor_coverage.csv` incluem também o histórico de
treino; as tabelas com prefixo `new_region_` são exclusivas dos seis novos vídeos.
Foram conferidos 48 hashes de entradas, incluindo os 36 históricos, e restaurados
localmente 156 arquivos do piloto. Isso não verifica o remoto DVC ou outro ambiente.

O preflight apenas do manifesto identificou sete famílias com ambas as classes
no teste previsto: 57 reais por divisão (os mesmos), de 42 a 114 falsos e
214 origens de treino sem interseção com as 57 de teste na chave cenário/clipe.
Não equivale a executar o benchmark nem comprova independência por pessoa.

**Decisão:** manter A como referência e B como candidata, sem mudar a arquitetura
conforme estes três pares. Antes do benchmark: avaliar a anotação humana,
resolver eventuais falhas regionais, fechar representação e endpoint principal,
verificar restauração externa e versionar o método.
