# P6: comparacao exploratoria das representacoes regionais

> **Status em 01/12/2026: documento histórico.** O método foi congelado (`595b587`), pontuado em 01/12/2026 e complementado pelas Emendas 1 e 2. O texto abaixo preserva o que era verdade na data em que foi escrito; afirmações como "não congelado" ou "ainda não executado" valem só para essa data. **Fonte de verdade atual:** [consolidado_projeto.md](consolidado_projeto.md).

Escopo desta execucao: desenvolvimento apenas, com duas rodadas de tres
origens cada, uma por cenario em cada rodada. Cada origem tem um real e um
falso aberto. Os tres pares anteriores sao reutilizados; a segunda rodada
exclui tambem as origens da primeira. Origens reservadas, comerciais e o
pacote cego ficam fora da analise. O lote e pequeno e nao representa o DF26.

## Desenho

| Braco | Entrada |
| --- | --- |
| A | Mediana por video entre os tipos de regiao, apos mediana entre tracks do mesmo tipo |
| B | Os mesmos atributos concatenados por tipo de regiao |
| C | Especialistas por tipo, com fusao de escores OOF e disponibilidade dos escores |
| D | Fusao de C acrescida dos tres contrastes sincronizados e de sua disponibilidade |
| Q | Apenas proporcoes de descritores presentes por tipo e disponibilidade das tres relacoes |

Todos usam os mesmos pares e o mesmo pre-processamento/penalidade de
referencia, ajustados no treino. Cada fold externo exclui uma origem. A fusao
gera os escores OOF em folds internos agrupados por origem. Se um braco nao
tem evidencia prevista, registra abstencao; nao assume que ausencias sao zero.
Se todos os controles Q forem constantes no treino, Q devolve um escore
constante 0,5 (intercepto balanceado); isso conta como empate.

Para matrizes mais largas que o treino, o ridge resolve o sistema no espaco
das amostras apos centralizacao ponderada; o intercepto nao e penalizado.
Os testes comparam a solucao aos coeficientes das equacoes normais ponderadas.

O endpoint exploratorio para este lote e concordancia **dentro de cada
origem**: 1 quando escore Fake > Real, 0 quando menor, 0,5 se igual.
Empate numerico usa tolerancia absoluta de 1e-12.
Computar apenas pares com os dois escores. Reportar denominadores por braco
e na coorte comum aos cinco. O contraste D menos C usa as origens avaliaveis
por ambos; seu intervalo descritivo reamostra origens pareadas, com 1.000
repeticoes e semente 26, condicionado aos escores obtidos. Com seis origens,
o intervalo e instavel e nao mede a variacao de retreinar os modelos.
Nao usar esses valores para escolher arquitetura, limiar, pares ou sinais;
nao sao AUROC nem benchmark LOGOS.

## Reproducao

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m src.research.regional_development --rounds 2
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m src.research.regional_comparison
```

Relatorios em `data/df26/regional_development_v1/p6_rounds2/`: cobertura
regional, suporte e comparacao fotometrica contextual, previsoes, atribuicoes
dos folds, concordancia por origem e resumo com hashes e contratos.

## Cobertura e redundancia observadas

- Seis reais e seis falsos de seis origens; dois pares por cenario e dois
  falsos por familia aberta (HunyuanVideo 1.5, Wan 2.2 e LTX 2.3).
- Os seis lotes pareados passaram nos contratos da Gold. As cinco regioes
  e as tres relacoes tiveram observacoes utilizaveis em 12/12 videos.
  Isso nao significa que todos os atributos estavam presentes.
- Por track, 36 de 45 resumos relacionais atingiram o suporte minimo;
  os nove restantes permaneceram ausentes.
- Em 12 comparacoes com suporte, o maior desvio por frame entre as duas
  versoes do contraste rosto-fundo foi 0,2801 unidade codificada de L;
  entre as medianas, 0,1365. As medidas sao proximas nesta amostra, mas
  nao identicas. Nao incluir ambas automaticamente nem excluir um sinal
  em definitivo com base apenas nesse piloto.
- Suite completa: 101 testes aprovados.

## Resultado da comparacao

| Braco | Concordancia | Acertos / erros / empates |
| --- | ---: | --- |
| A: pooling | 83,3% | 5 / 1 / 0 |
| B: colunas regionais | 83,3% | 5 / 1 / 0 |
| C: especialistas | 33,3% | 2 / 4 / 0 |
| D: especialistas com relacoes | 33,3% | 2 / 4 / 0 |
| Q: disponibilidade | 75,0% | 4 / 1 / 1 |

Todos os bracos pontuaram 12/12 videos, sem abstencoes; a coorte comum tem
seis origens. A/B erraram o mesmo par. D nao mudou a ordenacao de nenhum
par em relacao a C. O delta D-C e zero e o bootstrap condicional degenera
em [0,0] porque todos os seis deltas observados foram zero. Nao e evidencia
de equivalencia ou de ausencia de efeito fora desse lote.

Q sozinho ordenou quatro pares e empatou um. Isso sinaliza um possivel
atalho de disponibilidade, sem demonstrar sua causa. Na ampliacao,
comparar tambem disponibilidade isolada versus descritores sob cobertura
controlada e separar relacoes numericas de seus indicadores de ausencia.
A/B tiveram maior concordancia observada, mas houve apenas seis pares e
a fusao interna usou poucas origens. Nao congelar arquitetura, limiares
ou descritores a partir desse ranking.

Proximo passo: predefinir lote maior de desenvolvimento, controles e
criterios de decisao antes de repetir a P6. Em paralelo, a conclusao de
P1 depende da avaliacao do JSON humano. P7, Silver/Gold completas e
benchmark final permanecem pendentes.
