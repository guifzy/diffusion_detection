# Decisões anteriores à execução definitiva

> **Status em 01/12/2026: documento histórico.** O método foi congelado (`595b587`), pontuado em 01/12/2026 e complementado pelas Emendas 1 e 2. O texto abaixo preserva o que era verdade na data em que foi escrito; afirmações como "não congelado" ou "ainda não executado" valem só para essa data. **Fonte de verdade atual:** [consolidado_projeto.md](consolidado_projeto.md).

Estado: desenho definido para a próxima suíte, não autorização para acessar
o teste. Este adendo não altera o hash do protocolo do pacote humano. Deve
acompanhar o código e o protocolo base na versão de liberação.

## Revisão parcial

Na raiz, executar no ambiente do projeto:

```bash
.venv/bin/python -m src.research.review partial --output data/reviews/regions_v3_20261115 --annotations anotacoes_regioes.json
```

O inventário completo e os hashes continuam obrigatórios. Apenas frames com
confirmação explícita entram nos cálculos; calibração não entra nas métricas.
A ausência de confirmação interrompe a cadeia de rastreamento daquele vídeo.
O arquivo separado `partial_review_result.json` contém hash do JSON, IDs
excluídos e cobertura por vídeo/origem; não substitui `review_result.json`.
Dos 186 frames, 150 confirmados (34 calibração, 116 validação); na validação,
13/16 vídeos, 7/8 origens. Com IoU facial ≥0,50: 115 TP, 3 FP, 0 FN;
Dice médio de pessoa 0,9844 em 116 frames; 0 trocas em 83 transições.
Não foi possível estimar recall em perfil. Não presumir exclusão aleatória.

## Complemento humano

`python -m src.research.profile_supplement` prepara uma única vez
`data/reviews/profile_supplement_v1/index.html`. A seleção por hash escolhe
12 origens de entrevistas no desenvolvimento, uma versão por origem (seis
reais e seis de pesos abertos), antes de executar o detector. Exclui reserva,
pacote original, origens das auditorias listadas no seletor e pilotos regionais.
Três instantes por vídeo: início, amostra central e última amostra da janela.
O cenário é um critério de recrutamento, não uma anotação de pose.

Revisar os 36 frames no HTML, sem abrir `private/`, e exportar como
`anotacoes_perfil_v1.json` para não sobrescrever a primeira revisão.
Usar a pose observada, inclusive frontal ou incerta; não forçar 12 perfis.
Executar o avaliador completo apenas no diretório suplementar:

```bash
.venv/bin/python -m src.research.review evaluate --output data/reviews/profile_supplement_v1 --annotations anotacoes_perfil_v1.json
```

Interpretar separadamente o campo de perfil: mínimo 12 faces humanas em perfil,
recall ≥0,85; relatar também quantos vídeos/origens as fornecem. São observações
agrupadas, não 36 origens independentes. O pacote esparso não foi desenhado
para aprovar rastreamento; não usar seu status global para aprovar o método.
Não combinar proporções dos pacotes como amostra aleatória. Se o suporte for
insuficiente, restringir a conclusão, sem escolher exemplos por erro do detector.
Este instrumento não anota olhos/boca nem máscaras corporais por identidade:
não alegar precisão anatômica independente para essas saídas.

### Resultado do complemento recebido

O JSON `anotacoes_perfil_v1.json` pertence ao pacote, mas confirma somente
10/36 frames (6/12 origens); a avaliação completa não foi aceita. Reproduzir
a avaliação descritiva com o comando anterior substituindo `evaluate` por
`partial`. O arquivo `partial_review_result.json` na pasta suplementar preserva
o hash da exportação e a lista de exclusões. Nas 10 observações confirmadas:
10 faces correspondidas, zero extras ou perdidas, Dice médio 0,9452.
Os dois perfis correspondidos pertencem ao mesmo vídeo (V002): suporte
insuficiente para o critério mínimo de 12. Nenhuma transição adjacente
avaliável. Não agregar ao primeiro pacote como se fosse uma amostra única.
Manter como limitação; uma nova exportação completa poderá atualizar o parecer.

## Comparação confirmatória

- Hipótese: na representação B, preservar resumos de variação temporal acrescenta
  discriminação aos mesmos sinais espaciais. Referência: 285 atributos espaciais
  candidatos por tipo de região. Intervenção: mesmos atributos + 324 derivados
  candidatos (medianas de magnitudes de primeira e segunda derivadas).
  Não comparar B com A para responder à pergunta temporal. Uma linha de entrada
  por vídeo, mesmos tipos regionais e mesma população elegível nos dois braços.
- Manter idênticos a janela, seleção de frames, ridge balanceado e parâmetros
  do protocolo base. Cobertura, remoção de constantes, imputação, escala e
  clipping ajustados somente no treino de cada divisão. IDs, geradores,
  rótulos, disponibilidade explícita e flags de extremos não são preditores
  do contraste primário. Não eliminar frames extremos pela flag.
- LOGOS por família de pesos abertos, com origens reservadas disjuntas e
  reais e falsos no teste; reservar comerciais para avaliação secundária,
  sem ajuste. A unidade de escore é vídeo, classe positiva Fake.
- Endpoint: por família, diferença de AUROC (espacial+temporal menos
  espacial), nos mesmos vídeos com os dois escores finitos; empates valem
  meio ponto. Primário = média não ponderada dessas diferenças nas três
  famílias abertas. Não misturar escores de modelos de divisões distintas
  para calcular uma ROC única. Nenhum limiar ou acurácia operacional.
- Publicar por braço, classe e família: vídeos planejados, falhas de extração,
  abstenções, pontuados e suporte comum. Uma abstenção não é um zero.
  Se uma família não tiver ambas as classes no suporte comum, o primário é
  não estimável; não retirar essa família da média. A interpretação da AUROC
  é condicional à cobertura, mesmo se o intervalo for positivo.
- IC percentil pareado de 95%, 1.000 reamostragens, semente 26, unidade
  cenário/clipe. Sortear origens conjuntamente para os braços e famílias,
  preservando reais compartilhados e associação entre versões. Descartar e
  contar réplicas sem ambas as classes em alguma família; sem réplicas válidas,
  não reportar IC. Intervalo condicional aos modelos ajustados, sem retreino.
  Limite inferior acima de zero favorece contribuição temporal; intervalo
  incluindo zero é inconclusivo, não prova equivalência. Reportar perdas de cobertura.
- Secundários/exploratórios: B versus pooling A; especialistas e contrastes;
  Q só disponibilidade; ablação regional e por família de sinal; controles
  de compressão/movimento e resultados comerciais. Sem escolher o método
  por esses resultados. O escore não localiza manipulação nem identifica sua causa.

Antes da suíte completa: concluir o parecer de alcance regional, verificar
em dados sintéticos o cálculo do endpoint/IC e os denominadores, testar a versão
em ambiente limpo, restaurar a partir do remoto, versionar e liberar explicitamente.
Até lá não regenerar Silver/Gold históricas nem alterar o artigo.

### Implementação do endpoint

`src/research/temporal_endpoint.py` recebe dois CSVs separados. O inventário
pré-definido tem `family,video_id,source_key,label` (family é a família retida
do fold, inclusive nas linhas reais). O arquivo de resultados tem
`family,video_id,extracted,spatial,combined`. Usar booleano para extração,
campo vazio para escore indisponível e uma linha explícita por vídeo planejado
em cada divisão, inclusive em caso de falha. O avaliador não ajusta modelos.

```bash
.venv/bin/python -m src.research.temporal_endpoint --roster inventario.csv --outcomes previsoes.csv --output resultado.json
```

Os testes sintéticos em `tests/research/test_temporal_endpoint.py` cobrem
empates, sentido do contraste, suporte comum, perdas de classe, denominadores,
ausência de linha planejada e reamostragem conjunta. Não representam desempenho
no DF26; a integração com a suíte definitiva e o teste de restauração externa
permanecem etapas de liberação.

### Ensaio integrado de desenvolvimento

Executar na raiz, com os artefatos dos pilotos regionais disponíveis:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m src.research.temporal_development
```

O ensaio confere os hashes das 12 Golds de pares já extraídos, preserva a
seleção anterior e treina os dois braços nas mesmas seis origens por família
(12 vídeos), após exclusão da família avaliada. Os nove pares históricos
formam o banco de treino; os três pares do complemento P6 são reutilizados
exclusivamente para o ensaio, não constituindo nova replicação independente.
As colunas candidatas são 1.425 espaciais ou 3.045 combinadas, antes dos
filtros de treino, para cinco tipos regionais. Não há relações, IDs ou flags
de disponibilidade como colunas explícitas. A entrada é a Gold validada;
arquivo histórico ausente/adulterado interrompe a reprodução e não é
reclassificado como abstenção científica.

Em `data/df26/temporal_development_v1/`, `training.csv` detalha os treinos,
`roster.csv` os denominadores, `outcomes.csv` os dois escores e
`summary.json` o endpoint e os hashes. Os seis vídeos foram pontuados nos
dois braços. No par LTX somente o combinado ordenou o falso acima do real;
nos pares Wan e Hunyuan ambos o fizeram. Com um único par por família, a
diferença macro de AUROC de +1/3 descreve uma única inversão de ordem.
Só 231 de 1.000 réplicas bootstrap continham as três origens; o intervalo
degenerado não quantifica generalização nem justifica declarar ganho temporal.
Não utilizar essas estimativas como resultado confirmatório.

Reprodução verificada no mesmo host, em um venv novo instalado a partir das
33 distribuições do lock, com as mesmas Golds locais: os quatro arquivos
acima tiveram hashes idênticos nas duas execuções (SHA-256 do resumo:
`249195a9111f4358fde932ffc6d697328a5aabd5fbe65c8bab5fc4fa2159c418`).
Passaram 109 testes no ambiente do projeto e 41 testes de pesquisa no isolado.
Isso não testa download na máquina de terceiros, extração desde o vídeo nem
restauração dos objetos DVC/MinIO; esses controles continuam distintos.
