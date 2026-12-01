# Auditoria de prontidao para congelamento do metodo

> **Status em 01/12/2026: documento histórico.** O método foi congelado (`595b587`), pontuado em 01/12/2026 e complementado pelas Emendas 1 e 2. O texto abaixo preserva o que era verdade na data em que foi escrito; afirmações como "não congelado" ou "ainda não executado" valem só para essa data. **Fonte de verdade atual:** [consolidado_projeto.md](consolidado_projeto.md).

Data de consolidacao: 11 de novembro de 2026.
Decisao: **metodo regional ainda nao congelado**.

Seguimento implementado: [candidata de regioes v2](evolucao_metodo_regioes_v2.md).
A politica de integridade e as mascaras foram corrigidas e pilotadas, mas a
perda de perfis continua bloqueando o congelamento. Este documento preserva a
auditoria que motivou a correcao.

## Escopo executado e preservacao dos dados

Esta etapa reutiliza a Gold candidata `robust_v1`, seus contadores de suporte
e os metadados Silver. Os videos locais foram lidos apenas para gerar paineis
de auditoria; nao houve download, MediaPipe, reextracao de sinais ou alteracao
da Gold original. Os extratores e agregadores de producao nao foram modificados.
Foi corrigida a persistencia/reaplicacao dos classificadores tabulares,
conforme descrito abaixo; as formulas dos sinais permanecem inalteradas.

O desenvolvimento compreende 1.498 videos, 214 origens e 12.251 linhas
regionais. A candidata treinavel completa possui 1.897 videos; as origens
reservadas nao entram nesta auditoria. Nenhum dado comercial foi utilizado
para ajuste ou avaliacao. O agrupamento por origem significa
`cenario/clip_id`, nao identidade de pessoa ou canal comprovadamente independente.

## Auditoria das regioes

Foi selecionada uma amostra deterministica estratificada por classe, cenario
e comprimento do track: 24 tracks com menos de oito frames e seis controles.
A selecao usa hash com semente 26, limita um caso por video e nao depende
do desempenho de classificacao. Cada painel apresenta ate cinco instantes
antes, durante e depois do track, com frame completo e ampliacao da regiao.
As imagens omitem a classe; o inventario nao e cego. A revisao nao constitui
anotacao independente por especialistas, nem inspecao de todos os frames.

As seis evidencias abaixo foram registradas em
[`eda/reviews/df26_tracks_v1.csv`](../eda/reviews/df26_tracks_v1.csv), separadamente
dos relatorios regeneraveis. `video_id` e `region` devem coincidir com o
inventario antes de associar qualquer anotacao. Os demais casos permanecem
disponiveis para revisao humana, sem conversao automatica em verdade-terreno.

| Caso | Evidencia nos instantes inspecionados | Consequencia |
| --- | --- | --- |
| 03 | Luzes do fundo persistem como rosto principal por 25 frames; o interlocutor tem outro ID | Persistencia nao comprova validade anatomica |
| 12 | Mesmo ID passa do rosto completo para a orelha; outro ID ocupa o rosto | Continuidade numerica do ID nao garante continuidade semantica |
| 15 | Track passa do rosto para pequena area ocular e depois para o fundo | Derivadas podem comparar objetos diferentes |
| 24 | Fragmento facial valido aparece apos o track anterior deslocar-se para mao/peito | Tracks curtos nao sao automaticamente deteccoes falsas |
| 27 | ID passa do rosto para a camisa e outro ID assume o rosto | Ha contaminacao semantica e fragmentacao |
| 30 | Novo fragmento facial aparece enquanto o ID anterior ocupa o paleto | Remover apenas tracks curtos nao resolve o problema |

Exemplos reproduziveis: `data/reports/df26_freeze_audit/audit/case_03.png`,
`case_15.png` e `case_27.png`. Magenta identifica o track auditado; verde,
o candidato principal. O seletor principal usa maior numero de frames e
desempate pelo nome da regiao. **Essa regra e apenas diagnostica e nao foi
aprovada para a metodologia final.**

Existem 3.134 linhas regionais sem qualquer atributo temporal estimavel no
desenvolvimento. Todos os videos possuem um candidato facial principal com
pelo menos dez frames, mas o caso 03 demonstra por que isso nao basta.
`track_screening.csv` inventaria multiplicidade e empates; essas contagens
nao estimam a quantidade de videos com erro. A amostra privilegia tracks
curtos e nao permite estimar prevalencia populacional de falsos rostos.
No desenvolvimento, 852 videos apresentam mais de um candidato de track
facial e 121 possuem empate entre os candidatos mais longos. Esses grupos
delimitam uma triagem de ambiguidade, nao um subconjunto comprovadamente errado.

A triagem geometrica por IoU simultanea maior ou igual a 0,5 nao sinalizou
os problemas da amostra. Ausencia desse alerta nao significa deteccao correta:
caixas pequenas, parciais ou deslocadas podem ter IoU baixa. Tambem houve
regiao parcial de orelha com confianca elevada e landmarks; elevar somente
o limiar de confianca nao e uma solucao suficiente.

Na implementacao atual, `_assign_track_id` em
`src/data_engineering/preprocessing/metadata.py` associa centroides de forma
gulosa, usa tolerancia dependente do tamanho da caixa e nao expira tracks
por `last_seen`. Candidatos do FaceDetector sem landmarks tambem podem
permanecer. Esses mecanismos sao compativeis com as falhas observadas,
sem que a auditoria isole a contribuicao causal de cada um.

## Comparacao temporal com cobertura controlada

Foram comparadas representacoes espaciais por mediana e suas extensoes com
medianas absolutas das derivadas. As visoes incluem todas as regioes,
tracks dominantes, rosto-alvo, fundo-alvo e fusao rosto/fundo. Nos nomes
historicos dos descritores, `face` designa a mascara-alvo da linha: numa
linha de fundo, esse canal representa o proprio fundo. Por isso, as visoes
regionais usam somente os descritores da mascara-alvo, excluindo os canais
contextuais de borda e fundo da mesma linha.

A coorte pareada exige os mesmos videos para rosto, fundo e fusao: 25
observacoes em ambas as regioes e pelo menos 80% dos resumos temporais
da mascara-alvo disponiveis. Isso nao significa que todos os descritores
tenham exatamente o mesmo suporte. E uma analise condicional de qualidade,
nao um novo criterio de exclusao para o benchmark completo.

Em cada configuracao, uma familia aberta e excluida e as outras duas sao
usadas na validacao interna agrupada por origem, com tres folds. **A familia
indicada na tabela nao e o teste externo.** O Ridge ponderado e os parametros
de pre-processamento sao ajustados somente no treino de cada fold.
Intervalos usam 500 reamostragens pareadas por origem, condicionais aos
modelos ajustados; nao incorporam toda a variabilidade de retreinamento.
Os contrastes sao exploratorios, correlacionados e sem correcao de multiplos testes.

| Familia excluida do desenvolvimento interno | Videos pareados | Reais / falsos | AUC espacial rosto | AUC rosto + temporal | Delta e IC condicional 95% |
| --- | ---: | ---: | ---: | ---: | --- |
| HunyuanVideo 1.5 | 915 | 145 / 770 | 0,844 | 0,874 | +0,031 [0,007; 0,053] |
| LTX 2.3 | 918 | 145 / 773 | 0,838 | 0,882 | +0,045 [0,022; 0,067] |
| Wan 2.2 | 906 | 145 / 761 | 0,855 | 0,908 | +0,053 [0,032; 0,073] |

O fundo pareado tambem apresenta ganhos temporais de aproximadamente
0,043 a 0,049 de AUC. Logo, ha evidencia exploratoria de informacao temporal
alem da mediana espacial, inclusive fora da face. **Nao e possivel atribuir
todo esse ganho a inconsistencia facial real antes de validar as ROIs**:
um falso rosto persistente pode passar pelo criterio de cobertura.

A retencao dos reais e 145/214 (67,8%); a dos falsos e aproximadamente
88,9% a 90,3% em cada configuracao. Essa assimetria pode introduzir vies de
selecao. As taxas por classe, cenario e familia constam em
`matched_retention.csv`. Uma coorte adicional com origens completas e
validacao de ROIs deve anteceder conclusoes confirmatorias de superioridade
regional. Nao usar a coorte filtrada como substituta silenciosa do benchmark.

A sensibilidade ao suporte minimo oito/dez foi calculada mascarando resumos
ja existentes, sem alterar seus valores ou reconstruir a Gold. As mudancas
de AUC foram pequenas e nao apontam um limiar universalmente melhor.
Mantem-se seis como escolha candidata previamente definida, sem afirmar
que esse numero seja validado universalmente pela literatura.

## O que pode ser preservado e o que impede o congelamento

| Criterio | Estado | Decisao |
| --- | --- | --- |
| NaN separado de zero; suporte por descritor | Implementado e testado | Preservar na candidata |
| Outliers com flags, sem exclusao automatica | Implementado e testado | Preservar valores e trilha de auditoria |
| Imputacao, escala e selecao apenas no treino | Implementado e testado | Preservar transformadores persistidos |
| Derivadas por tempo e sem conectar observacoes ausentes | Implementado, com limites declarados | Preservar; revalidar apos corrigir tracks |
| Ganho temporal em comparacao regional controlada | Evidencia interna exploratoria | Nao tratar como validacao externa |
| Validade anatomica e continuidade semantica dos IDs | Falhas confirmadas | Bloqueia congelamento |
| Seletor de rosto principal por persistencia | Contraprova visual confirmada | Nao promover a regra |
| Independencia por pessoa/canal/video original | Nao demonstrada apenas por clip_id | Auditar antes de alegar generalizacao independente |
| Benchmark externo e comercial final | Nao executado nesta etapa | Manter sem ajuste ate fixar o metodo |

O controle temporal atual nao detecta todos os cortes de cena, flashes ou
mudancas de objeto dentro do mesmo ID. Com timestamps derivados de frame/FPS,
a comparacao do gap com a diferenca de frames/FPS e sobretudo uma verificacao
de consistencia; nao deve ser descrita como detector independente de intervalos
fisicos excessivos. A exigencia de adjacencia no plano de amostragem e que
impede saltar observacoes ausentes. A segunda derivada descreve variacao do
descritor, nao aceleracao fisica de uma superficie.

## Proxima implementacao delimitada

1. Fixar um conjunto de desenvolvimento anotado para ROI e continuidade,
   incluindo os exemplos desta auditoria e casos corretos. Realizar revisao
   humana e registrar divergencias; nao ajustar regras pelos comerciais.
2. Corrigir validacao/deduplicacao de candidatos e associacao temporal:
   considerar geometria, compatibilidade anatomica, competicao global entre
   candidatos e expiracao de tracks. Nao depender apenas de confianca ou
   persistencia. Validar antes/depois com as mesmas anotacoes, reportando
   falsos positivos, perda de faces, fragmentacao e trocas de ID.
3. Inventariar o impacto por video/frame. Se mudar somente a associacao de
   IDs, reagrupar sinais Silver compativeis. Se mudar bbox, mascara ou regiao,
   reextrair os sinais dos frames afetados e as comparacoes contextuais que
   dependem dessas mascaras. Segmentacao de corpo/fundo pode depender da nova
   associacao e precisa entrar nessa reconciliacao. Nao prometer custo zero.
4. Reconstruir apenas os agregados dependentes em uma nova candidata,
   preservando baseline e checkpoints compativeis. Repetir cobertura,
   controles regionais, sensibilidade e comparacao espacial/temporal.
5. Registrar representacao, parametros, protocolo e limiar final. So entao
   executar a avaliacao externa LOGOS com reais reservados e o benchmark
   comercial sem retuning. Qualquer conjunto historicamente inspecionado
   deve ter sua exposicao declarada, em vez de ser chamado de teste intocado.

Lags, espectro temporal novo, redes sequenciais e busca ampla de classificadores
continuam fora deste escopo. O proximo bloqueio relevante e a integridade das
observacoes, nao a falta de novas familias de atributos.

## Reproducao

Com a Silver e a candidata existentes e o ambiente ativado:

```bash
dvc repro --single-item pipelines/df26_freeze/dvc.yaml:track_audit
dvc repro --single-item pipelines/df26_freeze/dvc.yaml:coverage_ablation
python -m pytest tests/eda/test_freeze_audit.py -q
```

As saidas ficam em `data/reports/df26_freeze_audit/`. O notebook
[`eda/df26_eda.ipynb`](../eda/df26_eda.ipynb) integra os resultados, as limitacoes
e exemplos visuais. Os hashes da candidata e do codigo constam dos resumos;
`dvc.lock` registra entradas, parametros e saidas. Registro local no DVC nao
equivale a publicacao no MinIO: esta exige `dvc push` separado.

Verificacao desta entrega: 58 testes passaram; o notebook foi executado e
validado com 24 celulas. As 54.954 predicoes internas foram verificadas quanto
a unicidade por configuracao/video, ausencia de origens reservadas e ausencia
da familia excluida; os 81 grupos de avaliacao nao compartilham origens entre
treino e validacao. As seis anotacoes foram conciliadas com o inventario.
O SHA-256 da Gold regional original permaneceu
`a40187befb93ae20ebde540335807d20161bfdc923ca91351e6aabd6ad84fb6e`.

Na verificacao final foi corrigida uma colisao de nomes dos classificadores:
`Path.with_suffix` interpretava o ponto em nomes como `LTX_2.3` como inicio
de extensao, truncando o identificador de fold/representacao. As gravacoes
anteriores sobrescreviam modelos da mesma familia. Agora `.json` e `.npz`
sao acrescentados ao identificador completo, inclusive na reaplicacao.
Um teste de regressao confirma que dois modelos com nomes contendo pontos
permanecem distintos e reproduzem seus proprios escores.

As validacoes internas foram reexecutadas para persistir todos os modelos
corretamente. Essa correcao nao muda os escores OOF calculados em memoria,
nao muda a Gold e nao implica nova extracao. Os arquivos antigos com nomes
truncados foram separados em `data/reports/df26_model_collision_archive/`;
nao devem ser usados para inferencia ou associados a todos os folds.
Foram confirmados 45 modelos distintos na validacao robusta anterior e 162
nas novas ablacoes. A reaplicacao destes 162 modelos reproduziu todas as
54.954 predicoes internas salvas, com tolerancia numerica de 1e-11.
As trilhas `df26_robust:internal_validation` e `df26_freeze` ficaram
sincronizadas no DVC. Nao houve publicacao no MinIO nesta entrega.
