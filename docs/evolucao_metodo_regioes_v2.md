# Evolucao do metodo: regioes, rastreamento e integridade dos sinais

> **Status em 01/12/2026: documento histórico.** O método foi congelado (`595b587`), pontuado em 01/12/2026 e complementado pelas Emendas 1 e 2. O texto abaixo preserva o que era verdade na data em que foi escrito; afirmações como "não congelado" ou "ainda não executado" valem só para essa data. **Fonte de verdade atual:** [consolidado_projeto.md](consolidado_projeto.md).

Data: 11 de novembro de 2026. Estado: **candidata v2 implementada e pilotada;
metodo cientifico ainda nao congelado**.

## 1. Parecer executivo

A versao atual corrige problemas reais na entrada dos descritores: candidatos
sem malha facial passam a ser rejeitados, deteccoes aninhadas sao suprimidas,
a associacao temporal deixa de ser gulosa e as mascaras efetivas de corpo e
fundo passam a chegar ao extrator nas novas inferencias. O cache considera
o conteudo dos metadados e o codigo de extracao por frame.

As melhorias foram exercitadas em 30 videos de desenvolvimento com geometria
persistida e em 12 videos com nova inferencia MediaPipe. Foi executado um
smoke separado de sinais e Gold, sem substituir os dados completos anteriores.
Nao houve ajuste de classificador, novo resultado de AUC ou uso comercial.

Ha uma limitacao importante: exigir uma malha confirmada perde rostos de
perfil. Um video real ficou sem rosto confirmado em seus 24 frames amostrados,
inclusive com nova inferencia. O sistema conserva esses instantes como
ausencia, nao inventa um rosto nem os interpreta como estabilidade temporal.
A segmentacao ainda separa a pessoa do fundo nesse caso. Assim, a v2 melhora
a consistencia, mas **nao esta demonstrado que melhora precisao/recall de
deteccao globalmente, nem que resolve todas as trocas de identidade**.

## 2. Quais versoes estao sendo comparadas

1. **Extracao anterior:** FaceDetector com janelas, Landmarker em recortes,
   caixas sem malha aceitas, deduplicacao por IoU e associacao gulosa de
   centroides. O fundo era reconstruido por caixas, mesmo quando sua origem
   estava identificada como segmentador.
2. **Candidata robusta v1:** manteve essas ROIs e modificou a agregacao e o
   pre-processamento: mediana espacial, derivadas por segundos com suporte,
   flags de extremos e transformadores ajustados apenas no treino.
3. **Candidata de regioes v2 desta entrega:** corrige a formacao das regioes
   e sua associacao. Preserva os descritores e a proposta de agregacao robusta.

Nao atribuir a esta entrega as melhorias temporais feitas anteriormente,
nem transferir automaticamente os resultados de AUC da v1 para a v2.

## 3. Mudancas implementadas

| Aspecto | Anterior | Atual | Impacto nos dados |
| --- | --- | --- | --- |
| Candidato sem landmarks | Aceito como rosto | Rejeitado com motivo auditavel | Pode reduzir falsos candidatos e perder perfis |
| Plausibilidade da malha | Sem verificacao adicional | Finitude, anchors oculares/orais e proporcoes | Filtra degenerescencia; nao prova anatomia verdadeira |
| Correspondencia recorte/detector | Malha encontrada no recorte podia pertencer a outro alvo | Exige sobreposicao minima entre caixas | Reduz associacoes espaciais inconsistentes |
| Duplicatas | IoU >= 0,35 | IoU e contencao; prioridade para maior malha confirmada | Reduz olhos/orelhas tratados como outra face |
| Associacao de IDs | Vizinho mais proximo, guloso | Otimizacao global Hungarian | Evita dependencia da ordem local dos candidatos |
| Continuidade | Sem expiracao efetiva | Limites de escala, deslocamento, aparencia e intervalo | IDs expirados nao sao reciclados |
| Face nao encontrada | Podia criar bbox central | Fundo mantido; rosto permanece ausente | Evita preencher a serie com objeto arbitrario |
| Corpo de outro componente | Podia usar bbox global de pessoas | Sem transferencia global indiscriminada | Ainda ha aproximacao geometrica quando necessario |
| Mascaras novas | Segmentacao nao chegava integralmente ao extrator | Mascara binaria persistida sem perdas em RLE | Muda pixels de corpo/fundo e seus descritores |
| Metadados antigos | Origem podia sugerir mascara segmentada inexistente | Migracao explicita: fundo por caixas e corpo por bbox | Nao equivale a nova inferencia |
| Cache por frame | Configuracao de sinais sem assinatura das ROIs | Hash dos metadados e do codigo espacial | Alterar regiao invalida sinais e agregados dependentes |
| Proveniencia da ROI | Versao generica do pipeline | Versao/fingerprint regional e assinatura de extracao | Permite distinguir as candidatas |

Implementacoes principais:
`src/data_engineering/preprocessing/region_policy.py`, `metadata.py`,
`refine_regions.py`, `src/shared/masks.py`,
`src/shared/features/common.py`, `extractor.py` e
`src/data_engineering/datasets/gold.py`.

## 4. Regras atuais e justificativa operacional

### 4.1. Validacao e deduplicacao

A malha deve conter pelo menos 468 pontos. Os anchors 33 e 263 representam
extremos oculares e 13/14 delimitam a regiao central dos labios. Sejam
`e1`, `e2` e `m` as coordenadas desses anchors e `w` a largura da bbox:

```text
d_eye = ||e2 - e1||
q_eye = d_eye / w
u = (e2 - e1) / d_eye
n = (-u_y, u_x)
q_mouth = |(m - (e1+e2)/2) . n| / d_eye
```

Aceitam-se `0,18 <= q_eye <= 0,8` e `0,15 <= q_mouth <= 1,6`.
A projecao usa o eixo ocular para tolerar inclinacao da cabeca. Esses
intervalos sao filtros operacionais amplos, nao limites anatomicos universais
nem limiares validados em benchmark. Perfis e oclusoes podem viola-los.
Quando existe bbox do detector, a IoU com a malha deve ser pelo menos 0,15.

Na deduplicacao, alem de IoU >= 0,35, avalia-se
`intersection / min(area_a, area_b) >= 0,8`. A maior bbox confirmada tem
precedencia. Isso combate candidatos parciais dentro de uma face, mas pode
suprimir uma face genuina muito ocluida por outra: esse risco exige teste
com multiplas pessoas e anotacao independente.

### 4.2. Associacao temporal

A rotina usa `scipy.optimize.linear_sum_assignment`, sem uma implementacao
propria do solucionador. Para cada par track/candidato, define-se:

```text
s = sqrt(area_new / area_old)
d = ||center_new-center_old|| / min(sqrt(area_old), sqrt(area_new))
h = cosine(histogram_HS_old, histogram_HS_new)
C = (1-IoU) + d + 0,5*(1-h)
```

O histograma HS possui 12 x 8 bins, normalizado por norma L2, sem treinamento.
Pares inadmissiveis sao bloqueados antes da atribuicao: `s` fora de [0,5; 2],
`d > 0,75` ou `h < 0,3`. Tracks sem observacao por mais de um segundo expiram;
novos IDs sao monotonicos dentro do video. Timestamps devem ser finitos e
estritamente crescentes. Nao ha atribuicao facial nos instantes ausentes.

A associacao global e o gerenciamento de tracks seguem principios de
tracking-by-detection discutidos em [SORT](https://arxiv.org/abs/1602.00763).
A inclusao de aparencia tem motivacao em
[Deep SORT](https://arxiv.org/abs/1703.07402). **Esta implementacao nao e SORT
nem Deep SORT**: nao contem filtro de Kalman, embedding aprendido ou
reidentificacao biometrica, e nao herda os resultados desses artigos.

Histogramas podem confundir pessoas com aparencia semelhante e variar com
iluminacao. Cortes entre pessoas visualmente parecidas nao sao garantidamente
detectados. O limite de um segundo tambem interrompe tracks quando a
amostragem e esparsa; ele devera ser validado em duracoes e cadencias distintas.

O plano de amostragem nao foi alterado: `sample_fps=5` define uma cadencia
nominal inicial e `max_frames=25` limita o total por video. Quando o video
contem mais pontos, o plano distribui 25 indices pelo intervalo; portanto,
a cadencia efetiva pode ser inferior a 5 Hz. Nao houve transcodificacao para
FPS fixo. Os frames sao padronizados ate 640 pixels no maior lado, preservando
aspecto, e nao convertidos para uma resolucao retangular unica. As derivadas
usam tempos efetivos frame/FPS. Mesmo numero de frames nao significa mesma
duracao observada nem mesma banda temporal: isso exige controle experimental.

### 4.3. Corpo e fundo

Nas novas inferencias, a mascara de pessoa e ajustada ao tamanho do frame,
com interpolacao nearest-neighbor para rotulos binarios. O fundo e
`M_background = 1 - M_person`. O corpo associado a uma face usa a intersecao
entre mascara de pessoa e bbox corporal. A mascara e serializada em RLE
alternado zero/um, ordem de memoria C, com dimensoes explicitas e validacao
do comprimento total. A reconstrucao e exata na resolucao persistida.

O extrator usa essas mascaras, inclusive quando nao ha face confirmada.
Portanto, um perfil perdido pelo Landmarker nao transforma automaticamente
a pessoa inteira em fundo. O modelo local informa o rotulo binario `selfie`.
Saidas multiclasse sem semantica explicita de fundo sao rejeitadas, evitando
assumir silenciosamente que o canal zero representa pessoa.

Isso nao implementa segmentacao por instancia. Duas pessoas conectadas ou
ocluindo-se ainda podem compartilhar pixels de corpo; bbox corporal pode
conter partes nao correspondentes ao individuo. O fallback geometrico
continua identificado como tal. A migracao de JSON antigo nao inventa a
mascara que nunca foi salva: usa a aproximacao antiga explicitamente marcada.

### 4.4. Integridade do cache

A assinatura de nova inferencia inclui politica regional, codigo de metadata,
cadencia, quantidade maxima de frames, frequencia de deteccao, limites de
faces/confianca e hashes dos modelos. Na extracao de sinais, o fingerprint
inclui o conteudo integral do JSON e os modulos espaciais/multidominio usados.
Assim, remocao de uma face pode invalidar tambem o fundo e os contrastes
contextuais do mesmo video; nao se reutiliza apenas a linha facial corrigida.

A migracao possui checkpoints por video com hashes do video, JSON anterior,
politica, codigo e produtos JSON/Parquet/mapeamento. Publica o checkpoint
somente apos os produtos terem sido gravados. Na retomada, produtos ausentes
ou com hash divergente sao recalculados. A Gold robusta conserva seus
checkpoints espaciais e temporais separados.

`generate-missing-metadata=false` significa consumir explicitamente os
metadados existentes da candidata, inclusive os migrados; nao certifica que
foram produzidos por nova inferencia com os modelos atuais. Com geracao
habilitada, a assinatura esperada de inferencia tambem e verificada.

## 5. Resultados efetivamente obtidos

### 5.1. Migracao de 30 videos

| Indicador | Anterior | Candidata migrada |
| --- | ---: | ---: |
| Frames amostrados | 747 | 747 |
| Observacoes rotuladas como rosto | 1.413 | 754 |
| Tracks faciais, somados entre videos | 110 | 56 |
| Frames sem rosto confirmado na candidata | Nao comparavel pela politica permissiva | 40 |

Em 25 dos 30 videos houve reducao do numero de tracks. **Reducao de caixas
nao e medida de acuracia**: dentre as remocoes ha candidatos espurios e
possiveis faces verdadeiras sem confirmacao. A amostra foi selecionada para
auditar problemas, nao para representar a prevalencia natural do DF26.

Nos paineis inspecionados dos casos 03, 15 e 27, as caixas persistentes de
fundo/roupa deixam de dominar o rosto, e o interlocutor conserva um track nos
instantes apresentados. Permanecem deteccoes espurias confirmadas pelo
Landmarker em alguns outros instantes e videos: a malha nao e verdade-terreno.

### 5.2. Nova inferencia em 12 videos

Os mesmos videos tinham 582 observacoes faciais e 44 tracks na versao
anterior. A nova inferencia produziu 265 observacoes e 19 tracks em 298
frames; 42 frames ficaram sem face confirmada. Tres controles frontais
preservaram 25 observacoes e um track cada.

O caso 26 permaneceu sem face nos 24 frames, apesar do rosto de perfil
visivel. Os casos 13 e 22 tiveram nove frames sem confirmacao cada. Isso
torna obrigatoria a avaliacao de recall por pose e impede afirmar que a
politica atual ja pode ser congelada. Uma alternativa detector-only validada
por keypoints, corroboracao e suporte temporal ou outro modelo para perfis
deve ser estudada em desenvolvimento, sem simplesmente restaurar todos os
candidatos antigos. Nenhuma alternativa desse tipo foi implementada aqui.

Os paineis de segmentacao confirmam visualmente que a pessoa continua fora
do fundo mesmo no caso 26, independentemente da falha facial.

### 5.3. Sinais, temporalidade e Gold

O smoke exercita todas as familias A-E em tres videos de desenvolvimento
(dois falsos e um real), reconstruindo Silver e Gold em diretorios separados.
Ele e uma verificacao operacional, nao uma amostra para medir classificacao.
Sua Gold robusta possui 27 linhas regionais e 651 colunas: 285 atributos
espaciais, 324 temporais e 42 campos de controle. O aumento de duas colunas
frente as 649 anteriores corresponde a versao/fingerprint da politica de ROI,
nao a novas variaveis preditoras. Os contratos passaram, sem duplicatas,
infinitos, comerciais no treino ou temporais preenchidos sem suporte.
Na retomada foram reutilizados os tres videos, sem nova extracao por frame
nem reagregacao espacial/temporal. A candidata robusta tambem reutilizou seus
tres checkpoints. A migracao dos 30 JSON foi retomada sem nova decodificacao.

Um smoke adicional exerceu as mascaras nativas reais de um frame em todas
as familias A-E, produzindo cinco regioes e nenhum infinito. Ele verifica
o encaminhamento RLE -> extrator, nao a temporalidade de um unico frame.
As formulas LBP, Sobel, Laplaciano, SIFT, patches, residuo, FFT e fotometria
nao foram alteradas. A mudanca e nos pixels e nas series que as alimentam.

Na Gold robusta permanecem a mediana espacial e as medianas absolutas de
d1/d2 por segundos, com suporte por descritor. Unir IDs corretamente pode
aumentar suporte; rejeitar ROIs indevidas pode reduzi-lo. Nenhum resultado
temporal antigo deve ser copiado para uma nova serie com identidade diferente.

Nao foi reconstruida a Gold completa de 1.897 videos elegiveis nem a de
2.691 videos totais. Nao se promoveu o piloto a dataset final de treinamento.
O baseline e a candidata robusta anterior permanecem disponiveis.

## 6. Evidencias e reproducao

Relatorios numericos:

- `data/df26/regions_v2_pilot/region_comparison.csv`;
- `data/df26/regions_v2_pilot/mappings/`, por frame e ID;
- `data/df26/regions_v2_fresh/fresh_comparison.csv`;
- `data/reports/df26_regions_v2/`, paineis antigos/novos e mascaras reais.
- `data/reports/df26_regions_v2/runtime_snapshot.json`, versoes observadas do
  ambiente e hashes dos tres modelos; e um registro de proveniencia, nao um
  lockfile nem uma comprovacao de reproducao entre maquinas.

Trilha DVC separada, com um worker no smoke para limitar RAM:

```bash
dvc repro --single-item pipelines/df26_regions_v2/dvc.yaml:migrate_pilot
dvc repro --single-item pipelines/df26_regions_v2/dvc.yaml:smoke_manifest
dvc repro --single-item pipelines/df26_regions_v2/dvc.yaml:smoke_features
dvc repro --single-item pipelines/df26_regions_v2/dvc.yaml:robust_smoke
dvc repro --single-item pipelines/df26_regions_v2/dvc.yaml:fresh_pilot
dvc repro --single-item pipelines/df26_regions_v2/dvc.yaml:native_mask_smoke
dvc repro --single-item pipelines/df26_regions_v2/dvc.yaml:validate_smoke
python -m pytest tests -q
```

Esses comandos nao executam download nem substituem a Gold antiga. A trilha
principal, quando reproduzida com o novo codigo, pode invalidar metadados e
sinais anteriores; **nao usar sua reproducao como uma migracao sem custo**.
Para ampliar o processamento, usar diretorios candidatos e validar primeiro
a perda de perfis. Registrar no Git codigo/parametros/locks e fazer `dvc push`
e necessario para transportar os resultados a outra maquina via remote.
Nao houve publicacao MinIO nem commit automatico nesta entrega.

## 7. Pendencias priorizadas para o artigo

| Prioridade | Implementacao ou estudo | Complexidade | Aceite cientifico |
| --- | --- | --- | --- |
| P0 | Anotacao independente de ROIs e IDs, incluindo perfis, oclusoes, duas pessoas e casos corretos | Media/alta | Protocolo de anotacao, concordancia e conjunto de avaliacao separado do ajuste |
| P0 | Recuperacao conservadora de perfis sem reabrir falsos rostos | Alta | Precision/recall por pose e comparacao pareada com o baseline |
| P0 | Medir fragmentacao, trocas de ID e qualidade de associacao | Media/alta | IDs reais anotados; metricas de tracking, nao apenas numero de tracks |
| P0 | Validar mascara corporal e atribuicao por individuo | Alta | IoU/Dice anotados e casos de sobreposicao entre pessoas |
| P1 | Reprocessar os videos afetados e consolidar Gold v2 completa | Alta em processamento | Nenhuma mistura de politicas; contratos, hashes e retomada conciliados |
| P1 | Repetir EDA de cobertura, extremos, constantes e correlacao | Media | Resultados estratificados por classe, cenario, pose, regiao e gerador |
| P1 | Repetir comparacoes espaciais/temporais com cobertura e origens completas | Media | Mesmos grupos/coortes; relatar retencao diferencial e efeito de imputacao |
| P1 | Auditar dependencia por pessoa, canal e video-fonte | Media/alta | Evitar que trechos relacionados atravessem treino e avaliacao |
| P1 | Fixar ambiente e testar reproducao em outra maquina | Media | Versoes exatas/container, hashes dos pesos, DVC pull e tolerancias numericas verificadas |
| P2 | Congelar sinais, representacao, parametros e limiar de decisao | Media | Registro previo ao teste externo, incluindo fallback por indisponibilidade |
| P2 | Benchmark LOGOS completo com reais e falsos no teste externo | Alta | Familia nao vista, origens separadas, nenhum ajuste pelos escores externos |
| P2 | Benchmark comercial final e modelos visuais/sequenciais de referencia | Alta | Comercial somente avaliacao; mesmos videos e regras, sem retuning |

Nao e prioridade adicionar muitas familias ou atributos antes de resolver
essas condicoes de observabilidade. Reflexos oculares fisicos, sombra fisica,
novos lags, fluxo optico e redes sequenciais permanecem fora desta entrega.

## 8. Testes e comparacoes ainda necessarios

Os testes automatizados cobrem regressao de nomes de modelos, NaN/zero,
suporte temporal, exclusao de comerciais no ajuste, transformadores,
deduplicacao, ordem de candidatos, expiracao e nao reciclagem de IDs,
limites geometricos/aparencia, cache por regiao, ausencia sem face central,
RLE e fundo segmentado. O piloto real verifica que os modelos locais executam.
Nesta entrega, a suite completa passou com 65 testes e o notebook foi
executado com 28 celulas sem erros. Os paineis de ROI e mascara foram
inspecionados; isso nao equivale a anotacao independente de todos os frames.

Isso nao substitui os seguintes experimentos:

1. **Deteccao e tracking:** avaliacao anotada, com intervalos de confianca;
   medir faces verdadeiras perdidas, falsos candidatos, trocas e fragmentacao.
   Comparar sem filtro, filtro sem aparencia e politica completa; incluir
   cruzamento, retorno apos oclusao e cortes entre pessoas semelhantes.
2. **Robustez operacional:** interromper durante escrita, simular arquivos
   truncados, alterar modelos/ROIs/configuracoes e verificar invalidacao exata.
   Exercitar falta de modelo, falha de decoder, video sem pessoas, fundo vazio,
   cadencias irregulares, multiplas resolucoes e limites de RAM.
   Registrar tambem tempo/RAM por etapa e perfilar operacoes repetidas por
   frame antes de ampliar o processamento. Qualquer otimizacao deve preservar
   numericamente as metricas; esta entrega nao substituiu extratores por
   implementacoes mais rapidas nem demonstrou equivalencia entre ambientes.
3. **Sinais e temporalidade:** ablar familias, regioes, resumos d1/d2,
   mediana versus media/desvio, clipping versus flags, imputacao e quantidade
   de frames. Avaliar controles quality-only e temporal embaralhado sem usar
   essas comparacoes para escolher pelo teste final.
   Comparar tambem mascaras segmentadas versus bboxes, pois contornos da
   mascara podem produzir assinaturas espectrais/gradientes do proprio
   pre-processamento. Controlar duracao, intervalo efetivo entre amostras,
   compressao/codec, resolucao, iluminacao e desfoque antes de atribuir
   separacao exclusivamente ao processo de geracao sintetica.
4. **Independencia:** registrar e remover sobreposicao de fontes/identidades,
   comparar por cenario e gerador e verificar confiabilidade das classes e
   pareamentos. Avaliar o efeito de qualidade de deteccao como confundidor.
5. **Modelagem:** comparar referencias tabulares simples e nao lineares com
   o mesmo conjunto de desenvolvimento. Para modelos com memoria/representacao
   aprendida, declarar diferencas de entrada, pre-treino, quantidade de frames
   e custo computacional; nao chamar entradas diferentes de comparacao isolada
   do classificador. Lags podem ser uma ablação posterior, nao substituem IDs.
6. **Inferencia estatistica:** AUC-ROC, PR-AUC, sensibilidade/especificidade,
   balanced accuracy e limiar escolhido no desenvolvimento; calibracao se
   forem reportadas probabilidades. IC por origem, varias sementes e
   variabilidade de retreinamento; reportar efeitos, multiplos contrastes e
   limitacoes. Bootstrap condicionado a um modelo nao estima todo esse risco.
7. **Avaliacao final:** congelar previamente o protocolo; executar LOGOS
   externo com reais reservados e benchmark comercial sem ajuste. Declarar
   exposicao historica de qualquer teste ja consultado. Comparacoes com
   detectores externos exigem pesos, licencas e entradas reproduziveis.

## 9. Decisao atual

A melhoria de integridade foi implementada e a observabilidade aumentou,
incluindo a descoberta de uma falha real de encaminhamento das mascaras.
O proximo bloqueio e **recall facial por pose e validacao independente das
ROIs/IDs**, antes do processamento integral. AUC anterior favoravel nao
compensa uma regiao semanticamente incorreta, e a reducao de caixas tambem
nao comprova que a nova deteccao seja melhor. O congelamento permanece aberto
por criterios verificaveis, nao por falta de novos algoritmos de classificacao.
