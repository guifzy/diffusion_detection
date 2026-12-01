# Plano de consolidacao regional, classificacao e artigo final

> **Status em 01/12/2026: documento histórico.** O método foi congelado (`595b587`), pontuado em 01/12/2026 e complementado pelas Emendas 1 e 2. O texto abaixo preserva o que era verdade na data em que foi escrito; afirmações como "não congelado" ou "ainda não executado" valem só para essa data. **Fonte de verdade atual:** [consolidado_projeto.md](consolidado_projeto.md).

Data: 18 de novembro de 2026.
Status: planejamento; nao implementa uma nova arquitetura nem altera o artigo.

Inicio da execucao em 23 de novembro de 2026: etapa P1 em andamento.
A auditoria temporal do pacote foi implementada e executada; a revisao humana
continua pendente. Resultados e comandos em
[Execucao da etapa 1](execucao_etapa1_regioes_timestamps.md). As demais etapas
nao foram implementadas por este inicio de execucao.

Atualizacao de 24 de novembro de 2026: auditoria ampliada para 96 videos
adicionais de desenvolvimento; todos compativeis na janela inicial. A politica
de falhas esta documentada como candidata; P1 segue aberta.

Avanco em paralelo a anotacao: [piloto P2-P4](piloto_representacao_regional.md)
com auditoria de inventario, visao por tipo regional e tres relacoes
sincronizadas. Nao houve treinamento nem escolha de arquitetura.

Seguimento: [piloto pareado e fusao OOF](piloto_regional_desenvolvimento.md).
A implementacao candidata de P5 nao equivale a selecao da arquitetura.

P6 em desenvolvimento: [comparacao exploratoria pareada](piloto_comparacao_p6.md).
O endpoint do piloto nao substitui o endpoint do benchmark confirmatorio.

Seguimento de P6: [controle de disponibilidade](piloto_p6_controle_disponibilidade.md),
com terceira rodada pareada, cobertura igualada e variante sem flags relacionais.

## 1. Decisao de escopo

Atualizacao posterior aos pilotos: o [adendo de revisao parcial e comparacao
temporal](protocolo_temporal_e_revisao_parcial.md) fixa o contraste principal
do benchmark. As comparacoes regionais da P6 permanecem de desenvolvimento.

Manter os resumos temporais atuais e investigar como preservar informacao
regional e inter-regional. Nao introduzir treinamento por frame, lags, LSTM,
TFT, novas redes visuais ou novas familias de sinais nesta etapa.

A candidata principal e composta por especialistas por tipo de regiao e fusao
regularizada dos escores com um bloco compacto de relacoes entre regioes.
Isso e uma hipotese experimental, nao uma superioridade comprovada. A escolha
final depende de comparacoes no desenvolvimento, antes do teste final.

As decisoes deste documento precisam ser reconciliadas com
`methodology/protocol.json` antes do congelamento. As alteracoes propostas nao
passam a integrar o protocolo executavel apenas por constarem neste plano.

## 2. Arquitetura dos dados

| Artefato | Unidade da linha | Finalidade |
| --- | --- | --- |
| Bronze e manifesto | Video | Origem, classe, licenca, elegibilidade e hashes |
| Silver de sinais | Video, frame, regiao e track | Evidencia detalhada e calculos sincronizados |
| Gold regional canonica | Video, tipo de regiao e track | Resumos espaciais/temporais e suporte |
| Visao regional de modelagem | Video e tipo de regiao | Entrada de cada especialista, sem pooling entre tipos |
| Gold relacional | Video e par regional/associacao | Relacoes predefinidas, suporte e motivos de ausencia |
| Matriz de fusao | Video | Escores regionais OOF, relacoes e disponibilidade |
| Registro de previsoes | Video e execucao | Escore final, classe, split, origem e versao |

Tipos regionais iniciais: rosto completo, olhos, boca, corpo e fundo. O par de
olhos continua sendo a regiao atualmente implementada; nao se promete distinguir
olho esquerdo/direito sem mudar a extracao.

`video_id`, `track_id`, nomes de arquivo, gerador e origem nao entram como
variaveis preditivas. Identificadores servem para joins, agrupamento e auditoria.
`region_type` encaminha a linha ao especialista correto. O rotulo e do video:
um escore regional nao constitui anotacao de manipulacao naquela parte.

A quantidade atual e de 285 atributos espaciais e 324 temporais candidatos,
antes da selecao de cobertura/constancia por treino. O numero final depende da
auditoria do inventario e da selecao. Nao prometer exatamente 609 atributos por
especialista ou quantidade fixa de colunas finais antes dessas verificacoes.

## 3. Execucao em ordem de dependencia

### P0. Preservar referencia e registrar escolhas

- Complexidade: baixa.
- Onde: Git, manifesto de artefatos, protocolo e relatorios de prontidao.
- Acao: registrar commit de partida, hashes de modelos/dados/configuracoes e
  resultados historicos; manter saidas novas em diretorios separados.
- Aceite: baseline identificavel e restauravel, sem sobrescrever Gold/Silver.
- Recalculo: nenhum.

### P1. Validar regioes e eixo temporal da candidata

- Complexidade: alta, com dependencia de revisao humana.
- Onde: `src/research/review.py`, `src/shared/video.py`, metadata e contratos.
- Acao: concluir o pacote humano, avaliar face, pessoa/fundo e IDs, e verificar
  timestamps nativos, duracao real e compatibilidade com a janela de 4 s/20
  observacoes. O uso de frame/FPS nominal ainda nao comprova CFR.
- Definir politica para videos curtos, VFR, decode incompleto e ausencia de
  regiao. Medir exclusoes por classe, origem e gerador; nao exclui-las em silencio.
- Conferir olhos/boca em um subconjunto: o pacote humano atual anota rostos e
  silhuetas, nao certifica diretamente a qualidade de todas as sub-regioes.
- Aceite: criterios operacionais atendidos ou escopo/falhas explicitamente
  registrados. Reajuste guiado pelos erros da validacao exige nova validacao
  independente. Insuficiencia de perfis nao equivale a aprovacao.
- Recalculo: auditoria nao exige Gold nova. Mudanca de politica regional ou
  timestamps pode exigir metadata, sinais e agregacoes novas.

### P2. Auditar inventario e comparabilidade entre regioes

- Complexidade: media.
- Onde: `src/shared/features/`, inventario de sinais e projecao Gold.
- Acao: mapear cada atributo para formula, unidade, mascara, recorte, tipo
  regional real e dependencias. Distinguir nomes internos como `face` da regiao
  anatomica da linha: um contexto local nao deve ser interpretado como rosto
  completo apenas pelo prefixo.
- Verificar contrastes ja calculados, quais chegam a Silver/Gold, filtros de
  prefixos e possiveis duplicatas. Nao assumir que todo atributo extraido entra
  na matriz de treinamento.
- Separar sinais comparaveis de contagens dependentes de area, angulos,
  histogramas, descritores contextuais e sinais com mudanca de escala por ROI.
- Aceite: dicionario versionado com inclusao/exclusao e justificativa, testes de
  nomes e denominadores, sem selecao motivada pela performance no teste.
- Recalculo: catalogo nao; alteracao de projecao requer Gold nova. Atributo nao
  persistido pode exigir reextracao Silver dos videos afetados.

### P3. Criar a visao regional sem apagar a anatomia

- Complexidade: media.
- Onde: projecao Gold em `src/data_engineering/datasets/` e novo adaptador de
  modelagem em `src/ml/`; retirar a responsabilidade de treinamento do script
  de EDA gradualmente, sem refatoracao geral do repositorio.
- Acao: manter os resumos temporais por track e eliminar o pooling entre tipos
  de regiao na nova candidata. Derivar uma linha por video/tipo para especialistas.
- Politica inicial a testar: mediana entre tracks elegiveis do mesmo tipo, sem
  favorecer um video pelo numero de faces. A escolha precisa ser predefinida e
  confrontada com o escopo de pessoa predominante. Preservar a tabela por track.
- Aceite: nenhuma mistura rosto/olhos/boca/corpo/fundo; mesmo contrato no treino
  e inferencia; duplicatas e regioes desconhecidas causam erro explicito.
- Recalculo: Gold/visao nova; sinais compativeis por frame sao reutilizaveis.

### P4. Construir um bloco inter-regional compacto

- Complexidade: media/alta.
- Onde: novo agregador relacional a partir da Silver e catalogo separado.
- Acao: predefinir uma lista pequena de descritores e pares, inicialmente
  olhos-boca, rosto-corpo e rosto-fundo. Sub-regiao versus rosto fica como
  extensao controlada por sobreposicao e redundancia.
- Comparar a mesma definicao de sinal no mesmo frame e mesma associacao de
  pessoa quando aplicavel. Rosto-corpo usa a associacao existente, sem trata-la
  como segmentacao por instancia validada. Fundo e global ao frame.
- Operadores candidatos: diferenca assinada, modulo da diferenca e diferenca
  normalizada. Nao incluir automaticamente os tres para todos os sinais.
- Usar distancia circular para angulos; nao subtrair histogramas ou descritores
  heterogeneos sem uma distancia e normalizacao justificadas.
- Escolher epsilon por escala/unidade do descritor, com politica explicita para
  denominador proximo de zero, nao uma constante universal sem justificativa.
- Calcular a relacao em pares sincronizados e depois resumir por mediana; isso
  nao e igual a diferenca entre medianas calculadas separadamente. Nao introduz
  treinamento por frame nem altera d1/d2 existentes.
- Registrar n_pares, cobertura conjunta e motivo de ausencia. Proposta inicial:
  minimo de seis pares validos, sujeito a auditoria de cobertura no desenvolvimento
  antes de congelar. Nao imputar observacoes antes de calcular relacoes.
- Com varias pessoas, formar relacoes dentro da mesma associacao e so depois
  agregar; nao subtrair medias de pessoas diferentes sem correspondencia.
- Aceite: testes numericos, sincronizacao, ausencia, invariancia a ordem das
  linhas e protecao contra trocas de pessoa. Lista compacta fixada antes do teste.
- Recalculo: tabela relacional e matrizes dependentes; Silver compativel pode
  ser reutilizada se contem os descritores necessarios.

### P5. Implementar especialistas e fusao sem vazamento

- Complexidade: alta.
- Onde: `src/ml/`, artefatos de modelos e protocolo de avaliacao.
- Acao: cinco especialistas, um por tipo regional. Comecar com a mesma familia
  regularizada de referencia, mantendo pequena a busca de hiperparametros.
- Ajustar cobertura, remocao de constantes, imputacao, escala e clipping somente
  no treino de cada especialista/fold. Manter flags de extremos como diagnostico;
  sua inclusao preditiva e uma ablacao separada, nao mudanca automatica.
- Obter escores OOF com separacao por origem dentro do treino externo. Preparadores
  e especialistas devem ser reajustados em cada fold interno.
- Ajustar fusao linear regularizada aos escores OOF, bloco relacional e mascara
  explicita de disponibilidade. A fusao nao recebe previsoes in-sample dos
  especialistas nem valores/rotulos do teste externo.
- Para predizer o teste, reajustar especialistas no treino externo completo e
  usar a fusao aprendida sem retocar seus parametros. Documentar a diferenca entre
  previsoes OOF e modelos reajustados; calibracao eventual tambem e interna.
- Escores ridge nao sao probabilidades. Nao fazer media probabilistica deles nem
  afirmar calibracao sem verifica-la. Comparar com fusao simples apenas sob uma
  regra de escala/calibracao definida no desenvolvimento.
- Regiao completamente ausente nao gera um escore inventado. Imputacao dos
  escores faltantes e mascara sao aprendidas no treino; prever abstencao quando
  nao existir nenhuma evidencia regional/relacional utilizavel, e reportar sua taxa.
- Aceite: teste de isolamento por origem, ausencia regional, reexecucao, carga
  de modelo salvo e consistencia numerica treino/inferencia.
- Recalculo: matrizes, OOF, modelos e relatorios; sem nova extracao por isso.

### P6. Comparar representacoes e escolher no desenvolvimento

- Complexidade: alta.
- Comparadores fixos: A, pooling anterior; B, colunas por regiao com modelo
  regularizado; C, especialistas com fusao de escores; D, especialistas com
  escores e relacoes. Os especialistas isolados sao diagnosticos secundarios.
- Mesmas origens, populacao, folds, atributos-base, tratamento de ausencias e
  orcamento de ajuste. Se houver exclusoes inevitaveis, publicar retencao e
  analise na coorte comum, sem esconder a populacao original.
- Nao presumir que 3.045 colunas sejam inviaveis. A concatenacao e um comparador
  serio porque pode preservar interacoes perdidas pelos especialistas.
- Registrar comparacao primaria candidata D versus C, para testar contribuicao
  relacional. Antes de executar, fechar se o endpoint sera AUROC por video com
  media macro por gerador ou outro agregado, e como calcular sua incerteza.
- Usar particoes aninhadas por origem; OOF de fusao pertence apenas ao treino da
  avaliacao externa. Bootstrap pareado deve reamostrar origens preservando suas
  versoes reais/falsas e os mesmos sorteios entre metodos. IC condicional aos
  modelos ajustados nao estima toda a variacao de repetir o treinamento.
- Predefinir o criterio: ganho consistente, incerteza, estabilidade por gerador,
  disponibilidade, custo e complexidade. Se nao houver beneficio convincente,
  preferir a solucao mais simples. Nao impor margem numerica apos olhar resultados.
- Qualquer selecao de arquitetura/lista de sinais/hiperparametros fica no
  desenvolvimento. Nao escolher a vencedora pela reserva ou pelos comerciais.
- Aceite: decisao registrada, com falhas e comparacoes negativas preservadas.
- Recalculo: modelos/OOF/relatorios e apenas projecoes que mudarem.

### P7. Congelar e integrar a execucao definitiva

- Complexidade: media/alta.
- Onde: protocolo, configuracao, contratos, entrada de pipeline e DVC.
- Acao: fixar arquitetura, dicionario, pares, suporte, parametros, splits,
  estimadores, endpoint, sementes e politica de ausencia/abstencao.
- Consolidar uma entrada operacional com estagios separados: metadata, sinais,
  agregacao regional, relacoes, contratos, matrizes, treinamento e avaliacao.
  A liberacao em massa deve depender dos criterios cientificos e tecnicos, nao
  apenas da remocao manual de uma trava de piloto.
- Testar dependencias DVC, gravacao atomica, retomada por video, memoria limitada
  e invalidacao seletiva: mudar fusao nao reextrai frames; mudar ROI invalida
  sinais e produtos derivados. DVC cache nao e backup remoto automatico.
- Registrar ambiente cientifico e tambem ingestao/orquestracao; o lock CPU atual
  nao cobre sozinho toda a infraestrutura. Verificar restore de dados e pesos,
  dentro das restricoes de redistribuicao/licenca, em ambiente separado.
- Aceite: commit/tag revisados, hashes completos, backup verificado, restauracao
  testada e smoke de ponta a ponta com reais/falsos, regioes ausentes e retomada.
- Recalculo: baseline preservado. Congelamento nao executa o benchmark final.

## 4. Caminho restante ate o artigo final

| Ordem | Entrega | Complexidade | Condicao de conclusao |
| --- | --- | --- | --- |
| 1 | Revisao humana e timestamps | Alta | P1 encerrada sem ambiguidade sobre limitacoes |
| 2 | Dados regionais/relacionais e treinamento candidato | Alta | P2-P5 testadas em piloto |
| 3 | Comparacao interna e congelamento | Alta | P6-P7 encerradas; protocolo prospectivo registrado |
| 4 | Processamento definitivo | Alta operacional | Nova Silver/Gold validada, sem substituir o baseline |
| 5 | EDA final de desenvolvimento | Media/alta | Cobertura, extremos, redundancia e regioes catalogados |
| 6 | Benchmark congelado | Alta | Resultados por video/origem/gerador, sem ajuste pelo teste |
| 7 | Ablacoes e controles predefinidos | Alta | Contribuicoes e confundidores quantificados |
| 8 | Replicacao e pacote de pesquisa | Media/alta | Resultados recuperaveis por terceiro/ambiente separado |
| 9 | Plano aprovado de atualizacao do artigo | Media | Autor aprova mudancas no .tex antes da edicao |
| 10 | Redacao, revisao e submissao | Alta | Texto, tabelas, figuras e codigo correspondem a mesma versao |

As etapas 4-5 nao autorizam alterar escolhas congeladas silenciosamente. Se uma
falha de contrato exigir correcao, versionar a alteracao e invalidar os produtos
afetados. Nova descoberta no desenvolvimento pode motivar nova versao; o teste
consultado nao volta a ser inedito.

### 4.1. Processamento definitivo

Preservar Bronze/downloads. A mudanca anterior de ROIs e da janela observacional
exige nova Silver de metadata/sinais e nova Gold. Gerar os dados em diretorios
versionados, primeiro em lote pequeno e depois em lotes retomaveis. Este plano
regional nao exige uma segunda reextracao se suas entradas ja estiverem corretas
e completas; implementar os requisitos antes de liberar o processamento em massa.

### 4.2. EDA e ausencia/extremos

Auditar distribuicao de classes, origens e geradores; frames/pares validos;
ausencias, IQR degenerado, constantes, extremos e correlacoes por regiao/familia.
Flags por frame permanecem em tabelas auxiliares e valores nao sao removidos
automaticamente. Documentar quantos eventos sao atenuados pelos resumos.

Relacoes pequenas entre olhos/boca/corpo nao sao definidas a priori como fraude.
Investigar dependencia de escala, area, materiais, compressao, iluminacao,
profundidade e sobreposicao de mascaras. Uma diferenca assinada e combinacao
linear de atributos ja concatenados; nao alegar nova informacao independente
so por cria-la. Modulos/normalizacoes impõem outras representacoes, cuja utilidade
tambem precisa de ablacao.

### 4.3. Benchmark, controles e comparacoes

- Avaliacao final LOGOS com familia de gerador excluida e origens reservadas,
  incluindo reais e falsos no teste. Nao confundir OOF das familias restantes
  com teste sobre a familia excluida.
- Geradores comerciais apenas para avaliacao; sem uso em fit, selecao de sinais,
  calibracao ou escolha de arquitetura. Exposicao historica a EDA/testes
  exploratorios comerciais precisa ser declarada, nao chamada de teste intocado.
- Ablacoes: espacial versus espacial+temporal; C versus D; retirada de fundo,
  corpo e sub-regioes; blocos de sinais; sensibilidade a ausencia e clipping.
- Controles: qualidade/disponibilidade isolada, movimento/compressao/resolucao,
  mascara/ROI degenerada e real-versus-real. Se o DF26 nao disponibilizar origens
  reais independentes suficientes, registrar a impossibilidade do controle e
  considerar outro corpus real; nao inventar independencia entre cenarios.
- Comparar baselines externos/mercado apenas quando pesos, licencas e entradas
  permitirem. Fixar suas versoes e configuracoes. Avaliar os mesmos videos e
  reportar falhas/cobertura; numero publicado em outra base nao e comparacao direta.
- Endpoints secundarios: AP/curva PR, ROC e sensibilidade/especificidade/FPR em
  limiar escolhido somente na validacao, com prevalencia e incerteza explicitadas.
  EER, F1, calibracao e probabilidades de producao so se justificados e descritos.
- O teste nao serve para fixar o limiar. Sem calibracao/limiar selecionado, relatar
  escores e ranking, nao prometer probabilidade de falsidade ou decisao operacional.
- LSTM/CNN temporal, lags e representacoes aprendidas ficam para extensao planejada,
  nao bloqueiam este escopo tabular. Generalizacao externa e comparacao justa com
  baselines sao mais urgentes que multiplicar arquiteturas sem controle.

### 4.4. Material para redacao

Preparar inventario definitivo de sinais/formulas, pseudocodigo, fluxograma,
tabela de populacoes/splits, esquema Gold, decisoes de ausencia/extremos,
procedimento de OOF/fusao, definicoes de metricas/ICs e custos computacionais.
Exportar tabelas e figuras a partir dos mesmos arquivos de previsoes versionados.

Selecionar imagens forenses com regra registrada, incluindo sucesso e falha;
nao apresentar so exemplos favoraveis. Escores regionais e imagens filtradas nao
constituem prova causal de onde a manipulacao ocorreu. Relatar tambem resultados
negativos e limitacoes de mascara, sobreposicao, rotulos fracos e corpus.

Nenhuma edicao do `.tex`, PDF ou figuras do artigo sem consulta e plano aprovado.

### Rodada prospectiva anterior ao JSON humano

O [protocolo da nova rodada](protocolo_p6_novas_origens.md) especifica
um teste de desenvolvimento separado dos nove pares anteriores. O endpoint
e concordancia intrapar, nao a AUROC do benchmark. Para reproduzir, na raiz:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m src.research.regional_followup
.venv/bin/python -m src.research.benchmark_preflight
.venv/bin/python -m src.research.regional_followup_audit
```

Requer o manifesto DF26 local, os videos de desenvolvimento selecionados, os
modelos do protocolo, o inventario privado de origens do pacote de revisao
(sem anotacoes) e as saidas dos nove pares historicos. Para reconstruir estes
pares quando ausentes, usar `python -m src.research.regional_development --rounds 3`
no ambiente do projeto. As contagens do preflight usam apenas o manifesto
e nao asseguram cobertura apos extracao. O ensaio de restauracao verifica os
arquivos do novo piloto localmente, sem publicar dados ou testar backup remoto.

Antes da suite principal: concluir revisao humana, reconciliar o comparador
regional com o endpoint confirmatorio temporal ja registrado no protocolo,
fixar a regra de abstencao/denominadores e validar a unidade de origem
(clipe versus material original). Registrar em versao revisada antes de
observar desempenho reservado. A rodada nao altera o protocolo usado no
pacote de anotacao.

Congelamento tecnico e requisito de rastreabilidade, nao garantia de aceitacao
editorial ou superioridade sobre modelos de mercado.

## 5. Fundamentacao e limites de transferencia

- [Tolosana et al., 2022, DeepFakes detection across generations](https://doi.org/10.1016/j.engappai.2022.104673): modelos regionais e fusao; desempenho entre bases continua um desafio.
- [Kawabe et al., 2023, Dynamic Ensemble Selection](https://doi.org/10.3390/electronics12183932): especialistas em partes faciais e combinacao conforme disponibilidade; nao valida nosso ridge ou nossas mascaras.
- [Guarnera et al., 2024, DCT-based Approach with Patch-level Analysis](https://doi.org/10.2352/EI.2024.36.4.MWSF-333): atributos espectrais explicitos e comparacao de regioes; DCT nao e nossa FFT.
- [Uddin et al., 2026, Face2Parts, preprint](https://arxiv.org/abs/2603.26036): dependencias entre niveis e partes faciais; nao demonstra beneficio de diferencas artesanais no DF26.
- [Michels et al., 2026, v2](https://arxiv.org/abs/2607.00948v2): vieses de amostragem e movimento motivam controles, nao uma promessa de que 4 s/5 Hz os elimina.
- [Cakiroglu et al., 2026, v2](https://arxiv.org/abs/2606.31004v2): identidade do corpus e controles real-versus-real/externos; nao transferir resultados publicados para este pipeline.

A evidencia fundamenta a pergunta cientifica e o desenho dos comparadores.
Formulas, pares regionais, limiares de suporte e arquitetura final continuam
sendo decisoes deste estudo, a justificar e testar prospectivamente.
