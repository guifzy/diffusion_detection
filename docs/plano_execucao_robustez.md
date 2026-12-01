# Plano de execucao restrito: robustez antes da modelagem

> **Status em 01/12/2026: documento histórico.** O método foi congelado (`595b587`), pontuado em 01/12/2026 e complementado pelas Emendas 1 e 2. O texto abaixo preserva o que era verdade na data em que foi escrito; afirmações como "não congelado" ou "ainda não executado" valem só para essa data. **Fonte de verdade atual:** [consolidado_projeto.md](consolidado_projeto.md).

Data: 4 de novembro de 2026.

Seguimento executado: [auditoria de congelamento](relatorio_auditoria_congelamento_df26.md).
A auditoria concluiu os controles internos e identificou falhas de ROI/IDs;
a correcao delimitada dessas falhas passa a ser o proximo bloqueio, antes de
novos sinais ou avaliacao comercial. A Gold anterior foi preservada.

Status: implementacao executada em uma candidata separada; resultados,
limites e pendencias em [relatorio_robustez_df26.md](relatorio_robustez_df26.md).
O metodo ainda nao foi congelado. Este documento define
o escopo ativo e substitui a sequencia de execucao do
[estudo ampliado](plano_robustez_eda_temporalidade.md), que permanece como
referencia bibliografica e alternativas futuras.

## 1. Resultado esperado

Produzir uma versao candidata da Gold de treinamento com cobertura auditavel,
agregacoes menos sensiveis a extremos e temporalidade calculada apenas sobre
pares e triplas sustentados pelos dados. Comparar essa versao com a atual sob
o mesmo protocolo de desenvolvimento antes de escolher a representacao.

Preservar Bronze, videos, modelos MediaPipe, metadados e sinais ja extraidos
por frame. A etapa exige reagregacao de tabelas Silver e escrita de uma Gold
candidata separada, nao nova extracao dos sinais nos videos. O custo real
sera medido em um piloto; nao ha estimativa de tempo validada.

## 2. Escopo fechado

| Incluido agora | Fora desta etapa |
| --- | --- |
| Assinaturas separadas por etapa e retomada | Mudanca de detector, landmark ou segmentador |
| Cobertura e suporte por descritor | Novas familias de sinais e nova amostragem |
| Tratamento de NaN/Inf e imputacao no treino | Interpolacao temporal generalizada |
| Mediana espacial e diagnostico de extremos | Remocao automatica de flashes ou exposicao extrema |
| Derivadas com controle de gaps e suporte | Lags, autocorrelacao nova, janelas e espectro temporal |
| Dois resumos temporais robustos por descritor elegivel | catch22, tsfresh, MiniROCKET, LSTM, TFT e CNN |
| Comparacao controlada com baseline tabular | Busca ampla de modelos e hiperparametros |
| Trava de comerciais durante ajuste | Benchmark comercial antes do metodo congelado |

A restricao de lags e janelas e de prioridade, nao de fundamento: primeiro
precisamos medir corretamente a temporalidade ja proposta. A literatura e
as alternativas ficam documentadas no estudo ampliado.

## 3. Ordem de execucao

### Etapa 1. Isolar cache e preservar o baseline

- **O que:** separar assinaturas de extracao por frame, agregacao espacial,
  agregacao temporal e projecao Gold. Registrar hashes e configuracao da versao
  atual antes de gerar a candidata.
- **Por que:** hoje `temporal_min_points` participa da mesma assinatura usada
  para validar os sinais por frame; uma mudanca temporal pode provocar
  reextracao desnecessaria. Mudar apenas a versao global tem risco semelhante.
- **Onde:** `src/config.py`, `src/data_engineering/datasets/gold.py`, contratos,
  parametros/dependencias DVC e testes de retomada.
- **Como:** assinatura de cada etapa depende de seus parametros e entradas;
  politica temporal nao altera assinatura de extracao. Migracao de cache antigo
  so ocorre apos verificar configuracao original, video, metadados e esquema.
  Nao aceitar cache apenas porque o arquivo existe. Artefatos incompatíveis
  ficam explicitamente identificados, com motivo.
- **Recalculo da Gold:** nao nesta etapa; muda a gestao de dependencias.
- **Aceite:** teste comprova que alterar a politica temporal invalida a
  agregacao e a Gold dependentes, mantendo extraidos os frames compativeis.

### Etapa 2. Auditar ausencias e extremos na Silver existente

- **O que:** criar tabela auxiliar por video/regiao/descritor com numero de
  observacoes, valores finitos, cobertura, intervalos, maior gap, fallback e
  extremos. Separar ausencia de valor zero e indefinicao matematica.
- **Por que:** a taxa de nulos dos atributos agregados nao informa quantos
  frames sustentam uma medida. IQR na Gold nao identifica o instante de um pico.
- **Onde:** auxiliar em `eda/` e contagens compartilhadas com os agregadores.
  Saidas em um novo diretorio de relatorios; nao alterar os resultados antigos.
- **Como:** leitura por video dos Parquets Silver, com reconciliacao entre
  frames planejados, metadados e observacoes. Quando nao houver evidencia do
  motivo da ausencia, usar `unknown`; nao inferir falha de decoder a partir de
  uma linha faltante. Registrar cobertura do track e do video separadamente.
- **Extremos:** calcular quantis e MAD por sinal/regiao; identificar o frame
  responsavel quando existir. Parametros usados para transformar dados sao
  aprendidos somente no treino. Nenhum extremo e removido por sua classe.
- **Recalculo da Gold:** nao; somente relatorios e tabelas auxiliares.
- **Aceite:** contagens conciliadas; zeros validos e ausencias diferenciados;
  auditoria visual pequena no desenvolvimento para casos com picos ou fallback.

Iluminacao e transicoes serao investigadas com as medidas fotometricas
persistidas e exemplos selecionados para auditoria. Isso nao equivale a
detectar todos os flashes ou cortes. Uma politica automatica completa desses
eventos exigiria outra etapa de leitura de video e fica fora do escopo atual.

### Etapa 3. Reagregar a representacao candidata

- **O que espacial:** selecionar a mediana entre frames dos mesmos descritores
  espaciais atualmente selecionados pela media. As medianas ja calculadas na
  Silver podem ser reutilizadas quando compativeis; caso necessario, reagregar
  os Parquets por frame. Manter nomes `_median`, sem chamar mediana de media.
- **Por que espacial:** reduzir a influencia de eventos isolados preservando
  os valores por frame para auditoria. A mediana pode perder eventos raros;
  por isso sera comparada a media, sem presumir superioridade.
- **O que temporal:** ordenar a mesma regiao/track por tempo, invalidar
  timestamps nao finitos ou repetidos, respeitar gaps e exigir suporte por
  operador. Nao imputar frames antes de calcular derivadas.
- **Como temporal:** manter as formulas atuais de d1 e d2 por segundos,
  usando apenas pares/triplas admissiveis. Definir o gap com a cadencia
  planejada, nunca com a mediana dos pontos sobreviventes. Mudanca conhecida
  de track ou de origem da deteccao impede continuidade silenciosa.
- **Politica candidata:** limite de gap de 1,5 vez o intervalo planejado e
  pelo menos seis valores validos por ordem para os resumos. Sao escolhas
  operacionais para piloto de cobertura no desenvolvimento, nao garantias
  estatisticas da literatura. Publicar o impacto de sua escolha.
- **Dois atributos temporais:** `median(abs(d1))` e `median(abs(d2))` para
  cada descritor temporal canonico atualmente elegivel. Eles preservam
  magnitude constante de mudanca, que o desvio sozinho pode perder, e
  reduzem a influencia de picos isolados. A mediana de d2 nao demonstra
  aceleracao fisica; descreve a curvatura temporal do descritor.
- **Controle:** recalcular tambem `d1_std` e `d2_std` com as mesmas regras
  de suporte em uma projecao comparativa. Nao anexar todas as variantes a
  uma unica Gold de treinamento.
- **Ausencias:** sem suporte, manter NaN e motivo; nunca converter uma
  estimativa de dispersao com um unico valor em evidencia de estabilidade.
- **Onde:** `src/shared/features/temporal.py`, selecao de agregados em
  `src/data_engineering/datasets/gold.py`, contratos e testes numericos.
- **Recalculo da Gold:** sim, reagregacao temporal da Silver por frame e nova
  projecao Gold. Nao exige videos nem execucao do MediaPipe.

O controle de gaps nao detecta cortes de cena que nao estejam anotados.
O artigo devera declarar essa limitacao, e as amostras auditadas podem revelar
se ela exige ampliar o escopo antes da avaliacao final.

### Etapa 4. Ajustar pre-processamento somente no treino

- **O que:** imputacao por mediana, escala robusta, tratamento de atributos
  indefinidos/constantes e limites de extremos como transformadores persistidos.
- **Por que:** impedir vazamento e tornar reproduzivel o tratamento recebido
  por cada conjunto. Uma observacao ausente nao deve virar zero arbitrario.
- **Como:** cobertura minima candidata de 60% no treino para manter uma coluna;
  retirar colunas totalmente ausentes ou constantes. Estimar mediana e IQR
  no treino. Comparar escala com e sem limitacao final de extremos, em um
  diagnostico secundario fixado previamente. Nao descartar videos por terem
  temporalidade ausente; fornecer uma regra de imputacao/indisponibilidade
  e reportar cobertura. Indicadores de ausencia sao primeiro um controle
  isolado, nao atributos do detector principal.
- **Onde:** transformador em `src/ml/`, com auxiliar de avaliacao em `eda/`
  e testes de ausencia de vazamento.
- **Recalculo da Gold:** nao; os parametros de treino e as matrizes de modelo
  sao derivados da Gold. Imputacao nao e gravada de volta na Gold cientifica.

### Etapa 5. Comparar mudancas sob protocolo fixo

Manter o Ridge historico como referencia. Usar o mesmo classificador de
referencia e os mesmos grupos para quatro projecoes incrementais:

| ID | Representacao | Pergunta principal |
| --- | --- | --- |
| B0 | Gold atual e baseline historico | Qual e a referencia registrada? |
| B1 | Mesmos descritores com medianas espaciais; sem temporalidade | Quanto informa a representacao espacial robusta? |
| B2 | B1 + desvios de derivadas com suporte/gaps corrigidos | A temporalidade atual se sustenta apos corrigir a medicao? |
| B3 | B1 + medianas absolutas das derivadas, com o mesmo suporte de B2 | A representacao temporal robusta acrescenta informacao? |

B1 versus B2 mede a contribuicao dos desvios; B2 versus B3 compara resumos;
B1 versus B3 sera o contraste principal de contribuicao temporal robusta.
B0 versus as outras versoes muda mais de um fator e nao isola uma causa.
Comparar tambem os espaciais atuais sem temporalidade, como controle da
troca de media por mediana, se for necessario atribuir esse efeito.

- **Como:** validacao interna agrupada nas origens permitidas de treino de
  cada LOGOS; nenhuma selecao no gerador externo ou nos comerciais.
  Selecionar configuracao e congelar antes de nova avaliacao externa.
- **Metricas:** AUC por video e gerador, cobertura, desempenho por qualidade
  e diferencas com bootstrap pareado por origem. Nao afirmar significancia
  apenas porque a AUC pontual aumentou. Registrar ICs, suporte e limitacoes.
- **Controles pequenos:** disponibilidade/qualidade isolada e embaralhamento
  temporal, com seeds fixas. Sao diagnosticos, nao provas causais de artefato.
- **Onde:** `eda/df26_eda.py`, testes de EDA/ML e relatorio separado da execucao
  anterior. O novo seletor precisa reconhecer os nomes medianos e nao apenas
  os sufixos de desvio usados atualmente.
- **Recalculo da Gold:** nao durante cada ajuste. Ler as projecoes uma vez e
  reutiliza-las nos folds; somente matrizes, modelos e relatorios variam.

## 4. Dimensionalidade e entrega final

A candidata preservara o grao video/regiao e a selecao atual de descritores.
Trocar um resumo espacial por outro e dois temporais por outros dois evita
multiplicar a largura da tabela. Se todos os descritores continuarem
disponiveis, a ordem de grandeza permanece a atual: 285 espaciais e 324
temporais. Contagens de suporte ficam principalmente na auditoria auxiliar.
O numero exato de colunas e linhas depende dos contratos e da cobertura
verificada; nao sera prometido um total sem construir o esquema.

Produzir a candidata em diretorio separado, com versao de politica e hashes
das entradas, sem sobrescrever os Parquets atuais. Depois da comparacao,
promover a representacao escolhida, atualizando o caminho/configuracao DVC;
nao executar novamente o extrator apenas para renomear a candidata.

## 5. O que sera recalculado

| Camada ou artefato | Acao nesta etapa |
| --- | --- |
| Downloads/Bronze | Reutilizar |
| Videos padronizados para extracao | Nao mudar amostragem ou tamanho |
| Metadados MediaPipe | Reutilizar |
| Sinais por frame na Silver | Reutilizar os compativeis, apos auditoria |
| Agregados espaciais | Reutilizar medianas existentes ou reagregar tabelas |
| Agregados temporais | Recalcular a partir da Silver por frame |
| Gold candidata | Gerar nova versao regional e de treinamento |
| Modelos/EDA | Refazer comparacoes, sem reutilizar metricas antigas como novas |

Se a auditoria encontrar frames ausentes, metadados incorretos ou extracao
incompativel, registrar os videos afetados e estimar uma correcao dirigida.
Esse achado nao autoriza presumir que toda a extracao precise ser refeita,
nem permite chamar os dados antigos de compativeis sem verificacao.

## 6. Criterios de conclusao e limites

- [x] Assinaturas por etapa e reutilizacao do cache testadas na trilha candidata.
- [x] Cobertura e denominadores por descritor auditaveis.
- [x] Derivadas sem cruzamento de gaps invalidos e sem zeros artificiais.
- [x] Gold candidata separada, schema documentado e checkpoints por video.
- [x] Imputacao, escala e selecao aprendidas apenas no treino.
- [x] B0 a B3 comparados internamente, incluindo controles e cobertura.
- [ ] Metodo congelado e comerciais bloqueados durante desenvolvimento.

Essa entrega permite argumentar sobre confiabilidade das medidas e
contribuicao temporal sob um protocolo explicito. Nao garante ganho de AUC,
significancia estatistica, independencia por identidade ou robustez completa
a cortes nao anotados. O benchmark comercial completo continua obrigatorio
como etapa posterior; nao sera usado para escolher as mudancas acima.
