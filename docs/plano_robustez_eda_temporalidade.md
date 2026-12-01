# Plano de robustez dos dados e da representacao temporal

> **Status em 01/12/2026: documento histórico.** O método foi congelado (`595b587`), pontuado em 01/12/2026 e complementado pelas Emendas 1 e 2. O texto abaixo preserva o que era verdade na data em que foi escrito; afirmações como "não congelado" ou "ainda não executado" valem só para essa data. **Fonte de verdade atual:** [consolidado_projeto.md](consolidado_projeto.md).

Data: 4 de novembro de 2026.

Status: planejamento experimental. A revisao do codigo e a consulta as fontes
foram realizadas; as politicas e os experimentos abaixo ainda precisam ser
implementados e avaliados. Nenhum resultado novo de desempenho e apresentado.

> Escopo ativo reduzido: seguir o
> [plano de execucao restrito](plano_execucao_robustez.md). Este documento
> permanece como estudo ampliado; lags, janelas, novos modelos e qualidade
> com nova leitura de videos nao sao entregas obrigatorias da etapa atual.

## 1. Objetivo e decisao principal

Consolidar uma representacao de sinais forenses regionais que permita testar
se sua dinamica acrescenta discriminacao entre videos reais e sinteticos,
controlando ausencia de dados, extremos, qualidade regional e aquisicao.

A primeira abordagem sera um vetor compacto com estatisticas robustas,
derivadas em tempo fisico, incrementos em lags definidos em segundos e resumos
locais. Modelos que aprendem a sequencia serao comparados depois, utilizando
as mesmas observacoes, particoes e criterios de qualidade.

Nao existe, nas fontes consultadas, garantia de que um conjunto especifico de
lags ou um operador temporal seja superior para o DF26. Os numeros propostos
neste documento sao escolhas operacionais candidatas, a validar no
desenvolvimento. Nao sao limiares estabelecidos pela literatura.

Nesta etapa, pre-treinamento significa preparacao dos dados e ajuste das
transformacoes antes de treinar o classificador. Isso e diferente de
pre-treinamento de um encoder visual.

## 2. Ponto de partida verificado

| Aspecto | Implementado | Lacuna relevante |
| --- | --- | --- |
| Amostragem | FPS-alvo 5, ate 25 frames, timestamps e maior lado ate 640 px | FPS efetivo e cobertura variam; nao ha garantia de grade regular |
| Ausencias | NaN, agregacoes sobre valores presentes e imputacao no baseline | Falta motivo da ausencia e cobertura por sinal/frame |
| Qualidade | Metadados, contagens, missing_feature_ratio e elegibilidade | Taxa de nulos agregados nao mede cobertura temporal |
| Extremos | Identificacao global por 1,5 e 3 IQR na Gold | Falta auditoria temporal de flashes, cortes e regioes instaveis |
| Temporalidade | Derivadas por timestamp, resumos, autocorrelacao e espectro na Silver | Lacunas podem ser atravessadas; ha estimativas com poucos pontos |
| Gold | Medias espaciais, d1_std e d2_std entre os sinais selecionados | Direcao, magnitude constante e ordem local ficam parcialmente perdidas |
| Baseline | Ridge, imputacao/escala no treino e pesos por classe | Nao e um classificador probabilistico calibrado |
| Protocolo EDA | LOGOS com origens disjuntas; bootstrap por origem | Falta selecao interna; identidade e video-fonte precisam de auditoria |
| Comerciais | Metricas disponiveis; excluidos do ajuste | A EDA pula commercial_final; benchmark ainda pendente |

Referencias de implementacao: `src/shared/video.py`,
`src/shared/features/common.py`, `src/shared/features/extractor.py`,
`src/shared/features/temporal.py`, `src/data_engineering/datasets/gold.py` e
`eda/df26_eda.py`. Os resultados antigos permanecem exploratorios conforme
[o relatorio da EDA](relatorio_eda_df26.md).

## 3. Fundamentacao e alcance da consulta

| Fonte primaria | Contribuicao ao plano | Limite de transferencia |
| --- | --- | --- |
| [Lubba et al., catch22, 2019](https://arxiv.org/abs/1901.10200) | Fundamenta representar dinamica por um vetor pequeno de propriedades temporais | Nao valida automaticamente os 22 atributos em series regionais de ate 25 pontos |
| [Christ et al., tsfresh, 2018](https://doi.org/10.1016/j.neucom.2018.03.067) | Fundamenta extracao e selecao sistematica de atributos de series | Extrair tudo aumenta dimensionalidade; selecao precisa respeitar treino e grupos |
| [Zheng et al., D3, 2025](https://arxiv.org/html/2508.00701v2) | Motiva investigar diferencas de segunda ordem | Trabalha com representacoes visuais e diferencas entre frames; nossa derivada de descritores e uma adaptacao |
| [Michels et al., versao de outubro de 2026](https://arxiv.org/html/2607.00948v2) | Mostra vulnerabilidade de detectores a movimento, amostragem e pre-processamento | Motiva controles; nao prova que os mesmos vieses explicam nossos resultados |
| [Che et al., GRU-D, 2018](https://www.nature.com/articles/s41598-018-24271-9) | Justifica preservar mascara de observacao e intervalo desde a ultima medida | Evidencia vem principalmente de series clinicas; ausencia em visao pode ser atalho do detector regional |
| [Dempster et al., MiniROCKET, 2021](https://arxiv.org/abs/2012.08791) | Oferece transformacao temporal eficiente seguida de classificador linear | Kernels nao sao aprendidos como em uma CNN; precisa de adaptacao multivariada e tratamento explicito de grade/mascaras |
| [Ismail Fawaz et al., InceptionTime, 2020](https://arxiv.org/abs/1909.04939) | Referencia para comparacao futura com aprendizagem convolucional da sequencia | Poucas origens e sequencias curtas exigem controle de capacidade e sobreajuste |
| [SciPy, Lomb-Scargle](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.lombscargle.html) | Alternativa espectral que usa timestamps irregulares | Nao recupera informacao nao amostrada nem garante frequencias estaveis em cinco segundos |
| [scikit-learn, validacao agrupada](https://scikit-learn.org/stable/modules/cross_validation.html) | Referencia operacional para particoes por grupo | A chave de grupo correta precisa ser definida a partir da proveniencia |

O plano nao propoe copiar integralmente esses metodos. A combinacao especifica
de operadores e controles e uma decisao do projeto que sera testada.

## 4. Protocolo antes de selecionar atributos

1. Preservar os folds ja inspecionados como evidencia exploratoria.
2. Versionar as particoes por origem, familia e variante. Reais e derivados da
   mesma origem, todos os frames, tracks e janelas ficam na mesma particao.
3. Auditar identidade, canal e video-fonte acima de cenario/clip_id. Consolidar
   grupos ligados por origem ou identidade conhecida; registrar informacao
   desconhecida em vez de presumir independencia.
4. Em cada LOGOS, realizar selecao e ajuste somente nas familias e origens
   permitidas para treino, com validacao interna agrupada. Comecar com tres
   folds internos, condicionados a cobertura das classes e cenarios.
5. Congelar politica de qualidade, extrator, imputador, atributos,
   hiperparametros, agregacao regional e limiar antes da avaliacao comercial.

Os valores ja observados na EDA nao voltam a ser um teste intocado. Repetir
particoes nao apaga essa exposicao. Comparacoes futuras precisam informar
quais decisoes foram tomadas depois da analise inicial.

Nao usar classe, gerador, caminho, ID, cenario, fonte ou licenca como atributos
do detector principal. Esses campos servem para agrupamento e auditoria.
Indicadores de qualidade entram inicialmente em controles separados.

## 5. Ausencias: registrar antes de imputar

### 5.1 Estados de observacao

Preservar o inventario de frames planejados mesmo quando nao houver medida.
Uma tabela de observacao deve conter video, frame, tempo, cena, track, regiao,
estado da leitura, estado regional, origem da caixa e motivo da ausencia.
Para cada descritor, manter valor, validade e codigo de motivo quando
aplicavel. Ausencia da pessoa e falha da deteccao nao devem ser confundidas
quando uma auditoria permitir diferencia-las; casos incertos ficam marcados.

Codigos iniciais: `decode_failure`, `metadata_missing`, `region_unavailable`,
`empty_mask`, `insufficient_pixels`, `descriptor_undefined`,
`insufficient_temporal_support`, `scene_boundary`, `track_discontinuity` e
`nonfinite_result`. Fallback permanece como origem de regiao, com flag propria.

Um valor matematicamente zero continua zero. Um operador indefinido permanece
ausente. Nao substituir indefinicao, falta de observacao ou falta de suporte
temporal por estabilidade numerica.

### 5.2 Denominadores e cobertura

Para descritor k e regiao r, registrar ao menos:

$$c_{obs} = N_{validos}/N_{planejados\ durante\ a\ elegibilidade\ da\ regiao}.$$

Registrar tambem cobertura em relacao ao video completo. A elegibilidade deve
ser explicitada: um track curto nao pode parecer ter excelente cobertura de
todo o video por existir em apenas dois instantes.

Guardar `n_planned`, `n_decoded`, `n_region_observed`, `n_valid_signal`,
`n_valid_d1`, `n_valid_d2`, pares por lag, duracao observada, maior lacuna e
fracao de fallback. Contagens por descritor sao necessarias; a contagem global
do track nao garante suporte daquele sinal.

### 5.3 Politica candidata de imputacao

- Derivadas e lags principais usam observacoes reais, sem preencher previamente
  a serie nem conectar lacunas indiscriminadamente.
- Atributos finais ausentes podem ser imputados pela mediana estimada somente
  no treino, por coluna semanticamente equivalente.
- NaN de medicao nao deve ser imputado usando outras pessoas ou videos antes
  dos operadores temporais.
- Atributo totalmente ausente no treino e removido pelo transformador; a
  decisao e aplicada sem consultar o teste.
- Comparar cobertura minima de atributos de 60% e 80% no treino com o baseline
  historico de 20%. Esses limites sao candidatos, nao requisitos universais.
- Comparar mascara de ausencia desligada, ligada e usada sozinha. Um bom
  resultado da mascara isolada demanda investigacao de atalhos.
- Interpolacao linear limitada a lacunas curtas e somente um braco de ablacao;
  registrar pontos imputados e excluir pares sintetizados da analise principal
  de derivadas. Nao extrapolar nem interpolar atraves de cenas ou tracks.

Predicao de video completo pode usar contexto posterior dentro do proprio
video se essa regra for identica no treino e inferencia. Um eventual sistema
online exigira outra avaliacao, com transformacoes causais.

## 6. Extremos: separar erro, evento e variabilidade legitima

### 6.1 Qualidade por frame e regiao

Acrescentar auditoria de pixels muito escuros/claros, contraste, blur,
ocupacao da mascara, tamanho regional, confianca, sobreposicao de caixas,
deslocamento e escala entre frames. Proxies em L* ou RGB sao criterios
operacionais de exposicao; nao demonstram saturacao fisica do sensor.

Detectar transicoes e cortes em uma passada visual leve com cadencia
suficiente. Marcar eventos encontrados somente nos frames amostrados como
limites aproximados: 25 frames podem perder eventos curtos. Reiniciar os
segmentos temporais em cortes e descontinuidades de track.

Criar uma auditoria inicial no desenvolvimento com 30 origens, buscando dez
por cenario quando disponiveis, real e uma variante predefinida de cada
familia aberta. Avaliar tres instantes por video e eventos sinalizados.
Selecao deterministica e anterior aos scores do modelo; anotador sem acesso
a rotulos ou scores sempre que viavel. Registrar limites de concordancia e
casos inconclusivos. Essa amostra e de qualidade, nao de estimativa de AUC.

### 6.2 Regra de anomalia estatistica

IQR por atributo/regiao permanece diagnostico. Para triagem robusta local,
pode-se testar:

$$MAD = median(|x-median(x)|),$$
$$z^* = |x-median(x)|/(1.4826 MAD).$$

Com MAD nulo ou suporte pequeno, nao dividir por um epsilon arbitrario e
chamar o resultado de evidencia forte. Registrar degenerescencia e usar uma
regra alternativa predefinida. O fator 1.4826 e uma referencia de escala sob
normalidade, nao transforma os sinais em normais.

A regra detecta candidatos a auditoria. Um evento extremo pode ser uma pista
legitima, uma mudanca natural ou um erro; nao remover automaticamente por
estar distante da distribuicao dos reais.

### 6.3 Tres politicas comparaveis

| ID | Politica | Pergunta |
| --- | --- | --- |
| Q0 | Observacoes validas, sem corte estatistico de extremos | Qual o resultado preservando eventos? |
| Q1 | Resumos robustos e controle de qualidade; extremos estatisticos preservados | O efeito resiste a menor sensibilidade a picos? |
| Q2 | Q1 com limitacao numerica final por limites aprendidos no treino | A limitacao altera desempenho e calibracao? |

Falha de leitura, mascara invalida e violacao de dominio matematico sao
tratadas por regras objetivas em todos os bracos. Filtros fotometricos mais
restritivos sao uma analise de sensibilidade predefinida, com cobertura
reportada. Comparar tambem no conjunto comum de videos aceitos para separar
mudanca de desempenho de mudanca de populacao. Registrar recusas por classe,
regiao, cenario e gerador; nao retirar casos dificeis silenciosamente.

Nao equalizar histograma, suavizar temporalmente ou compensar exposicao como
padrao: isso pode remover os sinais em investigacao. Qualquer transformacao
desse tipo deve ter um braco proprio, aplicado igualmente entre classes.

## 7. Temporalidade principal: vetores explicitos

### 7.1 Serie e intervalos validos

Unidade: `video_id + scene_id + track_id + region_type + descriptor`.
Exigir timestamps crescentes e finitos. Duplicatas e identificadores
conflitantes precisam de auditoria; nao resolver escolhendo o rotulo ou score.
Usar tempo derivado de indice/FPS nominal com essa limitacao documentada;
auditar arquivos VFR e considerar timestamps de apresentacao quando existirem.

Usar a cadencia planejada, nao a mediana dos pontos sobreviventes, para
definir lacunas. Proposta inicial: intervalo admissivel ate 1,5 vez o passo
planejado; avaliar a cobertura antes de fixar esse multiplicador. Se o plano
de amostragem tiver varios passos, comparar cada intervalo ao seu esperado.
Sem identidade/cena confiavel, registrar o motivo e abster-se de atribuir
continuidade fisica ao track.

### 7.2 Derivadas e magnitude

Para pares validos adjacentes e triplas validas no mesmo segmento:

$$d_i^{(1)}=(x_i-x_{i-1})/(t_i-t_{i-1}),\quad
  \tau_i=(t_i+t_{i-1})/2,$$
$$d_i^{(2)}=(d_i^{(1)}-d_{i-1}^{(1)})/(\tau_i-\tau_{i-1}).$$

Comparar um conjunto enxuto de mediana assinada, mediana do modulo e MAD de
cada derivada com os desvios historicos. A magnitude recupera mudanca constante
que um desvio sozinho perde. Manter estatisticas basais do descritor para
nao confundir ausencia de variacao com ausencia de sinal.

Exemplo: `x=[0,1,4]`, `t=[0,1,2]` gera `d1=[1,3]` e `d2=[2]`.
O desvio de `d2` calculado sobre um unico ponto seria zero, embora o valor
seja 2. Marcar dispersao sem suporte como NaN com motivo proprio.

Proposta inicial de suporte: pelo menos seis derivadas validas para resumir
cada ordem, alem da cobertura minima. Isso exige pelo menos oito observacoes
contiguas para seis valores de segunda ordem. O requisito e operacional e
precisa de estudo de estabilidade; duas observacoes ja permitem um desvio
matematico, mas nao garantem estimativa cientificamente estavel.

### 7.3 Lags definidos em segundos

Para um lag ell, formar pares dentro da mesma cena e track:

$$P_{ell}=\{(i,j):i<j,\ |(t_j-t_i)-ell|\leq epsilon_{ell}\}.$$

Implementacao candidata: para cada i escolher no maximo um j posterior, o
mais proximo do lag desejado, com desempate deterministico. Nao duplicar pares
nem atravessar interrupcoes; reportar reutilizacao de pontos e n de pares.
Pares sobrepostos sao dependentes, nao novas amostras independentes.

Testar inicialmente `ell = 0.2, 0.4, 0.8 s`, com tolerancia candidata de 10%
do lag. Ajustar a viabilidade com base na cadencia do desenvolvimento, nao no
resultado comercial. Nao chamar lag 1 de 0,2 s sem conferir os timestamps.

Extrair prioritariamente:

$$D_{ell}=median_{(i,j)\in P_{ell}} |x_j-x_i|,$$
$$G_{ell}=median_{(i,j)\in P_{ell}}
       |x_j-x_i|/(t_j-t_i),$$
$$rho_{ell}=corr(\{x_i\}_{P_{ell}},\{x_j\}_{P_{ell}}).$$

D mede amplitude de mudanca naquela escala; G mede taxa considerando os
intervalos efetivos; rho mede dependencia linear. Avaliar D e rho primeiro;
adicionar G apenas se houver ganho incremental, pois pode ser redundante.
Correlacao com variancia nula permanece indefinida. Propor no minimo oito
pares por lag e auditar estabilidade, sem tratar esse numero como lei geral.

Outra candidata e a semivariancia `mean((x_j-x_i)^2)/2`, sensivel a picos.
Comparar com D como ablacao, evitando acrescentar todas as variantes de inicio.
Essas definicoes sao especificacoes do projeto; a literatura de vetores
temporais nao valida automaticamente cada lag para deepfake.

### 7.4 Ordem local e janelas

Resumos globais podem coincidir em sequencias com ordens diferentes.
Criar blocos inicio/meio/fim e janelas em segundos com suporte minimo;
armazenar mediana e dispersao dos resumos locais. Comparar uma unica
duracao inicial com uma alternativa na validacao interna, em vez de testar
dezenas de escalas no conjunto pequeno.

Como opcao simples que preserva ordem grosseira, concatenar tres medianas
temporais de cada descritor em um vetor de video. Esse esquema exige mascara
para blocos ausentes. Nao preencher por interpolacao atraves de cortes.
Uma representacao por janelas pode tambem treinar modelos locais, desde que
as janelas de um video permanecam juntas e videos longos nao recebam peso
extra apenas por terem mais janelas.

O mesmo video pode ser descrito tanto em segundos absolutos como em tempo
normalizado. Manter esses experimentos separados: normalizar a duracao muda
a interpretacao do lag e pode ocultar vieses de duracao.

### 7.5 Espectro e bibliotecas de atributos

FFT temporal nao sera requisito da primeira versao robusta. Comparar
posteriormente grade regular com interpolacao curta explicitamente marcada
e Lomb-Scargle nos tempos observados, se a cobertura e a duracao suportarem
o estudo. Nao converter potencia para energia fisica sem definir janela,
normalizacao, unidades e efeito do numero de amostras.

catch22 ou um subconjunto configurado de tsfresh entram como benchmarks de
extracao automatizada. Conferir dominios, comprimento, sinais constantes e
ausencias de cada operador. Nao aplicar centenas de atributos a todos os
descritores apenas porque a biblioteca permite. Ajustes e selecao ficam no
treino; usar implementacoes existentes em vez de reescrever esses algoritmos.

## 8. Gold e servico ao modelo

Preservar a Silver por frame como fonte das novas representacoes. As medias
e desvios da Gold atual nao permitem recuperar lags, eventos ou nova politica
de cobertura. Reutilizar frames ja extraidos sempre que contiverem as medidas
necessarias; nova leitura do video sera necessaria para sinais de qualidade
ou cortes que nao foram registrados.

| Artefato proposto | Grao | Uso |
| --- | --- | --- |
| Auditoria de observacoes | Video/frame/regiao, com estados de ausencia | Qualidade, motivos e cobertura |
| Series canonicas | Video/cena/track/regiao/frame | Fonte comum dos experimentos |
| Atributos regionais robustos | Video/cena/track/regiao | Modelo regional e ablacoes |
| Atributos por janela | Video/cena/track/regiao/janela | Contexto local e agregacao |
| Predicoes | Video, modelo, fold, variante e politica | Metricas e reproducao |

Manter regiao em coluna na Gold regional. Comparar modelos por tipo regional
com fusao fixa de scores por video antes de considerar concatenacao de tipos.
Agregacao supervisionada de scores exige predicoes fora do fold de treino.
Nao juntar scores crus de modelos com escalas incompativeis sem uma regra
validada. Uma regiao ausente exige disponibilidade explicita e regra de fusao.

Nao usar `track_id` numerico como atributo. A Gold nova recebe versao de
esquema e de politica; nao substituir a Gold anterior como se as medidas
fossem equivalentes. A dimensionalidade final sera medida e selecionada na
validacao, e nao fixada arbitrariamente para ficar proxima de 600 colunas.

## 9. Pre-processamento de treinamento e comparacoes

Primeiro reproduzir o Ridge historico congelado. Em seguida utilizar uma
regressao logistica regularizada e um modelo de arvores como comparadores
tabulares, com orcamento pequeno e predefinido de ajuste. Selecionar imputacao,
escala, limites de extremos, atributos e parametros nos folds internos.

Para cada transformador, salvar colunas, valores de imputacao, escalas,
limites, seed, versoes e hash do conjunto de treino. Feature selection por
correlacao ou relevancia e refeita em cada fold; a matriz global da EDA nao
decide as colunas do teste.

### 9.1 Ordem dos experimentos

| ID | Entrada/representacao | Objetivo | Momento |
| --- | --- | --- | --- |
| E0 | Baseline historico congelado | Referencia reproduzivel | Agora |
| E1 | Resumos espaciais robustos | Efeito da robustez sem dinamica | Agora |
| E2 | E1 + derivadas robustas | Contribuicao de mudanca e segunda ordem | Agora |
| E3 | E2 + lags em segundos | Dependencia em varias escalas curtas | Agora |
| E4 | E3 + blocos/janelas | Ordem grosseira e eventos locais | Depois de E3 |
| E5 | Mascara/qualidade isolada e controle de movimento | Investigar atalhos | Desde E1 |
| E6 | catch22/tsfresh restrito ou MiniROCKET multivariado | Benchmark de transformacao temporal | Segunda fase |
| E7 | Mesmos sinais por frame + GRU/LSTM pequena ou CNN temporal | Aprendizagem da sequencia com a mesma entrada | Segunda fase |
| E8 | Embeddings de encoder fixo + pooling ou cabeca temporal | Comparar representacao aprendida | Segunda fase |
| E9 | Detectores externos congelados | Benchmark de mercado/academico em protocolo compativel | Avaliacao final |

MiniROCKET transforma a serie com kernels fixos e ajusta o classificador;
isso nao e a mesma coisa que aprender kernels temporais. GRU/LSTM e CNN
temporal permitem avaliar aprendizagem de ordem em entrada comparavel.
TFT fica fora da prioridade: e uma arquitetura de previsao com complexidade
adicional, sem vantagem estabelecida para classificar estes clipes curtos.

Antes de E8, escolher encoder e checkpoint sem olhar os comerciais; verificar
licenca, custo e possivel exposicao aos dados. Com encoder congelado, isolar
o efeito do pooling temporal do efeito da representacao visual. Reportar
quando a comparacao muda simultaneamente pixels, resolucao ou encoder.

Nao executar o produto cartesiano de todos os modelos, filtros e atributos.
Avancar por etapas com contrastes predefinidos e registrar todos os bracos
executados, inclusive os que piorarem o resultado.

## 10. Controles para sustentar a interpretacao temporal

- Embaralhar a ordem dos valores nos tempos dentro do mesmo segmento,
  preservando a mascara, e recalcular atributos. Repetir com seeds fixadas;
  interpretar junto ao baseline espacial e ao controle de movimento.
- Reverter a ordem temporal como diagnostico: magnitudes e dispersoes podem
  ser invariantes por construcao; nao esperar perda em todo operador.
- Comparar mesma cadencia, densidade e horizonte temporal entre classes.
  Limitar a janela comum em um braco de sensibilidade sem alterar o benchmark
  principal de videos completos.
- Examinar desempenho estratificado por exposicao, blur, resolucao, duracao,
  movimento, cenario, ausencia e fallback; reportar suporte de cada estrato.
- Treinar controle apenas com movimento e qualidade. Um desempenho elevado
  indica uma explicacao alternativa a investigar, nao prova causal de vies.
- Inserir lacunas, picos de iluminacao e perturbacoes controladas em exemplos
  de desenvolvimento para avaliar estabilidade dos operadores. Aplicar mesmas
  regras as duas classes e preservar os originais.
- Avaliar codec/resize de forma padronizada e separada; analisar o custo de
  recodificacao sobre a pista forense e nao apenas a AUC final.

Os controles de embaralhamento nao isolam todo o efeito da ordem: tambem
alteram suavidade e relacoes de movimento. Sua interpretacao exige o conjunto
dos experimentos, e nao uma unica queda de AUC.

## 11. Benchmark completo e comerciais

As regras de uso estao na [licenca DF26](https://huggingface.co/datasets/DF26/DF26/blob/main/LICENSE.md).
Treino no subconjunto aberto deve respeitar LOGOS. Os comerciais sao
evaluation-only, inclusive para dados derivados: nao orientar selecao,
calibracao, limiar ou adaptacao do extrator com seus resultados.

Nao assumir que treinar um detector em todas as familias abertas fora de
LOGOS esta autorizado. Manter os modelos por fold ou buscar esclarecimento
expresso dos mantenedores para um protocolo diferente.

Executar o benchmark em duas perspectivas claramente identificadas:

1. Cobertura completa por variante de geracao com modelos externos
   previamente congelados. Confirmar ausencia de treino no DF26 e documentar
   o que se sabe sobre exposicao anterior e dados de origem.
2. Modelos locais sob LOGOS com origens disjuntas; avaliar comerciais de
   origens reservadas como generalizacao adicional. Se forem apresentados
   scores nos 794 comerciais, identificar a parcela que compartilha origem
   com o treino e nao chama-la de teste independente de origem.

No particionamento atual existem 170 comerciais em 43 origens reservadas:
43 Grok, 42 Kling, 43 Veo e 42 Wan 2.6. O inventario total contem 794
comerciais. Recalcular essas contagens se grupos ou particoes forem alterados.
Os reais de referencia devem ser disjuntos de treino e compativeis em
cenario; comerciais nao incluem Official_Statement.

Como modelos locais de folds diferentes podem ser avaliados nos mesmos
videos, nao escolher o melhor fold usando os comerciais. Reportar todos ou
uma regra de combinacao definida anteriormente no desenvolvimento e
compativel com a licenca. Nao pressupor permissao de adaptacao fora de LOGOS.

Reportar ROC-AUC e EER por variante, por familia e macro media conforme o
[dataset card](https://huggingface.co/datasets/DF26/DF26). Apresentar tambem
PR-AUC com prevalencia, sensibilidade/especificidade no limiar congelado,
taxa de recusas e custo por video. EER descreve a curva do teste; seu limiar
nao deve ser reutilizado para adaptar o sistema.

Intervalos e diferencas devem reamostrar origens, preservando derivados e
modelos juntos. Para resultados finais, considerar variacao de seeds e
treinamento alem do bootstrap condicional de teste. Predefinir contraste
primario E3 versus E1 e tratar demais contrastes como secundarios, com
controle de multiplicidade quando houver testes confirmatorios.

Uma versao com recusas precisa reportar tanto cobertura como desempenho
condicional e uma avaliacao operacional que contabilize os casos recusados.
Nao comparar diretamente apenas os casos faceis de um metodo aos videos
completos de outro.

## 12. Ordem de implementacao e criterios de aceite

| Ordem | Entrega | Prioridade | Complexidade | Dependencia | Criterio de aceite |
| --- | --- | --- | --- | --- | --- |
| 0 | Protocolo, inventario e particoes versionadas | P0 | Media | Nenhuma | Regra de uso e grupos auditaveis; comerciais bloqueados no ajuste |
| 1 | Tabela de observacoes e motivos de ausencia | P0 | Alta | 0 | Todo frame planejado reconciliado; cobertura por descritor |
| 2 | Qualidade, cortes e segmentos de track | P0 | Alta | 1 | Eventos auditados; nenhuma continuidade silenciosa atraves de corte |
| 3 | Derivadas robustas e suporte por operador | P0 | Media | 1 e 2 | Sem zero artificial por suporte unitario; contagens e motivos preservados |
| 4 | Lags em segundos e blocos locais | P1 | Media | 3 | Pares rastreaveis, tolerancia registrada e nenhum cruzamento invalido |
| 5 | Artefatos Gold novos e transformadores de treino | P1 | Alta | 3 e 4 | Versoes separadas; imputacao/escala/selecao somente no treino |
| 6 | Notebook EDA integrado e auditoria visual | P1 | Media | 1 a 5 | Executavel de ponta a ponta com Markdown, tabelas e proveniencia |
| 7 | E0 a E5 com validacao agrupada | P1 | Alta | 0 a 6 | Predicoes por video, controles, intervalos e logs completos |
| 8 | E6 a E8: alternativas temporais | P2 | Alta | 7 | Mesmas particoes e entradas comparaveis; orcamento declarado |
| 9 | Benchmark completo e comerciais | P2 | Alta | Metodo congelado | Sem selecao comercial; cobertura e resultados por gerador |
| 10 | Consolidacao para artigo | P2 | Media | 7 a 9 | Metodos/resultados separados, efeitos negativos e limites documentados |

### Mapa tecnico proposto

- `src/shared/features/`: operadores, suporte e contratos temporais.
- `src/data_engineering/`: auditoria por frame, segmentos e novas projecoes Gold.
- `src/ml/`: transformadores ajustaveis, validacao agrupada e modelos.
- `eda/`: notebook integrado, auxiliares de analise e visualizacoes.
- `tests/shared/`: propriedades numericas e invariantes dos operadores.
- `tests/data_engineering/`: cobertura, particoes, versoes e retomada.
- `tests/eda/` e futuros testes de ML: vazamento e agregacao por video.
- `docs/`: contrato, registro de decisoes e relatorio cientifico.

Reaproveitar `src/config.py`, que ja le configuracoes simples, e os parametros
DVC. Valores que mudem o resultado precisam participar do fingerprint e das
dependencias, nao apenas existir em uma variavel de ambiente oculta.

Configurar explicitamente: suporte por operador, cobertura minima, politica
de fallback, regra de cenas, limite de gaps, lags, tolerancias, janelas,
politica de interpolacao, politica de extremos e seed. Este documento nao
introduz variaveis funcionais; seus nomes e defaults serao parte da entrega.

### Testes necessarios

1. Serie constante: derivadas nulas quando ha suporte; correlacao indefinida.
2. Rampa: magnitude de d1 preservada mesmo com d1_std nulo.
3. Parabola em tempos uniformes e irregulares: segunda ordem conhecida.
4. Suporte insuficiente: NaN e motivo, nunca estabilidade artificial.
5. Gap, corte ou troca de track: nenhum par/tripla invalido atravessa o evento.
6. Ausencia real, zero valido e falha numerica permanecem distinguiveis.
7. Lags: pares corretos em segundos, tolerancia e contagens verificaveis.
8. Transformador: alterar o teste nao muda imputacao, escala ou selecao.
9. Particoes: nenhuma origem/video/janela atravessa treino e avaliacao.
10. Comerciais: tentativa de ajuste ou selecao com eles falha explicitamente.
11. Persistencia: configuracao nova invalida somente os artefatos dependentes.
12. Predicoes: cada video tem unidade correta nas metricas e bootstrap.

Testes matematicos verificam implementacao. Estabilidade, generalizacao e
valor discriminativo exigem os experimentos e controles definidos acima.

## 13. Checklist desta etapa de planejamento

- [x] Revisar as decisoes do pipeline e da EDA atual.
- [x] Consultar fontes primarias sobre representacao temporal e ausencias.
- [x] Especificar politica de cobertura, extremos e suporte temporal.
- [x] Definir comparacoes com lags e aprendizagem da sequencia.
- [x] Definir restricoes e criterios do benchmark comercial.
- [ ] Congelar protocolo executavel, particoes e configuracao.
- [ ] Implementar observabilidade e operadores revisados.
- [ ] Validar numericamente e reconstituir a Gold versionada.
- [ ] Executar EDA integrada e experimentos de desenvolvimento.
- [ ] Congelar metodo e executar avaliacao comercial.

O primeiro bloco de implementacao recomendado e 0 a 3: contrato de observacao,
qualidade e derivadas com suporte. Essa base permite comparar lags e modelos
sem confundir mudanca da representacao com mudanca da populacao avaliada.
