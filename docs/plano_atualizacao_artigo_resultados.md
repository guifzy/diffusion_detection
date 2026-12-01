# Plano de atualização do artigo, seção por seção (versão pós-benchmark)

Data: 1º de dezembro de 2026 (revisado à tarde). **Este documento não autoriza alterar `artigo_estrutura_inicial.tex`, seu PDF nem `figures/visao_geral_metodo.tex`.** É uma proposta para aprovação do autor. Complementa (e não substitui) `plano_atualizacao_artigo.md` (11/11) e `estrutura_artigo.md`; os números vêm de `docs/consolidado_projeto.md` (seção 11.7) e dos artefatos versionados em `data/df26/release_candidate/<release>/`.

**Decisões do autor incorporadas (01/12/2026):** (a) **comparação com detectores profundos está fora do escopo**; o foco são os resultados do próprio método; (b) o plano descreve **só o que o código e os modelos atuais realmente fazem** (seção 1A); (c) o `.tex` **não** será alterado agora; (d) a **apresentação de slides vem primeiro** e se baseia nos resultados e nestes `.md` (seção 11); o artigo vem depois.

## 0. Como usar este plano

### 0.1. Regra de explicação mínima

Nada entra no artigo sem uma explicação mínima. Para **cada** fórmula, sinal, agregação, métrica, tabela, figura e resultado, o texto deve responder, em ordem:

1. **O que é** (uma frase, sem jargão não definido).
2. **Como se calcula** (fórmula ou procedimento e parâmetros congelados).
3. **Por que está aqui** (qual pergunta de pesquisa ou hipótese ele responde).
4. **Como ler** (escala, sentido, linha de base, o que seria "bom" e "ruim").
5. **O que NÃO significa** (limite de interpretação).
6. **Artefato de origem** (arquivo versionado e hash, para toda afirmação quantitativa).

As seções 3 a 6 deste plano trazem esses cinco itens já preenchidos para cada elemento, para servir de base de redação.

### 0.2. Status das afirmações

| Rótulo | Pode ir no texto principal? |
|---|---|
| **[CONFIRMADO]** | Sim, com o artefato citado |
| **[EXPLORATÓRIO]** | Sim, rotulado como exploratório/de desenvolvimento, nunca como resultado principal |
| **[POST HOC]** | Sim, só rotulado como análise posterior à abertura do teste reservado |
| **[FORA DO ESCOPO]** | Não como resultado nem como promessa; entra só em Limitações (seção 7) |
| **[PROIBIDO]** | Não (lista na seção 8) |

### 0.3. Fato decisivo para a redação

O teste reservado e os comerciais **já foram abertos** (pontuação de 01/12/2026). Tudo o que for calculado nele daqui em diante é **post hoc**, mesmo se a pergunta for razoável. O texto deve separar: (a) o confirmatório predeclarado (um único contraste), (b) as métricas secundárias predeclaradas na emenda 1 e (c) análises posteriores.

## 1. Mudança de enquadramento

**Resultado primário: inconclusivo.** ΔAUROC (combined − spatial) = +0,008, IC 95% −0,043 a +0,055, nas três famílias abertas. A validação interna (exploratória) mostrava +0,043 a +0,060, que não se reproduziu no teste externo.

Consequência para a narrativa: o artigo deixa de ser "propomos sinais que funcionam" e passa a ser **estudo de método e auditoria**, como o próprio `.tex` já prevê ("resultado negativo ou de auditoria, desde que o protocolo seja sólido"). A tese defensável passa a ser:

> Uma representação forense explícita e auditável alcança AUROC de 0,81 a 0,87 em clipes reservados quando a família geradora é omitida do treino, mas o ganho dos derivados temporais sobre os sinais espaciais **não é demonstrável**, e a generalização para geradores comerciais é **heterogênea** (Kling 3.0 e Grok Imagine são quase aleatórios para o braço espacial). O protocolo (origem como unidade, reais no teste, limiar só do treino, controle de disponibilidade) é a contribuição que permite essa leitura.

Contribuições a declarar (reduzidas ao que foi feito): (1) representação tabular explícita de 609 atributos por tipo regional; (2) protocolo agrupado por clipe e família com reais no teste e comerciais evaluation-only; (3) comparação confirmatória predeclarada de um único contraste; (4) controle de disponibilidade (Q) e métricas de limiar transferido; (5) artefatos reproduzíveis, com a limitação de que a reprodução em outro host não foi testada.

Respostas provisórias às RQs (cada uma com status):

| RQ | Resposta sustentada | Status |
|---|---|---|
| RQ1 sinais explícitos discriminam com gerador não visto? | Sim, moderadamente: AUROC macro 0,843 (spatial) e 0,851 (combined) nas abertas | [CONFIRMADO] |
| RQ2 quais famílias de sinais são estáveis? | Não respondida com o teste reservado; só há ablação univariada de desenvolvimento | [EXPLORATÓRIO] / [FORA DO ESCOPO] |
| RQ3 quais regiões acrescentam evidência? | Não respondida com o teste; revisão regional e pilotos P3–P6 são de desenvolvimento | [EXPLORATÓRIO] |
| RQ4 os derivados temporais acrescentam? | **Não demonstrado** (Δ = +0,008, IC contém 0); heterogêneo por família | [CONFIRMADO] (inconclusivo) |
| RQ5 desempenho persiste após controles de compressão, FPS, movimento? | Fora do escopo desta versão (só o controle Q de disponibilidade foi feito); declarar como limitação | [FORA DO ESCOPO] |
| RQ6 desempenho × custo × auditabilidade? | Reformulada para o escopo real: custo de extração (CPU, cerca de 1 vídeo/min por processo), dimensionalidade (1.425 e 3.045 colunas) e rastreabilidade de cada atributo; **sem comparação com outros detectores** | [PARCIAL] |

## 1A. Realidade atual do código e dos modelos (o que o texto pode afirmar)

Tudo o que o artigo descreve como "método" deve corresponder a esta tabela. Fonte: `methodology/protocol.json`, `requirements-method.lock`, `src/` e `methodology/final_release.json`.

| Componente | O que realmente é usado | Observação para o texto |
|---|---|---|
| **Modelos de visão** | Três arquivos MediaPipe (`.task`) com SHA-256 registrado: `face_detector.task` (detector facial; também fornece os 6 pontos usados na recuperação de perfil), `face_landmarker.task` (malha facial, origem de olhos e boca) e `image_segmenter.task` (máscara de pessoa, origem de corpo e fundo) | São modelos **pré-treinados e congelados**, usados só para localizar regiões. **Nenhuma rede é treinada ou ajustada neste trabalho** |
| **Parâmetros de região** | Confiança de detecção 0,3 e de landmark 0,3; até 10 rostos; política `validated_regions_v3_candidate`; rosto ausente mantém o fundo sem rosto central; perfil só pelo detector (olhos e boca ausentes) | Corpo = máscara de pessoa ∩ associação geométrica, **não** é segmentação por instância |
| **Amostragem** | Janela de 4 s, 20 observações a 5 Hz nominais, maior lado ≤ 640 px, sem repetição de quadros, vídeo curto falha explicitamente, tempo = quadro/FPS nominal (CFR) | O `.tex` diz "5 fps e até 25 frames": corrigir |
| **Descritores** | 285 espaciais (mediana entre quadros) + 324 temporais (162 bases × d1, d2) = 609, por tipo regional; FFT sobre recortes retangulares | O pipeline legado (autocorrelação, FFT temporal) não entra no resultado |
| **Vetor por vídeo** | Cinco tipos regionais como **colunas separadas**: 1.425 (spatial) e 3.045 (combined) | O campo `pooling` de `protocol.json` é um rótulo legado de comparações históricas; o executor concatena os tipos. **Seguir o executor** no texto (editar o protocolo exigiria nova liberação) |
| **Pré-processamento** | Mediana e IQR do treino, cobertura ≥ 60%, imputação pela mediana, clip ±10 | Ajustado só no treino de cada fold |
| **Classificador** | **Ridge ponderado por classe**, implementação própria em NumPy, λ = 1, sem busca de hiperparâmetros | **Único modelo.** Sem regressão logística, Random Forest nem boosting no código. O escore não é probabilidade |
| **Limiar** | T-Youden e T-FPR5 do treino (OOF interno), emenda 1 | Só descritivo |
| **Execução** | CPU, Python 3.12, `mediapipe 1.0.0`, `opencv-contrib 4.13.0.92`, `numpy 2.4.4`, `pandas 3.0.2`, `scikit-image 0.26.0`, `scipy 1.17.1`; um processo por vídeo, cerca de 1 vídeo/min por processo | `scikit-learn` não faz parte do ambiente do método |
| **Dados do resultado** | 2.067 vídeos extraídos; 7 folds; 57 reais reservados | Resultado único e imutável por versão |

Consequências para o artigo: (1) o texto de "Pré-processamento" deve falar em **MediaPipe pré-treinado** e não em modelos treinados aqui; (2) "Classificadores tabulares" é uma subseção sobre **um** classificador; (3) tudo o que dependa de outros modelos (logística, RF, boosting, detectores profundos, GPU) é removido do texto, não adiado.

## 2. Plano por seção

Convenção: "linhas" referem-se a `artigo_estrutura_inicial.tex` na versão atual. Para cada seção: **Situação**, **Mudança proposta**, **Explicar obrigatoriamente**, **Origem dos dados**.

### Título e resumo

- **Situação.** Título genérico; resumo ainda é estrutura.
- **Mudança.** Manter o título (PT: *Sinais forenses interpretáveis para detecção de vídeos gerados por IA sob mudança de gerador*), com subtítulo opcional "uma auditoria com protocolo por clipe e família". Resumo em cinco movimentos: problema, lacuna (benchmarks com atalhos), método (representação explícita, 609 atributos, Ridge ponderado), protocolo (origem, reais no teste, limiar do treino), resultados (AUROC 0,81–0,87 nas abertas; ΔAUROC inconclusivo; comerciais heterogêneos) e restrição de escopo (fala com uma pessoa; clipe e família, não pessoa).
- **Explicar.** AUROC em uma frase ("probabilidade de um falso receber escore maior que um real") e que o IC é condicional aos modelos.
- **Origem.** `results/open_endpoint.json`, `secondary_metrics/metrics.csv`.

### 1. Introdução (linhas 99–147)

- **Situação.** Motivação geral; nada sobre resultados.
- **Mudança.** Acrescentar: (i) o achado do DF26 de que detectores treinados em FF++ caem para AUROC 69,7% no melhor caso (usar o número do artigo-fonte, conferido), como motivação do cenário de geradores recentes; (ii) a pergunta de pesquisa operacional congelada; (iii) a lista de contribuições da seção 1 deste plano; (iv) um parágrafo de "o que este trabalho não afirma".
- **Explicar.** O que é mudança de gerador (família omitida do treino) e por que reais precisam estar no teste (sem eles não há AUROC).
- **Origem.** `df26_benchmark.md`, ficha do dataset.

### 2. Fundamentação teórica (linhas 148–336)

Cinco subseções existentes. Mudança mínima: ajustar a que cada uma serve ao resultado e acrescentar o que mudou.

- **2.1 Detecção de vídeos totalmente gerados.** Manter como **contexto**: detectores profundos (VideoMAE, TimeSformer, DeMamba, AIGVDet etc.) são citados para situar o problema, **sem comparação numérica** neste trabalho. Dizer isso em uma frase e não sugerir superioridade ou inferioridade.
- **2.2 Forense interpretável e sinais de baixo nível (linhas 178–275).** É a seção mais extensa; deve explicar cada família A–E com a explicação mínima (catálogo na seção 3.2 deste plano). Corrigir: o resíduo bilateral **não é PRNU**; GLCM **não** foi implementada; a FFT usa recortes retangulares por bbox, não a máscara semântica.
- **2.3 Regiões semânticas e contrastes regionais (linha 276).** Corrigir: os contrastes (`face_bg_` etc.) existem na Silver (855 colunas) mas **não estão** nos 609 atributos da Gold usada; o artigo não pode atribuir ganhos a contrastes. Descrever o rastreamento como associação por Hungarian com expiração, **não** SORT/Deep SORT.
- **2.4 Temporalidade (linha 288).** Corrigir: a candidata usa **só** a mediana do módulo de d1 e d2; autocorrelação e FFT temporal ficam no legado e não são componentes do resultado.
- **2.5 Generalização, atalhos e vazamento (linha 307).** Reforçar com VidAudit (AUC isolada engana; recall em FPR baixo), Michels et al. (atalhos de conjunto) e o estudo de EER × limiar transferido. É aqui que se justifica o controle Q e a regra do limiar.
- **2.6 Classificadores tabulares (linha 321).** Descrever só o que existe: **Ridge ponderado por classe, implementação própria em NumPy** (`src/ml/regional_fusion.py`), λ = 1, sem busca de hiperparâmetros. Logística, Random Forest e boosting **não existem no código** e saem do texto (não prometer).
- **Origem.** `docs/consolidado_projeto.md` seções 3.1, 8, 9; referências conferidas em fontes primárias (pendência: a lista do README não foi conferida item a item).

### 3. Perguntas de pesquisa e hipóteses (linhas 337–371)

- **Mudança.** Manter RQ1–RQ6 e H1–H5, acrescentar a hipótese confirmatória predeclarada ("os derivados temporais acrescentam discriminação aos espaciais") e uma coluna "resultado: confirmada / não confirmada / não testada". H1 (modelo completo supera metadados) e H2–H5 estão **não testadas** com o teste reservado: dizer isso explicitamente.
- **Explicar.** Por que a hipótese é falsificável e qual resultado a refutaria (IC com limite inferior ≤ 0).

### 4. Materiais e métodos (linhas 372–519)

Esta é a seção que mais muda. Proposta de nova estrutura:

| Subseção atual | Ação |
|---|---|
| Estado atual do repositório (393) | **Remover.** Diz que DF26 processado e resultados não existiam; hoje existem. Substituir por "Reprodutibilidade" curta no apêndice |
| Dados (407) | Reescrever com a tabela de composição (T1) e a regra de licença; declarar a exposição histórica aos 794 comerciais |
| Pré-processamento e regiões (424) | Reescrever com janela de 4 s, 20 observações a 5 Hz, timestamps frame/FPS, regiões e tracking, validação humana parcial |
| Extração e agregação (436) | Reescrever com as fórmulas da seção 3.1 e o catálogo A–E |
| Protocolo de avaliação (455) | Reescrever: origem/holdout, 7 folds, contrato por fold, comparação confirmatória, emenda 1 |
| Baselines e ablações (479) | **Cortar a tabela de "experimentos mínimos planejados"** e substituir pela descrição do Ridge e pela tabela de escopo (T7) |
| Métricas e análise estatística (505) | Reescrever com a definição de cada métrica (seção 3.4), IC e regra do limiar |

**Explicar obrigatoriamente em cada subseção** (checklist):

- *Dados:* contagem por classe e família; o que é "origem"; por que 57 origens reservadas e 214 de desenvolvimento; que **independência por pessoa não é garantida** (7 prefixos de Official_Statement cruzam o corte); por que comerciais não treinam.
- *Pré-processamento e regiões:* o que cada região representa; por que 4 s e 20 observações; o que é "canal operacional" (face/border/background); como o suporte mínimo evita NaN virar zero.
- *Extração e agregação:* a notação x, z_V, Ψ; a diferença entre agregação espacial (mediana entre frames) e temporal (resumo das derivadas); quantos atributos (285 + 324 = 609) e quantas colunas por braço (1.425 e 3.045).
- *Protocolo:* o contrato por fold (quem treina, quem é pontuado), por que os 57 reais se repetem, por que o limiar vem do treino.
- *Métricas:* seção 3.4 deste plano.

**Figura 1 (visão geral do método, existente).** Não mudar a arte. Ajustes de legenda propostos: (a) trocar "cinco famílias... estatísticas estáticas e temporais" para refletir que o vetor temporal usa a mediana do módulo das derivadas de primeira e segunda ordem; (b) o bloco do classificador deve dizer "Ridge ponderado por classe, escore não calibrado"; (c) remover referências a calibração e probabilidade, se existirem. **Pendente de revisão do `.tex` da figura** (calibração e "espectro temporal" já apareciam no plano de 11/11).

### 5. Plano de trabalho (linhas 520–574)

- **Mudança.** Seção a **remover** do artigo (é plano interno do TCC, não conteúdo científico), ou convertê-la em uma lista curta de "Limitações e trabalhos futuros" com os itens fora do escopo da seção 7 deste plano. A tabela de pacotes de trabalho (`tab:plano`) não pertence a um artigo.

### 6. Resultados (linhas 575–603)

Reorganizar em seis subseções; cada uma com as tabelas e figuras da seção 4 deste plano.

| Subseção | Conteúdo | Status | Artefato |
|---|---|---|---|
| 6.1 Qualidade dos dados e das regiões | Composição, cobertura regional (100% nas regiões exceto 4 vídeos sem rosto), suporte de descritores (2.997 de 3.045 colunas retidas nas 7 famílias), validação humana parcial (150/186 frames), auditoria de timestamps (124 vídeos) | [CONFIRMADO] / [PARCIAL] | `coverage.csv`, revisão regional, auditoria temporal |
| 6.2 Generalização para famílias abertas não vistas | AUROC por fold e braço com IC; macro; controle Q | [CONFIRMADO] | `predictions.csv`, `metrics.csv` |
| 6.3 Contribuição da temporalidade (confirmatório) | ΔAUROC por família e média, IC; leitura de inconclusivo; contraste com a validação interna | [CONFIRMADO] (inconclusivo) | `open_endpoint.json` |
| 6.4 Métricas de limiar e operação | Matriz de confusão, TPR/TNR, balanced accuracy, MCC, F1, TPR@FPR, pAUC, EER, HTER; thresholds | [CONFIRMADO] (secundário) | `confusion.csv`, `thresholds.csv` |
| 6.5 Avaliação comercial | AUROC e métricas por gerador, deslocamento de limiar, Wan 2.6 vs Wan 2.2 | [CONFIRMADO] (secundário, descritivo) | `metrics.csv` |
| 6.6 Controle de disponibilidade e ablações de desenvolvimento | **Só o que foi feito**: Q (teste reservado); ablações e regiões de desenvolvimento como exploratório; o restante em "limitações" | [EXPLORATÓRIO] / [FORA DO ESCOPO] | seção 11.2–11.4 do consolidado |

A ordem proposta mantém o que o `.tex` já pedia: qualidade dos dados primeiro e o comercial por último.

### 7. Discussão (linhas 604–623)

Estrutura em quatro blocos, cada um separando **evidência observada**, **interpretação plausível** e **especulação**:

1. *O que funcionou:* AUROC 0,81–0,87 nas abertas; descritores espaciais já carregam a maior parte da evidência (spatial ≈ combined).
2. *O que não se confirmou:* o ganho temporal. Interpretações plausíveis (**não testadas**): a validação interna misturava origens de desenvolvimento com mais heterogeneidade; as medianas do módulo das derivadas capturam variação de conteúdo e movimento, não só artefato; a heterogeneidade por família (positivo em Hunyuan, negativo em Wan 2.2) sugere dependência do gerador. Anotar que o que explica a diferença **não foi investigado**.
3. *Generalização comercial:* Kling 3.0 (0,511 spatial) e Grok (0,584) quase aleatórios para o braço espacial; Veo 3.1 e Wan 2.6 próximos das abertas. O Wan 2.6 é o mais próximo arquiteturalmente do Wan 2.2: não é domínio totalmente novo. Atenção: isso é análise **secundária e descritiva**.
4. *Atalhos e custo:* Q (disponibilidade) alcança AUROC 0,53–0,72, então a disponibilidade de regiões carrega algum sinal; custo (cerca de 1 vídeo/min por processo em CPU, sem GPU) e auditabilidade (609 atributos nomeados, cada um com fórmula e parâmetros). Nenhuma comparação com outros detectores.

Frases a evitar: "o método generaliza", "temporalidade melhora", "supera o estado da arte".

### 8. Limitações, ética e reprodutibilidade (linhas 624–640)

Acrescentar à lista atual (tabela completa na seção 12 do consolidado), incluindo a lista de itens **fora do escopo** da seção 7 deste plano (perturbações, controles de movimento e duração, baseline de metadados, real contra real, calibração, outros classificadores): independência só por clipe/família; perfil sem recall estimado; revisão humana parcial com um revisor; ROIs não validadas globalmente; FFT por bbox; timestamps verificados em 124 vídeos; comerciais com exposição histórica; 57 reais compartilhados e baixa resolução de FPR; IC condicional aos modelos; sem calibração; backup no mesmo host e reprodução só no mesmo SO/arquitetura; domínio restrito a fala com uma pessoa.

Reprodutibilidade: citar o commit de liberação, `requirements-method.lock`, hashes do manifesto e do protocolo, `final_release.json` com a emenda registrada **antes** da pontuação, e o fato de que o resultado é único e imutável por versão.

### 9. Conclusão (linhas 641–654)

Substituir o parágrafo-marcador por respostas curtas às RQs (tabela da seção 1 deste plano), restritas ao que foi medido. Modelo: "Em clipes reservados e com a família omitida do treino, o modelo espacial alcançou AUROC macro de 0,843; os derivados temporais não mostraram ganho demonstrável (Δ = +0,008; IC 95% −0,043 a +0,055). Em geradores comerciais o desempenho foi heterogêneo."

### Apêndices e checklist (linhas 655+)

Apêndices propostos: A (catálogo dos 609 atributos, a partir do inventário), B (parâmetros e versões congelados), C (resultados por gerador e métrica com ICs), D (auditoria de regiões e de timestamps), E (checklist de reprodutibilidade). O checklist final do `.tex` permanece; marcar cada item com o artefato.

## 3. Catálogo de explicações obrigatórias

### 3.1. Fórmulas (cada uma com os cinco itens)

| Fórmula | O que explicar |
|---|---|
| $x_{V,t,r,k}=\phi_k(I_{V,t},r)$ | O valor do descritor $k$ no quadro $t$ da região $r$ do vídeo $V$; $\phi_k$ é determinístico e não aprendido |
| $z_V=\Psi(\Phi(I_1),\dots,\Phi(I_T))$ | $\Psi$ resume a sequência: **mediana** dos valores finitos (espacial) e **mediana do módulo das derivadas** (temporal); por que mediana (robustez a quadros extremos); que o resultado é uma linha por vídeo × tipo regional |
| $h=\max(\mathrm{round}(F_v/F_s),1)$, $t_i=f_i/\text{FPS}$ | Passo de amostragem a 5 Hz nominais, 20 observações em 4 s; tempo nominal frame/FPS, **verificado** em 124 vídeos (CFR) |
| $d^{(1)}_i=(x_{i+1}-x_i)/(t_{i+1}-t_i)$ | Taxa de variação do descritor por segundo; **não é velocidade física** |
| $d^{(2)}_i=(d^{(1)}_{i+1}-d^{(1)}_i)/(\tau_{i+1}-\tau_i)$, $\tau_i=(t_i+t_{i+1})/2$ | Variação da taxa; amplifica ruído; exige 3 quadros adjacentes |
| $\mathrm{med}\lvert d^{(q)}\rvert$ | Resumo temporal do braço combined: magnitude típica da variação; suporte mínimo de 6 derivadas válidas, senão ausente (NaN, **nunca** zero) |
| $z=\mathrm{clip}_{[-10,10]}((x-m_k)/s_k)$ | Mediana e IQR do **treino**; coluna retida se ≥ 60% finita; imputação pela mediana do treino |
| $\hat\beta=\arg\min\sum w_i(y_i-X_i\beta)^2+\lambda\sum\beta_j^2$, $w_i=0{,}5/n_{y_i}$, $\lambda=1$ | Ridge ponderado por classe; o escore $s=X\hat\beta$ **não é probabilidade** |
| AUROC | Ver 3.4 |
| Bootstrap por origem | Reamostra origens inteiras (preserva o real e suas versões geradas), 1.000 vezes, semente 26; IC percentil 95%, **condicional aos modelos ajustados** |

### 3.2. Sinais (famílias A–E)

Para cada família, a base de texto: o quê, hipótese forense, cálculo congelado, como ler, limite. Atenção: os descritores formam **609 atributos** = 285 espaciais + 324 temporais (162 bases × d1, d2).

| Família | O que mede e por que pode revelar síntese | Como ler | Limite a escrever |
|---|---|---|---|
| **A1 LBP** (P,R)=(8,1),(16,2),(24,3) uniforme | Microtextura local; geradores tendem a suavizar ou repetir micropadrões. `entropy_norm`, `uniformity`, `active_bin_ratio` | Entropia alta = textura variada; uniformidade alta = poucos padrões | O código LBP não é intensidade; vizinhança no quadro inteiro |
| **A2 Sobel** | Distribuição de bordas: magnitude, entropia, coerência de orientação, razão de gradientes fortes | Coerência alta = bordas alinhadas | Bordas fortes não provam síntese |
| **A3 Laplaciano** | Detalhe de segunda ordem; energia, curtose, cauda padronizada | Energia baixa = quadro suave | Blur, resize, nitidez e compressão também mudam |
| **B1 SIFT** | Densidade e distribuição de pontos de interesse e entropia dos descritores; autossimilaridade | Mais pontos = mais estrutura local | Depende de conteúdo, escala e pose; não é matching entre quadros |
| **B2 Patches** | Similaridade cosseno entre patches da mesma região (repetição interna) | Similaridade alta = padrões repetidos | Exploratório; não prova cópia |
| **C Resíduo bilateral** $R=I-\mathrm{Bilateral}(I)$ | O que sobra após suavizar preservando bordas: energia, MAD, curtose, correlações lag 1 e entre canais | Resíduo estruturado ≠ ruído de sensor | **Não é PRNU**; textura e compressão compõem $R$ |
| **D FFT espacial** (128×128, Hann) | Distribuição de energia por frequência: razões baixa/média/alta, centroide, entropia, achatamento, anisotropia, inclinação | Mais energia em alta frequência = mais detalhe fino | Recortes retangulares por bbox, não a máscara; razões não são energia física |
| **E1 Fotometria** (Lab/HSV) | Luminância, cor, saturação, iluminação aproximada, clipping, assimetrias | Estatísticas de exposição e cor | Canais codificados, não luminância linear; não recupera a fonte de luz |
| **E2 Candidatos de sombra** | Regiões escuras relativas à vizinhança (Retinex) e suas bordas | Proporção e profundidade dos candidatos | Material escuro e exposição confundem; **sem sombra geométrica 3D** |

Cada linha da tabela precisa, no texto, de uma frase de "hipótese" (por que um gerador alteraria isso) marcada como **hipótese, não achado**, e do número de atributos da família, obtido do inventário.

### 3.3. Agregação temporal e espacial

Explicação mínima a incluir no texto:

- **Espacial:** mediana entre os quadros dos valores finitos de cada descritor, por vídeo × região × trilha; depois mediana entre trilhas do mesmo tipo. Não há agregação entre tipos regionais: rosto, olhos, boca, corpo e fundo permanecem colunas separadas.
- **Temporal:** derivadas de primeira e segunda ordem entre observações **adjacentes**, com tempo físico; resumo pela mediana do módulo; suporte mínimo de 6; **sem interpolação nem imputação antes de derivar**; ausência permanece NaN.
- **Por que mediana e não desvio:** o desvio (B2) foi controle de desenvolvimento; a candidata usa magnitude (B3).
- **Por que isso não é aceleração física:** a derivada é do descritor, não do objeto.
- **Limites:** cortes de cena e flashes não são detectados; a verificação de timestamps cobre 124 vídeos, não o DF26 inteiro.

### 3.4. Métricas (cada uma: o que é, fórmula, como ler, limite, onde aparece)

| Métrica | Definição | Como ler | Limite |
|---|---|---|---|
| **AUROC** (Fake positivo) | Probabilidade de um falso receber escore maior que um real (empates valem ½) | 0,5 = acaso; 0,8 ≈ 80% dos pares ordenados corretamente, **não** 80% de acerto | Independe de limiar; não diz como operar |
| **ΔAUROC combined − spatial** (primária) | Diferença nos mesmos vídeos; média nas 3 famílias abertas | IC com limite inferior > 0 sustentaria o ganho temporal; IC contendo 0 é inconclusivo, **não prova equivalência** | IC condicional aos modelos; só 3 famílias |
| **IC bootstrap por origem** | Percentil 2,5–97,5 de 1.000 reamostragens de origens | Largura reflete 57 origens reservadas | Não cobre variação de treino, seleção ou múltiplas consultas |
| **AUPRC (AP)** | Precisão média da curva precisão–recall | Compare com a prevalência de falsos (0,67 nas abertas; ≈ 0,42 nas comerciais) | Sensível à prevalência |
| **EER** | Ponto em que FPR = FNR | Menor é melhor; descritivo | Limiar oráculo, não utilizável |
| **pAUC (FPR ≤ 0,1)** | AUROC restrito a FPR baixo, padronizado (0,5 = acaso) | Mede o desempenho onde falso alarme é caro | Resolução de 1/57 em FPR |
| **Matriz de confusão (VP, FP, VN, FN)** | Contagens com o limiar do treino | Base das demais | Limiar fixado antes de ver o teste |
| **TPR / TNR / FPR / FNR** | Taxas de acerto e erro por classe | TPR = falsos detectados; TNR = reais preservados | Dependem do limiar |
| **Precisão, VPN** | Fração dos alarmes que são falsos / dos não-alarmes que são reais | Depende da prevalência | Prevalência muda entre folds |
| **F1** | Média harmônica de precisão e TPR (classe Fake) | Sensível à classe majoritária | Com 67% de falsos, o trivial "tudo falso" tem F1 alto |
| **Acurácia balanceada** | (TPR + TNR)/2 | 0,5 = acaso | Não distingue o tipo de erro |
| **MCC** | Correlação entre previsão e rótulo | −1 a +1; 0 = acaso | Instável com poucas observações |
| **TPR@FPR 5% e 10%** | Maior TPR com FPR ≤ alvo, sem interpolação | Desempenho com falso alarme limitado | Granularidade de 1/57 |
| **HTER** | (FPR + FNR)/2 no limiar transferido | Compare com o EER: a diferença é o custo de transferir o limiar | — |
| **Q (controle de disponibilidade)** | Mesmas métricas, com só as frações de descritores finitos por região | AUROC de Q acima de 0,5 indica atalho de disponibilidade | Não mede síntese |
| **Brier, ECE** | **Não calculadas** | — | Escores do Ridge não são probabilidades |

Para o limiar (T-Youden e T-FPR5), explicar: obtido só com escores **fora da dobra do treino**, aplicado sem alteração ao reservado e ao comercial; nos comerciais ele vem do treino com as três famílias abertas, então a queda de TPR mede **deslocamento de domínio**.

### 3.5. Resultados: o que cada número diz e o que não diz

| Resultado | Leitura permitida | Leitura proibida |
|---|---|---|
| AUROC spatial 0,810 / 0,861 / 0,857 (Hunyuan/LTX/Wan 2.2) | Boa separação em clipes reservados com a família fora do treino | "Detecta qualquer vídeo gerado"; "independente de pessoa" |
| AUROC combined 0,843 / 0,871 / 0,839 | Semelhante ao spatial | Superioridade do combined |
| Δ +0,033 / +0,009 / −0,018; média +0,008 [−0,043; +0,055] | Ganho temporal **não demonstrado**; direção varia por família | "Temporalidade não ajuda" (também não se prova ausência) |
| Validação interna +0,043 a +0,060 | Exploratório; **não se reproduziu** no teste externo | Citar como resultado principal |
| Comerciais spatial 0,584 / 0,511 / 0,857 / 0,832 (Grok/Kling/Veo/Wan 2.6) | Generalização heterogênea | "Generaliza para comerciais" |
| Comerciais combined 0,685 / 0,751 / 0,871 / 0,771; Δ +0,073 [+0,001; +0,144] | Descritivo, exploratório, sem correção de multiplicidade | Ganho temporal nos comerciais |
| TNR 0,860 e TPR 0,417 (spatial) / 0,465 (combined) nos comerciais | Deslocamento de limiar | Comparar com acurácia de implantação |
| TPR@FPR 5% macro (abertas) 0,406 spatial, 0,243 combined; pAUC 0,694 × 0,622 | Combined pior em FPR baixo (alta incerteza) | Conclusão de superioridade do spatial |
| Q: AUROC 0,532–0,636 (abertas), 0,718 (Veo) | Há atalho de disponibilidade | Que Q explica o desempenho |
| Cobertura: 4 vídeos sem rosto, pontuados | Limitação regional registrada | Abstenção (não houve) |

## 4. Figuras e tabelas

Para cada figura: **objetivo, dados, construção, o que a legenda e o texto devem explicar, leitura correta, armadilha**. Todas geradas por `methodology/make_figures.py` a partir dos artefatos versionados (já produzidas em `docs/figuras_resultados/`, que traz README com o que mostra, como ler e o limite de cada item).

### Figuras

| # | Objetivo e dados | Construção | A explicar | Armadilha |
|---|---|---|---|---|
| **F1** | Visão geral do método (existente, `visao_geral_metodo.tex`) | Revisar legenda (seção 2.4 deste plano) | Cada bloco, o que é aprendido e o que é determinístico | Não representar calibração nem probabilidade |
| **F2** | Esquema do protocolo: eixos clipe × família; 57 origens reservadas; contrato por fold | Diagrama (caixas) de 7 folds: treino, reservado | Quem treina e quem é pontuado em cada fold; por que o real reservado é compartilhado | Dar a impressão de 7 testes independentes |
| **F3** | Exemplos das cinco regiões e do fallback, **incluindo falhas** (de `data/reviews/regions_v3_20261115/`) | Quadros com bbox/máscara e rótulo de região | O que cada região representa e como o rastreamento a associa | Selecionar só acertos; as imagens não são validação |
| **F4** | Painel forense de um quadro: RGB, Sobel, \|Laplaciano\|, LBP, resíduo, FFT (Hann), diferença entre quadros | Imagens existentes da EDA/apresentação | O que cada painel visualiza; que são ilustrativos | Não são mapas de atribuição nem prova de síntese |
| **F5** | AUROC por fold e braço (spatial, combined, Q) com IC 95% | Pontos com barras; linha em 0,5; uma linha por família, abertas e comerciais separadas | Como o IC é calculado; que 57 reais se repetem; que IC é condicional | Eixo truncado que exagera diferenças |
| **F6** | ΔAUROC por família e média com IC (endpoint primário) | Gráfico de floresta (forest plot) com linha em 0 | O que significa IC contendo 0 | Chamar de "sem efeito" |
| **F7** | Curvas ROC por fold (spatial vs combined), com o ponto do limiar do treino marcado | ROC dos escores | O que é pAUC e onde está o ponto operacional; deslocamento nos comerciais | Misturar abertas e comerciais no mesmo eixo sem distinguir |
| **F8** | Matrizes de confusão por fold para o braço principal (limiar T-Youden) | Mapas de calor com contagens | Como ler VP/FP/VN/FN; os 57 reais repetidos | Somar matrizes entre folds |
| **F9** | Deslocamento de limiar: TPR e TNR por gerador comercial | Barras por gerador | Por que o limiar vem das abertas; o que a queda de TPR mede | Interpretar como erro do classificador |
| **F10** | Controle Q vs spatial vs combined (AUROC por fold) | Barras agrupadas | O que Q mede e por que importa | Concluir que Q explica tudo |
| **F11** | Cobertura regional e suporte de descritores (porcentagem de vídeos por região; colunas retidas) | Barras e uma tabela anexa | Por que NaN não vira zero | Sugerir que cobertura = qualidade da região |
| **F12** (apêndice) | Distribuição dos escores por classe e fold (histogramas) com o limiar | Histogramas sobrepostos | Como o limiar divide as classes | Ler como probabilidade |
| **V1** | Par real × falso por família aberta, com o vídeo: quadros com regiões, série do descritor, mediana espacial, \|d1\| e mediana temporal, escore contra o limiar | Exemplo escolhido às cegas (menor SHA256), valores conferidos com a Gold | Como se passa do quadro ao resumo espacial e temporal e ao escore | Tratar o exemplo como típico; ele pode mostrar erro |
| **F14** (apêndice, pós-hoc) | AUROC por fold e modelo (Ridge, logística, RF, boosting) nos dois braços | Pontos com IC | Que é sensibilidade pós-hoc e o Ridge segue principal | Eleger "melhor modelo" |
| **F16** (pós-hoc) | Codificação por grupo (bpp e FPS) | Dispersão e barras | Falsos abertos em bpp baixo; Wan 2.2 16 fps, Wan 2.6 30 fps | Dizer que prova uso do atalho |
| **F17** (pós-hoc) | AUROC de controles só com metadados × braços | Pontos por fold | Metadados separam as abertas com AUROC 1,000 | Tratar como causal |
| **F18** (pós-hoc) | AUROC dos braços por faixa de bpp e FPS (OOF do treino) | Barras com IC | Braços separam dentro de faixas semelhantes | Concluir que o atalho de duração não existe |
| **F19** (pós-hoc) | Diagrama de confiabilidade (Platt) | Linhas por fold | Ridge subestima falsos; calibrar não resolve transferência | Chamar de probabilidade operacional |
| **F15** (pós-hoc) | ΔAUROC (combinado − espacial) por modelo, abertas e comerciais | Forest plot | Linear e RF não separam nas abertas; boosting separa | Tratar como confirmatório |
| **F13** (opcional, exploratório) | Validação interna B1 vs B3 (Δ +0,043 a +0,060) lado a lado com o teste externo | Dois painéis | Por que a diferença entre protocolos importa | Apresentar como resultado principal |

### Tabelas

| # | Conteúdo | Origem |
|---|---|---|
| **T1** | Composição: vídeos por classe, gerador, cenário; treino/desenvolvimento/reservado | `plan/counts.csv`, manifesto |
| **T2** | Contrato por fold (quem treina e quem é pontuado) | `cohort_contract` |
| **T3** | Catálogo de sinais (famílias, atributos, parâmetros) | `inventario_sinais_atual.csv` |
| **T4** | Parâmetros congelados (janela, preprocessamento, Ridge, bootstrap) | `protocol.json` |
| **T5** | Resultado principal: AUROC por fold e braço com IC; macro | `metrics.csv`, `open_endpoint.json` |
| **T6** | Métricas de limiar por fold e braço (limiar, matriz, TPR, TNR, balanced accuracy, MCC, F1, TPR@FPR) | `metrics.csv`, `confusion.csv`, `thresholds.csv` |
| **T7** | O que foi executado e o que não foi (substitui a tabela de experimentos mínimos) | este plano, seção 7 |
| **T8** | Comerciais por gerador, com a ressalva de análise secundária | `metrics.csv` |
| **T9** (apêndice) | Cobertura por região, classe e família | `coverage.csv` |
| **T10** (apêndice) | Sensibilidade ao classificador: AUROC macro por grupo, braço e modelo (pós-hoc) | `model_sensitivity/metrics.csv` |
| **T11** (apêndice) | Sensibilidade: AUROC, TPR, TNR e acurácia balanceada por fold e modelo | idem |
| **T13 a T16** (pós-hoc) | Codificação por grupo; controle de metadados × braços; AUROC por faixa; calibração | `encoding_calibration/*.csv` |
| **T12** (apêndice) | Hiperparâmetros escolhidos por fold, braço e modelo | `selected_hyperparameters.csv` |
| **T13** (apêndice) | Revisão humana e auditoria de timestamps | revisão regional, auditoria temporal |

## 5. Storyline dos resultados (ordem de leitura)

1. A base e o protocolo garantem reais e falsos no teste e separam por clipe e família (F2, T1, T2).
2. A extração cobre quase todos os vídeos (F11, T9), com uma limitação regional pequena e registrada.
3. Nas famílias abertas, o modelo espacial alcança AUROC 0,81–0,86 (F5, T5).
4. O contraste temporal predeclarado é inconclusivo (F6), em contraste com a validação interna (F13).
5. Em FPR baixo e com limiar transferido, o desempenho é moderado e incerto (F7, F8, T6).
6. Nos comerciais, a generalização é heterogênea e o limiar se desloca (F9, T8).
7. O controle de disponibilidade mostra um atalho pequeno, mas não nulo (F10).
8. Sensibilidade pós-hoc ao classificador (F14, F15, T10 a T12): linear e RF repetem o inconclusivo; o boosting separa os braços de forma desigual entre geradores e o limiar não transfere. Apêndice, rotulado como pós-hoc.
9. **Controle de codificação e calibração (F16 a T16, Emenda 3, pós-hoc):** metadados do arquivo separam os falsos abertos dos reais com AUROC 1,000 (ameaça de validade); os braços mantêm separação dentro de faixas de bpp e FPS (parcial); o padrão do boosting acompanha o FPS; calibrar não resolve a transferência. Próximo passo: recodificar e reextrair.
10. O que não foi testado fica explícito (T7, seção 8 do artigo).

## 6. Números citáveis e origem

| Número | Valor | Origem |
|---|---|---|
| Vídeos | 2.691 (271 reais + 2.420 sintéticos) | manifesto DF26 |
| Origens | 214 de desenvolvimento + 57 reservadas | `protocol.json`, `plan/folds.parquet` |
| Atributos | 609 = 285 + 324; colunas 1.425 (spatial) e 3.045 (combined) | inventário |
| Colunas retidas | 2.997 de 3.045 nas 7 famílias | consolidado 11.6 |
| Materialização | 2.067 vídeos, 0 falhas | `coverage.csv` |
| AUROC macro abertas | 0,843 spatial, 0,851 combined, 0,581 Q | `metrics.csv` |
| Δ primário | +0,008, IC −0,043 a +0,055 | `open_endpoint.json` |
| Comerciais macro | 0,696 spatial, 0,769 combined, 0,641 Q | `metrics.csv` |
| Revisão humana | 150/186 frames; face 115 TP, 3 FP, 0 FN; Dice 0,9844; 0 trocas de ID | revisão regional |
| Timestamps | 124 vídeos compatíveis com frame/FPS | auditoria temporal |
| Sensibilidade (pós-hoc), abertas | Δ combined − spatial: Ridge +0,008, logística +0,004, RF +0,011, boosting +0,077 [+0,020; +0,130] | `model_sensitivity/arm_deltas.csv` |
| Sensibilidade (pós-hoc), comerciais | Δ: Ridge +0,073, logística +0,107, RF +0,141, boosting +0,220; AUROC combinado RF 0,841, boosting 0,874 | idem |
| Controle de metadados, abertas | AUROC 1,000 (todos os metadados e só tempo); 0,947 só compressão; braços 0,843 e 0,851 | `encoding_calibration/metadata_controls_metrics.csv` |
| Duração por gerador | 5,042 s (Hunyuan, LTX, Kling); 5,062 s (Wan 2.2); reais 5,000 a 5,015 s | `video_metadata.csv` |
| Limiar do boosting nos comerciais | TPR 0,146, TNR 0,965, acurácia balanceada 0,556 (AUROC 0,874) | `model_sensitivity/metrics.csv` |

## 7. Escopo real (base da tabela T7)

O artigo descreve **o que foi executado**. O que o `.tex` antigo prometia e o código atual não implementa **não** é "pendência": sai do texto como promessa e entra em Limitações como **fora do escopo desta versão**.

| Item | Estado | Tratamento no artigo |
|---|---|---|
| Contraste confirmatório combined vs spatial | Executado | Resultado principal (inconclusivo) |
| Métricas secundárias e limiar (emenda 1) | Executado | Resultados 6.2 e 6.4 |
| Controle de disponibilidade Q | Executado | Resultado 6.6 |
| Comerciais por gerador | Executado (secundário, descritivo) | Resultado 6.5 |
| Validação interna (B0–B3), pilotos P2–P6, revisão regional, auditoria de timestamps | Executado em desenvolvimento | Exploratório, em 6.1 e 6.6, com rótulo |
| Referências aleatória e majoritária | Calculáveis **sem treino** a partir da prevalência (AUROC 0,5; AP = prevalência) | Linha de base nas figuras e tabelas, sem executar nada novo |
| Regressão logística, Random Forest, boosting | Sem código | **Fora do escopo**; remover do texto |
| Comparação com detectores profundos | Decisão do autor | **Fora do escopo**; remover do texto (contexto na seção 2.1) |
| Baseline só de metadados | Sem código | Fora do escopo; limitação |
| Perturbações (compressão, resize, FPS, blur, ruído) | Sem código | Fora do escopo; limitação central para RQ5 |
| Controles de movimento, duração e FPS | Sem código | Fora do escopo; limitação |
| Real-versus-real e corpora externos | Sem código | Fora do escopo; limitação |
| Ablação por família A–E e por região no teste reservado | Só em desenvolvimento | Exploratório; **não** reexecutar no teste (seria post hoc) |
| Calibração (Brier, ECE) | Decisão da emenda 1 | Fora do escopo; escores não são probabilidades |

O teste reservado e os comerciais já foram abertos. Se qualquer análise nova for feita neles, será **post hoc** e deve ser rotulada como tal. Nenhuma está planejada.

## 8. Afirmações proibidas (resumo)

Generalização por pessoa, gravação ou canal; robustez em perfil; "teste comercial intocado"; detector universal; probabilidade de falsidade ou acurácia operacional; localização causal da manipulação; aceleração física; PRNU ou ruído de sensor; sombra geométrica; validação anatômica de olhos e boca; superioridade sobre detectores profundos; equivalência a partir de IC que contém zero; atribuir ganho a contrastes não fornecidos ao modelo; usar as AUCs da primeira EDA (vazamento de origem); apresentar a validação interna (+0,043 a +0,060) como resultado principal; tratar os 4 vídeos sem rosto como abstenção.

## 9. Ordem de entrega e critérios de aceite

Ordem decidida pelo autor: **primeiro os slides, depois o artigo**; o `.tex` não é alterado agora.

1. **Aprovar este plano** (autor).
2. **Gerar as tabelas T1–T6 e as figuras** que alimentam os slides (F2, F5, F6, F7, F9, F10, F11), por script a partir dos artefatos versionados.
3. **Montar a apresentação** (seção 11) a partir desses artefatos e dos `.md`.
4. Reescrever Materiais e métodos (seção 4) com as fórmulas e o catálogo (seção 3), reaproveitando o que a apresentação já tiver explicado.
5. Redigir Resultados 6.1–6.6 com a explicação mínima de cada tabela e figura.
6. Discussão, Limitações e Conclusão.
7. Revisar referências em fontes primárias e preencher o checklist com os artefatos.
8. Só então editar o `.tex` e compilar o PDF, **mediante aprovação**.

**Critérios de aceite por seção:** (a) cada número aponta para um artefato; (b) cada fórmula, métrica, sinal, tabela e figura tem os cinco itens da seção 0.1; (c) nenhuma afirmação da seção 8; (d) cada análise é classificada como confirmatória, secundária predeclarada, exploratória ou post hoc.

## 10. Alterações propostas ao `.tex`, resumo

| Local | Ação |
|---|---|
| Resumo e título | Reescrever (seção 2) |
| 4.1 Estado do repositório | Remover |
| 4.2 Dados, 4.3 Pré-processamento, 4.4 Extração, 4.5 Protocolo, 4.7 Métricas | Reescrever |
| 4.6 Baselines e `tab:experimentos` | Substituir pela descrição do modelo real (Ridge ponderado) e pela tabela de escopo T7 |
| Seção 5 Plano de trabalho | Remover ou converter em Limitações e trabalhos futuros |
| Resultados | Reorganizar em 6.1–6.6 |
| Discussão, Limitações, Conclusão | Reescrever |
| `visao_geral_metodo.tex` | Revisar a legenda e os blocos (derivadas, classificador, calibração) **com aprovação** |
| Apêndices | Criar A–E |

## 11. Apresentação de slides (primeiro entregável)

**Premissas a confirmar:** duração de 15 a 20 minutos (cerca de 18 slides principais mais apêndice), público de banca/orientação, português. A apresentação parcial anterior (`docs/apresentacao_parcial/`, 56 slides, sem resultados de desempenho) **não é reaproveitada como conteúdo de resultado**; só a identidade visual e o gerador (`gerar_apresentacao.py`) podem ser reaproveitados, se você confirmar. Formato (PPTX ou página) e identidade visual ficam para a sua decisão.

Cada slide traz uma **mensagem única**, o que mostrar, a explicação mínima a falar e a fonte. Os números vêm da seção 6 deste plano.

| # | Slide | Mensagem | Conteúdo e visual | Explicação mínima (falar) | Fonte |
|---|---|---|---|---|---|
| 1 | Título | Sinais forenses explícitos sob mudança de gerador | Título, autores, data | — | — |
| 2 | Problema | Vídeos gerados por IA evoluem mais rápido que os detectores | Contexto: DF26 (271 reais, 2.420 sintéticos; detectores treinados em FF++ chegam a 69,7% AUROC no melhor caso, conferir na fonte) | O que é um detector e por que generalizar é difícil | DF26 |
| 3 | Pergunta e hipótese | Os derivados temporais acrescentam aos sinais espaciais? | Pergunta congelada, hipótese falsificável, critério (IC contém 0 = inconclusivo) | Por que é falsificável | Protocolo |
| 4 | Visão geral do método | Sinais explícitos + modelo simples | F1 (diagrama): vídeo → regiões → sinais → vetor → Ridge → escore | Quem é determinístico e quem é aprendido | seção 1A |
| 5 | Dados | 2.691 vídeos, 7 famílias, origem como unidade | T1 resumida (abertas × comerciais) | O que é "origem" e por que reais e falsos ficam juntos | `counts.csv` |
| 6 | Protocolo | Família fora do treino, reais no teste | F2 (contrato por fold: 7 folds, 57 reais reservados) | Por que os 57 reais se repetem; comerciais só avaliam | `cohort_contract` |
| 7 | Regiões | Cinco regiões por vídeo | F3 (quadros com regiões, inclusive falhas) | MediaPipe é pré-treinado e congelado; corpo não é instância | revisão regional |
| 8 | Sinais A–E | 609 atributos explícitos | Tabela dos nove blocos (3.2) com um exemplo visual (F4) | O que cada família mede, em uma linha | inventário |
| 9 | Do quadro ao vídeo | Mediana espacial e derivadas temporais | Fórmulas de d1, d2 e mediana do módulo; exemplo do par de olhos (mediana espacial real 92,40 × falso 85,47; \|d1\| 2,99 × 6,00) | Derivada do descritor, não aceleração física; NaN nunca vira zero | exemplo didático (consolidado 11.5) |
| 10 | Modelo | Ridge ponderado, escore não calibrado | Fórmula do Ridge e do escore | Por que um modelo simples; por que o escore não é probabilidade | `regional_fusion.py` |
| 11 | Como medimos | AUROC e o contraste primário | AUROC em uma frase; ΔAUROC; IC por origem | Como ler 0,8 e um IC contendo 0 | seção 3.4 |
| 12 | Qualidade dos dados | A extração cobre quase tudo | F11: 2.067 vídeos, 0 falhas; 4 vídeos sem rosto pontuados; 2.997/3.045 colunas | O que cobertura não significa | `coverage.csv` |
| 13 | Resultado 1 | Boa separação com a família fora do treino | F5: AUROC por fold e braço com IC (0,81–0,87 abertas) | O que 0,81 quer dizer; IC condicional | `metrics.csv` |
| 14 | Resultado 2 (primário) | Ganho temporal **não demonstrado** | F6 forest plot: +0,033, +0,009, −0,018; média +0,008 [−0,043; +0,055] | Inconclusivo não é "não ajuda"; contraste com a validação interna (+0,043 a +0,060) | `open_endpoint.json` |
| 15 | Limiar e operação | Moderado em FPR baixo | F7 ROC, F8 matrizes de confusão, T6 (TPR@FPR 5% 0,406 × 0,243) | O que é limiar do treino; 1/57 de resolução | `confusion.csv`, `thresholds.csv` |
| 16 | Geradores comerciais | Generalização heterogênea | F9 e T8: Kling 0,511, Grok 0,584, Veo 0,857, Wan 2.6 0,832 (spatial) | Deslocamento de limiar; Wan 2.6 próximo do Wan 2.2; análise secundária | `metrics.csv` |
| 17 | Controle de atalho | Disponibilidade carrega algum sinal | F10: Q 0,53–0,72 | O que Q mede; não explica o resultado | `metrics.csv` |
| 17b | Sensibilidade ao classificador (pós-hoc) | Linear e RF repetem o inconclusivo; o boosting separa, desigualmente | F15 (Δ por modelo) e F14 (por gerador); T10 | Que é pós-hoc, que o Ridge é o principal e que o limiar do boosting não transfere (TPR 0,146 nos comerciais) | `model_sensitivity/` |
| 18 | Limites | O que não afirmamos | Lista curta: clipe e família (não pessoa), sem perfil, sem perturbações, sem calibração, domínio de fala | Por que cada limite existe | consolidado 12 |
| 19 | Conclusão | Respostas às RQs | Tabela da seção 1 | — | seção 1 |
| 20 | Próximos passos | Do protocolo ao artigo | Artigo e trabalho futuro | — | — |

**Exemplo com vídeo:** o slide 9 pode usar V1 (par real × falso com quadros, série, mediana, \|d1\| e escore); o slide 14 pode usar também V1 do Wan 2.2.

**Apêndice (opcional):** catálogo completo de sinais (T3); parâmetros congelados (T4); revisão humana e auditoria de timestamps (T10); métricas por gerador (T8); resultados de desenvolvimento B0–B3 (F13, rotulado como exploratório); referências.

**Regras para os slides:** cada gráfico traz o eixo, a escala, a linha de referência (0,5 ou prevalência) e a legenda com a fonte; nenhum número sem artefato; nenhum slide afirma algo da seção 8; as notas do apresentador seguem a explicação mínima da seção 0.1.
