# Consolidado do projeto: detecção de vídeos gerados por IA com sinais forenses explícitos

**Documento-mestre de referência** · consolida os Markdown anteriores de `docs/` (mapa de origem na seção 16) e **referencia** as emendas `docs/emenda_metricas_limiar.md` (seção 5.5), `docs/emenda_modelos_sensibilidade.md` (seção 5.6) e `docs/emenda_controle_codificacao_calibracao.md` (seção 5.7) · estado em **1º de dezembro de 2026**.

Finalidade: (1) explicar o projeto inteiro em um só lugar, do problema ao pipeline, dos sinais ao protocolo, dos resultados às limitações; (2) servir de **fonte única para preencher o artigo**, com a classificação de cada afirmação em *confirmada*, *exploratória*, *planejada* ou *proibida*; (3) registrar o que foi decidido, por quê, e o que ainda falta.

Convenções de status usadas ao longo do texto:

| Rótulo | Significado |
|---|---|
| **[CONFIRMADO]** | Executado, verificado e reproduzível nos artefatos do repositório |
| **[EXPLORATÓRIO]** | Obtido em desenvolvimento, com protocolo antigo ou amostra pequena; não é resultado final |
| **[PLANEJADO]** | Decidido no protocolo, ainda não executado |
| **[PROIBIDO]** | Afirmação que os dados atuais não sustentam; não pode entrar no artigo |

---

## 1. Resumo executivo

**Pergunta científica.** Até que ponto violações texturais, fotométricas, espectrais, geométricas e temporais compartilhadas por diferentes geradores de vídeo podem ser capturadas por descritores explicitamente definidos e usadas por modelos tabulares para detectar vídeos gerados por IA?

**Tese.** Uma representação forense *explícita, regional, temporal e auditável* (e não uma rede profunda treinada ponta a ponta) pode fornecer evidência discriminativa que generaliza para **geradores e clipes não vistos**, desde que os atalhos de aquisição, conteúdo e movimento sejam controlados. Resultados negativos também são publicáveis se o fenômeno for demonstrado com rigor.

**Pergunta operacional congelada (confirmatória).** *Os derivados temporais (medianas dos módulos de d1 e d2 por descritor) acrescentam discriminação aos sinais espaciais em clipes reservados, quando a família geradora avaliada fica fora do treino?* Contraste primário: **espacial + temporal (braço "combined") menos espacial (braço "spatial")**, média não ponderada de ΔAUROC nas três famílias open-weight, intervalo bootstrap pareado por origem.

**Sistema.** Vídeo → amostragem (4 s iniciais, 20 amostras a 5 Hz nominais) → regiões (MediaPipe: rosto, olhos, boca, corpo, fundo) → 285 descritores espaciais por região e 324 resumos temporais → vetor por vídeo (5 tipos regionais × 285 = 1.425 colunas espaciais; × 609 = 3.045 combinadas) → **Ridge ponderado por classe** → escore por vídeo (não calibrado) → AUROC por família com IC bootstrap por origem.

**Dados.** DF26 (Hugging Face): 271 reais e 2.420 sintéticos (1.626 open-weight de 3 famílias + 794 comerciais de 4 geradores), cenários de fala com uma pessoa. A unidade de independência garantida é **cenário/clipe**, *não* pessoa, canal ou gravação.

**Estado em 01/12/2026**

| Marco | Estado |
|---|---|
| Método candidato revisado e **congelado** (commit `595b587`, marcador `methodology/final_release.json`) | **[CONFIRMADO]** com exceção de backup documentada (cópias no mesmo host) |
| Materialização Silver/Gold neutra dos **2.067 vídeos** planejados | **[CONFIRMADO]** concluída 04:15 de 01/12; 0 falhas |
| Revisão de cobertura pós-extração | **[CONFIRMADO]** sem bloqueio; 4 vídeos de 1 origem sem rosto, **todos pontuados** (sem abstenções) |
| Emenda 1 (métricas secundárias e regra de limiar) + script `methodology/secondary_metrics.py` | **[CONFIRMADO]** aprovada em 01/12/2026 e registrada em nova liberação (6.6) |
| Pontuação do benchmark (`score`) | **[CONFIRMADO]** executada em 01/12/2026; `results/` imutável; 0 falhas, 0 abstenções (seção 11.7) |
| Métricas secundárias (`secondary_metrics`) | **[CONFIRMADO]** executadas após o `score`; descritivas (seção 11.7) |
| Emenda 3 (controle de codificação e calibração) + script `methodology/encoding_calibration.py` | **[CONFIRMADO]** registrada (`a50ac06`) antes de rodar; executada uma vez em 01/12/2026; pós-hoc (seção 11.9). **Achado:** metadados do arquivo (duração, nº de quadros, FPS) separam os falsos abertos dos reais com AUROC 1,000; ameaça de validade |
| Emenda 4 (ensemble final, modelo salvo e servido) + `methodology/final_model.py`, `serving/` | **[CONFIRMADO]** registrada (`8fda7c2`) antes da avaliação; pós-hoc. Ensemble Ridge + RF + boosting: AUROC médio 0,916 (abertas) e 0,885 (comerciais), abaixo do boosting nas abertas e sem resolver os folds Wan. Artefato em `artifacts/final_ensemble_v1/`; detalhes em `docs/resultados_emenda4_ensemble_final.md` |
| Emenda 2 (sensibilidade ao classificador: logística, Random Forest, boosting) + script `methodology/model_sensitivity.py` | **[CONFIRMADO]** aprovada e registrada (`89261a3`) antes de rodar; executada uma vez em 01/12/2026; pós-hoc (seção 11.8) |
| Figuras e tabelas para slides/artigo (`methodology/make_figures.py`, `docs/figuras_resultados/`) | **[CONFIRMADO]** geradas por script versionado com checagem contra o endpoint oficial |
| Revisão humana de regiões | **[PARCIAL]** 150/186 frames; sem suporte para perfil |
| Edição do artigo (.tex/PDF) | **[BLOQUEADO]** exige plano aprovado pelo autor |

**Resultados em uma frase (01/12/2026).** Com a família geradora fora do treino, a representação espacial discrimina bem (AUROC macro 0,843 nas abertas) e os derivados temporais **não mostraram ganho demonstrável** com o Ridge (Δ +0,008, IC 95% −0,043 a +0,055, inconclusivo). O ganho de +0,043 a +0,060 da validação interna (11.2) não se reproduziu no teste externo. Na sensibilidade pós-hoc (11.8), logística e Random Forest repetem o resultado nas abertas, mas um boosting separa os braços (Δ +0,077, IC +0,020 a +0,130), com ganho concentrado em alguns geradores e **limiar do treino que não transfere** aos comerciais.

---

## 2. Cronologia e linha de decisões

| Data (2026) | Evento | Consequência |
|---|---|---|
| 26/09 | Avaliação de viabilidade do artigo (commit `d639fb2`); versão do PDF de trabalho (set/2026) | Projeto viável; protocolo LOGOS original inválido (sem reais no teste) |
| set–out | Pipeline Bronze/Silver/Gold, sinais A–E v0.2/v0.3.1, DVC/MinIO/Prefect; EDA v1 | Gold dos smoke tests; primeira EDA com vazamento de origem foi **descartada** (substituída por `source_disjoint_v2`) |
| 04/11 | Plano de robustez e plano de execução restrito; execução `robust_candidate_v1` | Gold regional 2.691 vídeos / 22.502 linhas / 649 colunas; comparação B0–B3 |
| 11/11 | Auditoria de congelamento; candidata de regiões v2; registro metodológico; plano condicionado do artigo | Falhas de ROI/IDs confirmadas; congelamento negado; v2 corrige associação e máscaras |
| 15/11 | Candidata técnica: recuperação de perfil, janela fixa de 4 s, pacote cego de revisão humana, lock de ambiente | `protocol.json`; pacote `regions_v3_20261115` |
| 18/11 | Plano de consolidação regional, classificação e artigo (P0–P7) | Arquitetura de dados e comparadores A–D |
| 23–25/11 | Auditoria de timestamps (28 + 96 vídeos); pilotos P2–P6; barreira temporal | 124 vídeos compatíveis com frame/FPS; P6 inconclusivo |
| 26–29/11 | Revisão parcial humana, complemento de perfil, comparação confirmatória fixada, executor integral (`final_candidate`) | Endpoint primário e contrato de execução |
| 30/11 | Revisão técnica aprovada (`699a3db`); autor **aceita o risco de backup no mesmo host**; liberação `595b587`; início da materialização | Execução em 6 processos em paralelo (ver 6.8) |
| 01/12 | Materialização concluída; revisão de cobertura | Pronto para decisão sobre pontuação |

---

## 3. Fundamentação, perguntas e hipóteses

### 3.1. Posicionamento na literatura

O projeto **não** reivindica a invenção de LBP, SIFT, FFT ou resíduos. Contribuição defensável: uma **representação tabular forense explícita, regional e temporal**, com **protocolo de avaliação agrupado por clipe e família geradora** e **auditoria de atalhos**. Concatenar descritores conhecidos e treinar um classificador seria uma contribuição fraca; o valor está no protocolo e nos controles.

| Linha de literatura | Papel no projeto | Limite de transferência |
|---|---|---|
| Detectores profundos (VideoMAE, TimeSformer, DeMamba, AIGVDet, M2TR) | Mostram que informação espaço-temporal discrimina; VideoMAE/TimeSformer são representações, não detectores forenses | Resultados não se transferem numericamente ao pipeline tabular |
| Priors físicos/temporais (D3, NSG-VD, STALL, V-PVP, WaveRep, Grab-3D) | Motivam segunda ordem temporal e consistência física | D3 usa embeddings pré-treinados; NSG-VD usa fluxo de probabilidade, não Sobel; nenhum foi reproduzido |
| Forense clássica (LBP, Sobel, Laplaciano, SIFT, bilateral, espectro, fotometria) | Fundamenta cada descritor | GLCM (Haralick) **não** está implementado; o resíduo bilateral não é PRNU |
| Auditoria de atalhos (Michels et al. 2026; Cakiroglu et al. 2026 / VidAudit; DF26) | Motiva controles de movimento, FPS, amostragem, origem do corpus real | Motiva controles; não prova que explicam estes resultados |
| Tabular híbrido (Nirob et al. 2026; Qiu et al. 2026; Tolosana 2022; Kawabe 2023; Guarnera 2024; Uddin 2026) | Fusão de descritores e especialistas regionais | Evidência em imagens ou outros domínios; não valida o Ridge nem as máscaras aqui |
| Séries temporais (catch22, tsfresh, MiniROCKET, InceptionTime, GRU-D, Lomb-Scargle) | Alternativas futuras e justificativa de preservar máscara de observação | Fora do escopo atual; não são requisito |

### 3.2. Perguntas de pesquisa (estrutura do artigo)

- **RQ1.** Sinais explícitos discriminam real/sintético quando o gerador de teste não aparece no treino?
- **RQ2.** Quais famílias de sinais (textura/bordas, estrutura local, resíduo, frequência, fotometria, temporalidade) são estáveis entre geradores?
- **RQ3.** Quais regiões oferecem evidência complementar, e quais só capturam conteúdo ou erro de segmentação?
- **RQ4.** Os derivados temporais acrescentam informação além dos espaciais ou reproduzem diferenças espúrias de FPS, duração e movimento?
- **RQ5.** O desempenho persiste após controlar compressão, resize, codec, resolução, FPS, cenário, identidade/conteúdo e movimento?
- **RQ6.** Qual é a relação desempenho–custo–auditabilidade frente a baselines profundos?

### 3.3. Hipóteses falsificáveis

H1: a representação completa supera um baseline só de metadados/aquisição com gerador não visto. H2: espectrais/residuais transferem mais que descritores dependentes de conteúdo, mas perdem com recompressão/resize. H3: o ganho temporal só aparece com tempo físico e movimento balanceado. H4: contrastes regionais acrescentam informação sem depender de fallback. H5: nenhum grupo isolado mantém o mesmo desempenho em todos os geradores; o valor da fusão é complementaridade e estabilidade. **As hipóteses são mantidas mesmo se refutadas.**

Hipótese confirmatória registrada no protocolo congelado: *preservar resumos de variação temporal acrescenta discriminação aos mesmos sinais espaciais* (braço combined − spatial). O contraste B vs. pooling A não responde a essa pergunta.

---

## 4. Dados

### 4.1. DF26: composição

| Item | Valor |
|---|---|
| Vídeos totais | 2.691 (271 reais + 2.420 sintéticos) |
| Open-weight | 1.626 = 3 famílias × 542: HunyuanVideo 1.5 (i2v/t2v), LTX 2.3 distilled (i2v/t2v), Wan 2.2 14b (i2v/t2v) |
| Comerciais | 794: Grok Imagine (199), Kling 3.0 (198), Veo 3.1 (200), Wan 2.6 (197) |
| Cenários | Direct_to_Camera_Casual, Studio_Interview, Official_Statement (comerciais não incluem Official_Statement) |
| Elegíveis para treino | 1.897 (271 reais + 1.626 open-weight); 624 comerciais fora da reserva excluídos por protocolo |
| Origem | `source_key = df26_scenario + "/" + df26_clip_id` (≈271 origens: 214 de desenvolvimento, 57 reservadas) |

Metadados de governança preservados na Gold e **nunca usados como preditores**: `benchmark_dataset`, `df26_clip_id`, `df26_scenario`, `df26_generator(_canonical)`, `df26_generator_family`, `df26_generator_availability` (`real`/`open_weight`/`commercial`/`unknown`), `df26_training_role`, `df26_allowed_for_training`, `df26_allowed_for_evaluation`.

### 4.2. Regras de uso (licença DF26)

- Open-weight: treino permitido sob o protocolo LOGOS (omitir uma família do treino).
- Comerciais: **evaluation-only**, inclusive dados derivados. Proibido orientar seleção, calibração, limiar ou adaptação do extrator com seus resultados.
- Treinar em todas as famílias abertas **fora de LOGOS** não deve ser assumido como autorizado; manter modelos por fold ou obter esclarecimento dos mantenedores. (O desenho congelado treina em todas as abertas **apenas** nos folds cujo teste é uma família comercial, o que é consistente com a regra.)
- Reportar ROC-AUC e EER por variante/família e macro, conforme a ficha do dataset (EER fica descritivo; seu limiar não é reaproveitado).

### 4.3. Exposição histórica dos comerciais (obrigatória no artigo)

A EDA antiga produziu descrições de **794** comerciais (Grok 199, Kling 198, Veo 200, Wan 2.6 197) e quantis/qualidade foram calculados antes de restringir a treináveis. Não houve ajuste de modelo comercial, mas **não se pode chamar o conjunto comercial de "teste nunca observado"**. No artigo: distinguir (a) uso para ajuste, (b) EDA descritiva prévia e (c) avaliação preditiva final, com cronologia.

### 4.4. Catálogo por links (secundário)

Manifesto versionado de 2.039 links (1.072 reais, 967 falsos). Só pode ser validação externa após auditoria de disponibilidade, licença, rótulos, duplicatas e cadeia de recompressão. **Não sustenta o resultado principal.**

### 4.5. Camadas medalhão

| Camada | Conteúdo | Grão |
|---|---|---|
| Bronze | Vídeos MP4 e `bronze_manifest(_df26).csv` (`video_id`, `source_url`, `filename`, `storage_path`, `sha256`, `label`, `status`, `source_type`) | vídeo |
| Silver metadata | JSON/Parquet de MediaPipe por frame (bbox, bbox expandida, `source`, `detector_score`, FPS, timestamps) | frame × região |
| Silver features | Sinais A–E por frame e região; `video_features`; `temporal_features` | frame×região; vídeo×região; vídeo×região×track |
| Gold regional | `gold_video_region_dataset.parquet` | vídeo × região (× track) |
| Gold de treino | `gold_training_dataset.parquet` (somente linhas aptas) | vídeo × região apta |
| Reports | `pipeline_latest.json`, `metrics.json`, logs, plots, contratos, Great Expectations | — |

Origens de região (`source`): `mediapipe_face_detector`, `mediapipe_face_landmarker`, `mediapipe_face_detector_landmarker`, `mediapipe_image_segmenter`, `computed_background`, `fallback_center`, `fallback_body_geometry`. Critérios de `is_trainable`: rótulo Real/Fake, `n_frames>0`, `metadata_rows_used>0`, `missing_feature_ratio` aceitável, `quality_flag==ok`.

---

## 5. Protocolo experimental

### 5.1. Unidade de independência e partições

- **Unidade de reamostragem e de partição: origem** (`cenário/clipe`). Todas as versões geradas e o real do mesmo clipe ficam do mesmo lado.
- **Reserva (teste):** `SHA256("df26-source-v1:" + source_key)`, primeiros 8 bytes como inteiro big-endian, dividido por 2⁶⁴; se < 0,2, a origem é reservada. Fração nominal, não estratificada: **214 origens de desenvolvimento e 57 reservadas**.
- **Fold interno (desenvolvimento):** `SHA256("robust-inner:26:" + source_key)`, 8 bytes, módulo 3 (semente 26; 3 folds).
- Nenhum atributo `df26_*`, caminho, nome de arquivo ou `track_id` entra como preditor.
- **Limite documentado:** o prefixo numérico `^(\d+)_\d+$` dos clipes reais de Official_Statement aparece nos dois lados do corte para 7 prefixos (38 clipes: 29 desenvolvimento, 9 reserva). Não há prova de que o prefixo identifique pessoa/gravação, mas **não se pode afirmar independência por pessoa**. Conclusão restrita a **clipe e família geradora**.

### 5.2. Contrato por fold (`cohort_contract`)

Para cada família geradora (7 folds: 3 abertas + 4 comerciais):

| Vídeo | Pode ajustar | Pode receber escore |
|---|---|---|
| Real de desenvolvimento autorizado | todos os folds | nenhum |
| Falso aberto de desenvolvimento | todos exceto o da própria família | nenhum |
| Real reservado autorizado | nenhum | **todos** os folds |
| Falso reservado autorizado | nenhum | somente o fold da própria família |
| Comercial de desenvolvimento (não reservado) | nenhum | nenhum |

**Tamanhos (plano, `counts.csv`).** Por fold aberto: treino 214 reais + 856 falsos; inferência 57 reais + 114 falsos. Por fold comercial: treino 214 reais + **1.284 falsos abertos (todas as 3 famílias abertas)**; inferência 57 reais + 42 ou 43 falsos comerciais. Os 57 reais reservados são **os mesmos** em todos os folds: não somar como independentes.

> **Observação importante.** O desenho congelado já implementa "treinar em todos os geradores abertos e testar nos comerciais": cada comercial é um fold próprio, com reais reservados no teste. A tabela antiga `df26_logos_splits.csv` (com `reference_real` fora do teste no fold `commercial_final`) é o artefato legado e **não** é o protocolo da candidata.

**Executor integral** (`src/data_engineering/final_candidate.py`): `plan` (sem abrir vídeos), `smoke`, `materialize`, `score`. Materializar não autoriza ajuste; ajustar não autoriza pontuar. `materialize`/`score` só rodam com `final_release.json` aprovado, HEAD igual ao commit do marcador e worktree limpa.

### 5.3. Comparação confirmatória (endpoint primário)

- Braços (mesma população, mesma janela, mesmo Ridge e parâmetros): **spatial** = 285 descritores × 5 tipos (1.425 colunas candidatas); **combined** = spatial + 324 derivados (3.045).
- **Endpoint primário:** por família aberta, ΔAUROC = AUROC(combined) − AUROC(spatial) nos mesmos vídeos com ambos os escores finitos (empates valem 0,5); primário = **média não ponderada nas três famílias abertas**. Se uma família não tiver ambas as classes no suporte comum, o primário é não estimável (não se retira a família).
- **IC:** percentil 95%, 1.000 reamostragens, semente 26, reamostrando **origens** conjuntamente entre braços e famílias (preserva reais compartilhados e a associação real/versões); réplicas sem ambas as classes são descartadas e contadas; sem réplicas válidas, não há IC. IC é **condicional aos modelos ajustados** (sem retreino).
- Interpretação: limite inferior > 0 favorece contribuição temporal; IC contendo 0 é inconclusivo (não prova equivalência). Vale condicional à cobertura.
- Publicar por braço, classe e família: planejados, falhas de extração, abstenções, pontuados, suporte comum. **Abstenção não é zero.** Nenhum limiar, nenhuma acurácia operacional.
- Secundários/exploratórios: B vs. pooling A; especialistas e contrastes; Q (só disponibilidade); ablações por região e por família de sinal; controles de compressão/movimento; resultados comerciais (por gerador, separados do primário).
- Multiplicidade: confirmatório = somente B3 vs. B1 (combined vs. spatial); o resto é exploratório.

### 5.4. Métricas

AUROC de escores (Fake = positivo):
$$\widehat{AUC}=\frac{\sum_{i:y_i=1}\sum_{j:y_j=0}w_iw_j\{1[s_i>s_j]+\tfrac12 1[s_i=s_j]\}}{(\sum_{y_i=1}w_i)(\sum_{y_j=0}w_j)}$$
Pesos unitários por vídeo no pontual; multiplicidades de origem no bootstrap. 0,8 ≈ 80% dos pares fake/real ordenados corretamente, **não** 80% de acertos. Verificada contra soma explícita de pares em 200 casos aleatórios (empates e pesos zero incluídos).

AUC absoluta univariada (`max(AUC, 1−AUC)`, via Mann-Whitney U) é triagem exploratória com viés de orientação; `best_auc`/mediana não são AUC de modelo. A ablação univariada LOGOS orienta o sinal pela diferença de medianas no treino.

**Métricas secundárias e limiar: definidas na emenda 1** (`docs/emenda_metricas_limiar.md`, aprovada em 01/12/2026), calculadas **depois** do `score` por `methodology/secondary_metrics.py`. Resumo (detalhes na seção 5.5):

- Sem limiar: AUROC, AUPRC (com a prevalência de falsos), EER (descritivo), pAUC FPR ≤ 0,10 (McClish).
- Com limiar: matriz de confusão, TPR, TNR, FPR, FNR, precisão, VPN, F1, acurácia balanceada, MCC, TPR@FPR 5% e 10% (sem interpolação), HTER; acurácia simples só em apêndice.
- **Fora desta versão:** Brier, ECE, Cllr e curvas de confiabilidade (os escores do Ridge não são probabilidades; reportá-los seria **[PROIBIDO]**); TPR@FPR 0,1% (inviável com 57 reais). Delta 0,031 = 3,1 pontos na escala 0–100, não ganho relativo.

---

### 5.5. Emenda 1: métricas secundárias e regra do limiar (`docs/emenda_metricas_limiar.md`)

- **Escopo.** Só acrescenta métricas secundárias, descritivas e pré-especificadas. Não muda o endpoint primário, os braços, a janela, as partições nem o estimador; `methodology/protocol.json` permanece intacto.
- **Limiar.** Um por fold × braço (spatial, combined e o controle Q), calculado **só no treino do fold** com escores fora da dobra (3 dobras internas por origem, `robust-inner:26:`): **T-Youden** (primário: maximiza TPR − FPR; empate → menor FPR, depois maior limiar) e **T-FPR5** (secundário: menor limiar com FPR ≤ 5% nos reais OOF). Decisão: `escore ≥ limiar` ⇒ Fake. Nos folds comerciais o limiar vem do OOF das três famílias abertas. É **proibido** escolher ou retocar limiar com dados reservados ou comerciais.
- **Agregação.** Por fold; macro separado para as 3 abertas e para as 4 comerciais; **não** somar matrizes de confusão (os 57 reais reservados se repetem em todos os folds). Abstenções ficam fora das métricas, com cobertura publicada e uma sensibilidade de pior caso (abstenção conta como erro da classe).
- **Incerteza.** IC percentil 95%, 1.000 reamostragens de origens, semente 26, condicional aos modelos e limiares. Contrastes entre braços são descritivos, sem valores-p nem correção de multiplicidade.
- **Resolução.** O FPR só varia em passos de 1/57 ≈ 1,75%; EER, pAUC e TPR@FPR herdam essa granularidade.
- **Resultados comerciais.** Mesmas métricas, por gerador. Queda de TPR/TNR sob o limiar das abertas é leitura de deslocamento de limiar entre domínios.
- **Implementação e restrições do executor.** `methodology/secondary_metrics.py` fica fora de `src/` (editar `src/` invalidaria a chave de cache). O `release_id` exige worktree limpa e HEAD igual ao último commit que tocou `final_release.json`; por isso a emenda e o script entram por **nova liberação** (6.6). O script recalcula os escores spatial/combined e aborta se divergirem de `results/predictions.csv`.

### 5.6. Emenda 2: sensibilidade ao classificador (`docs/emenda_modelos_sensibilidade.md`)

- **Natureza.** Análise **pós-hoc** (os reservados e comerciais já tinham sido abertos), aprovada em 01/12/2026 e registrada em commit **antes** da execução. O Ridge segue como resultado principal; nada é escolhido por desempenho no reservado.
- **Modelos e grades fixas.** Regressão logística L2 balanceada (C ∈ {0,01; 0,1; 1; 10}), Random Forest (500 árvores; `max_features` ∈ {sqrt, 0,3}; `min_samples_leaf` ∈ {1, 5}) e boosting por histograma (`learning_rate` ∈ {0,05; 0,1}; `max_depth` ∈ {3, nenhum}; 200 iterações com parada antecipada). Mesmos 7 folds, braços, pré-processamento, limiar T-Youden, métricas e bootstrap da Emenda 1.
- **Escolha de hiperparâmetros** só nas 3 dobras internas por origem do treino (AUROC OOF); o OOF do vencedor também gera o limiar (levemente otimista, declarado).
- **Implementação.** `methodology/model_sensitivity.py` fora de `src/`, ambiente `.venv-sensitivity` (lock do método + scikit-learn 1.8.0), recusa rodar com emenda/script não commitados; lê só artefatos já publicados. Saída imutável em `model_sensitivity/`.

### 5.7. Emenda 3: controle de codificação e calibração (`docs/emenda_controle_codificacao_calibracao.md`)

- **Natureza.** Análise **pós-hoc**, registrada em commit (`a50ac06`) **antes** da execução; o Ridge segue como resultado principal. As faixas de estratificação (bpp < 0,07, 0,07 a 0,15, ≥ 0,15; FPS 16, 24, ≥ 25) foram definidas a partir de uma inspeção **só dos metadados dos arquivos**, sem olhar escores, e declaradas na emenda.
- **Análises.** (A) descrição da codificação por grupo; (B) controles só com metadados (Ridge, Random Forest, boosting) nos 7 folds; (C) AUROC dos braços por faixa de bpp e de FPS (escores OOF do treino e reservados); (D) calibração Platt e isotônica ajustada só no treino (Brier, log-loss, ECE); (E) verificação contra os artefatos publicados.
- **Implementação.** `methodology/encoding_calibration.py` fora de `src/`, ambiente `.venv-sensitivity`; reutiliza Emendas 1 e 2; metadados via `ffprobe`. Saída imutável em `encoding_calibration/`.

---

## 6. Engenharia de dados e reprodutibilidade

### 6.1. Stack

Python 3.12; yt-dlp (links); OpenCV; MediaPipe (FaceDetector, FaceLandmarker, ImageSegmenter); pandas/pyarrow/DuckDB; scikit-image/SciPy; DVC (versionamento e execução reprodutível); MinIO (S3 local, via Docker Compose); Prefect (orquestração opcional); Great Expectations (contratos); Pytest; Docker. CI/CD fora do escopo. Spark e GPU **não** são requisitos (o ganho é processar um vídeo por vez com checkpoints).

### 6.2. Estrutura do repositório

`src/shared/` (extratores, vídeo, máscaras) · `src/data_engineering/` (ingestão, preprocessing, pipeline, datasets, método, executor integral) · `src/ml/` (pré-processamento, visão regional, fusão) · `src/research/` (revisão humana, auditoria temporal, pilotos, endpoint, restauração) · `src/api/` (serviço futuro) · `eda/` (EDA e auditorias) · `pipelines/*/dvc.yaml` (`df26`, `df26_regions_v2`, `df26_robust`, `df26_freeze`, `candidate`) · `methodology/` (`protocol.json`, `final_release.json`, rosters) · `tests/` · `docs/`.

### 6.3. Contratos de dados

`bronze_source_csv` (link,label) · `bronze_manifest` · `frame_metadata` · `frame_features` · `video_features` · `temporal_features` · `gold_video_region_dataset` · `gold_training_dataset` · `prediction_payload` (futuro). `--fail-on-error` bloqueia: Bronze vazio, contratos falhando, Silver vazia, Gold sem treináveis, `missing_feature_ratio` e `fallback_center_ratio` acima do limite. Não duplicatas, sem infinitos, sem comerciais/inelegíveis no treino, sem temporal preenchido sem suporte.

### 6.4. DVC, MinIO, lake e orquestração

`dvc repro` executa Bronze → Silver → Gold → validação; `dvc push` envia cache por hash (`s3://<bucket>/dvc/files/md5/...`); `publish-lake` cria cópia navegável (`lake/bronze|silver|gold|reports`). Prefect: `run`, `run --no-push`, `serve --cron/--interval-seconds`. Container `data-pipeline` + `minio` (endpoint `minio:9000` dentro do compose, `localhost:9000` no host). O DVC no mesmo host **não** é backup externo. A Bronze do DF26 (5.391 objetos) foi enviada ao MinIO e verificada por `dvc status -c`; restauração remota de dois vídeos reproduziu as dez linhas regionais e os escores.

### 6.5. Checkpoints e chaves de cache

- Um vídeo por unidade; checkpoint publicado por `rename` atômico; vídeo interrompido recomeça.
- A chave da execução é o hash de {protocolo, manifesto, roster, `neutral`, hashes de **todos** os `src/**/*.py`, inventário, pesos e lock}. **Qualquer edição em `src/` invalida os checkpoints.**
- Chave do shard: `sha256(video_id + ":" + sha256(arquivo MP4))`. Checkpoint adulterado é erro, não reutilização.
- Cache de sinais por frame usa o conteúdo integral do JSON de regiões e os módulos espaciais; alterar uma região invalida sinais e contrastes dependentes do vídeo.

### 6.6. Congelamento e liberação

- `methodology/protocol.json` (`forensic_tabular_candidate_2026_11_15`), `docs/inventario_sinais_atual.csv` (609 colunas, com hashes), `requirements-method.lock` (33 pacotes, CPU, Linux x86_64, Python 3.12), pesos MediaPipe com SHA-256, lock DVC do DF26.
- `final_release.json`: `status: approved`, candidata revisada `699a3db`, data 30/11/2026, escopo "Held-out clips and generator family; no identity, source-recording or profile robustness claim", exceção `backup_exception`, `private_archive_sha256 = c412be45…bbecc7da`, ordem "materializar primeiro; revisar cobertura e falhas antes de decidir pontuar".
- Liberação original no commit `595b587` (HEAD = commit do marcador; worktree limpa). A **nova liberação de 01/12/2026** inclui a emenda 1, o script de métricas e a documentação consolidada, e acrescenta o campo `amendments` ao marcador (hash da emenda e do script); os hashes de entrada do método e o `status: approved` permanecem os mesmos. Depois dela, o HEAD é o commit do marcador e qualquer commit posterior bloqueia `materialize`/`score` até nova liberação.
- Pacote privado de recuperação: 376 arquivos (código, pesos, evidência humana, inventário, utilitário de restauração) verificados por hash; restaurado em diretório limpo com reprodução dos dois relatórios humanos. Cópia adicional em `C:` (Windows). **Ambas as cópias estão no mesmo computador**: o autor **aceitou o risco**; isto não constitui recuperação fora do host.
- Suíte: **118 testes** passaram na candidata (incluindo replay de desenvolvimento). Ambiente limpo testado no mesmo host; não prova reprodução em outro SO/arquitetura.

### 6.7. Comandos-chave

```bash
# planejamento e execução integral (candidata)
.venv/bin/python -m src.data_engineering.final_candidate plan
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m src.data_engineering.final_candidate materialize
# somente após decisão: pontuação, imutável por versão
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m src.data_engineering.final_candidate score
# métricas secundárias (após o score; recusa se emenda/script divergirem do marcador)
.venv/bin/python -m methodology.secondary_metrics
# restauração/verificação
.venv/bin/python -m src.research.restore_candidate --source local|remote
.venv/bin/python -m src.research.candidate_snapshot
.venv/bin/python methodology/archive_candidate.py
# desenvolvimento
dvc repro --single-item pipelines/candidate/dvc.yaml:development_batch
python -m pytest tests -q
```

### 6.8. Materialização de 30/11 a 01/12 (execução real)

- Serviço `systemd --user` `tcc-df26-materialize-595b587.service`, protocolo com `feature_workers=1` e `opencv_threads=1`: ~1 vídeo/min por processo (≈34 h estimadas em 1 processo).
- Foram acrescentados **5 workers** em fatias disjuntas (índices ≥ 400, ordem inversa, intercalados) escrevendo no **mesmo diretório de checkpoints**, sem editar `src/` (chave inalterada) e com destino agregado em pasta descartável. Ritmo conjunto ≈ 4,2–4,5 vídeos/min (~1,4–1,7 min/vídeo/processo sob carga). Concluiu às 04:15 de 01/12 (~9 h de CPU).
- **Teste de determinismo antes de paralelizar:** um vídeo reprocessado em paralelo produziu **Gold idêntica byte a byte**; divergiram apenas `processed_at` e `feature_config_fingerprint` (hash do metadado que contém `processed_at`). Nenhum sinal numérico muda.
- Resultado: `coverage.csv` com 2.067 linhas, 400 `computed` + 1.667 `reused` (workers), **0 `failed`**; Gold neutra 11.845 linhas (vídeo×região×track), 2.067 vídeos. Registrar que a execução foi em fatias e que `reused` ≠ falha.
- GPU não acelera o pipeline (descritores OpenCV/NumPy em CPU; o MediaPipe usa XNNPACK/CPU) e mudaria a aritmética: seria mudança de método.

---

## 7. Amostragem, regiões e rastreamento

### 7.1. Amostragem (candidata congelada)

| Parâmetro | Valor |
|---|---|
| Janela | **4 s iniciais** |
| Observações | **20** a 5 Hz nominais, sem repetição de frames |
| Passo | `h = max(round(F_v/F_s), 1)`; erro de arredondamento ≤ ½ frame nativo |
| Vídeo curto / FPS insuficiente | falha explícita (não encurta, não repete) |
| Tempo | `t_i = f_i / FPS nominal` (frame/FPS; CFR) |
| Redimensionamento | maior lado ≤ 640 px (sem ampliar), preservando aspecto |
| Transcodificação | nenhuma |

(O pipeline histórico usava até 25 frames espalhados pela duração; o alvo DVC histórico **não** substitui a candidata.)

### 7.2. Auditoria de timestamps

`ffprobe` (PTS inteiros, `time_base`), origem temporal relativa ao primeiro frame, tolerância `max(2e-6, min(2·time_base, 0.05/FPS))`. Resultados: **28/28** vídeos do pacote humano e **96/96** vídeos de desenvolvimento (77 origens, 24 reais, 72 falsos abertos) compatíveis com frame/FPS na janela inicial; erro numérico ≈ 4,4e-16 s; desvio máximo da grade ideal de 5 Hz = 25 ms. Barreira `temporal_preflight.json` bloqueia o lote em qualquer incompatibilidade. **Limites:** não certifica todo o DF26 nem a ausência de frames duplicados; VFR exigiria PTS e novo protocolo.

Política de falhas: janela compatível admite; vídeo curto/FPS insuficiente registra a causa sem repetir frames; cadência irregular fica fora desta versão; decode inacessível fica pendente (nunca zeros); região ausente mantém as demais regiões sem ROI artificial.

### 7.3. Regiões

Cinco tipos: **rosto completo, olhos (par combinado), boca, corpo associado e fundo global**. IDs (`track_id`) são locais ao vídeo, não biometria. Nos nomes dos sinais, `face`, `border`, `background` são **canais operacionais** (alvo, anel de contexto com padding 0,2, contexto complementar). Em linha de fundo, o canal "face" descreve o fundo.

### 7.4. Evolução das regiões (v1 → v2 → candidata)

| Aspecto | Extração anterior | v2 | Candidata atual |
|---|---|---|---|
| Rosto sem malha | aceito | rejeitado | perfil confirmável só pelo FaceDetector: 6 pontos, confiança ≥ 0,80, concordância em ≥ 2 janelas; **olhos/boca continuam ausentes** (não inventados) |
| Plausibilidade da malha | nenhuma | ≥ 468 pontos; `0,18 ≤ q_eye ≤ 0,8`; `0,15 ≤ q_mouth ≤ 1,6`; IoU malha/detector ≥ 0,15 | idem; malha plausível tem preferência |
| Duplicatas | IoU ≥ 0,35 | + contenção `inter/min(área) ≥ 0,8`, maior malha confirmada vence | idem |
| Associação de IDs | gulosa, sem expiração | Hungarian (`linear_sum_assignment`), custo `C=(1−IoU)+d+0,5(1−h)`; veta `s∉[0,5;2]`, `d>0,75`, `h<0,3`; expira após 1 s | idem |
| Face ausente | bbox central | fundo mantido, rosto ausente | idem |
| Corpo/fundo | bboxes | máscara binária RLE persistida; `M_fundo=1−M_pessoa`; corpo = máscara ∩ bbox | idem |
| Janela | 25 frames | 25 frames | 4 s / 20 observações |

Não é SORT/Deep SORT (sem Kalman, sem embeddings, sem re-ID). **Corpo associado a uma face não é segmentação por instância.** A alegação inicial é restrita a **vídeos de fala com uma pessoa predominante**.

### 7.5. Falhas confirmadas que motivaram a v2 (auditoria de 11/11)

Casos 03, 12, 15, 24, 27, 30: luzes do fundo como rosto por 25 frames; ID que migra de rosto para orelha/camisa/paletó; fragmentação de IDs. Conclusões: persistência de ID não prova validade anatômica; remover tracks curtos não resolve; o seletor de "rosto principal por persistência" foi **contraprovado** e não pode ser promovido. 852 vídeos de desenvolvimento têm > 1 candidato facial e 121 têm empate (triagem de ambiguidade, não taxa de erro). Piloto v2: 30 vídeos migrados (observações de rosto 1.413 → 754; tracks 110 → 56; **redução de caixas não é medida de acurácia**) e 12 com nova inferência (caso 26, perfil, ficava sem face nos 24 frames na v2; recuperado na candidata).

### 7.6. Validação humana das regiões

Pacote cego `data/reviews/regions_v3_20261115/` (28 vídeos, 186 frames; 12 vídeos de calibração; 8 origens de validação, 3 densas com 20 frames para IDs). Limiares operacionais predefinidos (escolhas do projeto, não constantes da literatura): precisão ≥ 0,95; recall ≥ 0,90; recall de perfil ≥ 0,85 com ≥ 12 faces de perfil; Dice de pessoa ≥ 0,90; 0 trocas de ID.

| Resultado | Valor |
|---|---|
| Frames confirmados | 150/186 (34 calibração + 116 validação); validação 13/16 vídeos, 7/8 origens |
| Face (IoU ≥ 0,50) | 115 TP, 3 FP, 0 FN |
| Dice médio de pessoa | 0,9844 (116 frames) |
| Trocas de ID | 0 em 83 transições |
| Recall de perfil | **não estimável** |
| Complemento de perfil (12 origens de entrevista, 36 frames) | 10/36 confirmados (6/12 origens): 10 faces, 0 extras, 0 perdidas, Dice 0,9452; **2 perfis, ambos no mesmo vídeo** (suporte insuficiente) |

Conferência separada de olhos/boca (12 frames): caixas visualmente alinhadas; amostra frontal, não mede precisão/recall. **Não declarar aprovação global das regiões** nem equiparar Dice de silhueta a validação anatômica de olhos, boca ou associação corpo–identidade. **Não reivindicar robustez em perfil.** Um revisor, amostra pequena = piloto.

---

## 8. Sinais forenses (famílias A–E)

Código canônico: `src/shared/features/` (`group_a.py` … `group_e.py`, `common.py`, `extractor.py`). Versão do contrato `0.3.1`. Alterar fórmula exige nova versão, atualização do contrato, teste numérico, regeneração Silver/Gold e proibição de misturar versões.

**Operadores comuns.** Média μ; desvio σ₀ (ddof=0, NumPy); RMS; MAD **sem** fator 1,4826; IQR = Q75−Q25. A agregação legada pandas usa ddof=1 (diferente). Entropia normalizada `H_N = H/log₂B` (bits); uniformidade `Σp_b²`; Jensen-Shannon como raiz da divergência (base 2). Curtose = excesso de Fisher com correção de viés; com < 4 valores ou desvio < 1e-8, devolve 0 (**convenção, não normalidade**).

### 8.1. Catálogo

| Grupo | Família (prefixo) | Cálculo e sufixos principais | Limite de interpretação |
|---|---|---|---|
| A | **LBP** `lbp_rR_pP` (P,R)=(8,1),(16,2),(24,3), uniforme (P+2 categorias) | `entropy_norm`, `uniformity`, `active_bin_ratio` (bins com p>0,01) | Código LBP não é intensidade; vizinhança calculada no frame inteiro (borda pode consultar pixels externos) |
| A | **Sobel** `sobel` (3×3, grayscale) | `magnitude_mean/std/median/p95`, `gradient_energy=μ(m²)`, `magnitude_entropy_norm` (32 bins), `orientation_entropy_norm` (18 bins pond. por m), `orientation_coherence=|Σ m e^{jθ}|/(Σ m+ε)`, `strong_gradient_ratio` (m > média do frame) | Coerência ≠ consistência temporal; borda forte não prova síntese |
| A | **Laplaciano** `lap` (3×3, CV_64F) | `signed_mean/std/variance/energy`, `abs_mean/median/p95`, `entropy_norm` (40 bins em [−5,5]), `kurtosis`, `standardized_tail_ratio` | Blur, resize, sharpening e compressão também afetam; `std` e `variance` redundantes |
| B | **SIFT** `sift` (≤ 500 keypoints, máscara ao detector) | `kp_count/density/coverage` (grade 4×4), `response/size_mean/std`, `orientation_entropy/coherence`, `descriptor_entropy_norm`, `descriptor_self_similarity` (≤ 80 descritores) | Dependente de conteúdo, escala e pose; não é matching entre frames |
| B | **Patches** `patch` (`s=clip(round(0,08·min(w,h)),8,32)`, stride `max(4,⌊s/2⌋)`, ≥ 75% na máscara, ≤ 128) | `sim_mean/std/median/p95` (1−distância cosseno) | Repetição exploratória; não prova cópia; contagens são QC |
| C | **Resíduo** `residual` (`R=I−Bilateral(d=9,σc=σs=75)`) | `signed_mean/std/rms/mad/abs_p95`, `entropy_norm` (32 bins, clip Q99,5), `kurtosis`, `horizontal/vertical_lag1_corr`, `channel_corr_mean` | **Não é PRNU nem ruído de sensor**; textura, bordas e compressão compõem R |
| D | **FFT espacial** `fft` (128×128, INTER_AREA, janela de Hann, `P=|F|²`, raio normalizado, exclui ρ<0,02) | `mean/std_log_amplitude`, `low/mid/high_power_ratio` ([0,02;0,20), [0,20;0,55), [0,55;1]), `radial_centroid`, `spectral_entropy_norm`, `spectral_flatness`, `angular_anisotropy` ([0,10;0,95]), `spectral_slope` (24 anéis) | **Usa recortes retangulares por bbox, não a máscara semântica**; média sem ponderação por área; razões não são energia radiométrica; flatness de recorte constante pode ser ≈ 1 |
| E | **Fotometria** `photo` (BGR→Lab/HSV uint8; campo suavizado σ=max(3,0,04·min(w,h))) | `l_mean/std/iqr`, `l_contrast_p90_norm`, `l_entropy_norm`, `a/b_mean/std`, `saturation_*`, `value_mean`, `illumination_*` e gradiente (`energy/std/coherence/direction`), `dark/bright_pixel_ratio`, `black/white_clip_ratio`, assimetrias `lr/tb`, `quadrant_luma_imbalance` | Canais Lab codificados, não luminância física linear; não recupera fonte de luz |
| E | **Candidatos de sombra** `shadow` (sRGB linearizado; `Y=0,2126R+0,7152G+0,0722B`; Retinex log; razão q normalizada pela mediana da bbox expandida; candidato `q<0,65 ∧ Y>0,01`) | `candidate_ratio`, `illumination_ratio_mean/std/p10`, `candidate_depth_mean`, `candidate_to_lit_luminance_ratio`, `candidate_chromaticity_shift`, `boundary_density`, `boundary_gradient_mean` | Retornos 0/1 são convenções; material escuro e exposição confundem; **sombra geométrica 3D não implementada** |

Removidos por serem redundantes/espúrios: `coherence` (ambíguo), `variance` do resíduo, `mean_intensity` da FFT, `shadow_ratio`/`highlight_ratio` por percentil, comparação SIFT face-vs-fundo.

### 8.2. Contrastes e itens adiados

`signed_diff`, `abs_diff`, `norm_diff = (a−b)/(|a|+|b|+1e-6)`; ângulos por distância circular. Existem na Silver (855 colunas de contexto: `face_bg_`, `face_border_`, `border_bg_`…), **mas não pertencem aos 609 atributos da Gold compacta**; o artigo não pode atribuir ganhos a contrastes que o modelo não recebeu.

Adiados: reflexos oculares, separação física reflectância/iluminação, sombra 3D, fluxo óptico, rPPG, estabilidade SIFT entre frames, wavelets/SRM como alternativa ao bilateral.

### 8.3. Inventário

`docs/inventario_sinais_atual.csv` (+ `.proveniencia.json`): **609 atributos** = **285 espaciais** (mediana entre frames dos valores finitos) + **324 temporais** (162 bases × 2 ordens). Inventário não prova validade discriminativa. As 162 bases são herdadas da seleção por tokens `CANONICAL_TEMPORAL_SIGNAL_TOKENS` e do esquema de referência: **seleção operacional, não estatística**. A Gold completa tem 649 colunas (609 + 40 controles); a v2 piloto 651; a candidata, 637 (609 + 28 controles).

---

## 9. Agregação espacial, temporal e regional

### 9.1. Espacial

Mediana dos valores finitos por vídeo/região/track (candidata), nome preservado `_median`. Uma única observação sustenta uma mediana (não prova estabilidade).

### 9.2. Temporal (candidata B3)

$$d^{(1)}_i=\frac{x_{i+1}-x_i}{t_{i+1}-t_i},\ \ \tau_i=\frac{t_i+t_{i+1}}{2},\ \ d^{(2)}_i=\frac{d^{(1)}_{i+1}-d^{(1)}_i}{\tau_{i+1}-\tau_i}$$
Resumos: **B3** `med|d^(q)|` (q=1,2) e **B2** `σ₀(d^(q))` (controle). Regras:

- Pares/triplas exigem valores e timestamps finitos, tempos únicos e crescentes, **adjacência no plano de frames** e mesma trilha/origem. **Não se imputa nem interpola antes de derivar.**
- Gap: `dt` comparado a `1,5 × (f_{i+1}−f_i)/F_v`; como t=frame/FPS, é sobretudo consistência, não detector independente de cortes. Cortes de cena/flashes não anotados não são detectados.
- **Suporte mínimo: 6 derivadas válidas por ordem** (≥ 7 frames para d1, ≥ 8 para d2); sem suporte = NaN (nunca zero). Seis é escolha operacional; sensibilidade 8/10 mascarando resumos existentes mudou pouco a AUC.
- Unidades: unidade do descritor/s e /s². **Derivadas descrevem variação do descritor, não aceleração física.**
- Resumos muitos-para-um: não preservam toda a sequência nem memória.
- A temporalidade **legada** (autocorrelação lag 1–2, FFT temporal sobre ordem de amostras, ligando observações separadas por ausências) existe na Silver intermediária mas **não** é selecionada na candidata: não declarar autocorrelação ou FFT temporal em Hz como componente de B3.

### 9.3. Ausências, extremos e qualidade

- NaN ≠ zero; operador indefinido permanece ausente; contadores por descritor em `temporal_support.parquet`; cobertura `n_valid/n_planned_video` e no intervalo observado.
- Extremos: flags locais 1,5 IQR e 3 IQR por vídeo/região/descritor (IQR zero recebe marcador degenerado); **nenhuma remoção automática**; flags não entram no modelo principal. Execução robusta: 77.803.813 medições finitas, 3.352.696 (≈ 4,31%) com flag e 1.207.983 (≈ 1,55%) além de 3 IQR; não são frames defeituosos.
- A EDA antiga calcula quantis globais (descrição, não ajuste); `RobustPreprocessor` calcula limites só no treino.

### 9.4. Do vetor regional ao vetor por vídeo

- **Visão regional (candidata):** uma linha por vídeo × tipo, mediana entre trilhas do mesmo tipo, **sem pooling entre tipos** (rosto/olhos/boca/corpo/fundo permanecem colunas separadas). Dimensão candidata: 5 × 285 = 1.425 (spatial) e 5 × 609 = 3.045 (combined).
- **Pooling da avaliação histórica (B0–B3, EDA):** mediana dentro de cada tipo e depois entre tipos: `z_vk = med_g[med_{r:tipo(r)=g} z_vrk]`. Perde o tipo anatômico.
- Colunas `df26_*`, rótulos, IDs, flags de extremos e disponibilidade explícita **não são preditores** do contraste primário.

### 9.5. Relações inter-regionais (P4, piloto)

Pares sincronizados no mesmo frame/track: olhos–boca (|diferença| da variância do Laplaciano assinado), rosto–corpo e rosto–fundo (diferença de L médio Lab 8 bits); mediana **das diferenças pareadas**; mínimo 6 pares; ausência com motivo. Piloto: redundância com contraste contextual (desvio máximo por frame 0,05 em 6 comparações; 0,2801 em 12–18). Não incluídas na candidata confirmatória.

---

## 10. Pré-processamento e classificador

### 10.1. `RobustPreprocessor` (ajustado só no treino de cada divisão)

Inf → NaN; manter coluna se cobertura ≥ **60%** e ≥ 2 valores finitos distintos; mediana, Q25/Q75 e IQR ajustados antes da imputação; IQR ≤ 1e-12 → escala 1; imputação pela mediana de treino; `z = clip_[−10,10]((z_imp − m_k)/s_k)`. Imputada, a coluna vira 0 após centralização (≠ sinal zero). B3_no_clip remove só o clipping. O B0 histórico usa cobertura 20%, imputação antes dos quantis e clip 10 (B0 vs B1 compara um pacote de mudanças; B1 vs B3 é o contraste direto).

### 10.2. Classificador

**Ridge ponderado por classe** (não logística, RF ou boosting):
$$\hat\beta=\arg\min_\beta\sum_i w_i(y_i-X_i\beta)^2+\lambda\sum_{j\ge1}\beta_j^2,\ \ w_i=\frac{0{,}5}{n_{y_i}},\ \lambda=1$$
Intercepto não penalizado; solve (não inversão); matrizes mais largas que o treino resolvem no espaço das amostras. Escore `s = Xβ̂` pode sair de [0,1]: **não é probabilidade**, sem calibração nem limiar de decisão selecionado (`deployment_threshold: not_selected`). Sem busca de hiperparâmetros. Modelos persistidos em JSON/NPZ com sufixo acrescentado ao identificador completo (corrigida colisão com nomes `LTX_2.3`).

### 10.3. Fusão e especialistas (P5, desenvolvimento)

Cinco especialistas por tipo regional + fusão linear regularizada aos escores OOF (+ máscara de disponibilidade); região ausente não gera escore inventado; abstenção quando não há evidência. Comparadores P6: **A** (pooling), **B** (colunas por região), **C** (especialistas + fusão), **D** (C + 3 relações), **E** (D sem flags relacionais), **Q** (só disponibilidade). Permanecem diagnósticos de desenvolvimento.

### 10.4. Bootstrap

Origens sorteadas com reposição; mesma reamostragem nos dois braços; `Δ_b = AUC_b(B3) − AUC_b(B1)`; IC percentil 2,5–97,5. Histórico: 500 repetições com `default_rng(26)` fixo na função; confirmatório: 1.000, semente 26. **Não retreina**; quantis de Efron (1979) sem garantia de independência de grupos; IC é condicional aos modelos e não cobre variação de treino, seleção, múltiplas comparações ou consulta repetida.

---

## 11. Resultados e evidências por fase

> Todos os resultados abaixo são de **desenvolvimento/exploratórios**, com protocolos diferentes. **Não existe uma única AUC que represente todas as etapas.** Médias de AUC entre linhas são resumos descritivos de experimentos correlacionados.

### 11.1. EDA v1 revisada (protocolo `source_disjoint_v2`) [EXPLORATÓRIO]

Gold regional 2.691 vídeos/22.502 linhas/649 colunas; Gold de treino 1.897/15.538. Nenhum dos 609 sinais constante globalmente; nenhum > 50% de nulos; mediana de nulos dos derivados ≈ 13,84% (FFT temporal ≈ 26,17%); **327 pares** com |ρ de Spearman| ≥ 0,9. Cada fold: 214 origens de treino e 57 de teste; treino 214 reais + 856 falsos; teste 57 reais + 114 falsos da família retida. Ridge fixo, cobertura 20%, 500 reamostragens.

| Família retida | AUC espacial | temporal | combinada | IC 95% (comb.) | Δ combinada − espacial | IC do Δ |
|---|---:|---:|---:|---|---:|---|
| HunyuanVideo 1.5 | 0,693 | 0,672 | 0,757 | [0,694; 0,818] | +0,064 | [+0,011; +0,116] |
| LTX 2.3 | 0,807 | 0,775 | 0,827 | [0,765; 0,887] | +0,020 | [−0,029; +0,075] |
| Wan 2.2 | 0,765 | 0,604 | 0,726 | [0,662; 0,794] | −0,039 | [−0,096; +0,022] |

Contribuição temporal **heterogênea** (positiva em Hunyuan; inclui 0 em LTX e Wan). A **primeira execução** (com versões do mesmo clipe nos dois lados) **foi descartada**: não usar suas AUCs. Painéis forenses (RGB, Sobel, |Laplaciano|, LBP, resíduo, FFT com Hann, diferença entre frames) são ilustrativos, não mapas de atribuição.

### 11.2. Robustez B0–B3 (execução `robust_candidate_v1`, 04/11) [EXPLORATÓRIO]

OOF interna: a família da linha foi **excluída do desenvolvimento** (não é teste externo); 3 folds internos por origem; Ridge λ=1; 500 reamostragens.

| Família excluída | B0 histórico | B1 espacial mediano | B2 desvios | B3 magnitudes | Δ B3−B1 | IC 95% |
|---|---:|---:|---:|---:|---:|---|
| HunyuanVideo 1.5 | 0,863 | 0,846 | 0,871 | 0,897 | +0,051 | [+0,030; +0,074] |
| LTX 2.3 | 0,844 | 0,824 | 0,851 | 0,867 | +0,043 | [+0,018; +0,069] |
| Wan 2.2 | 0,882 | 0,857 | 0,903 | 0,917 | +0,060 | [+0,038; +0,083] |

Controles: B3 sem clipping 0,887/0,854/0,895; **qualidade/disponibilidade isolada 0,543/0,547/0,504**; embaralhamento temporal (21 vídeos, 3 origens) alterou 90,8% dos resumos válidos (confirma sensibilidade à ordem, não é desempenho). Todos os 609 sinais passaram o critério de cobertura/variabilidade do treino. Cobertura temporal: ausência média 28,32%; 3.958 linhas aptas sem nenhum temporal (92,3% com < 8 frames; 584 reais, 3.374 sintéticas); por tipo: boca 26,55%, corpo 33,45%, fundo 8,49%, olhos 26,40%, rosto 34,76%. Três "experimentos" **não** são três replicações independentes.

### 11.3. Auditoria de congelamento (11/11) [EXPLORATÓRIO]

Coorte pareada (mesmos vídeos para rosto, fundo e fusão; ≥ 25 observações nas duas regiões e ≥ 80% dos resumos da máscara-alvo):

| Família excluída | Vídeos | Reais/falsos | AUC espacial rosto | rosto + temporal | Δ e IC |
|---|---:|---|---:|---:|---|
| HunyuanVideo 1.5 | 915 | 145/770 | 0,844 | 0,874 | +0,031 [0,007; 0,053] |
| LTX 2.3 | 918 | 145/773 | 0,838 | 0,882 | +0,045 [0,022; 0,067] |
| Wan 2.2 | 906 | 145/761 | 0,855 | 0,908 | +0,053 [0,032; 0,073] |

O fundo pareado também ganha ≈ 0,043–0,049: **o ganho não pode ser atribuído a inconsistência facial real antes de validar ROIs** (um rosto falso persistente passa pelo critério de cobertura). Retenção assimétrica: reais 145/214 (67,8%), falsos 88,9–90,3% (possível viés de seleção). 54.954 predições internas verificadas (unicidade, sem origem reservada, sem a família excluída); 81 grupos sem origem compartilhada; 45 modelos (robusta) e 162 modelos (ablações) distintos reaplicados com tolerância 1e-11.

### 11.4. Pilotos P2–P6 (desenvolvimento, N muito pequeno) [EXPLORATÓRIO]

- P2: 609 atributos da Gold existem; 855 colunas de contraste contextual da Silver não constam no inventário.
- P3: visão regional com mediana por tipo (sem pooling).
- P4: relações sincronizadas; 54/63 resumos por trilha com suporte; redundância fotométrica com contraste contextual (máx. 0,2801 L codificado).
- P5 (fusão OOF): fluxo testado (6/6 escores, modelos recarregados reproduzem escores); **não mede capacidade discriminativa**.
- P6 (concordância intrapar, **não AUROC**): 2 rodadas (6 pares) A 83,3%, B 83,3%, C 33,3%, D 33,3%, Q 75%; 3 rodadas (9 pares) A 6/9, **B 9/9**, C 6/9 (original) e 5/9 (igualado), D e E 4/9, **Q 3 acertos/3 erros/3 empates**; cobertura igualada descartou 126/53.770 valores (0,23%); com igualação, Q empata os 9 pares. Rodada prospectiva (3 novas origens, 6 vídeos): A, B e Q = 1/1/1, 1/1/1, 1/1/0,5; ΔB−A = 0; decisão pré-especificada **inconclusiva**. Q ordenar pares **sinaliza possível atalho de disponibilidade** e justifica controle próprio. Decisão: manter A como referência e B como candidata.
- Ensaio integrado de desenvolvimento (temporal_development_v1): 6 vídeos, ambos os braços pontuaram 6/6; ΔAUROC macro = +1/3 (uma única inversão no par LTX); só 231 de 1.000 réplicas bootstrap continham as três origens; IC degenerado. **Não usar como evidência.** Reprodução bit a bit em venv novo (33 pacotes): hashes idênticos (SHA-256 do resumo `249195a9…159c418`).

### 11.5. Engenharia verificada

58 → 118 testes nas sucessivas entregas; contratos passaram; restauração local e remota de um par de desenvolvimento (10 linhas regionais; escores spatial/combined reproduzidos com rtol 1e-7, atol 1e-9); exemplo didático (par `Direct_to_Camera_Casual/oi7xrpgTLO4_13_0to270`, região olhos, luminosidade L): mediana espacial real 92,40 vs falso 85,47; mediana |d1| 2,99 vs 6,00; |d2| 22,6 vs 56,8; escores spatial/combined 0,5726/0,4942 (real) e 0,8946/0,6711 (falso). Ilustrativo, não causal.

### 11.6. Cobertura da materialização (01/12) [CONFIRMADO]

**Cobertura de regiões por grupo** (% de vídeos com a região):

| Grupo | Reservado | Rosto/olhos/boca/corpo | Fundo | n |
|---|---|---:|---:|---:|
| Real | não | 100% | 100% | 214 |
| Real | sim | 98,2% | 100% | 57 |
| Falso aberto | não | 100% | 100% | 1.284 |
| Falso aberto | sim | 99,1% | 100% | 342 |
| Comercial | sim | 100% | 100% | 170 |

Por família de falso: Hunyuan 99,6%, Wan 2.2 99,8%, demais 100%. **Quatro vídeos sem rosto, todos da mesma origem reservada `Official_Statement/DdlTvyQl5ws_62_1`** (1 real, Hunyuan i2v e t2v, Wan 2.2 i2v): **foram pontuados** nos dois braços com as demais regiões (fundo e corpo), então não houve abstenção; a ausência do rosto fica registrada como limitação. Nenhum vídeo totalmente vazio (o fundo sempre existe). Trilhas de rosto por vídeo: 85% com 1; restante 2–4. Todos os vídeos têm 20 frames amostrados, exceto trilhas curtas pontuais.

**Suporte de descritores (população de treino por fold):** **2.997/3.045** colunas retidas (≥ 60% finitas) em **todas as 7 famílias**: espacial 1.405/1.425, temporal 1.592/1.620 (mesmo conjunto nos 7 folds). Fração finita por vídeo mediana ≈ 0,98 nos dois braços e nos dois lados do corte. ~14% das **linhas de trilha** têm < 60% de descritores finitos (trilhas curtas, p. ex. rostos secundários); o agregado por vídeo usa a mediana entre trilhas e absorve isso. Vídeos com uma região < 0,6 finito no braço combinado: 5–8 (contra 4 sem nenhum valor). Desequilíbrio entre classes pequeno: fração finita média no treino do fold Wan 2.2 = 0,976 (real) vs 0,980 (falso); olhos 0,979 vs 0,991; boca 0,979 vs 0,988. Sem sinais de atalho forte por disponibilidade nesta etapa, mas **Q deve ser reportado** como controle.

### 11.7. Resultados do benchmark reservado (01/12/2026) [CONFIRMADO, escopo: clipe e família geradora]

Execução única de `final_candidate score` (liberação com a emenda 1) e de `methodology/secondary_metrics.py`. Planejados = pontuados em todos os folds (57 reais + 114 falsos abertos, 57 + 42/43 falsos comerciais), 0 falhas, 0 abstenções.

**Endpoint primário (famílias abertas, ΔAUROC = combined − spatial):**

| Família retida | AUROC spatial | AUROC combined | Δ |
|---|---:|---:|---:|
| HunyuanVideo 1.5 | 0,810 | 0,843 | +0,033 |
| LTX 2.3 | 0,861 | 0,871 | +0,009 |
| Wan 2.2 | 0,857 | 0,839 | −0,018 |
| **Média (primário)** | 0,843 | 0,851 | **+0,008 (IC 95% −0,043 a +0,055)** |

O IC contém zero: o contraste primário é **inconclusivo**. Os derivados temporais não mostraram ganho demonstrável sobre os espaciais em clipes reservados com a família avaliada fora do treino. O ganho de +0,043 a +0,060 da validação interna (11.2) **não se reproduziu** no teste externo. Isso deve ser dito no artigo como resultado, não como falha do método.

**Métricas secundárias (descritivas; limiar T-Youden do treino; macro das famílias):**

| Grupo | Braço | AUROC | AP | EER | pAUC (FPR ≤ 0,1) | TPR | TNR | Bal. acc. | MCC | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Abertas | spatial | 0,843 | 0,915 | 0,231 | 0,694 | 0,626 | 0,871 | 0,749 | 0,471 | 0,740 |
| Abertas | combined | 0,851 | 0,897 | 0,205 | 0,622 | 0,605 | 0,842 | 0,724 | 0,427 | 0,714 |
| Abertas | Q (controle) | 0,581 | 0,712 | 0,421 | 0,509 | 0,693 | 0,439 | 0,566 | 0,132 | 0,701 |
| Comerciais | spatial | 0,696 | 0,667 | 0,337 | 0,608 | 0,417 | 0,860 | 0,638 | 0,295 | 0,491 |
| Comerciais | combined | 0,769 | 0,677 | 0,300 | 0,573 | 0,465 | 0,860 | 0,662 | 0,347 | 0,541 |
| Comerciais | Q (controle) | 0,641 | 0,552 | 0,360 | 0,520 | 0,723 | 0,439 | 0,581 | 0,168 | 0,582 |

**Comerciais por gerador (AUROC spatial → combined):** Grok Imagine 0,584 → 0,685; Kling 3.0 0,511 → 0,751; Veo 3.1 0,857 → 0,871; Wan 2.6 0,832 → 0,771 (o Wan 2.6 é o mais próximo das abertas, Wan 2.2). Descritivo: Δ AUROC combined − spatial nos comerciais = +0,073 (IC 95% +0,001 a +0,144), **analise exploratória**, sem correção de multiplicidade, e fora do endpoint primário.

**Leituras e cuidados:**
- **Deslocamento de limiar.** Com o limiar do treino das abertas, o TNR nos comerciais é 0,860 (os reais são os mesmos 57), mas o TPR cai a 0,417 (spatial) e 0,465 (combined); Grok e Kling ficam perto de 0,23–0,31. A AUROC sozinha esconde isso (EER e TPR@FPR 5% confirmam: macro 0,241 spatial e 0,176 combined nos comerciais).
- **Baixa resolução em FPR baixo.** O TPR@FPR 5% do combined é menor que o do spatial nas abertas (0,243 contra 0,406), com pAUC 0,622 contra 0,694; os ICs são largos (57 reais).
- **Controle Q (só disponibilidade).** AUROC 0,53–0,64 nas abertas e até 0,72 em Veo 3.1: há sinal de disponibilidade/qualidade de extração, pequeno mas não nulo, e deve ser reportado como possível atalho. Os braços spatial e combined superam o Q em todos os folds abertos.
- **Reais comuns.** Os 57 reais são os mesmos em todos os folds, então as métricas por fold não são independentes entre si.
- **Calibração** (Brier, ECE) não foi calculada (escores do Ridge não são probabilidades).
- Artefatos: `data/df26/release_candidate/<release>/results/` (`predictions.csv`, `open_endpoint.json`) e `.../secondary_metrics/` (`metrics.csv`, `arm_deltas.csv`, `confusion.csv`, `thresholds.csv`, `provenance.json`). O diretório `ba4934…` é um link para `595b587…` onde a materialização foi feita.

### 11.8. Sensibilidade ao classificador (Emenda 2, 01/12/2026) [CONFIRMADO como execução; PÓS-HOC como análise]

Detalhes e tabelas em `docs/resultados_emenda2_sensibilidade.md` (figuras F14, F15; tabelas T10 a T12).

| Grupo | Modelo | AUROC spatial | AUROC combined | Δ combined − spatial [IC 95%] |
|---|---|---:|---:|---|
| Abertas | Ridge (primário) | 0,843 | 0,851 | +0,008 [−0,043; +0,055] |
| Abertas | Logística | 0,850 | 0,853 | +0,004 [−0,046; +0,050] |
| Abertas | Random Forest | 0,846 | 0,858 | +0,011 [−0,040; +0,067] |
| Abertas | Boosting | 0,859 | 0,936 | +0,077 [+0,020; +0,130] |
| Comerciais | Ridge | 0,696 | 0,769 | +0,073 [+0,001; +0,144] |
| Comerciais | Logística | 0,657 | 0,763 | +0,107 [+0,035; +0,183] |
| Comerciais | Random Forest | 0,700 | 0,841 | +0,141 [+0,074; +0,214] |
| Comerciais | Boosting | 0,654 | 0,874 | +0,220 [+0,135; +0,297] |

**Leituras:** (1) o resultado inconclusivo do primário se mantém para logística e Random Forest nas abertas; (2) o boosting combinado é a exceção e RF/boosting combinados superam o Ridge nos comerciais; (3) o ganho é muito desigual entre famílias (0,92 a 0,98 em Hunyuan, LTX, Grok, Kling e Veo; queda em Wan 2.2 e Wan 2.6, RF 0,661 e 0,538); (4) o limiar T-Youden do treino não transfere: o boosting combinado tem, nos comerciais, TNR 0,965 e TPR 0,146 apesar de AUROC 0,874; o RF combinado tem o melhor ponto de operação (balanced accuracy 0,705, MCC 0,420).

**Cuidados:** padrão por gerador é hipótese (não se testou se os derivados capturam artefato facial ou propriedades de codificação/taxa de quadros); não chamar nenhum modelo de "melhor"; OOF de seleção e de limiar coincidem (otimista); parada antecipada do boosting não é agrupada por origem; 57 reais reservados repetidos; sem correção de multiplicidade.

---

### 11.9. Controle de codificação e calibração (Emenda 3, 01/12/2026) [CONFIRMADO como execução; PÓS-HOC como análise]

Detalhes e tabelas em `docs/resultados_emenda3_codificacao_calibracao.md` (figuras F16 a F19; tabelas T13 a T16).

- **Verificação:** os escores recalculados reproduzem `predictions.csv` e `model_sensitivity/metrics.csv` (diferença máxima 7e-14).
- **Codificação (A):** todos os vídeos são H.264 1280×720; a **duração e o número de quadros são fixos por gerador** (Hunyuan, LTX, Kling 5,042 s; Wan 2.2 5,062 s a 16 fps; Grok 6,042 s; Wan 2.6 5,000 s a 30 fps) contra 5,000 a 5,015 s dos reais. Bits por pixel (mediana): falsos abertos 0,041 a 0,044; reais 0,136; comerciais 0,110 a 0,214.
- **Controles só com metadados (B):** nas famílias abertas, **AUROC 1,000** (todos os metadados, Ridge, RF e boosting; só tempo, Ridge) e 0,947 só com compressão, **acima dos braços de sinais (0,843 e 0,851)**. Nos comerciais o atalho não generaliza (0,49 a 0,89; Veo e Wan 2.6 saem invertidos, pois o Wan 2.6 tem duração 5,000 s como os reais).
- **Braços dentro de codificação semelhante (C):** nos escores OOF do treino, o AUROC dos braços permanece 0,89 a 1,00 em bpp < 0,07, bpp 0,07 a 0,15 e 24 fps. Evidência **parcial** contra explicação só por bpp ou FPS; duração e nº de quadros continuam confundidos com a classe nesses estratos. Nos reservados comerciais em 24 fps, o espacial cai para 0,51 a 0,63 e o combinado se mantém em 0,61 (Ridge), 0,84 (RF) e 0,88 (boosting).
- **Padrão do boosting:** vai bem nos geradores de 24 fps como os falsos do treino (AUROC 0,95 a 0,98) e colapsa em Wan 2.2 (16 fps) e Wan 2.6 (30 fps): consistente com dependência de codificação, **não provado**.
- **Calibração (D):** Ridge combinado com Platt tem ECE 0,07 a 0,24 e subestima os falsos; boosting combinado tem Brier 0,06 a 0,10 nos folds de 24 fps mas 0,65 (Wan 2.2) e 0,43 (Wan 2.6). Calibrar mantém a AUROC e **não resolve** a transferência entre geradores.
- **Cuidados:** nenhuma leitura é causal; metadados do arquivo inteiro, não da janela; o controle definitivo é recodificar todos os vídeos para parâmetros comuns e reextrair (pendência 6b).

---

## 12. Validade, limites e ameaças

| Tema | Limite / ação |
|---|---|
| **Independência** | Garantida por cenário/clipe; **não** por pessoa/canal/gravação (7 prefixos cruzam o corte). Declarar "generalização por clipe e família" |
| **Exposição comercial** | EDA histórica sobre 794 comerciais; declarar cronologia; evitar "teste intocado" |
| **Perfil** | Recall de perfil não estimado; complemento com 2 perfis em 1 vídeo; **sem alegação de robustez em perfil** |
| **ROIs** | Revisão parcial (150/186); IDs/máscaras não validados globalmente; corpo ≠ instância; FFT usa bbox |
| **Ganho temporal vs. atalho** | Falso rosto persistente, FPS/movimento/compressão/duração podem produzir ganho; fundo também ganha; controles necessários |
| **Disponibilidade (Q)** | Pode ordenar pares; reportar como controle; mascarar/igualar cobertura |
| **Timestamps** | frame/FPS verificado em 124 vídeos na janela inicial, não em todo o DF26 nem VFR |
| **Gap/cortes** | Não detecta cortes ou flashes não anotados |
| **Agregação** | Medianas escalares (ângulos não circulares); pooling histórico apaga tipo regional; 162 bases temporais por herança, não por seleção |
| **Classificador** | Ridge fixo, escores não calibrados, sem limiar; sem comparação com logística/RF/boosting nem com baselines profundos |
| **Estatística** | IC condicional a modelos ajustados; sem retreino, sem multiplicidade; famílias e folds correlacionados; 57 reais reservados compartilhados |
| **Fonte de reais** | Controle real-vs-real e corpora externos recomendados (Cakiroglu et al.); possível identidade de corpus ≠ autenticidade |
| **Domínio** | Fala com uma pessoa, vídeos curtos; "não é detector universal" |
| **Reprodutibilidade** | Mesmo host/OS/arquitetura; backup no mesmo computador (risco aceito); o lock cobre só o núcleo CPU; pesos MediaPipe não vêm do lock; `reused`≠falha |
| **Semente** | Bootstrap histórico usa semente fixa na função independente de `robust.seed` |
| **Interpretabilidade** | Escores regionais/imagens não localizam a manipulação nem provam causa; mapas forenses ilustram operadores |
| **Ética/dual-use** | Comunicação probabilística; evitar "prova física" |

**Atalhos de aquisição a controlar (ainda pendentes):** FPS, duração, resolução, codec/bitrate, movimento, recompressão H.264, resize, blur/sharpening/ruído, cenário/identidade, fallback/qualidade de detecção.

---

## 13. Plano do artigo e como popular cada seção

> **Plano detalhado pós-benchmark:** `docs/plano_atualizacao_artigo_resultados.md` (seção por seção, com a explicação mínima de cada fórmula, sinal, métrica, figura e tabela). Esta seção 13 permanece como resumo.

### 13.1. Restrição do autor

`artigo_estrutura_inicial.tex`, seu PDF e os componentes da figura **permanecem intactos**. Mudanças exigem proposta por seção aprovada pelo autor; compilar o PDF só depois de aprovar o fonte. Nada neste documento autoriza edição.

### 13.2. Título e enquadramento

PT: *Sinais forenses interpretáveis para detecção de vídeos gerados por IA sob mudança de gerador*. EN: *Interpretable Forensic Signals for AI-Generated Video Detection under Generator Shift*. Alternativa: *From Texture to Temporal Consistency: Auditing Interpretable Detectors of AI-Generated Videos*. Tipo: **estudo experimental de método e auditoria**; contribuições: (1) representação tabular explícita por família/região/temporalidade, (2) protocolo agrupado por clipe e gerador com holdout comercial, (3) ablações que localizam o ganho, (4) auditoria de atalhos. Evitar "detector universal" e "prova física".

### 13.3. Seções do manuscrito e fonte dos conteúdos

| Seção | O que pode entrar (status) | Fonte neste documento |
|---|---|---|
| Resumo | Problema, lacuna, representação, protocolo; **resultados só do benchmark final**; conclusão restrita ao domínio | 1, 5 |
| 1 Introdução | Evolução dos geradores, limites de benchmarks, risco de atalhos, pergunta/hipóteses/contribuições | 3 |
| 2 Relacionados | 2.1 detecção de vídeo gerado; 2.2 forense de baixo nível; 2.3 coerência temporal/física; 2.4 generalização/atalhos | 3.1, ref. 15 |
| 3 Método | 3.1 visão geral; 3.2 regiões e rastreamento; 3.3 famílias A–E; 3.4 derivados temporais; 3.5 representação por vídeo; 3.6 classificador e interpretabilidade | 7, 8, 9, 10 |
| 4 Protocolo | Bases/licença; partições por clipe e gerador; holdout comercial; endpoint, IC, sementes; hardware/versões | 4, 5, 6 |
| 5 Resultados | 5.1 qualidade de dados/regiões (**já disponível: 11.6**); 5.2 generalização por família (benchmark); 5.3 ablações; 5.4 valor da temporalidade; 5.5 robustez/atalhos; 5.6 holdout comercial | 11 + `score` |
| 6 Discussão | Sinais compartilhados, resultados que somem sob controle, custo vs. profundos, o que não se afirma | 12 |
| 7 Limitações/ética/reprod. | Domínio, corrida detectores–geradores, erro de rótulo/segmentação, dual-use, licença, disponibilidade de código/splits/hashes | 12, 6 |
| 8 Conclusão | Responder RQs sem extrapolar | 3.2 |
| Apêndices | Catálogo de features/fórmulas; parâmetros/versões; resultados por gerador/cenário/semente; auditoria de regiões; correlações/estabilidade; checklist de reprodutibilidade | 8, 6, 11 |

**Figuras planejadas:** visão geral do método e pontos de auditoria; exemplos das cinco regiões com detecção e fallback (incluir falhas); desenho do split em dois eixos (clipe × gerador); desempenho por gerador/família com ICs; queda sob compressão/resize/FPS/movimento; mapa família × região. **Tabelas:** comparação com relacionados; composição após filtros e exclusões; catálogo de sinais; resultado principal por fold/gerador; ablação família/região/temporalidade; auditoria de atalhos e robustez; comerciais e baselines; custo e dimensionalidade. Gerar figuras e tabelas **a partir das previsões versionadas** (`results/predictions.csv`); selecionar imagens forenses por regra registrada, incluindo falhas.

### 13.4. Divergências a corrigir no .tex (com aprovação)

| Local (PDF) | Observação | Proposta |
|---|---|---|
| 4.1, p.5 | Diz que DF26/Gold/resultados não estavam disponíveis | Atualizar estado e versão de cada execução |
| 4.3, p.7 | 5 fps e até 25 frames sem detalhar | Cadência nominal 5 Hz, janela de 4 s/20 observações, timestamps frame/FPS |
| 2.3 e figura | Regiões e contrastes juntos | Distinguir máscaras reais, bboxes legadas e exceção da FFT por recortes |
| 2.4 e figura | Autocorrelação/espectro temporal | Candidata seleciona só d1/d2 (mediana do módulo); legado separado |
| 4.4, p.7 | Vetor por vídeo sem pooling | Mediana por tipo regional; colunas por tipo (1.425/3.045) |
| 4.5, p.7–8 | Folds antigos só com falsos no teste | Distinguir LOGOS histórico, exploratório e protocolo atual com reais reservados |
| 2.6/4.6 e figura | Logística/RF/boosting e probabilidade | Ridge ponderado é a referência executada; outros e calibração planejados |
| 4.7, p.8 | Lista de métricas futuras | Separar o implementado do planejado |
| 4.5 (comercial) | EDA histórica incluiu 794 comerciais | Declarar exposição |
| Resultados p.9–10 | Estrutura sem conclusões | Manter até decidir quais entram e com que status |
| `visao_geral_metodo.tex` | Calibração, espectro temporal, probabilidade | Revisar junto com o texto |

### 13.5. Afirmações permitidas e proibidas

**Permitidas** (com versão e status): resultado primário inconclusivo (Δ +0,008, IC −0,043 a +0,055); AUROC macro 0,843 (spatial) nas abertas; métricas secundárias descritivas da Emenda 1; sensibilidade ao classificador **rotulada como pós-hoc** (11.8); uma representação explícita com 609 atributos (285 espaciais + 324 temporais) por tipo regional; protocolo por clipe/família, reais e falsos no teste, comerciais evaluation-only; cobertura de regiões e denominadores (seção 11.6); verificação de timestamps frame/FPS em 124 vídeos; ganhos B3−B1 em validação interna **como exploratório**; Ridge ponderado; endpoint e IC conforme 5.3.

**[PROIBIDO]** até haver evidência: atribuir o AUROC dos braços ao "sinal do gerador" sem citar o controle de codificação (metadados do arquivo separam os falsos abertos com AUROC 1,000); chamar o boosting (ou qualquer modelo) de "melhor" ou tratar a Emenda 2 como confirmatória; explicar o padrão por gerador como artefato facial sem controle de codificação; generalização por pessoa/gravação/canal; robustez em perfil; "teste comercial intocado"; detector universal; probabilidade de falsidade/acurácia operacional; localização causal da manipulação; aceleração física; PRNU/ruído de sensor; sombra geométrica; validação anatômica de olhos/boca; superioridade sobre detectores profundos; equivalência por IC que contém zero; atribuir ganho a contrastes não fornecidos; usar as AUCs da primeira EDA (vazamento de origem).

### 13.6. Critérios para decidir pela submissão

Teste com ambas as classes sem sobreposição indevida; cobertura regional documentada; reprodução em execução limpa; ganho sobre baseline de metadados persistindo em geradores não vistos; conclusões sobrevivendo a controles de movimento, compressão, resolução, FPS e cenário; holdout comercial aberto só após congelar; ICs e resultados por gerador acompanhando médias; conclusão informativa mesmo se a hipótese principal for refutada (artigo de auditoria/resultado negativo é válido).

---

## 14. Pendências e próximos passos

1. ~~Decidir a pontuação~~ **Concluído em 01/12/2026**: `score`, `secondary_metrics` (Emenda 1) e `model_sensitivity` (Emenda 2) executados uma vez; resultados em 11.7 e 11.8.
2. (Feito em 11.7) Reportar por braço/classe/família: planejados, falhas (0), abstenções (0), pontuados (todos os 7 folds, 57 reais por fold), suporte comum.
3. Controles pós-pontuação (predefinidos, secundários): Q (disponibilidade, já coberto pela emenda 1), movimento/duração/FPS, recompressão/resize, real-vs-real, baseline de metadados, embaralhamento temporal.
4. Resultados comerciais por gerador (Grok, Kling, Veo, Wan 2.6) como análise separada; Wan 2.6 pode compartilhar arquitetura com Wan 2.2 (não é OOD puro).
5. Completar/estender a revisão humana (perfil, olhos/boca, dupla anotação de subconjunto) ou restringir a conclusão ao escopo registrado.
6. **Slides primeiro**, depois o artigo: plano em `docs/plano_atualizacao_artigo_resultados.md` (11 = slides); decisões pendentes do autor: duração, formato (PPTX ou página) e identidade visual. Edição do `.tex` só após aprovação. Revisar referências em fontes primárias.
6b. **Parcialmente feito (Emenda 3, 11.9):** controle de metadados de codificação executado. Resultado: duração, nº de quadros e FPS separam perfeitamente os falsos abertos dos reais; os braços mantêm separação dentro de faixas de bpp e FPS (evidência parcial). **Pendente (controle definitivo):** recodificar todos os vídeos para duração, FPS e taxa de bits comuns, reextrair (~9 h) e refazer a avaliação; sem isso, o padrão por gerador do boosting segue hipótese.
6c. **Pipeline de treino e modelo servível (ainda não existe):** estágio DVC de treino a partir do Gold, modelo final salvo e servidor de inferência para um vídeo (viável; ver conversa de 01/12/2026). O protocolo registra `deployment_threshold: not_selected`; um teste ao vivo seria demonstração, não validação, e sofre do mesmo atalho de codificação.
7. Backup fora do host (risco aceito até lá); restauração em outra máquina; fixar ambiente containerizado.
8. Extensões futuras (fora do escopo): lags em segundos, janelas, MiniROCKET/catch22/tsfresh, GRU/CNN temporal, encoders congelados, detectores externos congelados, calibração/limiar, baselines logística/RF/boosting (feitos como sensibilidade pós-hoc, 11.8), Lomb-Scargle, FFT por máscara, SRM/wavelets, rPPG, reflexos oculares.

---

## 15. Glossário e referências

**Glossário.** *LOGOS*: leave-one-generator-out (omitir uma família geradora do treino). *Origem*: `cenário/clip_id`. *Família*: agrupamento de geradores (HunyuanVideo 1.5, LTX 2.3, Wan 2.2, Grok Imagine, Kling 3.0, Veo 3.1, Wan 2.6). *B0–B3*: representações histórica, espacial mediana, desvios de derivada, magnitudes robustas. *spatial/combined*: braços confirmatórios (285 vs 285+324 por tipo regional). *OOF*: out-of-fold. *Reserva*: 57 origens (≈ 20%) do teste. *Abstenção*: vídeo planejado sem escore, mantido no denominador. *Gold neutra*: Gold sem treino (`is_trainable=False`), produzida pela materialização. *Q*: controle só de disponibilidade.

**Referências do projeto** (registro do README; conferir em fontes primárias antes de citar): Bansal et al. (2024) VideoPhy; Tong et al. (2022) VideoMAE; Bertasius et al. (2021) TimeSformer; Chen et al. (2024) DeMamba; Bai et al. (2024) AIGVDet; Zheng et al. (2025) D3; Zhang et al. (2025) NSG-VD; Corvi et al. (2025) *Seeing What Matters* (WaveRep); Cui et al. (2026) *Rethinking the Readout* (V-PVP); Ben Hayun et al. (2026) STALL; Chen, Karaoglu, Gevers (2025) Grab-3D; Qiu, Zhao, Qu (2026) *Beyond Semantics*; Nirob et al. (2026) *Handcrafted Feature Fusion*; Qing et al. (2026) *Moiré Video Authentication*; Cakiroglu et al. (2026) VidAudit; Michels, Jorissen, Michiels (2026) *Dataset Biases and Shortcut Learning*; Ojala et al. (2002) LBP; Haralick et al. (1973) GLCM; Lowe (2004) SIFT; Tomasi e Manduchi (1998) bilateral; Wang et al. (2021) M2TR; Chen e Guestrin (2016) XGBoost; Breiman (2001) Random Forests; Cortes e Vapnik (1995) SVM; Tan et al. (2023) *Learning on Gradients*; Shykula et al. (2026) DF26; Lubba et al. (2019) catch22; Christ et al. (2018) tsfresh; Che et al. (2018) GRU-D; Dempster et al. (2021) MiniROCKET; Ismail Fawaz et al. (2020) InceptionTime; Tolosana et al. (2022); Kawabe et al. (2023); Guarnera et al. (2024); Uddin et al. (2026) Face2Parts; Bewley et al. (2016) SORT e Wojke et al. (2017) Deep SORT (apenas como contraste do rastreamento); Efron (1979) bootstrap. Datasets: DF26 (`huggingface.co/datasets/DF26/DF26`); auxiliares considerados: DigiFakeAV, Deepfake-Eval-2024.

---

## 16. Mapa de rastreabilidade dos documentos originais

| Documento original | Onde está aqui |
|---|---|
| `README.md` | 1, 4.5, 6 |
| `backlog.md` | 7, 8.2, 12, 14 (histórico anterior ao DF26) |
| `contrato_sinais_v0_2.md` | 8 |
| `registro_metodologico_atual.md` | 5.4, 8, 9, 10, 12 |
| `df26_benchmark.md` | 4.1, 4.2, 5.2, 6 |
| `df26_eda.md`, `relatorio_eda_df26.md` | 11.1 |
| `plano_robustez_eda_temporalidade.md`, `plano_execucao_robustez.md`, `relatorio_robustez_df26.md` | 9, 10, 11.2 |
| `relatorio_auditoria_congelamento_df26.md` | 7.5, 11.3 |
| `evolucao_metodo_regioes_v2.md` | 7.4, 7.5 |
| `congelamento_metodo.md`, `final_release.json` | 6.6, 7 |
| `execucao_etapa1_regioes_timestamps.md`, `protocolo_temporal_e_revisao_parcial.md`, `guia_revisao_regioes.md` | 7.2, 7.6, 5.3 |
| `plano_regioes_classificacao_paper.md`, `piloto_*`, `protocolo_p6_novas_origens.md`, `resultado_p6_novas_origens.md` | 9.4, 9.5, 10.3, 11.4 |
| `contrato_execucao_df26.md`, `engenharia_metodo_e2e.md` | 5.2, 6, 11.5 |
| `estrutura_artigo.md`, `plano_atualizacao_artigo.md` | 3, 13 |
| `apresentacao_parcial/README.md` e `roteiro.md` | 3.1, 12, 15 (slides: 56; mapas forenses de um frame; sem desempenho fictício) |
| `emenda_metricas_limiar.md` (novo, 01/12/2026) | 1, 5.4, 5.5, 6.6, 6.7, 14 |
| `emenda_modelos_sensibilidade.md` (aprovada, 01/12/2026) | sensibilidade pós-hoc ao classificador (logística, RF, boosting) |
| `emenda_controle_codificacao_calibracao.md` e `resultados_emenda3_codificacao_calibracao.md` (01/12/2026) | controle de codificação (metadados do arquivo) e calibração, pós-hoc |
| `resultados_emenda2_sensibilidade.md` (01/12/2026) | resultados da sensibilidade ao classificador (T10–T12, F14–F15) |
| `figuras_resultados/` (README, manifest; gerado por `methodology/make_figures.py`) | figuras F2–F15, V1 e tabelas T1–T12 para slides e artigo |
| `plano_atualizacao_artigo_resultados.md` (novo, 01/12/2026) | 13 (plano por seção pós-benchmark, escopo real, explicações mínimas, figuras, tabelas e plano de slides) |
| `consolidado_projeto.md` (este arquivo) | Fonte de síntese; **não** substitui os originais citados pelo marcador |
| Execução de 30/11–01/12 (conversa de trabalho) e nota em `congelamento_metodo.md` | 6.8, 11.6 |
