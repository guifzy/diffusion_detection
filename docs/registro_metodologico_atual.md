# Registro metodologico e matematico do estado atual

> **Status em 01/12/2026: documento histórico.** O método foi congelado (`595b587`), pontuado em 01/12/2026 e complementado pelas Emendas 1 e 2. O texto abaixo preserva o que era verdade na data em que foi escrito; afirmações como "não congelado" ou "ainda não executado" valem só para essa data. **Fonte de verdade atual:** [consolidado_projeto.md](consolidado_projeto.md).

Data: 11 de novembro de 2026. **Inventario descritivo; metodo nao congelado.**
Nao altera nem substitui o manuscrito, suas hipoteses ou o plano confirmatorio.
Para futura redacao, seguir o [plano condicionado](plano_atualizacao_artigo.md)
e obter aprovacao do autor antes de modificar qualquer componente do artigo.

## 1. Escopo, versoes e fonte de verdade

O registro distingue:

- **Legado operacional:** extracao por frame e agregacoes de media/desvio,
  com modulo temporal que tambem calcula autocorrelacao e FFT de amostras.
- **Candidata robusta v1:** 285 medianas espaciais e 324 atributos temporais,
  calculados sobre 162 descritores selecionados. Gold regional com 649 colunas:
  609 atributos e 40 controles. Dados de treinamento continuam regionais;
  o vetor por video e formado posteriormente na avaliacao.
- **Candidata ROI v2:** nova politica de regioes/rastreamento, com piloto
  robusto de tres videos, 27 linhas e 651 colunas. Duas colunas adicionais sao
  controles de versao/fingerprint regional, nao novos atributos preditivos.
  A Gold completa anterior nao foi convertida para essa politica.

Codigo prevalece para descrever a execucao; uma divergencia documental deve
ser registrada e discutida, nao resolvida por uma formula idealizada que nao
foi usada. Os 609 atributos observados estao no
[inventario de colunas](inventario_sinais_atual.csv). Sua existencia nao
comprova validade discriminativa ou causal.

## 2. Unidades, notacao e amostragem

Sejam video \(v\), frame amostrado \(i\), regiao rastreada \(r\), descritor \(k\),
imagem \(I_{vi}\), mascara \(M_{vir}\) e sinal \(x_{virk}\).
O instante e \(t_i=f_i/F_v\), com indice original \(f_i\) e FPS nominal \(F_v\).
Nao sao timestamps PTS recuperados individualmente de um fluxo VFR; a validade
dessa aproximacao deve ser verificada para fontes de FPS variavel.

Em sample_frame_indices, o passo inicial e
\[
h=\max(\operatorname{round}(F_v/F_s),1),\qquad
\mathcal P_0=\{0,h,2h,\ldots<N_v\}.
\]
Se houver mais de 25 pontos, selecionam-se 25 posicoes uniformemente
distribuidas nesse vetor por linspace seguido de conversao inteira.
Assim, \(F_s=5\) Hz e nominal: o teto de 25 pode reduzir a frequencia efetiva.
Preservar timestamps, duracao, FPS original e indices permite auditar isso.
Nao houve transcodificacao para 5 FPS.

O frame e reduzido, quando necessario, ate 640 pixels no maior lado,
preservando aspecto; imagens menores nao sao ampliadas por essa regra.
As regioes usam o mesmo fator de escala. Sao pixels padronizados, nao
comprimentos fisicos da cena. Fonte: src/shared/video.py.

**Por que:** limitar custo e variacao grosseira de escala sem deformar a
imagem. **Limite:** contagem igual nao garante mesma duracao, movimento,
cadencia efetiva, nitidez ou banda temporal entre classes.

## 3. Regioes e significado dos nomes

As linhas podem representar rosto completo, olhos combinados, boca, corpo
associado e fundo global. IDs sao tracks locais ao video, nao identificacao
biometrica de uma pessoa entre videos.

Nos nomes dos sinais, face, border e background sao **canais operacionais**:
alvo da linha, anel de contexto e contexto complementar. Por exemplo, o canal
face de uma linha fundo descreve seu alvo de fundo, nao uma face humana.
O anel deriva da bbox expandida com padding 0,2 em create_region_context.

Na v2 nativa, corpo/fundo podem consumir mascaras RLE efetivas. No legado
migrado, o fundo e complemento das regioes ocupadas e o corpo pode ser
aproximacao por bbox. Isso altera pixels observados e exige separar versoes.
Validacao regional, custo Hungarian, limiares e limites estao em
[evolucao v2](evolucao_metodo_regioes_v2.md).

**Excecao importante:** compute_fft_metrics nao usa as mascaras pixel a pixel.
Ele chama extract_fft_region_crops a partir da bbox. Usa alvo retangular,
ate quatro faixas de borda com padding 0,25 e ate quatro recortes de contexto
com padding 0,90. Recortes com lado menor que oito pixels sao descartados.
Logo, nao afirmar que todos os dominios obedecem a mesma mascara semantica.
Modificar esse comportamento seria uma nova decisao e exigiria reextracao;
nenhuma modificacao desse tipo foi feita nesta auditoria.

## 4. Operadores estatisticos comuns

Para valores validos \(a_1,\ldots,a_n\), usam-se:
\[
\mu(a)=n^{-1}\sum a_i,\quad
\sigma_0(a)=\sqrt{n^{-1}\sum(a_i-\mu)^2},\quad
\operatorname{RMS}(a)=\sqrt{n^{-1}\sum a_i^2},
\]
\[
\operatorname{MAD}(a)=\operatorname{med}|a-\operatorname{med}(a)|,\quad
\operatorname{IQR}(a)=Q_{.75}(a)-Q_{.25}(a).
\]
MAD nao recebe fator de consistencia normal 1,4826. Quantis seguem a
interpolacao padrao das versoes registradas de NumPy/pandas.

Os descritores por pixel, patch e derivados usam principalmente NumPy,
com ddof=0. A agregacao estatica legada por pandas usa desvio amostral,
ddof=1. Nao sao numericamente a mesma estatistica; com um valor, o segundo
e NaN. A [documentacao pandas](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.std.html)
explicita essa convencao.

Para histograma \(p_b\), normalizado nos bins validos:
\[
H(p)=-\sum_{p_b>0}p_b\log_2p_b,\qquad H_N=H/\log_2 B.
\]
Histograma vazio produz indefinicao quando nao ha distribuicao observada.
Uniformity e \(\sum p_b^2\), nao variancia dos codigos.
Jensen-Shannon usa a raiz da divergencia, com base 2:
\[
d_{JS}(p,q)=\sqrt{\tfrac12D_{KL}(p\|m)+\tfrac12D_{KL}(q\|m)},\quad m=(p+q)/2.
\]
Fonte: common.entropy_from_hist e group_a._safe_js_distance.

Correlacoes sao de Pearson nos pares validos, salvo a matriz Spearman da EDA.
Curtose de Laplaciano/residuo: excesso de Fisher com correcao de vies,
scipy.stats.kurtosis(fisher=True, bias=False). Com menos de quatro valores
ou desvio abaixo de \(10^{-8}\), o codigo devolve zero por convencao.
**Esse zero nao demonstra normalidade.**

## 5. Catalogo das familias e formulas por sufixo

As tabelas especificam sufixos aplicaveis aos tres canais, salvo assimetrias
indicadas. Fonte canonica: src/shared/features/group_a.py a group_e.py.
Unidades derivadas sao do dominio codificado/processado, nao unidades
radiometricas ou geometricas calibradas.

### 5.1. LBP: lbp_rR_pP_CANAL

Codigo binario local de comparacoes entre vizinhos e centro; o algoritmo
uniform do scikit-image agrega padroes em \(P+2\) categorias. Escalas
\((P,R)=(8,1),(16,2),(24,3)\).

| Sufixo | Calculo e significado | Justificativa e limite |
| --- | --- | --- |
| entropy_norm | \(H_N(p)\) | Diversidade de microtexturas; nao mede autenticidade diretamente |
| uniformity | \(\sum p_b^2\) | Concentracao de padroes |
| active_bin_ratio | \(B^{-1}\sum_b 1[p_b>0,01]\) | Ocupacao; 0,01 e corte operacional |

O histograma usa apenas pixels da mascara, mas a vizinhanca LBP foi calculada
no frame completo: perto da fronteira pode consultar pixels externos.
O codigo numerico LBP nao e intensidade fisica.

### 5.2. Sobel: sobel_CANAL

\(G_x,G_y\) sao Sobel 3x3 sobre grayscale OpenCV; \(m=\sqrt{G_x^2+G_y^2}\),
\(\theta=\operatorname{atan2}(G_y,G_x)\). Nao ha normalizacao por distancia
fisica entre pixels nem divisao adicional do kernel Sobel.

| Sufixo | Calculo |
| --- | --- |
| magnitude_mean/std/median/p95 | \(\mu(m),\sigma_0(m),Q_{.5}(m),Q_{.95}(m)\) |
| gradient_energy | \(\mu(m^2)\), energia media de gradiente |
| magnitude_entropy_norm | Histograma de 32 bins entre zero e maximo global do frame (pelo menos 1) |
| orientation_entropy_norm | 18 bins em \([-\pi,\pi]\), ponderados por magnitude |
| orientation_coherence | \(\left|\sum m_i e^{j\theta_i}/(\sum m_i+10^{-12})\right|\) |
| strong_gradient_ratio | Fracao de pixels regionais com \(m_i>\mu_{\rm frame}(m)\) |

**Por que:** descrever intensidade/distribuicao de transicoes. Coerencia
e concentracao direcional, nao consistencia temporal. O limiar strong usa
o frame completo; valor alto nao prova borda sintetica.

### 5.3. Laplaciano: lap_CANAL

\(L\) e Laplacian 3x3, CV_64F, grayscale OpenCV.

| Sufixo | Calculo |
| --- | --- |
| signed_mean/std/variance/energy | \(\mu(L),\sigma_0(L),\sigma_0^2(L),\mu(L^2)\) |
| abs_mean/median/p95 | Media, mediana e Q95 de \(|L|\) |
| entropy_norm | 40 bins de \((L-\mu)/\sigma_0\) em [-5,5]; fora do intervalo nao entra no histograma |
| kurtosis | Excesso corrigido, com convencao degenerada da secao 4 |
| standardized_tail_ratio | Fracao com \(|(L-\mu)/\sigma_0|>1\) |

**Por que:** nitidez e altas frequencias locais. Blur, resize, sharpening e
compressao tambem afetam esses valores. Std e variance sao redundantes por
construcao e continuam candidatos a ablacao, nao sinais independentes.

### 5.4. SIFT: sift_CANAL

OpenCV SIFT com no maximo 500 keypoints. Cada mascara e fornecida ao detector;
o suporte do descritor pode atravessar sua fronteira.

| Sufixo | Calculo |
| --- | --- |
| kp_count/density | \(N_{kp}\) e \(N_{kp}/|M|\) |
| kp_coverage | Celulas ocupadas na grade 4x4 da bbox da mascara, divididas por 16 |
| response_mean/std | Media e sigma0 das respostas; zero sem keypoints |
| size_mean/std | Media e sigma0 das escalas em pixels; zero sem keypoints |
| orientation_entropy_norm | 18 bins dos angulos validos; sem ponderacao por resposta |
| orientation_coherence | Modulo da media de \(e^{j\theta}\) |
| descriptor_entropy_norm | Entropia de 32 bins dos valores achatados dos descritores; range automatico |
| descriptor_self_similarity | Media de \(1-\operatorname{dist}_{cos}\) entre pares da propria regiao |

A autossimilaridade limita deterministicamente a 80 descritores, distribuidos
por indices. Nao e matching entre frames ou evidencia de identidade.
**Por que:** estrutura local e repeticao, sensiveis a conteudo, escala e pose.

### 5.5. Patches: patch_CANAL

Tamanho \(s=\operatorname{clip}(\operatorname{round}(0,08\min(w,h)),8,32)\);
stride \(\max(4,\lfloor s/2\rfloor)\). Candidato exige pelo menos 75% de
pixels da mascara. No maximo 128 candidatos selecionados por indices
espalhados deterministicamente. Cada patch e centralizado e dividido por
seu desvio mais \(10^{-6}\).

sim_mean, sim_std, sim_median e sim_p95 sao os respectivos resumos de
\(1-\operatorname{dist}_{cos}\) sobre todos os pares finitos. Menos de dois
patches: NaN. Contagens/cobertura sao QC, nao entram na candidata principal.
**Por que:** repeticao local exploratoria, nao comprovacao de copia.

### 5.6. Residuo: residual_CANAL

\(R=I-\operatorname{Bilateral}(I;d=9,\sigma_c=75,\sigma_s=75)\).
Calcula-se residuo grayscale e colorido; nenhuma extracao de PRNU e feita.

| Sufixo | Calculo |
| --- | --- |
| signed_mean/std/rms/mad/abs_p95 | Operadores da secao 4 sobre R ou \(|R|\) |
| entropy_norm | 32 bins de \(|R|\), clipado ao Q99,5 regional ou 1, o maior |
| kurtosis | Excesso de Fisher corrigido, com convencao degenerada |
| horizontal_lag1_corr/vertical_lag1_corr | Pearson entre pixels adjacentes com ambos na mascara; minimo tres pares e variacao |
| channel_corr_mean | Media das correlacoes validas B/G, B/R e G/R; pares constantes sao ignorados |

**Por que:** baseline de alta passagem. Textura, bordas, processamento e
compressao tambem compoem R; nao chamar de ruido de sensor isolado.

### 5.7. FFT espacial: fft_CANAL

Cada recorte e convertido para grayscale e 128x128 por INTER_AREA:
\[
\widetilde I=(I-\bar I)w_H,\quad
F=\operatorname{fftshift}(\operatorname{fft2}(\widetilde I)),\quad P=|F|^2.
\]
Raio \(\rho\) e dividido pela maior distancia ao centro do quadrado, nao
expresso em Hz ou ciclos por comprimento fisico. Usa-se \(\rho\ge0,02\)
para excluir a vizinhanca DC, e \(S=\sum P+10^{-12}\) nesse dominio.

| Sufixo | Calculo |
| --- | --- |
| mean_log_amplitude/std_log_amplitude | Media e sigma0 de \(\log(1+|F|)\) fora do DC imediato |
| low/mid/high_power_ratio | \(\sum_{\mathcal B}P/S\), bandas [0,02;0,20), [0,20;0,55), [0,55;1] |
| radial_centroid | \(\sum\rho P/S\) |
| spectral_entropy_norm | Entropia de \(P/S\), dividida por log2 do numero de bins nao DC |
| spectral_flatness | Media geometrica de \(P+10^{-12}\) dividida pela media aritmetica de P mais \(10^{-12}\) |
| angular_anisotropy | \(\left|\sum P e^{2j\theta}/(\sum P+10^{-12})\right|\) em raios [0,10;0,95] |
| spectral_slope | Coeficiente linear log-potencia media vs log-raio, 24 aneis em [0,05;1]; minimo tres aneis com potencia positiva |

Havendo varios recortes, cada descritor regional e a media dos valores
finitos por recorte, **sem ponderacao por area/potencia**.
**Por que:** forma espectral e particao relativa de potencia.
O pipeline calcula P, mas a Gold nao exporta uma energia absoluta total de
FFT. Razoes de banda nao sao joules nem energia radiometrica calibrada.
Num recorte constante, a formula com epsilon pode retornar flatness proxima
de 1 mesmo com potencia nula; isso nao e evidencia de ruido branco.
Nao aplicar Parseval diretamente ao frame original ignorando centralizacao,
janela, recorte e resize. Campos constantes/degenerados precisam de auditoria.

### 5.8. Fotometria: photo_CANAL e assimetrias

OpenCV uint8 BGR -> Lab/HSV; L/a/b sao canais codificados, nao CIELAB
float calibrado e tampouco luminancia fisica linear. O campo suavizado e
\(\widehat L=G_\sigma*L\), \(\sigma=\max(3,0,04\min(w,h))\) pixels.

| Sufixo | Calculo |
| --- | --- |
| l_mean/std/iqr | Media, sigma0 e IQR do canal L codificado |
| l_contrast_p90_norm | \((Q95-Q05)/(|\mu_L|+10^{-6})\) |
| l_entropy_norm | 32 bins em [0,255], normalizada |
| a_mean/std, b_mean/std | Resumos dos canais Lab codificados |
| saturation_mean/std, value_mean | Resumos HSV uint8 |
| illumination_mean/std | Resumos de \(\widehat L\) |
| illumination_gradient_energy/std | Media do quadrado da magnitude Sobel de \(\widehat L\), e sigma0 da magnitude |
| illumination_gradient_coherence/direction | Modulo e angulo do vetor medio ponderado por magnitude; direcao NaN se nao ha gradiente |
| dark/bright_pixel_ratio | Fracoes L <= 0,15*255 e L >= 0,85*255 |
| black/white_clip_ratio | Fracoes L <= 5 e L >= 250 |

Assimetria lr/tb: diferenca absoluta normalizada entre medias das metades,
por eixos da bbox da mascara-alvo, sem alinhamento anatomico por pose.
Quadrant_luma_imbalance: sigma0 das medias dos quadrantes validos dividido
pela media de seus modulos mais \(10^{-6}\). Aplica-se ao alvo da linha,
mesmo quando o nome historico contem face.
**Por que:** descrever luz/cor e desequilibrio regional; nao recuperar fonte
de luz, normal da superficie ou reflectancia.

### 5.9. Candidatos de sombra: shadow_CANAL

sRGB e linearizado por partes (limiar 0,04045, divisores 12,92/1,055,
expoente 2,4); \(Y=0,2126R+0,7152G+0,0722B\).
\[
\widehat L=\exp(G_\sigma *\log(Y+10^{-4})),\quad
\sigma=\max(3,0,08\min(w,h)).
\]
Normaliza-se \(\widehat L\) pela mediana da bbox expandida, com fallback
para a mediana global se indefinida. Seja q essa razao. Candidato:
\(C=(q<0,65)\land(Y>0,01)\). Fronteira: gradiente morfologico 3x3 de C.

| Sufixo | Calculo |
| --- | --- |
| candidate_ratio | Pixels candidatos / pixels validos da mascara |
| illumination_ratio_mean/std/p10 | Resumos de q |
| candidate_depth_mean | Media de \(1-\operatorname{clip}(q,0,1)\) nos candidatos; zero sem candidatos |
| candidate_to_lit_luminance_ratio | Media Y candidata / (media Y nao candidata + \(10^{-6}\)); convencao 1 sem os dois grupos |
| candidate_chromaticity_shift | Distancia L2 entre medias de RGB linear normalizado pela soma; zero sem os dois grupos |
| boundary_density | Pixels de fronteira na mascara / pixels validos |
| boundary_gradient_mean | Media da magnitude Sobel de q na fronteira; zero sem fronteira |

**Por que:** proxy estatistico de baixa iluminacao. Os retornos 0/1 acima
sao convencoes implementadas, nao medicoes de ausencia fisica de sombra.
Materiais escuros e exposicao sao confundidores. A sombra geometrica 3D
continua nao implementada.

### 5.10. Contrastes e selecao efetiva

region_contrasts emite diferenca assinada \(a-b\), absoluta \(|a-b|\) e
normalizada \((a-b)/(|a|+|b|+10^{-6})\), somente quando ambos sao finitos.
Distancias angulares usam arccos(cos(a-b)), nao diferenca linear.

**Distincao essencial:** esses contrastes existem na Silver bruta, mas seus
prefixos face_bg, face_border e border_bg nao pertencem aos prefixos iniciais
selecionados pela Gold compacta atual. Portanto, os 609 atributos nao incluem
automaticamente todos os contrastes implementados. O artigo nao pode
atribuir ganhos da candidata a contrastes que nao foram fornecidos ao modelo.
Os canais alvo/borda/contexto permanecem, cada um com seus descritores.

## 6. Agregacao espacial e temporal

### 6.1. Espacial por linha regional

Legado: media, desvio amostral e mediana por video/regiao na Silver; a
projecao Gold usa os campos terminados em mean. Candidata: mediana dos
valores finitos por video/regiao, preservando o nome median.
Uma unica observacao pode sustentar mediana espacial; isso nao prova
estabilidade ou cobertura temporal.

### 6.2. Derivadas por tempo: candidata

Em robust_temporal.temporal_summaries:
\[
d^{(1)}_i=\frac{x_{i+1}-x_i}{t_{i+1}-t_i},\quad
\tau_i=(t_i+t_{i+1})/2,\quad
d^{(2)}_i=\frac{d^{(1)}_{i+1}-d^{(1)}_i}{\tau_{i+1}-\tau_i}.
\]
Para intervalo uniforme h, \(d^{(2)}=(x_{i+2}-2x_{i+1}+x_i)/h^2\).
O fator \(h^2\) nao pode ser omitido quando a grandeza esta em segundos.

Pares exigem valores/timestamps finitos, tempos unicos e crescentes,
adjacencia no plano de frames e igualdade de track/origem quando conhecidos.
Triplas exigem dois pares validos. Nao se imputa/interpola antes de derivar.

O teste de gap compara dt com \(1,5(f_{i+1}-f_i)/F_v\).
Quando timestamps sao exatamente frame/FPS, ele funciona principalmente
como consistencia; nao detecta cortes ou cria um limite fisico independente.
A adjacencia no plano e que impede pular posicoes ausentes.

Para cada uma das 162 bases temporais da projecao:
\[
T^{(q)}_{\rm B3}=\operatorname{med}|d^{(q)}|,\quad
T^{(q)}_{\rm B2}=\sigma_0(d^{(q)}),\qquad q=1,2.
\]
Cada resumo exige seis valores validos da propria ordem. Sob dados completos,
d1 precisa de pelo menos sete frames e d2 de oito. Sem suporte: NaN, nao
zero. O contador por descritor esta em temporal_support.parquet.
Unidades: unidade do descritor/s e unidade do descritor/s^2.
Numa metrica originalmente adimensional, a derivada deixa de ser adimensional.

**Por que:** fornecer magnitude/variabilidade temporal a um modelo sem
memoria. A mediana absoluta captura mudanca sustentada mesmo quando seu
desvio e pequeno. **Limite:** sao resumos muitos-para-um; nao preservam toda
a sequencia, nao aprendem memoria e nao demonstram aceleracao fisica.

A escolha dos 162 descritores e operacional: foi herdada da selecao por
tokens CANONICAL_TEMPORAL_SIGNAL_TOKENS e do esquema de referencia. Nao foi
uma selecao estatistica validada da melhor combinacao de sinais. O inventario
identifica precisamente quais 285 recebem cada uma das duas derivadas.

### 6.3. Temporalidade legada nao e a candidata

O modulo temporal.py filtra pontos finitos antes de diferenciar e pode ligar
observacoes separadas por ausencias. Seu suporte minimo e aplicado a serie,
nao a seis derivadas de cada ordem. Calcula autocorrelacoes e FFT apos
compactar a sequencia valida, sem corrigir intervalos irregulares.
Seu campo temporal_energy e soma de potencia rFFT centrada, sem DC e sem
normalizacao de Parseval completa; o eixo e ordem das amostras.

Esses campos podem existir na Silver intermediaria. **A candidata robusta
nao os seleciona na Gold de 609 atributos.** Nao declarar autocorrelacao ou
FFT temporal em Hz como componente da representacao B3.

## 7. Ausencias, extremos e QC

Tres contextos distintos:

1. EDA historica calcula quantis globais das linhas regionais observadas,
   possivelmente incluindo dados nao treinaveis; e descricao, nao ajuste
   de limites para inferencia.
2. spatial_audit calcula flags locais dentro de video/regiao/descritor.
3. RobustPreprocessor calcula limites somente no treino de cada fold.

Em todos: IQR = Q75-Q25; flag outlier fora de [Q25-1,5IQR; Q75+1,5IQR],
extreme fora de [Q25-3IQR; Q75+3IQR]. Um valor pode ter varias flags por
frame; quantidade de medicoes sinalizadas nao e quantidade de frames ruins.
IQR zero recebe marcador degenerado na auditoria local. Nao ha remocao
automatica nem diagnostico causal de flash, sombra ou transicao.

Cobertura regional por video: n_valid / n_planned_video.
Cobertura no intervalo observado: n_valid / n_planned_span.
Nulos: n_missing / n_observed_rows, conforme o contexto do relatorio.
Zeros sao valores validos, nao ausencias. Uma regiao inexistente pode nem
gerar linha; taxa de NaN das linhas presentes nao mede todo o recall regional.

Constants na EDA: no maximo um valor distinto observado, incluindo coluna
inteiramente ausente. Spearman usa valores pareados por video, minimo 20;
reporta pares com \(|\rho|\ge0,9\). Nao remove automaticamente redundancias
nem corrige testes multiplos. A figura de 40 atributos usa os primeiros
na ordem da lista, nao os 40 mais discriminativos.

## 8. Da Gold regional ao vetor por video

Em robust_comparison.video_table:
\[
z_{vk}=\operatorname{med}_{g\in tipos(v)}
 \left[\operatorname{med}_{r:\,tipo(r)=g}z_{vrk}\right].
\]
O pooling da avaliacao evita que dezenas de tracks de um tipo dominem
linearmente outros tipos. Nao e mediana de todos os pixels nem preserva
identidade individual. O nome do atributo conserva o canal interno, mas
esse vetor perde a separacao explicita dos tipos anatomicos.

A Gold persistida tem uma linha por video/regiao. Na avaliacao ha uma
predicao por video/configuracao. A unidade de reamostragem e a origem.
Nao tratar linhas regionais, frames ou 54.954 escores repetidos entre
experimentos como observacoes independentes de 54.954 videos.

freeze_audit acrescenta visoes alvo-only, fundo, fusao e tracks dominantes.
Pareamento exige 25 observacoes nas duas regioes e pelo menos 80% dos
atributos temporais alvo disponiveis. Usa os mesmos videos por comparacao,
mas a retencao varia entre classes. Contagem igual nao iguala os suportes
de todos os descritores nem valida a anatomia da ROI.
Suporte oito/dez apenas mascara resumos existentes: nao recalcula derivadas.

## 9. Pre-processamento de treino

Em RobustPreprocessor.fit, Inf -> NaN; manter coluna se cobertura >= 60%
e pelo menos dois valores finitos distintos no treino. Mediana, Q25/Q75
e IQR sao ajustados antes da imputacao, sobre os valores observados.
IQR <= \(10^{-12}\) e substituido por escala 1.
\[
\widetilde z_{ik}=
\operatorname{clip}_{[-10,10]}
\frac{z^{imp}_{ik}-m_k^{train}}{s_k^{train}}.
\]
Nulo e imputado por mediana de treino; apos centralizacao ele vira zero,
sem significar que o sinal original foi zero. Flags nao entram no modelo
principal. B3_no_clip retira apenas o clipping e conserva o restante.

O B0 historico difere: cobertura >=20%, imputacao antes dos quantis da
escala e clipping 10. Portanto, B0 versus B1 nao isola apenas media versus
mediana; compara um pacote de mudancas. B1 versus B3 e o contraste mais
direto de inclusao temporal sob o mesmo pre-processamento candidato.

## 10. Classificador efetivamente utilizado

O baseline executado e **Ridge ponderado por classe**, nao regressao
logistica, Random Forest ou boosting. Com intercepto na matriz X:
\[
\widehat\beta=\arg\min_\beta
\sum_i w_i(y_i-X_i\beta)^2+\lambda\sum_{j\ge1}\beta_j^2,\qquad
w_i=\frac{0,5}{n_{y_i}},\quad \lambda=1.
\]
\[
\widehat\beta=(X^\top W X+D)^{-1}X^\top Wy,\quad D=\operatorname{diag}(0,1,\ldots,1).
\]
O codigo usa solve, nao inversao explicita. As classes Real/Fake recebem
massa total 0,5 cada no treino; a regularizacao nao e penalizada no intercepto.
Como os pesos somam um, lambda=1 tem significado nessa escala do objetivo,
nao necessariamente o mesmo alpha de outra biblioteca com perda nao normalizada.

**Por que:** referencia linear fixa para comparar representacoes, sem busca
extensa de hiperparametros. **Limite:** o escore \(s=X\widehat\beta\) pode
sair de [0,1], nao e probabilidade calibrada e nao ha limiar final escolhido.
Os JSON/NPZ persistidos permitem reaplicar B1-B3 e controles. B0 permanece
funcao historica, sem o mesmo pacote de modelos persistidos.

## 11. AUC: formula, sentido e tres usos diferentes

### 11.1. AUROC de escores

Classe positiva: Fake. Escores maiores devem apontar mais para Fake.
\[
\widehat{\operatorname{AUC}}=
\frac{\sum_{i:y_i=1}\sum_{j:y_j=0}w_iw_j
 \{1[s_i>s_j]+\tfrac12 1[s_i=s_j]\}}
 {(\sum_{i:y_i=1}w_i)(\sum_{j:y_j=0}w_j)}.
\]
_weighted_auc agrupa empates de escore e acumula massa negativa abaixo de
cada grupo. Com pesos unitarios, e a fracao de pares fake/real corretamente
ordenados, com meio credito por empate. Com uma classe ausente, e indefinida.

Exemplos: ordenacao perfeita =1; inversa =0; escore constante =0,5.
0,8 significa aproximadamente 80% dos pares ordenados no sentido correto,
nao 80% de acertos num limiar, nem 80% de probabilidade de um video ser falso.
AUC nao exige probabilidades: admite escores de decisao, conforme a
[documentacao oficial](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html).

Na AUC pontual usam-se pesos unitarios por video, diferentes dos pesos de
balanceamento do ajuste. No bootstrap usam-se multiplicidades de origens.
Nao interpretar a AUC agrupada como media igualmente ponderada por gerador
ou por origem; cada video/par contribui conforme sua presenca e seus pesos.

### 11.2. Separacao univariada exploratoria

_rank_auc usa a estatistica U de Mann-Whitney, convertida em U/(n_fake*n_real),
e depois devolve max(AUC,1-AUC). O
[SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html)
documenta a estatistica U; o pipeline usa seu valor, nao seu p-valor.
Essa dobra escolhe a orientacao favoravel na propria amostra e nunca fica
abaixo de 0,5. E **AUC absoluta exploratoria**, com vies de selecao/orientacao,
nao uma AUC de generalizacao e nao uma descoberta significativa.
best_auc e mediana entre sinais sao resumos dessa triagem, nao AUC de modelo.

Na ablacao univariada LOGOS historica, o sinal e orientado pela diferenca
das medianas de treino, e aplicado sem inverter pelo resultado de teste.
Ela e outra metrica, nao equivalente a max(AUC,1-AUC).

### 11.3. OOF interna atual e LOGOS historico

robust_comparison e freeze_audit: primeiro excluem uma familia aberta e as
origens reservadas; fazem tres folds internos nas outras familias e reais.
outer_family identifica a familia **excluida**, nao os falsos testados nessa
linha. Portanto, a tabela atual nao demonstra generalizacao nessa familia.

O escore OOF de cada video vem do fold que nao o treinou.
oof_auc e a AUC de todos esses escores concatenados.
mean_inner_auc e a media simples das tres AUCs dos folds. Podem diferir por
composicao, ponderacao e escala entre folds. Nenhuma delas e automaticamente
macro-AUC de tres geradores nem AUC de teste externo.

A EDA historica possui logos_ablation com reais reservados e falsos da familia
retida; seus artefatos antigos nao devem ser confundidos com a validacao
interna nova. A exposicao previa de resultados externos precisa ser declarada.

## 12. Splits e sementes exatas

Origem operacional: source_key = df26_scenario + "/" + df26_clip_id.
Nao equivale a pessoa, canal ou video completo comprovadamente independente.
Derivados de uma origem devem permanecer juntos.

_holdout calcula SHA256("df26-source-v1:" + source_key), interpreta os
primeiros oito bytes como inteiro big-endian e reserva se dividido por
\(2^{64}\) for menor que 0,2. A fracao e nominal, nao estratificacao exata:
observam-se 214 origens de desenvolvimento e 57 reservadas na composicao atual.

Fold interno: primeiros oito bytes SHA256("robust-inner:26:" + source_key),
modulo 3. O 26 vem de robust.seed nesse caso; tres vem de inner_folds.
Pre-processamento e ajuste repetem-se dentro de cada treino interno.
Os comerciais sao bloqueados na candidata treinavel e nos ajustes.

**Exposicao historica verificada:** generator_counts.csv da EDA antiga
inclui 794 videos comerciais (Grok 199, Kling 198, Veo 200 e Wan 2.6 197).
O codigo de analyze calcula descricoes de qualidade sobre valid antes de
restringir usable a treinaveis. Isso nao prova ajuste de modelo comercial,
mas impede afirmar ausencia de qualquer inspecao previa. A nova validacao
interna continua sem comerciais. No artigo, distinguir uso para ajuste,
EDA descritiva previa e avaliacao preditiva final, com cronologia transparente.

## 13. Bootstrap e ganho temporal

source_bootstrap sorteia G origens com reposicao, onde G e o numero de
origens presentes na avaliacao. Cada video recebe a multiplicidade da sua
origem. A mesma reamostragem e usada para os dois escores:
\[
\Delta_b=\operatorname{AUC}_b(B3)-\operatorname{AUC}_b(B1),\qquad
IC_{95\%}=[Q_{.025}(\Delta_b),Q_{.975}(\Delta_b)].
\]
Sao 500 repeticoes, com default_rng(26) **fixo na funcao**, mesmo que o
parametro robust.seed seja alterado para os folds. Nao afirmar que uma unica
seed configuravel governa todas as rotinas.

Quantis sao percentis de bootstrap; nao sao IC DeLong, BCa ou teste t.
O codigo nao retreina o modelo em cada sorteio e usa nanquantile caso
algum sorteio nao tenha as duas classes; nao persiste a contagem desses casos.

**Por que:** preservar dependencia entre versoes do mesmo clipe e parear o
contraste. A ideia geral de bootstrap tem fundamento em
[Efron (1979)](https://doi.org/10.1214/aos/1176344552); esse artigo nao valida
automaticamente a independencia dos grupos ou as escolhas especificas aqui.
**Limites:** IC condicionado aos modelos ajustados; nao inclui toda a
variabilidade de treino/selecoes, identidade nao anotada, muitas comparacoes
ou consulta repetida aos resultados. IC de delta acima de zero e evidencia
exploratoria condicional, nao demonstracao causal de artefato generativo.

Um delta 0,031 e 3,1 pontos de AUC na escala 0-100; nao e melhora relativa
de 3,1% nem aumento de 3,1 pontos de accuracy.

## 14. Resultados e seus artefatos

| Resultado | Origem efetiva | O que pode ser afirmado |
| --- | --- | --- |
| comparison.csv robust_v1 | eda.robust_comparison.evaluate | AUC OOF interna por representacao, nao benchmark comercial |
| coverage_comparison.csv | eda.freeze_audit.compare | Comparacao regional/temporal interna condicional a cobertura |
| region_signal_separation.csv | eda.df26_eda.analyze | Triagem univariada dobrada; sem teste confirmatorio |
| logos_family_model_ablation.csv | logos_ablation historica | Exploracao anterior de gerador/origem retidos; exposicao nao intocada |
| robust_validation.json v2 | robust_validation.validate | Contratos operacionais do smoke, nao acuracia |
| region_comparison.csv v2 | refine_regions.migrate | Contagens antes/depois; menos caixas nao e precision maior |
| fresh_comparison.csv v2 | region_validation.fresh | Inferencia real em 12 videos; sem ground truth independente |
| native_frame_smoke.json | region_validation native-smoke | RLE -> sinais A-E em um frame; nao valida temporalidade |

As medias de AUC entre linhas usadas em figuras sao resumos descritivos de
experimentos correlacionados, nao novos testes independentes.

## 15. Metricas planejadas: nao confundir com resultados existentes

O artigo lista macro-AUROC, balanced accuracy, AUPRC, TPR em FPR fixo,
Brier e ECE como trabalho futuro. Nao ha pacote final dessas metricas
validado e persistido para a nova metodologia.

Antes de implementar:

- Definir macro-AUROC (media entre quais geradores, origens e repeticoes).
- Definir classe positiva e limiar escolhido apenas no desenvolvimento;
  BA = (sensibilidade + especificidade)/2 exige esse limiar.
- Definir AUPRC: average precision e area trapezoidal de precision-recall
  nao sao intercambiaveis; relatar prevalencia.
- Fixar FPR operacional, criterio de interpolacao e IC para TPR@FPR.
- Brier = media de \((p-y)^2\) exige probabilidades com interpretacao
  adequada; escores Ridge brutos nao sao p. Nao clipar e chamar de calibracao.
- ECE exige bins/criterio de ponderacao e tem vies dependente da amostra;
  fixar regra e avaliar calibracao em dados separados do ajuste.
- Especificar correcao de testes multiplos, sementes e retreinamentos,
  antes do benchmark confirmatorio.

## 16. Retorno a etapas anteriores: capacidade e lacunas

| Recurso | Permite | Nao garante |
| --- | --- | --- |
| Checkpoint por video | Retomar calculo interrompido com produtos compativeis | Recuperar versao antiga que foi sobrescrita e nao preservada |
| Hash de entrada/politica/codigo | Detectar incompatibilidade do cache declarado | Voltar ao codigo apenas conhecendo o hash |
| DVC + lock | Restaurar saidas registradas se objetos estiverem disponiveis | Arquivar automaticamente todos os pesos, arquivos ignorados ou mudancas Git |
| Git | Recuperar codigo/parametros/locks commitados | Recuperar arquivos novos ou edicoes nunca commitadas |
| Diretorios candidatos | Comparar baseline e piloto sem sobrescrever | Backup remoto ou ambiente numericamente identico |
| Snapshot de ambiente | Identificar versoes observadas | Instalacao bloqueada por lockfile ou reproducao ja testada |

O remote configurado e MinIO via localhost. Isso nao significa que os novos
artefatos ja foram enviados nem que outra maquina tem as mesmas credenciais,
endpoint ou pesos. Esta auditoria nao fez push.

Para voltar com seguranca: preservar a arvore atual, selecionar uma revisao
Git completa em outra copia, obter o ambiente/pesos correspondentes e
restaurar os dados apontados por seus locks. dvc checkout restaura a partir
do cache; dvc pull busca no remote e faz checkout. **Podem substituir saidas
do workspace**, por isso nao executa-los indiscriminadamente sobre a candidata
atual. Referencias: [checkout](https://dvc.org/doc/command-reference/checkout)
e [pull](https://dvc.org/doc/command-reference/pull).

Reexecutar o pipeline com codigo novo produz uma versao nova; nao e restaurar
uma antiga. Mudar regioes/mascaras exige reextrair sinais dependentes; mudar
apenas agregacao robusta pode reutilizar Silver por frame compativel. Mudar
somente classificador ou metrica de avaliacao nao exige reextrair videos.

**Estado verificado:** existem alteracoes/novos arquivos ainda fora de
commits. O retorno a commits anteriores e possivel, condicionado aos dados;
o retorno exato a cada estado intermediario desta candidata ainda nao esta
garantido como snapshot publicado. Nao apagar baselines, caches ou provas de
resultados negativos antes de registrar essas dependencias.

## 17. Decisoes que continuam abertas

Validacao das ROIs/perfis/IDs; controle de movimento e cadencia efetiva;
tratamento de angulos na agregacao (hoje medianas escalares, nao circular);
FFT por bbox versus mascara; selecao dos 162 descritores temporais;
retencao de sinais redundantes; pooling que elimina tipo regional explicito;
modelo final, calibracao, independencias de fonte, plano estatistico e
reproducao em outra maquina. Catalogar a implementacao torna essas escolhas
auditaveis, mas nao elimina a necessidade de valida-las.

## 18. Como verificar e atualizar o registro auxiliar

O exportador eda/export_method_inventory.py le somente o esquema Parquet
e o resumo produtor, sem executar extracao, treino ou avaliacao. A chamada
python -m eda.export_method_inventory regenera o CSV e o JSON de proveniencia
com hashes de entrada, resumo, parametros e codigo do exportador. Seu uso
nao integra nenhuma trilha DVC de processamento nem modifica o artigo.

O CSV descreve a Gold robusta v1 observada: 285 colunas de ordem zero,
162 de primeira ordem e 162 de segunda. Controles sao excluidos. Nao usar
essa exportacao como prova de que o codigo de todos os extratores atuais
foi exatamente o que gerou cada dataset historico; isso exige as revisoes
e dependencias da respectiva execucao.

Nesta auditoria, _weighted_auc foi confrontada em 200 casos aleatorios
com a soma explicita de pares da secao 11, incluindo empates e pesos zero.
Tambem se verificaram AUC 0,5 para escores constantes e IC de delta [0,0]
para dois escores identicos no bootstrap pareado. Essas verificacoes
confirmam convencoes numericas, nao a validade do protocolo ou dos dados.
O artigo e seus componentes nao foram editados.
