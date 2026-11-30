# Da captura ao resultado: candidata regional DF26

Este guia descreve a candidata, não o pipeline histórico de 25 frames.
O [contrato do executor integral](contrato_execucao_df26.md) complementa o
ensaio de dois vídeos e documenta como processamento, treino e inferência
ficam separados antes da liberação final.
Referências de execução: [protocolo temporal](protocolo_temporal_e_revisao_parcial.md),
[estado do congelamento](congelamento_metodo.md) e [plano do artigo](plano_regioes_classificacao_paper.md).

## Caminho de um vídeo

| Passo | Entrada → saída | Implementação e decisão |
|---|---|---|
| Ingestão | HF DF26 → MP4 locais + manifesto Bronze | O manifesto identifica vídeo, cenário/clipe, classe, gerador e elegibilidade. DVC identifica versões de arquivos; MinIO é o armazenamento de objetos. A Bronze do DF26 já foi sincronizada: não é necessário novo download para repetir o lote local. |
| Amostragem | MP4 → plano de frames e tempos | FFprobe verifica tempos nativos e compatibilidade com o uso do FPS nominal; OpenCV decodifica. Nos primeiros 4 s, a grade nominal de 5 Hz pede 20 amostras únicas. Não há transcodificação para um FPS universal. Preserva-se o aspecto, com limite de 640 pixels no maior lado. Incompatibilidade temporal bloqueia a extração do vídeo. |
| Regiões | Frame → caixas, malhas, máscaras e IDs | MediaPipe FaceDetector e FaceLandmarker delimitam rosto e sub-regiões; sem malha, o fallback facial não inventa olhos ou boca. O segmentador estima pessoa/fundo; a associação do corpo à face é geométrica, não segmentação de instâncias independente. |
| Silver | Região observada em um frame → medidas, procedência e tempo | OpenCV, NumPy e rotinas de processamento de imagem calculam textura (LBP), gradientes (Sobel), resposta laplaciana, descritores locais (SIFT), semelhança de patches, resíduo bilateral, energia/distribuição em frequência e fotometria. O resíduo não isola ruído de sensor; fotometria não reconstrói iluminação física. A FFT espacial sobre recorte retangular não equivale a analisar somente pixels de uma máscara semântica. |
| Gold | Série por vídeo/região/trilha → resumo tabular | pandas/NumPy operam no vídeo, Parquet/PyArrow persiste os artefatos; DuckDB consolida arquivos de vídeos diferentes sem concatenar todo o DF26 em um DataFrame. A Gold de trilhas não é a matriz de entrada do classificador. |
| Matriz regional B | Linhas de trilhas → uma linha por vídeo | Mediana das trilhas de um mesmo tipo, sem misturar tipos. Exemplo: luminosidade dos olhos e da boca são duas colunas distintas. Cinco tipos × 285 candidatos espaciais = 1.425 colunas; com os 324 derivados por tipo, 3.045. São dimensões candidatas, não o número necessariamente retido por treino. |
| Treino e avaliação | Matriz regional → escore por vídeo → comparação dos braços | Ridge com pesos balanceados por classe, intercepto sem penalização e escore não calibrado. IDs e gerador organizam divisões e nunca são preditores. O avaliador recebe inventário e previsões separadamente: uma linha planejada não pode sumir silenciosamente. |

Spark e GPU não são requisitos dessa execução. O ganho operacional aqui é
processar um vídeo por vez, manter intermediários em disco e reutilizar trabalho
verificado. O ambiente CPU está especificado em `requirements-method.lock`;
FFprobe, DVC e o serviço MinIO são dependências de sistema/operação distintas.

## Exemplo 1: o que chega ao classificador

Par de desenvolvimento `Direct_to_Camera_Casual/oi7xrpgTLO4_13_0to270`:
um real e uma versão Wan 2.2. A região é `olhos`, trilha `face_1`.
Para a luminosidade média por frame no canal L **codificado** de Lab:

| Medida da trilha | Real | Falso |
|---|---:|---:|
| Mediana espacial ao longo dos frames | 92,4036 | 85,4710 |
| Mediana de `abs(d1)`, unidades codificadas/s | 2,9876 | 5,9953 |
| Mediana de `abs(d2)`, unidades codificadas/s² | 22,6167 | 56,7629 |

O nome interno `photo_face_l_mean` designa o alvo do recorte; a linha regional
é que diz “olhos”. Para observações adjacentes válidas,
`d1[i]=(x[i+1]-x[i])/(t[i+1]-t[i])`. A segunda derivada divide a diferença
entre duas velocidades consecutivas pelo intervalo entre seus tempos médios.
Não se atravessa ausência, salto de amostra, troca de trilha ou de procedência
regional. São necessários pelo menos seis valores válidos **por ordem de
derivada**. Exemplo didático: 80 → 82 em 0,2 s vale +10 unidades/s; isso é
uma contribuição ao resumo, não um atributo de lag preservado na matriz.
Medianas de magnitude preservam intensidade de variação, não direção nem
ordem integral. Os indicadores locais a 1,5/3 IQR sinalizam extremos sem
apagar os frames. No treino filtram-se colunas com menos de 60% de cobertura
ou constantes; mediana, escala IQR e clipping a ±10 usam apenas o treino.

Neste par os escores espacial/ + temporal foram 0,5726/0,4942 no real e
0,8946/0,6711 no falso. O falso foi ordenado acima nos dois braços. Não se
interpreta 0,6711 como probabilidade, nem a luminosidade isolada como causa.

## Exemplo 2: retomada do lote de desenvolvimento

Na raiz, com a Bronze, os pesos locais e o ambiente do projeto disponíveis:

```bash
source .venv/bin/activate
dvc repro --single-item pipelines/candidate/dvc.yaml:development_batch
```

O alvo usa `methodology/batch_development_v1.txt` (somente dois vídeos de
desenvolvimento) e não reproduz os estágios ancestrais. Para ensaiar uma
parada controlada, rodar antes `python -m src.data_engineering.candidate_batch
--stop-after 1`: saída 75 significa interrupção solicitada, não sucesso do lote.
O trabalho fica em `data/df26/candidate_batch_v1/checkpoints/`, fora da saída
que o DVC pode substituir. Cada vídeo terminado publica o diretório por rename;
o vídeo interrompido antes disso pode ter de recomeçar. Mudanças no manifesto,
lista, código Python de src, lock, pesos ou inventário alteram a chave do lote;
mudança nos bytes do vídeo altera sua chave individual. Checkpoint adulterado
é erro, não reutilização silenciosa. O ledger registra o motivo por vídeo.
A consolidação só acontece após todos os vídeos do lote terem sucesso.

O diretório `export/` contém Gold de trilhas consolidada, cobertura e hash;
Silver e auditorias permanecem nos checkpoints locais. Um pull da exportação
isolada não restaura esses checkpoints. O alvo de dois vídeos não autoriza
treinar em comerciais nem abrir a reserva; também não é ainda um agendador
integral do benchmark. Não substituir o alvo histórico nem fazer push de
saídas adicionais por acidente.

Verificação com os dois MP4 reais do lote (um rotulado Real, um Fake): após
o retorno 75, o segundo processo registrou `reused` para o real e `computed`
para o falso. A exportação teve 10 linhas e 637 colunas; alinhando as chaves
vídeo/tipo/trilha e comparando as 609 colunas candidatas com o piloto anterior,
as ausências coincidiram e a diferença máxima finita foi zero. A terceira
chamada DVC não executou o estágio (`didn't change, skipping`). A cobertura
operacional registra execução/reuso e caminho local do checkpoint; não é
uma matriz de preditores nem um artefato portátil de restauração da Silver.

## Exemplo 3: do piloto ao artigo

Em desenvolvimento, nove pares históricos alimentaram o banco de treino.
Para cada novo par, excluiu-se sua família geradora e mantiveram-se seis
origens de treino com ambos os rótulos. Os dois braços tiveram as mesmas
divisões. Ambos ordenaram corretamente Wan e Hunyuan; somente o combinado
ordenou corretamente LTX. Com um par por família, +1/3 na diferença média
de AUROC é uma única inversão; não estima superioridade populacional.

No benchmark definitivo, a unidade de escore é o vídeo e a unidade de
reamostragem é a origem cenário/clipe. O preflight do manifesto identifica
57 origens reais reservadas; elas são compartilhadas entre divisões e não
devem ser contadas como novas origens a cada família. O primário é a média
não ponderada de AUROC(combinado) − AUROC(espacial) nas três famílias abertas,
com pares de previsões sobre suporte comum, 1.000 réplicas pareadas por
origem e contagem de réplicas inválidas. Comerciais: avaliação separada,
sem ajuste. Publicar cobertura e abstenções junto da AUROC. Distinguir isso
de (a) qualidade das máscaras e caixas e (b) concordância pareada dos pilotos.

Para fechar: revisar e versionar o lote; definir/versionar o executor integral
com reserva e comerciais apenas para inferência, retomada e ledger de falhas;
congelar código, pesos, ambiente e protocolo; materializar a nova Silver/Gold
em caminhos separados; fazer EDA no desenvolvimento e a suíte predefinida na
reserva. Só depois produzir tabelas e imagens forenses rastreáveis, incluir
falhas e limitações e submeter um plano de atualização do artigo ao autor.
