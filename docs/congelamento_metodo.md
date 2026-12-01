
# Candidata metodologica e revisao independente

Data: 15 de novembro de 2026. **Candidata tecnica, ainda nao congelada.**
Este registro complementa, sem substituir retroativamente, os relatorios da
robustez v1 e das regioes v2. O artigo `.tex` e seu PDF nao foram alterados.

### Atualizacao: alcance da candidata e restauracao

#### Parecer de revisao anterior a liberacao

**Liberacao de 30/11/2026 (posterior ao parecer abaixo).** O autor aceitou
explicitamente o risco de manter as copias verificadas no mesmo computador.
Com esta excecao ao requisito de backup fora do host, fica aprovada a
candidata 699a3db no escopo cientifico registrado. O commit que adiciona
`methodology/final_release.json` identifica a versao congelada. A autorizacao
operacional desta etapa e materializar as bases; pontuar o teste permanece
uma etapa separada, apos revisar cobertura e falhas. O aceite do risco nao
constitui evidencia de recuperacao fora do host.

**Decisao de escopo para a candidata revisada:** manter a comparacao
espacial versus espacial + temporal por clipe reservado e familia geradora
retida do treino. Nao ha reivindicacao de independencia por pessoa/gravacao,
nem de robustez em perfil. O versionamento desta candidata nao autoriza
pontuacao da reserva. A copia privada fora do host e sua verificacao ainda
devem ser documentadas antes do commit separado de liberacao.

O lock do lote candidato foi atualizado reexecutando somente o par de
desenvolvimento. A suite com o replay de desenvolvimento passou em 118 testes.
A checagem de entrada agora compara os MP4 presentes com os objetos do
diretorio Bronze do lock; resultados finais sao publicados juntos e nao podem
ser sobrescritos por uma segunda chamada normal na mesma versao.

O inventario desta revisao tem 374 entradas. O pacote local privado inclui
tambem o inventario e o utilitario de restauracao (376 arquivos verificados).
Depois da extracao em diretorio limpo, as duas avaliacoes parciais geraram
os mesmos relatorios. SHA-256 do arquivo desta rodada:
`c412be45dab3153908fd4b7be0ce2282716976ec30c579d136a98fbebbecc7da`.
Nenhuma evidencia humana foi publicada no MinIO. Este teste usa o ambiente
instalado e nao constitui recuperacao apos perda do disco.

Uma segunda copia do arquivo foi colocada na pasta privada de backup
indicada pelo autor no volume Windows C:. A releitura no destino retornou
o mesmo SHA-256 acima. Esta evidencia cobre a copia fora da distribuicao
WSL, nao uma copia fora do host fisico. Os exports originais, as imagens
e o arquivo privado nao integram o commit da candidata.

Limite de independencia: a unidade garantida e **cenario/clipe**. No
manifesto de reais, a expressao `^(\d+)_\d+$` identificou 52 clipes em
Official_Statement. Sete prefixos (000, 001, 002, 004, 005, 006, 007)
ocorrem dos dois lados do corte, abrangendo 38 clipes (29 desenvolvimento,
9 reserva). O prefixo e uma heuristica, nao um identificador documentado de
pessoa ou gravacao. A [ficha oficial do DF26](https://huggingface.co/datasets/DF26/DF26)
documenta o pareamento pelo clip_id; nao usar esse pareamento como prova de
independencia entre identidades. Nao foi consultado desempenho reservado.
Para publicar sob o escopo atual, declarar generalizacao por clipe e familia,
nao por identidade. Se independencia por gravacao/pessoa for requisito,
validar a correspondencia e revisar prospectivamente os grupos antes do teste.

O [guia de engenharia e metodologia ponta a ponta](engenharia_metodo_e2e.md)
explica o alvo DVC de desenvolvimento, a retomada, os graos das tabelas e
o percurso de um par real/falso ate os escores. O alvo de lote e separado
da versao historica e nao libera a reserva ou a suite completa.

O [adendo metodologico](protocolo_temporal_e_revisao_parcial.md) registra a
evidencia posterior aos pilotos. Prosseguir com a candidata **sem reivindicar
robustez em perfil**. A revisao principal e parcial: 116 frames de validacao
confirmados, 13 videos, 7 origens. O complemento observou dois perfis em
uma unica origem, abaixo do suporte minimo. Nao declarar aprovacao global
das regioes nem equiparar Dice da silhueta a validacao anatomica de olhos,
boca ou associacao de corpo a identidade.

Para repetir em diretorio temporario o percurso de um par de desenvolvimento:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m src.research.restore_candidate --source local
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m src.research.restore_candidate --source remote
```

Cada modo exige a origem indicada, sem fallback. Le o indice da Bronze do
lock DF26 e somente dois objetos de video, verifica MD5 e SHA-256, reextrai
metadados, sinais Silver e Gold da candidata, reajusta os dois modelos nos
dados de treino locais e confronta projecao regional e escores. Os pesos
MediaPipe e as Golds historicas de desenvolvimento sao dependencias locais;
o procedimento nao atesta recuperacao integral da maquina ou de todo o acervo.

Na rodada local, 10 linhas regionais e os escores dos dois bracos coincidiram
com a referencia (rtol 1e-7, atol 1e-9); evidencia em
`data/reports/method_freeze/candidate_restore_local.json`. No primeiro teste
remoto apos iniciar o container existente, o MinIO respondeu, mas a chave
do indice DVC `d67feba727d059475d9719c876739c6a.dir` e ambos os objetos
do par estavam ausentes. Subir o servico nao popula o bucket. Nenhum upload
faz parte do verificador. Depois da autorizacao, foi executado exclusivamente
`dvc push -r minio pipelines/df26/dvc.yaml:df26_download`. O DVC enviou 5.391
objetos (5.390 conteudos distintos e um indice, correspondentes a 5.393
caminhos de arquivos no diretorio); `dvc status -c -r minio
pipelines/df26/dvc.yaml:df26_download` confirmou sincronizacao. Um HEAD
anonimo sobre o indice retornou HTTP 403. Isto nao e uma auditoria de
seguranca do servidor. O volume Docker no mesmo host nao e um backup externo
contra perda do disco. A sincronizacao cobre os videos e arquivos do diretorio
de download, nao todos os demais alvos do pipeline ou artefatos de pesquisa.

No teste posterior ao envio, os dois videos foram recuperados diretamente
do MinIO e reconstruidos em diretorio vazio. As dez linhas regionais e os
escores espaciais/combinados passaram nas mesmas tolerancias do replay local.
Relatorio: `data/reports/method_freeze/candidate_restore_remote.json`.
O comando `python -m src.research.candidate_snapshot` vinculou por SHA-256
135 arquivos (incluindo o codigo, lock do ambiente, pesos locais, exportacoes
humanas e evidencias), sem criar commit ou fazer backup desses arquivos.
Inventario: `data/reports/method_freeze/candidate_snapshot.json`.

Antes da execucao definitiva: revisar/versionar a candidata, garantir recuperacao
dos pesos e dos artefatos de pesquisa e integrar/testar a etapa de lote definitiva.
O alvo DVC historico de 25 frames nao e substituto da candidata de 20 amostras
nos primeiros quatro segundos. Preservar saidas historicas e usar caminhos
novos; publicar denominadores, falhas e abstencoes antes de interpretar AUROC.

## Implementacao desta etapa

| Elemento             | Estado anterior                        | Candidata atual                                                                                                                   |
| -------------------- | -------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| Perfil sem malha     | Rejeitado na v2                        | FaceDetector pode confirmar apenas a face com seis pontos, confianca >= 0,80 e concordancia entre pelo menos duas janelas         |
| Olhos/boca sem malha | Ausentes                               | Continuam ausentes; nao sao inventados a partir de seis pontos                                                                    |
| Duplicatas           | Prioridade por area                    | Malha facial plausivel tem preferencia sobre detector equivalente; candidatos maiores ainda suprimem pequenas deteccoes aninhadas |
| Janela temporal      | Ate 25 frames espalhados pela duracao  | Opcao explicita de 4 s iniciais, 20 observacoes a 5 Hz nominais, sem repeticao ou truncamento silencioso                          |
| Dados existentes     | Gold/Silver completas anteriores       | Preservadas; novas saidas ficam em diretorios separados                                                                           |
| Validacao de ROI     | Inspecao de desenvolvimento            | Pacote cego com anotacao humana independente e avaliacao por origem                                                               |
| Ambiente             | Dependencias amplas de desenvolvimento | Lock exato de 33 pacotes para o nucleo CPU e teste em ambiente virtual limpo                                                      |
| Protocolo            | Decisoes distribuidas                  | `methodology/protocol.json`, inventario de sinais e hashes de codigo/pesos                                                      |

A recuperacao do perfil foi observada nos 24 frames do caso de desenvolvimento
que falhava na v2. Isso e evidencia de correcao localizada, nao estimativa de
recall independente. Nao existe resultado novo de AUC para esta politica regional.

## Fundamentacao e limites

O [FaceDetector oficial](https://developers.google.com/edge/mediapipe/solutions/vision/face_detector?tab=Python)
produz caixas e seis pontos faciais; nao produz contornos precisos dos olhos ou
da boca. A recuperacao por esses pontos e uma politica deste projeto. Seus
limiares geometricos e de confianca sao escolhas de engenharia que exigem
validacao, nao resultados herdados da documentacao do modelo.

O controle de amostragem responde ao risco de vieses de cadencia e movimento
discutido por [Michels, Jorissen e Michiels, v2 de outubro de 2026](https://arxiv.org/abs/2607.00948v2).
Nao resolve sozinho movimento desigual, compressao ou conteudo. O trabalho
[Where the Real Clips Came From, v2 de novembro de 2026](https://arxiv.org/abs/2606.31004v2)
reforca que origem do corpus pode ser confundida com autenticidade. Portanto,
controles real-versus-real e avaliacao externa continuam necessarios. Padronizar
quatro segundos nao autoriza afirmar que esses confundidores foram eliminados.

Os tempos continuam sendo frame/FPS nominal. **A conformidade com timestamps
nativos e a hipotese CFR ainda precisam de verificacao antes da liberacao final.**
A cadencia de 5 Hz e aproximada quando a taxa nativa nao permite intervalos
inteiros de frames; o erro de arredondamento fica em ate meio frame nativo.
Videos curtos ou com FPS inferior a taxa requerida falham explicitamente na
candidata. Nao houve transcodificacao dos videos nem mudanca automatica do DVC
completo para essa politica. A escala de imagem continua limitada a 640 pixels
no maior lado, preservando aspecto; nao e uma resolucao retangular unica.

## Representacao preservada

O inventario registra 285 atributos espaciais e 324 temporais. Para um descritor
regional `x(t)`, a mediana espacial usa somente valores finitos. A primeira
diferenca e `(x_i-x_(i-1))/(t_i-t_(i-1))`; a segunda usa a diferenca entre primeiras
derivadas dividida pela distancia entre seus tempos medios. A agregacao temporal
usa a mediana dos modulos, com suporte minimo de seis derivadas validas por
ordem. Ausencias, mudancas de fonte/track e lacunas superiores a 1,5 vez o passo
planejado interrompem diferencas, sem interpolacao para fabricar continuidade.
Essas derivadas descrevem variacao dos descritores, nao aceleracao fisica de
objetos. As formulas completas e o inventario permanecem no registro metodologico.

Outliers locais sao sinalizados por 1,5 e 3 IQR, nao removidos automaticamente.
Cobertura minima de 60%, mediana de imputacao, IQR de escala, remocao de constantes
e clipping em +/-10 sao ajustados exclusivamente no treino de cada fold. Escala
degenerada assume 1. O ridge de referencia usa penalidade 1 e intercepto nao
penalizado, com balanceamento de classes; a saida e um escore, nao probabilidade
calibrada. Limiar de producao ainda nao foi selecionado.

Mascaras reais de pessoa/fundo chegam aos descritores que usam mascaras; a FFT
espacial ainda usa recortes retangulares. Corpo associado a uma face nao e
segmentacao por instancia. A alegacao inicial e restrita a videos de fala com
uma pessoa predominante, nao a rastreamento universal de multidoes.

## Pacote para o revisor

Diretorio local: `data/reviews/regions_v3_20261115/`.

- 28 videos e 186 frames, sem revelar Real/Fake ou gerador na interface.
- 12 videos de calibracao previamente inspecionados, com tres frames cada.
- Validacao de oito outras origens, cada uma com um real e um falso aberto.
- Tres dessas origens possuem ambos os videos com todos os 20 frames, permitindo
  verificar IDs em transicoes adjacentes; as demais usam tres frames por video.
- Todas as 30 origens do inventario anterior sao excluidas da nova validacao;
  origens reservadas do teste e geradores comerciais nao entram neste pacote.
- Previsoes ficam em `private/`, sem preencher anotacoes humanas.

Abra o `index.html` e siga o [guia de anotacao](guia_revisao_regioes.md).
A selecao e deterministica por hash e semente 26, independente do desempenho.
O piloto nao garante representatividade de todas as poses; faltando perfis,
o criterio correspondente fica pendente, em vez de assumir aprovacao.

## Reproducao e comandos limitados

```bash
python3.12 -m venv /tmp/tcc-method-clean
/tmp/tcc-method-clean/bin/python -m pip install -r requirements-method.lock
/tmp/tcc-method-clean/bin/python -m pytest -q tests/research \
  tests/data_engineering/test_region_policy.py \
  tests/shared/test_feature_signals.py tests/shared/test_robust_temporal.py

.venv/bin/python -m src.research.review prepare \
  --output data/reviews/regions_v3_20261115
.venv/bin/python -m src.research.readiness
```

O ambiente limpo foi testado na mesma maquina Linux/Python 3.12; isso nao prova
reproducao em outro sistema operacional ou arquitetura. O lock e do nucleo
CPU, nao inclui toda a infraestrutura DVC, MinIO, ingestao HF e orquestracao.
Os pesos devem existir nos caminhos declarados no protocolo; seus hashes sao
registrados no relatorio de prontidao, sem afirmar que o lock baixa os modelos.

O smoke integrado foi executado em dois videos de desenvolvimento, ambos reais,
com 20 observacoes planejadas por video e os cinco tipos de regiao. Produziu
10 linhas regionais e 637 colunas, das quais 609 sao atributos espaciais/temporais
e 28 sao controles do schema desse piloto. Os contratos passaram: nenhuma
duplicata regional, linha inelegivel, infinidade ou metrica temporal finita sem
suporte minimo. A segunda execucao reutilizou os dois videos, sem recalcular os
checkpoints. Isso verifica integracao e retomada, nao separacao Real/Fake.

`python -m src.data_engineering.method prepare --manifest <csv> --output <novo-diretorio> --pilot`
aceita somente um a tres videos de desenvolvimento elegiveis. A candidata
constroi metadata, sinais por frame e Gold robusta sem depender dos valores
temporais legados. A execucao em massa permanece bloqueada nesse comando.
O pipeline DVC anterior continua disponivel como historico operacional, mas
reexecuta codigo atual: a reproducao bit a bit anterior exige seu snapshot/commit
e os artefatos correspondentes. Nao ha promessa de dois metodos simultaneamente
identicos apenas por manter dois arquivos YAML.

## Checklist para liberar o metodo

- [X] Protocolo candidato explicito e separado das bases completas existentes.
- [X] Recuperacao conservadora de perfis, sem fabricar sub-regioes.
- [X] Janela fixa opcional com verificacoes de contagem/cadencia e sem duplicar frames.
- [X] Pacote cego e ferramenta de anotacao com exportacao/importacao e retomada local.
- [X] Avaliador recusa revisoes incompletas e mede precisao, recall, perfil, Dice e IDs.
- [X] Ambiente CPU com versoes exatas e testes em instalacao limpa.
- [ ] Revisao humana e verificacao dos limiares na amostra independente.
- [ ] Validacao dos timestamps nativos antes de assumir CFR na liberacao final.
- [ ] Commit revisado e backup verificavel de codigo, pesos e dados versionados.
- [ ] Aprovacao da suite confirmatoria, controles e endpoints antes da execucao.

O protocolo registra AUROC por video com Fake positivo, bootstrap pareado por
origem (semente 26, 1.000 repeticoes) e intervalos percentis condicionais aos
modelos ajustados. B3 versus B1 e a comparacao primaria; escolhas adicionais e
comparacoes por familia sao exploratorias ate detalhar a suite confirmatoria.
Geradores comerciais nao podem ajustar modelo ou hiperparametros. Como ja houve
EDA comercial historica, esses exemplos nao sao descritos como um teste nunca
observado. Nao ha nova suite completa executada ou alegacao de superioridade.

## Recalculo e retorno

Bronze e downloads existentes sao preservados. Se a candidata for aprovada, a
mudanca de ROIs e janela exigira novas Silver de metadata e sinais e nova Gold,
em diretorios versionados separados. Nao basta reagregar a Gold antiga para
obter a nova mascara ou observacoes nunca extraidas. Alteracoes apenas na
agregacao podem reutilizar a Silver da mesma politica validada, desde que seus
hashes e metadados coincidam. Os checkpoints permitem retomar por video.

Existe snapshot local anterior as alteracoes desta etapa em
`data/reports/method_freeze/prechange_2026-11-15/`, com manifesto de hashes. Ele
guarda fontes/configuracoes, nao uma copia completa do dataset. Nao substitui
commit e backup remoto. Nenhum resultado antigo deve receber o rotulo da candidata.

## Registro de 01/12/2026: execucao em fatias e revisao de cobertura

Materializacao neutra da candidata (commit de liberacao `595b587`, marcador
`methodology/final_release.json`), 2.067 videos planejados.

- **Execucao em fatias.** O servico `tcc-df26-materialize-595b587` rodou com
  `feature_workers=1`. Para acelerar, 5 workers adicionais processaram fatias
  disjuntas (indices >= 400, ordem inversa, intercaladas), escrevendo no mesmo
  diretorio de checkpoints. Nenhum arquivo de `src/` foi editado, entao a chave
  da execucao nao mudou. Antes de paralelizar, um video reprocessado produziu
  Gold identica byte a byte; divergiram apenas `processed_at` e
  `feature_config_fingerprint` (derivado de metadado que contem `processed_at`).
  Concluida as 04:15 de 01/12/2026.
- **Resultado.** `coverage.csv` com 2.067 linhas: 400 `computed`, 1.667
  `reused` (trabalho dos workers), 0 `failed`. `reused` nao indica falha. Gold
  neutra com 11.845 linhas (video x regiao x track) e 2.067 videos.
- **Revisao de cobertura.** Nao ha bloqueio para a pontuacao. Quatro videos sem
  rosto, todos da origem reservada `Official_Statement/DdlTvyQl5ws_62_1` (um
  real, Hunyuan i2v e t2v, Wan 2.2 i2v); na pontuacao todos foram pontuados com as demais regioes (0 abstencoes);
  o fundo existe em todos os videos. 2.997 das 3.045 colunas (espacial
  1.405/1.425, temporal 1.592/1.620) passam o criterio de 60% finitas na
  populacao de treino de cada uma das 7 familias. Fracao finita mediana por
  video ~0,98 nos dois bracos e nos dois lados do corte.
- **Escopo.** Nenhuma pontuacao foi executada; `results/`, o endpoint e a
  reserva permanecem intocados. Consolidacao de toda a documentacao em
  `docs/consolidado_projeto.md`.

## Registro de 01/12/2026 (tarde): pontuacao

`final_candidate score` foi executado uma vez, sob a liberacao `ba49340` (emenda 1
registrada antes). 0 falhas e 0 abstencoes; 57 reais por fold. Endpoint primario:
media de delta AUROC (combined - spatial) nas tres familias abertas = +0,008, IC 95%
[-0,043; +0,055], inconclusivo. Metricas secundarias (emenda 1) calculadas por
`methodology/secondary_metrics.py`. Resultados em `docs/consolidado_projeto.md` 11.7.
O diretorio da liberacao (`ba4934...`) e um link para o da materializacao (`595b587...`).

## Nota de 01/12/2026 (Emenda 2 e estado final)

Estado: método congelado (`595b587`), pontuado em 01/12/2026, com a Emenda 1 (métricas e limiar) registrada em nova liberação (`ba49340`) antes do `score`. A Emenda 2 (sensibilidade ao classificador: logística, Random Forest, boosting) foi aprovada e registrada em commit (`89261a3`) **antes** de rodar `methodology/model_sensitivity.py`, sem nova liberação (análise pós-hoc que só lê artefatos já publicados). Resultados e cuidados em `resultados_emenda2_sensibilidade.md`. O endpoint primário (Δ +0,008, IC −0,043 a +0,055) não foi alterado.

Nota de 01/12/2026 (posterior): a Emenda 3 (controle de codificação e calibração) foi registrada em commit (`a50ac06`) **antes** de rodar `methodology/encoding_calibration.py`, sem nova liberação (análise pós-hoc que só lê artefatos já publicados e os metadados dos arquivos). Resultados em `resultados_emenda3_codificacao_calibracao.md`. O endpoint primário não foi alterado.
