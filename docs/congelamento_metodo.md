# Candidata metodologica e revisao independente

Data: 15 de novembro de 2026. **Candidata tecnica, ainda nao congelada.**
Este registro complementa, sem substituir retroativamente, os relatorios da
robustez v1 e das regioes v2. O artigo `.tex` e seu PDF nao foram alterados.

## Implementacao desta etapa

| Elemento | Estado anterior | Candidata atual |
| --- | --- | --- |
| Perfil sem malha | Rejeitado na v2 | FaceDetector pode confirmar apenas a face com seis pontos, confianca >= 0,80 e concordancia entre pelo menos duas janelas |
| Olhos/boca sem malha | Ausentes | Continuam ausentes; nao sao inventados a partir de seis pontos |
| Duplicatas | Prioridade por area | Malha facial plausivel tem preferencia sobre detector equivalente; candidatos maiores ainda suprimem pequenas deteccoes aninhadas |
| Janela temporal | Ate 25 frames espalhados pela duracao | Opcao explicita de 4 s iniciais, 20 observacoes a 5 Hz nominais, sem repeticao ou truncamento silencioso |
| Dados existentes | Gold/Silver completas anteriores | Preservadas; novas saidas ficam em diretorios separados |
| Validacao de ROI | Inspecao de desenvolvimento | Pacote cego com anotacao humana independente e avaliacao por origem |
| Ambiente | Dependencias amplas de desenvolvimento | Lock exato de 33 pacotes para o nucleo CPU e teste em ambiente virtual limpo |
| Protocolo | Decisoes distribuidas | `methodology/protocol.json`, inventario de sinais e hashes de codigo/pesos |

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

- [x] Protocolo candidato explicito e separado das bases completas existentes.
- [x] Recuperacao conservadora de perfis, sem fabricar sub-regioes.
- [x] Janela fixa opcional com verificacoes de contagem/cadencia e sem duplicar frames.
- [x] Pacote cego e ferramenta de anotacao com exportacao/importacao e retomada local.
- [x] Avaliador recusa revisoes incompletas e mede precisao, recall, perfil, Dice e IDs.
- [x] Ambiente CPU com versoes exatas e testes em instalacao limpa.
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
