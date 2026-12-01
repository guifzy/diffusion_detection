# Execucao da etapa 1: regioes e timestamps

> **Status em 01/12/2026: documento histórico.** O método foi congelado (`595b587`), pontuado em 01/12/2026 e complementado pelas Emendas 1 e 2. O texto abaixo preserva o que era verdade na data em que foi escrito; afirmações como "não congelado" ou "ainda não executado" valem só para essa data. **Fonte de verdade atual:** [consolidado_projeto.md](consolidado_projeto.md).

Data: 23 de novembro de 2026. Estado: **em andamento, nao congelado**.

O planejamento foi preservado em
[Plano de consolidacao regional](plano_regioes_classificacao_paper.md).
Este inicio de execucao nao muda a extracao de sinais, o classificador,
as bases existentes, os limiares humanos ou o protocolo vinculado ao pacote.
Nao houve edicao do artigo `.tex` ou PDF.

## Checklist

- [x] Planejamento salvo em `docs/`.
- [x] Auditor de timestamps nativos implementado com leitura limitada por video.
- [x] Verificacao dos 28 videos do pacote de revisao, sem usar comerciais ou
  origens reservadas do teste.
- [x] Hashes de videos e previsoes confrontados com o pacote original.
- [x] Checkpoints por video, com assinatura de codigo, protocolo e ffprobe.
- [x] Testes numericos e integracao real com FFmpeg/OpenCV.
- [ ] Conclusao da anotacao humana e avaliacao das regioes.
- [x] Conferencia qualitativa de olhos/boca fora do pacote cego.
- [x] Auditoria ampliada em amostra separada de desenvolvimento.
- [x] Barreira temporal da candidata implementada no comando de piloto.
- [ ] Apos a revisao humana e antes da execucao em massa, confirmar politica e
  medir o impacto de elegibilidade na populacao definitiva.
- [ ] Congelamento da politica e liberacao da execucao em massa.

## Verificacao temporal executada

O auditor usa `ffprobe` em JSON, seleciona o primeiro stream de video e le os
frames da janela inicial mais 0,5 s de margem, sem seek inicial. Os timestamps
inteiros `best_effort_timestamp` sao convertidos pela `time_base` declarada.
A primeira apresentacao e a origem temporal relativa. Essa origem evita
confundir um deslocamento constante do container com deriva na cadencia.

Para cada indice amostrado `i`, confrontamos `PTS_i - PTS_0` com `i/FPS_OpenCV`.
Tambem verificamos monotonicidade, disponibilidade de todos os indices,
intervalos nativos e cobertura de quatro segundos. Se nao existe um frame
posterior a janela, a duracao declarada do ultimo frame precisa estabelecer a
cobertura; nao a inventamos a partir do FPS nominal.

A tolerancia operacional, em segundos, e
`max(2e-6, min(2*time_base, 0.05/FPS))`. Considera quantizacao, mas limita sua
amplitude para uma base de tempo grosseira nao esconder um frame perdido.
Esse limite e uma escolha de engenharia testada, nao uma constante fisica ou
um criterio universal validado por artigo. Precisara acompanhar a politica final.

Referencia da interface:
[documentacao oficial do ffprobe](https://ffmpeg.org/ffprobe.html).
As taxas declaradas `avg_frame_rate` e `r_frame_rate` sao registradas, mas sua
igualdade nao e usada sozinha como prova de cadencia regular.

## Resultados do piloto

| Verificacao | Resultado |
| --- | --- |
| Videos | 28: 15 reais e 13 falsos, incluindo calibracao e validacao |
| Compatibilidade temporal na janela | 28 aprovados; nenhum reprovado |
| Observacoes planejadas | 20 por video, total de 560 comparacoes temporais |
| Maior erro amostra nativa versus frame/FPS | Aproximadamente 4,44e-16 s, residuo numerico |
| Maior desvio da grade ideal de 5 Hz | 0,025 s, devido a arredondamento para frames existentes |
| Concordancia com tempos do pacote | Aproximadamente 4,44e-16 s de erro maximo |

Os dados sao compativeis com o uso de frame/FPS **nessa janela e nessa amostra**.
Isso nao certifica todo o DF26, cadencia do video completo, ausencia de frames
visualmente duplicados ou a qualidade das regioes. A ordem de frames do stream
e confrontada por ordinal; esta auditoria nao compara hashes de pixels entre
decodificadores. Nao se fez nova inferencia MediaPipe ou calculo dos sinais.

Os relatorios por classe/cenario/gerador apenas contabilizam compatibilidade
tecnica; nao medem separacao Real/Fake nem participam do ajuste de modelos.

## Comandos e artefatos

Verificacao desta entrega: 82 testes aprovados no ambiente de desenvolvimento,
incluindo 11 testes do auditor temporal. A instalacao limpa temporaria da etapa
anterior nao esta mais disponivel; nao foi repetida nesta entrega. Os resultados
anteriores de ambiente limpo nao constituem uma nova certificacao deste codigo.

Na raiz do repositorio:

```bash
.venv/bin/python -m src.research.timestamp_audit
.venv/bin/python -m pytest -q tests/research/test_timestamp_audit.py
.venv/bin/python -m src.research.readiness
```

Saidas em `data/reports/method_freeze/timestamps_20261123/`:

- `summary.json`: escopo, contagens, versao do ffprobe e hashes.
- `video_audit.csv`: compatibilidade, erros e motivos por video.
- `sample_timestamps.parquet`: indice, tempo nativo, tempo nominal e diferenca.
- `per_video/`: resultados e JSON de probe para auditoria e retomada.
- `by_label.csv`, `by_scenario.csv`, `by_generator.csv`: contagens de status.

O comando e limitado ao pacote atual, com no maximo 40 videos de desenvolvimento.
Nao e uma entrada liberada para auditar/processar automaticamente o dataset todo.
Evidencia com codigo ou entradas alterados e recalculada em vez de aprovada pelo
simples fato de existir um arquivo. Nenhum arquivo de video ou anotacao e editado.

## Sua tarefa agora

Abra `data/reviews/regions_v3_20261115/index.html`, siga o
[guia de anotacao](guia_revisao_regioes.md) e exporte o JSON ao encerrar cada
sessao. A ausencia de JSON no repositorio nao indica ausencia de trabalho: o
progresso pode estar no armazenamento local do navegador ou em outro diretorio.
Nao regenere o pacote nem limpe os dados do navegador durante a revisao.

Ao concluir, informar o caminho do JSON para avaliar:

```bash
.venv/bin/python -m src.research.review evaluate \
  --output data/reviews/regions_v3_20261115 \
  --annotations /caminho/para/anotacoes_regioes.json
```

Nao ha resultado humano aprovado automaticamente. A anotacao mede qualidade
regional; a auditoria temporal nao a substitui. A proxima acao tecnica e definir
a ampliacao da verificacao e a politica de falhas, sem selecionar por resultado
classificatorio ou sobrescrever a candidata. Se timestamps exigirem alterar
imagens/amostragem, versionar outro pacote e explicitar o impacto na anotacao.

## Ampliacao da auditoria no desenvolvimento

```bash
.venv/bin/python -m src.research.timestamp_development
```

O comando seleciona ate 96 videos com semente do protocolo, alternando estratos
de classe, cenario e familia. Exclui os videos do pacote de revisao, as origens
reservadas e os geradores comerciais. Outras versoes de origens ja vistas no
piloto podem aparecer: e uma auditoria tecnica de desenvolvimento, nao validacao
independente de generalizacao nem estimativa representativa do DF26.
O cache considera hash do arquivo, codigo de auditoria/amostragem, protocolo e
versoes de ffprobe/OpenCV. As saidas ficam em
`data/reports/method_freeze/timestamps_development_n96/`.

Resultado: 96/96 videos compativeis na janela inicial, de 77 origens,
com 24 reais e 72 falsos abertos. O desvio maximo da grade ideal de 5 Hz
foi 25 ms; a diferenca entre PTS relativo e frame/FPS nos indices amostrados
ficou em aproximadamente 4,44e-16 s (residuo numerico). A segunda execucao
reutilizou os 96 resultados. A suite de desenvolvimento passou com 84 testes.

### Politica candidata para falhas

| Caso | Acao recomendada antes do processamento definitivo |
| --- | --- |
| Janela compativel | Admitir na politica atual apos verificar os indices efetivamente decodificados |
| Video curto ou FPS nominal insuficiente | Registrar a causa e confirmar por evidencia nativa antes de excluir; nao repetir frames nem encurtar a janela silenciosamente |
| Cadencia irregular ou deriva do FPS nominal | Nao calcular derivadas com tempos sabidamente incorretos; manter fora da entrada desta versao. Uma versao posterior baseada em PTS exige novo protocolo |
| Video inacessivel, erro de decode ou PTS insuficientes | Manter pendente para reparo ou nova verificacao; nunca substituir por zeros |
| Regiao ausente com video valido | Manter as demais regioes, registrar ausencia e suporte; nao criar ROI artificial nem ligar derivadas atraves da lacuna |

A auditoria amostral nao aplica exclusoes e nao certifica ausencia
de duplicatas visuais. A exclusao eventualmente adotada deve ter denominadores
por classe, origem e gerador e, se afetar a disponibilidade dos pares do DF26,
ter esse efeito registrado antes do benchmark.

### Barreira antes da extracao

O comando `src.data_engineering.method prepare --pilot` agora audita todos os
videos do manifesto limitado antes de extrair regioes. Exige `ffprobe` no PATH.
Grava `temporal_preflight.json` com o status, o SHA-256 de cada video e, quando
disponiveis, os indices e tempos nativos selecionados. Uma falha em qualquer
video bloqueia o lote: nao ha descarte silencioso, transcodificacao,
interpolacao, repeticao de frames ou troca de politica. A metadata e os sinais
precisam ter os indices previstos e timestamps compativeis com a tolerancia do
auditor; a reutilizacao da metadata requer comprovante do hash do video e da
assinatura de inferencia. A barreira nao muda a regra temporal nem certifica
identidade de pixels entre decodificadores.

O DVC anterior nao foi alterado. A execucao em massa continua bloqueada no
comando da candidata. As contagens de exclusao da populacao definitiva ainda
nao existem; serao um requisito de liberacao, nao um resultado do piloto.

O piloto integrado atual foi executado em
`data/df26/method_temporal_gate_pilot/`: dois videos de desenvolvimento,
20 observacoes por video e 10 linhas regionais. Os contratos passaram e a
segunda execucao reutilizou a agregacao dos dois videos. A suite total passou
com 89 testes, incluindo cinco casos novos para a barreira temporal.

### Conferencia separada de olhos e boca

`python -m src.research.subregion_check` gerou quatro paineis no diretorio
`data/reports/method_freeze/subregion_check/`, com tres instantes por video.
Foram dois reais e dois falsos abertos, de quatro origens distintas, todas
excluidas do pacote cego original. Na inspecao dos 12 frames, as caixas de
olhos e boca estavam presentes e visualmente alinhadas ao rosto predominante.
Os exemplos incluem oculos e diferentes aberturas de boca, mas sao
predominantemente frontais, com uma pessoa. Nao medem precisao/recall, robustez
a oclusoes/perfis ou desempenho com pessoas simultaneas. As imagens e o
inventario sao locais, sem alteracao dos arquivos da revisao humana.
