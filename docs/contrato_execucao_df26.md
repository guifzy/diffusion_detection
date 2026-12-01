# Contrato de execução integral DF26 (candidata não liberada)

> **Status em 01/12/2026: documento histórico.** O método foi congelado (`595b587`), pontuado em 01/12/2026 e complementado pelas Emendas 1 e 2. O texto abaixo preserva o que era verdade na data em que foi escrito; afirmações como "não congelado" ou "ainda não executado" valem só para essa data. **Fonte de verdade atual:** [consolidado_projeto.md](consolidado_projeto.md).

Há três decisões diferentes: materializar descritores; usar um vídeo no
ajuste de determinado fold; pontuá-lo nesse fold. A presença na Gold nunca
autoriza o ajuste. A chave de origem continua sendo cenário/clipe, não uma
identidade humana independente. Não transferir os resultados da inspeção
de máscaras para perfis, olhos ou boca sem a validação correspondente.

## Planejar sem abrir vídeos

```bash
.venv/bin/python -m src.data_engineering.final_candidate plan
```

O inventário em `data/df26/release_candidate/plan/folds.parquet` tem chave
(família retida, vídeo). Inclui 18.837 linhas para 2.691 vídeos × 7 famílias.
O resumo por partição e classe está em `counts.csv`. As permissões vêm do
manifesto, nunca dos sinais. Ausência de informação obrigatória ou flag
ambígua impede planejar.

| Vídeo | Divisões em que pode ajustar | Divisões em que pode receber escore |
|---|---|---|
| Real de desenvolvimento autorizado | Todas | Nenhuma |
| Falso aberto de desenvolvimento autorizado | Exceto a da própria família | Nenhuma |
| Real reservado autorizado para avaliação | Nenhuma | Todas |
| Falso reservado autorizado para avaliação | Nenhuma | Somente a da própria família |
| Comercial de desenvolvimento | Nenhuma | Nenhuma |

O executor materializa a união das populações necessárias: 2.067 vídeos
no manifesto atual. Os 624 comerciais fora da reserva não entram na Silver
da candidata; sua exclusão é de protocolo, não falha de extração. Por divisão
aberta há 214 reais e 856 falsos previstos no treino e 57 reais e 114 falsos
na inferência. Por divisão comercial o treino prevê 214 reais e 1.284 falsos
abertos, e a inferência 57 reais e 42 ou 43 falsos comerciais. Os mesmos
reais reservados são reutilizados entre divisões. Não somar como se fossem
independentes.

## Ensaiar sem abrir a reserva

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m src.data_engineering.final_candidate smoke
DF26_DEVELOPMENT_REPLAY=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/research/test_final_development_replay.py
```

O smoke aceita somente o par de desenvolvimento já revisado. Reutiliza o
núcleo numérico do piloto em modo neutro: todas as linhas têm
`is_trainable=False`, a Gold por região conserva os descritores e a Gold
auxiliar de treino da unidade fica vazia. Esse indicador é uma proteção
contra consumo acidental, não quer dizer que o contrato proíba todo treino.
O único caminho de ajuste integral lê o contrato por fold, nunca esse
indicador. O ensaio opcional compara os atributos da Gold neutra com os do
piloto e reproduz os escores espaciais/combinados dos seis vídeos anteriores
com as mesmas partições de desenvolvimento. Nenhuma inferência confirmatória.

Na verificação local, a Gold neutra teve dez linhas × 637 colunas e nenhuma
linha marcada como treinável. Ordenando por vídeo/região/trilha, as ausências
nos 609 descritores coincidiram e a diferença máxima finita foi zero. A
segunda chamada da mesma versão reutilizou os dois checkpoints. A suíte com o
replay opcional passou em 116 testes. São testes de engenharia e reprodução,
não uma nova evidência de superioridade temporal.

## Operação após aprovação

Os comandos `materialize` e `score` do mesmo módulo ficam bloqueados.
A liberação exige um arquivo revisado e versionado
`methodology/final_release.json` com `status: approved` e mapa `sha256`
pelos caminhos relativos do manifesto, protocolo, catálogo, pesos, lock de
ambiente, lock DF26 e adendo temporal. HEAD deve ser o commit que registra esse arquivo, com worktree
limpa. O arquivo não foi criado no desenvolvimento. Registrar a versão e
artefatos externamente continua necessário: uma checagem local não é uma
assinatura de revisão ou backup.

1. **Materializar:** verificar primeiro os MP4 presentes contra o índice da
   Bronze identificado no lock DVC. Vídeo ausente permanece no denominador;
   vídeo presente mas adulterado bloqueia a execução. Processar um vídeo
   por unidade, com preflight temporal e checkpoint.
   Em `data/df26/release_candidate/<commit>/export/`, a Gold neutra é
   `gold_video_region_dataset.parquet`; `coverage.csv` distingue calculado,
   reutilizado e falha. Entrada ausente ou rejeitada pelo preflight pode
   permanecer como falha no denominador. Erro técnico inesperado ou checkpoint
   corrompido interrompe o lote; se todos falharem, não há Gold para liberação.
2. **Revisar cobertura antes do teste:** verificar contagens, motivos e
   integridade; EDA e escolhas de modelo apenas em desenvolvimento. A aquisição
   de descritores não dá permissão para inspecionar desempenho na reserva.
3. **Pontuar apenas após a revisão:** `score` valida hashes de cobertura/Gold e
   suas identidades. Usa o ridge e pré-processamento ajustados somente nas
   linhas de treino bem extraídas de cada fold. Previsões e endpoint são
   publicados juntos em `results/`; após publicação, a mesma versão recusa
   nova materialização e pontuação. O CSV de previsões mantém
   todas as linhas previstas de inferência, inclusive falhas ou abstenções
   (escores ausentes). O primário usa apenas as três famílias abertas; as
   previsões comerciais ficam disponíveis separadamente por família. Não rodar
   novamente para ajustar escolhas pelos resultados de teste.

A execução integral, as métricas finais por gerador, a auditoria dos
denominadores reais, o versionamento final e a redação dos resultados
continuam pendentes. O DVC histórico de 25 frames não dispara esse executor.

## Recuperação privada da candidata

Após atualizar o lock do lote de desenvolvimento, rodar na raiz:

```bash
.venv/bin/python -m src.research.candidate_snapshot
.venv/bin/python methodology/archive_candidate.py
```

O segundo comando cria um arquivo privado local em
`data/reports/method_freeze/private_archives/`, restaura em diretório limpo,
confere os hashes e reproduz as duas avaliações humanas parciais. Contém
pesos, evidência humana e imagens: não publicar no Git nem redistribuir.
Usa o ambiente Python instalado. Não substitui a Bronze no DVC, um backup
fora do host, a aprovação do método nem a execução definitiva.
