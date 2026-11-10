# EDA DF26

Entrada principal: [df26_eda.ipynb](df26_eda.ipynb). O notebook pode ser aberto
na raiz ou nesta pasta e combina Markdown, auditoria de cobertura, flags de
extremos, resultados historicos, comparacao robusta interna e mapas forenses.
O padrao apenas le os resultados existentes. A opcao `REEXECUTAR` reproduz a
candidata e a validacao interna sem baixar videos ou executar MediaPipe.

## Reproducao da versao candidata

Com o ambiente virtual ativado e a Silver DF26 existente:

```bash
python -m src.data_engineering.datasets.robust
python -m src.data_engineering.datasets.robust_validation
python -m eda.robust_comparison
```

O primeiro comando le os sinais por frame, grava checkpoints por video e
consolida `data/df26/robust_v1/`. O segundo ajusta os transformadores e o Ridge
somente nas origens de desenvolvimento, escrevendo
`data/reports/df26_robust_v1/`.

Para registrar a trilha no DVC sem reproduzir novamente os ancestrais legados:

```bash
dvc repro --single-item pipelines/df26_robust/dvc.yaml:build_candidate
dvc repro --single-item pipelines/df26_robust/dvc.yaml:validate_candidate
dvc repro --single-item pipelines/df26_robust/dvc.yaml:internal_validation
```

Os artefatos novos sao separados da Gold original. A trilha robusta possui
assinaturas distintas para entrada Silver, agregacao espacial, temporal e
projecao Gold. Nao migra nem altera o cache legado de extracao. Se a Silver
estiver ausente ou incompativel, o comando falha em vez de chamar o detector.
As configuracoes estao na secao `robust` de `params.yaml`.

O DVC registra as tabelas consolidadas e a proveniencia; os checkpoints
individuais permanecem locais para retomada, evitando versionar novamente
milhares de arquivos redundantes. Publicacao no MinIO continua dependendo
de `dvc push` e nao e executada automaticamente por esta trilha.

## Outliers e resultados

`outlier_flags.parquet` preserva video, frame, regiao, descritor, valor,
flag de 1,5 IQR, flag de 3 IQR e degenerescencia do IQR. Sao diagnosticos
locais por video/regiao, sem exclusao e sem entrada no modelo principal.
Limites de extremos da validacao sao ajustados no treino e registrados com
os transformadores; flags de teste ficam junto as predicoes.

`comparison.csv` apresenta AUC OOF interna: a familia indicada foi excluida
do desenvolvimento, mas nao esta sendo avaliada como teste nessa tabela.
Os comerciais e as origens externas reservadas nao sao pontuados. O baseline
B0 reproduz o pre-processamento historico; B1-B3 usam a politica nova.
`quality_only` e `B3_no_clip` sao controles secundarios.

Os modelos B1-B3 persistem imputacao, selecao, escala e coeficientes. Podem
ser reaplicados por `src.ml.preprocessing.predict_saved_scores`. Os escores
nao sao probabilidades calibradas. O B0 e reproduzido pela funcao historica.

Metodologia: [plano restrito](../docs/plano_execucao_robustez.md).
Resultados e congelamento: [relatorio da execucao](../docs/relatorio_robustez_df26.md).

Os modulos de apresentacao permanecem em `docs/apresentacao_parcial/`;
nenhuma criacao de PPTX ou PDF participa desta trilha.
