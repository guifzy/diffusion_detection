# Análise exploratória DF26

> **Status em 01/12/2026: documento histórico.** O método foi congelado (`595b587`), pontuado em 01/12/2026 e complementado pelas Emendas 1 e 2. O texto abaixo preserva o que era verdade na data em que foi escrito; afirmações como "não congelado" ou "ainda não executado" valem só para essa data. **Fonte de verdade atual:** [consolidado_projeto.md](consolidado_projeto.md).

A evolucao metodologica esta descrita no
[plano de robustez da EDA e temporalidade](plano_robustez_eda_temporalidade.md).
Esse plano distingue o comportamento atual das politicas ainda propostas.

O notebook integrado esta em [eda/df26_eda.ipynb](../eda/df26_eda.ipynb).
A reproducao da candidata robusta e da comparacao interna e descrita em
[eda/README.md](../eda/README.md). Os relatorios historicos abaixo permanecem
preservados e nao devem ser confundidos com os novos resultados internos.

## Execução

Após `dvc repro pipelines/df26/dvc.yaml:df26_validate_data_contracts` terminar:

```bash
python -m eda.df26_eda \
  --gold data/df26/gold/gold_video_region_dataset.parquet \
  --splits data/bronze/manifests/df26_logos_splits.csv \
  --output data/reports/df26_eda
```

A entrada é a Gold **regional**, incluindo observações reprovadas no controle de qualidade. As estatísticas de cobertura e qualidade usam todas as linhas; separação e ablações usam `is_trainable=True`. Os relatórios CSV preservam a granularidade de região e família, e `summary.json` registra o tamanho do conjunto analisado.

| Arquivo | Conteúdo |
|---|---|
| `class_counts.csv`, `class_region_counts.csv`, `generator_counts.csv` | Distribuição de vídeos únicos e linhas por classe, região e gerador |
| `quality_counts.csv` | Motivos de reprovação por classe |
| `null_rate_by_class_region.csv` | Fração de nulos por classe e região |
| `signal_profile.csv` | Nulos, valores únicos, constantes e outliers por regras de 1,5 e 3 IQR |
| `outlier_rate_by_class_region.csv`, `constant_signals_by_region.csv` | Outliers e sinais constantes estratificados |
| `strong_correlations.csv` | Pares com `|rho de Spearman| >= 0,9` |
| `region_signal_separation.csv` | AUC univariada absoluta por região e sinal, após mediana por vídeo/tipo de região |
| `region_family_summary.csv` | Resumo por região e família |
| `logos_univariate_ablation.csv` | AUC univariada por fold LOGOS |
| `logos_family_model_ablation.csv` | Baseline ridge fixo: estático, temporal e combinado |
| `logos_source_assignments.csv`, `logos_predictions.csv` | Partições auditáveis por origem e escores dos três modelos globais |
| `temporal_contribution_by_generator.csv` | Diferença de AUC combinado menos estático por família e fold |
| `class_balance.png`, `signal_distributions.png` | Gráficos de classe e sinais mais separados |
| `null_rate_by_family.png`, `correlation_matrix.png`, `correlation_by_family.png` | Cobertura e correlação detalhada/agregada |
| `region_family_separation.png`, `temporal_contribution.png` | Separação regional e contribuição temporal |
| `logos_auc.png` | AUC e IC 95% por bootstrap de origem |

As AUCs são **exploratórias**, não resultados finais de detecção. O protocolo combina LOGOS com uma partição comum de origens, definida pelo hash de `df26_scenario/df26_clip_id`. O limiar nominal de 20% resultou em 214 origens de treino e 57 de teste. Todos os derivados de uma origem ficam do mesmo lado da partição. A família retida no fold fornece somente os sintéticos de teste das origens de teste; as demais famílias fornecem somente sintéticos de treino das origens de treino. Os vídeos comerciais não participam do ajuste nem da seleção dos atributos.

Cada vetor de vídeo é obtido pela mediana das instâncias dentro de cada tipo de região e, em seguida, pela mediana entre tipos. O baseline é uma regressão ridge com penalidade fixa 1, intercepto não penalizado e peso total 0,5 por classe. Cobertura mínima de 20%, variância não nula, imputação pela mediana e escala pelo IQR são determinados exclusivamente no treino; IQR nulo é substituído por 1 e valores escalados são limitados a [-10,10]. Os escores resultantes não são probabilidades calibradas. São executadas 500 reamostragens das origens de teste, de forma conjunta entre classes e modelos, para obter IC percentil de AUC e da diferença combinado menos espacial. Os ICs são condicionais ao treino observado e não corrigem comparações múltiplas.

A seleção dos sinais mostrados nas ECDFs é feita na própria EDA e não constitui avaliação independente. As curvas de cada painel usam a mesma região, agregação e escala; o intervalo visível corresponde aos percentis 1–99 da amostra conjunta. As correlações são calculadas com uma observação por vídeo e as taxas de outliers dividem o número de ocorrências pelo número de valores observados, excluindo nulos do denominador. Identidade da pessoa, canal e vídeo-fonte acima do nível de `clip_id` ainda não têm independência comprovada. O relatório consolidado está em [relatorio_eda_df26.md](relatorio_eda_df26.md).

## Painéis forenses

Para gerar pares real/falso do mesmo `clip_id` e cenário:

```bash
python -m eda.forensic_panels \
  --manifest data/bronze/manifests/bronze_manifest_df26.csv \
  --generator Wan_2.2 --limit 3 \
  --output data/reports/df26_eda/forensic_pair.png
```

O gerador deve corresponder ao valor de `df26_generator_family` no manifesto. Também é possível passar `--real-video` e `--fake-video` diretamente. Cada painel compara frame RGB, magnitude Sobel, resposta absoluta do Laplaciano, LBP uniforme, resíduo bilateral com os parâmetros da extração, amplitude logarítmica da FFT espacial com janela de Hann e diferença absoluta entre dois frames. A escala de cor de cada domínio é compartilhada entre o par. A FFT visual é do frame inteiro; as métricas FFT do pipeline operam em patches redimensionados. Esses mapas exibem transformações relacionadas aos descritores; **não** são mapas de atribuição de um classificador nem localizam causalmente a manipulação. A diferença entre frames não realiza registro de movimento e pode refletir câmera/objeto, não artefato temporal de IA. As estatísticas agregadas da Gold, não as cores do painel, sustentam a análise quantitativa.

Cada par gera um painel completo e figuras individuais por domínio. A padronização usa o mesmo `standardize_frame` do pipeline (lado máximo de 640 px, sem ampliação). O CSV `*_panels.csv` registra caminhos, cenário, `clip_id`, índices de frames, FPS, dimensões e instantes efetivos usados nas figuras. Os casos são os primeiros pares disponíveis no manifesto, sem seleção por desempenho ou intensidade visual.

## Apresentação parcial

```bash
python docs/apresentacao_parcial/update_partial_presentation.py \
  --deck docs/apresentacao_parcial_tcc.pptx \
  --report data/reports/df26_eda
```

O comando atualiza a apresentação CEUB existente, substitui os gráficos e as tabelas de resultados e reconstrói os slides forenses gerados, evitando duplicá-los. Requer `python-pptx` e `Pillow`.
