# Emenda 2 (proposta): sensibilidade ao classificador

**Status: APROVADA pelo autor em 01/12/2026** (seção 7), antes da execução. Esta emenda é **pós-hoc**: os reservados e os comerciais já foram abertos em 01/12/2026 com o Ridge. Não altera `methodology/protocol.json`, o endpoint primário, os braços, a janela, as partições nem o estimador primário (Ridge, λ=1). Emenda anterior: `docs/emenda_metricas_limiar.md`.

## 1. Pergunta e por que existe

O contraste primário (combined − spatial, ΔAUROC macro +0,008, IC95 [−0,043; +0,055]) foi inconclusivo com um único estimador linear. A pergunta aqui é **descritiva**: o resultado depende do classificador? Se os braços spatial e combined ficam equivalentes sob estimadores não lineares, a conclusão "inconclusivo" fica mais robusta; se algum classificador separa os braços, isso vira hipótese para uma versão futura do método, não conclusão.

Não é busca pelo "melhor modelo". Os escores e o endpoint oficial continuam sendo os do Ridge.

## 2. Modelos (lista fechada)

| Modelo | Implementação | Hiperparâmetros (grade fixa) | Escolha |
|---|---|---|---|
| Regressão logística L2, class-balanced | scikit-learn `LogisticRegression` | C ∈ {0,01; 0,1; 1; 10} | CV interna por origem no treino |
| Random Forest, class-balanced | `RandomForestClassifier`, 500 árvores, semente 26 | `max_features` ∈ {sqrt, 0,3}; `min_samples_leaf` ∈ {1, 5} | CV interna por origem no treino |
| Boosting por histograma | `HistGradientBoostingClassifier`, semente 26 | `learning_rate` ∈ {0,05; 0,1}; `max_depth` ∈ {3, None}; `max_iter` 200 com parada antecipada interna | CV interna por origem no treino |

Ridge (referência) é recalculado como controle e deve reproduzir `predictions.csv`.

## 3. Regras que não mudam

- Mesmos 7 folds, mesmos treinos, mesma população reservada, mesmos braços (spatial 1.425 colunas; combined 3.045 colunas) e mesmo pré-processamento (cobertura ≥60%, mediana/IQR do treino, clip ±10). NaN tratado só no pré-processamento já definido; os modelos que não aceitam NaN recebem a imputação pela mediana do treino **depois** do pré-processamento, ajustada só no treino, com indicadores de ausência **não** adicionados (mantém a paridade de entrada com o Ridge).
- **Ajuste de hiperparâmetros somente nas 3 dobras internas por origem do treino** (`robust-inner:26:`). Reservados e comerciais nunca entram na escolha. Critério: AUROC OOF interna.
- Limiar: mesma regra da Emenda 1 (T-Youden com OOF interno; T-FPR5 secundário), refeita por modelo.
- Métricas: as da Emenda 1 (AUROC, AP, EER, pAUC, matriz de confusão, TPR/TNR, balanced accuracy, MCC, TPR@FPR 5/10%, HTER), bootstrap por origem (1.000, semente 26), IC condicional aos modelos ajustados.
- Contrastes combined − spatial por modelo: **descritivos**, sem valor-p e sem correção de multiplicidade.

## 4. Relato (obrigatório)

- **Todos** os modelos e braços são reportados, em tabela única, inclusive os piores. Nenhum modelo é escolhido ou promovido com base no desempenho nos reservados ou comerciais.
- Os resultados são rotulados **"sensibilidade pós-hoc"**. O Ridge segue como resultado principal do artigo.
- Reportar as grades escolhidas por fold e o tempo de execução.
- Escores de RF e boosting não são probabilidades calibradas; calibração continua fora de escopo.
- Texto-guia de interpretação: diferenças pequenas entre modelos, com ICs sobrepostos, indicam que a conclusão não depende do classificador. Não alegar superioridade de nenhum modelo.

## 5. Implementação e restrições

- **Seleção e limiar na mesma OOF.** Para cada fold × braço × modelo, as configurações da grade são avaliadas por AUROC nos escores OOF das 3 dobras internas por origem; a configuração vencedora fornece os escores OOF usados também para o limiar (T-Youden/T-FPR5). Isso é fiel à Emenda 1 (limiar só com treino), mas o OOF do vencedor é levemente otimista por ter sido usado na seleção; declarar no artigo.
- **Imputação.** O `RobustPreprocessor` do método já imputa a mediana do treino e escala por IQR; os modelos recebem essa matriz. Nenhum indicador de ausência é acrescentado.
- **Proteção contra alteração.** Em vez do marcador de liberação (que não é alterado), o script recusa rodar se esta emenda ou o próprio script tiverem alterações não commitadas e grava o HEAD e os SHA-256 no `provenance.json`.
- Ambiente: `.venv-sensitivity` (lock do método + scikit-learn 1.8.0), ignorado pelo git.
- Script **fora de `src/`**, em `methodology/model_sensitivity.py`, com testes em `tests/research/`. Escreve em diretório novo, `model_sensitivity/`, ao lado de `secondary_metrics/`, sem tocar `results/`.
- scikit-learn **não** faz parte do lock do método; usar ambiente separado e registrar versões em `provenance.json`. O script verifica o hash desta emenda e o seu próprio, como na Emenda 1.
- Não editar `src/`: invalida chaves de cache e checkpoints (~9 h).
- Registro: como `score` já foi executado, **não há necessidade de nova liberação**; esta emenda é registrada em commit **antes** de rodar o script, para valer como pré-especificação da análise pós-hoc. Isso move o HEAD além do commit do marcador; a execução dos modelos lê apenas artefatos já materializados e não depende do executor `final_candidate`.
- Executar uma única vez; resultados imutáveis.

## 6. Limites

- Mesmos 57 reais reservados em todos os folds: o IC subestima a incerteza de estimador e de partição.
- Com 271 reais e características correlacionadas, árvores podem sobreajustar; a CV interna agrupada por origem mitiga, mas não elimina.
- Wan 2.6 pode compartilhar arquitetura com Wan 2.2.
- Análise não substitui comparação com detectores profundos, que está fora do escopo.

## 7. Aprovação

| Item | Decisão |
|---|---|
| Lista de modelos e grades (seção 2) | aprovado, 01/12/2026 |
| Rótulo pós-hoc e Ridge como resultado principal | aprovado, 01/12/2026 |
| Via de registro (commit antes da execução, sem nova liberação) | aprovado, 01/12/2026 |
