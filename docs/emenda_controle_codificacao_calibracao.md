# Emenda 3 (pós-hoc): controle de codificação e calibração

**Status: EXECUTADA em 01/12/2026** (registrada em commit `a50ac06` antes da execução; resultados em `docs/resultados_emenda3_codificacao_calibracao.md`). O autor pediu a execução em 01/12/2026 ("vamos fazer o controle de codificação e calibração"). Como na Emenda 2, esta emenda é **pós-hoc** (reservados e comerciais já foram abertos com o Ridge) e não altera `methodology/protocol.json`, o endpoint primário, os braços, a janela, as partições nem o estimador primário. Emendas anteriores: `docs/emenda_metricas_limiar.md`, `docs/emenda_modelos_sensibilidade.md`.

## 1. Por que existe

A Emenda 2 deixou uma hipótese aberta: o padrão por gerador do boosting (AUROC 0,92 a 0,98 em Hunyuan, LTX, Grok, Kling e Veo; queda no Wan) poderia refletir **propriedades de codificação** do arquivo, e não o gerador. O limiar do treino também não transferia entre geradores.

**Fatos descritivos já observados antes de escrever esta emenda** (metadados do arquivo via `ffprobe`, **sem olhar nenhum escore**; as faixas da seção 3 foram definidas a partir disso e declaradas aqui):

- Todos os 2.067 vídeos são H.264, 1280×720. Não variam: codec, largura e altura.
- **Taxa de quadros:** Wan 2.2 é 100% a 16 fps; Wan 2.6 é 100% a 30 fps; Hunyuan, LTX, Grok, Kling e Veo são quase 100% a 24 fps. Os reais ficam em 24 (63), 25 (109), 30 (98) e 50 fps (1).
- **Bits por pixel (bpp = taxa de bits / (largura × altura × fps)), mediana:** Hunyuan 0,041; LTX 0,041; Wan 2.2 0,044; Real 0,136; Grok 0,110; Veo 0,125; Wan 2.6 0,142; Kling 0,214. Cerca de 92% dos falsos abertos estão abaixo de 0,07 e cerca de 85% dos reais estão acima.

Ou seja, a codificação separa as classes (e os geradores) por si só. Isto é uma **ameaça à validade** de todo o estudo e precisa ser medida.

## 2. Pergunta

(a) Quanto da separação real × falso é alcançável **só com metadados de codificação**? (b) O desempenho dos braços sobrevive quando se compara real e falso **com codificação semelhante**? (c) Os escores podem ser convertidos em probabilidades calibradas, e isso resolve a transferência do limiar? Descritivo; sem valor-p, sem busca de modelo vencedor.

## 3. Análises (lista fechada)

**A. Descrição da codificação.** Tabela por grupo (Real e cada família): FPS, duração, taxa de bits, bpp e contagem de codec/pix_fmt.

**B. Controles só com metadados.** Mesmo protocolo (7 folds, mesmas partições, mesmo pré-processamento, bootstrap por origem 1.000, semente 26), entrada = só metadados do arquivo, **sem nenhum descritor de sinal**.

| Controle | Colunas | Modelos |
|---|---|---|
| `meta_all` | fps, log(taxa de bits), log(tamanho), log(bpp), duração, nº de quadros, tem áudio | Ridge (λ=1), Random Forest, boosting |
| `meta_compression` | log(taxa de bits), log(tamanho), log(bpp) | Ridge, boosting |
| `meta_timing` | fps, duração, nº de quadros | Ridge, boosting |

Colunas constantes (codec, largura, altura) não entram. RF e boosting usam as grades e a seleção da Emenda 2 (CV interna por origem). Relatam-se AUROC (IC 95%), TPR/TNR no limiar T-Youden do treino e acurácia balanceada, por fold e macro.

**C. Desempenho por estrato de codificação.** Escores dos braços spatial e combined (Ridge, Random Forest, boosting; os dois últimos recalculados com o código da Emenda 2) agrupados por:

- **faixa de bpp (fixa):** `<0,07`, `0,07 a 0,15`, `≥0,15`;
- **classe de FPS (fixa):** `16`, `24`, `≥25`.

Duas bases: (i) **escores fora da dobra (OOF) do treino comum dos folds comerciais** (214 reais de desenvolvimento + 1.284 falsos abertos; nenhum vídeo reservado ou comercial), que dá estratos com amostra suficiente; (ii) **reservados**, agrupados nos 3 folds abertos e nos 4 comerciais. Por estrato: n reais, n falsos e AUROC com IC 95% (bootstrap por origem). Estrato com menos de 10 vídeos em alguma classe é reportado como `NA` (não se estima).

**D. Calibração.** Para cada modelo × braço × fold, ajustar **só nos escores OOF do treino**: (1) Platt (logística 1-D, pesos balanceados) e (2) regressão isotônica (pesos balanceados). Avaliar nos reservados: Brier, log-loss, ECE (5 faixas de mesma frequência), probabilidade média prevista e prevalência observada. AUROC deve permanecer igual com Platt (monótona); a isotônica pode criar empates e é reportada. Adicionalmente, TPR/TNR no corte fixo p = 0,5 (equivalente a prior igual).

**E. Verificação.** Os escores recalculados do Ridge devem reproduzir `results/predictions.csv`; AUROC recalculada de RF e boosting é comparada com `model_sensitivity/metrics.csv`. Diferenças são registradas, sem ajuste.

## 4. Regras que não mudam

Mesmos 7 folds, mesmo pré-processamento, mesma regra de limiar (Emenda 1, refeita por controle), bootstrap por origem. Nenhum modelo é escolhido ou promovido por desempenho nos reservados. Reservados e comerciais não participam do ajuste de calibradores nem de hiperparâmetros.

## 5. Relato e leitura

- Reportar **tudo**, inclusive o que enfraquece os resultados anteriores. Rótulo obrigatório: **"controle pós-hoc"**. O Ridge segue como resultado principal.
- Se um controle só com metadados alcançar AUROC comparável ou maior que os braços, a leitura é: **a codificação é um atalho disponível**, e o desempenho dos braços não pode ser atribuído só ao sinal do gerador. Se o AUROC dos braços se mantiver dentro de estratos de codificação semelhante, é evidência **parcial** contra a explicação só por codificação. Nenhuma das duas leituras é causal.
- Metadados do arquivo não capturam tudo o que a compressão faz nos pixels decodificados. O controle **definitivo** é recodificar todos os vídeos para parâmetros comuns (FPS e bpp) e reextrair (~9 h por materialização): **fora do escopo desta emenda**, registrado como próximo passo.

## 6. Implementação e restrições

- Script `methodology/encoding_calibration.py`, fora de `src/`, ambiente `.venv-sensitivity`. Reutiliza `methodology/secondary_metrics.py` e `methodology/model_sensitivity.py`. Escreve em `encoding_calibration/` ao lado de `secondary_metrics/`, sem tocar `results/`.
- Recusa rodar com a emenda ou o script sem commit; grava HEAD e SHA-256 no `provenance.json`. Executar uma vez; resultados imutáveis.
- Metadados extraídos de `data/external/df26` (verificados contra o lock do Bronze, como em `final_candidate`), somente leitura.
- Não editar `src/` (invalida o cache de ~9 h).

## 7. Limites

Mesmos 57 reais em todos os folds. Metadados são do arquivo inteiro, não da janela de 4 s. Estratos de reais com bpp baixo são pequenos (cerca de 40 reais abaixo de 0,07 em 271). Calibração por balanceamento de classes ignora a mudança de prevalência entre treino e teste. Análise não substitui a recodificação controlada nem a comparação com detectores profundos.

## 8. Aprovação

| Item | Decisão |
|---|---|
| Execução do controle de codificação e da calibração | solicitada pelo autor, 01/12/2026 |
| Lista de análises (seção 3), rótulo pós-hoc e Ridge principal | proposta; vale como pré-especificação ao ser commitada antes da execução |
