# Figuras e tabelas dos resultados

Gerado por `methodology/make_figures.py` a partir dos artefatos do benchmark (`results/`, `secondary_metrics/`, `export/`). Não treina nada e não altera nenhum resultado. Para regenerar: `.venv/bin/python -m methodology.make_figures`.

Cada item abaixo traz **o que mostra, como ler e o limite**, para servir de base às legendas e ao texto.

## F10. Controle de disponibilidade (Q) frente aos braços principais

- **O que mostra:** AUROC do controle Q (só frações de descritores finitos por região) ao lado do espacial e do espacial + temporal.
- **Como ler:** Q acima de 0,5 indica algum atalho de disponibilidade/qualidade de extração; os braços principais ficam acima de Q nos folds abertos.
- **Limite:** Q não mede síntese; não explica sozinho o desempenho.
- **Arquivos:** `figuras/F10_controle_q.pdf`, `figuras/F10_controle_q.png`

## F11. Cobertura da extração por região e grupo

- **O que mostra:** Percentual de vídeos com cada tipo regional detectado, por grupo (real/falso, desenvolvimento/reservado).
- **Como ler:** Cobertura de região não equivale a qualidade da região. Os 4 vídeos sem rosto (uma origem reservada) foram pontuados com as demais regiões.
- **Limite:** Revisão humana de regiões foi parcial (150/186 quadros).
- **Arquivos:** `figuras/F11_cobertura_regional.pdf`, `figuras/F11_cobertura_regional.png`

## F12. Distribuição dos escores por classe e limiar

- **O que mostra:** Histogramas dos escores de reais e falsos reservados em cada fold, com o limiar T-Youden do treino (braço espacial + temporal).
- **Como ler:** Quanto menor a sobreposição, maior a AUROC. A linha vertical é o limiar; escores do Ridge não são probabilidades e podem sair de [0, 1].
- **Limite:** Os mesmos 57 reais aparecem em todos os histogramas.
- **Arquivos:** `figuras/F12_distribuicao_escores.pdf`, `figuras/F12_distribuicao_escores.png`

## F13. Validação interna (desenvolvimento) × teste externo

- **O que mostra:** ΔAUROC por família: na validação interna (B3 − B1, exploratória) e no teste reservado (espacial + temporal − espacial).
- **Como ler:** O ganho temporal visto internamente (+0,04 a +0,06) não se reproduz no teste externo, onde o IC cobre zero.
- **Limite:** Protocolos e representações diferentes; a validação interna é de desenvolvimento e não pode ser resultado principal.
- **Arquivos:** `figuras/F13_interno_vs_externo.pdf`, `figuras/F13_interno_vs_externo.png`

## F14. Sensibilidade ao classificador: AUROC por fold (Emenda 2, pós-hoc)

- **O que mostra:** AUROC de cada classificador (Ridge, logística, Random Forest, boosting) nos braços espacial (painel superior) e espacial + temporal (inferior), por fold, com IC 95% por origem.
- **Como ler:** Compare pontos do mesmo fold e braço. Se os modelos concordam, a conclusão não depende do classificador. Se um modelo se destaca só no braço combinado, a informação temporal é explorada de forma não linear.
- **Limite:** Análise pós-hoc, descritiva. Não há modelo "vencedor": o Ridge segue como resultado principal. Os mesmos 57 reais reservados aparecem em todos os folds.
- **Arquivos:** `figuras/F14_sensibilidade_auroc.pdf`, `figuras/F14_sensibilidade_auroc.png`

## F15. Sensibilidade ao classificador: Δ de AUROC (combinado − espacial) por modelo

- **O que mostra:** Diferença de AUROC entre os braços nos mesmos vídeos, por classificador, na média das 3 famílias abertas e na média dos 4 comerciais.
- **Como ler:** À direita de zero favorece o braço com derivados temporais. O IC é percentil 95% por origem, condicional aos modelos ajustados.
- **Limite:** Descritivo, sem correção de multiplicidade. O IC do Ridge é o do endpoint primário e os demais são exploratórios.
- **Arquivos:** `figuras/F15_sensibilidade_delta.pdf`, `figuras/F15_sensibilidade_delta.png`

## F16. Codificação dos arquivos por grupo (Emenda 3, pós-hoc)

- **O que mostra:** Esquerda: bits por pixel (bpp) de cada vídeo por grupo (real e famílias geradoras), com a faixa de corte 0,07. Direita: taxa de quadros por grupo.
- **Como ler:** Se os grupos ocupam faixas diferentes, a codificação sozinha pode separar real e falso. Os falsos abertos concentram-se em bpp baixo; Wan 2.2 é todo 16 fps e Wan 2.6 todo 30 fps.
- **Limite:** Metadados do arquivo inteiro, não da janela de 4 s. Mostra disponibilidade de um atalho, não prova que o modelo o use.
- **Arquivos:** `figuras/F16_codificacao_por_grupo.pdf`, `figuras/F16_codificacao_por_grupo.png`

## F17. Controles só com metadados × braços (Emenda 3, pós-hoc)

- **O que mostra:** AUROC por fold de modelos que veem apenas metadados de codificação (todos; só compressão; só tempo) ao lado dos braços espacial e espacial + temporal.
- **Como ler:** Um controle de metadados próximo ou acima dos braços indica que a codificação é um atalho disponível. Um controle muito abaixo indica que os braços usam algo além disso.
- **Limite:** Não é causal: metadados não capturam tudo o que a compressão faz nos pixels. O controle definitivo é recodificar todos os vídeos (próximo passo).
- **Arquivos:** `figuras/F17_controle_metadados.pdf`, `figuras/F17_controle_metadados.png`

## F18. AUROC dos braços por faixa de codificação (Emenda 3, pós-hoc)

- **O que mostra:** AUROC dos braços (Ridge, Random Forest, boosting) por faixa de bpp e por classe de FPS, nos escores fora da dobra do treino (sem reservados nem comerciais). Estratos com menos de 10 vídeos por classe não são estimados.
- **Como ler:** Se o AUROC se mantém dentro de uma faixa de codificação semelhante, a separação não se explica só pela codificação. Se cai para perto de 0,5, o atalho explica boa parte.
- **Limite:** Descritivo. Estratos de reais com bpp baixo são pequenos. Faixas definidas antes da análise (Emenda 3).
- **Arquivos:** `figuras/F18_auroc_por_codificacao.pdf`, `figuras/F18_auroc_por_codificacao.png`

## F19. Diagrama de confiabilidade após calibração Platt (Emenda 3, pós-hoc)

- **O que mostra:** Probabilidade prevista × frequência observada de falsos nos reservados, braço combinado, calibrador ajustado só no treino. Uma linha por fold.
- **Como ler:** Próximo da diagonal = bem calibrado. Linhas abaixo da diagonal = probabilidade superestimada.
- **Limite:** Calibração balanceada ignora a mudança de prevalência entre treino e teste. Calibrar não muda a AUROC nem resolve o deslocamento do limiar entre geradores.
- **Arquivos:** `figuras/F19_confiabilidade_platt.pdf`, `figuras/F19_confiabilidade_platt.png`

## F2. Desenho do protocolo (contrato por fold)

- **O que mostra:** Quem treina e quem é pontuado em cada um dos 7 folds; os 57 reais reservados são os mesmos em todos.
- **Como ler:** Azul = ajusta o modelo; laranja = só recebe escore; cinza = excluído. Em fold aberto o treino tem os falsos das outras duas famílias abertas; em fold comercial, de todas as três.
- **Limite:** Não são 7 testes independentes: os reais reservados se repetem.
- **Arquivos:** `figuras/F2_protocolo.pdf`, `figuras/F2_protocolo.png`

## F20. Ensemble final × membros: AUROC por fold (Emenda 4, pós-hoc)

- **O que mostra:** AUROC do ensemble (média das probabilidades calibradas de Ridge, Random Forest e boosting) e de cada membro, braço combinado, nos 7 folds.
- **Como ler:** Compare as barras do mesmo fold. O ensemble só ajuda se ficar acima do melhor membro; ficar entre os membros indica apenas média.
- **Limite:** Pós-hoc, descritivo, sem IC. O ensemble herda a dependência de codificação (Emenda 3): cai nos folds de 16 e 30 fps (Wan 2.2 e Wan 2.6).
- **Arquivos:** `figuras/F20_ensemble_final.pdf`, `figuras/F20_ensemble_final.png`

## F3. Regiões do MediaPipe em um quadro (exemplo)

- **O que mostra:** Sobreposição das regiões em um quadro (`visualize_regions.py`).
- **Como ler:** Cada caixa é uma região (rosto, olhos, boca…).
- **Limite:** Um exemplo; para falhas, ver data/reports/df26_freeze_audit/audit/case_*.png.
- **Arquivos:** `figuras/F3_regioes_mediapipe_exemplo.png`

## F4. Painel forense de um quadro (RGB, Sobel, |Laplaciano|, LBP, resíduo, FFT, diferença entre quadros)

- **O que mostra:** Operadores forenses aplicados ao mesmo par real/falso (copiados da EDA, `eda/forensic_panels.py`).
- **Como ler:** Mostra o que cada operador enxerga no quadro.
- **Limite:** Ilustrativo: não é mapa de atribuição nem prova de síntese.
- **Arquivos:** `figuras/F4_painel_forense_HunyuanVideo_1.5.png`, `figuras/F4_painel_forense_LTX_2.3.png`, `figuras/F4_painel_forense_Wan_2.2.png`

## F5. AUROC por fold e braço, com IC 95% por origem

- **O que mostra:** AUROC do braço espacial, do espacial + temporal e do controle Q em cada família avaliada, nos reais e falsos reservados.
- **Como ler:** Linha tracejada em 0,5 = acaso. Barras = IC percentil 95% (1.000 reamostragens de origens), condicional aos modelos ajustados.
- **Limite:** Os 57 reais se repetem em todos os folds; as famílias comerciais são avaliação secundária e descritiva.
- **Arquivos:** `figuras/F5_auroc_por_fold.pdf`, `figuras/F5_auroc_por_fold.png`

## F6. Contraste primário: ΔAUROC (espacial + temporal) − espacial

- **O que mostra:** Diferença de AUROC nos mesmos vídeos, por família aberta, e a média das três (endpoint confirmatório).
- **Como ler:** À direita de zero favorece os derivados temporais. O IC da média (−0,043 a +0,055) contém zero: resultado inconclusivo, não prova de ausência de efeito.
- **Limite:** IC por família é descritivo (mesmas reamostragens do primário); o confirmatório é só a média.
- **Arquivos:** `figuras/F6_contraste_primario.pdf`, `figuras/F6_contraste_primario.png`

## F7. Curvas ROC por fold e ponto operacional

- **O que mostra:** ROC dos braços espacial e espacial + temporal em cada fold; o marcador mostra o ponto obtido com o limiar T-Youden definido no treino.
- **Como ler:** Mais perto do canto superior esquerdo é melhor. A área sombreada (FPR ≤ 0,10) é a que o pAUC resume. O marcador fora da curva ideal mostra o custo de transferir o limiar.
- **Limite:** Resolução em FPR de 1/57; o limiar vem do treino e não é "operacional".
- **Arquivos:** `figuras/F7_curvas_roc.pdf`, `figuras/F7_curvas_roc.png`

## F8. Matrizes de confusão por fold

- **O que mostra:** Contagens VP/FP/VN/FN com o limiar T-Youden do treino, para os braços espacial e espacial + temporal.
- **Como ler:** Linhas = classe verdadeira; colunas = decisão. Percentuais por linha (TNR e TPR na diagonal).
- **Limite:** Não somar entre folds: os mesmos 57 reais aparecem em todos.
- **Arquivos:** `figuras/F8_matrizes_confusao.pdf`, `figuras/F8_matrizes_confusao.png`

## F9. Deslocamento de limiar: TPR e TNR por fold

- **O que mostra:** Taxa de acerto de falsos (TPR) e de reais (TNR) com o limiar fixado no treino, por fold; losango = AUROC do mesmo fold.
- **Como ler:** TNR cai pouco, mas o TPR cai muito nos comerciais: o limiar das famílias abertas não se transfere. A AUROC sozinha não mostra isso.
- **Limite:** Queda de TPR mede deslocamento de domínio, não erro do classificador.
- **Arquivos:** `figuras/F9_deslocamento_limiar.pdf`, `figuras/F9_deslocamento_limiar.png`

## T10_sensibilidade_macro. Sensibilidade ao classificador: AUROC macro por grupo e braço (pós-hoc)

- **O que mostra:** Tabela (CSV, Markdown e LaTeX).
- **Como ler:** Macro = média não ponderada dos folds do grupo. IC percentil 95% por origem. Ridge é o resultado principal.
- **Arquivos:** `tabelas/T10_sensibilidade_macro.csv`, `tabelas/T10_sensibilidade_macro.md`, `tabelas/T10_sensibilidade_macro.tex`

## T11_sensibilidade_por_fold. Sensibilidade ao classificador: AUROC e ponto de operação T-Youden por fold

- **O que mostra:** Tabela (CSV, Markdown e LaTeX).
- **Como ler:** TPR/TNR sob o limiar T-Youden do treino. AUROC alto com TPR/TNR desequilibrados indica deslocamento de limiar.
- **Arquivos:** `tabelas/T11_sensibilidade_por_fold.csv`, `tabelas/T11_sensibilidade_por_fold.md`, `tabelas/T11_sensibilidade_por_fold.tex`

## T12_hiperparametros. Hiperparâmetros escolhidos na validação interna por origem (folds abertos)

- **O que mostra:** Tabela (CSV, Markdown e LaTeX).
- **Como ler:** Escolha só com dados de treino. O AUROC OOF do treino é otimista por ter sido usado na seleção.
- **Arquivos:** `tabelas/T12_hiperparametros.csv`, `tabelas/T12_hiperparametros.md`, `tabelas/T12_hiperparametros.tex`

## T13_codificacao_por_grupo. Codificação dos arquivos por grupo (metadados do arquivo, ffprobe)

- **O que mostra:** Tabela (CSV, Markdown e LaTeX).
- **Como ler:** Todos os vídeos são H.264 1280×720. bpp = taxa de bits / (largura × altura × fps).
- **Arquivos:** `tabelas/T13_codificacao_por_grupo.csv`, `tabelas/T13_codificacao_por_grupo.md`, `tabelas/T13_codificacao_por_grupo.tex`

## T14_controle_metadados. AUROC de controles só com metadados × braços (pós-hoc)

- **O que mostra:** Tabela (CSV, Markdown e LaTeX).
- **Como ler:** Controles não usam nenhum descritor de sinal. IC percentil 95% por origem.
- **Arquivos:** `tabelas/T14_controle_metadados.csv`, `tabelas/T14_controle_metadados.md`, `tabelas/T14_controle_metadados.tex`

## T15_auroc_por_codificacao. AUROC dos braços por faixa de codificação (pós-hoc)

- **O que mostra:** Tabela (CSV, Markdown e LaTeX).
- **Como ler:** NA = menos de 10 vídeos em alguma classe. Base "Treino (OOF)": escores fora da dobra, sem reservados.
- **Arquivos:** `tabelas/T15_auroc_por_codificacao.csv`, `tabelas/T15_auroc_por_codificacao.md`, `tabelas/T15_auroc_por_codificacao.tex`

## T16_calibracao. Calibração dos escores do braço combinado (calibrador ajustado só no treino; pós-hoc)

- **O que mostra:** Tabela (CSV, Markdown e LaTeX).
- **Como ler:** Platt mantém a AUROC; a isotônica pode criar empates. TPR/TNR no corte fixo p = 0,5.
- **Arquivos:** `tabelas/T16_calibracao.csv`, `tabelas/T16_calibracao.md`, `tabelas/T16_calibracao.tex`

## T17_ensemble_final. Ensemble final e membros nos 7 folds (braço combinado; pós-hoc)

- **O que mostra:** Tabela (CSV, Markdown e LaTeX).
- **Como ler:** Cada membro é calibrado por Platt no OOF do treino do fold; o ensemble é a média das probabilidades. Médias simples dos folds.
- **Arquivos:** `tabelas/T17_ensemble_final.csv`, `tabelas/T17_ensemble_final.md`, `tabelas/T17_ensemble_final.tex`

## T1_composicao. Composição por fold: vídeos por partição e classe

- **O que mostra:** Tabela (CSV, Markdown e LaTeX).
- **Como ler:** train = ajusta; inference = teste reservado; excluded = fora (comerciais de desenvolvimento e vídeos não usados).
- **Arquivos:** `tabelas/T1_composicao.csv`, `tabelas/T1_composicao.md`, `tabelas/T1_composicao.tex`

## T2_contrato_fold. Contrato por fold

- **O que mostra:** Tabela (CSV, Markdown e LaTeX).
- **Como ler:** Define quem treina e quem é pontuado.
- **Arquivos:** `tabelas/T2_contrato_fold.csv`, `tabelas/T2_contrato_fold.md`, `tabelas/T2_contrato_fold.tex`

## T3_catalogo_sinais. Atributos por família de sinal (inventário atual)

- **O que mostra:** Tabela (CSV, Markdown e LaTeX).
- **Como ler:** Soma = 609 atributos (285 espaciais + 324 temporais) por tipo regional.
- **Arquivos:** `tabelas/T3_catalogo_sinais.csv`, `tabelas/T3_catalogo_sinais.md`, `tabelas/T3_catalogo_sinais.tex`

## T4_parametros. Parâmetros congelados do método

- **O que mostra:** Tabela (CSV, Markdown e LaTeX).
- **Como ler:** Fonte: methodology/protocol.json.
- **Arquivos:** `tabelas/T4_parametros.csv`, `tabelas/T4_parametros.md`, `tabelas/T4_parametros.tex`

## T5_auroc_por_fold. AUROC por fold e braço (reservado)

- **O que mostra:** Tabela (CSV, Markdown e LaTeX).
- **Como ler:** IC percentil 95% por origem, condicional aos modelos.
- **Arquivos:** `tabelas/T5_auroc_por_fold.csv`, `tabelas/T5_auroc_por_fold.md`, `tabelas/T5_auroc_por_fold.tex`

## T5b_contraste_primario. Contraste primário por família e média

- **O que mostra:** Tabela (CSV, Markdown e LaTeX).
- **Como ler:** O confirmatório é só a média; IC por família é descritivo.
- **Arquivos:** `tabelas/T5b_contraste_primario.csv`, `tabelas/T5b_contraste_primario.md`, `tabelas/T5b_contraste_primario.tex`

## T6_metricas_limiar. Métricas de limiar (T-Youden do treino) e sem limiar, por fold

- **O que mostra:** Tabela (CSV, Markdown e LaTeX).
- **Como ler:** Limiar fixado no treino; EER e pAUC não dependem dele.
- **Arquivos:** `tabelas/T6_metricas_limiar.csv`, `tabelas/T6_metricas_limiar.md`, `tabelas/T6_metricas_limiar.tex`

## T7_escopo. Escopo real do trabalho

- **O que mostra:** Tabela (CSV, Markdown e LaTeX).
- **Como ler:** Separa o que foi feito do que fica como limitação.
- **Arquivos:** `tabelas/T7_escopo.csv`, `tabelas/T7_escopo.md`, `tabelas/T7_escopo.tex`

## T8_comerciais. Geradores comerciais (avaliação secundária e descritiva)

- **O que mostra:** Tabela (CSV, Markdown e LaTeX).
- **Como ler:** Limiar vem do treino com famílias abertas; TNR é igual entre comerciais por usar os mesmos 57 reais.
- **Arquivos:** `tabelas/T8_comerciais.csv`, `tabelas/T8_comerciais.md`, `tabelas/T8_comerciais.tex`

## T9_cobertura. Cobertura de regiões (% de vídeos) por grupo

- **O que mostra:** Tabela (CSV, Markdown e LaTeX).
- **Como ler:** n = vídeos do grupo.
- **Arquivos:** `tabelas/T9_cobertura.csv`, `tabelas/T9_cobertura.md`, `tabelas/T9_cobertura.tex`

## V1. Par real × falso com as métricas do método (um por família aberta)

- **O que mostra:** Quadros amostrados do vídeo real e do falso da mesma origem reservada, com rosto/olhos/boca; série temporal de dois descritores, a mediana espacial, as derivadas |d1| e sua mediana (resumo temporal) e os escores finais com o limiar.
- **Como ler:** Mediana espacial = resumo do braço espacial. Mediana de |d1| = resumo temporal (variação do descritor por segundo, não velocidade física). Os escores são do Ridge treinado sem a família; acima do limiar = decisão "falso".
- **Limite:** O par é escolhido por regra cega ao resultado (menor hash SHA-256 da origem entre os reservados com rosto), não por desempenho: pode mostrar erro. Exemplo ilustrativo, não prova de causalidade.
- **Arquivos:** `figuras/V1_par_HunyuanVideo_1.5.pdf`, `figuras/V1_par_HunyuanVideo_1.5.png`, `figuras/V1_par_LTX_2.3.pdf`, `figuras/V1_par_LTX_2.3.png`, `figuras/V1_par_Wan_2.2.pdf`, `figuras/V1_par_Wan_2.2.png`
