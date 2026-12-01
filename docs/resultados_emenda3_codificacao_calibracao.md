# Resultados da Emenda 3: controle de codificação e calibração (pós-hoc)

Emenda: `docs/emenda_controle_codificacao_calibracao.md` (registrada em `a50ac06` antes da execução; correção de uma linha de verificação em `3787042`, sem efeito sobre os resultados). Execução única em 01/12/2026, ambiente `.venv-sensitivity`. Saída imutável em `data/df26/release_candidate/595b587…/encoding_calibration/`. Figuras F16 a F19 e tabelas T13 a T16 em `docs/figuras_resultados/`.

**Rótulo obrigatório: controle pós-hoc.** O Ridge segue como resultado principal; nada foi escolhido por desempenho nos reservados.

## 1. Verificação

Os escores recalculados do Ridge reproduzem `results/predictions.csv` (diferença máxima 6e-14) e as AUROC recalculadas de Random Forest e boosting reproduzem `model_sensitivity/metrics.csv` (diferença máxima 6,6e-14; 30 verificações). A análise é fiel ao que já foi publicado.

## 2. O que a codificação mostra (A; F16, T13)

- Todos os 2.067 vídeos são H.264 1280×720. Variam FPS, duração, número de quadros e taxa de bits.
- **Duração e número de quadros são fixos por gerador.** Hunyuan, LTX e Kling: 5,042 s (121 quadros a 24 fps; um único vídeo Hunyuan a 16 fps com 81 quadros). Wan 2.2: 5,062 s (81 quadros a 16 fps). Grok: 6,042 s. Wan 2.6: 5,000 s (150 quadros a 30 fps). Veo: 4,0 a 6,0 s. **Reais: 5,000 a 5,015 s.**
- **Bits por pixel (mediana):** falsos abertos 0,041 a 0,044; reais 0,136; comerciais 0,110 (Grok), 0,125 (Veo), 0,142 (Wan 2.6), 0,214 (Kling). Cerca de 92% dos falsos abertos ficam abaixo de 0,07 e cerca de 85% dos reais ficam acima.
- **Taxa de quadros:** Wan 2.2 é 100% a 16 fps; Wan 2.6, 100% a 30 fps; os demais falsos, a 24 fps. Os reais: 24 fps (23%), 25 fps (40%), 30 fps (36%), 50 fps (1 vídeo).

## 3. Controles só com metadados (B; F17, T14)

Modelos que **não veem nenhum descritor de sinal**, só metadados do arquivo, nos mesmos 7 folds:

| Controle | Abertas (macro) | Comerciais (macro) |
|---|---:|---:|
| Todos os metadados, Ridge | **1,000** | 0,492 |
| Todos os metadados, Random Forest | **1,000** | 0,887 |
| Todos os metadados, boosting | **1,000** | 0,753 |
| Só tempo (FPS, duração, nº de quadros), Ridge | **1,000** | 0,506 |
| Só compressão (taxa de bits, tamanho, bpp), Ridge | 0,947 [0,911; 0,978] | 0,363 |
| Braço espacial (Ridge, referência) | 0,843 | 0,696 |
| Braço combinado (Ridge, referência) | 0,851 | 0,769 |

Leituras:

1. **Nas famílias abertas, o arquivo sozinho separa real e falso perfeitamente** (AUROC 1,000 nos três folds), e só a compressão chega a 0,95. É **maior que qualquer braço de sinais**. A causa mais direta é a duração fixa por gerador (5,042 e 5,062 s contra 5,000 a 5,015 s dos reais) e o número de quadros, um **artefato de construção do dataset**, não um sinal forense.
2. **Nos comerciais o atalho se inverte ou se perde.** Veo (AUROC 0,023 no controle de tempo) e Wan 2.6 (0,000) saem **invertidos**: Wan 2.6 tem duração 5,000 s, igual à dos reais, e o modelo de metadados o chama de "real". O controle de metadados não generaliza para eles, como era de se esperar de um atalho específico dos geradores abertos.
3. **Isso não prova que os braços usam o atalho.** Os braços recebem descritores de 20 quadros amostrados, não a duração. Mas a prova de que *não* usam não existe: o controle mostra apenas que o atalho **existe e é perfeito** no teste aberto.

## 4. Os braços dentro de codificação semelhante (C; F18, T15)

Escores fora da dobra (OOF) do treino comum dos folds comerciais (214 reais de desenvolvimento e 1.284 falsos abertos; nenhum reservado nem comercial):

| Estrato (reais / falsos) | Ridge esp. | Ridge comb. | RF comb. | Boosting comb. |
|---|---:|---:|---:|---:|
| bpp < 0,07 (29 / 1.181) | 0,928 | 0,955 | 0,997 | 0,999 |
| bpp 0,07 a 0,15 (92 / 99) | 0,926 | 0,939 | 0,984 | 0,991 |
| 24 fps (43 / 855) | 0,889 | 0,894 | 0,935 | 0,974 |

- **Os braços continuam separando real e falso quando a taxa de bits por pixel ou o FPS são parecidos.** Isto é evidência **parcial** contra a explicação só por bpp ou só por FPS. O estrato bpp < 0,07 tem só 29 reais, mas inclui o regime em que a compressão seria o atalho mais forte.
- **Limite:** a duração e o número de quadros (atalho perfeito da seção 3) continuam confundidos com a classe dentro desses estratos, porque os falsos abertos têm todos a mesma duração. Estratos por duração não são estimáveis (quase não há sobreposição entre reais e falsos).
- Estratos `bpp ≥ 0,15`, `fps = 16` e `fps ≥ 25` não são estimáveis no treino (menos de 10 vídeos em uma classe) e foram marcados como NA.
- **Reservados** (T15): nos 4 comerciais, em 24 fps (80 reais, 128 falsos), o braço espacial cai para 0,51 (boosting) a 0,63 (Ridge) e o combinado fica em 0,61 (Ridge), 0,84 (RF) e 0,88 (boosting). Ou seja, **a parte temporal carrega a separação em 24 fps**. Em ≥ 25 fps (Wan 2.6) o espacial chega a 0,84 (Ridge) a 0,92 (RF) e o combinado não melhora (boosting 0,72; RF 0,79; Ridge 0,83).

## 5. O padrão por gerador do boosting (hipótese da Emenda 2)

O boosting combinado vai bem em Hunyuan, LTX, Grok, Kling e Veo (AUROC 0,95 a 0,98) e mal em Wan 2.2 (0,855) e Wan 2.6 (0,627). **Todos os geradores que vão bem são 24 fps, como os falsos do treino (Hunyuan e LTX); os dois que vão mal são 16 e 30 fps.** Na calibração, o boosting prevê probabilidade média de falso de 0,047 no Wan 2.2 e de 0,031 no Wan 2.6, contra prevalências de 0,667 e 0,424: trata quase tudo como real. É **consistente com** a hipótese de que o ganho do boosting dependa da semelhança de codificação com os geradores do treino. **Não é prova**: em 24 fps o boosting ainda separa reais e falsos nos reservados (0,88 nos comerciais).

## 6. Calibração (D; F19, T16)

Calibrador (Platt ou isotônica) ajustado só nos escores OOF do treino; avaliação nos reservados.

- **Ridge combinado.** Brier 0,145 a 0,286 e ECE 0,07 a 0,24. A probabilidade média prevista fica abaixo da prevalência de falsos em quase todos os folds (por exemplo Grok 0,265 contra 0,430; Hunyuan 0,453 contra 0,667), em parte por mudança de prevalência entre treino (classes balanceadas) e teste. O diagrama de confiabilidade (F19) é monótono, mas **subestima os falsos**. Com p ≥ 0,5, o TPR nos comerciais é 0,26 (Grok), 0,36 (Kling), 0,74 (Veo) e 0,60 (Wan 2.6).
- **Boosting combinado.** Muito melhor nos folds de 24 fps (Brier 0,06 a 0,10; ECE 0,075 a 0,12; TPR 0,76 a 0,93 e TNR 0,93 a 0,97 em p = 0,5), mas **colapsa** no Wan 2.2 (Brier 0,65; TPR 0,009) e no Wan 2.6 (Brier 0,43; TPR 0,024).
- **Calibrar converte o escore em probabilidade, mas não resolve a transferência.** O problema do limiar entre geradores é um **deslocamento da distribuição dos escores**, não uma remapeação monótona: a calibração ajustada no treino não corrige o Wan 2.2 nem o Wan 2.6. A AUROC com Platt é idêntica à do escore bruto (verificado).

## 7. Conclusões e cuidados

1. **O controle de codificação encontrou uma ameaça séria à validade.** Metadados do arquivo (duração, número de quadros, FPS) separam perfeitamente os falsos abertos dos reais. Isto é um fato sobre o dataset e vale para qualquer detector treinado nele.
2. **Os resultados anteriores continuam válidos como medidas, mas a interpretação muda.** O AUROC 0,81 a 0,86 dos braços **não pode ser atribuído, sem ressalva, ao sinal do gerador**. Há evidência parcial a favor de que os braços não dependem só de bpp ou FPS (seção 4) e nenhuma evidência de que não dependem de duração e número de quadros, que são o atalho perfeito.
3. **O padrão por gerador do boosting é consistente com dependência de codificação** (seção 5), reforçando que não se deve tratar o boosting como melhor modelo.
4. **O controle definitivo continua pendente:** recodificar todos os vídeos para parâmetros comuns (duração, FPS e taxa de bits), reextrair e refazer a avaliação. É a próxima etapa recomendada (~9 h de materialização), fora do escopo desta emenda.
5. Limites: metadados do arquivo inteiro, não da janela de 4 s (a janela de 20 amostras vem dos primeiros 4 s); mesmos 57 reais em todos os folds; estratos de reais pequenos; calibração balanceada ignora a prevalência do teste. Análise descritiva, pós-hoc.

## 8. Uso nos slides e no artigo

- **Slides:** uma lâmina de "controle de codificação" (F16 e F17), uma de "dentro da mesma codificação" (F18) e uma de calibração (F19, T16). A conclusão do trabalho deve incluir a ameaça de codificação e o próximo passo de recodificação.
- **Artigo (após aprovação):** seção de Limitações e Discussão, e um parágrafo de Métodos para os controles. Afirmações permitidas e proibidas atualizadas em `consolidado_projeto.md` (13.5).
