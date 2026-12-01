# Emenda 5 (pós-hoc): piloto de recodificação em 200 vídeos

**Status: REGISTRADA antes de qualquer extração ou análise.** Pós-hoc como as emendas 2 a 4; não altera `methodology/protocol.json`, o Ridge primário nem as partições. Pedido do autor em 01/12/2026: antes de recodificar os 2.691 vídeos (~9 h), verificar numa amostra de 200 se os descritores continuam discriminativos depois de padronizar FPS, duração e compressão.

## 1. Por que
A Emenda 3 mostrou que metadados do arquivo (duração, nº de quadros, FPS) separam os falsos abertos dos reais (AUROC 1,000). O teste do autor mostrou que vídeos de 30 fps são classificados como reais. Padronizar só na análise (experimento de 01/12/2026, parado) mudou os escores de forma desigual (reais a 30 e 25 fps subiram a 0,6 a 0,75). A forma correta é padronizar treino e teste. Este piloto pergunta se isso é viável **sem destruir o sinal**.

## 2. Padrão de recodificação (fixo)
Primeiros 5 s, 24 fps constantes (`fps=24`), H.264 (`libx264`, CRF 18, preset medium, yuv420p), sem áudio, resolução original (1280×720). Mesmo comando para todos os vídeos, reais e falsos.

## 3. Amostra (fixa, semente 26; arquivo `methodology/recode_pilot_sample.csv`)
200 vídeos entre os 2.067 elegíveis com extração original bem-sucedida: **60 reais** e **20 de cada um dos 7 geradores** (Hunyuan, LTX, Wan 2.2, Grok, Kling, Veo, Wan 2.6), sorteados por semente. Origens (`scenario/clip_id`) podem se repetir entre reais e falsos.

## 4. Análises (lista fechada; descritivas, sem valor-p)
Braço combinado (3.045 colunas); mesmos vídeos com descritores **originais** e **recodificados**; Ridge (λ=1) e boosting (seleção da Emenda 2).

- **A. CV agrupada por origem** (5 dobras, hash de `source_key`): AUROC Fake × Real agrupado, IC 95% por bootstrap de origens (1.000, semente 26); AUROC por gerador contra todos os reais; diferença pareada (recodificado − original) com IC.
- **B. Leave-one-generator-out:** para cada gerador g, teste = os 20 falsos de g + metade dos reais (por hash da origem); treino = falsos dos outros 6 geradores + a outra metade dos reais, **excluindo do treino toda origem presente no teste**. AUROC por gerador.
- **C. Controle de metadados:** Ridge só com metadados do arquivo (`meta_all` da Emenda 3) nos arquivos originais e nos recodificados, mesma CV de A.

## 5. Critério de decisão (fixado antes)
Segue discriminativo se, na análise A, o AUROC agrupado recodificado tiver **limite inferior do IC > 0,70** e a **queda em relação ao original for ≤ 0,10** (para o Ridge e para o boosting, separadamente). O controle C deve cair para perto de 0,5 nos arquivos recodificados; se não cair, a padronização não removeu o atalho de metadados e isso é relatado. Resultado contrário ao critério também é relatado e decide **não** recodificar tudo sem rever o padrão.

## 6. Limites
Amostra pequena (20 por gerador, 60 reais); ICs largos; um único padrão (CRF 18) testado; reais reaparecem na CV com origens distintas dos falsos só pelo agrupamento por origem. Recodificar também achata diferenças de compressão que podem ser parte do sinal: o piloto mede exatamente isso. Não substitui a reavaliação nos 7 folds com os 2.691 vídeos.
