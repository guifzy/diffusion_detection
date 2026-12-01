# Emenda 6 (pós-hoc): segundo piloto de recodificação, com taxa de bits fixa

**Status: REGISTRADA antes de qualquer recodificação ou análise do piloto 2.** Pós-hoc como as emendas 2 a 5; não altera `methodology/protocol.json`, o Ridge primário, as partições nem a amostra. Decisão do autor em 01/12/2026 após o resultado da Emenda 5.

## 1. Por que
O piloto da Emenda 5 (5 s, 24 fps, CRF 18) manteve o sinal visual (AUROC agrupado recodificado: Ridge 0,772 [0,694; 0,837], boosting 0,775 [0,697; 0,843]; queda de 0,036 e 0,085), mas **falhou no critério pré-registrado por pouco** (limites inferiores abaixo de 0,70) e o controle de metadados só caiu de 0,841 para 0,672 [0,594; 0,750], não para perto de 0,5. Com CRF a taxa de bits varia com o conteúdo, então um resíduo de compressão (taxa de bits, tamanho, bits por pixel) permanece. Esta emenda troca o CRF por taxa de bits constante para testar se o resíduo some **sem** perda maior do sinal visual.

## 2. Padrão de recodificação (fixo; única diferença para a Emenda 5)
Primeiros 5 s, 24 fps (`fps=24`), sem áudio, 1280×720, H.264 `libx264` perfil high, preset medium, yuv420p, GOP 48, 2 quadros B, **2 Mbps CBR** (`-b:v/-minrate/-maxrate 2000k`, `-bufsize 2000k`, `nal-hrd=cbr`, que preenche com bits de enchimento). 2 Mbps ≈ 0,090 bits/pixel a 24 fps, entre as medianas dos falsos abertos (0,04) e dos reais (0,14). Mesmo comando para todos os vídeos. Execução: `RECODE_VARIANT=v2 .venv-sensitivity/bin/python -m methodology.recode_pilot recode|extract|analyze`; saídas em `data/df26/recode_pilot_v2/`.

## 3. Amostra e análises
Os mesmos 200 vídeos de `methodology/recode_pilot_sample.csv` (semente 26) e as mesmas análises A, B e C da Emenda 5 (mesmo código, só mudam o padrão e a pasta). Referência "original" idêntica à da Emenda 5, então a comparação é direta.

## 4. Critério de decisão (fixado antes)
O padrão de bitrate fixo é adotado para a recodificação completa se **todas** valerem:
1. **Controle C (metadados):** limite superior do IC 95% do AUROC recodificado **< 0,60**.
2. **Análise A:** limite inferior do IC do AUROC agrupado recodificado **> 0,70**, para Ridge e boosting.
3. **Queda** do AUROC agrupado frente ao original **≤ 0,10**, para Ridge e boosting.

Leituras fixadas: (a) 1 cumprido e 2 ou 3 não: o atalho foi removido e o sinal visual cai; relatar que parte do AUROC original era atalho; não recodificar tudo sem reflexão. (b) 1 não cumprido: sobra atalho além da compressão (duração, estrutura de GOP, perfil); investigar antes. (c) Todos cumpridos: recodificar os 2.691 vídeos (~9 h) e retreinar.

## 5. Limites
Amostra pequena (60 reais, 20 por gerador); ICs largos; um único bitrate testado (2 Mbps) e uma sensibilidade a ele não explorada; o CBR com preenchimento torna o arquivo quase idêntico em tamanho, o que remove também informação de compressão que poderia ser parte legítima do sinal; não substitui a reavaliação nos 7 folds com os 2.691 vídeos.
