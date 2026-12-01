# Emenda 4 (pós-hoc): ensemble final, modelo salvo e servido

**Status: REGISTRADA antes da avaliação.** Pós-hoc como as emendas 2 e 3: não altera `methodology/protocol.json`, o endpoint primário (Ridge), os braços, a janela nem as partições. Pedido do autor em 01/12/2026: um modelo final, possivelmente ensemble, salvo e servido para teste ao vivo.

## 1. Modelo

- **Entrada:** braço `combined` (3.045 colunas), extraído com o protocolo congelado.
- **Membros:** Ridge (λ=1, como no protocolo), Random Forest e boosting, com hiperparâmetros escolhidos pela regra da Emenda 2 (CV interna por origem).
- **Combinação:** média das probabilidades de "Fake", cada membro calibrado por Platt ajustado **só** nos escores fora da dobra (OOF) do treino (Emenda 3). Sem pesos ajustados, sem busca de combinação.
- **Rótulo:** p ≥ 0,5 só para demonstração. Não há limiar operacional validado.
- **Treino final:** todos os reais e os falsos de geradores abertos (Hunyuan, LTX, Wan 2.2). Comerciais não entram (avaliação apenas). Configuração em `methodology/final_model.yaml`; estágio DVC em `pipelines/final_model/dvc.yaml`.

## 2. Avaliação (lista fechada)

`python -m methodology.final_model evaluate`: o mesmo ensemble refeito em cada um dos 7 folds (treino do fold, calibrador no OOF do treino do fold, teste nos reservados). Reporta por fold AUROC, TPR/TNR em p = 0,5 e Brier do ensemble **e de cada membro**, nas mesmas linhas. É a única medida de generalização entre geradores: o AUROC interno do artefato final não a mede.

## 3. Regras e leitura

Nada é escolhido ou promovido pelo desempenho nos reservados. O Ridge segue como resultado principal; o ensemble é **pós-hoc**. Se o ensemble não superar claramente o Ridge, relata-se assim. Como o boosting depende de FPS e codificação (Emenda 3), o ensemble herda essa ameaça e **não resolve** o atalho de codificação.

## 4. Servidor

`serving/server.py` (biblioteca padrão): `GET /health`, `GET /model`, `POST /predict` com o vídeo no corpo. A resposta traz probabilidade do ensemble, de cada membro, FPS, duração, bits por pixel e um alerta quando o arquivo tem a codificação dos geradores abertos. Teste ao vivo é demonstração, não validação.

## 5. Limites

O artefato é treinado nos mesmos dados que o benchmark usou; o desempenho em vídeos novos não é conhecido. Vídeos que falham o pré-teste temporal (CFR, duração) são recusados, não pontuados. Recodificação controlada continua pendente e deve preceder qualquer afirmação forte.
