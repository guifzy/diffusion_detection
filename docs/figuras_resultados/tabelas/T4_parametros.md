**Parâmetros congelados do método**

| Parâmetro | Valor congelado |
|---|---|
| Janela e amostragem | 4.0 s, 20 observações a 5.0 Hz nominais, maior lado ≤ 640 px |
| Regiões | rosto, olhos, boca, corpo (máscara de pessoa ∩ associação geométrica) e fundo; MediaPipe pré-treinado |
| Resumo espacial | mediana dos valores finitos entre quadros |
| Resumo temporal | mediana do módulo de d1 e d2; suporte mínimo 6 derivadas; NaN sem suporte |
| Pré-processamento | cobertura ≥ 60%, mediana/IQR do treino, clip ±10 |
| Classificador | Ridge ponderado por classe, λ = 1, intercepto livre, escore não calibrado |
| Partição | origem = cenário/clipe; reserva 20%; dobras internas 3; semente 26 |
| Incerteza | IC percentil 95%, 1000 reamostragens de origens, semente 26 |
