# P6: comparação prospectiva de desenvolvimento

> **Status em 01/12/2026: documento histórico.** O método foi congelado (`595b587`), pontuado em 01/12/2026 e complementado pelas Emendas 1 e 2. O texto abaixo preserva o que era verdade na data em que foi escrito; afirmações como "não congelado" ou "ainda não executado" valem só para essa data. **Fonte de verdade atual:** [consolidado_projeto.md](consolidado_projeto.md).

Especificação local anterior à extração desta coorte; não é registro externo nem benchmark final.

- Treino: nove pares do piloto anterior. Avaliação: mais uma rodada determinística
  (três origens novas, uma por cenário, seis vídeos). Manter a semente e o seletor do piloto,
  excluindo as nove origens, o pacote humano, a reserva e os geradores comerciais.
  Não substituir vídeos por cobertura, qualidade visual ou resultado. Falha de extração
  bloqueia a execução e deve ser reportada, sem sorteio adicional.
- Para cada par novo, remover do treino os pares completos cuja família geradora
  coincide com a avaliada. Não usar os pares novos em ajuste ou imputação.
- Primário: A (mediana entre tipos de região) contra B (colunas por tipo);
  mesmo ridge, descritores, pré-processamento ajustado no treino e parâmetros do piloto.
  Q (apenas disponibilidade) é controle descritivo. Especialistas e contrastes são
  comparações secundárias do piloto anterior, não critérios de seleção nesta rodada.
- Escore falso maior que real vale 1, empate até 1e-12 vale 0,5; inversão vale 0.
  Reportar cada par, abstenções, cobertura e diferença média B menos A no suporte comum.
  Se ambos pontuarem todos os pares, diferença positiva favorece B para nova validação,
  negativa favorece A, zero é inconclusivo. Cobertura incompleta torna a decisão inconclusiva.
  Não definir limiar de classificação, não interpretar como AUC nem como teste de superioridade.
- A rodada é pequena e mede novidade da origem e da família em conjunto.
  Não combinar seus números com os nove pares anteriores nem congelar o método apenas por ela.
- Execução: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m src.research.regional_followup`.
  Saídas locais: `data/df26/regional_followup_v1/`. Nenhuma escrita na Gold histórica.
