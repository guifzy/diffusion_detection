# Piloto de desenvolvimento e fusao regional

> **Status em 01/12/2026: documento histórico.** O método foi congelado (`595b587`), pontuado em 01/12/2026 e complementado pelas Emendas 1 e 2. O texto abaixo preserva o que era verdade na data em que foi escrito; afirmações como "não congelado" ou "ainda não executado" valem só para essa data. **Fonte de verdade atual:** [consolidado_projeto.md](consolidado_projeto.md).

Data de inicio: 25 de novembro de 2026.
Escopo: ampliar P2-P4 em pequena escala e exercitar a P5, sem decidir a
arquitetura, abrir o teste reservado ou aprovar a politica regional.

## Amostra e produtos

A selecao deterministica escolhe tres origens, uma por cenario, com um video
real e um falso aberto por origem. Prefere familias de geradores ainda nao
selecionadas quando disponiveis; reducao da amostra e exclusoes nao sao feitas
por resultado preditivo. Exclui origens do pacote cego, origens reservadas e
videos comerciais ou inelegiveis. A amostra e de engenharia: nao representa a
populacao do DF26 nem permite estimativa confiavel de desempenho.

Cada par passa pelo comando de piloto ja limitado, com a mesma barreira
temporal e checkpoints por video. Os seis videos geram artefatos novos em
`data/df26/regional_development_v1/`. Artigo, pacote cego e bases completas
nao sao modificados.

## Fusao candidata

1. Para cada origem avaliada no smoke, separar seus videos do ajuste externo.
2. Dentro das origens restantes, ajustar cada especialista e seu
   pre-processador somente nas origens de treino interno. Gerar um escore
   regional fora do treino (*out-of-fold*, OOF) para cada video disponivel.
3. Ajustar um ridge balanceado sobre os escores OOF. Testar duas entradas:
   apenas escores e disponibilidade; ou escores, disponibilidade e as tres
   relacoes sincronizadas. A mediana agrega tracks da mesma relacao.
4. Reajustar especialistas nas origens de treino externo e prever a origem
   retida. Salvar e recarregar os modelos e verificar a igualdade dos escores.

O especialista exige as duas classes e ao menos um atributo retido. Nao ha
escore quando faltam observacoes validas nos atributos que ele utiliza.
A fusao registra disponibilidade: a imputacao neutra apos escala e aprendida
no treino e nao transforma regiao ausente em um escore zero. Se nao houver
evidencia em nenhum atributo de valor retido pela fusao, o resultado e
abstencao. Indicadores de disponibilidade podem criar atalhos e precisam
de controle proprio na comparacao futura. Os escores nao sao probabilidades.
Os rotulos, IDs, origens e nomes de geradores nao entram como descritores.

## Relatorios e reproducao

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m src.research.regional_development
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m src.research.regional_development_report
.venv/bin/python -m pytest -q tests/research/test_regional_fusion.py tests/research/test_regional_development_selection.py
```

O diretorio `report/` contem cobertura por bloco e descritor, suporte por
relacao/track, comparacao do delta rosto-fundo com o contraste contextual
existente nos mesmos frames, contagens de ajuste/inferencia e artefatos de
smoke. A comparacao contextual cobre apenas um descritor, nao todos os
contrastes. Nao calcular AUROC para escolher arquitetura com tres origens.

## Resultados observados

- Os seis videos passaram pela verificacao temporal e os tres pares passaram
  nos contratos da Gold. Cada tipo regional apresentou ao menos um atributo
  finito em todos os videos: 3/3 reais e 3/3 falsos em cada bloco.
- As tres relacoes atingiram suporte em todos os videos. A tabela por track
  contem 24 linhas: 18 com valor e seis abaixo do minimo de seis pares.
  Disponibilidade por video, portanto, nao implica disponibilidade em todos
  os tracks. Nao extrapolar isso para perfis ou oclusoes do DF26.
- Em seis comparacoes com suporte, o maior desvio por frame entre a nova
  diferenca rosto-fundo em L e o contraste contextual foi inferior a 0,05
  unidades codificadas de L. Ha forte indicio de redundancia neste piloto,
  nao igualdade por definicao ou conclusao sobre todos os sinais. Comparar
  as alternativas em coorte maior antes de incluir as duas juntas.
- A suite completa passou com 97 testes.
- No smoke, ambas as variantes produziram escores para 6/6 videos avaliados
  fora da origem de treino. Os seis artefatos de modelo (tres folds, duas
  variantes) reproduziram seus escores apos recarga. Isso testa o fluxo, nao
  a capacidade de distinguir as classes.

## Pendencias

- P1: avaliar o JSON humano e revalidar a politica, se necessario.
- P2-P4: medir suporte e redundancia em desenvolvimento maior antes de fixar
  pares e limiares.
- P5: integrar a candidata ao protocolo definitivo e ao comparador de
  arquiteturas. A fusao ja possui testes de ausencia, reproducao dos escores,
  impedimento de comerciais e isolamento de origens.
- P6-P7: comparar com pooling e colunas regionais, congelar e validar o fluxo
  completo. O teste final e a revisao do artigo continuam fora deste piloto.
