# Piloto de inventario e representacao regional

> **Status em 01/12/2026: documento histórico.** O método foi congelado (`595b587`), pontuado em 01/12/2026 e complementado pelas Emendas 1 e 2. O texto abaixo preserva o que era verdade na data em que foi escrito; afirmações como "não congelado" ou "ainda não executado" valem só para essa data. **Fonte de verdade atual:** [consolidado_projeto.md](consolidado_projeto.md).

Status: prototipo de P2-P4, sem treinamento ou congelamento. A validacao cega
de P1 continua pendente. Este piloto usa somente os dois videos reais ja
processados em `data/df26/method_temporal_gate_pilot/` e nao abre o teste
reservado, os comerciais ou os arquivos privados do pacote de anotacao.

## P2. Checagem do inventario

`signal_audit.csv` complementa o [inventario de sinais](inventario_sinais_atual.csv)
com presenca em cada Silver, presenca na Gold e contagens finitas por tipo de
regiao. A unidade do canal operacional e a da formula referenciada no
inventario: `face` indica alvo (mascara ou recorte, conforme o operador);
`border` indica borda local do alvo e `background` indica contexto. Na linha
de fundo, o alvo e a mascara de fundo e seu contexto pode ser o complemento.
Logo, `photo_face_l_mean` numa linha de olhos nao e uma estatistica do rosto
inteiro. O tipo anatomico vem de `region_type`, nao do nome do atributo.

- Os 609 atributos de Gold (285 espaciais e 324 resumos de derivadas) existem
  no esquema; os descritores brutos correspondentes existem na Silver.
  Os resumos temporais em si nao sao colunas brutas da Silver.
- No fundo, 561 atributos de Gold tiveram ao menos um valor finito entre os
  dois videos. Essa contagem nao garante cobertura por video.
- `context_contrasts.csv` identifica 855 colunas Silver pelos prefixos
  `face_bg_`, `face_border_`, `border_bg_`, `face_background_` e
  `border_background_`. Nenhuma dessas colunas brutas consta no inventario
  atual de Gold. Nao as adicionar em bloco. Rosto/fundo fotometrico pode ser
  redundante com o contraste contextual da linha facial, mas nao e por
  definicao identico: o contexto pode excluir pixels do alvo; a nova relacao
  usa a mascara global da linha de fundo. A redundancia estatistica fica
  para a coorte de desenvolvimento.

## P3. Visao regional

`regional_view.parquet` tem 10 linhas: uma por video e tipo observado.
Os atributos sao selecionados pelo inventario e resumidos por mediana entre
tracks do mesmo tipo. NaN e valores nao finitos nao viram zero; ausencia de
um tipo nao fabrica uma linha. `n_tracks` e diagnostico. A Gold por track
continua intacta; a visao nao carrega rotulos, origem ou gerador. `video_id`
e `region_type` sao chaves, nao atributos numericos para o modelo.

## P4. Relacoes sincronizadas

| Par | Descritor bruto | Operador no frame | Unidade |
| --- | --- | --- | --- |
| Olhos / boca | variancia da resposta assinada do Laplaciano 3x3, calculado no cinza do frame e amostrado na mascara-alvo | modulo da diferenca | quadrado da resposta sobre cinza de 8 bits |
| Rosto / corpo | media de L no Lab de 8 bits da mascara-alvo | rosto menos corpo | unidades codificadas de L |
| Rosto / fundo | mesmo L medio | rosto menos fundo | unidades codificadas de L |

Comparam-se somente valores finitos do mesmo frame e mesmo track quando o
segundo alvo pertence a uma pessoa. O fundo e global e compartilhado por
tracks no mesmo frame. Exige-se malha nas partes faciais e segmentador no
corpo/fundo, sem comparar caixas de fallback com essas mascaras. A associacao
de corpo permanece geometrica, nao segmentacao por instancia. Escala,
pose, desfoque, conteudo e sobreposicao de mascaras podem afetar os sinais.
Os resumos nao sao testes fisicos de autenticidade.

`paired_relations.parquet` guarda a mediana **das diferencas pareadas** por
video, par e track, com numero de pares e cobertura sobre os 20 frames
planejados. Menos de seis pares gera nulo com motivo; seis e um limite
operacional provisório, nao otimizado. No piloto houve seis linhas: tres com
20 pares no primeiro video e tres com apenas um par no segundo. Nesse
segundo video, 19 observacoes faciais usaram o detector sem malha e olhos e
boca so foram extraidos em um frame. Nao ha evidencia de ganho preditivo.

## Reproducao e proxima decisao

```bash
.venv/bin/python -m src.research.regional_pilot
.venv/bin/python -m pytest -q tests/research/test_regional_prototype.py
```

Saidas em `data/reports/method_freeze/regional_prototype/`; `summary.json`
registra hashes das entradas, protocolo e codigo. O piloto nao reabre videos
nem sobrescreve Silver/Gold. A suite completa passou com 92 testes.

Antes de fechar P2-P4, medir cobertura e redundancia em desenvolvimento
com reais e falsos elegiveis, incluindo perfis e casos sem malha. Nao mudar
limiares para acomodar os dois videos. A P5 ainda precisa da fusao OOF com
separacao por origem e de testes de ausencia regional; nenhum classificador
foi treinado nesta entrega. Nenhuma mudanca no artigo.
