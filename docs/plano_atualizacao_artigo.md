# Plano condicionado de catalogacao e atualizacao do artigo

> **Status em 01/12/2026: documento histórico.** O método foi congelado (`595b587`), pontuado em 01/12/2026 e complementado pelas Emendas 1 e 2. O texto abaixo preserva o que era verdade na data em que foi escrito; afirmações como "não congelado" ou "ainda não executado" valem só para essa data. **Fonte de verdade atual:** [consolidado_projeto.md](consolidado_projeto.md).

Data: 11 de novembro de 2026. **Nao autoriza alteracao do artigo.**

## Restricao expressa do autor

`artigo_estrutura_inicial.tex`, seu PDF e os componentes da figura permanecem
intactos. Este documento registra uma auditoria e um plano para discussao,
nao uma metodologia final nem uma proposta ja aprovada para incorporacao.
Mudancas no manuscrito exigem consulta e aprovacao especifica do autor.

Foram lidos o fonte e as 12 paginas do PDF existente. As observacoes abaixo
se referem a essa versao de trabalho, identificada no PDF como setembro de 2026.

## 1. Proximo passo concreto

Antes de ampliar a modelagem: validar independentemente as ROIs/IDs, quantificar
a perda por pose e escolher uma politica de recuperacao de perfis. A candidata
v2 ja evidencia perda de rosto real em 24 frames de um video; nao promover
essa politica apenas porque remove caixas espurias em outros exemplos.

Ordem recomendada, com criterio de saida:

1. **Checkpoint de pesquisa:** revisar e registrar no Git o estado de codigo,
   parametros e locks; preservar/push dos artefatos que precisarao ser
   restaurados. Ha mudancas locais ainda nao commitadas. Nenhum commit,
   checkout ou push foi realizado nesta auditoria documental.
2. **Observabilidade regional:** conjunto anotado de desenvolvimento e
   avaliacao separada; precision/recall por pose, oclusao e tamanho, metricas
   de tracking e qualidade das mascaras. Definir aceite antes do teste.
3. **Consolidacao tecnica:** promover uma politica regional validada para
   fluxo comum, mantendo ingestao por links e DF26 e distinguindo execucao
   operacional de experimentos de avaliacao. So remover codigo sem uso apos
   verificar referencias e testes; preservar baselines como evidencia.
4. **Reprocessamento controlado:** Silver afetada e Gold v2 completa em
   diretorios separados. Conciliar hashes, chaves, suporte, elegibilidade,
   versoes e custos. O piloto de tres videos nao substitui esta etapa.
5. **Validacao interna:** repetir EDA, controles regionais e temporais,
   independencia de fontes e comparacoes de modelos. Registrar tudo pelo
   protocolo que de fato produziu cada resultado.
6. **Congelamento:** fixar sinais, transformacoes, splits, estimando,
   classificador, hiperparametros, limiar e plano estatistico.
7. **Avaliacao externa:** LOGOS com reais e falsos e origens disjuntas;
   comerciais apenas na avaliacao final, sem ajuste. Declarar testes
   historicamente consultados em vez de chama-los de intocados.
8. **Redacao:** apresentar ao autor uma proposta de alteracoes por secao,
   acompanhada das formulas e artefatos; so aplicar apos aprovacao. Compilar
   o PDF apenas depois de aprovar o fonte. Nao antecipar resultados futuros.

## 2. O que precisa ser catalogado agora, fora do artigo

O [registro metodologico atual](registro_metodologico_atual.md) documenta
convencoes, familias de sinais, agregacoes, treino, AUC, bootstrap e retorno
a etapas anteriores. O [inventario de atributos](inventario_sinais_atual.csv)
enumera os 609 atributos da candidata robusta observada, sem confundi-los
com os controles ou afirmar que a selecao ja foi congelada.

Cada decisao deve registrar: codigo/funcoes, formula, parametros, denominador,
unidade de analise, significado, motivo operacional, limite de interpretacao,
artefato de execucao, versao e estado (executado, exploratorio ou planejado).
Justificativa retrospectiva descreve a motivacao, nao substitui pre-registro
nem torna uma escolha estatisticamente validada.

## 3. Divergencias a discutir antes de editar

| Local no artigo | Observacao verificada | Proposta futura, sujeita a aprovacao |
| --- | --- | --- |
| Secao 4.1, PDF p. 5 | Afirma que DF26/Gold/resultados e notebooks executados nao estavam disponiveis | Atualizar o estado e identificar a versao de cada execucao |
| Secao 4.3, PDF p. 7 | Diz 5 fps e ate 25 frames sem detalhar a reducao posterior dos indices | Explicitar cadencia nominal, limite e timestamps; nao afirmar FPS efetivo fixo |
| Secao 2.3 e figura, PDF pp. 4/6 | Regioes e contrastes apresentados conjuntamente | Distinguir mascaras reais, caixas legadas e a excecao FFT por recortes |
| Secao 2.4 e figura, PDF pp. 4/6 | Inclui autocorrelacao/espectro temporal sem distinguir representacoes | Separar Silver legado da candidata robusta, que seleciona somente d1/d2 |
| Secao 4.4, PDF p. 7 | Vetor por video sem explicitar o pooling regional | Registrar mediana por tipo regional e mediana entre tipos nas avaliacoes atuais |
| Secao 4.5, PDF pp. 7/8 | Descreve folds antigos com apenas falsos no teste | Distinguir gerador de folds historico, avaliacao exploratoria com reais reservados e validacao interna atual |
| Secoes 2.6/4.6 e figura | Baselines logistica/RF/boosting e predicao probabilistica | Identificar Ridge ponderado como referencia executada; outros modelos e calibracao continuam planejados |
| Secao 4.7, PDF p. 8 | Lista AUROC, macro-AUROC, BA, AUPRC, TPR/FPR, Brier e ECE como futuro | Separar metricas ja persistidas das ainda nao implementadas; definir formulas/limiares antes da etapa final |
| Secao 4.5, conjunto comercial | A EDA historica inclui descricoes de 794 videos comerciais; nao houve ajuste Ridge comercial na validacao atual | Declarar a exposicao e distinguir avaliacao final de uma alegacao de teste totalmente cego |
| Resultados, PDF pp. 9/10 | Estrutura de preenchimento, sem conclusoes novas | Manter ate decidir quais resultados podem ser incluidos e com qual status exploratorio |
| Figura `visao_geral_metodo.tex` | Inclui calibracao, espectro temporal e probabilidade como fluxo generico | Revisar junto com o texto, nunca isoladamente; Ridge atual emite escore nao calibrado |

Nao e necessario esperar a conclusao do projeto para explicar uma formula
estavel, mas sua incorporacao no artigo deve declarar a versao, o status e
eventuais mudancas. Nesta etapa, nenhuma incorporacao foi feita.

## 4. O que impede um texto metodologico definitivo

- Politica regional ainda nao aceita por avaliacao independente.
- Gold completa ainda corresponde a ROIs anteriores; v2 e piloto.
- Comparacoes atuais incluem protocolos distintos e conjuntos historicamente
  inspecionados; nao existe uma unica AUC que represente todas as etapas.
- Amostragem, movimento, duracao e compressao ainda exigem controles.
- Classificador e plano estatistico confirmatorios nao estao congelados.
- AUC dobrada univariada e diagnostica; Ridge nao produz probabilidades.
- Os intervalos atuais condicionam os escores aos modelos ajustados e nao
  incluem toda a variabilidade de retreinamento ou multiplas comparacoes.
- A exposicao descritiva historica dos comerciais precisa ser declarada;
  isso nao e prova de uso no treino, nem autoriza afirmar teste intocado.
- O contrato historico de sinais contem termos/granularidades desatualizados;
  nao deve ser copiado literalmente para o artigo.

## 5. Condicoes para voltar a uma versao anterior

Ha retomada por checkpoints e possibilidade de restaurar saidas DVC. Isso nao
equivale a um snapshot completo automatico. O pacote de retorno precisa de:
codigo e parametros commitados, locks correspondentes, dados no cache/remote,
pesos disponiveis e ambiente identificado. A candidata atual ainda possui
arquivos novos/alterados fora de commits, e nao foi demonstrado que todos os
artefatos novos estejam publicados no MinIO.

Comparacoes antigas devem ser feitas em copia/checkout separado, sem trocar
a revisao desta arvore suja nem sobrescrever a Gold preservada. Detalhes e
limites no registro metodologico; nao executar limpeza de cache ou codigo
experimental antes de garantir essa recuperacao.
