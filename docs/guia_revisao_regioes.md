# Revisao humana independente das regioes

## Objetivo e independencia

Este pacote verifica caixas faciais, identidade local ao video e a mascara global
de pessoa/fundo. Nao verifica autenticidade de videos, desempenho classificatorio
nem segmentacao individual do corpo. As imagens nao mostram previsoes, classes ou
geradores. Nao consulte `private/` antes de concluir a anotacao: essa pasta guarda
as previsoes e a chave de identificacao para a avaliacao posterior.

Ha exemplos de calibracao previamente usados no desenvolvimento e exemplos de
validacao de outras origens. A interface nao revela esses grupos. Apenas a
validacao independente entra nos criterios de aceitacao. Nenhum desses exemplos
pertence a reserva de origens do teste classificatorio final.

## Como anotar

1. Abra `index.html` no navegador e preencha o nome do revisor.
2. Em **Rosto**, arraste uma caixa justa envolvendo cada rosto visivel, incluindo
   testa e queixo, mas nao cabelo externo, chapeu ou orelhas isoladas. Em perfil,
   cubra o rosto visivel, sem reconstruir partes ocultas. Uma orelha sozinha nao e
   rosto. Se nao ha rosto identificavel, deixe a lista vazia.
3. Atribua um ID numerico por pessoa. Preserve esse ID nos frames do mesmo video,
   inclusive apos oclusoes. Reinicie a numeracao em cada novo video `V...`. Nao
   tente associar identidades entre videos diferentes.
4. Selecione a pose antes de desenhar a caixa: frontal, perfil, oclusao ou incerta.
   Perfil corresponde a vista lateral predominante; nao use a classe do video
   para decidir se uma anatomia e plausivel. Registre ambiguidades para discutir
   depois; nao force uma decisao favoravel ao detector.
5. Em **Pessoa**, clique pontos sucessivos na silhueta de cada pessoa visivel e
   pressione **Concluir contorno**. Inclua cabelo, roupas e maos; exclua objetos
   externos e o fundo. Use pontos suficientes para acompanhar concavidades.
   Poligonos sao preenchidos sem fecho convexo. A versao inicial nao representa
   furos internos; registre essa limitacao em casos de bracos abertos/oclusoes.
6. Confira caixas, IDs e contornos. Marque **Frame revisado**, inclusive quando
   nao existe rosto ou pessoa. Navegue pelas setas ou pelo seletor de frames.
7. Exporte o JSON ao final de cada sessao e guarde os arquivos de progresso. O
   navegador tenta salvar localmente, mas isso nao substitui a exportacao. O JSON
   parcial pode ser importado para continuar; a avaliacao exige todos os frames.

As caixas e os poligonos nao sao copiados automaticamente entre frames. Isso
evita tratar uma previsao do algoritmo como anotacao humana. Alterar uma anotacao
desmarca a revisao do frame. **Desfazer** remove a ultima anotacao ou ponto.
Nao troque de frame com um contorno ainda aberto: conclua-o ou desfaça os pontos.

## Avaliacao posterior

Depois de concluir, execute na raiz do repositorio:

```bash
.venv/bin/python -m src.research.review evaluate \
  --output data/reviews/regions_v3_20261115 \
  --annotations /caminho/para/anotacoes_regioes.json
```

O resultado sera `review_result.json`. Caixas sao associadas por atribuicao global
com IoU >= 0,50. Precisao penaliza deteccoes extras; revocacao penaliza rostos
perdidos. A revocacao de perfil e separada. Dice mede sobreposicao entre a uniao
dos contornos humanos de pessoas e a mascara inferida. Fundo e o complemento dessa
uniao, nao uma instancia por pessoa.

Trocas observadas de ID sao verificadas somente em frames adjacentes das
sequencias densas com o mesmo ID humano. Nao equivalem a IDF1, nem demonstram
rastreabilidade em videos longos. Reaquisicoes apos falhas tambem sao registradas.

Os limiares operacionais predefinidos sao: precisao >= 0,95, revocacao >= 0,90,
revocacao em perfil >= 0,85 com pelo menos 12 rostos de perfil, Dice medio de
pessoa >= 0,90 e nenhuma troca observada nas transicoes avaliaveis. Sao escolhas
de aceitacao deste projeto, nao constantes validadas universalmente pela literatura.
O protocolo fica vinculado ao pacote por hash. Se faltarem perfis ou outra
condicao, a avaliacao nao aprova silenciosamente: sera preciso ampliar a evidencia.

Um unico revisor e uma amostra pequena constituem um piloto. Para publicacao,
recomenda-se dupla anotacao de um subconjunto e resolucao das discordancias. Caso
o algoritmo seja reajustado apos consultar os erros da validacao, essa amostra
passa a ser desenvolvimento; uma nova validacao independente deve ser preparada.
