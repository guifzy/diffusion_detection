# Modelo servido: ensemble `df26_ensemble_v1`

Ridge + Random Forest + boosting (braço combinado, 3.045 colunas), cada um calibrado por Platt, probabilidades
médias. Artefato: `artifacts/final_ensemble_v1/model.joblib` (versionado no git) e `model_card.json`.
**Demonstração: sem limiar operacional validado; pode ter aprendido o formato do arquivo (Emenda 3).**

## Rodar em outro computador (do zero)

Precisa de Linux x86_64, Python 3.12, `ffmpeg`/`ffprobe` e git.

```bash
git clone <URL-DO-REPO> tcc && cd tcc
sudo apt install ffmpeg                       # ffprobe é usado para ler FPS/duração
python3.12 -m venv .venv-sensitivity
.venv-sensitivity/bin/pip install -r requirements-method.lock -r requirements-serving.txt
.venv-sensitivity/bin/python -m pytest tests/research/test_final_model.py -q     # opcional
.venv-sensitivity/bin/python -m serving.server --port 8000
# abrir http://localhost:8000
```

O repositório já traz tudo que o servidor precisa: o modelo (`artifacts/`), os modelos do MediaPipe
(`models/*.task` e `experimentos/grupo_b/data/extracted/face_landmarker.task`) e os resultados
pré-computados da galeria (`serving/demo_cache.json`). **Não** precisa do dataset DF26 nem de DVC.
A versão do scikit-learn tem que ser a 1.8.0 (o `.joblib` não é portável entre versões).

Para usar um modelo em outro caminho: `--model /caminho/model.joblib`. Para outra máquina da rede: `--host 0.0.0.0`.

## Uso

- **Página:** arraste um vídeo; o processamento leva cerca de 1 min (a extração de sinais é single-thread por
  protocolo). Repetir o mesmo arquivo é instantâneo (cache por SHA-256).
- **Galeria:** botões com resultados pré-computados (instantâneos), marcando se o vídeo foi visto no treino.
- **API:**
  `curl -s --data-binary @video.mp4 -H 'Content-Type: video/mp4' localhost:8000/predict`
  `curl -s localhost:8000/health`, `/model`, `/api/demo`.

Vídeos que falham o pré-teste temporal do protocolo (taxa de quadros variável, duração < 4 s) são recusados com
HTTP 422, não pontuados.

## Treinar de novo / refazer o pré-computado

```bash
.venv-sensitivity/bin/python -m methodology.final_model train    # exige o Gold do release (data/df26/...)
.venv-sensitivity/bin/python -m serving.precompute               # exige os vídeos do DF26
```
O treino exige o dataset e o Gold do release (materialização de ~9 h); está descrito em
`docs/emenda_modelo_final_ensemble.md`. Os vídeos do DF26 não são versionados (licença LOGOS).

## Interface

A página (`serving/static/index.html`) tem quatro telas: Analisar, Relatório (explicação em linguagem simples, com decomposição do Ridge, confiabilidade e desempenho por gerador), Histórico (salvo só no navegador) e Metodologia. Dados extras: `GET /api/evidence` (gerado por `python -m serving.build_evidence`) e o campo `report` de cada resposta. Para regenerar a galeria: `python -m serving.precompute`.
