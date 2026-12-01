"""Gera serving/evidence.json (resultados dos testes, em linguagem simples) a partir de final_model_eval/metrics.csv.

    .venv-sensitivity/bin/python -m serving.build_evidence
Refazer sempre que o modelo for retreinado e reavaliado.
"""

import json
from pathlib import Path

import pandas as pd

from methodology.model_sensitivity import release_directory

NAME = {'HunyuanVideo_1.5': 'HunyuanVideo 1.5', 'LTX_2.3': 'LTX 2.3', 'Wan_2.2': 'Wan 2.2', 'Grok_Imagine': 'Grok Imagine',
        'Kling_3.0': 'Kling 3.0', 'Veo_3.1': 'Veo 3.1', 'Wan_2.6': 'Wan 2.6'}
OPEN = ('HunyuanVideo_1.5', 'LTX_2.3', 'Wan_2.2')
FPS = {'HunyuanVideo_1.5': 24, 'LTX_2.3': 24, 'Wan_2.2': 16, 'Grok_Imagine': 24, 'Kling_3.0': 24, 'Veo_3.1': 24, 'Wan_2.6': 30}


def main():
    directory = release_directory() / 'final_model_eval'
    m = pd.read_csv(directory / 'metrics.csv')
    ens = m[m.model.eq('ensemble')].set_index('family')
    rows = [dict(generator=NAME[f], kind='aberto' if f in OPEN else 'comercial', fps=FPS[f],
                 pairs_of_100=int(round(100 * r.auroc)), detected_pct=int(round(100 * r.tpr_at_0_5)),
                 real_released_pct=int(round(100 * r.tnr_at_0_5)), n_fake=int(r.n_fake), n_real=int(r.n_real))
            for f, r in ens.loc[list(NAME)].iterrows()]
    out = dict(model='df26_ensemble_v1', rows=rows,
               source='Avaliação com 7 testes, cada um com um gerador de vídeo que o sistema não viu no treino (Emenda 4).')
    Path(__file__).with_name('evidence.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(rows, ensure_ascii=False)[:600])


if __name__ == '__main__':
    main()
