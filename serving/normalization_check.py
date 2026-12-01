"""Mini-experimento: o escore muda quando o video e padronizado para 24 fps e 5 s? (pos-hoc, descritivo)

Regra de escolha fixada antes de ver resultados: primeiros videos (ordem do video_id) de cada grupo abaixo.
    .venv-sensitivity/bin/python -m serving.normalization_check
"""

import pandas as pd

import methodology.final_model  # noqa: F401
from methodology.final_model import MANIFEST, load_model, encoding_report
from serving.service import analyze

OUT = 'serving/normalization_check.csv'
GROUPS = [('Real', None, 30, 3), ('Real', None, 25, 2), ('Real', None, 24, 2), ('Fake', 'Wan_2.6', 30, 3),
          ('Fake', 'Veo_3.1', 24, 2), ('Fake', 'Grok_Imagine', 24, 2), ('Fake', 'Wan_2.2', 16, 1)]


def main():
    model = load_model()
    manifest = pd.read_csv(MANIFEST).sort_values('video_id')
    rows = []
    for label, family, fps, count in GROUPS:
        part = manifest[manifest.label.eq(label)]
        if family:
            part = part[part.df26_generator_family.eq(family)]
        picked = 0
        for row in part.itertuples():
            if picked == count:
                break
            if abs(encoding_report(row.storage_path)['fps'] - fps) > .5:
                continue
            raw, norm = analyze(row.storage_path, model), analyze(row.storage_path, model, normalize=True)
            rows.append(dict(video_id=row.video_id, label=label, family=family or 'Real', fps=fps, raw=raw['ensemble_probability_fake'],
                             normalized=norm['ensemble_probability_fake'], **{f'raw_{k}': v for k, v in raw['members'].items()},
                             **{f'norm_{k}': v for k, v in norm['members'].items()}))
            pd.DataFrame(rows).to_csv(OUT, index=False)
            print(rows[-1]['family'], fps, round(rows[-1]['raw'], 3), '->', round(rows[-1]['normalized'], 3), flush=True)
            picked += 1


if __name__ == '__main__':
    main()
