"""Pre-computa a galeria de demonstracao (rodar uma vez, onde estao os videos do DF26).

Regra de escolha, fixada antes de olhar qualquer resultado: o primeiro video (ordem alfabetica do
video_id) de cada grupo abaixo. Os videos nao sao versionados (licenca do DF26); so os resultados.

    .venv-sensitivity/bin/python -m serving.precompute
"""

import json

import pandas as pd

from methodology.final_model import MANIFEST, load_model
from serving.service import DEMO_CACHE, analyze, sha256_of

GROUPS = [('Real', None, 2), ('Fake', 'HunyuanVideo_1.5', 1), ('Fake', 'Wan_2.2', 1), ('Fake', 'Veo_3.1', 1),
          ('Fake', 'Grok_Imagine', 1), ('Fake', 'Kling_3.0', 1), ('Fake', 'Wan_2.6', 1)]
SEEN = {'Real', 'HunyuanVideo_1.5', 'LTX_2.3', 'Wan_2.2'}


def main():
    model = load_model()
    manifest = pd.read_csv(MANIFEST).sort_values('video_id')
    cache = json.loads(DEMO_CACHE.read_text()) if DEMO_CACHE.exists() else {}
    for label, family, count in GROUPS:
        rows = manifest[manifest.label.eq(label)]
        if family:
            rows = rows[rows.df26_generator_family.eq(family)]
        for row in rows.head(count).itertuples():
            digest = sha256_of(row.storage_path)
            if digest in cache and 'report' in cache[digest]:
                continue
            result = analyze(row.storage_path, model)
            name = family or 'Real'
            cache[digest] = dict(result, demo=dict(true_label=label, family=name, video_id=row.video_id,
                                                  in_training=name in SEEN,
                                                  description=f'{name} ({"visto no treino" if name in SEEN else "nao visto no treino"})'))
            DEMO_CACHE.write_text(json.dumps(cache, indent=1, default=str))
            print(name, result['label'], round(result['ensemble_probability_fake'], 3), result['elapsed_s'], flush=True)


if __name__ == '__main__':
    import methodology.final_model  # noqa: F401  (classes must resolve under their module path)
    main()
