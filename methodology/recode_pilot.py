"""Emenda 5: piloto de recodificacao (5 s, 24 fps, CRF 18) em 200 videos.

    .venv-sensitivity/bin/python -m methodology.recode_pilot sample|recode|extract|analyze
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from methodology.encoding_calibration import META_SETS, extract_metadata
from methodology.model_sensitivity import _git, release_directory, select_and_fit
from methodology.secondary_metrics import inner_fold
from src.data_engineering.final_candidate import MANIFEST
from src.ml.regional import regional_view
from src.research.protocol import ROOT, load_protocol, sha256
from src.research.regional_comparison import tabular_score
from src.research.temporal_development import arm_tables

# Variante do padrao de recodificacao: v1 = Emenda 5 (CRF 18); v2 = Emenda 6 (bitrate fixo CBR). Escolhida por RECODE_VARIANT.
VARIANT = os.environ.get('RECODE_VARIANT', 'v1')
AMENDMENT = {'v1': 'docs/emenda_piloto_recodificacao.md', 'v2': 'docs/emenda_piloto_recodificacao_bitrate_fixo.md'}[VARIANT]
SAMPLE = ROOT / 'methodology/recode_pilot_sample.csv'
WORK = ROOT / f'data/df26/recode_pilot_{VARIANT}'
SEED, N_REAL, N_FAKE = 26, 60, 20
GENERATORS = ('HunyuanVideo_1.5', 'LTX_2.3', 'Wan_2.2', 'Grok_Imagine', 'Kling_3.0', 'Veo_3.1', 'Wan_2.6')
FFMPEG = ['ffmpeg', '-y', '-loglevel', 'error']
RECODE_ARGS = {
    'v1': ['-t', '5', '-vf', 'fps=24', '-an', '-c:v', 'libx264', '-crf', '18', '-preset', 'medium', '-pix_fmt', 'yuv420p'],
    # 2 Mbps CBR com preenchimento (nal-hrd=cbr): taxa de bits, tamanho e bits por pixel quase iguais para todos os videos.
    'v2': ['-t', '5', '-vf', 'fps=24', '-an', '-c:v', 'libx264', '-b:v', '2000k', '-minrate', '2000k', '-maxrate', '2000k',
           '-bufsize', '2000k', '-x264-params', 'nal-hrd=cbr:force-cfr=1', '-g', '48', '-bf', '2', '-profile:v', 'high',
           '-preset', 'medium', '-pix_fmt', 'yuv420p'],
}[VARIANT]


def sample():
    export = release_directory() / 'export'
    ok = pd.read_csv(export / 'coverage.csv')
    ids = set(ok.loc[ok.status.isin(['computed', 'reused']), 'video_id'])
    manifest = pd.read_csv(MANIFEST)
    manifest = manifest[manifest.video_id.isin(ids)].sort_values('video_id')
    rng = np.random.default_rng(SEED)
    picks = [manifest[manifest.label.eq('Real')].sample(N_REAL, random_state=SEED)]
    for g in GENERATORS:
        picks.append(manifest[manifest.df26_generator_family.eq(g)].sample(N_FAKE, random_state=int(rng.integers(1 << 31))))
    chosen = pd.concat(picks)[['video_id', 'label', 'df26_generator_family', 'df26_scenario', 'df26_clip_id', 'storage_path']]
    chosen['source_key'] = chosen.df26_scenario.astype(str) + '/' + chosen.df26_clip_id.astype(str)
    chosen.to_csv(SAMPLE, index=False)
    print(chosen.groupby(['label', 'df26_generator_family']).size())


def recode_manifest():
    return WORK / 'manifest_recoded.csv'


def recode():
    sel = pd.read_csv(SAMPLE)
    manifest = pd.read_csv(MANIFEST).set_index('video_id', drop=False).loc[sel.video_id].copy()
    (WORK / 'videos').mkdir(parents=True, exist_ok=True)

    def run(item):
        vid, path = item
        target = WORK / 'videos' / f'{vid}.mp4'
        if not target.exists():
            tmp = target.with_suffix('.tmp.mp4')
            subprocess.run([*FFMPEG, '-i', str(ROOT / path), *RECODE_ARGS, str(tmp)], check=True)
            tmp.rename(target)
        return str(target.relative_to(ROOT))

    with ThreadPoolExecutor(6) as pool:
        manifest['storage_path'] = list(pool.map(run, manifest.storage_path.items()))
    manifest['filename'] = manifest.storage_path.map(lambda p: Path(p).name)
    manifest.to_csv(recode_manifest(), index=False)
    print(f'{len(manifest)} videos recodificados')


def extract(shard, of):
    from src.data_engineering.candidate_batch import _batch_rows
    rows = pd.read_csv(recode_manifest()).set_index('video_id', drop=False).sort_index()
    rows = rows.iloc[shard::of]
    # Gold rows keep the original video_id; the dependency signature is that of the frozen code.
    _batch_rows(rows, recode_manifest(), sha256(SAMPLE), WORK / f'checkpoints/{shard}', WORK / f'export/{shard}', neutral=True)


def extract_all(of):
    procs = [subprocess.Popen([sys.executable, '-m', 'methodology.recode_pilot', 'extract-shard', str(k), str(of)]) for k in range(of)]
    codes = [p.wait() for p in procs]
    if any(codes):
        raise SystemExit(f'shard failures: {codes}')
    import duckdb
    paths = [str(WORK / f'export/{k}/gold_video_region_dataset.parquet') for k in range(of)]
    out = WORK / 'gold_recoded.parquet'
    with duckdb.connect() as con:
        con.read_parquet(paths).order('video_id, region_type, track_id').write_parquet(str(out))
    cov = pd.concat([pd.read_csv(WORK / f'export/{k}/coverage.csv') for k in range(of)])
    cov.to_csv(WORK / 'coverage_recoded.csv', index=False)
    print(cov.status.value_counts().to_dict())


# ------------------------------------------------------------------ analysis

def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    s = np.asarray(s, float)
    keep = np.isfinite(s)
    y = np.asarray(y, bool)[keep]
    return float(roc_auc_score(y, s[keep])) if 0 < y.sum() < len(y) else np.nan


def _boot(frame, score, groups_of=None, repeats=1000, seed=SEED):
    """Percentile CI resampling source_keys. `frame` has source_key, label and the score columns."""
    rng = np.random.default_rng(seed)
    keys = frame.source_key.unique()
    by_key = {k: g for k, g in frame.groupby('source_key')}
    vals = []
    for _ in range(repeats):
        part = pd.concat([by_key[k] for k in rng.choice(keys, len(keys))])
        vals.append(_auc(part.label.eq('Fake'), part[score]))
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def _fit_predict(model, table, train, test_index, settings, folds):
    if model == 'ridge':
        return tabular_score(table, train, test_index, settings)
    fit = select_and_fit(model, table, train, settings, SEED, folds)
    return fit['fitted'].predict(table, test_index)


def _cv_scores(model, table, meta, settings, folds, k=5):
    fold = meta.source_key.map(lambda s: inner_fold(s, SEED, k))
    out = pd.Series(np.nan, index=meta.index)
    for f in range(k):
        test = meta.index[fold.eq(f)]
        out.loc[test] = _fit_predict(model, table, meta.loc[meta.index[fold.ne(f)]], test, settings, folds).reindex(test).to_numpy()
    return out


def _logo_scores(model, table, meta, settings, folds):
    """Teste = 20 falsos do gerador + metade dos reais; treino exclui toda origem presente no teste."""
    half = meta.source_key.map(lambda s: inner_fold(s, SEED + 1, 2))
    real = meta.label.eq('Real')
    results = {}
    for g in GENERATORS:
        test_mask = meta.df26_generator_family.eq(g) | (real & half.eq(0))
        test = meta.index[test_mask]
        test_keys = set(meta.loc[test, 'source_key'])
        train = meta.index[~test_mask & ~meta.source_key.isin(test_keys)]
        scores = _fit_predict(model, table, meta.loc[train], test, settings, folds).reindex(test)
        results[g] = _auc(meta.loc[test, 'label'].eq('Fake'), scores)
    return results


def analyze():
    spec = load_protocol()
    pre = spec['preprocessing']
    settings = (pre['min_coverage'], pre['clip'], spec['estimator']['penalty'])
    folds = spec['evaluation']['inner_folds']
    sel = pd.read_csv(SAMPLE).set_index('video_id')
    ids = sel.index.tolist()
    catalog = pd.read_csv(ROOT / spec['representation']['inventory'])
    original = regional_view(pd.read_parquet(release_directory() / 'export/gold_video_region_dataset.parquet'), catalog.gold_column.tolist())
    recoded = regional_view(pd.read_parquet(WORK / 'gold_recoded.parquet'), catalog.gold_column.tolist())
    tables = {'original': arm_tables(original, catalog, ids)['combined'], 'recodificado': arm_tables(recoded, catalog, ids)['combined']}
    coverage = pd.read_csv(WORK / 'coverage_recoded.csv').set_index('video_id').status
    failed = [v for v in ids if coverage.get(v) == 'failed']
    meta = sel.assign(label=sel.label)
    keep = meta.index.difference(failed)
    meta = meta.loc[keep]
    manifest_original = pd.read_csv(MANIFEST)
    manifest_recoded = pd.read_csv(recode_manifest())
    md = {'original': extract_metadata(manifest_original, keep.tolist()), 'recodificado': extract_metadata(manifest_recoded, keep.tolist())}
    rows, per_gen, logo, meta_rows = [], [], [], []
    oof = {}
    for kind, table in tables.items():
        table = table.loc[keep]
        for model in ('ridge', 'hist_boosting'):
            s = _cv_scores(model, table, meta, settings, folds)
            oof[kind, model] = s
            frame = meta.assign(score=s)
            lo, hi = _boot(frame, 'score')
            rows.append(dict(features=kind, model=model, auroc=_auc(frame.label.eq('Fake'), s), lo=lo, hi=hi, n=len(frame)))
            for g in GENERATORS:
                part = frame[frame.label.eq('Real') | frame.df26_generator_family.eq(g)]
                per_gen.append(dict(features=kind, model=model, generator=g, auroc=_auc(part.label.eq('Fake'), part.score)))
            for g, a in _logo_scores(model, table, meta, settings, folds).items():
                logo.append(dict(features=kind, model=model, generator=g, auroc=a))
            print(kind, model, rows[-1], flush=True)
        columns, _ = META_SETS['meta_all']
        x = md[kind].loc[keep, columns]
        s = _cv_scores('ridge', x, meta, settings, folds)
        frame = meta.assign(score=s)
        lo, hi = _boot(frame, 'score')
        meta_rows.append(dict(features=kind, model='ridge_metadados', auroc=_auc(frame.label.eq('Fake'), s), lo=lo, hi=hi, n=len(frame)))
    # paired difference (recoded - original), bootstrap over source_keys
    paired = []
    for model in ('ridge', 'hist_boosting'):
        base = meta.assign(a=oof['original', model], b=oof['recodificado', model])
        rng = np.random.default_rng(SEED)
        by_key = {k: g for k, g in base.groupby('source_key')}
        keys = list(by_key)
        diffs = []
        for _ in range(1000):
            part = pd.concat([by_key[k] for k in rng.choice(keys, len(keys))])
            diffs.append(_auc(part.label.eq('Fake'), part.b) - _auc(part.label.eq('Fake'), part.a))
        d = next(r for r in rows if r['features'] == 'recodificado' and r['model'] == model)['auroc'] - \
            next(r for r in rows if r['features'] == 'original' and r['model'] == model)['auroc']
        paired.append(dict(model=model, delta=d, lo=float(np.nanpercentile(diffs, 2.5)), hi=float(np.nanpercentile(diffs, 97.5))))
    out = WORK / 'results'
    out.mkdir(exist_ok=True)
    for name, data in (('pooled_cv', rows), ('per_generator_cv', per_gen), ('logo', logo), ('metadata_control', meta_rows), ('paired_delta', paired)):
        pd.DataFrame(data).to_csv(out / f'{name}.csv', index=False)
    (out / 'provenance.json').write_text(json.dumps(dict(head=_git('rev-parse', 'HEAD'), amendment_sha256=sha256(ROOT / AMENDMENT),
                                                         script_sha256=sha256(Path(__file__)), sample_sha256=sha256(SAMPLE),
                                                         failed_extractions=failed), indent=2))
    for name in ('pooled_cv', 'paired_delta', 'metadata_control'):
        print(name); print(pd.read_csv(out / f'{name}.csv').round(3).to_string(index=False))


if __name__ == '__main__':
    import methodology.recode_pilot as module  # noqa: F401
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['sample', 'recode', 'extract', 'extract-shard', 'analyze'])
    parser.add_argument('shard', nargs='?', type=int)
    parser.add_argument('of', nargs='?', type=int, default=6)
    a = parser.parse_args()
    if a.action == 'sample':
        module.sample()
    elif a.action == 'recode':
        module.recode()
    elif a.action == 'extract':
        module.extract_all(a.of if a.shard is None else a.shard)
    elif a.action == 'extract-shard':
        module.extract(a.shard, a.of)
    else:
        module.analyze()
