"""Emenda 3: controle de codificação (metadados do arquivo) e calibração, pós-hoc.

Reutiliza o pré-processamento, os braços, as partições, a regra de limiar e as métricas da
Emenda 1 e a seleção de hiperparâmetros da Emenda 2. O Ridge do endpoint primário não é tocado.
Rodar no ambiente `.venv-sensitivity`:
    .venv-sensitivity/bin/python -m methodology.encoding_calibration
"""

import argparse
import json
import pickle
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from methodology.model_sensitivity import _git, auroc, release_directory, select_and_fit
from methodology.secondary_metrics import choose_thresholds, oof_scores, roc_points, run_metrics
from src.data_engineering.cohort_contract import contract
from src.data_engineering.final_candidate import MANIFEST
from src.ml.regional import regional_view
from src.research.protocol import ROOT, load_protocol, sha256
from src.research.regional_comparison import tabular_score
from src.research.temporal_development import arm_tables
from src.research.temporal_endpoint import FAMILIES
from src.shared.core.io_utils import write_dataframe_atomic, write_json

AMENDMENT = 'docs/emenda_controle_codificacao_calibracao.md'
SCRIPT = 'methodology/encoding_calibration.py'
ARMS = ('spatial', 'combined')
SCORE_MODELS = ('ridge', 'random_forest', 'hist_boosting')
BPP_BANDS = (('bpp<0.07', 0., .07), ('bpp 0.07-0.15', .07, .15), ('bpp>=0.15', .15, np.inf))
FPS_CLASSES = (('fps=16', 0., 20.), ('fps=24', 20., 24.5), ('fps>=25', 24.5, np.inf))
MIN_PER_CLASS = 10
META_SETS = {
    'meta_all': (['fps', 'log_bit_rate', 'log_file_size', 'log_bpp', 'duration', 'nb_frames', 'has_audio'],
                 ('ridge', 'random_forest', 'hist_boosting')),
    'meta_compression': (['log_bit_rate', 'log_file_size', 'log_bpp'], ('ridge', 'hist_boosting')),
    'meta_timing': (['fps', 'duration', 'nb_frames'], ('ridge', 'hist_boosting')),
}


# ------------------------------------------------------------------ metadata

def _frame_rate(text):
    try:
        num, den = str(text).split('/')
        return float(num) / float(den)
    except (ValueError, ZeroDivisionError):
        return np.nan


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def probe(item):
    video_id, path = item
    out = subprocess.run(['ffprobe', '-v', 'error', '-print_format', 'json', '-show_format', '-show_streams', str(path)],
                         capture_output=True, text=True, check=True).stdout
    data = json.loads(out)
    video = next(s for s in data['streams'] if s['codec_type'] == 'video')
    fmt = data['format']
    return dict(video_id=video_id, codec=video.get('codec_name'), profile=video.get('profile'),
                pix_fmt=video.get('pix_fmt'), width=video.get('width'), height=video.get('height'),
                fps=_frame_rate(video.get('avg_frame_rate')), nb_frames=_number(video.get('nb_frames')),
                duration=_number(video.get('duration')) if video.get('duration') not in (None, 'N/A') else _number(fmt.get('duration')),
                bit_rate=_number(video.get('bit_rate')) if video.get('bit_rate') not in (None, 'N/A') else _number(fmt.get('bit_rate')),
                file_size=_number(fmt.get('size')),
                has_audio=float(any(s['codec_type'] == 'audio' for s in data['streams'])))


def extract_metadata(manifest, ids):
    rows = manifest.set_index('video_id').loc[ids]
    with ThreadPoolExecutor(8) as pool:
        table = pd.DataFrame(list(pool.map(probe, [(v, ROOT / p) for v, p in rows.storage_path.items()])))
    table['bpp'] = table.bit_rate / (table.width * table.height * table.fps)
    for name in ('bit_rate', 'file_size', 'bpp'):
        table['log_' + name] = np.log(table[name])
    return table.set_index('video_id')


def encoding_by_group(meta, plan):
    labels = plan.drop_duplicates('video_id').set_index('video_id')
    frame = meta.join(labels[['label', 'df26_generator_family']])
    frame['group'] = frame.df26_generator_family.where(frame.label.eq('Fake'), 'Real')
    rows = []
    for group, part in frame.groupby('group'):
        rows.append(dict(group=group, n=len(part), fps_min=part.fps.min(), fps_median=part.fps.median(), fps_max=part.fps.max(),
                         duration_median=part.duration.median(), bit_rate_median=part.bit_rate.median(),
                         bpp_p05=part.bpp.quantile(.05), bpp_median=part.bpp.median(), bpp_p95=part.bpp.quantile(.95),
                         share_bpp_lt_007=float((part.bpp < .07).mean()), codecs=';'.join(sorted(part.codec.astype(str).unique())),
                         pix_fmts=';'.join(sorted(part.pix_fmt.astype(str).unique()))))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ strata and calibration

def weighted_auroc(y, s, w):
    keep = np.isfinite(s) & (w > 0)
    curve = roc_points(np.asarray(y, bool)[keep], np.asarray(s, float)[keep], np.asarray(w, float)[keep])
    return float('nan') if curve is None else float(np.trapezoid(curve[1], curve[0]))


def strata_auroc(frame, score, variable, bands, repeats, seed):
    """AUROC per band with a percentile interval from origin-level bootstrap."""
    sources, index = np.unique(frame.source_key, return_inverse=True)
    out = []
    for name, lo, hi in bands:
        part = frame[(frame[variable] >= lo) & (frame[variable] < hi) & frame[score].notna()]
        y = part.label.eq('Fake').to_numpy()
        n_real, n_fake = int((~y).sum()), int(y.sum())
        row = dict(band=name, n_real=n_real, n_fake=n_fake, auroc=np.nan, lo=np.nan, hi=np.nan)
        if min(n_real, n_fake) >= MIN_PER_CLASS:
            s = part[score].to_numpy(float)
            idx = np.searchsorted(sources, part.source_key.to_numpy())
            row['auroc'] = weighted_auroc(y, s, np.ones(len(part)))
            rng = np.random.default_rng(seed)
            draws = []
            for _ in range(repeats):
                weights = np.bincount(rng.integers(len(sources), size=len(sources)), minlength=len(sources))[idx]
                draws.append(weighted_auroc(y, s, weights.astype(float)))
            draws = np.array([d for d in draws if np.isfinite(d)])
            if len(draws):
                row['lo'], row['hi'] = (float(v) for v in np.quantile(draws, [.025, .975]))
        out.append(row)
    return out


def balanced_weights(y):
    y = np.asarray(y, bool)
    return np.where(y, .5 / y.sum(), .5 / (~y).sum())


def fit_calibrators(oof, y):
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    keep = np.isfinite(oof)
    x, t = np.asarray(oof, float)[keep], np.asarray(y, bool)[keep]
    platt = LogisticRegression(C=1e6, class_weight='balanced', max_iter=1000).fit(x[:, None], t)
    iso = IsotonicRegression(out_of_bounds='clip', y_min=0., y_max=1.).fit(x, t.astype(float), sample_weight=balanced_weights(t))
    return dict(platt=lambda v: platt.predict_proba(np.asarray(v, float)[:, None])[:, 1], isotonic=lambda v: iso.predict(np.asarray(v, float)))


def expected_calibration_error(y, p, bins=5):
    order = np.argsort(p)
    chunks = np.array_split(order, bins)
    return float(sum(len(c) * abs(np.mean(p[c]) - np.mean(y[c])) for c in chunks if len(c)) / len(p))


def calibration_rows(y, p):
    y = np.asarray(y, float)
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    order = np.argsort(p)
    bins = [dict(bin=i, n=len(c), mean_predicted=float(np.mean(p[c])), observed=float(np.mean(y[c])))
            for i, c in enumerate(np.array_split(order, 5)) if len(c)]
    summary = dict(n=len(y), prevalence=float(y.mean()), mean_predicted=float(p.mean()), brier=float(np.mean((p - y) ** 2)),
                   log_loss=float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))),
                   ece5=expected_calibration_error(y, p), auroc=auroc(y.astype(bool), p),
                   tpr_p05=float(np.mean(p[y == 1] >= .5)) if (y == 1).any() else np.nan,
                   tnr_p05=float(np.mean(p[y == 0] < .5)) if (y == 0).any() else np.nan)
    return summary, bins


# ------------------------------------------------------------------ registration and main

def _check_registration():
    dirty = _git('status', '--porcelain', '--', AMENDMENT, SCRIPT, 'methodology/model_sensitivity.py')
    if dirty:
        raise ValueError(f'Commit the amendment and the script before running:\n{dirty}')
    if not _git('log', '-1', '--format=%H', '--', AMENDMENT):
        raise ValueError('Amendment is not committed')
    return dict(head=_git('rev-parse', 'HEAD'), amendment_sha256=sha256(ROOT / AMENDMENT),
                script_sha256=sha256(ROOT / SCRIPT))


def _train_key(train):
    import hashlib
    return hashlib.sha256('|'.join(sorted(train.index.astype(str))).encode()).hexdigest()[:16]


def _score_model(model, table, train, test_index, scored, settings, seed, folds, memory=None, key=None):
    """Return (test scores over test_index, OOF scores over train, config).

    Folds that share a training set share the fitted model (`memory`); scoring is done per test set.
    """
    if model == 'ridge':
        test = tabular_score(table, train, scored, settings).reindex(test_index)
        return test, oof_scores(table, train, settings, seed, folds), {}
    memory = {} if memory is None else memory
    if (model, key) not in memory:
        memory[model, key] = select_and_fit(model, table, train, settings, seed, folds)
    fit = memory[model, key]
    return fit['fitted'].predict(table, scored).reindex(test_index), fit['oof'].reindex(train.index), fit['config']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=1000)
    args = parser.parse_args()
    registration = _check_registration()
    directory = release_directory()
    published = directory / 'encoding_calibration'
    if published.exists():
        raise FileExistsError('Encoding/calibration analysis already published for this release')
    spec = load_protocol()
    seed, folds = spec['evaluation']['seed'], spec['evaluation']['inner_folds']
    pre = spec['preprocessing']
    settings = (pre['min_coverage'], pre['clip'], spec['estimator']['penalty'])
    predictions = pd.read_csv(directory / 'results/predictions.csv')
    export = directory / 'export'
    status = pd.read_csv(export / 'coverage.csv').set_index('video_id').status
    manifest = pd.read_csv(MANIFEST)
    plan = contract(manifest)
    catalog = pd.read_csv(ROOT / spec['representation']['inventory'])
    regional = regional_view(pd.read_parquet(export / 'gold_video_region_dataset.parquet'), catalog.gold_column.tolist())
    ids = plan.loc[plan.partition.ne('excluded'), 'video_id'].unique()
    tables = arm_tables(regional, catalog, ids)
    meta = extract_metadata(manifest, ids)
    partial = directory / 'encoding_calibration.partial'
    partial.mkdir(exist_ok=True)
    memory = {}
    test_rows, oof_rows, selection = [], [], []
    meta_scores = {f'{s}__{m}': [] for s, (_, models) in META_SETS.items() for m in models}
    meta_thresholds = {name: {} for name in meta_scores}
    for family, fold in plan.groupby('family'):
        train = fold[fold.partition.eq('train')].set_index('video_id')
        train = train.loc[~status.loc[train.index].eq('failed')]
        test = fold[fold.partition.eq('inference')].set_index('video_id')
        outcome = predictions[predictions.family.eq(family)].set_index('video_id').reindex(test.index)
        scored = test.index[~status.loc[test.index].eq('failed')]
        key = _train_key(train)
        frame = outcome.reset_index()[['video_id', 'source_key', 'label']].assign(family=family).set_index('video_id')
        for model in SCORE_MODELS:
            for arm in ARMS:
                cache = partial / f'{model}__{arm}__{family}.pkl'
                if cache.exists():
                    record = pickle.loads(cache.read_bytes())
                else:
                    test_scores, oof, config = _score_model(model, tables[arm], train, test.index, scored, settings, seed,
                                                            folds, memory.setdefault(arm, {}), key)
                    record = dict(test=test_scores, oof=oof, config=config)
                    cache.write_bytes(pickle.dumps(record))
                print(f'{family:20s} {model:14s} {arm:9s} {record["config"]}', flush=True)
                frame[f'{arm}__{model}'] = record['test'].to_numpy()
                oof_rows.append(pd.DataFrame(dict(video_id=record['oof'].index, family=family, model=model, arm=arm,
                                                  oof=record['oof'].to_numpy())))
                selection.append(dict(family=family, model=model, arm=arm, config=json.dumps(record['config'])))
        test_rows.append(frame.reset_index())
        # Metadata-only controls: same folds, same rule, no signal descriptors.
        for set_name, (columns, models) in META_SETS.items():
            table = meta[columns]
            for model in models:
                name = f'{set_name}__{model}'
                try:
                    test_scores, oof, _ = _score_model(model, table, train, test.index, scored, settings, seed, folds)
                    meta_thresholds[name][family] = choose_thresholds(train.label.loc[oof.dropna().index].eq('Fake').to_numpy(),
                                                                      oof.dropna().to_numpy())
                except ValueError:
                    test_scores = pd.Series(np.nan, index=test.index)
                    meta_thresholds[name][family] = choose_thresholds(np.array([True, False]), np.array([.5, .5]))
                meta_scores[name].append(pd.DataFrame(dict(video_id=test.index, source_key=outcome.source_key.to_numpy(),
                                                           label=outcome.label.to_numpy(), family=family,
                                                           **{name: test_scores.to_numpy()})))
    scores = pd.concat(test_rows, ignore_index=True)
    oof_table = pd.concat(oof_rows, ignore_index=True)
    # --- E. verification against published artifacts
    verification = []
    official = predictions.set_index(['family', 'video_id'])  # real videos repeat across folds: key by fold too
    for arm in ARMS:
        reference = official.loc[list(zip(scores.family, scores.video_id)), arm].to_numpy(float)
        diff = np.abs(scores[f'{arm}__ridge'].to_numpy(float) - reference)
        verification.append(dict(check=f'ridge_{arm}_max_abs_diff_vs_predictions', value=float(np.nanmax(diff))))
    published_metrics = pd.read_csv(directory / 'model_sensitivity/metrics.csv')
    for model, label in (('random_forest', 'random_forest'), ('hist_boosting', 'hist_boosting')):
        for arm in ARMS:
            for family, part in scores.groupby('family'):
                recomputed = auroc(part.label.eq('Fake').to_numpy(), part[f'{arm}__{model}'].to_numpy())
                ref = published_metrics[(published_metrics.model == label) & (published_metrics.arm == arm) &
                                        (published_metrics.family == family) & (published_metrics.rule == 'youden')
                                        & (published_metrics.group != 'worst_case_abstention_as_error')]
                verification.append(dict(check=f'{model}_{arm}_{family}_auroc_diff_vs_model_sensitivity',
                                         value=float(abs(recomputed - ref.auroc.iloc[0])) if len(ref) else np.nan))
    # --- B. metadata-only controls
    pieces = []
    for name, parts in meta_scores.items():
        rows = pd.concat(parts, ignore_index=True)
        metrics, _ = run_metrics(rows, {name: meta_thresholds[name]}, args.repeats, seed, arms=(name,))
        pieces.append(metrics)
    metadata_metrics = pd.concat(pieces, ignore_index=True)
    # --- C. strata
    strata = []
    labels = plan.drop_duplicates('video_id').set_index('video_id')
    commercial_train = oof_table[oof_table.family.isin(sorted(set(scores.family) - set(FAMILIES)))]
    base = commercial_train[commercial_train.family.eq(commercial_train.family.iloc[0])]
    train_frame = pd.DataFrame(dict(video_id=base.video_id.unique())).set_index('video_id').join(meta[['bpp', 'fps']]).join(
        labels[['label', 'source_key']])
    reserved_meta = scores.set_index('video_id').join(meta[['bpp', 'fps']])
    for model in SCORE_MODELS:
        for arm in ARMS:
            oof = base[(base.model == model) & (base.arm == arm)].set_index('video_id').oof
            frame = train_frame.assign(score=oof.reindex(train_frame.index))
            for variable, bands in (('bpp', BPP_BANDS), ('fps', FPS_CLASSES)):
                for row in strata_auroc(frame, 'score', variable, bands, args.repeats, seed):
                    strata.append(dict(base='train_oof', model=model, arm=arm, stratifier=variable, **row))
            for label, group in (('reserved_open', FAMILIES), ('reserved_commercial', sorted(set(scores.family) - set(FAMILIES)))):
                part = reserved_meta[reserved_meta.family.isin(group)].assign(score=lambda d: d[f'{arm}__{model}'])
                for variable, bands in (('bpp', BPP_BANDS), ('fps', FPS_CLASSES)):
                    for row in strata_auroc(part, 'score', variable, bands, args.repeats, seed):
                        strata.append(dict(base=label, model=model, arm=arm, stratifier=variable, **row))
    # --- D. calibration (calibrators fitted only on training OOF scores)
    calibration, bins = [], []
    for family, part in scores.groupby('family'):
        for model in SCORE_MODELS:
            for arm in ARMS:
                oof = oof_table[(oof_table.family == family) & (oof_table.model == model) & (oof_table.arm == arm)]
                y_train = labels.loc[oof.video_id, 'label'].eq('Fake').to_numpy()
                calibrators = fit_calibrators(oof.oof.to_numpy(), y_train)
                valid = part[f'{arm}__{model}'].notna()
                y = part.label.eq('Fake').to_numpy()[valid.to_numpy()]
                raw = part.loc[valid, f'{arm}__{model}'].to_numpy(float)
                for method, function in calibrators.items():
                    summary, curve = calibration_rows(y, np.asarray(function(raw), float))
                    calibration.append(dict(family=family, model=model, arm=arm, method=method, **summary))
                    bins.extend(dict(family=family, model=model, arm=arm, method=method, **row) for row in curve)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp) / 'encoding_calibration'
        write_dataframe_atomic(meta.reset_index(), stage / 'video_metadata.csv')
        write_dataframe_atomic(encoding_by_group(meta, plan), stage / 'encoding_by_group.csv')
        write_dataframe_atomic(metadata_metrics, stage / 'metadata_controls_metrics.csv')
        write_dataframe_atomic(pd.DataFrame(strata), stage / 'strata_auroc.csv')
        write_dataframe_atomic(pd.DataFrame(calibration), stage / 'calibration_metrics.csv')
        write_dataframe_atomic(pd.DataFrame(bins), stage / 'calibration_bins.csv')
        write_dataframe_atomic(scores, stage / 'scores_per_video.csv')
        write_dataframe_atomic(pd.DataFrame(selection), stage / 'selected_hyperparameters.csv')
        write_dataframe_atomic(pd.DataFrame(verification), stage / 'verification.csv')
        import sklearn
        write_json(dict(registration, predictions_sha256=sha256(directory / 'results/predictions.csv'), repeats=args.repeats,
                        seed=seed, inner_folds=folds, bpp_bands=[b[0] for b in BPP_BANDS], fps_classes=[b[0] for b in FPS_CLASSES],
                        min_per_class=MIN_PER_CLASS, meta_sets={k: v[0] for k, v in META_SETS.items()},
                        sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__,
                        status='post_hoc_control_no_model_selection_on_reserved'), stage / 'provenance.json')
        stage.rename(published)
    shutil.rmtree(partial)


if __name__ == '__main__':
    main()
