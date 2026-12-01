"""Emenda 2: sensibilidade pós-hoc ao classificador (logística L2, Random Forest, boosting).

Reutiliza o pré-processamento, os braços, as partições, a regra de limiar e as métricas da
Emenda 1 (`methodology/secondary_metrics.py`). O Ridge do endpoint primário não é tocado.
Hiperparâmetros são escolhidos só por AUROC nos escores fora da dobra (OOF) das 3 dobras
internas por origem do treino; reservados e comerciais nunca participam da escolha.

Rodar no ambiente `.venv-sensitivity` (lock do método + scikit-learn):
    .venv-sensitivity/bin/python -m methodology.model_sensitivity
"""

import argparse
import hashlib
import itertools
import json
import pickle
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from methodology.secondary_metrics import choose_thresholds, confusion_table, inner_fold, roc_points, run_metrics
from src.data_engineering.cohort_contract import contract
from src.data_engineering.final_candidate import BASE, MANIFEST
from src.ml.preprocessing import RobustPreprocessor
from src.ml.regional import regional_view
from src.research.protocol import ROOT, load_protocol, sha256
from src.research.temporal_development import arm_tables
from src.research.temporal_endpoint import FAMILIES
from src.shared.core.io_utils import write_dataframe_atomic, write_json

AMENDMENT = 'docs/emenda_modelos_sensibilidade.md'
ARMS = ('spatial', 'combined')
MODELS = ('logreg', 'random_forest', 'hist_boosting')
GRIDS = {
    'logreg': [dict(C=c) for c in (.01, .1, 1., 10.)],
    'random_forest': [dict(max_features=m, min_samples_leaf=l) for m, l in itertools.product(('sqrt', .3), (1, 5))],
    'hist_boosting': [dict(learning_rate=r, max_depth=d) for r, d in itertools.product((.05, .1), (3, None))],
}


def build_estimator(model, config, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    if model == 'logreg':
        return LogisticRegression(C=config['C'], class_weight='balanced', max_iter=3000, solver='lbfgs')
    if model == 'random_forest':
        return RandomForestClassifier(n_estimators=500, max_features=config['max_features'],
                                      min_samples_leaf=config['min_samples_leaf'], class_weight='balanced_subsample',
                                      random_state=seed, n_jobs=-1)
    return HistGradientBoostingClassifier(learning_rate=config['learning_rate'], max_depth=config['max_depth'],
                                          max_iter=200, early_stopping=True, validation_fraction=.1,
                                          n_iter_no_change=10, class_weight='balanced', random_state=seed)


def score_of(model, estimator, values):
    return estimator.decision_function(values) if model == 'logreg' else estimator.predict_proba(values)[:, 1]


def auroc(y, s):
    keep = np.isfinite(s)
    curve = roc_points(np.asarray(y, bool)[keep], np.asarray(s, float)[keep], np.ones(int(keep.sum())))
    return float('nan') if curve is None else float(np.trapezoid(curve[1], curve[0]))


class Fitted:
    """Final model fitted on the whole training population, with its training-only preprocessor."""

    def __init__(self, prep, estimator, model):
        self.prep, self.estimator, self.model = prep, estimator, model

    def predict(self, matrix, index):
        target = matrix.loc[index]
        out = pd.Series(np.nan, index=index)
        valid = target[self.prep.columns_].notna().any(axis=1)
        if valid.any():
            out.loc[valid] = score_of(self.model, self.estimator, self.prep.transform(target.loc[valid]).to_numpy())
        return out


def select_and_fit(model, matrix, train, settings, seed, folds, grid=None):
    """Choose the configuration by OOF AUROC over origin-grouped inner folds, then refit on all training."""
    grid = GRIDS[model] if grid is None else grid
    coverage, clip, _ = settings
    x = matrix.loc[train.index].dropna(how='all')
    y = train.label.loc[x.index].eq('Fake').to_numpy()
    assignment = train.source_key.loc[x.index].map(lambda key: inner_fold(key, seed, folds)).to_numpy()
    splits = []
    for fold in sorted(set(assignment)):
        held = assignment == fold
        prep = RobustPreprocessor(coverage, clip).fit(x.loc[~held])
        if not prep.columns_:
            raise ValueError('No usable columns in an inner split')
        splits.append((held, prep.transform(x.loc[~held]).to_numpy(), y[~held], prep,
                       x.loc[held][prep.columns_].notna().any(axis=1).to_numpy(),
                       prep.transform(x.loc[held]).to_numpy()))
    results = []
    for config in grid:
        oof = np.full(len(x), np.nan)
        for held, xtr, ytr, _, valid, xho in splits:
            estimator = build_estimator(model, config, seed).fit(xtr, ytr)
            scores = np.full(int(held.sum()), np.nan)
            scores[valid] = score_of(model, estimator, xho[valid])
            oof[held] = scores
        results.append((auroc(y, oof), config, oof))
    best = max(range(len(results)), key=lambda i: (np.nan_to_num(results[i][0], nan=-1.), -i))
    auc, config, oof = results[best]
    prep = RobustPreprocessor(coverage, clip).fit(x)
    estimator = build_estimator(model, config, seed).fit(prep.transform(x).to_numpy(), y)
    return dict(config=config, oof_auroc=auc, grid=[dict(config=c, oof_auroc=a) for a, c, _ in results],
                oof=pd.Series(oof, index=x.index), fitted=Fitted(prep, estimator, model))


def _git(*args):
    return subprocess.run(['git', *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def _check_registration():
    """The amendment and this script must be committed before running (pre-specification)."""
    dirty = _git('status', '--porcelain', '--', AMENDMENT, 'methodology/model_sensitivity.py')
    if dirty:
        raise ValueError(f'Commit the amendment and the script before running:\n{dirty}')
    log = _git('log', '-1', '--format=%H', '--', AMENDMENT)
    if not log:
        raise ValueError('Amendment is not committed')
    return dict(head=_git('rev-parse', 'HEAD'), amendment_sha256=sha256(ROOT / AMENDMENT),
                script_sha256=sha256(Path(__file__)))


def release_directory():
    """Materialized release of the last commit that touched the release marker (read-only use).

    `final_candidate.release_id` demands HEAD == that commit; this post-score analysis reads
    only already-published artifacts, so it locates the directory by the marker commit instead.
    """
    directory = BASE / _git('log', '-1', '--format=%H', '--', 'methodology/final_release.json')
    if not (directory / 'results/predictions.csv').exists():
        raise FileNotFoundError(f'Scored release not found at {directory}')
    return directory


def _train_key(train):
    return hashlib.sha256('|'.join(sorted(train.index.astype(str))).encode()).hexdigest()[:16]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=1000)
    parser.add_argument('--models', default=','.join(MODELS))
    args = parser.parse_args()
    registration = _check_registration()
    directory = release_directory()
    published = directory / 'model_sensitivity'
    if published.exists():
        raise FileExistsError('Model sensitivity already published for this release')
    models = args.models.split(',')
    spec = load_protocol()
    seed, folds = spec['evaluation']['seed'], spec['evaluation']['inner_folds']
    pre = spec['preprocessing']
    settings = (pre['min_coverage'], pre['clip'], spec['estimator']['penalty'])
    predictions = pd.read_csv(directory / 'results/predictions.csv')
    export = directory / 'export'
    status = pd.read_csv(export / 'coverage.csv').set_index('video_id').status
    plan = contract(pd.read_csv(MANIFEST))
    catalog = pd.read_csv(ROOT / spec['representation']['inventory'])
    regional = regional_view(pd.read_parquet(export / 'gold_video_region_dataset.parquet'), catalog.gold_column.tolist())
    ids = plan.loc[plan.partition.ne('excluded'), 'video_id'].unique()
    tables = arm_tables(regional, catalog, ids)
    partial = directory / 'model_sensitivity.partial'
    partial.mkdir(exist_ok=True)
    memory = {}
    scores = {model: [] for model in models}
    thresholds = {model: {arm: {} for arm in ARMS} for model in models}
    selection, timings = [], []
    for family, fold in plan.groupby('family'):
        train = fold[fold.partition.eq('train')].set_index('video_id')
        train = train.loc[~status.loc[train.index].eq('failed')]
        test = fold[fold.partition.eq('inference')].set_index('video_id')
        outcome = predictions[predictions.family.eq(family)].set_index('video_id').reindex(test.index)
        scored = test.index[~status.loc[test.index].eq('failed')]
        key = _train_key(train)
        for model in models:
            frame = outcome.reset_index()[['video_id', 'source_key', 'label']].assign(family=family).set_index('video_id')
            for arm in ARMS:
                cache = partial / f'{model}__{arm}__{family}.pkl'
                if cache.exists():
                    record = pickle.loads(cache.read_bytes())
                else:
                    start = time.time()
                    if (model, arm, key) not in memory:
                        memory[model, arm, key] = select_and_fit(model, tables[arm], train, settings, seed, folds)
                    fit = memory[model, arm, key]
                    y = train.label.loc[fit['oof'].index].eq('Fake').to_numpy()
                    record = dict(thresholds=choose_thresholds(y, fit['oof'].to_numpy()), config=fit['config'],
                                  grid=fit['grid'], oof_auroc=fit['oof_auroc'], seconds=time.time() - start,
                                  scores=fit['fitted'].predict(tables[arm], scored).reindex(test.index))
                    cache.write_bytes(pickle.dumps(record))
                print(f'{family:20s} {model:14s} {arm:9s} {record["config"]} oof_auroc={record["oof_auroc"]:.3f}', flush=True)
                thresholds[model][arm][family] = dict(record['thresholds'], oof_abstentions=0)
                frame[arm] = record['scores'].to_numpy()
                selection.append(dict(model=model, arm=arm, family=family, config=json.dumps(record['config']),
                                      oof_auroc=record['oof_auroc'], grid=json.dumps(record['grid']),
                                      fit_seconds=record['seconds']))
            scores[model].append(frame.reset_index().assign(family=family))
    pieces = {name: [] for name in ('metrics', 'deltas', 'confusion')}
    for model in models:
        rows = pd.concat(scores[model], ignore_index=True)
        metrics, deltas = run_metrics(rows, thresholds[model], args.repeats, seed, arms=ARMS)
        confusion = confusion_table(rows, thresholds[model], arms=ARMS)
        for name, frame in (('metrics', metrics), ('deltas', deltas), ('confusion', confusion)):
            pieces[name].append(frame.assign(model=model))
    flat = pd.DataFrame([dict(model=m, arm=a, family=f, rule=r, **t[r], oof_real=t['oof_real'], oof_fake=t['oof_fake'])
                         for m in models for a in ARMS for f, t in thresholds[m][a].items() for r in ('youden', 'fpr05')])
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp) / 'model_sensitivity'
        write_dataframe_atomic(pd.concat(pieces['metrics'], ignore_index=True), stage / 'metrics.csv')
        write_dataframe_atomic(pd.concat(pieces['deltas'], ignore_index=True), stage / 'arm_deltas.csv')
        write_dataframe_atomic(pd.concat(pieces['confusion'], ignore_index=True), stage / 'confusion.csv')
        write_dataframe_atomic(flat, stage / 'thresholds.csv')
        write_dataframe_atomic(pd.DataFrame(selection), stage / 'selected_hyperparameters.csv')
        import sklearn
        write_json(dict(registration, predictions_sha256=sha256(directory / 'results/predictions.csv'),
                        repeats=args.repeats, seed=seed, inner_folds=folds, models=models, grids=GRIDS,
                        sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__,
                        status='post_hoc_sensitivity_no_model_selection_on_reserved'), stage / 'provenance.json')
        stage.rename(published)
    shutil.rmtree(partial)


if __name__ == '__main__':
    main()
