"""Secondary metrics and training-only thresholds (amendment 1), computed after `score`.

Lives outside `src/` on purpose: editing `src/` would change the execution key.
Reads the published `results/predictions.csv`; never alters it. All thresholds come
from out-of-fold scores of each fold's *training* population; reserved and commercial
scores are only compared against frozen thresholds.
"""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from eda.df26_eda import _weighted_auc
from src.data_engineering.cohort_contract import contract
from src.data_engineering.final_candidate import BASE, MANIFEST, release_id
from src.ml.regional import REGION_TYPES, regional_view
from src.research.protocol import ROOT, load_protocol, sha256
from src.research.regional_comparison import tabular_score
from src.research.temporal_development import arm_tables
from src.research.temporal_endpoint import FAMILIES
from src.shared.core.io_utils import write_dataframe_atomic, write_json

AMENDMENT = 'docs/emenda_metricas_limiar.md'
ARMS = ('spatial', 'combined', 'Q_availability')
SCALAR = ['auroc', 'ap', 'eer', 'pauc_fpr10', 'tpr', 'tnr', 'fpr', 'fnr', 'precision', 'npv', 'f1',
          'balanced_accuracy', 'mcc', 'accuracy', 'hter', 'tpr_at_fpr05', 'tpr_at_fpr10']
RULES = ('youden', 'fpr05')


# ---------------------------------------------------------------- weighted curve primitives

def _counts(y, s, w):
    """Aggregate weighted positives/negatives per distinct score, highest score first."""
    order = np.argsort(-s, kind='stable')
    y, s, w = y[order], s[order], w[order]
    _, first = np.unique(-s, return_index=True)
    pos = np.add.reduceat(w * y, first)
    neg = np.add.reduceat(w * (~y), first)
    return pos, neg


def roc_points(y, s, w):
    """Cumulative (FPR, TPR) from threshold above max (0,0) to below min (1,1)."""
    pos, neg = _counts(y, s, w)
    p, n = pos.sum(), neg.sum()
    if p <= 0 or n <= 0:
        return None
    tpr = np.concatenate([[0.], np.cumsum(pos) / p])
    fpr = np.concatenate([[0.], np.cumsum(neg) / n])
    return fpr, tpr, pos, neg


def average_precision(y, s, w):
    curve = roc_points(y, s, w)
    if curve is None:
        return float('nan')
    _, _, pos, neg = curve
    tp, fp = np.cumsum(pos), np.cumsum(neg)
    with np.errstate(invalid='ignore', divide='ignore'):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 0.)
    recall = tp / pos.sum()
    return float(np.sum(np.diff(np.concatenate([[0.], recall])) * precision))


def equal_error_rate(y, s, w):
    curve = roc_points(y, s, w)
    if curve is None:
        return float('nan')
    fpr, tpr, _, _ = curve
    fnr = 1 - tpr
    gap = fpr - fnr  # nondecreasing from -1 to 1 along the curve
    k = int(np.argmax(gap >= 0))
    if gap[k] == 0 or k == 0:
        return float(fpr[k])
    t = -gap[k - 1] / (gap[k] - gap[k - 1])
    return float(fpr[k - 1] + t * (fpr[k] - fpr[k - 1]))


def partial_auc(y, s, w, max_fpr=.1):
    """McClish-standardized partial AUC over FPR <= max_fpr (0.5 = chance, 1 = perfect)."""
    curve = roc_points(y, s, w)
    if curve is None:
        return float('nan')
    fpr, tpr, _, _ = curve
    keep = fpr <= max_fpr
    x = np.append(fpr[keep], max_fpr)
    cut = np.interp(max_fpr, fpr, tpr)
    v = np.append(tpr[keep], cut)
    area = float(np.sum(np.diff(x) * (v[1:] + v[:-1]) / 2))
    low, high = max_fpr ** 2 / 2, max_fpr
    return .5 * (1 + (area - low) / (high - low))


def tpr_at_fpr(y, s, w, target):
    """Largest TPR among observed operating points with FPR <= target (no interpolation)."""
    curve = roc_points(y, s, w)
    if curve is None:
        return float('nan')
    fpr, tpr, _, _ = curve
    return float(tpr[fpr <= target + 1e-12].max())


# ---------------------------------------------------------------- thresholds

def choose_thresholds(y, s):
    """Training-only thresholds from out-of-fold scores (Fake positive; score >= t is Fake)."""
    s, y = np.asarray(s, float), np.asarray(y, bool)
    keep = np.isfinite(s)
    s, y = s[keep], y[keep]
    if y.all() or not y.any():
        raise ValueError('Out-of-fold scores need both classes to define a threshold')
    unique = np.unique(s)
    candidates = np.concatenate([(unique[1:] + unique[:-1]) / 2, [unique[-1] + 1.]])
    pos, neg = y.sum(), (~y).sum()
    tpr = np.array([(s[y] >= t).sum() / pos for t in candidates])
    fpr = np.array([(s[~y] >= t).sum() / neg for t in candidates])
    youden = tpr - fpr
    best = np.flatnonzero(youden == youden.max())
    # Ties: lowest FPR, then highest threshold.
    best = best[np.lexsort((-candidates[best], fpr[best]))][0]
    admissible = np.flatnonzero(fpr <= .05 + 1e-12)
    fp5 = admissible.min()  # candidates ascend, so the smallest satisfying FPR <= 5%
    return {'youden': dict(threshold=float(candidates[best]), oof_tpr=float(tpr[best]), oof_fpr=float(fpr[best])),
            'fpr05': dict(threshold=float(candidates[fp5]), oof_tpr=float(tpr[fp5]), oof_fpr=float(fpr[fp5])),
            'oof_real': int(neg), 'oof_fake': int(pos)}


# ---------------------------------------------------------------- metrics

def confusion(y, s, w, threshold):
    decision = s >= threshold
    return dict(tp=float(np.sum(w * (y & decision))), fp=float(np.sum(w * (~y & decision))),
                tn=float(np.sum(w * (~y & ~decision))), fn=float(np.sum(w * (y & ~decision))))


def _ratio(a, b):
    return float(a / b) if b > 0 else float('nan')


def threshold_metrics(c):
    tp, fp, tn, fn = c['tp'], c['fp'], c['tn'], c['fn']
    tpr, tnr = _ratio(tp, tp + fn), _ratio(tn, tn + fp)
    precision = _ratio(tp, tp + fp)
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return dict(tpr=tpr, tnr=tnr, fpr=1 - tnr, fnr=1 - tpr, precision=precision, npv=_ratio(tn, tn + fn),
                f1=_ratio(2 * tp, 2 * tp + fp + fn), balanced_accuracy=(tpr + tnr) / 2,
                mcc=float((tp * tn - fp * fn) / denominator) if denominator > 0 else float('nan'),
                accuracy=_ratio(tp + tn, tp + fp + tn + fn), hter=((1 - tnr) + (1 - tpr)) / 2)


def fold_metrics(y, s, w, thresholds):
    """Threshold-free and threshold-dependent metrics for one fold/arm under `w` weights."""
    if w[y].sum() <= 0 or w[~y].sum() <= 0:
        return None
    free = dict(auroc=float(_weighted_auc(y, s, w)), ap=average_precision(y, s, w),
                eer=equal_error_rate(y, s, w), pauc_fpr10=partial_auc(y, s, w, .1),
                tpr_at_fpr05=tpr_at_fpr(y, s, w, .05), tpr_at_fpr10=tpr_at_fpr(y, s, w, .10))
    out = {'free': free}
    for rule in RULES:
        c = confusion(y, s, w, thresholds[rule]['threshold'])
        out[rule] = dict(threshold_metrics(c), **c)
    return out


def flatten(metrics, rule):
    row = dict(metrics['free'])
    row.update({k: v for k, v in metrics[rule].items() if k in SCALAR})
    return row


# ---------------------------------------------------------------- out-of-fold training scores

def inner_fold(source_key, seed, folds):
    digest = hashlib.sha256(f'robust-inner:{seed}:{source_key}'.encode()).digest()
    return int.from_bytes(digest[:8], 'big') % folds


def availability_table(combined):
    """Q control: share of finite combined-arm descriptors per region type, no signal values."""
    kinds = [kind for kind in REGION_TYPES if any(c.startswith(kind + '__') for c in combined.columns)]
    return pd.DataFrame({kind: combined[[c for c in combined.columns if c.startswith(kind + '__')]]
                         .notna().mean(axis=1) for kind in kinds})


def oof_scores(table, train, settings, seed, folds, quality=False):
    """Fit on the other inner folds (grouped by origin) and score each held-out inner fold."""
    assignment = train.source_key.map(lambda key: inner_fold(key, seed, folds))
    scores = pd.Series(np.nan, index=train.index)
    for fold in sorted(assignment.unique()):
        held = assignment.eq(fold)
        scores.loc[held] = tabular_score(table, train.loc[~held], train.index[held], settings, quality=quality).to_numpy()
    return scores


def threshold_for(table, train, settings, seed, folds, quality=False):
    oof = oof_scores(table, train, settings, seed, folds, quality=quality)
    y = train.label.eq('Fake').to_numpy()
    out = choose_thresholds(y, oof.to_numpy())
    out['oof_abstentions'] = int(oof.isna().sum())
    return out


# ---------------------------------------------------------------- bootstrap and assembly

def _fold_groups(rows, arm):
    """One entry per fold: aligned arrays for scored videos, plus abstentions for worst-case."""
    groups = {}
    for family, fold in rows.groupby('family'):
        scored = fold[fold[arm].notna()]
        groups[family] = (scored.label.eq('Fake').to_numpy(), scored[arm].to_numpy(float),
                          scored.source_index.to_numpy())
    return groups


def evaluate_arm(rows, arm, thresholds, repeats=1000, seed=26):
    """Point estimates, macro means and conditional percentile intervals for one arm."""
    groups = _fold_groups(rows, arm)
    n_sources = int(rows.source_index.max()) + 1
    families = sorted(groups)

    def compute(weights):
        result = {}
        for family in families:
            y, s, idx = groups[family]
            result[family] = fold_metrics(y, s, weights[idx].astype(float), thresholds[family])
        return result

    point = compute(np.ones(n_sources))
    # Worst case for threshold metrics: an abstention counts as an error of its class.
    worst = {}
    for family in families:
        fold = rows[rows.family.eq(family)]
        thr = thresholds[family]
        y_all = fold.label.eq('Fake').to_numpy()
        s_all = fold[arm].to_numpy(float)
        decision = np.where(np.isnan(s_all), ~y_all, False)  # abstained: wrong decision
        for rule in RULES:
            call = np.where(np.isnan(s_all), decision, s_all >= thr[rule]['threshold'])
            c = dict(tp=float(np.sum(y_all & call)), fp=float(np.sum(~y_all & call)),
                     tn=float(np.sum(~y_all & ~call)), fn=float(np.sum(y_all & ~call)))
            worst.setdefault(family, {})[rule] = threshold_metrics(c)
    rng = np.random.default_rng(seed)
    draws = {family: [] for family in families}
    attempted = 0
    for _ in range(repeats):
        weights = np.bincount(rng.integers(n_sources, size=n_sources), minlength=n_sources)
        attempted += 1
        sampled = compute(weights)
        for family in families:
            draws[family].append(sampled[family])
    return point, worst, draws, attempted


def summarize(point, draws, group, rule):
    """Rows for each fold and a macro row, with percentile 95% intervals."""
    records = []
    macro_point = {name: [] for name in SCALAR}
    macro_draws = None
    for family in group:
        if point[family] is None:
            continue
        values = flatten(point[family], rule)
        sampled = [flatten(d, rule) for d in draws[family] if d is not None]
        records.append(dict(family=family, rule=rule, n_valid_replicates=len(sampled),
                            **{k: values[k] for k in SCALAR if k in values},
                            **{k + '_lo': _quantile(sampled, k, .025) for k in SCALAR if k in values},
                            **{k + '_hi': _quantile(sampled, k, .975) for k in SCALAR if k in values}))
        for name in SCALAR:
            if name in values:
                macro_point[name].append(values[name])
    complete = [f for f in group if point[f] is not None]
    if complete and len(complete) == len(group):
        reps = len(draws[group[0]])
        valid = [i for i in range(reps) if all(draws[f][i] is not None for f in group)]
        macro = dict(family='macro', rule=rule, n_valid_replicates=len(valid))
        for name in SCALAR:
            if name not in macro_point or not macro_point[name]:
                continue
            macro[name] = float(np.nanmean(macro_point[name]))
            stack = [np.nanmean([flatten(draws[f][i], rule)[name] for f in group]) for i in valid]
            macro[name + '_lo'], macro[name + '_hi'] = (float(v) for v in np.nanquantile(stack, [.025, .975])) if stack else (np.nan, np.nan)
        records.append(macro)
    return records


def _quantile(sampled, key, q):
    values = np.array([row[key] for row in sampled if key in row], float)
    values = values[np.isfinite(values)]
    return float(np.quantile(values, q)) if len(values) else float('nan')


def paired_delta(draws_a, draws_b, point_a, point_b, group, rule, metric):
    """Descriptive combined - spatial contrast for a metric, same origin resamples."""
    complete = all(point_a[f] is not None and point_b[f] is not None for f in group)
    if not complete:
        return None
    pa = np.mean([flatten(point_b[f], rule)[metric] - flatten(point_a[f], rule)[metric] for f in group])
    diffs = []
    for i in range(len(draws_a[group[0]])):
        if all(draws_a[f][i] is not None and draws_b[f][i] is not None for f in group):
            diffs.append(np.mean([flatten(draws_b[f][i], rule)[metric] - flatten(draws_a[f][i], rule)[metric] for f in group]))
    lo, hi = np.nanquantile(diffs, [.025, .975]) if diffs else (np.nan, np.nan)
    return dict(metric=metric, rule=rule, delta=float(pa), lo=float(lo), hi=float(hi), valid_replicates=len(diffs))


def run_metrics(rows, thresholds, repeats=1000, seed=26, open_families=FAMILIES, arms=ARMS):
    """`rows`: one record per planned reserved video and fold, with arm score columns (NaN = none)."""
    rows = rows.copy()
    sources, rows['source_index'] = np.unique(rows.source_key, return_inverse=True)
    commercial = sorted(set(rows.family) - set(open_families))
    results, evaluated = [], {}
    for arm in arms:
        if arm not in rows.columns:
            continue
        point, worst, draws, attempted = evaluate_arm(rows, arm, thresholds[arm], repeats, seed)
        evaluated[arm] = (point, draws)
        for label, group in (('open', sorted(open_families)), ('commercial', commercial)):
            group = [f for f in group if f in point]
            for rule in RULES:
                for record in summarize(point, draws, group, rule):
                    results.append(dict(arm=arm, group=label, bootstrap_repeats=attempted, **record))
        for family, by_rule in worst.items():
            for rule, values in by_rule.items():
                results.append(dict(arm=arm, group='worst_case_abstention_as_error', family=family, rule=rule,
                                    **{k: v for k, v in values.items()}))
    deltas = []
    if 'spatial' in evaluated and 'combined' in evaluated:
        for label, group in (('open', sorted(open_families)), ('commercial', commercial)):
            group = [f for f in group if f in evaluated['spatial'][0]]
            for rule in RULES:
                for metric in ['auroc', 'ap', 'pauc_fpr10', 'balanced_accuracy', 'mcc', 'tpr_at_fpr05']:
                    d = paired_delta(evaluated['spatial'][1], evaluated['combined'][1], evaluated['spatial'][0],
                                     evaluated['combined'][0], group, rule, metric)
                    if d:
                        deltas.append(dict(group=label, **d))
    return pd.DataFrame(results), pd.DataFrame(deltas)


def confusion_table(rows, thresholds, arms=ARMS):
    records = []
    for arm in arms:
        if arm not in rows.columns:
            continue
        for family, fold in rows.groupby('family'):
            scored = fold[fold[arm].notna()]
            y = scored.label.eq('Fake').to_numpy()
            s = scored[arm].to_numpy(float)
            for rule in RULES:
                c = confusion(y, s, np.ones(len(scored)), thresholds[arm][family][rule]['threshold'])
                records.append(dict(arm=arm, family=family, rule=rule, threshold=thresholds[arm][family][rule]['threshold'],
                                    planned=len(fold), scored=len(scored), abstentions=int(len(fold) - len(scored)),
                                    **{k: int(v) for k, v in c.items()}))
    return pd.DataFrame(records)


# ---------------------------------------------------------------- orchestration

def _check_amendment():
    marker = json.loads((ROOT / 'methodology/final_release.json').read_text())
    entry = {item['path']: item for item in marker.get('amendments', [])}.get(AMENDMENT)
    if not entry or entry['sha256'] != sha256(ROOT / AMENDMENT) or entry.get('script_sha256') != sha256(Path(__file__)):
        raise ValueError('Amendment or script differs from the registered release marker')
    if entry.get('status') != 'approved':
        raise ValueError('Amendment is not approved in the release marker')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=1000)
    args = parser.parse_args()
    directory = BASE / release_id()
    _check_amendment()
    published = directory / 'secondary_metrics'
    if published.exists():
        raise FileExistsError('Secondary metrics already published for this release')
    spec = load_protocol()
    seed, folds = spec['evaluation']['seed'], spec['evaluation']['inner_folds']
    pre = spec['preprocessing']
    settings = (pre['min_coverage'], pre['clip'], spec['estimator']['penalty'])
    predictions = pd.read_csv(directory / 'results/predictions.csv')
    export = directory / 'export'
    ledger = pd.read_csv(export / 'coverage.csv')
    status = ledger.set_index('video_id').status
    plan = contract(pd.read_csv(MANIFEST))
    catalog = pd.read_csv(ROOT / spec['representation']['inventory'])
    regional = regional_view(pd.read_parquet(export / 'gold_video_region_dataset.parquet'), catalog.gold_column.tolist())
    ids = plan.loc[plan.partition.ne('excluded'), 'video_id'].unique()
    tables = arm_tables(regional, catalog, ids)
    tables['Q_availability'] = availability_table(tables['combined'])
    thresholds = {arm: {} for arm in tables}
    rows = []
    for family, fold in plan.groupby('family'):
        train = fold[fold.partition.eq('train')].set_index('video_id')
        train = train.loc[~status.loc[train.index].eq('failed')]
        test = fold[fold.partition.eq('inference')].set_index('video_id')
        outcome = predictions[predictions.family.eq(family)].set_index('video_id').reindex(test.index)
        scored = test.index[~status.loc[test.index].eq('failed')]
        for arm, table in tables.items():
            quality = arm == 'Q_availability'
            thresholds[arm][family] = threshold_for(table, train, settings, seed, folds, quality=quality)
            recomputed = tabular_score(table, train, scored, settings, quality=quality)
            if arm in outcome and not np.allclose(recomputed.to_numpy(float), outcome.loc[scored, arm].to_numpy(float),
                                                  rtol=1e-9, atol=1e-12, equal_nan=True):
                raise ValueError(f'Recomputed scores differ from published predictions: {family}/{arm}')
            outcome[arm] = recomputed.reindex(test.index)
        frame = outcome.reset_index()[['video_id', 'source_key', 'label', *tables]].assign(family=family)
        rows.append(frame)
    rows = pd.concat(rows, ignore_index=True)
    metrics, deltas = run_metrics(rows, thresholds, args.repeats, seed)
    confusion_rows = confusion_table(rows, thresholds)
    flat_thresholds = pd.DataFrame([dict(arm=arm, family=f, rule=rule, **{k: v for k, v in t[rule].items()},
                                         oof_real=t['oof_real'], oof_fake=t['oof_fake'],
                                         oof_abstentions=t['oof_abstentions'])
                                    for arm, by in thresholds.items() for f, t in by.items() for rule in RULES])
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp) / 'secondary_metrics'
        write_dataframe_atomic(metrics, stage / 'metrics.csv')
        write_dataframe_atomic(deltas, stage / 'arm_deltas.csv')
        write_dataframe_atomic(confusion_rows, stage / 'confusion.csv')
        write_dataframe_atomic(flat_thresholds, stage / 'thresholds.csv')
        write_json(dict(amendment_sha256=sha256(ROOT / AMENDMENT), script_sha256=sha256(Path(__file__)),
                        predictions_sha256=sha256(directory / 'results/predictions.csv'), repeats=args.repeats,
                        seed=seed, inner_folds=folds, status='secondary_descriptive_no_operational_claim'),
                   stage / 'provenance.json')
        stage.rename(published)


if __name__ == '__main__':
    main()
