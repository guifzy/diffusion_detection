import hashlib

import numpy as np
import pandas as pd
import pytest

from methodology import secondary_metrics as sm


def case(seed=0, n=60, ties=False):
    rng = np.random.default_rng(seed)
    y = rng.random(n) < .6
    s = rng.normal(size=n) + 1.2 * y
    if ties:
        s = np.round(s, 1)
    return y, s, rng.integers(0, 3, n).astype(float)


def brute_auc(y, s, w):
    num = sum(wi * wj * ((si > sj) + .5 * (si == sj)) for yi, si, wi in zip(y, s, w) if yi
              for yj, sj, wj in zip(y, s, w) if not yj)
    return num / (w[y].sum() * w[~y].sum())


def brute_ap(y, s):
    previous, total = 0., 0.
    for t in sorted(set(s), reverse=True):
        called = s >= t
        recall = (called & y).sum() / y.sum()
        total += (recall - previous) * (called & y).sum() / called.sum()
        previous = recall
    return total


@pytest.mark.parametrize('ties', [False, True])
def test_ap_and_auc_match_references(ties):
    for seed in range(5):
        y, s, w = case(seed, ties=ties)
        assert sm.average_precision(y, s, np.ones(len(y))) == pytest.approx(brute_ap(y, s))
        if w[y].sum() and w[~y].sum():
            assert sm._weighted_auc(y, s, w) == pytest.approx(brute_auc(y, s, w))
    sk = pytest.importorskip('sklearn.metrics')
    y, s, _ = case(9, ties=ties)
    assert sm.partial_auc(y, s, np.ones(len(y)), .1) == pytest.approx(sk.roc_auc_score(y, s, max_fpr=.1))


def test_partial_auc_hand_example():
    y = np.array([1, 1, 0, 0], bool)
    s = np.array([.9, .2, .5, .1])
    assert sm.partial_auc(y, s, np.ones(4), .1) == pytest.approx(.5 * (1 + (.05 - .005) / .095))


def test_eer_and_tpr_at_fpr_on_known_curve():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0], bool)
    s = np.array([.9, .8, .7, .3, .6, .2, .1, .0])
    w = np.ones(8)
    # One fake (0.3) is below one real (0.6): FNR=.25 and FPR=.25 at the crossing.
    assert sm.equal_error_rate(y, s, w) == pytest.approx(.25)
    assert sm.tpr_at_fpr(y, s, w, .0) == .75
    assert sm.tpr_at_fpr(y, s, w, .25) == 1.0
    perfect = np.array([.9, .8, .7, .6, .3, .2, .1, .0])
    assert sm.equal_error_rate(y, perfect, w) == 0.
    assert sm.partial_auc(y, perfect, w) == pytest.approx(1.)
    assert sm.partial_auc(y, s[::-1] * 0 + .5, w) == pytest.approx(.5)


def test_confusion_and_threshold_metrics():
    y = np.array([1, 1, 1, 0, 0, 0, 0], bool)
    s = np.array([.9, .6, .2, .7, .1, .1, .0])
    c = sm.confusion(y, s, np.ones(7), .5)
    assert (c['tp'], c['fp'], c['tn'], c['fn']) == (2, 1, 3, 1)
    m = sm.threshold_metrics(c)
    assert m['tpr'] == pytest.approx(2 / 3) and m['tnr'] == .75 and m['fpr'] == .25
    assert m['precision'] == pytest.approx(2 / 3) and m['balanced_accuracy'] == pytest.approx((2 / 3 + .75) / 2)
    assert m['mcc'] == pytest.approx((2 * 3 - 1 * 1) / np.sqrt(3 * 3 * 4 * 4))
    assert m['hter'] == pytest.approx((.25 + 1 / 3) / 2)


def test_thresholds_use_only_given_scores_and_break_ties():
    y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1], bool)
    s = np.concatenate([np.linspace(0, .5, 20), [.2, .6, .7, .9]])
    t = sm.choose_thresholds(y, s)
    assert t['oof_real'] == 20 and t['oof_fake'] == 4
    # FPR <= 5% allows one real above t; the smallest candidate satisfying it is chosen.
    assert t['fpr05']['oof_fpr'] <= .05
    assert t['youden']['oof_tpr'] - t['youden']['oof_fpr'] >= t['fpr05']['oof_tpr'] - t['fpr05']['oof_fpr'] - 1e-12
    with pytest.raises(ValueError):
        sm.choose_thresholds(np.ones(4, bool), np.arange(4.))
    # Missing scores (abstentions) are ignored, never imputed.
    assert sm.choose_thresholds(np.append(y, True), np.append(s, np.nan))['oof_fake'] == 4


def test_inner_fold_is_the_frozen_hash_rule():
    key = 'Studio_Interview/abc_1'
    digest = hashlib.sha256(f'robust-inner:26:{key}'.encode()).digest()
    assert sm.inner_fold(key, 26, 3) == int.from_bytes(digest[:8], 'big') % 3


def test_oof_scores_never_fit_on_their_own_origin(monkeypatch):
    seen = []

    def fake(table, train, test, settings, quality=False):
        seen.append((set(train.source_key), set(train.loc[test].source_key) if False else None))
        out = pd.Series(np.nan, index=test)
        out[:] = .5
        return out
    monkeypatch.setattr(sm, 'tabular_score', fake)
    train = pd.DataFrame(dict(source_key=[f's{i // 2}' for i in range(12)], label=['Real', 'Fake'] * 6),
                         index=[f'v{i}' for i in range(12)])
    held_sets = []
    original = sm.tabular_score

    def spy(table, tr, test, settings, quality=False):
        held_sets.append((set(tr.source_key), set(train.loc[test, 'source_key'])))
        return original(table, tr, test, settings, quality)
    monkeypatch.setattr(sm, 'tabular_score', spy)
    scores = sm.oof_scores(pd.DataFrame(index=train.index), train, (.6, 10, 1.), 26, 3)
    assert scores.notna().all() and held_sets
    assert all(not (fit & held) for fit, held in held_sets)


def synthetic_rows(seed=1):
    rng = np.random.default_rng(seed)
    records = []
    for family in [*sm.FAMILIES, 'Veo_3.1']:
        for origin in range(40):
            for label in ['Real', 'Fake']:
                if label == 'Fake' and family == 'Veo_3.1' and origin >= 20:
                    continue
                shift = 1.5 if label == 'Fake' else 0
                records.append(dict(video_id=f'{family}{origin}{label}', source_key=f'o{origin}', label=label,
                                    family=family, spatial=rng.normal() + shift, combined=rng.normal() + shift + .5 * (label == 'Fake')))
    rows = pd.DataFrame(records)
    rows.loc[rows.index[3], 'combined'] = np.nan  # an abstention
    return rows


def synthetic_thresholds(rows):
    return {arm: {f: {'youden': {'threshold': .8}, 'fpr05': {'threshold': 1.8}} for f in rows.family.unique()}
            for arm in ['spatial', 'combined']}


def test_run_metrics_reports_macros_intervals_and_deltas():
    rows = synthetic_rows()
    metrics, deltas = sm.run_metrics(rows, synthetic_thresholds(rows), repeats=50, arms=('spatial', 'combined'))
    open_macro = metrics[(metrics.group == 'open') & (metrics.family == 'macro') & (metrics.arm == 'combined')
                         & (metrics.rule == 'youden')].iloc[0]
    assert open_macro.auroc_lo <= open_macro.auroc <= open_macro.auroc_hi
    assert set(metrics.group) >= {'open', 'commercial', 'worst_case_abstention_as_error'}
    assert (deltas.group.isin(['open', 'commercial'])).all() and {'auroc', 'mcc'} <= set(deltas.metric)
    # Deterministic under the fixed seed.
    again, _ = sm.run_metrics(rows, synthetic_thresholds(rows), repeats=50, arms=('spatial', 'combined'))
    pd.testing.assert_frame_equal(metrics, again)
    # Abstentions are excluded from scored metrics and appear in the confusion table.
    table = sm.confusion_table(rows, synthetic_thresholds(rows), arms=('combined',))
    assert table[table.rule.eq('youden')].abstentions.sum() == 1
    assert (table.scored + table.abstentions == table.planned).all()


def test_worst_case_counts_abstentions_as_errors():
    rows = synthetic_rows()
    thr = synthetic_thresholds(rows)
    metrics, _ = sm.run_metrics(rows, thr, repeats=5, arms=('combined',))
    base = metrics[(metrics.group == 'open') & (metrics.arm == 'combined') & (metrics.rule == 'youden')
                   & (metrics.family == sm.FAMILIES[0])].iloc[0]
    worst = metrics[(metrics.group == 'worst_case_abstention_as_error') & (metrics.family == sm.FAMILIES[0])
                    & (metrics.rule == 'youden') & (metrics.arm == 'combined')].iloc[0]
    assert worst.accuracy <= base.accuracy + 1e-12
