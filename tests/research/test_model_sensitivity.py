import numpy as np
import pandas as pd
import pytest

pytest.importorskip('sklearn')

from methodology import model_sensitivity as ms  # noqa: E402


def make(n=90, seed=0):
    rng = np.random.default_rng(seed)
    label = np.where(np.arange(n) % 2 == 0, 'Fake', 'Real')
    index = [f'v{i}' for i in range(n)]
    x = pd.DataFrame(rng.normal(size=(n, 6)), index=index, columns=list('abcdef'))
    x['a'] += (label == 'Fake') * 1.5
    x.loc[index[::7], 'b'] = np.nan
    train = pd.DataFrame({'label': label, 'source_key': [f's{i // 2}' for i in range(n)]}, index=index)
    return x, train


@pytest.mark.parametrize('model', ms.MODELS)
def test_scores_point_to_fake_and_oof_is_grouped(model):
    x, train = make()
    fit = ms.select_and_fit(model, x, train, (.6, 10., 1.), 26, 3, grid=ms.GRIDS[model][2:4])
    y = train.label.eq('Fake').to_numpy()
    assert ms.auroc(y, fit['oof'].to_numpy()) > .75
    pred = fit['fitted'].predict(x, x.index)
    assert pred.notna().all() and ms.auroc(y, pred.to_numpy()) > .75
    assert len(fit['grid']) == 2 and fit['config'] in ms.GRIDS[model][2:4]


def test_inner_assignment_never_splits_an_origin():
    _, train = make()
    inner = train.source_key.map(lambda key: ms.inner_fold(key, 26, 3))
    assert inner.groupby(train.source_key).nunique().eq(1).all()


def test_selection_prefers_higher_oof_auroc():
    x, train = make()
    grid = [dict(C=1e-6), dict(C=1.)]
    fit = ms.select_and_fit('logreg', x, train, (.6, 10., 1.), 26, 3, grid=grid)
    assert fit['oof_auroc'] == max(g['oof_auroc'] for g in fit['grid'])
