import numpy as np
import pandas as pd

from methodology.final_model import FinalEnsemble, Member, fit_platt


class Scorer:
    """Stands in for a fitted model: raw score is the column 'a'."""
    def __init__(self):
        self.prep = type('P', (), {'columns_': ['a']})()

    def predict(self, table, index=None):
        return table['a'] if index is None else table.loc[index, 'a']


def test_platt_is_monotone_and_ensemble_averages_members():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(50, bool), np.ones(50, bool)]
    s = np.r_[rng.normal(-1, 1, 50), rng.normal(1, 1, 50)]
    platt = fit_platt(s, y)
    members = [Member('rf', Scorer(), platt, {}), Member('hist_boosting', Scorer(), platt, {})]
    model = FinalEnsemble(members, ['a'], .5, {})
    out = model.score(pd.DataFrame({'a': [-3., 0., 3.]}, index=['x', 'y', 'z']))
    assert out.ensemble.is_monotonic_increasing
    assert np.allclose(out.ensemble, out.rf)
    assert list(out.label) == ['Real', out.label.iloc[1], 'Fake']


def test_member_abstains_on_all_missing_row():
    platt = fit_platt(np.array([-1., 1.]), np.array([False, True]))
    model = FinalEnsemble([Member('rf', Scorer(), platt, {})], ['a'], .5, {})
    out = model.score(pd.DataFrame({'a': [np.nan]}, index=['x']))
    assert out.label.iloc[0] == 'abstain'
