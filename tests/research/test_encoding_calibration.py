import numpy as np
import pandas as pd
import pytest

pytest.importorskip('sklearn')
from methodology import encoding_calibration as ec  # noqa: E402


def test_strata_marks_small_bands_as_unestimated():
    frame = pd.DataFrame(dict(label=['Fake'] * 30 + ['Real'] * 5, score=np.r_[np.linspace(.5, 1, 30), np.linspace(0, .4, 5)],
                              bpp=.05, source_key=[f's{i}' for i in range(35)]))
    row = ec.strata_auroc(frame, 'score', 'bpp', (('low', 0., .07),), 50, 26)[0]
    assert row['n_real'] == 5 and np.isnan(row['auroc'])


def test_strata_perfect_separation_has_unit_auroc():
    frame = pd.DataFrame(dict(label=['Fake'] * 20 + ['Real'] * 20, score=np.r_[np.linspace(.6, 1, 20), np.linspace(0, .4, 20)],
                              bpp=.1, source_key=[f's{i}' for i in range(40)]))
    row = ec.strata_auroc(frame, 'score', 'bpp', (('mid', .07, .15),), 50, 26)[0]
    assert row['auroc'] == 1.0 and row['lo'] > .999


def test_platt_keeps_ranking_and_ece_is_bounded():
    rng = np.random.default_rng(0)
    y = rng.random(400) < .5
    s = y * 1.2 + rng.normal(size=400)
    platt = ec.fit_calibrators(s, y)['platt']
    p = platt(s)
    assert np.all((p >= 0) & (p <= 1)) and abs(ec.auroc(y, p) - ec.auroc(y, s)) < 1e-12
    summary, bins = ec.calibration_rows(y, p)
    assert 0 <= summary['ece5'] <= 1 and len(bins) == 5


def test_frame_rate_parsing():
    assert ec._frame_rate('24/1') == 24 and np.isnan(ec._frame_rate('0/0'))
