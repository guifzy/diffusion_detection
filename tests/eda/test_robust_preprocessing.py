import numpy as np
import pandas as pd
import pytest

from src.ml.preprocessing import RobustPreprocessor, predict_saved_scores
from src.data_engineering.datasets.robust import stage_fingerprints, spatial_audit


def test_preprocessing_flags_extremes_without_removing_them():
    train = pd.DataFrame({"x": [0., 1., 2., 3., 4.], "constant": 1.})
    prep = RobustPreprocessor().fit(train)
    test = pd.DataFrame({"x": [1000., np.nan]})
    transformed = prep.transform(test)
    assert len(transformed) == 2
    assert transformed.iloc[0, 0] > 100
    assert transformed.iloc[1, 0] == 0
    assert prep.flags(test).iloc[0].extreme_fraction == 1
    assert prep.median_["x"] == 2
    assert prep.columns_ == ["x"]


def test_commercials_cannot_fit_transformer():
    with pytest.raises(ValueError, match="Evaluation-only"):
        RobustPreprocessor().fit(pd.DataFrame({"x": [1, 2]}),
                                 pd.DataFrame({"df26_generator_availability": ["real", "commercial"]}))


def test_saved_transformer_and_ridge_replay_identical_scores(tmp_path):
    train = pd.DataFrame({"x": [0., 1., 2., 3.]})
    test = pd.DataFrame({"x": [np.nan, 10.]})
    prep = RobustPreprocessor().fit(train)
    path = tmp_path / "model"
    prep.save(path.with_suffix(".json"))
    coefficients = np.array([.5, .2])
    np.savez(path.with_suffix(".npz"), coefficients=coefficients)
    expected = np.column_stack([np.ones(2), prep.transform(test).to_numpy()]) @ coefficients
    np.testing.assert_allclose(predict_saved_scores(test, path), expected)


def test_temporal_changes_do_not_invalidate_persisted_frames_or_spatial_stage():
    policy = {"min_support": 6, "gap_factor": 1.5, "max_frames": 25, "sample_fps": 5.}
    first = stage_fingerprints("silver-hash", "gold-hash", policy)
    second = stage_fingerprints("silver-hash", "gold-hash", {**policy, "min_support": 8})
    assert first["frame"] == second["frame"]
    assert first["spatial"] == second["spatial"]
    assert first["temporal"] != second["temporal"]
    assert first["gold"] != second["gold"]


def test_local_outlier_flag_preserves_value_and_zero_distinction():
    frame = pd.DataFrame({"frame_id": range(10), "timestamp_s": range(10),
                          "x": [0.] * 8 + [np.nan, 100.]})
    median, audit, flags = spatial_audit(frame, ["x"], np.arange(10))
    assert median["x_median"] == 0
    assert audit.iloc[0].n_missing == 1
    assert audit.iloc[0].n_zero_valid == 8
    assert flags.iloc[0].value == 100
    assert flags.iloc[0].degenerate_iqr


def test_generator_periods_do_not_overwrite_other_saved_models(tmp_path):
    from eda.robust_comparison import ridge

    train = pd.DataFrame({'x': [0., 1., 2., 3.], 'target_label': ['Real', 'Real', 'Fake', 'Fake']})
    test = pd.DataFrame({'x': [.5, 2.5]})
    runs = [tmp_path / 'LTX_2.3_spatial', tmp_path / 'LTX_2.3_combined']
    scores = []
    for index, path in enumerate(runs):
        altered = train.copy()
        if index:
            altered['target_label'] = ['Fake', 'Fake', 'Real', 'Real']
        predicted, _, _ = ridge(altered, test, ['x'], path, {'min_coverage': .6}, 10.)
        scores.append(predicted)
    assert len(list(tmp_path.glob('*.json'))) == 2
    assert len(list(tmp_path.glob('*.npz'))) == 2
    for path, expected in zip(runs, scores):
        np.testing.assert_allclose(predict_saved_scores(test, path), expected)
    assert not np.allclose(scores[0], scores[1])
