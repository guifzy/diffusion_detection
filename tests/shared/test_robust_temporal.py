import numpy as np
import pandas as pd

from src.shared.features.robust_temporal import temporal_summaries


def series(values, times=None):
    n = len(values)
    return pd.DataFrame({"x": values, "frame_id": np.arange(n),
                         "timestamp_s": np.arange(n, dtype=float) if times is None else times,
                         "region_source": "detected", "track_id": "face_1"})


def test_constant_acceleration_has_magnitude_despite_zero_dispersion():
    frame = series(np.arange(10, dtype=float) ** 2)
    result, support = temporal_summaries(frame, ["x"], np.arange(10), 1.)
    assert result["temporal__x__d2_std"] == 0
    assert result["temporal__x__d2_abs_median"] == 2
    assert support["temporal__x__d2_n_valid"] == 8


def test_single_second_derivative_does_not_become_stability():
    result, support = temporal_summaries(series([0, 1, 4]), ["x"], np.arange(3), 1.)
    assert np.isnan(result["temporal__x__d2_std"])
    assert support["temporal__x__d2_n_valid"] == 1


def test_missing_observation_and_track_change_are_not_bridged():
    frame = series(np.arange(10, dtype=float))
    frame.loc[4, "x"] = np.nan
    frame.loc[7:, "track_id"] = "face_2"
    _, support = temporal_summaries(frame, ["x"], np.arange(10), 1.)
    assert support["temporal__x__d1_n_valid"] == 6
    frame = frame.drop(index=4)
    _, support = temporal_summaries(frame, ["x"], np.arange(10), 1.)
    assert support["temporal__x__d1_n_valid"] == 6


def test_duplicate_timestamps_and_large_time_gaps_are_invalid():
    frame = series(np.arange(10), times=[0, 1, 1, 3, 4, 5, 6, 7, 8, 100])
    _, support = temporal_summaries(frame, ["x"], np.arange(10), 1.)
    assert support["temporal__x__d1_n_valid"] == 5
