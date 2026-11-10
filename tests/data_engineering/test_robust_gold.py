import json

import numpy as np
import pandas as pd

from src.data_engineering.datasets.robust import build
from src.data_engineering.datasets.robust_validation import validate


def test_candidate_reuses_silver_and_keeps_commercials_out_of_training(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    reference = []
    for video, availability in (("real", "real"), ("commercial", "commercial")):
        pd.DataFrame({"video_id": video, "region": "fundo", "region_type": "fundo", "track_id": "global",
                      "region_source": "segmented", "frame_id": np.arange(10), "timestamp_s": np.arange(10.),
                      "video_fps": 1., "sample_fps": 1., "frame_count": 10,
                      "sobel_face_magnitude_mean": np.arange(10.) ** 2}).to_parquet(frames / f"{video}.parquet", index=False)
        reference.append({"video_id": video, "region": "fundo", "region_type": "fundo", "track_id": "global",
                          "is_trainable": availability == "real", "quality_flag": "ok", "n_frames": 10,
                          "df26_allowed_for_training": availability == "real",
                          "df26_generator_availability": availability, "target_label": "Real" if video == "real" else "Fake",
                          "sobel_face_magnitude_mean_mean": 28.5,
                          "temporal__sobel_face_magnitude_mean__d1_std": 0.,
                          "temporal__sobel_face_magnitude_mean__d2_std": 0.})
    gold = tmp_path / "reference.parquet"
    pd.DataFrame(reference).to_parquet(gold, index=False)
    policy = {"min_support": 6, "gap_factor": 1.5, "max_frames": 10, "sample_fps": 1.}
    out = tmp_path / "candidate"
    first = build(gold, frames, out, policy)
    assert first["computed"] == 2
    assert validate(out, tmp_path / "validation.json")["status"] == "passed"
    result = pd.read_parquet(out / "gold_training_dataset.parquet")
    assert result.video_id.tolist() == ["real"]
    assert result["temporal__sobel_face_magnitude_mean__d2_abs_median"].iloc[0] == 2
    assert build(gold, frames, out, policy)["reused"] == 2
    spatial = out / "spatial/by_video/real.parquet"
    timestamp = spatial.stat().st_mtime_ns
    build(gold, frames, out, {**policy, "min_support": 9})
    assert spatial.stat().st_mtime_ns == timestamp
    result = pd.read_parquet(out / "gold_training_dataset.parquet")
    assert pd.isna(result["temporal__sobel_face_magnitude_mean__d2_abs_median"].iloc[0])
    stamp = json.loads((out / "checkpoints/by_video/real.json").read_text())
    assert stamp["policy"]["min_support"] == 9
