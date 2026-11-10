import numpy as np
import pandas as pd

from eda.robust_comparison import evaluate


def test_internal_validation_excludes_commercials_and_held_origins(tmp_path):
    records = []
    for index in range(40):
        for family in ("real", "A", "B", "C"):
            records.append({"video_id": f"{family}_{index}", "region": "fundo", "region_type": "fundo",
                            "target_label": "Real" if family == "real" else "Fake", "is_trainable": True,
                            "df26_scenario": "scenario", "df26_clip_id": str(index),
                            "df26_generator_family": family, "df26_generator_availability": "real" if family == "real" else "open_weight",
                            "df26_allowed_for_training": True, "n_frames": 25, "missing_feature_ratio": 0.,
                            "sobel_signal_mean": index / 40 + (family != "real"),
                            "temporal__sobel_signal__d1_std": index / 40 + .5 * (family != "real")})
    original = pd.DataFrame(records)
    reference = tmp_path / "reference.parquet"
    original.to_parquet(reference, index=False)
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    median = original.rename(columns={"sobel_signal_mean": "sobel_signal_median"})
    median.drop(columns="temporal__sobel_signal__d1_std").to_parquet(candidate / "gold_spatial_median.parquet", index=False)
    median.to_parquet(candidate / "gold_temporal_std.parquet", index=False)
    median.rename(columns={"temporal__sobel_signal__d1_std": "temporal__sobel_signal__d1_abs_median"}).to_parquet(
        candidate / "gold_video_region_dataset.parquet", index=False)
    policy = {"min_coverage": .6, "inner_folds": 3, "seed": 26, "clip": 10., "bootstrap_repeats": 10}
    result = evaluate(reference, candidate, tmp_path / "report", policy)
    assert len(result) == 18
    assignments = pd.read_parquet(tmp_path / "report/assignments.parquet")
    for (_, _), group in assignments.groupby(["outer_family", "inner_fold"]):
        train = group[group.partition.eq("train")]
        valid = group[group.partition.eq("validation")]
        assert set(train.source_key).isdisjoint(valid.source_key)
    assert (result.oof_auc.between(0, 1)).all()
    predictions = pd.read_parquet(tmp_path / "report/oof_predictions.parquet")
    assert len(predictions[predictions.representation.eq("B3")]) > 0
    assert np.isfinite(predictions.score).all()
