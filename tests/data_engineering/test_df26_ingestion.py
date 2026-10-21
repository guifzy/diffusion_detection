from __future__ import annotations

import pandas as pd

from src.config import config_fingerprint
from src.data_engineering.datasets.gold import _features_are_current
from src.data_engineering.ingestion.df26 import build_df26_manifest
from src.shared.core.io_utils import write_dataframe_atomic
from src.shared.core.paths import (
    metadata_path_for_video,
    silver_frame_features_path,
    silver_temporal_feature_part_path,
    silver_video_feature_part_path,
)


def test_build_df26_manifest_preserves_training_roles_and_logos_splits(tmp_path) -> None:
    dataset_dir = tmp_path / "df26"
    metadata_dir = dataset_dir / "metadata"
    metadata_dir.mkdir(parents=True)

    rows = [
        {"path": "real/Studio_Interview/clip001.mp4"},
        {"path": "fake/Studio_Interview/HunyuanVideo 1.5 I2V/clip001.mp4"},
        {"path": "fake/Studio_Interview/LTX_2.3_distilled_i2v/clip001.mp4"},
        {"path": "fake/Studio_Interview/Wan_2.2_14b_i2v/clip001.mp4"},
        {"path": "fake/Studio_Interview/Kling_3.0/clip001.mp4"},
    ]
    pd.DataFrame(rows).to_csv(metadata_dir / "videos.csv", index=False)
    for row in rows:
        path = dataset_dir / row["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"not-a-real-video")

    manifest_path = tmp_path / "bronze_manifest_df26.csv"
    splits_path = tmp_path / "df26_logos_splits.csv"
    manifest, splits = build_df26_manifest(dataset_dir, manifest_path, splits_path)

    assert manifest_path.exists()
    assert splits_path.exists()
    assert set(manifest["label"]) == {"Real", "Fake"}
    assert set(manifest["source_type"]) == {"dataset_local"}

    commercial = manifest[manifest["df26_generator"].eq("Kling_3.0")].iloc[0]
    assert commercial["df26_training_role"] == "commercial_evaluation_only"
    assert commercial["df26_allowed_for_training"] == False  # noqa: E712

    open_weight = manifest[manifest["df26_generator"].eq("HunyuanVideo 1.5 I2V")].iloc[0]
    assert open_weight["df26_training_role"] == "open_weight_trainable"
    assert open_weight["df26_allowed_for_training"] == True  # noqa: E712
    assert open_weight["df26_generator_canonical"] == "HunyuanVideo_1.5_14b_i2v"

    held_out = splits[
        splits["df26_logos_fold"].eq("logos_leave_HunyuanVideo_1.5")
        & splits["df26_generator"].eq("HunyuanVideo 1.5 I2V")
    ].iloc[0]
    assert held_out["dataset_split"] == "test"

    commercial_split = splits[
        splits["df26_logos_fold"].eq("logos_leave_HunyuanVideo_1.5")
        & splits["df26_generator"].eq("Kling_3.0")
    ].iloc[0]
    assert commercial_split["dataset_split"] == "holdout_commercial"


def test_df26_artifacts_use_manifest_video_id_when_filenames_collide(tmp_path) -> None:
    first_video = tmp_path / "generator_a" / "clip001.mp4"
    second_video = tmp_path / "generator_b" / "clip001.mp4"
    first_id = "df26__fake__scenario__generator_a__clip001"
    second_id = "df26__fake__scenario__generator_b__clip001"

    first_metadata = metadata_path_for_video(first_video, tmp_path / "metadata", first_id)
    second_metadata = metadata_path_for_video(second_video, tmp_path / "metadata", second_id)
    first_features = silver_frame_features_path(first_video, tmp_path / "silver", first_id)
    second_features = silver_frame_features_path(second_video, tmp_path / "silver", second_id)
    first_static_part = silver_video_feature_part_path(first_video, tmp_path / "silver", first_id)
    second_static_part = silver_video_feature_part_path(second_video, tmp_path / "silver", second_id)
    first_temporal_part = silver_temporal_feature_part_path(first_video, tmp_path / "silver", first_id)
    second_temporal_part = silver_temporal_feature_part_path(second_video, tmp_path / "silver", second_id)

    assert first_metadata != second_metadata
    assert first_features != second_features
    assert first_static_part != second_static_part
    assert first_temporal_part != second_temporal_part
    assert first_id in first_metadata.name
    assert second_id in second_metadata.name


def test_config_fingerprints_distinguish_signal_and_runtime_configuration() -> None:
    signal = {"groups": "abcde", "max_frames": 25, "sample_fps": 5.0, "temporal_min_points": 3}
    assert config_fingerprint(signal) == config_fingerprint(signal)
    assert config_fingerprint(signal) != config_fingerprint({**signal, "max_frames": 20})
    assert config_fingerprint({"feature_workers": 1}) != config_fingerprint({"feature_workers": 2})


def test_empty_temporal_checkpoint_is_reusable_when_its_signal_configuration_matches(tmp_path) -> None:
    path = tmp_path / "temporal.parquet"
    fingerprint = "signal-config"
    write_dataframe_atomic(
        pd.DataFrame({"video_id": pd.Series(dtype="str"), "feature_config_fingerprint": pd.Series(dtype="str")}),
        path,
        index=False,
    )

    assert _features_are_current(path, "video-a", fingerprint, allow_empty=True)
    assert not _features_are_current(path, "video-a", fingerprint, allow_empty=False)
