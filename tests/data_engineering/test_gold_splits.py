from __future__ import annotations

import pandas as pd
import pyarrow as pa

from src.data_engineering.datasets.gold import (
    _materialize_feature_parts,
    _select_gold_signals,
    _selected_static_columns,
    assign_dataset_splits,
    build_video_level_gold_dataset,
)


def test_static_projection_keeps_only_gold_signals_and_controls() -> None:
    schema = pa.schema([
        ("video_id", pa.string()), ("region", pa.string()),
        ("sobel_face_mean", pa.float64()), ("sobel_face_std", pa.float64()),
        ("n_frames", pa.int64()), ("df26_allowed_for_training", pa.bool_()),
    ])
    assert _selected_static_columns(schema) == [
        "video_id", "region", "sobel_face_mean", "n_frames", "df26_allowed_for_training"
    ]


def test_assign_dataset_splits_is_reproducible() -> None:
    df = pd.DataFrame(
        {
            "video_id": [f"v{i}" for i in range(20)],
            "target_label": ["Real", "Fake"] * 10,
            "is_trainable": [True] * 20,
        }
    )

    first = assign_dataset_splits(df)
    second = assign_dataset_splits(df)

    assert first.tolist() == second.tolist()
    assert set(first.unique()) <= {"train", "validation", "test", "unassigned"}


def test_assign_dataset_splits_keeps_non_trainable_unassigned() -> None:
    df = pd.DataFrame(
        {
            "video_id": ["a", "b"],
            "target_label": ["Real", "Fake"],
            "is_trainable": [True, False],
        }
    )

    splits = assign_dataset_splits(df)

    assert splits.loc[1] == "unassigned"


def test_build_video_level_gold_dataset_collapses_regions_to_video_rows() -> None:
    region_dataset = pd.DataFrame(
        {
            "video_id": ["v1", "v1", "v2"],
            "region": ["rosto_completo_1", "fundo", "rosto_completo_1"],
            "region_type": ["rosto_completo", "fundo", "rosto_completo"],
            "track_id": ["face_1", "global", "face_1"],
            "label": ["Fake", "Fake", "Real"],
            "target_label": ["Fake", "Fake", "Real"],
            "n_frames": [5, 5, 5],
            "metadata_rows_used": [5, 5, 5],
            "feature_groups_used": ["a", "a", "a"],
            "pipeline_version": ["0.3.0", "0.3.0", "0.3.0"],
            "missing_feature_ratio": [0.0, 0.0, 0.0],
            "quality_flag": ["ok", "ok", "ok"],
            "is_trainable": [True, True, True],
            "benchmark_dataset": ["DF26", "DF26", "DF26"],
            "df26_generator": ["Kling_3.0", "Kling_3.0", ""],
            "df26_generator_family": ["Kling_3.0", "Kling_3.0", "real"],
            "df26_training_role": ["commercial_evaluation_only", "commercial_evaluation_only", "real_reference"],
            "lbp_face_entropy_norm_mean": [0.4, 0.1, 0.8],
            "temporal__lbp_face_entropy_norm__d1_std": [0.05, 0.02, 0.01],
        }
    )

    gold = build_video_level_gold_dataset(region_dataset)

    assert len(gold) == 2
    assert "rosto_completo__lbp_face_entropy_norm_mean" in gold.columns
    assert "fundo__temporal__lbp_face_entropy_norm__d1_std" in gold.columns
    assert "df26_generator" in gold.columns
    assert "rosto_completo__df26_generator" not in gold.columns
    assert set(gold["target_label"]) == {"Fake", "Real"}


def test_selected_gold_signals_keep_region_and_temporal_derivatives() -> None:
    static = pd.DataFrame({
        "video_id": ["v1"], "region": ["olhos_1"], "region_type": ["olhos"],
        "n_frames": [5], "missing_feature_ratio": [0.0],
        "lbp_face_entropy_norm_mean": [0.4],
        "lbp_face_entropy_norm_std": [0.2],
        "face_bg_lbp_entropy_norm_mean": [0.3],
    })
    temporal = pd.DataFrame({
        "video_id": ["v1"], "region": ["olhos_1"], "region_type": ["olhos"],
        "temporal__lbp_face_entropy_norm__d1_std": [0.1],
        "temporal__lbp_face_entropy_norm__d2_std": [0.2],
        "temporal__lbp_face_entropy_norm__temporal_energy": [5.0],
    })
    selected_static, selected_temporal = _select_gold_signals(static, temporal)
    assert "lbp_face_entropy_norm_mean" in selected_static
    assert "lbp_face_entropy_norm_std" not in selected_static
    assert "face_bg_lbp_entropy_norm_mean" not in selected_static
    assert "temporal__lbp_face_entropy_norm__d1_std" in selected_temporal
    assert "temporal__lbp_face_entropy_norm__d2_std" in selected_temporal
    assert "temporal__lbp_face_entropy_norm__temporal_energy" not in selected_temporal


def test_materialization_unions_schema_in_bounded_batches(tmp_path) -> None:
    paths = []
    for index in range(18):
        path = tmp_path / f"part_{index}.parquet"
        payload = {"video_id": [f"v{index}"], "signal_a": [float(index)]}
        if index == 17:
            payload["signal_b"] = [0.5]
        pd.DataFrame(payload).to_parquet(path, index=False)
        paths.append(path)
    output = tmp_path / "all.parquet"
    assert _materialize_feature_parts(paths, output) == 18
    result = pd.read_parquet(output)
    assert result["video_id"].nunique() == 18
    assert result.loc[result["video_id"].eq("v17"), "signal_b"].iloc[0] == 0.5
