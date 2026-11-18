from __future__ import annotations

import argparse
import hashlib
import logging
import os
import uuid
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import config_fingerprint, runtime_settings
from src.shared.core.io_utils import read_dataframe, write_dataframe, write_dataframe_atomic
from src.shared.core.paths import (
    BRONZE_MANIFEST_PATH,
    BRONZE_VIDEOS_DIR,
    GOLD_DIR,
    METADATA_DIR,
    SILVER_DIR,
    ensure_data_dirs,
    gold_video_region_dataset_path,
    gold_training_dataset_path,
    metadata_path_for_video,
    silver_face_metadata_path,
    silver_frame_features_path,
    silver_temporal_feature_part_path,
    silver_temporal_features_path,
    silver_video_feature_part_path,
    silver_video_features_path,
)
from src.shared.core.version import PIPELINE_VERSION
from src.shared.features.extractor import aggregate_video_region_features, build_video_features
from src.shared.features.temporal import TEMPORAL_METADATA_COLUMNS, aggregate_region_temporal_features
from src.data_engineering.preprocessing import extract_face_metadata, metadata_is_current
from src.data_engineering.preprocessing.metadata import extraction_signature

logger = logging.getLogger(__name__)


def region_feature_fingerprint(signal_config, metadata_path):
    digest = hashlib.sha256()
    with Path(metadata_path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    shared = Path(__file__).resolve().parents[2] / 'shared'
    frame_modules = [shared/'features'/name for name in
                     ('common.py','extractor.py','group_a.py','group_b.py','group_c.py','group_d.py','group_e.py')]
    frame_modules += [shared/'video.py',shared/'masks.py']
    code = hashlib.sha256(b''.join(path.read_bytes() for path in frame_modules)).hexdigest()
    return config_fingerprint({'signals': signal_config, 'metadata_sha256': digest.hexdigest(), 'frame_code':code})


def _frame_features_are_current(path: Path, video_id: str, fingerprint: str) -> bool:
    return _features_are_current(path, video_id, fingerprint, allow_empty=False)


def _features_are_current(path: Path, video_id: str, fingerprint: str, allow_empty: bool = False) -> bool:
    """Validate a resumable artifact against its video identity and signal setup."""
    if not path.exists():
        return False
    try:
        if path.suffix == ".parquet":
            # Checkpoint identity is stored in these columns. Reading the full
            # table here forced every resume to deserialize the feature payload.
            features = pd.read_parquet(path, columns=["video_id", "feature_config_fingerprint"])
        else:
            features = read_dataframe(path)
    except (OSError, ValueError, ImportError):
        return False
    return (
        (allow_empty or not features.empty)
        and "video_id" in features
        and "feature_config_fingerprint" in features
        and features["video_id"].astype(str).eq(video_id).all()
        and features["feature_config_fingerprint"].astype(str).eq(fingerprint).all()
    )


def _extract_frame_features_task(task: dict) -> str:
    """Worker entrypoint: derive and atomically save one video's frame features."""
    import cv2

    cv2.setNumThreads(int(task["opencv_threads_per_worker"]))
    frame_features, _ = build_video_features(
        task["video_path"], task["metadata_path"], groups=task["groups"],
        max_frames=task["max_frames"], sample_fps=task["sample_fps"],
        label=task["label"], video_id=task["video_id"],
    )
    frame_features["feature_config_fingerprint"] = task["feature_config_fingerprint"]
    frame_features["execution_config_fingerprint"] = task["execution_config_fingerprint"]
    write_dataframe_atomic(frame_features, task["frame_path"], index=False)
    return task["frame_path"]


def _materialize_feature_parts(paths: list[Path], output_path: Path, columns: list[str] | None = None) -> int:
    """Merge wide checkpoints in resumable, bounded DuckDB batches."""
    import duckdb
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not paths:
        write_dataframe_atomic(pd.DataFrame(), output_path, index=False)
        return 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and output_path.stat().st_mtime_ns >= max(path.stat().st_mtime_ns for path in paths):
        existing_schema = pq.read_schema(output_path)
        if columns is None or existing_schema.names == columns:
            return pq.ParquetFile(output_path).metadata.num_rows
    if columns is not None:
        schema = pq.read_schema(paths[0])
        fields = [schema.field(name) for name in columns if name in schema.names]
        schema = pa.schema(fields)
        temporary = output_path.with_name(f".{output_path.stem}.{uuid.uuid4().hex}.parquet")
        rows = 0
        try:
            with pq.ParquetWriter(temporary, schema, compression="zstd") as writer:
                for start in range(0, len(paths), 32):
                    batch = []
                    for path in paths[start:start + 32]:
                        available = set(pq.read_schema(path).names)
                        table = pq.read_table(path, columns=[name for name in schema.names if name in available])
                        aligned = pa.table({
                            field.name: table[field.name] if field.name in table.column_names
                            else pa.nulls(len(table), type=field.type)
                            for field in schema
                        }, schema=schema)
                        batch.append(aligned)
                    combined = pa.concat_tables(batch)
                    writer.write_table(combined)
                    rows += len(combined)
                    if (start // 32 + 1) % 10 == 0:
                        logger.info("Materializing selected %s: %s/%s checkpoints", output_path.name, min(start + 32, len(paths)), len(paths))
            os.replace(temporary, output_path)
            return rows
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    scratch = output_path.parent / f".{output_path.stem}_merge"
    scratch.mkdir(parents=True, exist_ok=True)
    inputs = paths
    level = 0
    while len(inputs) > 1:
        batch_size = 8 if len(pq.read_schema(inputs[0]).names) > 20000 else 16
        outputs = []
        for start in range(0, len(inputs), batch_size):
            batch = inputs[start:start + batch_size]
            target = scratch / f"level_{level}_{start // batch_size:04d}.parquet"
            if not target.exists() or target.stat().st_mtime_ns < max(path.stat().st_mtime_ns for path in batch):
                temporary = target.with_name(f".{target.stem}.{uuid.uuid4().hex}.parquet")
                connection = duckdb.connect()
                try:
                    connection.execute("SET memory_limit='2GB'")
                    connection.execute("SET threads=2")
                    connection.execute("SET enable_progress_bar=false")
                    connection.execute("SET temp_directory=?", [str(scratch / "tmp")])
                    quoted = str(temporary).replace("'", "''")
                    connection.execute(
                        f"COPY (SELECT * FROM read_parquet(?, union_by_name=true)) TO '{quoted}' "
                        "(FORMAT PARQUET, COMPRESSION ZSTD)",
                        [[str(path) for path in batch]],
                    )
                    os.replace(temporary, target)
                finally:
                    connection.close()
            outputs.append(target)
            if len(outputs) % 10 == 0:
                logger.info("Materializing %s level %s: %s/%s batches", output_path.name, level, len(outputs), (len(inputs) + batch_size - 1) // batch_size)
        inputs = outputs
        level += 1
    final = inputs[0]
    if final != output_path:
        # Keep the final merge checkpoint so a restart can reuse it.
        import shutil
        temporary = output_path.with_name(f".{output_path.stem}.{uuid.uuid4().hex}.parquet")
        shutil.copyfile(final, temporary)
        os.replace(temporary, output_path)
    return pq.ParquetFile(output_path).metadata.num_rows


GOLD_GOVERNANCE_DEFAULTS = {
    "video_id": "",
    "label": "",
    "n_frames": 0,
    "metadata_rows_used": 0,
    "feature_groups_used": "",
    "aggregated_at": "",
    "pipeline_version": PIPELINE_VERSION,
    "missing_feature_ratio": 1.0,
}

REGION_METADATA_COLUMNS = {
    "video_id",
    "label",
    "target_label",
    "dataset_split",
    "is_trainable",
    "quality_flag",
    "region",
    "region_id",
    "region_label",
    "region_type",
    "track_id",
    "region_source",
    "filename",
    "source_url",
    "storage_path",
    "ingestion_status",
    "n_frames",
    "metadata_rows_used",
    "n_temporal_frames",
    "temporal_min_points",
    "temporal_time_span_s",
    "feature_groups_used",
    "aggregated_at",
    "pipeline_version",
    "missing_feature_ratio",
    "temporal_missing_feature_ratio",
    "benchmark_dataset",
    "df26_relative_path",
    "df26_clip_id",
    "df26_scenario",
    "df26_generator",
    "df26_generator_canonical",
    "df26_generator_family",
    "df26_generator_availability",
    "df26_training_role",
    "df26_allowed_for_training",
    "df26_allowed_for_evaluation",
    "df26_license_note",
}

MANIFEST_GOVERNANCE_COLUMNS = (
    "benchmark_dataset",
    "df26_relative_path",
    "df26_clip_id",
    "df26_scenario",
    "df26_generator",
    "df26_generator_canonical",
    "df26_generator_family",
    "df26_generator_availability",
    "df26_training_role",
    "df26_allowed_for_training",
    "df26_allowed_for_evaluation",
    "df26_license_note",
)

GOLD_CANONICAL_SIGNAL_TOKENS = (
    "entropy_norm",
    "uniformity",
    "active_bin_ratio",
    "hist_js_distance",
    "magnitude_mean",
    "gradient_energy",
    "orientation_entropy_norm",
    "orientation_coherence",
    "strong_gradient_ratio",
    "signed_variance",
    "signed_energy",
    "abs_mean",
    "abs_p95",
    "rms",
    "mad",
    "channel_corr_mean",
    "horizontal_lag1_corr",
    "vertical_lag1_corr",
    "low_power_ratio",
    "mid_power_ratio",
    "high_power_ratio",
    "spectral_entropy_norm",
    "spectral_flatness",
    "angular_anisotropy",
    "spectral_slope",
    "l_mean",
    "l_contrast_p90_norm",
    "l_entropy_norm",
    "saturation_mean",
    "illumination_mean",
    "illumination_gradient_energy",
    "dark_pixel_ratio",
    "bright_pixel_ratio",
    "candidate_ratio",
    "candidate_depth_mean",
    "boundary_density",
    "kp_density",
    "kp_coverage",
    "response_mean",
    "descriptor_self_similarity",
    "sim_mean",
    "sim_std",
)

GOLD_SCHEMA_VERSION = "video_region_selected_v1"
GOLD_SIGNAL_PREFIXES = ("lbp_", "sobel_", "lap_", "sift_", "patch_", "residual_", "fft_", "photo_", "shadow_")


def _selected_temporal_columns(static_columns: list[str], temporal_columns: list[str]) -> list[str]:
    spatial = {
        column[:-5] for column in static_columns
        if column.startswith(GOLD_SIGNAL_PREFIXES) and column.endswith("_mean")
    }
    metadata = set(TEMPORAL_METADATA_COLUMNS) | {
        "video_id", "region", "region_type", "track_id", "label", "region_id", "region_label",
        "region_source", "n_temporal_frames", "temporal_min_points", "temporal_time_span_s",
        "feature_groups_used", "aggregated_at", "pipeline_version", "temporal_missing_feature_ratio",
        "feature_config_fingerprint", "execution_config_fingerprint", "filename", "source_url",
        "storage_path", "ingestion_status",
    } | set(MANIFEST_GOVERNANCE_COLUMNS)
    return [
        column for column in temporal_columns
        if column in metadata or (
            column.startswith("temporal__")
            and column.rsplit("__", 1)[0].removeprefix("temporal__") in spatial
            and column.endswith(("__d1_std", "__d2_std"))
        )
    ]


def _selected_static_columns(schema) -> list[str]:
    import pyarrow as pa

    quality_numbers = {"n_frames", "metadata_rows_used", "missing_feature_ratio"}
    return [
        field.name for field in schema
        if (field.name.startswith(GOLD_SIGNAL_PREFIXES) and field.name.endswith("_mean"))
        or field.name in quality_numbers
        or not (pa.types.is_integer(field.type) or pa.types.is_floating(field.type) or pa.types.is_decimal(field.type))
    ]


def _select_gold_signals(static_features: pd.DataFrame, temporal_features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep one spatial summary and two temporal variability summaries per base descriptor."""
    spatial = [
        column for column in static_features.columns
        if column.startswith(GOLD_SIGNAL_PREFIXES) and column.endswith("_mean")
    ]
    numeric = set(static_features.select_dtypes(include="number").columns)
    static_keep = [column for column in static_features if column not in numeric or column in spatial or column in {"n_frames", "metadata_rows_used", "missing_feature_ratio"}]
    base_names = {column[:-5] for column in spatial}
    temporal_signal = [
        column for column in temporal_features.columns
        if column.startswith("temporal__")
        and column.rsplit("__", 1)[0].removeprefix("temporal__") in base_names
        and column.endswith(("__d1_std", "__d2_std"))
    ]
    temporal_keep = [column for column in ("video_id", "region", "region_type", "track_id") if column in temporal_features]
    temporal_keep += temporal_signal
    temporal_keep += [column for column in ("n_temporal_frames", "temporal_time_span_s", "temporal_missing_feature_ratio") if column in temporal_features]
    return static_features[static_keep], temporal_features[temporal_keep]

GOLD_TEMPORAL_SUFFIXES = (
    "__d1_std",
    "__d1_mad",
    "__d1_p95_abs",
    "__d2_std",
    "__d2_mad",
    "__d2_p95_abs",
    "__lag1_autocorr",
    "__temporal_high_energy_ratio",
)


def _manifest_rows(manifest_path: str | Path, videos_dir: str | Path) -> pd.DataFrame:
    manifest = pd.read_csv(manifest_path)
    if "storage_path" not in manifest.columns and "filename" not in manifest.columns:
        raise ValueError("Bronze manifest must contain storage_path or filename.")

    if "status" in manifest.columns:
        manifest = manifest[manifest["status"].fillna("").isin(["", "downloaded", "skipped"])].copy()

    def resolve_video_path(row: pd.Series) -> str:
        storage_path = str(row.get("storage_path", "") or "").strip()
        if storage_path:
            return storage_path
        filename = str(row.get("filename", "") or "").strip()
        return str(Path(videos_dir) / filename) if filename else ""

    manifest["video_path"] = manifest.apply(resolve_video_path, axis=1)
    manifest = manifest[manifest["video_path"].astype(str).str.len() > 0].copy()
    return manifest


def build_gold_dataset(
    catalog_path: str | Path = BRONZE_MANIFEST_PATH,
    videos_dir: str | Path = BRONZE_VIDEOS_DIR,
    metadata_dir: str | Path = METADATA_DIR,
    silver_dir: str | Path = SILVER_DIR,
    gold_dir: str | Path = GOLD_DIR,
    output_path: str | Path | None = None,
    silver_output_path: str | Path | None = None,
    groups: str = "abcde",
    max_frames: int | None = None,
    sample_fps: float | None = None,
    temporal_min_points: int = 3,
    generate_missing_metadata: bool = False,
    overwrite_metadata: bool = False,
    face_detector_model_path: str | Path | None = None,
    face_model_path: str | Path | None = None,
    segmenter_model_path: str | Path | None = None,
    max_faces: int = 10,
    face_detection_confidence: float = 0.3,
    face_landmark_confidence: float = 0.3,
    limit: int | None = None,
    train_ratio: float = 0.7,
    validation_ratio: float = 0.15,
    missing_feature_threshold: float = 0.5,
    feature_workers: int = 1,
    opencv_threads_per_worker: int = 1,
    resume_feature_extraction: bool = True,
) -> pd.DataFrame:
    ensure_data_dirs()
    output_path = Path(output_path) if output_path else gold_training_dataset_path(gold_dir)
    silver_output_path = Path(silver_output_path) if silver_output_path else silver_video_features_path(silver_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    silver_output_path.parent.mkdir(parents=True, exist_ok=True)

    catalog = _manifest_rows(catalog_path, videos_dir)
    if limit is not None:
        catalog = catalog.head(limit)

    runtime_config = runtime_settings(feature_workers, opencv_threads_per_worker, resume_feature_extraction)
    signal_config = {
        "groups": groups,
        "max_frames": max_frames,
        "sample_fps": sample_fps,
        "temporal_min_points": temporal_min_points,
        "pipeline_version": PIPELINE_VERSION,
    }
    execution_config_fingerprint = config_fingerprint(runtime_config)
    expected_metadata_signature = (extraction_signature(max_frames=max_frames, sample_fps=sample_fps,
        face_model_path=face_model_path, face_detector_model_path=face_detector_model_path,
        segmenter_model_path=segmenter_model_path, max_faces=max_faces,
        face_detection_confidence=face_detection_confidence, face_landmark_confidence=face_landmark_confidence)
        if generate_missing_metadata else None)
    processable_rows = []
    tasks = []
    for _, row in catalog.iterrows():
        video_path = Path(row["video_path"])
        video_id = str(row.get("video_id", "") or video_path.stem)
        if not video_path.exists():
            logger.warning("Skipping missing video: %s", video_path)
            continue

        metadata_path = metadata_path_for_video(video_path, metadata_dir, video_id)
        if (overwrite_metadata or not metadata_is_current(metadata_path, video_id, expected_metadata_signature)) and generate_missing_metadata:
            extract_face_metadata(
                video_path,
                metadata_path,
                video_id=video_id,
                silver_output_path=silver_face_metadata_path(video_path, silver_dir, video_id),
                max_frames=max_frames,
                sample_fps=sample_fps,
                face_detector_model_path=face_detector_model_path,
                face_model_path=face_model_path,
                segmenter_model_path=segmenter_model_path,
                max_faces=max_faces,
                face_detection_confidence=face_detection_confidence,
                face_landmark_confidence=face_landmark_confidence,
            )

        if not metadata_is_current(metadata_path, video_id, expected_metadata_signature):
            logger.warning("Skipping video with missing or stale metadata: %s", metadata_path)
            continue
        frame_path = silver_frame_features_path(video_path, silver_dir, video_id)
        feature_config_fingerprint = region_feature_fingerprint(signal_config, metadata_path)
        processable_rows.append((row, video_path, video_id, frame_path, feature_config_fingerprint))
        if not (runtime_config["resume_feature_extraction"] and _frame_features_are_current(frame_path, video_id, feature_config_fingerprint)):
            tasks.append({
                "video_path": str(video_path), "metadata_path": str(metadata_path), "frame_path": str(frame_path),
                "video_id": video_id, "label": row.get("label"), "groups": groups, "max_frames": max_frames,
                "sample_fps": sample_fps, "opencv_threads_per_worker": runtime_config["opencv_threads_per_worker"],
                "feature_config_fingerprint": feature_config_fingerprint,
                "execution_config_fingerprint": execution_config_fingerprint,
            })

    logger.info("Frame feature extraction: %s to compute, %s reusable, workers=%s.", len(tasks), len(processable_rows) - len(tasks), runtime_config["feature_workers"])
    if runtime_config["feature_workers"] == 1:
        for task in tasks:
            _extract_frame_features_task(task)
    elif tasks:
        with ProcessPoolExecutor(max_workers=runtime_config["feature_workers"]) as executor:
            list(executor.map(_extract_frame_features_task, tasks))

    static_part_paths = []
    temporal_part_paths = []
    static_to_compute = 0
    temporal_to_compute = 0
    for row, video_path, video_id, frame_path, feature_config_fingerprint in processable_rows:
        label = row.get("label")
        static_part_path = silver_video_feature_part_path(video_path, silver_dir, video_id)
        temporal_part_path = silver_temporal_feature_part_path(video_path, silver_dir, video_id)
        static_current = runtime_config["resume_feature_extraction"] and _features_are_current(
            static_part_path, video_id, feature_config_fingerprint
        )
        temporal_current = runtime_config["resume_feature_extraction"] and _features_are_current(
            temporal_part_path, video_id, feature_config_fingerprint, allow_empty=True
        )

        if static_current and temporal_current:
            static_part_paths.append(static_part_path)
            temporal_part_paths.append(temporal_part_path)
            continue

        try:
            frame_features = read_dataframe(frame_path)
        except Exception as exc:
            logger.exception("Failed to read frame features for %s: %s", video_path, exc)
            continue

        if not static_current:
            try:
                video_features = aggregate_video_region_features(frame_features, groups=groups, video_id=video_id, label=label)
                video_features = pd.DataFrame(video_features).copy()
                video_features["feature_config_fingerprint"] = feature_config_fingerprint
                video_features["execution_config_fingerprint"] = execution_config_fingerprint
                video_features["filename"] = video_path.name
                video_features["source_url"] = row.get("source_url", "")
                video_features["storage_path"] = str(video_path)
                video_features["ingestion_status"] = row.get("status", "")
                video_features = add_manifest_governance_columns(video_features, row)
                write_dataframe_atomic(video_features, static_part_path, index=False)
                static_to_compute += 1
            except Exception as exc:
                logger.exception("Failed to aggregate static features for %s: %s", video_path, exc)
                continue
        if not temporal_current:
            try:
                temporal_features = aggregate_region_temporal_features(
                    frame_features, groups=groups, min_points=temporal_min_points
                ).copy()
                temporal_features["video_id"] = video_id
                temporal_features["feature_config_fingerprint"] = feature_config_fingerprint
                temporal_features["execution_config_fingerprint"] = execution_config_fingerprint
                temporal_features["filename"] = video_path.name
                temporal_features["source_url"] = row.get("source_url", "")
                temporal_features["storage_path"] = str(video_path)
                temporal_features["ingestion_status"] = row.get("status", "")
                temporal_features = add_manifest_governance_columns(temporal_features, row)
                write_dataframe_atomic(temporal_features, temporal_part_path, index=False)
                temporal_to_compute += 1
            except Exception as exc:
                logger.exception("Failed to aggregate temporal features for %s: %s", video_path, exc)
                continue
        static_part_paths.append(static_part_path)
        temporal_part_paths.append(temporal_part_path)

    logger.info(
        "Per-video aggregation: %s static and %s temporal artifacts computed; durable checkpoints are retained.",
        static_to_compute, temporal_to_compute,
    )
    silver_rows = _materialize_feature_parts(static_part_paths, silver_output_path)
    logger.info("Saved Silver video features with %s rows to %s", silver_rows, silver_output_path)
    temporal_path = silver_temporal_features_path(silver_dir)
    import pyarrow.parquet as pq

    selected_temporal = _selected_temporal_columns(
        pq.read_schema(static_part_paths[0]).names,
        pq.read_schema(temporal_part_paths[0]).names,
    )
    temporal_rows = _materialize_feature_parts(temporal_part_paths, temporal_path, columns=selected_temporal)
    logger.info("Saved Silver temporal features with %s rows to %s", temporal_rows, temporal_path)

    selected_static = _selected_static_columns(pq.read_schema(static_part_paths[0]))
    regional_parts = []
    training_parts = []
    for index, (static_path, temporal_part_path) in enumerate(zip(static_part_paths, temporal_part_paths), 1):
        regional_part = Path(gold_dir) / "by_video_region" / static_path.name
        training_part = Path(gold_dir) / "by_video_training" / static_path.name
        parts_current = regional_part.exists() and training_part.exists()
        if parts_current:
            try:
                version = pd.read_parquet(regional_part, columns=["gold_schema_version"])["gold_schema_version"]
                parts_current = (
                    version.eq(GOLD_SCHEMA_VERSION).all()
                    and min(regional_part.stat().st_mtime_ns, training_part.stat().st_mtime_ns)
                    >= max(static_path.stat().st_mtime_ns, temporal_part_path.stat().st_mtime_ns)
                )
            except (OSError, ValueError, KeyError):
                parts_current = False
        if not parts_current:
            static_features = pd.read_parquet(static_path, columns=selected_static)
            temporal_features = pd.read_parquet(temporal_part_path, columns=selected_temporal)
            static_features, temporal_features = _select_gold_signals(static_features, temporal_features)
            regional = merge_static_temporal_region_features(static_features, temporal_features)
            regional = ensure_gold_governance_columns(regional)
            if not regional.empty:
                regional["target_label"] = regional["label"]
                regional["quality_flag"] = regional.apply(
                    lambda row: _quality_flag(row, missing_feature_threshold=missing_feature_threshold), axis=1
                )
                regional["is_trainable"] = (
                    regional["target_label"].isin(["Real", "Fake"])
                    & (regional["n_frames"] > 0)
                    & (regional["metadata_rows_used"] > 0)
                    & (regional["missing_feature_ratio"] <= missing_feature_threshold)
                    & (regional["quality_flag"] == "ok")
                )
                if "df26_allowed_for_training" in regional:
                    eligible = regional["df26_allowed_for_training"].fillna(False).astype(str).str.lower().isin({"true", "1"})
                    regional["is_trainable"] &= eligible
                regional["dataset_split"] = assign_dataset_splits(
                    regional, train_ratio=train_ratio, validation_ratio=validation_ratio
                )
                regional["pipeline_version"] = regional.get("pipeline_version", PIPELINE_VERSION)
            regional["gold_schema_version"] = GOLD_SCHEMA_VERSION
            training = regional.loc[regional["is_trainable"].fillna(False)].copy()
            write_dataframe_atomic(regional, regional_part, index=False)
            write_dataframe_atomic(training, training_part, index=False)
        regional_parts.append(regional_part)
        training_parts.append(training_part)
        if index % 100 == 0:
            logger.info("Gold per-video checkpoints: %s/%s", index, len(static_part_paths))

    regional_path = gold_video_region_dataset_path(gold_dir)
    regional_rows = _materialize_feature_parts(regional_parts, regional_path)
    logger.info("Saved Gold video-region dataset with %s rows to %s", regional_rows, regional_path)
    training_rows = _materialize_feature_parts(training_parts, output_path)
    logger.info("Saved Gold training dataset with %s rows to %s", training_rows, output_path)
    return pd.read_parquet(output_path, columns=["video_id", "region", "target_label", "dataset_split", "is_trainable"])


def merge_static_temporal_region_features(
    static_features: pd.DataFrame,
    temporal_features: pd.DataFrame,
) -> pd.DataFrame:
    if static_features.empty:
        return static_features.copy()
    if temporal_features.empty:
        return static_features.copy()

    merge_keys = [
        column
        for column in ("video_id", "region", "region_type", "track_id")
        if column in static_features.columns and column in temporal_features.columns
    ]
    temporal = temporal_features.copy()
    duplicate_columns = [
        column
        for column in temporal.columns
        if column not in merge_keys and column in static_features.columns
    ]
    temporal = temporal.drop(columns=duplicate_columns)
    return static_features.merge(temporal, on=merge_keys, how="left")


def add_manifest_governance_columns(df: pd.DataFrame, row: pd.Series) -> pd.DataFrame:
    df = df.copy()
    for column in MANIFEST_GOVERNANCE_COLUMNS:
        if column in row.index:
            df[column] = row.get(column, "")
    return df


def _feature_columns(df: pd.DataFrame) -> list[str]:
    return [
        column
        for column in df.columns
        if column not in REGION_METADATA_COLUMNS
        and pd.api.types.is_numeric_dtype(df[column])
        and any(token in column for token in GOLD_CANONICAL_SIGNAL_TOKENS)
        and (not column.startswith("temporal__") or column.endswith(GOLD_TEMPORAL_SUFFIXES))
    ]


def _safe_region_prefix(region_type: str) -> str:
    return str(region_type or "unknown").strip().lower().replace(" ", "_")


def _max_int_or_zero(values: pd.Series) -> int:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    return int(numeric.max()) if not numeric.empty else 0


def _first_text(group: pd.DataFrame, column: str) -> str:
    if column not in group.columns:
        return ""
    values = group[column].dropna().astype(str)
    return values.iloc[0] if not values.empty else ""


def build_video_level_gold_dataset(
    region_dataset: pd.DataFrame,
    train_ratio: float = 0.7,
    validation_ratio: float = 0.15,
    missing_feature_threshold: float = 0.5,
) -> pd.DataFrame:
    if region_dataset.empty:
        return ensure_gold_governance_columns(pd.DataFrame())

    feature_cols = _feature_columns(region_dataset)
    rows = []
    for video_id, group in region_dataset.groupby("video_id", dropna=False):
        row = {
            "video_id": video_id,
            "label": group["label"].dropna().astype(str).iloc[0] if "label" in group and not group["label"].dropna().empty else "",
            "target_label": group["target_label"].dropna().astype(str).iloc[0]
            if "target_label" in group and not group["target_label"].dropna().empty
            else "",
            "filename": group["filename"].dropna().astype(str).iloc[0]
            if "filename" in group and not group["filename"].dropna().empty
            else "",
            "source_url": group["source_url"].dropna().astype(str).iloc[0]
            if "source_url" in group and not group["source_url"].dropna().empty
            else "",
            "storage_path": group["storage_path"].dropna().astype(str).iloc[0]
            if "storage_path" in group and not group["storage_path"].dropna().empty
            else "",
            "n_regions": int(len(group)),
            "n_frames": _max_int_or_zero(group.get("n_frames", pd.Series(dtype=float))),
            "metadata_rows_used": _max_int_or_zero(group.get("metadata_rows_used", pd.Series(dtype=float))),
            "feature_groups_used": group["feature_groups_used"].dropna().astype(str).iloc[0]
            if "feature_groups_used" in group and not group["feature_groups_used"].dropna().empty
            else "",
            "aggregated_at": datetime.now(timezone.utc).isoformat(),
            "pipeline_version": PIPELINE_VERSION,
        }
        for column in MANIFEST_GOVERNANCE_COLUMNS:
            row[column] = _first_text(group, column)

        for region_type, region_group in group.groupby("region_type", dropna=False):
            prefix = _safe_region_prefix(region_type)
            row[f"{prefix}__region_count"] = int(len(region_group))
            row[f"{prefix}__track_count"] = (
                int(region_group["track_id"].dropna().astype(str).nunique()) if "track_id" in region_group else 0
            )
            means = region_group[feature_cols].mean(numeric_only=True)
            row.update({f"{prefix}__{feature}": float(means.get(feature, float("nan"))) for feature in feature_cols})

        numeric_features = {
            key: value
            for key, value in row.items()
            if key not in REGION_METADATA_COLUMNS
            and isinstance(value, (int, float))
        }
        row["missing_feature_ratio"] = float(pd.Series(numeric_features).isna().mean()) if numeric_features else 1.0
        row["quality_flag"] = _quality_flag(pd.Series(row), missing_feature_threshold=missing_feature_threshold)
        row["is_trainable"] = (
            row["target_label"] in {"Real", "Fake"}
            and row["n_frames"] > 0
            and row["metadata_rows_used"] > 0
            and row["missing_feature_ratio"] <= missing_feature_threshold
            and row["quality_flag"] == "ok"
        )
        rows.append(row)

    gold = pd.DataFrame(rows)
    gold["dataset_split"] = assign_dataset_splits(
        gold,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
    )
    return gold


def ensure_gold_governance_columns(df: pd.DataFrame) -> pd.DataFrame:
    for column, default in GOLD_GOVERNANCE_DEFAULTS.items():
        if column not in df.columns:
            df[column] = default
    return df


def _quality_flag(row: pd.Series, missing_feature_threshold: float = 0.5) -> str:
    if row.get("target_label") not in {"Real", "Fake"}:
        return "missing_label"
    if row.get("n_frames", 0) <= 0 or row.get("metadata_rows_used", 0) <= 0:
        return "insufficient_metadata"
    if row.get("missing_feature_ratio", 1.0) >= 1.0:
        return "feature_failure"
    if row.get("missing_feature_ratio", 1.0) > missing_feature_threshold:
        return "review"
    return "ok"


def _stable_hash_fraction(value: str, seed: int = 42) -> float:
    digest = hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(16**12 - 1)


def assign_dataset_splits(
    gold_dataset: pd.DataFrame,
    train_ratio: float = 0.7,
    validation_ratio: float = 0.15,
    seed: int = 42,
) -> pd.Series:
    splits = pd.Series("unassigned", index=gold_dataset.index, dtype="object")
    if gold_dataset.empty:
        return splits

    trainable = gold_dataset[gold_dataset["is_trainable"]].copy()
    if trainable.empty:
        return splits

    test_cutoff = train_ratio + validation_ratio
    for label, group in trainable.groupby("target_label"):
        for idx, row in group.iterrows():
            key = str(row.get("video_id") or row.get("filename") or idx)
            fraction = _stable_hash_fraction(f"{label}:{key}", seed=seed)
            if fraction < train_ratio:
                splits.loc[idx] = "train"
            elif fraction < test_cutoff:
                splits.loc[idx] = "validation"
            else:
                splits.loc[idx] = "test"
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Build local Gold dataset for model training.")
    parser.add_argument("--manifest", "--catalog", dest="manifest", type=Path, default=BRONZE_MANIFEST_PATH)
    parser.add_argument("--videos-dir", type=Path, default=BRONZE_VIDEOS_DIR)
    parser.add_argument("--metadata-dir", type=Path, default=METADATA_DIR)
    parser.add_argument("--silver-dir", type=Path, default=SILVER_DIR)
    parser.add_argument("--gold-dir", type=Path, default=GOLD_DIR)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--silver-output", type=Path, default=None)
    parser.add_argument("--groups", default="abcde")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--sample-fps", type=float)
    parser.add_argument("--temporal-min-points", type=int, default=3)
    parser.add_argument("--generate-missing-metadata", action="store_true")
    parser.add_argument("--overwrite-metadata", action="store_true")
    parser.add_argument("--face-detector-model", type=Path, default=None)
    parser.add_argument("--face-model", type=Path, default=None)
    parser.add_argument("--feature-workers", type=int, default=1)
    parser.add_argument("--opencv-threads-per-worker", type=int, default=1)
    parser.add_argument("--resume-feature-extraction", action="store_true", default=True)
    parser.add_argument("--segmenter-model", type=Path, default=None)
    parser.add_argument("--max-faces", type=int, default=10)
    parser.add_argument("--face-detection-confidence", type=float, default=0.3)
    parser.add_argument("--face-landmark-confidence", type=float, default=0.3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--missing-feature-threshold", type=float, default=0.5)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    build_gold_dataset(
        catalog_path=args.manifest,
        videos_dir=args.videos_dir,
        metadata_dir=args.metadata_dir,
        silver_dir=args.silver_dir,
        gold_dir=args.gold_dir,
        output_path=args.output,
        silver_output_path=args.silver_output,
        groups=args.groups,
        max_frames=args.max_frames,
        sample_fps=args.sample_fps,
        temporal_min_points=args.temporal_min_points,
        generate_missing_metadata=args.generate_missing_metadata,
        overwrite_metadata=args.overwrite_metadata,
        face_detector_model_path=args.face_detector_model,
        face_model_path=args.face_model,
        feature_workers=args.feature_workers,
        opencv_threads_per_worker=args.opencv_threads_per_worker,
        resume_feature_extraction=args.resume_feature_extraction,
        segmenter_model_path=args.segmenter_model,
        max_faces=args.max_faces,
        face_detection_confidence=args.face_detection_confidence,
        face_landmark_confidence=args.face_landmark_confidence,
        limit=args.limit,
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
        missing_feature_threshold=args.missing_feature_threshold,
    )


if __name__ == "__main__":
    main()
