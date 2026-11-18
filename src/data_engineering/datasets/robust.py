"""Build a resumable candidate Gold exclusively from persisted Silver signals."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import logging
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from src.config import config_fingerprint
from src.data_engineering.datasets.gold import GOLD_SIGNAL_PREFIXES
from src.shared.core.io_utils import write_dataframe_atomic, write_json
from src.shared.features.robust_temporal import temporal_summaries
from src.shared.video import sample_frame_indices


logger = logging.getLogger(__name__)
POLICY_VERSION = "robust_candidate_v1"


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stage_fingerprints(frame_hash, reference_hash, temporal_policy):
    sampling = {k: temporal_policy[k] for k in ("max_frames", "sample_fps")}
    if temporal_policy.get('sampling_window_s') is not None:
        sampling['sampling_window_s'] = temporal_policy['sampling_window_s']
    spatial = config_fingerprint({"input": frame_hash, "reference": reference_hash,
                                  "sampling": sampling, "code": inspect.getsource(spatial_audit), "version": POLICY_VERSION})
    time_identity = {"input": frame_hash, "policy": {k: temporal_policy[k] for k in
                     ("min_support", "gap_factor", "max_frames", "sample_fps")},
                     "code": inspect.getsource(temporal_summaries), "version": POLICY_VERSION}
    if 'sampling_window_s' in sampling:
        time_identity['sampling'] = sampling
    temporal = config_fingerprint(time_identity)
    gold = config_fingerprint({"spatial": spatial, "temporal": temporal,
                               "reference": reference_hash, "projection": POLICY_VERSION})
    return {"frame": frame_hash, "spatial": spatial, "temporal": temporal, "gold": gold}


def spatial_audit(group, columns, planned):
    values = group.reindex(columns=columns).to_numpy(float, copy=True)
    nonfinite = ~np.isfinite(values)
    values[nonfinite] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        medians = np.nanmedian(values, axis=0)
        q1, q3 = np.nanquantile(values, [.25, .75], axis=0)
    iqr = q3 - q1
    observed = np.isfinite(values)
    outlier = observed & ((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr))
    extreme = observed & ((values < q1 - 3 * iqr) | (values > q3 + 3 * iqr))
    counts = observed.sum(axis=0)
    eligible = planned[(planned >= group.frame_id.min()) & (planned <= group.frame_id.max())]
    audit = pd.DataFrame({"descriptor": columns, "n_planned_video": len(planned),
                          "n_planned_span": len(eligible), "n_observed_rows": len(group),
                          "n_valid": counts, "n_missing": nonfinite.sum(axis=0),
                          "coverage_video": counts / max(1, len(planned)),
                          "coverage_observed_span": counts / max(1, len(eligible)),
                          "n_outlier_local_iqr": outlier.sum(axis=0),
                          "n_extreme_local_iqr": extreme.sum(axis=0),
                          "degenerate_iqr": iqr <= 1e-12,
                          "n_zero_valid": ((values == 0) & observed).sum(axis=0),
                          "undefined_reason": np.where(counts == 0, "unavailable_unknown", "")})
    rows, cols = np.nonzero(outlier)
    flags = pd.DataFrame({"frame_id": group.frame_id.to_numpy()[rows],
                          "timestamp_s": group.timestamp_s.to_numpy()[rows],
                          "descriptor": np.asarray(columns)[cols], "value": values[rows, cols],
                          "outlier_flag": True, "extreme_flag": extreme[rows, cols],
                          "degenerate_iqr": (iqr <= 1e-12)[cols]})
    return dict(zip((f"{c}_median" for c in columns), medians)), audit, flags


def _save_stamp(path, payload):
    temporary = path.with_suffix(".tmp.json")
    write_json(payload, temporary)
    os.replace(temporary, path)


def materialize_parts(paths, output):
    """Compact small DuckDB batches, then stream them into a final Parquet."""
    import uuid
    import duckdb

    newest = max(p.stat().st_mtime_ns for p in paths)
    if output.exists() and output.stat().st_mtime_ns >= newest:
        return pq.ParquetFile(output).metadata.num_rows
    for stale in output.parent.glob(f".{output.stem}.*.parquet"):
        stale.unlink()
    temporary = output.with_name(f".{output.stem}.{uuid.uuid4().hex}.parquet")
    cache = output.parent / '.merge_cache' / output.stem
    cache.mkdir(parents=True, exist_ok=True)
    try:
        chunks = []
        for start in range(0, len(paths), 32):
            batch = paths[start:start + 32]
            identity = config_fingerprint([(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in batch])
            chunk = cache / f'{start:05d}_{identity}.parquet'
            if not chunk.exists():
                part = chunk.with_suffix('.tmp.parquet')
                connection = duckdb.connect()
                try:
                    connection.execute("SET memory_limit='256MB'")
                    connection.execute("SET threads=1")
                    connection.execute("SET enable_progress_bar=false")
                    destination = str(part).replace("'", "''")
                    connection.execute(f"COPY (SELECT * FROM read_parquet(?, union_by_name=false)) TO '{destination}' "
                                       "(FORMAT PARQUET, COMPRESSION ZSTD)", [[str(p) for p in batch]])
                    os.replace(part, chunk)
                finally:
                    connection.close()
                    part.unlink(missing_ok=True)
            chunks.append(chunk)
            if (start // 32 + 1) % 20 == 0:
                logger.info("Consolidating %s: %s/%s", output.name, min(start + 32, len(paths)), len(paths))
        schema = pq.read_schema(chunks[0]).remove_metadata()
        with pq.ParquetWriter(temporary, schema, compression='zstd') as writer:
            for chunk in chunks:
                table = pq.ParquetFile(chunk).read(use_threads=False).replace_schema_metadata(None)
                writer.write_table(table if table.schema.equals(schema) else table.cast(schema))
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return pq.ParquetFile(output).metadata.num_rows


def build(reference_gold, frames_dir, output, policy, limit=None, start_index=0, stop_index=None, checkpoints_only=False):
    reference_gold, frames_dir, output = map(Path, (reference_gold, frames_dir, output))
    if policy["min_support"] < 2 or policy["gap_factor"] < 1 or policy["max_frames"] < 1 or policy["sample_fps"] <= 0:
        raise ValueError("Invalid temporal support or sampling policy")
    if reference_gold.resolve().is_relative_to(output.resolve()):
        raise ValueError("Candidate output must not contain the baseline")
    names = pq.read_schema(reference_gold).names
    spatial = [c for c in names if c.startswith(GOLD_SIGNAL_PREFIXES) and c.endswith("_mean")]
    base = [c[:-5] for c in spatial]
    temporal = sorted({c.removeprefix("temporal__").rsplit("__", 1)[0] for c in names
                       if c.startswith("temporal__") and c.endswith(("__d1_std", "__d2_std"))})
    controls = [c for c in names if not c.startswith(GOLD_SIGNAL_PREFIXES) and not c.startswith("temporal__")]
    reference = pd.read_parquet(reference_gold, columns=controls)
    reference_hash = file_hash(reference_gold)
    parts = {kind: [] for kind in ("spatial", "std", "candidate", "training", "audit", "flags", "support")}
    for kind in (*parts, "temporal", "checkpoints"):
        (output / kind / "by_video").mkdir(parents=True, exist_ok=True)
    files = sorted(frames_dir.glob("*.parquet"))
    if limit:
        files = files[:limit]
    if start_index or stop_index is not None:
        if not checkpoints_only:
            raise ValueError("A sliced build must only publish per-video checkpoints")
        files = files[start_index:stop_index]
    inventory = []
    reused = computed = 0
    for number, path in enumerate(files, 1):
        frame_hash = file_hash(path)
        stamps = stage_fingerprints(frame_hash, reference_hash, policy)
        stamp_path = output / "checkpoints" / "by_video" / f"{path.stem}.json"
        old = json.loads(stamp_path.read_text()) if stamp_path.exists() else {}
        outputs = {kind: output / kind / "by_video" / path.name for kind in (*parts, "temporal")}
        reusable = {kind: old.get(kind) == stamps.get(kind) for kind in ("spatial", "temporal", "gold")}
        complete = all(p.exists() for p in outputs.values())
        if complete and all(reusable.values()):
            reused += 1
            video_id = old["video_id"]
        else:
            available = set(pq.read_schema(path).names)
            metadata = [c for c in ("video_id", "region", "region_type", "track_id", "region_source", "frame_id",
                                    "timestamp_s", "video_fps", "frame_count", "sample_fps", "sampling_window_s") if c in available]
            frame = pd.read_parquet(path, columns=metadata + [c for c in base if c in available])
            ids = frame.video_id.astype(str).unique()
            if len(ids) != 1:
                raise ValueError(f"Ambiguous video identity: {path}")
            video_id = ids[0]
            ref = reference[reference.video_id.eq(video_id)].copy()
            if ref.empty:
                raise ValueError(f"Silver video missing from baseline: {video_id}")
            fps = float(frame.video_fps.iloc[0])
            if not frame.sample_fps.eq(policy["sample_fps"]).all():
                raise ValueError(f"Sampling policy does not match persisted Silver: {video_id}")
            planned = sample_frame_indices(int(frame.frame_count.iloc[0]), max_frames=policy["max_frames"],
                                           fps=fps, sample_fps=policy["sample_fps"], window_s=policy.get('sampling_window_s'))
            if policy.get('sampling_window_s') is not None and ('sampling_window_s' not in frame or not frame.sampling_window_s.eq(policy['sampling_window_s']).all()):
                raise ValueError('Fixed-window policy disagrees with persisted Silver')
            if not frame.frame_id.isin(planned).all():
                raise ValueError(f"Persisted frames do not match the declared sampling schedule: {video_id}")
            medians, time_rows, audits, flags, supports = [], [], [], [], []
            need_spatial = not reusable["spatial"] or not all(outputs[k].exists() for k in ("spatial", "audit", "flags"))
            need_temporal = not reusable["temporal"] or not all(outputs[k].exists() for k in ("temporal", "support"))
            for region, group in frame.groupby("region", sort=False):
                identity = {"video_id": video_id, "region": str(region), "region_type": str(group.region_type.iloc[0])}
                if need_spatial:
                    values, audit, event_flags = spatial_audit(group, base, planned)
                    medians.append({**identity, **values})
                    for key, value in identity.items():
                        audit[key], event_flags[key] = value, value
                    audit["fallback_fraction"] = group.region_source.astype(str).str.contains("fallback").mean()
                    audit["largest_observed_gap_s"] = group.timestamp_s.sort_values().diff().max()
                    audits.append(audit)
                    flags.append(event_flags)
                if need_temporal:
                    values, support = temporal_summaries(group, temporal, planned, fps,
                                                         policy["min_support"], policy["gap_factor"])
                    time_rows.append({**identity, **values})
                    supports.append({**identity, **support})
            if need_spatial:
                spatial_frame = pd.DataFrame(medians)
                spatial_frame = ref.merge(spatial_frame.drop(columns="region_type"), on=["video_id", "region"], how="left", validate="one_to_one")
                write_dataframe_atomic(spatial_frame, outputs["spatial"])
                write_dataframe_atomic(pd.concat(audits, ignore_index=True), outputs["audit"])
                write_dataframe_atomic(pd.concat(flags, ignore_index=True), outputs["flags"])
            else:
                spatial_frame = pd.read_parquet(outputs["spatial"])
            if need_temporal:
                write_dataframe_atomic(pd.DataFrame(time_rows), outputs["temporal"])
                write_dataframe_atomic(pd.DataFrame(supports), outputs["support"])
            time_frame = pd.read_parquet(outputs["temporal"]).drop(columns="region_type")
            for kind, suffix in (("std", "_std"), ("candidate", "_abs_median")):
                keep = [c for c in time_frame if not c.startswith("temporal__") or c.endswith(suffix)]
                merged = spatial_frame.merge(time_frame[keep], on=["video_id", "region"], how="left", validate="one_to_one")
                temporal_columns = [c for c in merged if c.startswith("temporal__")]
                merged["temporal_missing_feature_ratio"] = merged[temporal_columns].isna().mean(axis=1)
                merged["gold_schema_version"] = POLICY_VERSION + "_" + kind
                write_dataframe_atomic(merged, outputs[kind])
                if kind == "candidate":
                    write_dataframe_atomic(merged.loc[merged.is_trainable.fillna(False)], outputs["training"])
            _save_stamp(stamp_path, {**stamps, "video_id": video_id, "policy": policy,
                                      "input_path": str(path), "input_sha256": frame_hash})
            computed += 1
        for kind in parts:
            parts[kind].append(outputs[kind])
        inventory.append({"video_id": video_id, "input": str(path), "sha256": frame_hash})
        if number % 100 == 0 or number == len(files):
            logger.info("Robust candidate: %s/%s videos; %s computed, %s reusable", number, len(files), computed, reused)
    if checkpoints_only:
        return {"videos": len(files), "computed": computed, "reused": reused, "checkpoints_only": True}
    filenames = {"spatial": "gold_spatial_median.parquet", "std": "gold_temporal_std.parquet",
                 "candidate": "gold_video_region_dataset.parquet", "training": "gold_training_dataset.parquet",
                 "audit": "signal_audit.parquet", "flags": "outlier_flags.parquet", "support": "temporal_support.parquet"}
    counts = {}
    for kind, filename in filenames.items():
        if not parts[kind]:
            raise ValueError("No persisted Silver videos found")
        counts[kind] = materialize_parts(parts[kind], output / filename)
    write_dataframe_atomic(pd.DataFrame(inventory), output / "input_inventory.parquet")
    summary = {"version": POLICY_VERSION, "policy": policy, "videos": len(files), "computed": computed,
               "reused": reused, "rows": counts, "spatial_features": len(base), "temporal_features": 2 * len(temporal),
               "reference_sha256": reference_hash, "reference_gold": str(reference_gold),
               "outliers": "flagged, preserved, excluded from main predictor inputs",
               "eligibility": "Inherited from baseline; temporal coverage does not silently exclude videos",
               "limitations": ["No new decoding or MediaPipe; missing frame causes may be unknown",
                               "Unannotated scene cuts cannot be detected from signal tables alone",
                               "Spatial coverage is observed-span coverage, not verified person visibility"]}
    write_json(summary, output / "summary.json")
    return summary


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("data/df26/gold/gold_video_region_dataset.parquet"))
    parser.add_argument("--frames-dir", type=Path, default=Path("data/df26/silver/frame_features"))
    parser.add_argument("--output", type=Path, default=Path("data/df26/robust_v1"))
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--stop-index", type=int)
    parser.add_argument("--checkpoints-only", action="store_true")
    args = parser.parse_args()
    policy = yaml.safe_load(args.params.read_text())["robust"]
    print(build(args.reference, args.frames_dir, args.output, policy, args.limit,
                args.start_index, args.stop_index, args.checkpoints_only))


if __name__ == "__main__":
    main()
