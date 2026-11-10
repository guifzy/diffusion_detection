"""Validate candidate contracts without loading the whole audit table in RAM."""

import argparse
import json
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

from src.data_engineering.datasets.robust import file_hash
from src.shared.core.io_utils import write_json


def validate(candidate, output):
    candidate = Path(candidate)
    summary = json.loads((candidate / "summary.json").read_text())
    connection = duckdb.connect()
    connection.execute("SET memory_limit='512MB'")
    connection.execute("SET threads=1")
    paths = {"gold": candidate / "gold_video_region_dataset.parquet", "training": candidate / "gold_training_dataset.parquet",
             "support": candidate / "temporal_support.parquet", "audit": candidate / "signal_audit.parquet"}
    for name, path in paths.items():
        connection.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{str(path).replace(chr(39), chr(39)*2)}')")
    count, videos = connection.execute("SELECT count(*), count(DISTINCT video_id) FROM gold").fetchone()
    duplicates = connection.execute("SELECT count(*) FROM (SELECT video_id, region FROM gold GROUP BY ALL HAVING count(*)>1)").fetchone()[0]
    excluded = connection.execute("""SELECT count(*) FROM training WHERE NOT is_trainable
        OR df26_generator_availability='commercial'
        OR lower(CAST(df26_allowed_for_training AS VARCHAR)) NOT IN ('true','1')
        OR df26_allowed_for_training IS NULL""").fetchone()[0]
    temporal = [c for c in pq.read_schema(paths["gold"]).names if c.startswith("temporal__")]
    minimum = int(summary["policy"]["min_support"])
    checks = [f'(g."{c}" IS NOT NULL AND (s."{c.removesuffix("_abs_median")}_n_valid" < {minimum} OR s."{c.removesuffix("_abs_median")}_n_valid" IS NULL))' for c in temporal]
    insufficient = connection.execute("SELECT count(*) FROM gold g LEFT JOIN support s USING(video_id, region) WHERE " + " OR ".join(checks)).fetchone()[0]
    numeric = [f.name for f in pq.read_schema(paths["gold"]) if f.name.startswith(("temporal__", "lbp_", "sobel_", "lap_", "sift_", "fft_", "patch_", "photo_", "shadow_", "residual_"))]
    infinities = connection.execute("SELECT count(*) FROM gold WHERE " + " OR ".join(f'isinf("{c}")' for c in numeric)).fetchone()[0]
    broken_audit = connection.execute("SELECT count(*) FROM audit WHERE n_valid > n_observed_rows OR n_valid+n_missing<>n_observed_rows OR n_zero_valid>n_valid").fetchone()[0]
    expected = pq.ParquetFile(summary["reference_gold"]).metadata.num_rows
    rows_training, videos_training = connection.execute("SELECT count(*), count(DISTINCT video_id) FROM training").fetchone()
    result = {"status": "passed", "rows": count, "videos": videos, "training_rows": rows_training,
              "training_videos": videos_training, "columns": len(pq.read_schema(paths["gold"]).names),
              "duplicate_regions": duplicates, "ineligible_training_rows": excluded,
              "finite_temporal_without_support": insufficient, "infinite_rows": infinities,
              "inconsistent_audit_rows": broken_audit,
              "baseline_unchanged": file_hash(summary["reference_gold"]) == summary["reference_sha256"]}
    connection.close()
    if any((duplicates, excluded, insufficient, infinities, broken_audit)) or count != expected or videos != summary["videos"] or not result["baseline_unchanged"]:
        result["status"] = "failed"
    write_json(result, output)
    if result["status"] != "passed":
        raise ValueError(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=Path("data/df26/robust_v1"))
    parser.add_argument("--output", type=Path, default=Path("data/reports/df26_robust_validation.json"))
    args = parser.parse_args()
    print(validate(args.candidate, args.output))


if __name__ == "__main__":
    main()
