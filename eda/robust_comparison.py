"""Source-grouped INTERNAL validation of B0-B3; never selects on commercial videos."""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from eda.df26_eda import _holdout, _ridge_scores, _weighted_auc, source_bootstrap
from src.data_engineering.datasets.robust import file_hash
from src.ml.preprocessing import RobustPreprocessor
from src.shared.core.io_utils import write_dataframe_atomic, write_json
from src.shared.features.robust_temporal import temporal_summaries
from src.shared.video import sample_frame_indices


logger = logging.getLogger(__name__)


def shuffle_diagnostic(development, candidate, policy, output):
    """Small operator diagnostic, not a second estimate of model performance."""
    if not (Path(candidate) / "input_inventory.parquet").exists():
        write_dataframe_atomic(pd.DataFrame({"status": ["unavailable_without_frame_inventory"]}), output)
        return
    inventory = pd.read_parquet(Path(candidate) / "input_inventory.parquet").set_index("video_id")
    rows = []
    rng = np.random.default_rng(policy["seed"])
    temporal = sorted({c.removeprefix("temporal__").rsplit("__", 1)[0] for c in development
                       if c.startswith("temporal__")})
    sources = sorted(development.source_key.unique())[:3]
    selected = development[development.source_key.isin(sources)]
    for video_id in selected.index:
        path = Path(inventory.loc[video_id, "input"])
        if file_hash(path) != inventory.loc[video_id, "sha256"]:
            raise ValueError("Silver changed since candidate construction; rebuild before evaluation")
        import pyarrow.parquet as pq
        available = set(pq.read_schema(path).names)
        metadata = ["region", "frame_id", "timestamp_s", "track_id", "region_source", "video_fps", "frame_count"]
        frame = pd.read_parquet(path, columns=metadata + [c for c in temporal if c in available])
        fps = float(frame.video_fps.iloc[0])
        planned = sample_frame_indices(int(frame.frame_count.iloc[0]), policy["max_frames"], fps, policy["sample_fps"])
        changed = valid = 0
        for _, group in frame.groupby("region"):
            group = group.sort_values("timestamp_s").copy()
            boundary = (group.frame_id.map(dict(zip(planned, range(len(planned))))).diff().ne(1)
                        | group.track_id.ne(group.track_id.shift()) | group.region_source.ne(group.region_source.shift()))
            for _, segment in group.groupby(boundary.cumsum()):
                if len(segment) < policy["min_support"] + 2:
                    continue
                original, _ = temporal_summaries(segment, temporal, planned, fps, policy["min_support"], policy["gap_factor"])
                shuffled = segment.copy()
                for column in temporal:
                    if column in shuffled:
                        present = np.isfinite(shuffled[column].to_numpy(float))
                        shuffled.loc[present, column] = rng.permutation(shuffled.loc[present, column].to_numpy())
                altered, _ = temporal_summaries(shuffled, temporal, planned, fps, policy["min_support"], policy["gap_factor"])
                keys = [key for key in original if key.endswith("_abs_median") and np.isfinite(original[key]) and np.isfinite(altered[key])]
                valid += len(keys)
                changed += sum(not np.isclose(original[key], altered[key], rtol=1e-6, atol=1e-12) for key in keys)
        rows.append({"video_id": video_id, "valid_region_features": valid, "changed_region_features": changed,
                     "changed_fraction": changed / valid if valid else np.nan})
    write_dataframe_atomic(pd.DataFrame(rows), output)


def video_table(path):
    data = pd.read_parquet(path)
    data = data[data.is_trainable.fillna(False)].copy()
    if data.df26_generator_availability.eq("commercial").any():
        raise ValueError("Commercial rows cannot enter internal validation")
    features = [c for c in data if c.startswith(("lbp_", "sobel_", "lap_", "sift_", "patch_", "residual_", "fft_", "photo_", "shadow_", "temporal__"))]
    data[features] = data[features].replace([np.inf, -np.inf], np.nan)
    values = data.groupby(["video_id", "region_type"])[features].median().groupby("video_id").median()
    fields = ["target_label", "df26_scenario", "df26_clip_id", "df26_generator_family",
              "df26_generator_availability", "df26_allowed_for_training"]
    meta = data.groupby("video_id")[fields].first()
    meta["source_key"] = meta.df26_scenario.astype(str) + "/" + meta.df26_clip_id.astype(str)
    if meta[["df26_scenario", "df26_clip_id"]].isna().any().any():
        raise ValueError("Missing origin identity")
    quality = data.groupby("video_id")[["n_frames", "missing_feature_ratio"]].median()
    meta["qc_n_frames"] = quality.n_frames
    meta["qc_missing_feature_ratio"] = quality.missing_feature_ratio
    return values.join(meta), features


def ridge(train, test, columns, model_path, policy, clip):
    prep = RobustPreprocessor(policy["min_coverage"], clip).fit(train[columns], train)
    x, y = prep.transform(train[columns]).to_numpy(), train.target_label.eq("Fake").to_numpy(float)
    xt = prep.transform(test[columns]).to_numpy()
    x, xt = np.column_stack([np.ones(len(x)), x]), np.column_stack([np.ones(len(xt)), xt])
    weights = np.where(y > 0, .5 / y.sum(), .5 / (len(y) - y.sum()))
    penalty = np.eye(x.shape[1]); penalty[0, 0] = 0
    coef = np.linalg.solve(x.T @ (weights[:, None] * x) + penalty, x.T @ (weights * y))
    # Generator names contain periods; replacing a suffix would truncate the run ID.
    prep.save(Path(str(model_path) + ".json"))
    np.savez(Path(str(model_path) + ".npz"), coefficients=coef)
    return xt @ coef, len(prep.columns_), prep.flags(test[columns])


def evaluate(reference, candidate, output, policy):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    (output / "models").mkdir(exist_ok=True)
    paths = {"B0": Path(reference), "B1": Path(candidate) / "gold_spatial_median.parquet",
             "B2": Path(candidate) / "gold_temporal_std.parquet",
             "B3": Path(candidate) / "gold_video_region_dataset.parquet"}
    tables = {name: video_table(path) for name, path in paths.items()}
    population = tables["B0"][0].index
    if any(set(table.index) != set(population) for table, _ in tables.values()):
        raise ValueError("Representations differ in video population")
    families = sorted(tables["B0"][0].loc[lambda d: d.df26_generator_availability.eq("open_weight"), "df26_generator_family"].unique())
    rows, scores, assignments = [], [], []
    for family in families:
        source = tables["B0"][0]
        development = source[~source.source_key.map(_holdout) & ~source.df26_generator_family.eq(family)].copy()
        fold_key = development.source_key.map(lambda s: int.from_bytes(hashlib.sha256(f"robust-inner:{policy['seed']}:{s}".encode()).digest()[:8], "big") % policy["inner_folds"])
        for inner in range(policy["inner_folds"]):
            train_ids, validation_ids = development.index[fold_key != inner], development.index[fold_key == inner]
            if set(development.loc[train_ids, "source_key"]) & set(development.loc[validation_ids, "source_key"]):
                raise ValueError("Origin leakage")
            for partition, ids in (("train", train_ids), ("validation", validation_ids)):
                membership = development.loc[ids, ["source_key", "target_label"]].reset_index()
                membership["outer_family"], membership["inner_fold"], membership["partition"] = family, inner, partition
                assignments.append(membership)
            for name in ("B0", "B1", "B2", "B3", "B3_no_clip", "quality_only"):
                base = "B3" if name in ("B3_no_clip", "quality_only") else name
                table, columns = tables[base]
                train, test = table.loc[train_ids].copy(), table.loc[validation_ids].copy()
                if min(train.target_label.nunique(), test.target_label.nunique()) < 2:
                    raise ValueError("An internal partition has fewer than two classes")
                if name == "quality_only":
                    temporal = [c for c in columns if c.startswith("temporal__")]
                    for frame in (train, test):
                        frame["qc_missing_all"] = frame[columns].isna().mean(axis=1)
                        frame["qc_missing_temporal"] = frame[temporal].isna().mean(axis=1)
                    columns = ["qc_n_frames", "qc_missing_feature_ratio", "qc_missing_all", "qc_missing_temporal"]
                model_path = output / "models" / f"{family}_{inner}_{name}"
                if name == "B0":
                    prediction, retained = _ridge_scores(train, test, columns)
                    count, diagnostic = len(retained), pd.DataFrame(index=test.index)
                else:
                    prediction, count, diagnostic = ridge(train, test, columns, model_path, policy,
                                                         None if name == "B3_no_clip" else policy["clip"])
                labels = test.target_label.eq("Fake").to_numpy()
                rows.append({"outer_family": family, "inner_fold": inner, "representation": name,
                             "auc": _weighted_auc(labels, prediction, np.ones(len(test))),
                             "n_features": count, "n_train": len(train), "n_validation": len(test),
                             "n_train_sources": train.source_key.nunique(), "n_validation_sources": test.source_key.nunique()})
                result = test[["source_key", "target_label", "df26_generator_family"]].reset_index()
                result["score"], result["representation"], result["outer_family"], result["inner_fold"] = prediction, name, family, inner
                for col in diagnostic:
                    result[col] = diagnostic[col].to_numpy()
                scores.append(result)
            logger.info("Internal validation: leave %s / inner %s complete", family, inner)
    metrics, predictions = pd.DataFrame(rows), pd.concat(scores, ignore_index=True)
    write_dataframe_atomic(metrics, output / "inner_metrics.csv")
    write_dataframe_atomic(predictions, output / "oof_predictions.parquet")
    write_dataframe_atomic(pd.concat(assignments, ignore_index=True), output / "assignments.parquet")
    summary_rows = []
    for family, group in predictions.groupby("outer_family"):
        pivot = group.pivot(index=["video_id", "source_key", "target_label"], columns="representation", values="score")
        labels = pivot.index.get_level_values("target_label") == "Fake"
        sources = pivot.index.get_level_values("source_key").to_numpy()
        intervals = source_bootstrap(labels, {"spatial": pivot.B1.to_numpy(), "combined": pivot.B3.to_numpy()}, sources,
                                     repeats=policy["bootstrap_repeats"])
        for name in pivot:
            auc = _weighted_auc(labels, pivot[name].to_numpy(), np.ones(len(pivot)))
            item = {"outer_family": family, "representation": name, "oof_auc": auc,
                    "mean_inner_auc": metrics.query("outer_family == @family and representation == @name").auc.mean()}
            if name in ("B1", "B3"):
                item["auc_ci_low"], item["auc_ci_high"] = intervals["spatial" if name == "B1" else "combined"]
            if name == "B3":
                item["delta_vs_B1"] = auc - _weighted_auc(labels, pivot.B1.to_numpy(), np.ones(len(pivot)))
                item["delta_ci_low"], item["delta_ci_high"] = intervals["delta"]
            summary_rows.append(item)
    summary = pd.DataFrame(summary_rows)
    write_dataframe_atomic(summary, output / "comparison.csv")
    diagnostic_development = tables["B3"][0]
    diagnostic_development = diagnostic_development[~diagnostic_development.source_key.map(_holdout)]
    shuffle_diagnostic(diagnostic_development, candidate, policy, output / "shuffle_diagnostic.csv")
    ax = summary.pivot(index="outer_family", columns="representation", values="oof_auc").plot.bar(figsize=(11, 5))
    ax.set(ylabel="AUC OOF interna (nao e teste no gerador retido)", xlabel="Familia excluida do desenvolvimento", ylim=(0, 1))
    ax.axhline(.5, linestyle="--", color="gray")
    plt.tight_layout(); plt.savefig(output / "comparison.png", dpi=160); plt.close()
    write_json({"policy": policy, "inputs": {k: {"path": str(p), "sha256": file_hash(p)} for k, p in paths.items()},
                "code_sha256": file_hash(__file__),
                "preprocessing_sha256": file_hash(Path(__file__).resolve().parents[1] / "src/ml/preprocessing.py"),
                "videos": len(population), "status": "internal_validation_only", "commercial_evaluated": False,
                "method_status": "candidate_not_frozen",
                "notes": ["Held-out source clips and outer generators not scored in this run",
                          "No optimized hyperparameters; fixed ridge penalty 1",
                          "OOF confidence intervals condition on fitted internal models",
                          "Outer leave labels identify excluded generators, not test populations",
                          "Quality and outlier flags are diagnostics; no rows removed",
                          "B0 uses historical preprocessing; B1-B3 use 60% coverage and training-only transforms"]}, output / "summary.json")
    return summary


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("data/df26/gold/gold_video_region_dataset.parquet"))
    parser.add_argument("--candidate", type=Path, default=Path("data/df26/robust_v1"))
    parser.add_argument("--output", type=Path, default=Path("data/reports/df26_robust_v1"))
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    args = parser.parse_args()
    result = evaluate(args.reference, args.candidate, args.output, yaml.safe_load(args.params.read_text())["robust"])
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
