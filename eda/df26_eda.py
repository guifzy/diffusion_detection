"""DF26 exploratory analysis at the video-region grain.

Run after the DF26 Gold stage has completed. LOGOS is supplemented with a
source-clip holdout; fitted baselines remain exploratory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import mannwhitneyu


SIGNAL_PREFIXES = ("lbp_", "sobel_", "lap_", "sift_", "patch_", "residual_", "fft_", "photo_", "shadow_")
PALETTE = {"Real": "#087e8b", "Fake": "#d1495b"}


def family(column: str) -> str:
    base = column.removeprefix("temporal__")
    return next((prefix[:-1] for prefix in SIGNAL_PREFIXES if base.startswith(prefix)), "other")


def signal_columns(columns: list[str]) -> tuple[list[str], list[str]]:
    spatial = [name for name in columns if name.startswith(SIGNAL_PREFIXES)]
    temporal = [name for name in columns if name.startswith("temporal__") and name.endswith(
        ("__d1_std", "__d2_std", "__d1_abs_median", "__d2_abs_median"))]
    return spatial, temporal


def save_table(table: pd.DataFrame, path: Path) -> None:
    table.to_csv(path, index=False)


def heatmap(table: pd.DataFrame, path: Path, title: str, colorbar: str, vmin=None, vmax=None) -> None:
    if table.empty:
        return
    fig, ax = plt.subplots(figsize=(max(7, .75 * len(table.columns)), max(4, .6 * len(table))))
    values = table.to_numpy(dtype=float)
    plot = ax.imshow(values, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(table.columns)), table.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(table.index)), table.index, fontsize=8)
    ax.set_title(title)
    fig.colorbar(plot, ax=ax, label=colorbar)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _rank_auc(real: np.ndarray, fake: np.ndarray) -> float:
    if len(real) < 2 or len(fake) < 2:
        return float("nan")
    auc = float(mannwhitneyu(fake, real, alternative="two-sided").statistic / (len(fake) * len(real)))
    return max(auc, 1 - auc)


def _holdout(source_key: str) -> bool:
    digest = hashlib.sha256(f"df26-source-v1:{source_key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < 0.2


def _ridge_scores(train: pd.DataFrame, test: pd.DataFrame, columns: list[str]) -> tuple[np.ndarray, list[str]]:
    # Coverage and variance are assessed exclusively on training observations.
    columns = [column for column in columns if train[column].notna().mean() >= .2 and train[column].nunique() > 1]
    if not columns:
        return np.full(len(test), .5), []
    x_train = train[columns].to_numpy(dtype=np.float64)
    x_test = test[columns].to_numpy(dtype=np.float64)
    finite = np.isfinite(x_train)
    median = np.nanmedian(np.where(finite, x_train, np.nan), axis=0)
    median = np.nan_to_num(median, nan=0.0)
    x_train = np.where(finite, x_train, median)
    x_test = np.where(np.isfinite(x_test), x_test, median)
    scale = np.percentile(x_train, 75, axis=0) - np.percentile(x_train, 25, axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    x_train = np.clip((x_train - median) / scale, -10, 10)
    x_test = np.clip((x_test - median) / scale, -10, 10)
    y_train = (train.target_label == "Fake").to_numpy(dtype=float)
    weights = np.where(y_train > 0, .5 / max(y_train.sum(), 1), .5 / max((1 - y_train).sum(), 1))
    x_train = np.column_stack([np.ones(len(x_train)), x_train])
    x_test = np.column_stack([np.ones(len(x_test)), x_test])
    regularizer = np.eye(x_train.shape[1])
    regularizer[0, 0] = 0
    coefficients = np.linalg.solve(x_train.T @ (weights[:, None] * x_train) + regularizer, x_train.T @ (weights * y_train))
    return x_test @ coefficients, columns


def _weighted_auc(y: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(scores, kind="stable")
    y, scores, weights = y[order], scores[order], weights[order]
    _, first = np.unique(scores, return_index=True)
    pos = np.add.reduceat(weights * y, first)
    neg = np.add.reduceat(weights * (~y), first)
    denominator = pos.sum() * neg.sum()
    return float(np.sum(pos * (np.cumsum(neg) - .5 * neg)) / denominator) if denominator else float("nan")


def source_bootstrap(y: np.ndarray, scores: dict[str, np.ndarray], sources: np.ndarray, repeats: int = 500) -> dict:
    """Resample source clips jointly across classes, variants and model modes."""
    keys, indices = np.unique(sources, return_inverse=True)
    rng = np.random.default_rng(26)
    samples = {mode: [] for mode in scores}
    deltas = []
    for _ in range(repeats):
        weights = np.bincount(rng.integers(0, len(keys), len(keys)), minlength=len(keys))[indices]
        metrics = {mode: _weighted_auc(y, values, weights) for mode, values in scores.items()}
        for mode, auc in metrics.items():
            samples[mode].append(auc)
        if "combined" in metrics and "spatial" in metrics:
            deltas.append(metrics["combined"] - metrics["spatial"])
    result = {mode: np.nanquantile(values, [.025, .975]).tolist() for mode, values in samples.items()}
    if deltas:
        result["delta"] = np.nanquantile(deltas, [.025, .975]).tolist()
    return result


def logos_ablation(data: pd.DataFrame, features: list[str], splits: pd.DataFrame, output: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """LOGOS plus a common, deterministic holdout of source clips.

    Per-video medians prevent repeated regions of one video from inflating N.
    Feature orientation is learned on training videos only.
    """
    meta = splits[["video_id", "df26_logos_fold", "dataset_split"]].drop_duplicates()
    regional = data.groupby(["video_id", "region_type"], sort=False)[features].median(numeric_only=True)
    video = regional.groupby("video_id", sort=False).median()
    identity = data.groupby("video_id", sort=False)[["target_label", "df26_scenario", "df26_clip_id"]].first()
    if identity[["df26_scenario", "df26_clip_id"]].isna().any().any():
        raise ValueError("Missing source identity prevents a leakage-safe split")
    identity["source_key"] = identity.df26_scenario.astype(str) + "/" + identity.df26_clip_id.astype(str)
    video = video.join(identity)
    result = []
    model_result = []
    assignments, predictions = [], []
    for fold, rows in meta.groupby("df26_logos_fold", sort=True):
        if fold == "commercial_final":
            continue
        selected = rows.set_index("video_id").join(video, how="inner")
        source_test = selected.source_key.map(_holdout)
        train_real = selected[(selected.target_label == "Real") & ~source_test]
        test_real = selected[(selected.target_label == "Real") & source_test]
        train_fake = selected[(selected.target_label == "Fake") & (selected.dataset_split == "train") & ~source_test]
        test_fake = selected[(selected.target_label == "Fake") & (selected.dataset_split == "test") & source_test]
        if min(len(train_real), len(test_real), len(train_fake), len(test_fake)) < 2:
            continue
        train = pd.concat([train_real, train_fake])
        test = pd.concat([test_real, test_fake])
        if set(train.source_key) & set(test.source_key):
            raise ValueError("Source clips overlap between training and test")
        for partition, table in (("train", train), ("test", test)):
            membership = table[["source_key", "target_label"]].reset_index()
            membership["fold"], membership["partition"] = fold, partition
            assignments.append(membership)
        all_scores = {}
        for group in sorted({family(feature) for feature in features} | {"all"}):
            grouped = features if group == "all" else [feature for feature in features if family(feature) == group]
            for mode in ("spatial", "temporal", "combined"):
                columns = [feature for feature in grouped if mode == "combined" or feature.startswith("temporal__") == (mode == "temporal")]
                if columns:
                    scores, retained = _ridge_scores(train, test, columns)
                    labels_test = (test.target_label == "Fake").to_numpy()
                    model_result.append({"fold": fold, "family": group, "mode": mode,
                                         "n_features": len(retained), "auc": _weighted_auc(labels_test, scores, np.ones(len(test))),
                                         "n_train_real": len(train_real), "n_train_fake": len(train_fake),
                                         "n_test_real": len(test_real), "n_test_fake": len(test_fake),
                                         "n_train_sources": train.source_key.nunique(), "n_test_sources": test.source_key.nunique()})
                    if group == "all":
                        all_scores[mode] = scores
                        predicted = test[["source_key", "target_label"]].reset_index()
                        predicted["fold"], predicted["mode"], predicted["score"] = fold, mode, scores
                        predictions.append(predicted)
        intervals = source_bootstrap((test.target_label == "Fake").to_numpy(), all_scores, test.source_key.to_numpy())
        for item in model_result:
            if item["fold"] == fold and item["family"] == "all":
                item["auc_ci_low"], item["auc_ci_high"] = intervals[item["mode"]]
                if "delta" in intervals:
                    item["delta_ci_low"], item["delta_ci_high"] = intervals["delta"]
        for feature in features:
            a = train_real[feature].dropna().to_numpy()
            b = train_fake[feature].dropna().to_numpy()
            c = test_real[feature].dropna().to_numpy()
            d = test_fake[feature].dropna().to_numpy()
            if min(map(len, (a, b, c, d))) < 2:
                continue
            orientation = 1 if np.median(b) >= np.median(a) else -1
            auc = float(mannwhitneyu(orientation * d, orientation * c).statistic / (len(c) * len(d)))
            result.append({"fold": fold, "family": family(feature), "feature": feature,
                           "temporal": feature.startswith("temporal__"), "auc": auc,
                           "n_train_real": len(train_real), "n_train_fake": len(train_fake),
                           "n_test_real": len(test_real), "n_test_fake": len(test_fake)})
    if output is not None:
        save_table(pd.concat(assignments, ignore_index=True) if assignments else pd.DataFrame(), output / "logos_source_assignments.csv")
        save_table(pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame(), output / "logos_predictions.csv")
    return pd.DataFrame(result), pd.DataFrame(model_result)


def analyze(gold: Path, splits_path: Path, output: Path) -> dict:
    if not gold.is_file() or not splits_path.is_file():
        raise FileNotFoundError("Gold and LOGOS split manifest must exist before EDA")
    output.mkdir(parents=True, exist_ok=True)
    schema = pq.read_schema(gold)
    spatial, temporal = signal_columns(schema.names)
    features = spatial + temporal
    controls = ["video_id", "region", "region_type", "target_label", "is_trainable",
                "quality_flag", "df26_generator_family", "df26_generator_availability", "df26_scenario", "df26_clip_id"]
    data = pd.read_parquet(gold, columns=controls + features)
    if data.empty or not features:
        raise ValueError("Gold has no observations or selected signals")
    data[features] = data[features].replace([np.inf, -np.inf], np.nan)
    valid = data[data.target_label.isin(["Real", "Fake"])].copy()
    counts = valid.groupby(["target_label", "region_type", "is_trainable"], dropna=False).agg(
        rows=("video_id", "size"), videos=("video_id", "nunique")).reset_index()
    class_counts = valid.groupby("target_label").agg(rows=("video_id", "size"), videos=("video_id", "nunique")).reset_index()
    save_table(counts, output / "class_region_counts.csv")
    save_table(class_counts, output / "class_counts.csv")
    save_table(valid.groupby(["target_label", "df26_generator_family", "df26_generator_availability"], dropna=False)
               .agg(rows=("video_id", "size"), videos=("video_id", "nunique")).reset_index(),
               output / "generator_counts.csv")
    save_table(valid.groupby(["quality_flag", "target_label"], dropna=False).size().rename("rows").reset_index(),
               output / "quality_counts.csv")
    coverage = valid[features].isna().groupby([valid.target_label, valid.region_type]).mean().reset_index()
    save_table(coverage, output / "null_rate_by_class_region.csv")
    numeric = valid[features]
    q1, q3 = numeric.quantile(.25), numeric.quantile(.75)
    iqr = q3 - q1
    outlier_mask = (numeric.lt(q1 - 1.5 * iqr) | numeric.gt(q3 + 1.5 * iqr)).astype(float).where(numeric.notna())
    extreme_mask = (numeric.lt(q1 - 3 * iqr) | numeric.gt(q3 + 3 * iqr)).astype(float).where(numeric.notna())
    outlier = outlier_mask.mean()
    profile = pd.DataFrame({"feature": features, "family": [family(f) for f in features],
                            "temporal": [f in temporal for f in features],
                            "null_rate": numeric.isna().mean().to_numpy(),
                            "unique_values": numeric.nunique(dropna=True).to_numpy(),
                            "outlier_rate_iqr": outlier.to_numpy(),
                            "extreme_rate_3iqr": extreme_mask.mean().to_numpy(),
                            "median": numeric.median().to_numpy()})
    profile["constant"] = profile.unique_values.le(1)
    save_table(profile, output / "signal_profile.csv")
    save_table(outlier_mask.groupby([valid.target_label, valid.region_type]).mean().reset_index(),
               output / "outlier_rate_by_class_region.csv")
    save_table(valid.groupby("region_type")[features].nunique(dropna=True).le(1).reset_index(),
               output / "constant_signals_by_region.csv")
    null_summary = profile.groupby("family").null_rate.median().to_frame().T
    heatmap(null_summary, output / "null_rate_by_family.png", "Nulos medianos por família", "Fração", 0, 1)
    usable = valid[valid.is_trainable].copy()
    varying = [column for column in features if usable[column].nunique() > 1 and usable[column].notna().mean() > .2]
    video_features = usable.groupby(["video_id", "region_type"])[varying].median().groupby("video_id").median()
    correlations = video_features.corr(method="spearman", min_periods=20) if varying else pd.DataFrame()
    if not correlations.empty:
        correlations.to_csv(output / "spearman_video_matrix.csv")
        matrix = correlations.where(np.triu(np.ones(correlations.shape), 1).astype(bool)).stack().reset_index()
        matrix.columns = ["signal_a", "signal_b", "spearman_rho"]
        save_table(matrix.loc[matrix.spearman_rho.abs().ge(.9)].sort_values("spearman_rho", key=abs, ascending=False),
                   output / "strong_correlations.csv")
        matrix["family_a"] = matrix.signal_a.map(family)
        matrix["family_b"] = matrix.signal_b.map(family)
        reverse = matrix.rename(columns={"family_a": "family_b", "family_b": "family_a"})
        symmetric = pd.concat([matrix, reverse], ignore_index=True)
        family_corr = symmetric.assign(abs_rho=symmetric.spearman_rho.abs()).groupby(["family_a", "family_b"])
        family_corr = family_corr.abs_rho.median().unstack()
        heatmap(family_corr, output / "correlation_by_family.png", "Mediana |rho| entre famílias", "|rho|", 0, 1)
        representatives = [name for name in varying if name in correlations][:40]
        heatmap(correlations.loc[representatives, representatives], output / "correlation_matrix.png",
                "Spearman: primeiras 40 variáveis", "rho", -1, 1)
    else:
        save_table(pd.DataFrame(columns=["signal_a", "signal_b", "spearman_rho"]), output / "strong_correlations.csv")

    separation = []
    regional_videos = usable.groupby(["video_id", "region_type", "target_label"], as_index=False)[varying].median()
    for region, group in regional_videos.groupby("region_type"):
        for feature in varying:
            real = group.loc[group.target_label == "Real", feature].dropna().to_numpy()
            fake = group.loc[group.target_label == "Fake", feature].dropna().to_numpy()
            if len(real) < 2 or len(fake) < 2:
                continue
            separation.append({"region": region, "family": family(feature), "feature": feature,
                               "temporal": feature in temporal, "auc_absolute": _rank_auc(real, fake),
                               "n_real_videos": len(real), "n_fake_videos": len(fake)})
    separation_df = pd.DataFrame(separation)
    save_table(separation_df, output / "region_signal_separation.csv")
    if not separation_df.empty:
        aggregate = separation_df.groupby(["region", "family", "temporal"]).agg(
            features=("feature", "nunique"), median_auc=("auc_absolute", "median"),
            best_auc=("auc_absolute", "max")).reset_index()
        save_table(aggregate, output / "region_family_summary.csv")
        regional = aggregate.loc[~aggregate.temporal].pivot(index="region", columns="family", values="median_auc")
        heatmap(regional, output / "region_family_separation.png", "Separação estática por região/família", "AUC absoluta", .5, 1)
    splits = pd.read_csv(splits_path)
    ablation, model_ablation = logos_ablation(usable, features, splits, output)
    save_table(ablation, output / "logos_univariate_ablation.csv")
    save_table(model_ablation, output / "logos_family_model_ablation.csv")
    if not ablation.empty:
        best = ablation.groupby(["fold", "family", "temporal"], as_index=False).auc.median()
        save_table(best, output / "logos_family_temporal_summary.csv")
    if not model_ablation.empty:
        pivot = model_ablation.pivot(index=["fold", "family"], columns="mode", values="auc").reset_index()
        pivot["delta_combined_vs_spatial"] = pivot["combined"] - pivot["spatial"]
        intervals = model_ablation.loc[(model_ablation.family == "all") & (model_ablation["mode"] == "combined"), ["fold", "family", "delta_ci_low", "delta_ci_high"]]
        pivot = pivot.merge(intervals, on=["fold", "family"], how="left")
        save_table(pivot, output / "temporal_contribution_by_generator.csv")
        contribution = pivot.pivot(index="fold", columns="family", values="delta_combined_vs_spatial")
        heatmap(contribution, output / "temporal_contribution.png", "Δ AUC: combinado - estático", "Δ AUC", -.2, .2)
        overall = model_ablation[model_ablation.family == "all"]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        fold_names = sorted(overall.fold.unique())
        for offset, mode, label in ((-.2, "spatial", "Espacial"), (0, "temporal", "Temporal"), (.2, "combined", "Combinado")):
            values = overall[overall["mode"] == mode].set_index("fold").reindex(fold_names)
            ax.errorbar(np.arange(len(fold_names)) + offset, values.auc,
                        yerr=np.maximum(0, np.vstack([values.auc - values.auc_ci_low, values.auc_ci_high - values.auc])),
                        fmt="o", capsize=4, label=label)
        ax.axhline(.5, color="gray", linestyle="--", linewidth=1)
        ax.set_xticks(range(len(fold_names)), [name.removeprefix("logos_leave_") for name in fold_names])
        ax.set(ylabel="ROC-AUC (IC 95% por origem)", ylim=(0, 1), title="LOGOS + origens disjuntas: baseline exploratório")
        ax.legend(); fig.tight_layout(); fig.savefig(output / "logos_auc.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    class_counts.set_index("target_label").videos.reindex(["Real", "Fake"]).plot.bar(ax=ax, color=list(PALETTE.values()))
    ax.set(ylabel="Vídeos únicos", xlabel="Classe", title="Cobertura por classe")
    fig.tight_layout(); fig.savefig(output / "class_balance.png", dpi=160); plt.close(fig)
    if not separation_df.empty:
        top = separation_df.sort_values("auc_absolute", ascending=False).drop_duplicates("feature").head(6)
        fig, axes = plt.subplots(2, 3, figsize=(14, 7))
        save_table(top, output / "displayed_signals.csv")
        for ax, row in zip(axes.flat, top.itertuples()):
            feature = row.feature
            subset = regional_videos.loc[regional_videos.region_type == row.region, ["target_label", feature]].dropna()
            for label in ("Real", "Fake"):
                values = np.sort(subset.loc[subset.target_label == label, feature].to_numpy())
                if len(values):
                    ax.step(values, np.arange(1, len(values)+1)/len(values), label=label, color=PALETTE[label])
            lo, hi = subset[feature].quantile([.01, .99])
            if hi > lo:
                ax.set_xlim(lo, hi)
            ax.set_title(f"{row.region}\n{feature}", fontsize=8); ax.legend(fontsize=7)
            ax.set_ylabel("Fração acumulada")
        for ax in axes.flat[len(top):]: ax.axis("off")
        fig.tight_layout(); fig.savefig(output / "signal_distributions.png", dpi=160); plt.close(fig)
    summary = {"gold": str(gold), "rows": len(data), "videos": int(data.video_id.nunique()),
               "analysis_version": "source_disjoint_v2", "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "splits_sha256": hashlib.sha256(splits_path.read_bytes()).hexdigest(),
               "spatial_signals": len(spatial), "temporal_signals": len(temporal),
               "trainable_rows": len(usable), "logos_folds_evaluated": sorted(ablation.fold.unique().tolist()) if not ablation.empty else [],
               "notes": ["LOGOS ridge ablation is an exploratory fixed-regularization baseline, not optimized final model performance.",
                         "LOGOS is supplemented with a common deterministic 20% source-clip holdout (scenario/clip_id).",
                         "Feature screening, orientation, imputation and scaling use training videos only; source keys never overlap across partitions.",
                         "Confidence intervals use 500 paired bootstrap resamples of test source clips. Identity and source-channel disjointness are not established.",
                         "Regional separation reduces repeated same-type regions to one median observation per video.",
                         "Correlations use one observation per video: median by region type, then median across region types."]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, default=Path("data/df26/gold/gold_video_region_dataset.parquet"))
    parser.add_argument("--splits", type=Path, default=Path("data/bronze/manifests/df26_logos_splits.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/reports/df26_eda"))
    args = parser.parse_args()
    print(json.dumps(analyze(args.gold, args.splits, args.output), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
