import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu

from eda.df26_eda import _ridge_scores, _weighted_auc, analyze, family, logos_ablation, signal_columns


def test_weighted_auc_matches_expanded_tied_sample():
    labels = np.array([False, True, False, True])
    scores = np.array([.1, .5, .5, .9])
    weights = np.array([3, 2, 1, 4])
    real = np.repeat(scores[~labels], weights[~labels])
    fake = np.repeat(scores[labels], weights[labels])
    expected = mannwhitneyu(fake, real).statistic / (len(fake) * len(real))
    assert np.isclose(_weighted_auc(labels, scores, weights), expected)


def test_ridge_screening_does_not_use_test_variation():
    train = pd.DataFrame({"target_label": ["Real", "Real", "Fake", "Fake"],
                          "sobel_signal": [0, 1, 2, 3], "fft_constant": [1, 1, 1, 1]})
    test = pd.DataFrame({"target_label": ["Real", "Fake"], "sobel_signal": [0, 3], "fft_constant": [-100, 100]})
    scores, retained = _ridge_scores(train, test, ["sobel_signal", "fft_constant"])
    assert retained == ["sobel_signal"]
    assert scores[0] < scores[1]


def test_signal_family_and_temporal_columns():
    spatial, temporal = signal_columns(["video_id", "sobel_face_mean", "temporal__sobel_face__d1_std", "quality_flag"])
    assert spatial == ["sobel_face_mean"]
    assert temporal == ["temporal__sobel_face__d1_std"]
    assert family(temporal[0]) == "sobel"


def test_signal_columns_include_robust_temporal_magnitudes():
    _, temporal = signal_columns(["sobel_face_median", "temporal__sobel_face__d1_abs_median",
                                  "temporal__sobel_face__d2_abs_median"])
    assert len(temporal) == 2


def _fixture():
    ids = [f"{kind}_{index}" for kind in ("real", "train_fake", "test_fake") for index in range(40)]
    data = pd.DataFrame({"video_id": ids, "region": "fundo", "region_type": "fundo",
                         "target_label": ["Real"] * 40 + ["Fake"] * 80,
                         "is_trainable": True, "quality_flag": "ok",
                         "df26_generator_family": ["real"] * 40 + ["X"] * 80,
                         "df26_generator_availability": ["real"] * 40 + ["open_weight"] * 80,
                         "df26_scenario": "test", "df26_clip_id": [str(i) for i in range(40)] * 3,
                         "sobel_signal": [0.1] * 40 + [0.9] * 80,
                         "temporal__sobel_signal__d1_std": [0.2] * 40 + [0.8] * 80})
    manifest = pd.DataFrame({"video_id": ids, "df26_logos_fold": "logos_leave_X", "dataset_split": ["train"] * 80 + ["test"] * 40})
    return data, manifest


def test_logos_uses_disjoint_sources(tmp_path):
    data, manifest = _fixture()
    result, model = logos_ablation(data, ["sobel_signal"], manifest, tmp_path)
    assert len(result) == 1
    assert result.iloc[0].n_train_real + result.iloc[0].n_test_real == 40
    assert result.iloc[0].n_test_fake == result.iloc[0].n_test_real
    assert result.iloc[0].auc == 1.0
    assert model.iloc[0].auc == 1.0
    members = pd.read_csv(tmp_path / "logos_source_assignments.csv")
    assert set(members.loc[members.partition == "train", "source_key"]).isdisjoint(
        members.loc[members.partition == "test", "source_key"])


def test_analysis_writes_tables_and_figures(tmp_path):
    data, manifest = _fixture()
    gold = tmp_path / "gold.parquet"
    data.to_parquet(gold)
    splits = tmp_path / "splits.csv"
    manifest.to_csv(splits, index=False)
    result = analyze(gold, splits, tmp_path / "eda")
    assert result["videos"] == 120
    assert (tmp_path / "eda" / "temporal_contribution_by_generator.csv").exists()
    assert (tmp_path / "eda" / "signal_distributions.png").exists()
