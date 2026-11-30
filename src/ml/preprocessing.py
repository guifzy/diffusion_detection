"""Training-only robust transforms and diagnostic flags for tabular signals."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.shared.core.io_utils import write_json


class RobustPreprocessor:
    def __init__(self, min_coverage=.6, clip=None):
        self.min_coverage = min_coverage
        self.clip = clip

    def fit(self, frame, metadata=None):
        if not 0 < self.min_coverage <= 1 or (self.clip is not None and self.clip <= 0):
            raise ValueError("Invalid coverage or clipping policy")
        if metadata is not None:
            availability = metadata.get("df26_generator_availability", pd.Series(dtype=str))
            eligible = metadata.get("df26_allowed_for_training", pd.Series(True, index=metadata.index))
            if availability.eq("commercial").any() or not eligible.fillna(False).astype(str).str.lower().isin(["true", "1"]).all():
                raise ValueError("Evaluation-only data cannot fit preprocessing or a detector")
        numeric = frame.replace([np.inf, -np.inf], np.nan)
        # For numeric predictors, two distinct observed values are equivalent
        # to different finite extrema; reduce by column without a Python loop.
        retain = numeric.notna().mean().ge(self.min_coverage) & numeric.max().gt(numeric.min())
        self.columns_ = numeric.columns[retain].tolist()
        selected = numeric[self.columns_]
        self.median_ = selected.median()
        self.q1_, self.q3_ = selected.quantile(.25), selected.quantile(.75)
        self.scale_ = (self.q3_ - self.q1_).where(lambda v: v > 1e-12, 1.)
        return self

    def transform(self, frame):
        selected = frame.reindex(columns=self.columns_).replace([np.inf, -np.inf], np.nan)
        transformed = (selected.fillna(self.median_) - self.median_) / self.scale_
        return transformed.clip(-self.clip, self.clip) if self.clip is not None else transformed

    def flags(self, frame):
        selected = frame.reindex(columns=self.columns_).replace([np.inf, -np.inf], np.nan)
        iqr = self.q3_ - self.q1_
        return pd.DataFrame({
            "missing_fraction": selected.isna().mean(axis=1),
            "outlier_fraction": ((selected.lt(self.q1_ - 1.5 * iqr) | selected.gt(self.q3_ + 1.5 * iqr))
                                 .where(selected.notna()).mean(axis=1)),
            "extreme_fraction": ((selected.lt(self.q1_ - 3 * iqr) | selected.gt(self.q3_ + 3 * iqr))
                                 .where(selected.notna()).mean(axis=1)),
        }, index=frame.index)

    def save(self, path):
        write_json({"columns": self.columns_, "median": self.median_.to_dict(),
                    "q1": self.q1_.to_dict(), "q3": self.q3_.to_dict(), "scale": self.scale_.to_dict(),
                    "min_coverage": self.min_coverage, "clip": self.clip}, path)

    @classmethod
    def load(cls, path):
        state = json.loads(Path(path).read_text())
        prep = cls(state["min_coverage"], state["clip"])
        prep.columns_ = state["columns"]
        for attribute, key in (("median_", "median"), ("q1_", "q1"), ("q3_", "q3"), ("scale_", "scale")):
            setattr(prep, attribute, pd.Series(state[key], dtype=float).reindex(prep.columns_))
        return prep


def predict_saved_scores(frame, model_path):
    """Replay a saved ridge; scores are not calibrated probabilities."""
    model_path = Path(model_path)
    prep = RobustPreprocessor.load(Path(str(model_path) + ".json"))
    values = prep.transform(frame).to_numpy()
    coefficients = np.load(Path(str(model_path) + ".npz"))["coefficients"]
    return np.column_stack([np.ones(len(values)), values]) @ coefficients
