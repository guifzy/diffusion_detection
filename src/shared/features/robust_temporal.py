"""Timestamp-aware derivative summaries; missing observations are never bridged."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def temporal_summaries(group, columns, planned_indices, fps, min_support=6, gap_factor=1.5):
    group = group.sort_values(["timestamp_s", "frame_id"])
    times = group.timestamp_s.to_numpy(float)
    indices = group.frame_id.to_numpy(int)
    values = group.reindex(columns=columns).to_numpy(float)
    positions = pd.Index(planned_indices).get_indexer(indices)
    unique = ~group.timestamp_s.duplicated(keep=False).to_numpy()
    dt = np.diff(times)
    expected = np.diff(indices) / fps if fps > 0 else np.full(len(dt), np.nan)
    adjacent = (positions[:-1] >= 0) & (np.diff(positions) == 1)
    valid = adjacent & unique[:-1] & unique[1:] & np.isfinite(dt) & (dt > 0)
    valid &= np.isfinite(expected) & (expected > 0) & (dt <= gap_factor * expected)
    if "region_source" in group:
        sources = group.region_source.fillna("unknown").to_numpy(str)
        valid &= sources[:-1] == sources[1:]
    if "track_id" in group:
        tracks = group.track_id.fillna("unknown").astype(str).to_numpy()
        valid &= tracks[:-1] == tracks[1:]
    d1 = np.full((max(len(values) - 1, 0), len(columns)), np.nan)
    pair = valid[:, None] & np.isfinite(values[:-1]) & np.isfinite(values[1:])
    np.divide(np.diff(values, axis=0), dt[:, None], out=d1, where=pair)
    middle = (times[:-1] + times[1:]) / 2
    d2 = np.full((max(len(d1) - 1, 0), len(columns)), np.nan)
    middle_dt = np.diff(middle)
    triple = np.isfinite(d1[:-1]) & np.isfinite(d1[1:])
    triple &= (np.isfinite(middle_dt) & (middle_dt > 0))[:, None]
    np.divide(np.diff(d1, axis=0), middle_dt[:, None], out=d2, where=triple)
    summaries, support = {}, {}
    for order, derivative in ((1, d1), (2, d2)):
        counts = np.isfinite(derivative).sum(axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            absolute = np.nanmedian(np.abs(derivative), axis=0)
            deviation = np.nanstd(derivative, axis=0)
        for j, column in enumerate(columns):
            base = f"temporal__{column}__d{order}"
            enough = counts[j] >= min_support
            summaries[f"{base}_std"] = float(deviation[j]) if enough else np.nan
            summaries[f"{base}_abs_median"] = float(absolute[j]) if enough else np.nan
            support[f"{base}_n_valid"] = int(counts[j])
    return summaries, support
