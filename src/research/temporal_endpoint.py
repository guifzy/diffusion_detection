"""Evaluate frozen regional arms on a complete, predeclared open-family roster."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eda.df26_eda import _weighted_auc
from src.research.protocol import sha256
from src.shared.core.io_utils import write_json

FAMILIES = ('HunyuanVideo_1.5', 'LTX_2.3', 'Wan_2.2')
KEY = ['family', 'video_id']
ARMS = ['spatial', 'combined']


def evaluate(roster, outcomes, repeats=1000, seed=26):
    roster = roster[KEY + ['source_key', 'label']]
    outcomes = outcomes[KEY + ['extracted', *ARMS]].copy()
    if roster.isna().any().any() or set(roster.family) != set(FAMILIES):
        raise ValueError('Expected complete identities and exactly the three open folds')
    if not roster.label.isin(['Real', 'Fake']).all() or repeats < 1:
        raise ValueError('Invalid label or repeat count')
    if roster.groupby('video_id')[['source_key', 'label']].nunique().gt(1).any().any():
        raise ValueError('Inconsistent video identity across folds')
    rows = roster.merge(outcomes, on=KEY, how='outer', indicator=True, validate='one_to_one')
    if not rows._merge.eq('both').all():
        raise ValueError('Every planned video requires an explicit fold outcome')
    if not rows.extracted.isin([True, False]).all():
        raise ValueError('Expected explicit boolean extraction status')
    rows['extracted'] = rows.extracted.astype(bool)
    values = rows[ARMS].to_numpy(dtype=float)
    if np.isinf(values).any() or np.isfinite(values[~rows.extracted]).any():
        raise ValueError('Invalid score: use missing scores for failed extraction')
    rows[ARMS] = values
    rows['common'] = rows[ARMS].notna().all(axis=1)
    coverage = []
    groups = []
    sources, rows['source_index'] = np.unique(rows.source_key, return_inverse=True)
    for family in FAMILIES:
        fold = rows[rows.family.eq(family)]
        for label in ['Real', 'Fake']:
            group = fold[fold.label.eq(label)]
            record = dict(family=family, label=label, planned=len(group),
                          extraction_failures=int((~group.extracted).sum()), common=int(group.common.sum()))
            for arm in ARMS:
                record[arm+'_scored'] = int(group[arm].notna().sum())
                record[arm+'_abstentions'] = int((group.extracted & group[arm].isna()).sum())
            coverage.append(record)
        common = fold[fold.common]
        groups.append((common.label.eq('Fake').to_numpy(), common[ARMS].to_numpy(),
                       common.source_index.to_numpy()))

    def compute(weights):
        result = []
        for y, scores, indices in groups:
            w = weights[indices]
            if not w[y].any() or not w[~y].any():
                result.append((None, None, None))
                continue
            a,b = (float(_weighted_auc(y, scores[:,i], w)) for i in range(2))
            result.append((a,b,b-a))
        return result

    point = compute(np.ones(len(sources)))
    estimable = all(d is not None for _,_,d in point)
    draws = []
    if estimable:
        rng = np.random.default_rng(seed)
        for _ in range(repeats):
            weights = np.bincount(rng.integers(len(sources), size=len(sources)), minlength=len(sources))
            sampled = compute(weights)
            if all(d is not None for _,_,d in sampled):
                draws.append(np.mean([d for _,_,d in sampled]))
    return dict(coverage=coverage, by_family={f:dict(zip(['auc_spatial','auc_combined','delta'],row))
                for f,row in zip(FAMILIES,point)}, macro_delta=float(np.mean([d for _,_,d in point])) if estimable else None,
                percentile_95=np.quantile(draws,[.025,.975]).tolist() if draws else None,
                bootstrap_attempted=repeats if estimable else 0, bootstrap_valid=len(draws),
                bootstrap_discarded=repeats-len(draws) if estimable else 0, seed=seed)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['roster','outcomes','output']:
        parser.add_argument('--'+name, type=Path, required=True)
    args=parser.parse_args()
    result=evaluate(pd.read_csv(args.roster), pd.read_csv(args.outcomes))
    write_json(dict(**result, roster_sha256=sha256(args.roster), outcomes_sha256=sha256(args.outcomes)), args.output)
