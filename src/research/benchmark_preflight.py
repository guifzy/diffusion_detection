"""Count feasible LOGOS partitions from manifest metadata; no video or Gold access."""

import pandas as pd

from src.research.protocol import ROOT, sha256
from src.data_engineering.cohort_contract import contract
from src.shared.core.io_utils import write_dataframe_atomic


def inspect(manifest):
    rows=[]
    for family,data in contract(manifest).groupby('family'):
        source=data.source_key
        real=data.label.eq('Real')
        fake=data.label.eq('Fake')
        train=data.partition.eq('train')
        test=data.partition.eq('inference')
        counts=dict(train_real=int((train&real).sum()),train_fake=int((train&fake).sum()),
                    test_real=int((test&real).sum()),test_fake=int((test&fake).sum()))
        if min(counts.values())<2 or set(source[train]) & set(source[test]):
            raise ValueError(f'Unsupported benchmark fold: {family}: {counts}')
        rows.append(dict(family=family,**counts,train_sources=source[train].nunique(),test_sources=source[test].nunique()))
    return pd.DataFrame(rows)


if __name__=='__main__':
    manifest=ROOT/'data/bronze/manifests/bronze_manifest_df26.csv'
    counts=inspect(pd.read_csv(manifest))
    counts['manifest_sha256']=sha256(manifest)
    write_dataframe_atomic(counts,ROOT/'data/df26/regional_followup_v1/benchmark_manifest_counts.csv')
    print(counts.drop(columns='manifest_sha256').to_string(index=False))
