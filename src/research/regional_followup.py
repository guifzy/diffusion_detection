"""Prospective A/B development round, with both source and generator exclusion."""

import numpy as np
import pandas as pd

from src.data_engineering.method import prepare
from src.research.protocol import ROOT, load_protocol, sha256, protocol_hash
from src.research.regional_comparison import ARMS, TIE_ATOL, matrices, tabular_score
from src.research.regional_development import OUTPUT, pilot_pairs, select_pairs
from src.research.regional_development_report import collect_pilot
from src.shared.core.io_utils import write_dataframe_atomic, write_json

DEST = ROOT/'data/df26/regional_followup_v1'
PLAN = ROOT/'docs/protocolo_p6_novas_origens.md'


def split_training(old, test):
    families = test.loc[test.label.eq('Fake'), 'df26_generator_family']
    if len(families)!=1 or families.isna().any() or set(test.label)!={'Real','Fake'} or len(test)!=2:
        raise ValueError('Expected one labeled pair with known generator family')
    if set(old.source_key) & set(test.source_key) or not old.index.intersection(test.index).empty:
        raise ValueError('Development origins or IDs overlap')
    fake = old[old.label.eq('Fake')]
    if fake.df26_generator_family.isna().any():
        raise ValueError('Unknown training generator family')
    excluded = fake.loc[fake.df26_generator_family.eq(families.iloc[0]),'source_key']
    return old.loc[~old.source_key.isin(excluded)]


def main():
    spec=load_protocol()
    historical,manifest,packet=pilot_pairs(spec,3)
    excluded=set(pd.read_csv(packet).source_key) | {p.source_key.iloc[0] for p in historical}
    followup=select_pairs(pd.read_csv(manifest),excluded,spec['evaluation']['seed'])
    batches=[(p,OUTPUT/f'pair_{i}') for i,p in enumerate(historical,1)]
    write_json(dict(plan_sha256=sha256(PLAN),protocol_sha256=protocol_hash(spec),
                    manifest_sha256=sha256(manifest),packet_sha256=sha256(packet),
                    selection_sha256=sha256(ROOT/'src/research/regional_development.py'),
                    ids=[p.video_id.tolist() for p in followup]),DEST/'selection.json')
    for i,pair in enumerate(followup,1):
        print(f'Preparing new pair {i}/{len(followup)}',flush=True)
        path=DEST/f'pair_{i}.csv'
        write_dataframe_atomic(pair,path)
        directory=DEST/f'pair_{i}'
        prepare(path,directory,spec,pilot=True)
        batches.append((pair,directory))
    meta,blocks,related,provenance=collect_pilot(spec,3,DEST,batches=batches)
    tables=matrices(blocks,related)
    settings=(spec['preprocessing']['min_coverage'],spec['preprocessing']['clip'],spec['estimator']['penalty'])
    old=meta.loc[pd.concat(historical).video_id]
    assignments=[]; results=[]; scores=[]
    for pair in followup:
        test=meta.loc[pair.video_id]
        train=split_training(old,test)
        origin=test.source_key.iloc[0]
        family=test.loc[test.label.eq('Fake'),'df26_generator_family'].item()
        row=dict(source_key=origin,family=family,training_origins=train.source_key.nunique())
        fold=test[['source_key','label','df26_generator_family']].copy()
        for video in old.index:
            assignments.append(dict(held_origin=origin,video_id=video,partition='train' if video in train.index else 'excluded_family'))
        for arm,table in tables.items():
            fold[arm]=tabular_score(table,train,test.index,settings,quality=arm==ARMS[4])
            delta=fold.loc[fold.label.eq('Fake'),arm].item()-fold.loc[fold.label.eq('Real'),arm].item()
            row[arm]=np.nan if not np.isfinite(delta) else .5 if abs(delta)<=TIE_ATOL else float(delta>0)
        results.append(row); scores.append(fold)
    pairs=pd.DataFrame(results)
    common=pairs[[ARMS[0],ARMS[1]]].dropna()
    delta=(common[ARMS[1]]-common[ARMS[0]]).mean()
    for name,table in [('predictions',pd.concat(scores).reset_index()),('pair_concordance',pairs),
                       ('training_assignments',pd.DataFrame(assignments))]:
        write_dataframe_atomic(table,DEST/f'{name}.csv')
    write_json(dict(**provenance,plan_sha256=sha256(PLAN),code_sha256=sha256(__file__),
                    common_pairs=len(common),delta_B_minus_A=float(delta) if len(common) else None,
                    decision='inconclusive' if len(common)!=len(pairs) or delta==0 else 'favor_B' if delta>0 else 'favor_A'),
               DEST/'summary.json')
    print(pairs.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
