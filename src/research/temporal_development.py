"""Replay the existing development cohorts, fitting both regional temporal arms."""

import json

import pandas as pd

from src.ml.regional import REGION_TYPES, regional_view
from src.research.protocol import ROOT, load_protocol, protocol_hash, sha256
from src.research.regional_comparison import tabular_score
from src.research.regional_development import OUTPUT, pilot_pairs, select_pairs
from src.research.regional_followup import DEST, split_training
from src.research.temporal_endpoint import FAMILIES, evaluate
from src.shared.core.io_utils import write_dataframe_atomic, write_json


def arm_tables(regional, catalog, ids):
    if not catalog.derivative_order.isin([0,1,2]).all() or catalog.gold_column.duplicated().any():
        raise ValueError('Invalid temporal inventory')
    all_names=catalog.gold_column.tolist()
    spatial=catalog.loc[catalog.derivative_order.eq(0),'gold_column'].tolist()
    combined=pd.concat([regional[regional.region_type.eq(kind)].set_index('video_id')[all_names]
                        .reindex(ids).add_prefix(kind+'__') for kind in REGION_TYPES],axis=1)
    return {'spatial':combined[[kind+'__'+name for kind in REGION_TYPES for name in spatial]],
            'combined':combined}


def main(output=ROOT/'data/df26/temporal_development_v1'):
    spec=load_protocol()
    history,manifest,packet=pilot_pairs(spec,3)
    excluded=set(pd.read_csv(packet).source_key) | {p.source_key.iloc[0] for p in history}
    pairs=select_pairs(pd.read_csv(manifest),excluded,spec['evaluation']['seed'])
    selection=json.loads((DEST/'selection.json').read_text())
    evidence=json.loads((DEST/'summary.json').read_text())
    catalog_path=ROOT/spec['representation']['inventory']
    if (selection['ids']!=[p.video_id.tolist() for p in pairs] or selection['manifest_sha256']!=sha256(manifest)
            or evidence['inventory_sha256']!=sha256(catalog_path) or evidence['protocol_sha256']!=protocol_hash(spec)):
        raise ValueError('Development cohort or protocol differs from recorded pilot')
    catalog=pd.read_csv(catalog_path)
    train_pool=pd.concat(history).set_index('video_id')
    if not train_pool.index.is_unique:
        raise ValueError('Repeated historical training video')
    roster=pd.concat([p[['video_id','source_key','label']].assign(
        family=p.loc[p.label.eq('Fake'),'df26_generator_family'].item()) for p in pairs],ignore_index=True)
    if set(roster.family)!=set(FAMILIES) or set(roster.source_key)&set(train_pool.source_key):
        raise ValueError('Invalid development partition')
    write_dataframe_atomic(roster,output/'roster.csv')
    regions=[]; hashes={}
    for base,cohort in [(OUTPUT,history),(DEST,pairs)]:
        for i,pair in enumerate(cohort,1):
            path=base/f'pair_{i}/gold/gold_training_dataset.parquet'
            key=str(path.relative_to(ROOT))
            hashes[key]=sha256(path)
            if hashes[key]!=evidence['input_hashes'][key]:
                raise ValueError(f'Changed development Gold: {key}')
            table=regional_view(pd.read_parquet(path),catalog.gold_column.tolist())
            if set(table.video_id)!=set(pair.video_id):
                raise ValueError('Incomplete previously extracted batch')
            regions.append(table)
    ids=train_pool.index.append(pd.Index(roster.video_id))
    tables=arm_tables(pd.concat(regions),catalog,ids)
    pre=spec['preprocessing']
    settings=(pre['min_coverage'],pre['clip'],spec['estimator']['penalty'])
    results=[]; splits=[]
    for pair in pairs:
        test=pair.set_index('video_id')
        train=split_training(train_pool,test)
        family=test.loc[test.label.eq('Fake'),'df26_generator_family'].item()
        fold=pd.DataFrame(dict(family=family,extracted=True),index=test.index)
        for arm,table in tables.items():
            fold[arm]=tabular_score(table,train,test.index,settings)
        results.append(fold.reset_index())
        splits.append(train[['source_key','label','df26_generator_family']].assign(family=family).reset_index())
    write_dataframe_atomic(pd.concat(results),output/'outcomes.csv')
    write_dataframe_atomic(pd.concat(splits),output/'training.csv')
    result=evaluate(pd.read_csv(output/'roster.csv'),pd.read_csv(output/'outcomes.csv'),
                    spec['evaluation']['bootstrap_repeats'],spec['evaluation']['bootstrap_seed'])
    write_json(dict(**result,scope='development_integration_only',input_gold_hashes=hashes,
                    protocol_sha256=protocol_hash(spec),inventory_sha256=sha256(catalog_path),
                    artifact_hashes={name:sha256(output/name) for name in ['roster.csv','training.csv','outcomes.csv']},
                    implementation_hashes={name:sha256(ROOT/name) for name in [
                        'src/research/temporal_development.py','src/research/temporal_endpoint.py',
                        'src/research/regional_followup.py','src/research/regional_comparison.py',
                        'src/ml/regional.py','src/ml/regional_fusion.py','src/ml/preprocessing.py','eda/df26_eda.py']},
                    candidate_columns={k:len(v.columns) for k,v in tables.items()}),output/'summary.json')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
