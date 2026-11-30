"""Read-only inventory audit plus bounded regional/relational projections."""

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.ml.regional import REGION_TYPES, RELATIONS, paired_relations, regional_view, relation_name
from src.research.protocol import ROOT, load_protocol, protocol_hash, sha256
from src.shared.core.io_utils import write_dataframe_atomic, write_json


def audit_inventory(inventory, gold, silver):
    report=inventory.copy()
    for name,table,column_field in [('gold',gold,'gold_column'),('silver',silver,'raw_descriptor')]:
        columns=report[column_field].tolist()
        report[f'{name}_in_pilot_schema']=report[column_field].isin(table.columns)
        for region in REGION_TYPES:
            block=table.loc[table.region_type.eq(region)].reindex(columns=columns)
            values=block.to_numpy(dtype=float,na_value=np.nan)
            report[f'{name}_{region}_finite']=np.isfinite(values).sum(axis=0)
    channel=report.operational_channel
    report['channel_role']=channel.map({'face':'target_mask_or_crop','border':'local_border_context',
                                        'background':'context_mask_or_crop'}).fillna('inspect_definition')
    approved={r[2] for r in RELATIONS}
    report['relation_prototype']=np.where(report.derivative_order.eq(0)&report.raw_descriptor.isin(approved),
                                          'selected_for_named_pairs_only','not_selected')
    return report


def main():
    spec=load_protocol()
    pilot=ROOT/'data/df26/method_temporal_gate_pilot'
    output=ROOT/'data/reports/method_freeze/regional_prototype'
    catalog=ROOT/spec['representation']['inventory']
    inventory=pd.read_csv(catalog)
    gold_path=pilot/'gold/gold_training_dataset.parquet'
    preflight_path=pilot/'temporal_preflight.json'
    checks=json.loads(preflight_path.read_text())
    paths=sorted((pilot/'silver/frame_features').glob('*.parquet'))
    if not 1<=len(paths)<=3 or {p.stem for p in paths}!=set(checks):
        raise ValueError('Pilot requires one to three checked Silver files')
    gold=pd.read_parquet(gold_path)
    if set(gold.video_id)!=set(checks):
        raise ValueError('Pilot Gold and temporal preflight disagree on population')
    frames=[];relations=[];schemas=[]
    descriptor_names=set(inventory.raw_descriptor)
    for path in paths:
        evidence=checks[path.stem]
        if evidence['status']!='passed':
            raise ValueError('Temporal preflight did not pass')
        schema=set(pq.read_schema(path).names)
        schemas.append(schema)
        columns=sorted((descriptor_names&schema)|{'video_id','frame_id','timestamp_s','region_type','track_id','region_source'})
        frame=pd.read_parquet(path,columns=columns)
        if set(frame.video_id)!={path.stem}:
            raise ValueError('Silver file has an unexpected video ID')
        planned=[o['frame_id'] for o in evidence['observations']]
        if set(frame.frame_id)!=set(planned):
            raise ValueError('Silver does not cover the planned frame ordinals')
        frames.append(frame)
        relations.append(paired_relations(frame,planned))
    output.mkdir(parents=True,exist_ok=True)
    audit=audit_inventory(inventory,gold,pd.concat(frames,ignore_index=True))
    for i,schema in enumerate(schemas,1):
        audit[f'silver_file_{i}_in_schema']=audit.raw_descriptor.isin(schema)
    contrasts=sorted(c for c in set.union(*schemas) if c.startswith(('face_bg_','face_border_','border_bg_','face_background_','border_background_')))
    contrast_report=pd.DataFrame({'silver_column':contrasts,'in_gold_inventory':[c in descriptor_names for c in contrasts],
                                  'silver_files_with_column':[sum(c in s for s in schemas) for c in contrasts]})
    regional=regional_view(gold,inventory.gold_column.tolist())
    relation=pd.concat(relations,ignore_index=True)
    write_dataframe_atomic(audit,output/'signal_audit.csv')
    write_dataframe_atomic(contrast_report,output/'context_contrasts.csv')
    write_dataframe_atomic(regional,output/'regional_view.parquet')
    write_dataframe_atomic(relation,output/'paired_relations.parquet')
    result=dict(protocol_sha256=protocol_hash(spec),inventory_sha256=sha256(catalog),
                inputs={str(p.relative_to(ROOT)):sha256(p) for p in [gold_path,preflight_path,*paths]},
                code_sha256=sha256(__file__),regional_code_sha256=sha256(ROOT/'src/ml/regional.py'),
                videos=len(checks),signals=len(audit),gold_schema_signals=int(audit.gold_in_pilot_schema.sum()),
                silver_schema_signals=int(audit.silver_in_pilot_schema.sum()),
                context_columns=len(contrasts),context_columns_in_inventory=int(contrast_report.in_gold_inventory.sum()),
                regional_rows=len(regional),relation_rows=len(relation),valid_relations=int(relation.value.notna().sum()),
                min_pairs=6,relations=[dict(name=relation_name(a,b,k,op),unit=u) for a,b,k,op,u in RELATIONS],
                scope='Technical pilot only; no class separation or model fit')
    write_json(result,output/'summary.json')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
