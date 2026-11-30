"""Audit the six-video pilot and exercise nested fusion without ranking models."""

import json

import numpy as np
import pandas as pd

from src.data_engineering.datasets.robust_validation import validate
from src.data_engineering.method import check_observations
from src.ml.regional import paired_relations, regional_view
from src.ml.regional_fusion import RegionalFusion, design, fit_fusion
from src.research.protocol import ROOT, load_protocol, protocol_hash, sha256
from src.research.regional_development import OUTPUT, pilot_pairs
from src.shared.core.io_utils import write_dataframe_atomic, write_json


def collect_pilot(spec, rounds, output, *, batches=None):
    if batches is None:
        expected,_,_=pilot_pairs(spec,rounds)
        batches=[(pair,OUTPUT/f'pair_{index}') for index,pair in enumerate(expected,1)]
    catalog=ROOT/spec['representation']['inventory']
    features=pd.read_csv(catalog).gold_column.tolist()
    metadata=[]; regions=[]; relations=[]; context=[]; hashes={}; contracts=[]
    descriptor_columns=['video_id','frame_id','region_type','track_id','region_source','timestamp_s',
                        'lap_face_signed_variance','photo_face_l_mean','face_bg_photo_l_mean_signed_diff']
    for pair,directory in batches:
        preflight=directory/'temporal_preflight.json'
        gold=directory/'gold/gold_training_dataset.parquet'
        checks=json.loads(preflight.read_text())
        if set(checks)!=set(pair.video_id):
            raise ValueError('Unexpected pilot population')
        contracts.append(validate(directory/'gold',directory/'contracts.json'))
        regional=regional_view(pd.read_parquet(gold),features)
        if set(regional.video_id)!=set(pair.video_id):
            raise ValueError('Pilot Gold lost a selected video')
        metadata.append(pair); regions.append(regional)
        for path in (preflight,gold):
            hashes[str(path.relative_to(ROOT))]=sha256(path)
        for video_id,check in checks.items():
            path=directory/'silver/frame_features'/f'{video_id}.parquet'
            hashes[str(path.relative_to(ROOT))]=sha256(path)
            frame=pd.read_parquet(path,columns=descriptor_columns)
            if check['status']!='passed' or set(frame.video_id)!={video_id}:
                raise ValueError('Invalid temporal evidence or Silver identity')
            check_observations(frame[['frame_id','timestamp_s']].drop_duplicates().itertuples(index=False,name=None),check)
            relation=paired_relations(frame,[r['frame_id'] for r in check['observations']])
            relations.append(relation)
            # Compare only on the same eligible frames, with the same support rule.
            face=frame[frame.region_type.eq('rosto_completo') &
                       frame.region_source.isin(['mediapipe_face_detector_landmarker','mediapipe_face_landmarker'])]
            bg=frame[frame.region_type.eq('fundo') & frame.region_source.eq('mediapipe_image_segmenter')]
            paired=face.merge(bg[['frame_id','photo_face_l_mean']],on='frame_id',validate='many_to_one')
            paired['delta']=paired.photo_face_l_mean_x-paired.photo_face_l_mean_y
            for track,group in paired.groupby('track_id'):
                measures=group[['delta','face_bg_photo_l_mean_signed_diff']].replace([np.inf,-np.inf],np.nan).dropna()
                if len(measures)>=6:
                    context.append(dict(video_id=video_id,track_id=track,n_pairs=len(measures),
                                        paired=float(measures.delta.median()),
                                        contextual=float(measures.face_bg_photo_l_mean_signed_diff.median()),
                                        max_frame_difference=float((measures.delta-measures.face_bg_photo_l_mean_signed_diff).abs().max())))
    meta=pd.concat(metadata).set_index('video_id')
    regional=pd.concat(regions,ignore_index=True)
    relation=pd.concat(relations,ignore_index=True)
    blocks,related=design(regional,relation,meta.index,features)
    availability=pd.DataFrame({kind:block.notna().any(axis=1) for kind,block in blocks.items()}).join(related.notna())
    coverage=availability.join(meta.label).melt(id_vars='label',var_name='block',value_name='available')
    coverage=coverage.groupby(['label','block']).available.agg(
        available_videos='sum',total_videos='size').reset_index()
    write_dataframe_atomic(coverage,output/'coverage.csv')
    descriptor_coverage=[]
    for kind,block in blocks.items():
        for label in ('Real','Fake'):
            subset=block.loc[meta.label.eq(label)]
            counts=subset.notna().sum()
            descriptor_coverage.append(pd.DataFrame(dict(region_type=kind,label=label,descriptor=counts.index,
                                                         available_videos=counts.to_numpy(),total_videos=len(subset))))
    write_dataframe_atomic(pd.concat(descriptor_coverage,ignore_index=True),output/'descriptor_coverage.csv')
    write_dataframe_atomic(relation,output/'relation_support.parquet')
    write_dataframe_atomic(pd.DataFrame(context,columns=['video_id','track_id','n_pairs','paired','contextual','max_frame_difference']),
                           output/'context_comparison.csv')
    return meta,blocks,related,dict(protocol_sha256=protocol_hash(spec),inventory_sha256=sha256(catalog),
                                    input_hashes=hashes,videos=len(meta),origins=meta.source_key.nunique(),
                                    context_comparisons=len(context),contracts=contracts,
                                    regional_code_sha256=sha256(ROOT/'src/ml/regional.py'),
                                    report_code_sha256=sha256(__file__))


def main():
    spec=load_protocol()
    output=OUTPUT/'report'
    meta,blocks,related,provenance=collect_pilot(spec,1,output)
    forensics=spec['preprocessing']
    status=[]
    for fold,held in enumerate(sorted(meta.source_key.unique()),1):
        train=meta[meta.source_key.ne(held)]
        test=meta[meta.source_key.eq(held)]
        inner={source:i for i,source in enumerate(sorted(train.source_key.unique()))}
        train_blocks={k:v.loc[train.index] for k,v in blocks.items()}
        test_blocks={k:v.loc[test.index] for k,v in blocks.items()}
        for use_relations in (False,True):
            model,oof=fit_fusion(train_blocks,related.loc[train.index],train,inner,
                                 coverage=forensics['min_coverage'],clip=forensics['clip'],
                                 penalty=spec['estimator']['penalty'],use_relations=use_relations)
            scores=model.predict(test_blocks,related.loc[test.index])
            variant='with_relations' if use_relations else 'scores_only'
            model_path=output/'smoke_models'/f'fold_{fold}'/variant
            model.save(model_path)
            replay=RegionalFusion.load(model_path).predict(test_blocks,related.loc[test.index])
            pd.testing.assert_series_equal(replay,scores)
            status.append(dict(held_origin=held,variant=variant,test_videos=len(test),scored=int(scores.notna().sum()),
                               training_origins=sorted(inner),oof_regional_scores=int(oof.notna().sum().sum())))
    summary=dict(**provenance,fusion_code_sha256=sha256(ROOT/'src/ml/regional_fusion.py'),folds=status,
                 scope='Engineering smoke not a performance estimate or architecture comparison')
    write_json(summary,output/'summary.json')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
