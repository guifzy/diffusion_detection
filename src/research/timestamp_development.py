"""Extend the timestamp pilot without opening reserved or commercial videos."""

import argparse
import hashlib
import json
import subprocess
from collections import deque
from pathlib import Path

import cv2
import pandas as pd

from src.research.protocol import ROOT, load_protocol, protocol_hash, sha256
from src.research.review import held_out
from src.research.timestamp_audit import analyze, probe
from src.shared.core.io_utils import write_dataframe_atomic, write_json
from src.shared.video import get_video_properties


def select(manifest, pilot_ids, limit, seed):
    if not 1 <= limit <= 96:
        raise ValueError('Development audit requires a limit between 1 and 96')
    if manifest.video_id.isna().any() or manifest.video_id.duplicated().any():
        raise ValueError('Manifest video identifiers must be unique and present')
    fields=['df26_scenario','df26_clip_id','df26_generator_family']
    real=manifest.label.eq('Real') & manifest.df26_generator_availability.isin(['real','unknown'])
    open_fake=manifest.label.eq('Fake') & manifest.df26_generator_availability.eq('open_weight')
    eligible=(manifest.df26_allowed_for_training.astype(str).str.strip().str.lower().isin(['true','1'])
              & (real | open_fake)
              & manifest[fields].notna().all(axis=1)
              & ~manifest.video_id.isin(pilot_ids))
    data=manifest.loc[eligible].copy()
    data['source_key']=data.df26_scenario.astype(str)+'/'+data.df26_clip_id.astype(str)
    data=data[~data.source_key.map(held_out)].copy()
    data['rank']=data.video_id.map(lambda key: hashlib.sha256(f'timestamp:{seed}:{key}'.encode()).hexdigest())
    groups=deque(deque(chunk.sort_values('rank').to_dict('records'))
                 for _,chunk in data.groupby(['label','df26_scenario','df26_generator_family']))
    rows=[]
    while groups and len(rows)<limit:
        group=groups.popleft()
        rows.append(group.popleft())
        if group:groups.append(group)
    return rows


def inspect(video, sampling):
    if not video.is_file():
        return dict(status='file_missing'),None
    props=get_video_properties(video)
    if props['frame_count']<=0 or not props['fps']>0:
        return dict(status='decoder_unavailable'),None
    if props['fps']<sampling['sample_fps']:
        return dict(status='nominal_fps_below_target',**props),None
    if props['duration_s']<sampling['sampling_window_s']:
        return dict(status='nominal_duration_below_window',**props),None
    payload=None
    try:
        payload,_=probe(video,sampling['sampling_window_s'])
        result=analyze(payload,props,sampling)
    except (ValueError, KeyError, OverflowError, ZeroDivisionError, subprocess.SubprocessError) as exc:
        status='probe_or_decode_failure' if payload is None else 'native_evidence_insufficient'
        result=dict(status=status,reason=str(exc))
    return result,payload


def run(manifest, pilot, limit=96):
    spec=load_protocol()
    output=ROOT/'data/reports/method_freeze'/f'timestamps_development_n{limit}'
    table=pd.read_csv(manifest)
    pilot_ids=set(pd.read_csv(pilot,usecols=['video_id']).video_id)
    rows=select(table,pilot_ids,limit,spec['evaluation']['seed'])
    if not rows:
        raise ValueError('No eligible development videos')
    version=subprocess.check_output(['ffprobe','-version'],text=True).splitlines()[0]
    config=dict(protocol_sha256=protocol_hash(spec),ffprobe=version,opencv=cv2.__version__,
                code_sha256=sha256(__file__),probe_sha256=sha256(Path(probe.__code__.co_filename)),
                sampling_code_sha256=sha256(ROOT/'src/shared/video.py'))
    cache_dir=output/'per_video'
    results=[]; reused=0
    for number,row in enumerate(rows,1):
        video=(ROOT/row['storage_path']).resolve()
        cache=cache_dir/(hashlib.sha256(row['video_id'].encode()).hexdigest()+'.json')
        identity=dict(**config,video_sha256=sha256(video) if video.is_file() else None)
        previous=json.loads(cache.read_text()) if cache.exists() else {}
        if previous.get('identity')==identity and previous['result']['status']!='probe_or_decode_failure':
            result=previous['result'];reused+=1
        else:
            result,payload=inspect(video,spec['sampling'])
            if payload is not None:write_json(payload,cache.with_suffix('.probe.json'))
            write_json(dict(identity=identity,result=result),cache)
        results.append(dict(video_id=row['video_id'],source_key=row['source_key'],label=row['label'],
                            scenario=row['df26_scenario'],generator=row['df26_generator_family'],
                            video_sha256=identity['video_sha256'],
                            **{k:v for k,v in result.items() if k!='observations'}))
        if number%12==0 or number==len(rows):
            print(f'Timestamp audit: {number}/{len(rows)}',flush=True)
    report=pd.DataFrame(results)
    write_dataframe_atomic(report,output/'video_audit.csv')
    for key in ['label','scenario','generator','source_key']:
        counts=report.groupby([key,'status'],dropna=False).size().rename('videos').reset_index()
        write_dataframe_atomic(counts,output/f'by_{key}.csv')
    summary=dict(status='development_sample_compatible' if report.status.eq('passed').all() else 'requires_follow_up',
                 videos=len(report),origins=report.source_key.nunique(),reused=reused,
                 counts=report.status.value_counts().to_dict(),manifest_sha256=sha256(manifest),
                 pilot_inventory_sha256=sha256(pilot),selection_limit=limit,
                 selection_seed=spec['evaluation']['seed'],**config,
                 scope='Development only, first four seconds; not a full dataset or final policy approval')
    write_json(summary,output/'summary.json')
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=ROOT/'data/bronze/manifests/bronze_manifest_df26.csv')
    parser.add_argument('--pilot-inventory',type=Path,
                        default=ROOT/'data/reviews/regions_v3_20261115/private/selection.csv')
    parser.add_argument('--limit',type=int,default=96)
    args=parser.parse_args()
    print(json.dumps(run(args.manifest,args.pilot_inventory,args.limit),indent=2))


if __name__=='__main__':
    main()
