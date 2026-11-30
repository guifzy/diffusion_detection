"""Build a small qualitative eye/mouth sheet outside the blinded packet."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.data_engineering.preprocessing.metadata import extract_face_metadata
from src.research.protocol import ROOT, extraction_options, load_protocol, protocol_hash, sha256
from src.research.timestamp_development import select, inspect
from src.shared.core.io_utils import write_json
from src.shared.video import iter_sampled_frames, standardize_frame


def annotate(frame, regions):
    image,scale=standardize_frame(frame,480)
    annotated=image.copy()
    colors={'rosto_completo':(255,195,50),'olhos':(65,230,90),'boca':(210,55,255)}
    for region in regions:
        color=colors.get(region['region_type'])
        if color is None:
            continue
        x,y,r,b=(round(v*scale) for v in region['bbox'])
        cv2.rectangle(annotated,(x,y),(r,b),color,1)
        if region['region_type']=='rosto_completo':
            cv2.putText(annotated,str(region['track_id']),(x,max(12,y-4)),
                        cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)
    panel=np.zeros((max(290,image.shape[0]+30),980,3),np.uint8)
    h,w=image.shape[:2]
    panel[24:24+h,:w]=image
    panel[24:24+h,490:490+w]=annotated
    return panel


def main():
    spec=load_protocol()
    packet=ROOT/'data/reviews/regions_v3_20261115'
    audit=pd.read_csv(packet/'private/selection.csv',usecols=['source_key'])
    manifest=pd.read_csv(ROOT/'data/bronze/manifests/bronze_manifest_df26.csv')
    source=manifest.df26_scenario.astype(str)+'/'+manifest.df26_clip_id.astype(str)
    candidates=select(manifest[~source.isin(audit.source_key)],set(),96,spec['evaluation']['seed'])
    chosen=[];sources=set()
    for label in ('Real','Fake'):
        for row in (r for r in candidates if r['label']==label):
            if row['source_key'] not in sources:
                chosen.append(row);sources.add(row['source_key'])
            if sum(r['label']==label for r in chosen)==2:
                break
    if len(chosen)!=4:
        raise ValueError('Need four distinct non-packet development origins')
    output=ROOT/'data/reports/method_freeze/subregion_check'
    options=extraction_options(spec)
    cv2.setNumThreads(1)
    report=[]
    for i,row in enumerate(chosen,1):
        path=ROOT/row['storage_path']
        verdict,_=inspect(path,spec['sampling'])
        if verdict['status']!='passed':
            raise ValueError(f"Subregion pilot has incompatible temporal evidence: {verdict['status']}")
        records=extract_face_metadata(path,output/f'clip_{i}.json',video_id=row['video_id'],save_silver=False,**options)
        wanted={records[k]['frame_id']:records[k] for k in (0,10,19)}
        panels=[]
        for frame_id,frame,_ in iter_sampled_frames(path,options['max_frames'],options['sample_fps'],options['sampling_window_s']):
            if frame_id not in wanted:
                continue
            record=wanted[frame_id]
            panel=annotate(frame,record['regions'])
            cv2.putText(panel,f"Clip {i} | {record['timestamp_s']:.2f} s | olho verde / boca magenta",
                        (8,17),cv2.FONT_HERSHEY_SIMPLEX,.5,(240,240,240),1)
            panels.append(panel)
            report.append(dict(clip=i,frame_id=frame_id,video_id=row['video_id'],video_sha256=sha256(path),
                               source_key=row['source_key'],regions=[dict(type=r['region_type'],track=r['track_id'])
                               for r in record['regions']]))
        if len(panels)!=3 or not cv2.imwrite(str(output/f'clip_{i}.jpg'),np.vstack(panels)):
            raise ValueError('Could not produce complete qualitative sheet')
    write_json(dict(protocol_sha256=protocol_hash(spec),scope='qualitative_only',frames=report),output/'inventory.json')


if __name__=='__main__':
    main()
