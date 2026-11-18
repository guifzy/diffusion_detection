"""Pilot redetection and paired ROI panels; no classifier or commercial tuning."""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from src.data_engineering.preprocessing.metadata import extract_face_metadata, metadata_is_current, extraction_signature
from src.shared.core.io_utils import write_dataframe_atomic
from src.shared.core.paths import metadata_path_for_video
from src.shared.masks import decode_mask


def fresh(inventory, output, cases):
    selected = pd.read_csv(inventory)
    selected = selected[selected.case_id.isin(cases)]
    manifest = pd.read_csv('data/bronze/manifests/bronze_manifest_df26.csv')
    manifest = manifest[manifest.video_id.isin(selected.video_id)]
    if len(manifest) != len(cases):
        raise ValueError('Requested cases are absent or duplicated')
    if not manifest.df26_allowed_for_training.astype(str).str.lower().isin(['true','1']).all():
        raise ValueError('Commercial or ineligible data cannot enter the pilot')
    results = []
    for row in manifest.itertuples():
        path = metadata_path_for_video(Path(row.storage_path),output/'silver/face_metadata_json',row.video_id)
        if metadata_is_current(path,row.video_id,extraction_signature(max_frames=25,sample_fps=5.)):
            records = json.loads(path.read_text())
        else:
            records = extract_face_metadata(row.storage_path,path,video_id=row.video_id,
                silver_output_path=output/'silver/face_metadata'/f'{row.video_id}.parquet',
                max_frames=25,sample_fps=5.,allow_fallback=False)
        faces = [r for f in records for r in f['regions'] if r['region_type']=='rosto_completo']
        results.append({'video_id':row.video_id,'frames':len(records),
                        'face_observations':len(faces),'tracks':len({r['track_id'] for r in faces}),
                        'frames_without_face':sum(f['face_count']==0 for f in records)})
    write_dataframe_atomic(manifest,output/'manifest.csv')
    write_dataframe_atomic(pd.DataFrame(results),output/'fresh_comparison.csv')
    return pd.DataFrame(results)


def panels(inventory, candidate, output, cases):
    output.mkdir(parents=True,exist_ok=True)
    selected = pd.read_csv(inventory)
    selected = selected[selected.case_id.isin(cases)]
    for row in selected.itertuples():
        old = json.loads(Path(row.metadata_path).read_text())
        path = metadata_path_for_video(Path(row.storage_path),candidate/'silver/face_metadata_json',row.video_id)
        new = {f['frame_id']:f for f in json.loads(path.read_text())}
        positions = np.unique(np.linspace(0,len(old)-1,3).astype(int))
        fig, axes = plt.subplots(2,len(positions),figsize=(15,7),squeeze=False)
        capture = cv2.VideoCapture(row.storage_path)
        for j, position in enumerate(positions):
            record = old[position]
            capture.set(cv2.CAP_PROP_POS_FRAMES,int(record['frame_id']))
            ok, frame = capture.read()
            if not ok:
                raise ValueError('Frame unavailable')
            for i, current in enumerate([record,new[record['frame_id']]]):
                ax = axes[i,j]
                ax.imshow(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                for region in current['regions']:
                    if region['region_type']!='rosto_completo':
                        continue
                    x,y,r,b = region['bbox']
                    ax.add_patch(Rectangle((x,y),r-x,b-y,fill=False,color='#b42087' if i==0 else '#087e8b',linewidth=2))
                    ax.text(x,y,region['track_id'],color='white',backgroundcolor='black',fontsize=8,clip_on=True)
                ax.set_title(f"{'Anterior' if i==0 else 'Candidata v2'}: frame {record['frame_id']}")
                ax.axis('off')
        capture.release()
        fig.suptitle(row.case_id+' / comparacao de regioes, nao classificacao de autenticidade')
        fig.tight_layout()
        fig.savefig(output/f'{row.case_id}.png',dpi=120)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['fresh','panels','smoke-manifest','mask-panels','native-smoke'])
    p.add_argument('--inventory',type=Path,default=Path('data/reports/df26_freeze_audit/audit/sample_inventory.csv'))
    p.add_argument('--candidate',type=Path,default=Path('data/df26/regions_v2_pilot'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cases',nargs='+',default=['case_01','case_02','case_03','case_05','case_12','case_13','case_15','case_22','case_24','case_26','case_27','case_30'])
    a = p.parse_args()
    if a.mode=='native-smoke':
        from src.shared.features.extractor import build_video_features
        from src.shared.core.io_utils import write_json
        cv2.setNumThreads(1)
        row=pd.read_csv(a.inventory).query("case_id == 'case_05'").iloc[0]
        meta=metadata_path_for_video(Path(row.storage_path),a.candidate/'silver/face_metadata_json',row.video_id)
        frame,_=build_video_features(row.storage_path,meta,groups='abcde',max_frames=1,sample_fps=5.,video_id=row.video_id,label='Real')
        assert set(frame.region_type)=={'rosto_completo','olhos','boca','corpo','fundo'}
        assert not np.isinf(frame.select_dtypes('number').to_numpy()).any()
        write_dataframe_atomic(frame,a.output/'native_frame_smoke.parquet')
        write_json({'status':'passed','video_id':row.video_id,'frames':1,'regions':len(frame),'groups':'abcde','infinities':0,
                    'purpose':'native RLE-to-signals integration, not temporal evaluation'},a.output/'native_frame_smoke.json')
    elif a.mode=='mask-panels':
        a.output.mkdir(parents=True,exist_ok=True)
        inventory=pd.read_csv(a.inventory)
        for row in inventory[inventory.case_id.isin(a.cases)].itertuples():
            path=metadata_path_for_video(Path(row.storage_path),a.candidate/'silver/face_metadata_json',row.video_id)
            record=json.loads(path.read_text())[0]
            bg=next(r for r in record['regions'] if r['region_type']=='fundo')
            if 'mask_rle' not in bg:
                raise ValueError('This panel requires actual persisted segmentation, not legacy boxes')
            mask=decode_mask(bg['mask_rle'])
            capture=cv2.VideoCapture(row.storage_path)
            capture.set(cv2.CAP_PROP_POS_FRAMES,record['frame_id'])
            ok,frame=capture.read()
            capture.release()
            if not ok:
                raise ValueError('Cannot decode mask panel')
            rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            fig,axes=plt.subplots(1,3,figsize=(15,5))
            for ax,values,title in zip(axes,[rgb,rgb*(1-mask[:,:,None]),rgb*mask[:,:,None]],['Original','Pessoas segmentadas','Fundo efetivo']):
                ax.imshow(values);ax.set_title(title);ax.axis('off')
            fig.tight_layout();fig.savefig(a.output/f'{row.case_id}_masks.png',dpi=120);plt.close(fig)
    elif a.mode=='smoke-manifest':
        inventory=pd.read_csv(a.inventory)
        ids=inventory.loc[inventory.case_id.isin(['case_04','case_05','case_08']),'video_id']
        manifest=pd.read_csv(a.candidate/'manifest.csv')
        selected=manifest[manifest.video_id.isin(ids)]
        if len(selected)!=3:
            raise ValueError('Smoke requires the three prescribed development videos')
        write_dataframe_atomic(selected,a.output)
    elif a.mode=='fresh':
        print(fresh(a.inventory,a.output,a.cases).to_string(index=False))
    else:
        panels(a.inventory,a.candidate,a.output,a.cases)


if __name__=='__main__':
    main()
