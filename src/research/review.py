"""Prepare blinded regional annotation and evaluate independent human labels."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src.research.protocol import ROOT, extraction_options, load_protocol, protocol_hash, sha256
from src.shared.masks import decode_mask, encode_mask
from src.shared.video import standardize_frame
from src.shared.core.io_utils import write_json
from src.data_engineering.preprocessing.metadata import (
    extract_face_metadata, extraction_signature, metadata_is_current,
)


def held_out(source):
    value = hashlib.sha256(('df26-source-v1:' + source).encode()).digest()
    return int.from_bytes(value[:8], 'big') / 2**64 < .2


def selection(manifest, inventory, spec):
    """Select by source/seed, not by detection results or classifier performance."""
    data = manifest.copy()
    data['source_key'] = data.df26_scenario.astype(str) + '/' + data.df26_clip_id.astype(str)
    allowed = data.df26_allowed_for_training.astype(str).str.lower().isin(['true', '1'])
    data = data[allowed & ~data.source_key.map(held_out)].copy()
    old = inventory.merge(data[['video_id', 'source_key']], on='video_id', validate='many_to_one')
    excluded = set(old.source_key)
    cases = spec['review']['calibration_cases']
    calibration = old[old.case_id.isin(cases)].drop_duplicates('video_id')
    if len(calibration) != len(cases):
        raise ValueError('Calibration inventory incomplete')
    result = data[data.video_id.isin(calibration.video_id)].copy()
    result['role'] = 'calibration'
    result['dense'] = False
    available = data[~data.source_key.isin(excluded)]
    pairs = []
    for source, group in available.groupby('source_key', sort=True):
        real, fake = group[group.label.eq('Real')], group[group.label.eq('Fake')]
        if real.empty or fake.empty:
            continue
        rank = lambda v: hashlib.sha256(f"review:{spec['review']['seed']}:{v}".encode()).hexdigest()
        chosen = [part.assign(order=part.video_id.map(rank)).sort_values('order').iloc[0]
                  for part in (real, fake)]
        pairs.append((rank(source), chosen))
    pairs.sort(key=lambda item: item[0])
    count = spec['review']['validation_sources']
    if len(pairs) < count:
        raise ValueError('Insufficient independent development sources')
    for i, (_, pair) in enumerate(pairs[:count]):
        for row in pair:
            entry = row.to_frame().T.drop(columns='order')
            entry['role'] = 'validation'
            entry['dense'] = i < spec['review']['dense_validation_sources']
            result = pd.concat([result, entry], ignore_index=True)
    # No class or role order is revealed to the reviewer.
    result['blind_order'] = result.video_id.map(
        lambda s: hashlib.sha256(f"blind:{spec['review']['seed']}:{s}".encode()).hexdigest())
    return result.sort_values('blind_order').reset_index(drop=True)


def prepare(output, manifest=ROOT/'data/bronze/manifests/bronze_manifest_df26.csv',
            inventory=ROOT/'data/reports/df26_freeze_audit/audit/sample_inventory.csv'):
    spec = load_protocol()
    selected = selection(pd.read_csv(manifest), pd.read_csv(inventory, usecols=['case_id','video_id']), spec)
    return _prepare_selected(output,spec,selected)


def _prepare_selected(output,spec,selected):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    digest = protocol_hash(spec)
    marker = output/'private/protocol.json'
    if marker.exists() and protocol_hash(json.loads(marker.read_text())) != digest:
        raise ValueError('Protocol changed: create a separate packet directory')
    write_json(spec, marker)
    selected.to_csv(output/'private/selection.csv', index=False)
    public, private = [], []
    cv2.setNumThreads(1)
    options = extraction_options(spec)
    signature = extraction_signature(**{k:v for k,v in options.items() if k != 'allow_fallback'})
    (output/'images').mkdir(exist_ok=True)
    for number, row in enumerate(selected.itertuples(), 1):
        alias = f'V{number:03d}'
        video = Path(row.storage_path)
        metadata = output/'private/metadata'/f'{alias}.json'
        if metadata_is_current(metadata, row.video_id, signature):
            records = json.loads(metadata.read_text())
        else:
            records = extract_face_metadata(video, metadata, video_id=row.video_id,
                                           save_silver=False, **options)
        if len(records) != spec['sampling']['max_frames']:
            raise ValueError('Incomplete fixed-window decoding')
        positions = range(len(records)) if row.dense else [0, len(records)//2, len(records)-1]
        wanted = {int(records[p]['frame_id']):records[p] for p in positions}
        capture = cv2.VideoCapture(str(video))
        frame_id = 0
        video_hash = sha256(video)
        try:
            while wanted and capture.isOpened():
                ok, frame = capture.read()
                if not ok:
                    break
                if frame_id in wanted:
                    record = wanted.pop(frame_id)
                    image, _ = standardize_frame(frame, max_size=640)
                    h,w = image.shape[:2]
                    sy,sx = h/frame.shape[0],w/frame.shape[1]
                    image_id = f'{alias}_F{frame_id:06d}'
                    path = output/'images'/f'{image_id}.png'
                    if not cv2.imwrite(str(path), image):
                        raise OSError('Cannot save review frame')
                    common = dict(image_id=image_id,video=alias,frame_id=frame_id,
                                  time_s=float(record['timestamp_s']),width=w,height=h,
                                  image=f'images/{image_id}.png',sha256=sha256(path))
                    public.append(common)
                    faces = [dict(bbox=[float(x*s) for x,s in zip(r['bbox'],[sx,sy,sx,sy])],
                                  track_id=str(r['track_id'])) for r in record['regions']
                             if r['region_type']=='rosto_completo']
                    background = next((r for r in record['regions'] if r['region_type']=='fundo'),None)
                    mask = None
                    if background and 'mask_rle' in background:
                        original = 1-decode_mask(background['mask_rle'])
                        mask = encode_mask(cv2.resize(original,(w,h),interpolation=cv2.INTER_NEAREST))
                    private.append(dict(**common,role=row.role,dense=bool(row.dense),
                                        source_key=row.source_key,video_id=row.video_id,
                                        video_sha256=video_hash,faces=faces,person_mask=mask))
                frame_id += 1
        finally:
            capture.release()
        if wanted:
            raise ValueError('Review frame decoding failed')
        print(f'Review packet: {number}/{len(selected)} videos, {len(public)} frames',flush=True)
    prediction_body = dict(protocol_sha256=digest,frames=private)
    prediction_digest = hashlib.sha256(json.dumps(prediction_body,sort_keys=True).encode()).hexdigest()
    payload = dict(protocol_sha256=digest,frames=public,predictions_sha256=prediction_digest)
    packet_id = hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    payload['packet_id'] = packet_id
    write_json(dict(packet_id=packet_id,**prediction_body),output/'private/predictions.json')
    write_json(payload,output/'packet.json')
    (output/'packet.js').write_text('window.PACKET = '+json.dumps(payload)+';\n')
    for name in ['index.html','review.js','review.css']:
        shutil.copyfile(Path(__file__).parent/'assets'/name,output/name)
    shutil.copyfile(ROOT/'docs/guia_revisao_regioes.md',output/'GUIA.md')
    return dict(packet_id=packet_id,videos=len(selected),frames=len(public),status='awaiting_human_review')


def iou(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    inter=float(np.prod(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]))))
    union=float(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter)
    return inter/union if union>0 else 0.


def match_faces(scores, threshold):
    if not scores.size:
        return []
    # Maximize valid match count first, then total overlap; sub-threshold pairs
    # must not displace two valid matches in favor of a single high-IoU match.
    weights=np.where(scores>=threshold,1+scores/(min(scores.shape)+1),0.)
    rows,cols=linear_sum_assignment(-weights)
    return [(i,j) for i,j in zip(rows,cols) if scores[i,j]>=threshold]


def validate_annotations(packet, annotations):
    if annotations.get('packet_id') != packet['packet_id'] or annotations.get('protocol_sha256') != packet['protocol_sha256']:
        raise ValueError('Annotations belong to another packet/protocol')
    if not str(annotations.get('reviewer','')).strip():
        raise ValueError('Reviewer required')
    rows=annotations.get('frames',[])
    expected={f['image_id']:f for f in packet['frames']}
    if len(rows)!=len(expected) or len({r['image_id'] for r in rows})!=len(rows):
        raise ValueError('Annotation inventory incomplete or duplicated')
    result={}
    for row in rows:
        frame=expected.get(row['image_id'])
        if frame is None or row.get('sha256')!=frame['sha256'] or row.get('reviewed') is not True:
            raise ValueError('Unreviewed or mismatched frame')
        ids=[]
        for face in row.get('faces',[]):
            box=np.asarray(face['bbox'],float)
            if box.shape!=(4,) or not np.isfinite(box).all() or (box[:2]<0).any() or (box[2:]<box[:2]+1).any() or box[2]>frame['width'] or box[3]>frame['height']:
                raise ValueError('Invalid face rectangle')
            if face.get('pose') not in ['frontal','profile','occluded','uncertain'] or not str(face.get('track_id','')).strip():
                raise ValueError('Face pose and track required')
            ids.append(str(face['track_id']))
        if len(ids)!=len(set(ids)):
            raise ValueError('Duplicate human track in one frame')
        for polygon in row.get('persons',[]):
            points=np.asarray(polygon,float)
            if points.ndim!=2 or points.shape[0]<3 or points.shape[1]!=2 or not np.isfinite(points).all() or (points<0).any() or (points[:,0]>frame['width']).any() or (points[:,1]>frame['height']).any():
                raise ValueError('Invalid person polygon')
        # Empty collections explicitly mean no visible face/person, not missing work.
        if 'faces' not in row or 'persons' not in row:
            raise ValueError('Explicit face/person collections required')
        result[row['image_id']]=row
    return result


def evaluate(output, annotations, *, partial=False):
    output=Path(output)
    packet=json.loads((output/'packet.json').read_text())
    predictions=json.loads((output/'private/predictions.json').read_text())
    spec=json.loads((output/'private/protocol.json').read_text())
    if protocol_hash(spec)!=packet['protocol_sha256'] or predictions['packet_id']!=packet['packet_id']:
        raise ValueError('Packet provenance mismatch')
    body={k:v for k,v in predictions.items() if k!='packet_id'}
    if hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()!=packet.get('predictions_sha256'):
        raise ValueError('Predictions changed after packet preparation')
    for frame in packet['frames']:
        if sha256(output/frame['image'])!=frame['sha256']:
            raise ValueError('Review image changed')
    labels=json.loads(Path(annotations).read_text())
    if partial:
        hashes={f['image_id']:f['sha256'] for f in packet['frames']}
        rows=labels['frames']
        if (len(rows)!=len(hashes) or {r['image_id'] for r in rows}!=set(hashes)
                or any(r.get('sha256')!=hashes[r['image_id']] or type(r.get('reviewed')) is not bool for r in rows)):
            raise ValueError('Invalid inventory for partial review')
        keep={r['image_id'] for r in rows if r['reviewed']}
        reviewed=validate_annotations(dict(packet,frames=[f for f in packet['frames'] if f['image_id'] in keep]),
                                      dict(labels,frames=[r for r in rows if r['reviewed']]))
    else:
        reviewed=validate_annotations(packet,labels)
    tp=fp=fn=profile_tp=profile_n=switches=transitions=fragmentations=0
    dice=[]; per_video={}; previous={}
    for prediction in predictions['frames']:
        if prediction['role']!='validation':
            continue
        if prediction['image_id'] not in reviewed:
            previous={key:val for key,val in previous.items() if key[0]!=prediction['video']}
            continue
        human=reviewed[prediction['image_id']]
        gt,pred=human['faces'],prediction['faces']
        scores=np.array([[iou(a['bbox'],b['bbox']) for b in pred] for a in gt]).reshape(len(gt),len(pred))
        matches=match_faces(scores,spec['review']['iou_match'])
        n=len(matches);tp+=n;fp+=len(pred)-n;fn+=len(gt)-n
        count=per_video.setdefault(prediction['video'],dict(tp=0,fp=0,fn=0,source_key=prediction['source_key']))
        count['tp']+=n;count['fp']+=len(pred)-n;count['fn']+=len(gt)-n
        profile_n+=sum(a['pose']=='profile' for a in gt)
        profile_tp+=sum(gt[i]['pose']=='profile' for i,j in matches)
        if prediction['dense']:
            matched={str(gt[i]['track_id']):pred[j]['track_id'] for i,j in matches}
            visible={str(face['track_id']) for face in gt}
            for track in visible:
                key=(prediction['video'],track)
                old=previous.get(key)
                current=matched.get(track)
                if old and 0 < prediction['time_s']-old['time'] < .3:
                    if old['match'] is not None and current is not None:
                        transitions+=1;switches+=old['match']!=current
                    elif old['match'] is None and current is not None:
                        fragmentations+=1
                previous[key]={'time':prediction['time_s'],'match':current}
        mask=prediction.get('person_mask')
        if mask is not None:
            target=np.zeros((prediction['height'],prediction['width']),np.uint8)
            for polygon in human['persons']:
                cv2.fillPoly(target,[np.rint(polygon).astype(np.int32)],1)
            inferred=decode_mask(mask)
            denominator=int(target.sum())+int(inferred.sum())
            dice.append(2*int((target & inferred).sum())/denominator if denominator else 1.)
    precision=tp/(tp+fp) if tp+fp else None
    recall=tp/(tp+fn) if tp+fn else None
    profile=profile_tp/profile_n if profile_n else None
    policy=spec['review']
    gates=dict(precision=precision is not None and precision>=policy['acceptance_precision'],
               recall=recall is not None and recall>=policy['acceptance_recall'],
               profile=profile_n>=policy['minimum_profile_faces'] and profile>=policy['acceptance_profile_recall'],
               person_mask=len(dice)==sum(f['role']=='validation' for f in predictions['frames']) and bool(dice) and float(np.mean(dice))>=policy['acceptance_person_dice'],
               tracking=transitions>0 and switches<=policy['maximum_observed_id_switches'])
    report=dict(status='pilot_acceptance_passed' if all(gates.values()) else 'review_requires_follow_up',
                protocol_sha256=packet['protocol_sha256'],packet_id=packet['packet_id'],
                annotations_sha256=sha256(annotations),reviewer=json.loads(Path(annotations).read_text())['reviewer'],
                tp=tp,fp=fp,fn=fn,precision=precision,recall=recall,profile_faces=profile_n,
                profile_recall=profile,mean_person_dice=float(np.mean(dice)) if dice else None,
                observed_id_switches=switches,matched_adjacent_transitions=transitions,
                observed_reacquisitions=fragmentations,gates=gates,per_video=per_video,
                caveat='Pilot acceptance only; frames are clustered, no population-generalization or publication-readiness proof')
    if partial:
        frames=predictions['frames']
        valid=[f for f in frames if f['role']=='validation']
        kept=[f for f in valid if f['image_id'] in reviewed]
        report.update(status='partial_descriptive_only',reviewed_frames=len(reviewed),
                      planned_frames=len(frames),validation_frames=len(kept),planned_validation=len(valid),
                      masks_scored=len(dice),excluded=[f['image_id'] for f in frames if f['image_id'] not in reviewed],
                      validation_by_video={v:dict(planned=sum(f['video']==v for f in valid),
                        reviewed=sum(f['video']==v for f in kept),source_key=next(f['source_key'] for f in valid if f['video']==v))
                        for v in sorted({f['video'] for f in valid})})
        report.pop('gates')
    write_json(report,output/('partial_review_result.json' if partial else 'review_result.json'))
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','evaluate','partial'])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--annotations',type=Path)
    args=parser.parse_args()
    if args.command!='prepare' and args.annotations is None:
        parser.error('--annotations is required for evaluation')
    result=prepare(args.output) if args.command=='prepare' else evaluate(args.output,args.annotations,partial=args.command=='partial')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
