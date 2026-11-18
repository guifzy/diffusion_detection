"""One candidate method entrypoint; bulk preparation requires release gates."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.research.protocol import load_protocol, protocol_hash, extraction_options, robust_options, sha256, ROOT
from src.data_engineering.preprocessing.metadata import extract_face_metadata, metadata_is_current, extraction_signature
from src.data_engineering.datasets.gold import region_feature_fingerprint, _frame_features_are_current, add_manifest_governance_columns
from src.data_engineering.datasets.robust import build
from src.shared.features.extractor import build_video_features
from src.shared.core.io_utils import write_dataframe_atomic, write_json
from src.shared.video import get_video_properties, sample_frame_indices


def prepare(manifest, output, protocol=None, pilot=False):
    spec = load_protocol() if protocol is None else protocol
    output = Path(output).resolve()
    if not pilot:
        raise ValueError('Bulk execution is locked until reviewed release; use a bounded development pilot')
    table = pd.read_csv(manifest)
    if len(table) > 3 or table.empty:
        raise ValueError('Pilot accepts one to three videos, never the full suite')
    allowed = table.get('df26_allowed_for_training',pd.Series(False,index=table.index)).astype(str).str.lower().isin(['true','1'])
    if not allowed.all():
        raise ValueError('Pilot cannot use commercial/evaluation-only data')
    from src.research.review import held_out
    sources = table.df26_scenario.astype(str) + '/' + table.df26_clip_id.astype(str)
    if sources.map(held_out).any():
        raise ValueError('Pilot cannot consume reserved test origins')
    protected = [ROOT/'data/df26/gold', ROOT/'data/df26/silver', ROOT/'data/df26/robust_v1', ROOT/'data/gold',ROOT/'data/silver']
    if output in [ROOT,ROOT/'data',ROOT/'data/df26'] or any(output.is_relative_to(p) or p.is_relative_to(output) for p in protected):
        raise ValueError('Candidate output overlaps a protected baseline')
    marker = output/'protocol.json'
    if marker.exists() and protocol_hash(json.loads(marker.read_text())) != protocol_hash(spec):
        raise ValueError('Use a new output directory for another protocol')
    output.mkdir(parents=True,exist_ok=True)
    write_json(spec,marker)
    options = extraction_options(spec)
    signature = extraction_signature(**{k:v for k,v in options.items() if k!='allow_fallback'})
    reference_rows = []
    inventory = pd.read_csv(ROOT/spec['representation']['inventory'])
    spatial = inventory[inventory.derivative_order.eq(0)].raw_descriptor.tolist()
    temporal = sorted(inventory[inventory.derivative_order.eq(1)].raw_descriptor.unique())
    cv2.setNumThreads(1)
    for row in table.to_dict('records'):
        video = Path(row['storage_path'])
        video_id = row['video_id']
        props = get_video_properties(video)
        sampling = spec['sampling']
        planned = sample_frame_indices(props['frame_count'],sampling['max_frames'],props['fps'],sampling['sample_fps'],sampling['sampling_window_s'])
        metadata = output/'silver/face_metadata_json'/f'{video_id}_meta.json'
        if not metadata_is_current(metadata,video_id,signature):
            extract_face_metadata(video,metadata,video_id=video_id,
                silver_output_path=output/'silver/face_metadata'/f'{video_id}.parquet',**options)
        fingerprint = region_feature_fingerprint({'protocol':protocol_hash(spec),'video_sha256':sha256(video)},metadata)
        frame_path = output/'silver/frame_features'/f'{video_id}.parquet'
        if _frame_features_are_current(frame_path,video_id,fingerprint):
            frames = pd.read_parquet(frame_path)
        else:
            frames,_ = build_video_features(video,metadata,groups='abcde',max_frames=sampling['max_frames'],
                sample_fps=sampling['sample_fps'],label=row['label'],video_id=video_id)
            frames['feature_config_fingerprint'] = fingerprint
            write_dataframe_atomic(frames,frame_path)
        if set(frames.frame_id) != set(planned):
            raise ValueError('Decoder/metadata did not cover every planned frame')
        for region, group in frames.groupby('region'):
            entry = {key:group[key].iloc[0] for key in ('video_id','region_type','track_id','region_policy_version','region_policy_fingerprint')}
            valid = group.reindex(columns=spatial).replace([np.inf,-np.inf],np.nan)
            entry.update(region=region,n_frames=group.frame_id.nunique(),metadata_rows_used=group.frame_id.nunique(),
                         target_label=row['label'],label=row['label'],storage_path=str(video),
                         missing_feature_ratio=float(valid.isna().to_numpy().mean()),sampling_window_s=sampling['sampling_window_s'])
            entry['is_trainable'] = row['label'] in {'Real','Fake'} and valid.notna().any().any()
            entry = add_manifest_governance_columns(pd.DataFrame([entry]),pd.Series(row)).iloc[0].to_dict()
            reference_rows.append(entry)
    reference = pd.DataFrame(reference_rows)
    # This schema supplies governance and the frozen descriptor list, not legacy temporal values.
    empty = {f'{c}_mean':np.nan for c in spatial}
    empty.update({f'temporal__{c}__d{q}_std':np.nan for c in temporal for q in (1,2)})
    reference = pd.concat([reference,pd.DataFrame(empty,index=reference.index)],axis=1)
    reference_path = output/'reference_schema.parquet'
    previous = pd.read_parquet(reference_path) if reference_path.exists() else None
    if previous is None or not reference.equals(previous):
        write_dataframe_atomic(reference,reference_path)
    summary = build(reference_path,output/'silver/frame_features',output/'gold',robust_options(spec))
    write_json({'protocol_sha256':protocol_hash(spec),'status':'bounded_pilot_only','videos':len(table),
                'manifest_sha256':sha256(manifest),'aggregation':summary},output/'run.json')
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare'])
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--pilot',action='store_true')
    args=p.parse_args()
    print(prepare(args.manifest,args.output,pilot=args.pilot))


if __name__=='__main__':
    main()
