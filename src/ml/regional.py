"""Candidate projections: region types stay explicit and comparisons stay paired."""

import numpy as np
import pandas as pd


REGION_TYPES = ('rosto_completo', 'olhos', 'boca', 'corpo', 'fundo')
RELATIONS = (
    ('olhos', 'boca', 'lap_face_signed_variance', 'absolute', 'gray8_response_squared'),
    ('rosto_completo', 'corpo', 'photo_face_l_mean', 'signed', 'Lab_L8'),
    ('rosto_completo', 'fundo', 'photo_face_l_mean', 'signed', 'Lab_L8'),
)
MESH = {'mediapipe_face_detector_landmarker', 'mediapipe_face_landmarker'}
SOURCES = {region: MESH for region in REGION_TYPES[:3]}
SOURCES.update({region: {'mediapipe_image_segmenter'} for region in ('corpo', 'fundo')})


def _validate(table, keys):
    if table[keys].isna().any().any() or table.duplicated(keys).any():
        raise ValueError(f'Missing or duplicate regional key: {keys}')
    if not table.region_type.isin(REGION_TYPES).all():
        raise ValueError('Unknown region type')
    if not table.track_id.eq('global').eq(table.region_type.eq('fundo')).all():
        raise ValueError('Only background can use the global track')


def regional_view(gold, feature_columns):
    """One row per video/type, with an explicit allowlist of model inputs."""
    keys = ['video_id', 'region_type', 'track_id']
    _validate(gold, keys)
    if not feature_columns or len(feature_columns)!=len(set(feature_columns)) or set(keys)&set(feature_columns):
        raise ValueError('Expected a unique descriptor allowlist')
    selected = gold[keys+list(feature_columns)].copy()
    selected[list(feature_columns)] = selected[list(feature_columns)].replace([np.inf,-np.inf],np.nan)
    grouped = selected.groupby(keys[:2],sort=True)
    values = grouped[list(feature_columns)].median().copy()
    values['n_tracks'] = grouped.size()
    return values.reset_index()


def relation_name(left, right, descriptor, operation):
    return f'{left}__{right}__{descriptor}__{operation}'


def paired_relations(frames, planned_ids, min_pairs=6):
    """Compute a difference within a sampled frame, then summarize within track."""
    keys = ['video_id','frame_id','region_type','track_id']
    _validate(frames, keys)
    planned_ids = tuple(planned_ids)
    if len(set(planned_ids))!=len(planned_ids) or not 1<=min_pairs<=len(planned_ids):
        raise ValueError('Invalid sampling plan or pair support')
    if frames.empty or frames.video_id.nunique()!=1 or not frames.frame_id.isin(planned_ids).all():
        raise ValueError('Expected one video and frame ordinals belonging to its sampling plan')
    if not np.isfinite(frames.timestamp_s).all() or frames.groupby('frame_id').timestamp_s.nunique().gt(1).any():
        raise ValueError('A frame ordinal must have one finite timestamp')
    rows=[]
    for left,right,descriptor,operation,_unit in RELATIONS:
        a = frames[frames.region_type.eq(left)]
        b = frames[frames.region_type.eq(right)]
        matches = ['frame_id'] if right=='fundo' else ['frame_id','track_id']
        for track in sorted(set(a.track_id) or {None}):
            local = a[a.track_id.eq(track)]
            paired = local[local.region_source.isin(SOURCES[left])][matches+[descriptor]].merge(
                b[b.region_source.isin(SOURCES[right])][matches+[descriptor]], on=matches,
                validate='one_to_one', suffixes=('_left','_right'))
            delta = paired[descriptor+'_left']-paired[descriptor+'_right']
            delta = delta[np.isfinite(delta)]
            if operation=='absolute':
                delta=delta.abs()
            enough=len(delta)>=min_pairs
            rows.append(dict(video_id=frames.video_id.iloc[0],track_id=track,
                             relation=relation_name(left,right,descriptor,operation),
                             value=float(delta.median()) if enough else np.nan,
                             n_pairs=len(delta),n_planned=len(planned_ids),
                             coverage=len(delta)/len(planned_ids),
                             reason='' if enough else ('no_eligible_pair' if delta.empty else 'insufficient_support')))
    return pd.DataFrame(rows)
