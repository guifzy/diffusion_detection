"""Versioned, resumable migration of persisted ROIs without altering the baseline."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import logging
from pathlib import Path

import cv2
import pandas as pd

from src.data_engineering.preprocessing.metadata import (
    _region_entry, write_silver_face_metadata,
)
from src.data_engineering.preprocessing.region_policy import (
    POLICY_VERSION, RegionTracker, policy_fingerprint, validated_candidates,
)
from src.shared.core.io_utils import write_dataframe_atomic, write_json
from src.shared.core.paths import metadata_path_for_video


def digest(path):
    import hashlib
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def refine_records(records, video_path):
    tracker = RegionTracker()
    capture = cv2.VideoCapture(str(video_path))
    corrected, mappings = [], []
    try:
        for old in records:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(old['frame_id']))
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Cannot decode {video_path}/{old['frame_id']}")
            if (frame.shape[1], frame.shape[0]) != (old['frame_width'], old['frame_height']):
                raise ValueError('Metadata and decoded geometry disagree')
            faces = [r for r in old['regions'] if r['region_type'] == 'rosto_completo']
            candidates, rejected = validated_candidates(faces)
            ids = tracker.assign(candidates, float(old['timestamp_s']), frame)
            regions = []
            for candidate, identifier in zip(candidates, ids):
                mappings.append({'video_id': old['video_id'], 'frame_id': old['frame_id'],
                                 'old_region': candidate['region'], 'old_track_id': candidate['track_id'],
                                 'new_track_id': f'face_{identifier}', 'new_region': f'rosto_completo_{identifier}'})
                for region in old['regions']:
                    if region['track_id'] == candidate['track_id'] and region['region_type'] != 'fundo':
                        entry = _region_entry(region['region_type'], identifier, region['bbox'], region['source'],
                                              polygon=region.get('polygon'), landmarks=region.get('landmarks'),
                                              confidence=region.get('confidence'))
                        regions.append(entry)
            regions.extend(deepcopy(r) for r in old['regions'] if r['region_type'] == 'fundo')
            for region in regions:
                if region['region_type']=='fundo' and 'mask_rle' not in region:
                    region['source']='computed_background_legacy_boxes'
                elif region['region_type']=='corpo' and region['source']=='mediapipe_image_segmenter' and 'mask_rle' not in region:
                    region['source']='legacy_segmenter_bbox'
            if not any(r['region_type'] == 'fundo' for r in regions):
                regions.append(_region_entry('fundo', 'global', [0,0,frame.shape[1],frame.shape[0]], 'computed_background'))
            item = deepcopy(old)
            primary = next((r for r in regions if r['region_type'] == 'rosto_completo'), regions[-1])
            item.update(regions=regions, face_count=len(candidates), region_count=len(regions),
                        bbox=primary['bbox'], bbox_expanded=primary['bbox'], source=primary['source'],
                        detector_score=primary.get('confidence'), region_policy_version=POLICY_VERSION,
                        region_policy_fingerprint=policy_fingerprint(), rejected_candidates=rejected,
                        region_status='confirmed_mesh' if candidates else 'no_confirmed_face',
                        region_migration='persisted_geometry_no_redetection')
            corrected.append(item)
    finally:
        capture.release()
    return corrected, mappings


def migrate(manifest_path, metadata_dir, output, selection=None):
    output = Path(output)
    if output.resolve() == Path(metadata_dir).resolve() or output.resolve() in Path(metadata_dir).resolve().parents:
        raise ValueError('Output must be separate from the baseline metadata tree')
    manifest = pd.read_csv(manifest_path)
    allowed = manifest.get('df26_allowed_for_training', pd.Series(False, index=manifest.index)).astype(str).str.lower().isin(['true','1'])
    manifest = manifest[allowed].copy()
    if selection:
        ids = set(pd.read_csv(selection).video_id)
        manifest = manifest[manifest.video_id.isin(ids)]
        if set(manifest.video_id) != ids:
            raise ValueError('Selection contains absent or ineligible videos')
    if manifest.empty:
        raise ValueError('No eligible videos selected')
    rows = []
    for row in manifest.itertuples():
        source = metadata_path_for_video(Path(row.storage_path), Path(metadata_dir), row.video_id)
        destination = metadata_path_for_video(Path(row.storage_path), output/'silver/face_metadata_json', row.video_id)
        stamp = output/'checkpoints'/f'{row.video_id}.json'
        mapping_path = output/'mappings'/f'{row.video_id}.parquet'
        flat_path = output/'silver/face_metadata'/f'{row.video_id}.parquet'
        signature = {'input_sha256': digest(source), 'policy': policy_fingerprint(),
                     'migration_code': digest(__file__), 'video_sha256': digest(row.storage_path)}
        previous = json.loads(stamp.read_text()) if stamp.exists() else {}
        current = (all(previous.get(k) == v for k,v in signature.items()) and destination.exists()
                   and previous.get('output_sha256') == digest(destination) and mapping_path.exists()
                   and flat_path.exists() and previous.get('mapping_sha256') == digest(mapping_path)
                   and previous.get('flat_sha256') == digest(flat_path))
        if current:
            rows.append(previous['stats'])
            continue
        records = json.loads(source.read_text())
        corrected, mappings = refine_records(records, row.storage_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix('.tmp.json')
        write_json(corrected, temporary)
        temporary.replace(destination)
        write_silver_face_metadata(corrected, flat_path)
        write_dataframe_atomic(pd.DataFrame(mappings, columns=['video_id','frame_id','old_region','old_track_id','new_track_id','new_region']), mapping_path)
        old_faces = [r for f in records for r in f['regions'] if r['region_type']=='rosto_completo']
        stats = {'video_id':row.video_id, 'frames':len(corrected), 'old_face_observations':len(old_faces),
                 'new_face_observations':sum(f['face_count'] for f in corrected),
                 'old_tracks':len({r['track_id'] for r in old_faces}),
                 'new_tracks':len({m['new_track_id'] for m in mappings}),
                 'frames_without_confirmed_face':sum(f['face_count']==0 for f in corrected)}
        stamp.parent.mkdir(parents=True, exist_ok=True)
        tmp_stamp = stamp.with_suffix('.tmp.json')
        write_json({**signature, 'output_sha256':digest(destination), 'mapping_sha256':digest(mapping_path),
                    'flat_sha256':digest(flat_path), 'stats':stats}, tmp_stamp)
        tmp_stamp.replace(stamp)
        rows.append(stats)
        logging.info('Regions migrated: %s/%s', len(rows), len(manifest))
    write_dataframe_atomic(manifest, output/'manifest.csv')
    write_dataframe_atomic(pd.DataFrame(rows), output/'region_comparison.csv')
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('data/bronze/manifests/bronze_manifest_df26.csv'))
    parser.add_argument('--metadata-dir', type=Path, default=Path('data/df26/silver/face_metadata_json'))
    parser.add_argument('--output', type=Path, default=Path('data/df26/regions_v2'))
    parser.add_argument('--selection', type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    print(migrate(args.manifest,args.metadata_dir,args.output,args.selection).to_string(index=False))


if __name__ == '__main__':
    main()
