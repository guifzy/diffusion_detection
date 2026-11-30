"""Audit prospective outputs and verify their recorded hashes without re-extraction."""

import json
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.research.protocol import ROOT, sha256
from src.research.regional_development import OUTPUT
from src.research.regional_followup import DEST, PLAN
from src.shared.core.io_utils import write_dataframe_atomic


def restore_check(directory):
    def inventory(root):
        return {p.relative_to(root):sha256(p) for p in root.rglob('*') if p.is_file()}

    expected=inventory(directory)
    with TemporaryDirectory() as tmp:
        archive=Path(tmp)/'pilot.tar'
        with tarfile.open(archive,'w') as stream:
            stream.add(directory,arcname='pilot')
        with tarfile.open(archive) as stream:
            stream.extractall(tmp,filter='data')
        if inventory(Path(tmp)/'pilot')!=expected:
            raise ValueError('Local restore differs from pilot output')
    return len(expected)


def main():
    report=json.loads((DEST/'summary.json').read_text())
    if report['plan_sha256']!=sha256(PLAN):
        raise ValueError('Prospective plan changed')
    historical=json.loads((OUTPUT/'p6_rounds3/original/summary.json').read_text())
    if any(report['input_hashes'].get(k)!=v for k,v in historical['input_hashes'].items()):
        raise ValueError('Historical training artifacts changed since the previous pilot')
    for key in ['protocol_sha256','inventory_sha256','regional_code_sha256']:
        if historical[key]!=report[key]:
            raise ValueError(f'Historical reference changed: {key}')
    for key,path in [('comparison_code_sha256','src/research/regional_comparison.py'),
                     ('fusion_code_sha256','src/ml/regional_fusion.py'),
                     ('preprocessing_code_sha256','src/ml/preprocessing.py')]:
        if historical[key]!=sha256(ROOT/path):
            raise ValueError(f'Historical modeling code changed: {path}')
    for name,digest in report['input_hashes'].items():
        if sha256(ROOT/name)!=digest:
            raise ValueError(f'Artifact hash mismatch: {name}')
    selection=json.loads((DEST/'selection.json').read_text())
    audits=[]; sources=[]
    for i,ids in enumerate(selection['ids'],1):
        pair=DEST/f'pair_{i}'
        audit=pd.read_parquet(pair/'gold/signal_audit.parquet')
        if set(audit.video_id)!=set(ids):
            raise ValueError('Audit population differs from selection')
        audits.append(audit)
        for vid in ids:
            frame=pd.read_parquet(pair/'silver/frame_features'/f'{vid}.parquet',
                                  columns=['video_id','region_type','region_source','frame_id'])
            counts=frame.groupby(['video_id','region_type','region_source'],dropna=False).frame_id.agg(
                frames='nunique',track_frame_rows='size').reset_index()
            sources.append(counts)
    audit=pd.concat(audits)
    label=pd.read_csv(DEST/'predictions.csv').set_index('video_id').label
    # Count descriptor observations, not unique frames; separate near-zero IQR.
    counts=audit.groupby(['video_id','region_type','degenerate_iqr'],dropna=False)[
        ['n_valid','n_missing','n_outlier_local_iqr','n_extreme_local_iqr']].sum().reset_index()
    counts['label']=counts.video_id.map(label)
    source=pd.concat(sources,ignore_index=True)
    source['label']=source.video_id.map(label)
    write_dataframe_atomic(counts,DEST/'new_region_quality.csv')
    write_dataframe_atomic(source,DEST/'new_region_sources.csv')
    print(f"Verified {len(report['input_hashes'])} artifact hashes; audited {len(label)} videos.")
    print(f"Restored and verified {restore_check(DEST)} pilot files in a temporary directory (local only).")


if __name__=='__main__':
    main()
