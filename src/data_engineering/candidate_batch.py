"""Checkpointed development batch; keeps the reserved benchmark closed."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import duckdb
import pandas as pd

from src.data_engineering.method import prepare, _materialize, TemporalInputError
from src.research.protocol import ROOT, load_protocol, protocol_hash, sha256
from src.research.review import held_out
from src.shared.core.io_utils import write_dataframe_atomic


def selected(manifest, roster):
    ids=roster.read_text().splitlines()
    if not ids or len(ids)!=len(set(ids)):
        raise ValueError('Empty or duplicate roster')
    rows=pd.read_csv(manifest).set_index('video_id',drop=False).loc[ids]
    sources=rows.df26_scenario.astype(str)+'/'+rows.df26_clip_id.astype(str)
    allowed=rows.df26_allowed_for_training.astype(str).str.lower().isin(['true','1'])
    if (not rows.index.is_unique or not allowed.all() or sources.map(held_out).any()
            or not (rows.label.eq('Real') | (rows.label.eq('Fake') & rows.df26_generator_availability.eq('open_weight'))).all()
            or rows.df26_generator_availability.eq('commercial').any()):
        raise ValueError('Only eligible, unique development videos are permitted')
    return rows


def artifact_hashes(directory):
    paths=[directory/'gold/gold_training_dataset.parquet',directory/'temporal_preflight.json',
           *sorted((directory/'silver').rglob('*'))]
    return {str(p.relative_to(directory)):sha256(p) for p in paths if not p.is_dir()}


def batch(manifest,roster,work,destination,stop_after=None):
    rows=selected(manifest,roster)
    return _batch_rows(rows,manifest,sha256(roster),work,destination,stop_after,neutral=False)


def _batch_rows(rows,manifest,roster_hash,work,destination,stop_after=None,*,neutral):
    if neutral:
        (destination/'batch.json').unlink(missing_ok=True)
    spec=load_protocol()
    deps=[ROOT/p for p in [spec['representation']['inventory'],*spec['models'].values(),'requirements-method.lock']]
    deps.extend(sorted((ROOT/'src').rglob('*.py')))
    signature=dict(protocol=protocol_hash(spec),manifest=sha256(manifest),roster=roster_hash,neutral=neutral,
                   dependencies={str(p.relative_to(ROOT)):sha256(p) for p in deps})
    key=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    run=work/key
    run.mkdir(parents=True,exist_ok=True)
    (run/'inputs.json').write_text(json.dumps(signature,indent=2))
    paths=[]; ledger=[]
    gold_name='gold_video_region_dataset.parquet' if neutral else 'gold_training_dataset.parquet'
    for vid,row in rows.iterrows():
        try:
            if not Path(row.storage_path).is_file():
                raise TemporalInputError('Source video unavailable')
            digest=sha256(Path(row.storage_path))
            shard=run/hashlib.sha256((vid+':'+digest).encode()).hexdigest()
            if shard.exists():
                hashes=json.loads((shard/'complete.json').read_text())
                actual=artifact_hashes(shard)
                if neutral:
                    actual['gold/'+gold_name]=sha256(shard/'gold'/gold_name)
                if actual!=hashes:
                    raise ValueError('Damaged checkpoint; quarantine it before retry')
                status='reused'
            else:
                # Interrupted attempts never become published checkpoints.
                with tempfile.TemporaryDirectory(dir=run) as tmp:
                    staging=Path(tmp)/'shard'
                    single=Path(tmp)/'manifest.csv'
                    write_dataframe_atomic(rows.loc[[vid]],single)
                    if neutral:
                        _materialize(rows.loc[[vid]],single,staging,spec,training_export=False)
                    else:
                        prepare(single,staging,spec,pilot=True)
                    gold=staging/'gold'/gold_name
                    if set(pd.read_parquet(gold,columns=['video_id']).video_id)!={vid}:
                        raise ValueError('Gold lost the planned identity')
                    hashes=artifact_hashes(staging)
                    if neutral:
                        hashes['gold/'+gold_name]=sha256(gold)
                    (staging/'complete.json').write_text(json.dumps(hashes))
                    staging.rename(shard)
                status='computed'
            paths.append(str(shard/'gold'/gold_name))
            ledger.append(dict(video_id=vid,status=status,video_sha256=digest,shard=str(shard)))
        except Exception as exc:
            ledger.append(dict(video_id=vid,status='failed',reason=str(exc)))
            if neutral and not isinstance(exc,TemporalInputError):
                write_dataframe_atomic(pd.DataFrame(ledger),run/'progress.csv')
                raise
        write_dataframe_atomic(pd.DataFrame(ledger),run/'progress.csv')
        print(f'{len(ledger)}/{len(rows)} {vid}: {ledger[-1]["status"]}',flush=True)
        if stop_after==len(ledger):
            raise SystemExit(75)
    if not paths or (not neutral and len(paths)!=len(rows)):
        raise ValueError(f'Incomplete batch; inspect {run}/progress.csv')
    destination.mkdir(parents=True,exist_ok=True)
    gold=destination/gold_name
    with duckdb.connect() as con:
        con.read_parquet(paths).order('video_id, region_type, track_id').write_parquet(str(gold.with_suffix('.tmp')))
    os.replace(gold.with_suffix('.tmp'),gold)
    write_dataframe_atomic(pd.DataFrame(ledger),destination/'coverage.csv')
    (destination/'batch.json').write_text(json.dumps(dict(scope='extraction_only' if neutral else 'development_only',key=key,
        videos=len(rows),gold_sha256=sha256(gold),coverage_sha256=sha256(destination/'coverage.csv')),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stop-after',type=int)
    args=parser.parse_args()
    batch(ROOT/'data/bronze/manifests/bronze_manifest_df26.csv',ROOT/'methodology/batch_development_v1.txt',
          ROOT/'data/df26/candidate_batch_v1/checkpoints',ROOT/'data/df26/candidate_batch_v1/export',args.stop_after)
