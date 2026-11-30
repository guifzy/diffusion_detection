"""Separate metadata planning, one-video extraction, and fold-specific fitting."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
import yaml

from src.data_engineering.candidate_batch import _batch_rows, selected
from src.data_engineering.cohort_contract import contract
from src.ml.regional import regional_view
from src.research.protocol import ROOT, load_protocol, sha256
from src.research.regional_comparison import tabular_score
from src.research.temporal_development import arm_tables
from src.research.temporal_endpoint import FAMILIES, evaluate
from src.shared.core.io_utils import write_dataframe_atomic, write_json

MANIFEST=ROOT/'data/bronze/manifests/bronze_manifest_df26.csv'
BASE=ROOT/'data/df26/release_candidate'
RELEASE='methodology/final_release.json'


def release_id():
    marker=ROOT/RELEASE
    if not marker.is_file():
        raise ValueError('Full execution locked: no reviewed release marker')
    subprocess.run(['git','ls-files','--error-unmatch',RELEASE],cwd=ROOT,check=True,capture_output=True)
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT):
        raise ValueError('Release requires a clean reviewed worktree')
    spec=load_protocol()
    paths=[MANIFEST,ROOT/'methodology/protocol.json',ROOT/spec['representation']['inventory'],
           ROOT/'requirements-method.lock',ROOT/'pipelines/df26/dvc.lock',
           ROOT/'docs/protocolo_temporal_e_revisao_parcial.md',*(ROOT/p for p in spec['models'].values())]
    marker=json.loads(marker.read_text())
    if marker.get('status')!='approved' or marker.get('sha256')!={str(p.relative_to(ROOT)):sha256(p) for p in paths}:
        raise ValueError('Release inputs not approved')
    # Later code edits must not silently inherit approval from an older marker.
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    if head!=subprocess.check_output(['git','log','-1','--format=%H','--',RELEASE],cwd=ROOT,text=True).strip():
        raise ValueError('Current revision is not the reviewed release')
    return head


def verify_bronze(rows):
    """Verify present inputs against the DVC lock; missing inputs remain ledger failures."""
    outs=yaml.safe_load((ROOT/'pipelines/df26/dvc.lock').read_text())['stages']['df26_download']['outs']
    oid=next(item['md5'] for item in outs if item['path']=='data/external/df26')
    directory=(ROOT/'.dvc/cache/files/md5'/oid[:2]/oid[2:]).read_bytes()
    if hashlib.md5(directory).hexdigest()+'.dir'!=oid:
        raise ValueError('Locked Bronze index checksum mismatch')
    objects={e['relpath']:e['md5'] for e in json.loads(directory)}
    base=(ROOT/'data/external/df26').resolve()
    for row in rows.itertuples():
        path=(ROOT/row.storage_path).resolve()
        if path.relative_to(base).as_posix()!=row.df26_relative_path or row.df26_relative_path not in objects:
            raise ValueError(f'Input not in locked Bronze: {row.video_id}')
        if path.is_file():
            with path.open('rb') as stream:
                if hashlib.file_digest(stream,'md5').hexdigest()!=objects[row.df26_relative_path]:
                    raise ValueError(f'Changed Bronze video: {row.video_id}')


def predict_folds(plan,tables,coverage,settings):
    status=coverage.set_index('video_id').status
    eligible=set(plan.loc[plan.partition.ne('excluded'),'video_id'])
    if not status.index.is_unique or set(status.index)!=eligible or not status.isin(['computed','reused','failed']).all():
        raise ValueError('Extraction ledger differs from eligible population')
    outputs=[]
    for family,fold in plan.groupby('family'):
        train=fold[fold.partition.eq('train')].set_index('video_id')
        test=fold[fold.partition.eq('inference')].set_index('video_id')
        if set(train.source_key)&set(test.source_key) or train.df26_generator_family.eq(family).any():
            raise ValueError('Leaking family or source')
        train=train.loc[~status.loc[train.index].eq('failed')]
        outcome=test[['source_key','label','family']].copy()
        outcome['extracted']=~status.loc[test.index].eq('failed')
        for arm,table in tables.items():
            outcome[arm]=tabular_score(table,train,test.index[outcome.extracted],settings)
        outputs.append(outcome.reset_index())
    return pd.concat(outputs,ignore_index=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','smoke','materialize','score'])
    action=parser.parse_args().action
    manifest=pd.read_csv(MANIFEST)
    plan=contract(manifest)
    planned=BASE/'plan'
    if action=='plan':
        write_dataframe_atomic(plan,planned/'folds.parquet')
        counts=plan.groupby(['family','partition','label']).size().rename('videos').reset_index()
        write_dataframe_atomic(counts,planned/'counts.csv')
        print(counts.to_string(index=False))
        return
    if action=='smoke':
        roster=ROOT/'methodology/batch_development_v1.txt'
        rows=selected(MANIFEST,roster)
        verify_bronze(rows)
        _batch_rows(rows,MANIFEST,sha256(roster),BASE/'smoke/checkpoints',BASE/'smoke/export',neutral=True)
        return
    directory=BASE/release_id()
    published=directory/'results'
    if published.exists():
        raise FileExistsError('Final results already published for this release')
    export=directory/'export'
    ids=plan.loc[plan.partition.ne('excluded'),'video_id'].unique()
    if action=='materialize':
        rows=manifest.set_index('video_id',drop=False).loc[ids]
        verify_bronze(rows)
        _batch_rows(rows,MANIFEST,sha256(MANIFEST),
                    directory/'checkpoints',export,neutral=True)
        return
    gold=export/'gold_video_region_dataset.parquet'
    stamp=json.loads((export/'batch.json').read_text())
    if stamp['gold_sha256']!=sha256(gold) or stamp['coverage_sha256']!=sha256(export/'coverage.csv'):
        raise ValueError('Changed Gold or extraction ledger')
    spec=load_protocol()
    catalog=pd.read_csv(ROOT/spec['representation']['inventory'])
    regional=regional_view(pd.read_parquet(gold),catalog.gold_column.tolist())
    ledger=pd.read_csv(export/'coverage.csv')
    if set(regional.video_id)!=set(ledger.loc[ledger.status.isin(['computed','reused']),'video_id']):
        raise ValueError('Gold/ledger population mismatch')
    tables=arm_tables(regional,catalog,ids)
    pre=spec['preprocessing']
    scores=predict_folds(plan,tables,ledger,(pre['min_coverage'],pre['clip'],spec['estimator']['penalty']))
    primary=plan[plan.family.isin(FAMILIES)&plan.partition.eq('inference')]
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        stage=Path(tmp)/'results'
        write_dataframe_atomic(scores,stage/'predictions.csv')
        write_json(evaluate(primary,scores[scores.family.isin(FAMILIES)]),stage/'open_endpoint.json')
        stage.rename(published)


if __name__=='__main__':
    main()
