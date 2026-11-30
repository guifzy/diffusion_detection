"""Read a bounded pair from the locked DVC object store and replay both scores."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from src.data_engineering.method import prepare
from src.ml.regional import regional_view
from src.research.protocol import ROOT, load_protocol, sha256
from src.research.regional_comparison import tabular_score
from src.research.regional_development import OUTPUT, pilot_pairs
from src.research.regional_followup import DEST, split_training
from src.research.review import held_out
from src.research.temporal_development import arm_tables
from src.shared.core.io_utils import write_dataframe_atomic, write_json


def fetch(oid, destination, source):
    if not re.fullmatch(r'[a-f0-9]{32}(\.dir)?',oid):
        raise ValueError('Invalid locked DVC object id')
    suffix=f'files/md5/{oid[:2]}/{oid[2:]}'
    if source=='local':
        shutil.copyfile(ROOT/'.dvc/cache'/suffix,destination)
    elif source=='remote':
        from dvc.config import Config
        from s3fs import S3FileSystem
        remote=Config(str(ROOT/'.dvc'))['remote']['minio']
        fs=S3FileSystem(key=remote.get('access_key_id'),secret=remote.get('secret_access_key'),
                        client_kwargs={'endpoint_url':remote['endpointurl']})
        fs.get_file(remote['url'].removeprefix('s3://').rstrip('/')+'/'+suffix,str(destination))
    else:
        raise ValueError('Unknown restoration source')
    with destination.open('rb') as file:
        if hashlib.file_digest(file,'md5').hexdigest()!=oid.split('.')[0]:
            raise ValueError('Restored object checksum mismatch')


def run(source,work):
    spec=load_protocol()
    lock=ROOT/'pipelines/df26/dvc.lock'
    entries=yaml.safe_load(lock.read_text())['stages']['df26_download']['outs']
    directory_oid=next(e['md5'] for e in entries if e['path']=='data/external/df26')
    index=work/'index.json'
    fetch(directory_oid,index,source)
    objects={entry['relpath']:entry['md5'] for entry in json.loads(index.read_text())}
    pair=pd.read_csv(DEST/'pair_1.csv')
    ids=json.loads((DEST/'selection.json').read_text())['ids'][0]
    if (pair.video_id.tolist()!=ids or pair.source_key.map(held_out).any()
            or not pair.df26_allowed_for_training.astype(str).str.lower().isin(['true','1']).all()):
        raise ValueError('Unexpected restoration cohort')
    evidence=json.loads((DEST/'pair_1/temporal_preflight.json').read_text())
    hashes={}
    for i,row in pair.iterrows():
        restored=work/f'video_{i}.mp4'
        fetch(objects[row.df26_relative_path],restored,source)
        hashes[row.video_id]=sha256(restored)
        if hashes[row.video_id]!=evidence[row.video_id]['video_sha256']:
            raise ValueError('Restored video differs from pilot')
        pair.loc[i,'storage_path']=str(restored)
    manifest=work/'pair.csv'
    write_dataframe_atomic(pair,manifest)
    batch=work/'reconstructed'
    prepare(manifest,batch,spec,pilot=True)
    catalog=pd.read_csv(ROOT/spec['representation']['inventory'])
    names=catalog.gold_column.tolist()
    def view(directory):
        return regional_view(pd.read_parquet(directory/'gold/gold_training_dataset.parquet'),names)
    fresh=view(batch)
    baseline=view(DEST/'pair_1')
    keys=['video_id','region_type']
    left,right=[v.set_index(keys).sort_index() for v in (fresh,baseline)]
    same_keys=left.index.equals(right.index)
    equal_features=same_keys and np.allclose(left,right,rtol=1e-7,atol=1e-9,equal_nan=True)
    history,_,_=pilot_pairs(spec,3)
    train=split_training(pd.concat(history).set_index('video_id'),pair.set_index('video_id'))
    regional=pd.concat([view(OUTPUT/f'pair_{i}') for i in range(1,len(history)+1)]+[fresh])
    test_ids=pd.Index(pair.video_id)
    tables=arm_tables(regional,catalog,train.index.append(test_ids))
    pre=spec['preprocessing']
    reference=pd.read_csv(ROOT/'data/df26/temporal_development_v1/outcomes.csv').set_index('video_id').loc[test_ids]
    scores={arm:tabular_score(table,train,test_ids,(pre['min_coverage'],pre['clip'],spec['estimator']['penalty']))
            for arm,table in tables.items()}
    actual=pd.DataFrame(scores)
    score_match=np.allclose(actual,reference[actual.columns],rtol=1e-7,atol=1e-9,equal_nan=False)
    return dict(source=source,lock_sha256=sha256(lock),directory_md5=directory_oid,
                videos=hashes,regional_rows=len(left),region_keys_match=same_keys,
                regional_values_match=bool(equal_features),scores_match=bool(score_match),
                scores=actual.to_dict(),reference_scores=reference[actual.columns].to_dict(),
                rtol=1e-7,atol=1e-9,passed=bool(equal_features and score_match),
                scope='Two restored videos, local candidate models and historical training Golds')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,choices=['local','remote'])
    source=parser.parse_args().source
    with TemporaryDirectory(prefix='df26-restore-') as tmp:
        result=run(source,Path(tmp))
    write_json(result,ROOT/f'data/reports/method_freeze/candidate_restore_{source}.json')
    print(json.dumps(result,indent=2))
    if not result['passed']:
        raise SystemExit(1)
