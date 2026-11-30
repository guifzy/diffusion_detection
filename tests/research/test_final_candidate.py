import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from src.data_engineering import cohort_contract as cc
from src.data_engineering import final_candidate as final
from src.data_engineering import candidate_batch as cb


def manifest():
    rows=[]
    for source in ['dev','reserved']:
        for family,availability in [('real','unknown'),('a','open_weight'),('b','open_weight'),('c','commercial')]:
            rows.append(dict(video_id=source+family,df26_scenario='s',df26_clip_id=source,
                label='Real' if family=='real' else 'Fake',df26_generator_family=family,
                df26_generator_availability=availability,df26_allowed_for_training=family!='c',
                df26_allowed_for_evaluation=True))
    return pd.DataFrame(rows)


def test_partition_controls_every_fit_and_preserves_test_failures(monkeypatch):
    monkeypatch.setattr(cc,'held_out',lambda key:key.endswith('/reserved'))
    plan=cc.contract(manifest())
    assert set(plan.loc[plan.partition.eq('train'),'video_id'])=={'devreal','deva','devb'}
    assert plan.loc[plan.video_id.eq('devc'),'partition'].eq('excluded').all()
    ids=plan.loc[plan.partition.ne('excluded'),'video_id'].unique()
    table=pd.DataFrame({'signal':range(len(ids))},index=ids)
    ledger=pd.DataFrame(dict(video_id=ids,status='computed'))
    ledger.loc[ledger.video_id.eq('reserveda'),'status']='failed'
    def score(table,train,test,settings):
        assert train.source_key.eq('s/dev').all()
        assert not train.df26_generator_family.eq('c').any()
        assert set(train.index).isdisjoint(test)
        assert 'reserveda' not in test
        return pd.Series(.5,index=test)
    monkeypatch.setattr(final,'tabular_score',score)
    scores=final.predict_folds(plan,{'spatial':table,'combined':table},ledger,(.6,10,1))
    failed=scores[scores.video_id.eq('reserveda')].iloc[0]
    assert not failed.extracted and np.isnan(failed.combined)
    assert len(scores)==6 and set(scores.family)=={'a','b','c'}
    with pytest.raises(ValueError,match='ledger'):
        final.predict_folds(plan,{},ledger.iloc[1:],())


def test_contract_fails_closed_on_permissions():
    data=manifest()
    data.loc[data.df26_generator_availability.eq('commercial'),'df26_allowed_for_training']=True
    with pytest.raises(ValueError,match='governance'):
        cc.contract(data)
    data=manifest().astype({'df26_allowed_for_evaluation':object})
    data.loc[0,'df26_allowed_for_evaluation']='unknown'
    with pytest.raises(ValueError,match='flag'):
        cc.contract(data)


def test_no_release_marker_no_execution(tmp_path,monkeypatch):
    monkeypatch.setattr(final,'ROOT',tmp_path)
    with pytest.raises(ValueError,match='locked'):
        final.release_id()


def test_locked_bronze_detects_replacement(tmp_path,monkeypatch):
    import hashlib
    import json
    import yaml

    monkeypatch.setattr(final,'ROOT',tmp_path)
    payload=b'original'
    index=json.dumps([dict(relpath='demo.mp4',md5=hashlib.md5(payload).hexdigest())]).encode()
    oid=hashlib.md5(index).hexdigest()+'.dir'
    cache=tmp_path/'.dvc/cache/files/md5'/oid[:2]/oid[2:]
    cache.parent.mkdir(parents=True)
    cache.write_bytes(index)
    lock=tmp_path/'pipelines/df26/dvc.lock'
    lock.parent.mkdir(parents=True)
    lock.write_text(yaml.safe_dump({'stages':{'df26_download':{'outs':[{'md5':oid,'path':'data/external/df26'}]}}}))
    path=tmp_path/'data/external/df26/demo.mp4'
    path.parent.mkdir(parents=True)
    rows=pd.DataFrame([dict(video_id='v',df26_relative_path='demo.mp4',storage_path=str(path))])
    final.verify_bronze(rows)  # Missing file is accounted for by the extraction ledger.
    path.write_bytes(payload)
    final.verify_bronze(rows)
    path.write_bytes(b'other')
    with pytest.raises(ValueError,match='Changed Bronze'):
        final.verify_bronze(rows)
    cache.write_bytes(b'[]')
    with pytest.raises(ValueError,match='index checksum'):
        final.verify_bronze(rows)


def test_existing_release_results_block_both_actions(tmp_path,monkeypatch):
    import sys
    source=tmp_path/'manifest.csv';manifest().to_csv(source,index=False)
    monkeypatch.setattr(final,'MANIFEST',source)
    monkeypatch.setattr(final,'BASE',tmp_path)
    monkeypatch.setattr(final,'release_id',lambda:'revision')
    (tmp_path/'revision/results').mkdir(parents=True)
    for action in ['materialize','score']:
        monkeypatch.setattr(sys,'argv',['candidate',action])
        with pytest.raises(FileExistsError,match='already published'):
            final.main()


def test_neutral_materialization_accounts_for_missing_input_and_restarts(tmp_path,monkeypatch):
    rows=manifest().iloc[:2].copy()
    video=tmp_path/'source'; video.write_bytes(b'input')
    rows['storage_path']=[str(video),str(tmp_path/'missing')]
    rows=rows.set_index('video_id',drop=False)
    path=tmp_path/'manifest.csv';rows.to_csv(path,index=False)
    def materialize(one,manifest,shard,spec,*,training_export):
        assert not training_export
        (shard/'gold').mkdir(parents=True)
        (shard/'temporal_preflight.json').write_text('{}')
        frame=pd.DataFrame(dict(video_id=one.video_id,track_id='global',region_type='fundo',is_trainable=False))
        frame.to_parquet(shard/'gold/gold_video_region_dataset.parquet',index=False)
        frame.iloc[:0].to_parquet(shard/'gold/gold_training_dataset.parquet',index=False)
    monkeypatch.setattr(cb,'_materialize',materialize)
    args=rows,path,'roster',tmp_path/'checkpoints',tmp_path/'export'
    with pytest.raises(SystemExit):
        cb._batch_rows(*args,stop_after=1,neutral=True)
    assert not (args[-1]/'batch.json').exists()
    cb._batch_rows(*args,neutral=True)
    coverage=pd.read_csv(args[-1]/'coverage.csv')
    assert coverage.status.tolist()==['reused','failed']
    assert coverage.reason.iloc[1]=='Source video unavailable'
    assert pd.read_parquet(args[-1]/'gold_video_region_dataset.parquet').is_trainable.eq(False).all()
    (Path(coverage.shard.iloc[0])/'gold/gold_video_region_dataset.parquet').write_bytes(b'damage')
    with pytest.raises(ValueError,match='Damaged'):
        cb._batch_rows(*args,neutral=True)
    assert not (args[-1]/'batch.json').exists()
