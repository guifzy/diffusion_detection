import json

import pandas as pd
import pytest

from src.data_engineering import candidate_batch as cb


def test_restart_and_corrupt_checkpoint(tmp_path,monkeypatch):
    ids=['v1','v2']
    roster=tmp_path/'roster'
    roster.write_text('\n'.join(ids))
    video=tmp_path/'input'; video.write_bytes(b'video')
    rows=pd.DataFrame(dict(video_id=ids,df26_scenario='demo',df26_clip_id='s',
                           df26_generator_availability=['unknown','open_weight'],label=['Real','Fake'],
                           storage_path=str(video),df26_allowed_for_training=True))
    manifest=tmp_path/'manifest.csv'; rows.to_csv(manifest,index=False)
    monkeypatch.setattr(cb,'held_out',lambda source:False)
    calls=[]
    def fake_prepare(single,staging,spec,pilot):
        vid=pd.read_csv(single).video_id.item(); calls.append(vid)
        (staging/'gold').mkdir(parents=True)
        (staging/'temporal_preflight.json').write_text('{}')
        pd.DataFrame([dict(video_id=vid,track_id='global',region_type='fundo')]).to_parquet(
            staging/'gold/gold_training_dataset.parquet')
    monkeypatch.setattr(cb,'prepare',fake_prepare)
    args=(manifest,roster,tmp_path/'work',tmp_path/'out')
    with pytest.raises(SystemExit) as stop:
        cb.batch(*args,stop_after=1)
    assert stop.value.code==75 and not args[-1].exists()
    cb.batch(*args)
    assert calls==ids
    assert pd.read_csv(args[-1]/'coverage.csv').status.tolist()==['reused','computed']
    assert json.loads((args[-1]/'batch.json').read_text())['videos']==2
    progress=next(args[-2].glob('*/progress.csv'))
    shard=pd.read_csv(progress).shard.iloc[0]
    (cb.Path(shard)/'temporal_preflight.json').write_text('changed')
    with pytest.raises(ValueError,match='Incomplete batch'):
        cb.batch(*args)
    assert pd.read_csv(progress).status.iloc[0]=='failed'
    monkeypatch.setattr(cb,'held_out',lambda source:True)
    with pytest.raises(ValueError,match='eligible'):
        cb.selected(manifest,roster)
