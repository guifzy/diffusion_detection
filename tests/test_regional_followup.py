import pandas as pd
import pytest

from src.research.regional_followup import split_training
from src.research.benchmark_preflight import inspect
from src.research.regional_followup_audit import restore_check


def pair(origin,family):
    return pd.DataFrame({'source_key':[origin]*2,'df26_generator_family':['real',family],
                         'label':['Real','Fake']},index=[origin+'r',origin+'f'])


def test_family_exclusion_preserves_full_pairs():
    old=pd.concat([pair('a','g'),pair('b','h')])
    assert split_training(old,pair('c','g')).index.tolist()==['br','bf']
    with pytest.raises(ValueError,match='overlap'):
        split_training(old,pair('b','g'))
    with pytest.raises(ValueError,match='known'):
        split_training(old,pair('c',None))


def test_benchmark_rejects_commercial_train_flag():
    data=pair('a','g').assign(video_id=['r','f'],df26_scenario='s',df26_clip_id='a',
                              df26_generator_availability=['unknown','commercial'],
                              df26_allowed_for_training=True,df26_allowed_for_evaluation=True)
    with pytest.raises(ValueError,match='Commercial'):
        inspect(data)


def test_local_restore_checks_nested_artifacts(tmp_path):
    (tmp_path/'gold').mkdir()
    (tmp_path/'gold'/'demo').write_bytes(b'parquet-example')
    assert restore_check(tmp_path)==1
