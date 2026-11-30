"""Optional integration check, limited to already observed development artifacts."""

import os

import numpy as np
import pandas as pd
import pytest

from src.data_engineering.final_candidate import BASE, predict_folds
from src.ml.regional import regional_view
from src.research.protocol import ROOT, load_protocol
from src.research.temporal_development import arm_tables


@pytest.mark.skipif(os.environ.get('DF26_DEVELOPMENT_REPLAY')!='1',reason='requires local development pilots')
def test_neutral_gold_and_fold_scores_reproduce_development():
    spec=load_protocol()
    data=ROOT/'data/df26'
    neutral=pd.read_parquet(BASE/'smoke/export/gold_video_region_dataset.parquet')
    catalog=pd.read_csv(ROOT/spec['representation']['inventory'])
    cols=catalog.gold_column.tolist()
    keys=['video_id','region_type','track_id']
    assert not neutral.is_trainable.any()
    regions=[]
    for base,n in [('regional_development_v1',9),('regional_followup_v1',3)]:
        for i in range(1,n+1):
            gold=pd.read_parquet(data/base/f'pair_{i}/gold/gold_training_dataset.parquet')
            if base=='regional_followup_v1' and i==1:
                left,right=[g.set_index(keys).sort_index()[cols] for g in (neutral,gold)]
                pd.testing.assert_frame_equal(left,right,rtol=1e-7,atol=1e-9)
                gold=neutral
            regions.append(regional_view(gold,cols))
    pilot=data/'temporal_development_v1'
    training=pd.read_csv(pilot/'training.csv').assign(partition='train')
    testing=pd.read_csv(pilot/'roster.csv').assign(partition='inference')
    plan=pd.concat([training,testing],ignore_index=True)
    ids=plan.video_id.unique()
    tables=arm_tables(pd.concat(regions),catalog,ids)
    ledger=pd.DataFrame({'video_id':ids,'status':'computed'})
    pre=spec['preprocessing']
    scores=predict_folds(plan,tables,ledger,(pre['min_coverage'],pre['clip'],spec['estimator']['penalty']))
    expected=pd.read_csv(pilot/'outcomes.csv')
    scores=scores.merge(expected,on=['family','video_id'],validate='one_to_one',suffixes=('','_ref'))
    assert len(scores)==len(expected)==6
    for arm in tables:
        np.testing.assert_allclose(scores[arm],scores[arm+'_ref'],rtol=1e-7,atol=1e-9)
