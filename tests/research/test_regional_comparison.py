import numpy as np
import pandas as pd
import pytest

from src.research import regional_comparison as comparison
from src.research.protocol import load_protocol


def test_pairs_keep_abstentions_and_compare_on_common_origins():
    data=pd.DataFrame({'source_key':['a','a','b','b','c','c'],
                       'label':['Real','Fake']*3})
    for arm in comparison.ARMS:
        data[arm]=[0.,1.,0.,1.,.5,.5+1e-14]
    data[comparison.ARMS[2]]=[0.,1.,0.,np.nan,1.,0.]
    data[comparison.ARMS[3]]=[1.,0.,0.,1.,0.,1.]
    metrics,pairs,primary=comparison.summarize(data,1000,26)
    metrics=metrics.set_index('arm')
    assert metrics.loc[comparison.ARMS[2],'videos_scored']==5
    assert metrics.loc[comparison.ARMS[2],'origins_scored']==2
    assert metrics.common_origins.eq(2).all()
    assert pairs.loc[2,comparison.ARMS[0]]==.5
    assert primary['paired_origins']==2 and primary['mean_delta_D_minus_C']==0.


def test_outer_training_never_sees_the_held_origin(monkeypatch):
    ids=pd.Index(list('abcdef'))
    data=pd.DataFrame(dict(source_key=['a','a','b','b','c','c'],label=['Real','Fake']*3,
                           df26_generator_family=['r','f']*3,df26_allowed_for_training=True,
                           df26_generator_availability=['unknown','open_weight']*3),index=ids)
    blocks={'olhos':pd.DataFrame({'raw':[0.,1.]*3},index=ids)}
    relations=pd.DataFrame({'rel':[1.,2.]*3},index=ids)
    monkeypatch.setattr(comparison,'held_out',lambda _:False)
    class Model:
        def predict(self,blocks,related):
            assert not set(related.index)&self.training_ids
            return pd.Series(.5,index=related.index)
    def fit(blocks,related,train,inner,variants,**kwargs):
        assert set(train.source_key)==set(inner)
        assert set(inner.values())=={0,1}
        model=Model()
        model.training_ids=set(train.index)
        return [model for _ in variants],None
    monkeypatch.setattr(comparison,'fit_fusion_variants',fit)
    predictions,assignments=comparison.predict(blocks,relations,data,load_protocol())
    assert len(predictions)==6
    assert assignments.loc[assignments.partition.eq('test'),'inner_fold'].isna().all()
    blocks['olhos'].loc['a','raw']=np.nan
    matched,_=comparison.predict(blocks,relations,data,load_protocol(),matched=True)
    _,pairs,_=comparison.summarize(matched,1000,26)
    assert pairs[comparison.ARMS[4]].eq(.5).all()
    data.loc['a','df26_generator_availability']='commercial'
    with pytest.raises(ValueError,match='eligible development'):
        comparison.predict(blocks,relations,data,load_protocol())


def test_matching_availability_preserves_measured_values_and_ignores_labels():
    ids=pd.Index(list('abcd'))
    meta=pd.DataFrame({'source_key':['a','a','b','b']},index=ids)
    x=pd.DataFrame({'x':[3.,np.nan,5.,6.],'y':[1.,2.,np.nan,4.]},index=ids)
    blocks,related=comparison.match_availability({'olhos':x},x,meta)
    expected=pd.DataFrame({'x':[np.nan,np.nan,5.,6.],'y':[1.,2.,np.nan,np.nan]},index=ids)
    pd.testing.assert_frame_equal(blocks['olhos'],expected)
    pd.testing.assert_frame_equal(related,expected)
    assert x.loc['a','x']==3.
