import numpy as np
import pandas as pd
import pytest

from src.ml.regional import REGION_TYPES
from src.ml.regional_fusion import RELATION_NAMES, RegionalFusion, Ridge, design, fit_fusion, fit_fusion_variants


def examples():
    ids=pd.Index(['a0','a1','b0','b1','c0','c1'],name='video_id')
    metadata=pd.DataFrame(dict(source_key=['a','a','b','b','c','c'],label=['Real','Fake']*3,
                              df26_allowed_for_training=True,df26_generator_availability='open_weight'),
                          index=ids)
    blocks={kind:pd.DataFrame({'test_signal':[0.,3.,1.,5.,2.,7.]},index=ids) for kind in REGION_TYPES}
    relations=pd.DataFrame(np.nan,index=ids,columns=RELATION_NAMES)
    relations[RELATION_NAMES[0]]=[0.,4.,1.,7.,2.,10.]
    return blocks,relations,metadata,{'a':0,'b':1,'c':2}


def test_oof_does_not_fit_on_other_video_of_held_origin():
    blocks,relations,meta,folds=examples()
    _,original=fit_fusion(blocks,relations,meta,folds)
    for block in blocks.values():
        block.loc['a1','test_signal']=10000.
    _,modified=fit_fusion(blocks,relations,meta,folds)
    pd.testing.assert_series_equal(original.loc['a0'],modified.loc['a0'])
    assert not np.allclose(original.loc['b0'],modified.loc['b0'])


def test_abstention_and_saved_replay(tmp_path):
    blocks,relations,meta,folds=examples()
    model,oof=fit_fusion(blocks,relations,meta,folds)
    assert oof.notna().all().all()
    for block in blocks.values():
        block.loc['a0']=np.nan
    relations.loc['a0']=np.nan
    expected=model.predict(blocks,relations)
    assert np.isnan(expected.loc['a0']) and expected.iloc[1:].notna().all()
    model.save(tmp_path)
    pd.testing.assert_series_equal(expected,RegionalFusion.load(tmp_path).predict(blocks,relations))


def test_commercial_and_unassigned_origins_cannot_fit():
    blocks,relations,meta,folds=examples()
    with pytest.raises(ValueError,match='assignment'):
        fit_fusion(blocks,relations,meta,{'a':0,'b':1})
    meta.loc['a1','df26_generator_availability']='commercial'
    with pytest.raises(ValueError,match='Evaluation-only'):
        fit_fusion(blocks,relations,meta,folds)


def test_design_keeps_missing_regions_and_excludes_metadata():
    ids=pd.Index(['a','b'],name='video_id')
    regional=pd.DataFrame(dict(video_id=['a'],region_type=['olhos'],feature=[1.],target_label=['Fake']))
    pairs=pd.DataFrame(dict(video_id=['a','a'],relation=[RELATION_NAMES[0]]*2,value=[2.,4.]))
    blocks,related=design(regional,pairs,ids,['feature'])
    assert blocks['olhos'].columns.tolist()==['feature']
    assert blocks['olhos'].loc['b'].isna().all()
    assert blocks['boca'].isna().all().all()
    assert related.loc['a',RELATION_NAMES[0]]==3.


@pytest.mark.parametrize('features',[2,20])
def test_ridge_matches_weighted_normal_equations_with_free_intercept(features):
    rng=np.random.default_rng(26)
    table=pd.DataFrame(rng.normal(size=(7,features)))
    labels=pd.Series([False,False,False,False,True,True,True])
    model=Ridge.fit(table,labels,.6,10.,1.)
    z=np.column_stack([np.ones(len(table)),model.prep.transform(table).to_numpy()])
    weights=np.where(labels,.5/3,.5/4)
    reference=np.linalg.solve(z.T@(weights[:,None]*z)+np.diag([0.]+[1.]*features),z.T@(weights*labels))
    np.testing.assert_allclose(model.coefficients,reference,atol=1e-12)


def test_fusion_variants_share_experts_but_can_exclude_relation_flags(tmp_path):
    blocks,relations,meta,folds=examples()
    name=RELATION_NAMES[0]
    relations.loc['a0',name]=np.nan
    (with_flags,values_only),_=fit_fusion_variants(blocks,relations,meta,folds,[(True,True),(True,False)])
    assert with_flags.experts is values_only.experts
    assert f'available__{name}' in with_flags.ridge.prep.columns_
    assert f'available__{name}' not in values_only.ridge.prep.columns_
    assert name in values_only.ridge.prep.columns_
    values_only.save(tmp_path)
    model=RegionalFusion.load(tmp_path)
    assert not model.relation_availability
    pd.testing.assert_series_equal(model.predict(blocks,relations),values_only.predict(blocks,relations))
