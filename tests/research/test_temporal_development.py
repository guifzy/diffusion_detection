import pandas as pd

from src.ml.regional import REGION_TYPES
from src.research.temporal_development import arm_tables


def test_regions_preserve_identity_and_only_combined_gets_derivatives():
    catalog=pd.DataFrame({'gold_column':['s','d1','d2'],'derivative_order':[0,1,2]})
    regional=pd.DataFrame({'video_id':['v','v'],'region_type':['olhos','boca'],
                           's':[2,4],'d1':[5,6],'d2':[7,8],'n_tracks':[1,2]})
    arms=arm_tables(regional,catalog,['missing','v'])
    spatial,combined=arms['spatial'],arms['combined']
    assert len(spatial.columns)==len(REGION_TYPES) and len(combined.columns)==3*len(REGION_TYPES)
    pd.testing.assert_frame_equal(spatial,combined[spatial.columns])
    assert spatial.loc['v','olhos__s']==2 and spatial.loc['v','boca__s']==4
    assert combined.loc['missing'].isna().all() and combined['corpo__s'].isna().all()
    assert not any('track' in c or 'video_id' in c for c in combined)
