import numpy as np
import pandas as pd
import pytest

from src.ml.regional import paired_relations, regional_view


def test_regional_view_preserves_types_and_missingness():
    gold=pd.DataFrame({'video_id':['A']*4,'region_type':['olhos','olhos','boca','fundo'],
                       'track_id':['1','2','1','global'],'signal':[2.,6.,50.,np.inf],
                       'target_label':['Fake']*4})
    view=regional_view(gold,['signal']).set_index('region_type')
    assert view.loc['olhos','signal']==4
    assert view.loc['olhos','n_tracks']==2
    assert view.loc['boca','signal']==50
    assert np.isnan(view.loc['fundo','signal'])
    assert 'corpo' not in view.index and 'target_label' not in view
    with pytest.raises(ValueError,match='duplicate'):
        regional_view(pd.concat([gold,gold.iloc[:1]]),['signal'])


def row(frame,region,track,value,source='mediapipe_face_landmarker'):
    return dict(video_id='A',frame_id=frame,timestamp_s=frame/5,region_type=region,
                track_id=track,region_source=source,lap_face_signed_variance=value,photo_face_l_mean=value)


def test_pairs_join_within_frame_and_person_then_summarize():
    frames=pd.DataFrame([
        row(0,'olhos','1',1),row(1,'olhos','1',20),row(2,'olhos','1',3),
        row(0,'boca','1',20),row(1,'boca','1',1),row(2,'boca','2',3),
        row(0,'rosto_completo','1',42),row(0,'rosto_completo','2',55),
        row(0,'fundo','global',10,'mediapipe_image_segmenter'),
        row(0,'corpo','1',10,'fallback_body_geometry'),
    ])
    result=paired_relations(frames,[0,1,2],min_pairs=1)
    pd.testing.assert_frame_equal(result,paired_relations(frames.iloc[::-1],[0,1,2],min_pairs=1))
    eye=result[result.relation.str.startswith('olhos')].iloc[0]
    assert eye.value==19 and eye.n_pairs==2 and eye.coverage==pytest.approx(2/3)
    background=result[result.relation.str.contains('__fundo__')]
    assert sorted(background.value)==[32,45]
    body=result[result.relation.str.contains('__corpo__')]
    assert body.value.isna().all() and body.n_pairs.eq(0).all()
    insufficient=paired_relations(frames,[0,1,2],min_pairs=3)
    assert insufficient.value.isna().all()


def test_incompatible_time_and_invalid_region_keys_are_rejected():
    left=row(0,'olhos','1',1)
    right=row(0,'boca','1',3)
    with pytest.raises(ValueError,match='timestamp'):
        paired_relations(pd.DataFrame([left,{**right,'timestamp_s':.2}]),[0],1)
    with pytest.raises(ValueError,match='Unknown'):
        paired_relations(pd.DataFrame([left,{**right,'region_type':'nose'}]),[0],1)
    with pytest.raises(ValueError,match='global'):
        paired_relations(pd.DataFrame([left,{**right,'track_id':'global'}]),[0],1)
