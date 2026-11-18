import json

import numpy as np
import pandas as pd
import pytest

from src.data_engineering.preprocessing.region_policy import (
    RegionTracker, validated_candidates, validation_reason, policy_fingerprint,
)
from src.data_engineering.preprocessing.metadata import metadata_is_current
from src.data_engineering.datasets.gold import region_feature_fingerprint, _frame_features_are_current
from src.shared.core.version import PIPELINE_VERSION


def face(box=(10,10,110,130)):
    x,y,r,b = box
    points = [{'point_id':i, 'px':(x+r)/2, 'py':(y+b)/2} for i in range(468)]
    for i, px, py in [(33,.25,.3), (263,.75,.3), (13,.5,.65), (14,.5,.66)]:
        points[i].update(px=x+px*(r-x), py=y+py*(b-y))
    return {'bbox':list(box), 'points':points, 'confidence':.99}


def test_unconfirmed_boxes_and_degenerate_meshes_are_not_faces():
    assert validation_reason({'bbox':[0,0,10,10]}) == 'unconfirmed_mesh'
    bad = face()
    bad['points'][263] = {**bad['points'][33], 'point_id':263}
    assert validation_reason(bad) == 'degenerate_eye_geometry'
    bad = face()
    bad['points'][0]['px'] = float('nan')
    assert validation_reason(bad) == 'nonfinite_mesh'


def test_nested_partial_face_loses_to_full_confirmed_face():
    kept, rejected = validated_candidates([face((20,20,65,75)), face()])
    assert len(kept) == 1
    assert kept[0]['bbox'] == [10,10,110,130]
    assert rejected[0]['reason'] == 'duplicate_or_nested'
    assert len(validated_candidates([face(), face((150,10,250,130))])[0]) == 2


def test_global_tracking_is_order_independent_and_does_not_recycle_expired_ids():
    tracker = RegionTracker()
    assert tracker.assign([face(), face((200,10,300,130))], 0.) == [1,2]
    assert tracker.assign([face((202,10,302,130)),face((12,10,112,130))], .2) == [2,1]
    assert tracker.assign([face()], 2.) == [3]
    with pytest.raises(ValueError, match='strictly increasing'):
        tracker.assign([face()],2.)


def test_scale_motion_and_appearance_gates_prevent_forced_association():
    tracker = RegionTracker()
    assert tracker.assign([face()],0.) == [1]
    assert tracker.assign([face((80,80,100,100))],.2) == [2]
    red = np.zeros((150,150,3), np.uint8)
    red[:] = [0,0,255]
    blue = red.copy()
    blue[:] = [255,0,0]
    tracker = RegionTracker()
    assert tracker.assign([face()],0.,red) == [1]
    assert tracker.assign([face()],.2,blue) == [2]


def test_metadata_policy_and_content_changes_invalidate_caches(tmp_path):
    path = tmp_path/'meta.json'
    row = {'video_id':'v', 'pipeline_version':PIPELINE_VERSION, 'regions':[{'region':'fundo'}]}
    path.write_text(json.dumps([row]))
    assert not metadata_is_current(path,'v')
    row['region_policy_fingerprint'] = policy_fingerprint()
    path.write_text(json.dumps([row]))
    assert metadata_is_current(path,'v')
    assert not metadata_is_current(path,'v','different-settings')
    first = region_feature_fingerprint({'groups':'abcde'},path)
    features = tmp_path/'features.parquet'
    pd.DataFrame({'video_id':['v'], 'feature_config_fingerprint':[first]}).to_parquet(features)
    row['regions'][0]['bbox'] = [0,0,10,10]
    path.write_text(json.dumps([row]))
    second = region_feature_fingerprint({'groups':'abcde'},path)
    assert first != second
    assert not _frame_features_are_current(features,'v',second)


def test_missing_face_keeps_background_without_fabricating_a_center_face(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import src.data_engineering.preprocessing.metadata as module

    monkeypatch.setattr(module,'get_video_properties',lambda path: {'fps':5.,'frame_count':1,'duration_s':.2,'width':32,'height':32})
    monkeypatch.setattr(module,'iter_sampled_frames',lambda *a,**k: iter([(0,np.zeros((32,32,3),np.uint8),1)]))
    monkeypatch.setattr(module,'_create_face_detector',lambda *a,**k: (None,None))
    monkeypatch.setattr(module,'_create_face_landmarker',lambda *a,**k: (object(),SimpleNamespace(detect=lambda image: SimpleNamespace(face_landmarks=[]))))
    monkeypatch.setattr(module,'_create_image_segmenter',lambda *a,**k: (None,None))
    monkeypatch.setattr(module,'_mp_image',lambda module,frame: frame)
    result=module.extract_face_metadata('dummy.mp4',tmp_path/'meta.json',save_silver=False)
    assert len(result)==1
    assert result[0]['face_count']==0
    assert [r['region_type'] for r in result[0]['regions']]==['fundo']
    assert result[0]['region_status']=='no_confirmed_face'


def test_segmented_background_survives_missing_faces_and_mask_scaling():
    from src.shared.masks import encode_mask, decode_mask
    from src.shared.features.common import prepare_annotated_region_contexts

    for mask in [np.zeros((8,8),np.uint8), np.ones((8,8),np.uint8), np.eye(8,dtype=np.uint8)]:
        np.testing.assert_array_equal(decode_mask(encode_mask(mask)),mask)
    mask=np.ones((8,8),np.uint8)
    mask[2:6,2:6]=0
    annotation={'region':'fundo','region_type':'fundo','bbox':[0,0,8,8],'mask_rle':encode_mask(mask)}
    _, contexts=prepare_annotated_region_contexts(np.zeros((8,8,3),np.uint8),{'regions':[annotation]})
    assert contexts[0]['regions']['face'][3,3]==0
    assert contexts[0]['regions']['face'][0,0]==1
    _, resized=prepare_annotated_region_contexts(np.zeros((16,16,3),np.uint8),{'regions':[annotation]})
    assert resized[0]['regions']['face'].shape==(16,16)
    assert resized[0]['regions']['face'][7,7]==0
    bad=encode_mask(mask)
    bad['counts']=[1000]
    with pytest.raises(ValueError):
        decode_mask(bad)
