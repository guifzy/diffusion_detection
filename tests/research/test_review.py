import copy
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src.research.review import selection, held_out, validate_annotations, evaluate, iou, match_faces
from src.research.protocol import load_protocol, protocol_hash, sha256
from src.shared.video import sample_frame_indices
from src.shared.masks import encode_mask
from src.data_engineering.preprocessing.region_policy import validation_reason, validated_candidates


def test_fixed_window_is_bounded_unique_and_preserves_legacy():
    for fps in [24.,25.,29.97,30.]:
        indices=sample_frame_indices(int(8*fps),20,fps,5.,4.)
        assert len(indices)==len(set(indices))==20
        assert indices[0]==0 and indices[-1]/fps<4.
        assert np.max(np.abs(indices/fps-np.arange(20)/5))<=.5/fps+1e-12
    np.testing.assert_array_equal(sample_frame_indices(100,5,25.,5.),[0,20,45,70,95])
    for args in [(75,20,25.,5.,4.),(100,19,25.,5.,4.),(100,20,4.,5.,4.),(100,20,float('nan'),5.,4.)]:
        with pytest.raises(ValueError):
            sample_frame_indices(*args)


def detector_face():
    return dict(bbox=[0,0,100,100],confidence=.9,detection_windows=[0,1],
                detector_keypoints=[[62,32],[64,32],[56,47],[61,59],[76,35],[84,35]])


def test_detector_only_profile_requires_corroboration_and_finite_geometry():
    face=detector_face()
    assert validation_reason(face) is None
    for changes in [dict(confidence=.7),dict(detection_windows=[0,0]),
                    dict(detector_keypoints=[[1,1]]*6),dict(detector_keypoints=[[float('nan'),0]]*6)]:
        assert validation_reason({**face,**changes}) is not None
    kept,rejected=validated_candidates([face,copy.deepcopy(face)])
    assert len(kept)==len(rejected)==1


def test_selection_excludes_previous_audit_and_reserved_origins():
    spec=load_protocol(); spec['review']['calibration_cases']=['c1']
    spec['review']['validation_sources']=2;spec['review']['dense_validation_sources']=1
    sources=[f's/{i}' for i in range(40) if not held_out(f's/{i}')]
    rows=[dict(video_id=f'{s}-{label}',label=label,df26_scenario='s',df26_clip_id=s.split('/')[1],
               df26_allowed_for_training=True) for s in sources for label in ['Real','Fake']]
    manifest=pd.DataFrame(rows)
    old=pd.DataFrame([dict(case_id='c1',video_id=rows[0]['video_id']),dict(case_id='c2',video_id=rows[2]['video_id'])])
    selected=selection(manifest,old,spec)
    validation=selected[selected.role.eq('validation')]
    assert len(validation)==4 and validation.source_key.nunique()==2
    assert not set(validation.source_key)&set(sources[:2])
    pd.testing.assert_frame_equal(selected,selection(manifest.sample(frac=1,random_state=9),old,spec))


def fixture():
    frame=dict(image_id='V1_F0',video='V1',width=10,height=10,sha256='abc')
    packet=dict(packet_id='p',protocol_sha256='s',frames=[frame])
    label=dict(image_id='V1_F0',sha256='abc',reviewed=True,faces=[],persons=[])
    annotations=dict(packet_id='p',protocol_sha256='s',reviewer='Human',frames=[label])
    return packet,annotations


def test_annotations_require_explicit_complete_human_review():
    packet,annotations=fixture()
    assert len(validate_annotations(packet,annotations))==1
    for mutation in ['reviewer','packet_id','unreviewed','duplicate','invalid_box']:
        value=copy.deepcopy(annotations)
        if mutation in ['reviewer','packet_id']:value[mutation]=''
        if mutation=='unreviewed':value['frames'][0]['reviewed']=False
        if mutation=='duplicate':value['frames']*=2
        if mutation=='invalid_box':value['frames'][0]['faces']=[dict(bbox=[0,0,20,20],pose='profile',track_id='1')]
        with pytest.raises(ValueError):validate_annotations(packet,value)


def test_perfect_empty_face_review_cannot_pass_profile_or_tracking_gates(tmp_path):
    packet,annotations=fixture();spec=load_protocol();packet['protocol_sha256']=protocol_hash(spec)
    annotations['protocol_sha256']=packet['protocol_sha256']
    image=tmp_path/'image.png';image.write_bytes(b'test_image')
    packet['frames'][0].update(image='image.png',sha256=sha256(image))
    annotations['frames'][0]['sha256']=sha256(image)
    prediction={**packet['frames'][0], 'role':'validation','dense':True,'source_key':'s/1',
                'time_s':0.,'faces':[],'person_mask':encode_mask(np.zeros((10,10),np.uint8))}
    (tmp_path/'private').mkdir()
    prediction_body=dict(protocol_sha256=packet['protocol_sha256'],frames=[prediction])
    packet['predictions_sha256']=hashlib.sha256(json.dumps(prediction_body,sort_keys=True).encode()).hexdigest()
    for name,value in [('packet.json',packet),('private/protocol.json',spec),
                       ('private/predictions.json',dict(packet_id='p',**prediction_body)),
                       ('annotations.json',annotations)]:
        (tmp_path/name).write_text(json.dumps(value))
    result=evaluate(tmp_path,tmp_path/'annotations.json')
    assert result['status']=='review_requires_follow_up'
    assert not result['gates']['profile'] and not result['gates']['tracking']
    assert result['mean_person_dice']==1.
    official=(tmp_path/'review_result.json').read_bytes()
    annotations['frames'][0]['reviewed']=False
    (tmp_path/'annotations.json').write_text(json.dumps(annotations))
    partial=evaluate(tmp_path,tmp_path/'annotations.json',partial=True)
    assert partial['status']=='partial_descriptive_only' and 'gates' not in partial
    assert partial['excluded']==['V1_F0'] and partial['validation_frames']==0
    assert partial['mean_person_dice'] is None and partial['fn']==0
    assert (tmp_path/'review_result.json').read_bytes()==official
    with pytest.raises(ValueError,match='Unreviewed'):
        evaluate(tmp_path,tmp_path/'annotations.json')
    annotations['frames'][0]['sha256']='wrong'
    (tmp_path/'annotations.json').write_text(json.dumps(annotations))
    with pytest.raises(ValueError,match='inventory'):
        evaluate(tmp_path,tmp_path/'annotations.json',partial=True)
    image.write_bytes(b'changed')
    with pytest.raises(ValueError,match='image changed'):evaluate(tmp_path,tmp_path/'annotations.json')


def test_iou_known_case():
    assert iou([0,0,2,2],[1,0,3,2])==pytest.approx(1/3)
    assert iou([0,0,1,1],[2,2,3,3])==0
    assert len(match_faces(np.array([[1.,.5],[.5,.49]]),.5))==2
