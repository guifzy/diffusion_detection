import numpy as np
import pandas as pd

from eda.freeze_audit import assemble_views, bbox_iou, primary_faces, track_metadata_audit, is_temporal, track_screening


def fixture():
    rows=[]
    for video in ('one','two'):
        for region,track,count in [('rosto_completo_1','face_1',25),('rosto_completo_2','face_2',2),('fundo','global',25)]:
            rows.append({'video_id':video,'region':region,'region_type':'fundo' if region=='fundo' else 'rosto_completo',
                         'track_id':track,'n_frames':count,'target_label':'Real','df26_scenario':'s','df26_clip_id':video,
                         'df26_generator_family':'real','df26_generator_availability':'real','df26_allowed_for_training':True,
                         'source_key':f's/{video}','sobel_face_magnitude_mean_median':1. if track!='face_2' else 999.,
                         'sobel_background_magnitude_mean_median':2.,
                         'temporal__sobel_face_magnitude_mean__d1_abs_median':.5})
    data=pd.DataFrame(rows)
    support=data[['video_id','region']].copy()
    support['temporal__sobel_face_magnitude_mean__d1_n_valid']=9
    return data,support


def test_primary_track_and_target_only_views_preserve_common_population():
    data,support=fixture()
    primary=primary_faces(data)
    assert set(primary.track_id)=={'face_1'}
    views,matched,_=assemble_views(data,support,{'matched_frames':25,'min_temporal_fraction':.8,'support_sensitivity':[10]})
    assert set(matched)=={'one','two'}
    assert views['face_target_matched'][0].index.equals(views['background_target_matched'][0].index)
    assert not any('background' in c for c in views['face_target_matched'][1])
    assert views['dominant_track_regions'][0].loc['one','sobel_face_magnitude_mean_median']==1
    assert views['dominant_support_10'][0]['temporal__sobel_face_magnitude_mean__d1_abs_median'].isna().all()
    assert is_temporal('face__temporal__sobel_face__d1_abs_median')
    assert not is_temporal('context__sobel_face_median')


def test_geometric_triage_identifies_overlap_without_calling_it_ground_truth():
    assert bbox_iou([0,0,10,10],[0,0,10,10])==1
    assert bbox_iou([0,0,1,1],[2,2,3,3])==0
    records=[{'frame_id':0,'timestamp_s':0.,'regions':[
        {'region_type':'rosto_completo','region':'a','bbox':[0,0,10,10]},
        {'region_type':'rosto_completo','region':'b','bbox':[1,1,9,9]}]}]
    result,entries=track_metadata_audit(records,'b','a')
    assert result['overlap_ge_05_frames']==1
    assert result['triage']=='overlapping_detection_candidate'
    assert not result['is_primary']
    assert len(entries)==1


def test_screening_reports_ties_without_assigning_semantic_validity():
    data, _ = fixture()
    data.loc[(data.video_id == 'one') & (data.region == 'rosto_completo_2'), 'n_frames'] = 25
    screening = track_screening(data).set_index('video_id')
    assert screening.loc['one', 'longest_tied_candidates'] == 2
    assert screening.loc['two', 'short_tracks'] == 1
    assert 'is_valid_face' not in screening
