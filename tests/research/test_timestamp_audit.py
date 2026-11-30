import shutil
import subprocess

import pytest

from src.research.timestamp_audit import analyze, probe
from src.shared.video import get_video_properties


SAMPLING=dict(max_frames=20,sample_fps=5.,sampling_window_s=4.)
PROPERTIES=dict(fps=25.,frame_count=125)


def payload():
    return dict(streams=[dict(time_base='1/1000',avg_frame_rate='25/1',r_frame_rate='25/1')],
                frames=[dict(best_effort_timestamp=i*40,pkt_duration=40) for i in range(113)])


def test_regular_timestamps_validate_selected_ordinals_not_just_declared_fps():
    result=analyze(payload(),PROPERTIES,SAMPLING)
    assert result['status']=='passed'
    assert len(result['observations'])==20
    assert result['observations'][-1]['native_timestamp_s']==pytest.approx(3.8)
    data=payload()
    for i in range(50,len(data['frames'])):data['frames'][i]['best_effort_timestamp']+=40
    result=analyze(data,PROPERTIES,SAMPLING)
    assert result['status']=='requires_timestamp_policy'
    assert not result['regular_cadence_in_window']


def test_start_offset_is_not_mistaken_for_temporal_drift():
    data=payload()
    for frame in data['frames']:frame['best_effort_timestamp']+=10000
    result=analyze(data,PROPERTIES,SAMPLING)
    assert result['status']=='passed'
    assert result['native_start_pts_s']==10.


@pytest.mark.parametrize('fault',['missing','duplicate','reverse','short','insufficient_ordinals'])
def test_missing_or_invalid_native_evidence_is_not_approved(fault):
    data=payload()
    if fault=='missing':del data['frames'][10]['best_effort_timestamp']
    if fault=='duplicate':data['frames'][10]['best_effort_timestamp']=data['frames'][9]['best_effort_timestamp']
    if fault=='reverse':data['frames'][10]['best_effort_timestamp']=0
    if fault=='short':data['frames']=data['frames'][:98]
    if fault=='insufficient_ordinals':data['frames']=data['frames'][:70]
    with pytest.raises(ValueError):analyze(data,PROPERTIES,SAMPLING)


def test_complete_exact_window_needs_actual_last_frame_duration():
    data=payload();data['frames']=data['frames'][:100]
    assert analyze(data,PROPERTIES,SAMPLING)['status']=='passed'
    del data['frames'][-1]['pkt_duration']
    with pytest.raises(ValueError,match='coverage'):analyze(data,PROPERTIES,SAMPLING)


def test_coarse_time_base_does_not_hide_dropped_native_frames():
    data=payload();data['streams'][0]['time_base']='1/25'
    for i,frame in enumerate(data['frames']):
        frame['best_effort_timestamp']=i+(i>=50);frame['pkt_duration']=1
    result=analyze(data,PROPERTIES,SAMPLING)
    assert result['status']=='requires_timestamp_policy'
    assert result['tolerance_s']<1/25


def test_quantized_ntsc_and_nominal_rate_drift():
    data=payload();data['frames']=[dict(best_effort_timestamp=round(i*1000*1001/30000),pkt_duration=33) for i in range(150)]
    props=dict(fps=30000/1001,frame_count=150)
    assert analyze(data,props,SAMPLING)['status']=='passed'
    result=analyze(data,dict(fps=30.,frame_count=150),SAMPLING)
    assert result['status']=='requires_timestamp_policy'
    assert not result['nominal_time_alignment']


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'),reason='FFmpeg tools unavailable')
def test_real_probe_and_opencv_agree_on_synthetic_cfr(tmp_path):
    video=tmp_path/'cfr.mp4'
    subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=c=green:s=64x64:r=25:d=4',
                    '-c:v','mpeg4','-threads','1',str(video)],check=True,capture_output=True,timeout=30)
    data,command=probe(video,4.)
    assert '-read_intervals' in command
    result=analyze(data,get_video_properties(video),SAMPLING)
    assert result['status']=='passed'
