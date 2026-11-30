import json

import pytest

from src.data_engineering import method


def test_preflight_records_every_video_before_blocking(tmp_path, monkeypatch):
    rows=[{'video_id':key,'storage_path':str(tmp_path/key)} for key in ('valid','short')]
    monkeypatch.setattr(method,'inspect_timestamps',lambda path,_: (
        {'status':'passed' if path.name=='valid' else 'nominal_duration_below_window'},None))
    with pytest.raises(ValueError,match='short'):
        method.temporal_preflight(rows,{},tmp_path)
    report=json.loads((tmp_path/'temporal_preflight.json').read_text())
    assert report['valid']['status']=='passed'
    assert report['short']['status']=='nominal_duration_below_window'


@pytest.mark.parametrize('rows', [[(0,0.)],[(0,0.),(5,.3)],[(0,0.),(5,float('nan'))],[(0,0.),(6,.2)]])
def test_observations_reject_missing_or_misaligned_frames(rows):
    verdict={'observations':[{'frame_id':0,'native_timestamp_s':0.},
                             {'frame_id':5,'native_timestamp_s':.2}],'tolerance_s':.001}
    method.check_observations([(0,0.),(5,.2001)],verdict)
    with pytest.raises(ValueError):
        method.check_observations(rows,verdict)
