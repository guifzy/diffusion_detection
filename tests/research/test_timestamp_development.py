import pandas as pd

from src.research import timestamp_development as audit


def test_selection_is_deterministic_and_keeps_test_and_commercial_out(monkeypatch):
    monkeypatch.setattr(audit,'held_out',lambda source:source=='s/reserved')
    records=[]
    for key,label,family,availability,allowed in [
        ('real','Real','real','unknown',True),('fake','Fake','open','open_weight',True),
        ('pilot','Fake','open','open_weight',True),('reserved','Fake','open','open_weight',True),
        ('commercial','Fake','commercial','commercial',True),('blocked','Real','real','unknown',False),
    ]:
        records.append(dict(video_id=key,label=label,df26_scenario='s',df26_clip_id=key,
                            df26_generator_family=family,df26_generator_availability=availability,
                            df26_allowed_for_training=allowed))
    table=pd.DataFrame(records)
    selected=audit.select(table,{'pilot'},96,26)
    assert {r['video_id'] for r in selected}=={'real','fake'}
    assert selected==audit.select(table.iloc[::-1],{'pilot'},96,26)


def test_failure_categories_do_not_create_temporal_observations(tmp_path,monkeypatch):
    path=tmp_path/'clip.mp4'
    assert audit.inspect(path,{})==({'status':'file_missing'},None)
    path.touch()
    monkeypatch.setattr(audit,'get_video_properties',lambda _:dict(fps=25,frame_count=75,duration_s=3))
    result,payload=audit.inspect(path,dict(sample_fps=5,sampling_window_s=4))
    assert result['status']=='nominal_duration_below_window'
    assert payload is None and 'observations' not in result
