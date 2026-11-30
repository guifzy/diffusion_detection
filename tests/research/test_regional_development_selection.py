import pandas as pd

from src.research import regional_development as pilot


def test_pilot_selects_paired_labels_and_excludes_restricted_sources(monkeypatch):
    monkeypatch.setattr(pilot,'held_out',lambda source:source.endswith('/reserved'))
    rows=[]
    for scenario in ('A','B','C'):
        for clip in ('eligible','reserved','review'):
            for label,availability in [('Real','unknown'),('Fake','open_weight'),('Fake','commercial')]:
                rows.append(dict(video_id=f'{scenario}-{clip}-{availability}',df26_scenario=scenario,
                                 df26_clip_id=clip,label=label,df26_generator_availability=availability,
                                 df26_allowed_for_training=True,df26_generator_family=availability))
    table=pd.DataFrame(rows)
    excluded={f'{scenario}/review' for scenario in ('A','B','C')}
    selected=pilot.select_pairs(table,excluded)
    assert len(selected)==3
    for pair,replay in zip(selected,pilot.select_pairs(table.iloc[::-1],excluded)):
        assert pair.video_id.tolist()==replay.video_id.tolist()
        assert set(pair.label)=={'Real','Fake'}
        assert pair.source_key.nunique()==1
        assert pair.source_key.iloc[0].endswith('/eligible')
        assert 'commercial' not in set(pair.df26_generator_availability)
