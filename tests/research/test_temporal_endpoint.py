import pandas as pd
import pytest

from src.research.temporal_endpoint import FAMILIES, evaluate


def sample():
    roster=[]; scores=[]
    for i,family in enumerate(FAMILIES):
        for j,label in enumerate(['Real','Fake']):
            key=dict(video_id='r' if not j else f'f{i}', family=family)
            roster.append(dict(**key, label=label, source_key=str(j)))
            scores.append(dict(**key, extracted=True, spatial=.5, combined=j if i else 1-j))
    return pd.DataFrame(roster), pd.DataFrame(scores)


def test_paired_macro_and_clustered_bootstrap():
    roster, scores=sample()
    result=evaluate(roster,scores,repeats=100)
    assert result['macro_delta']==pytest.approx(1/6)
    assert result['percentile_95']==pytest.approx([1/6,1/6])
    assert 0 < result['bootstrap_discarded'] < 100
    assert result==evaluate(roster.sample(frac=1),scores,repeats=100)


def test_missing_class_abstention_failure_and_denominators():
    roster, scores=sample()
    scores.loc[0,'combined']=float('nan')
    scores.loc[1,['spatial','combined']]=float('nan')
    scores.loc[1,'extracted']=False
    result=evaluate(roster,scores)
    assert result['macro_delta'] is result['percentile_95'] is None
    assert result['coverage'][0]['combined_abstentions']==1
    assert result['coverage'][1]['extraction_failures']==1
    assert result['coverage'][1]['combined_abstentions']==0
    assert result['by_family'][FAMILIES[1]]['delta']==.5
    with pytest.raises(ValueError,match='planned'):
        evaluate(roster,scores.iloc[1:])
