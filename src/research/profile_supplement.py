"""Independent profile challenge: select by metadata before extracting predictions."""

import hashlib
import json

import pandas as pd

from src.research.protocol import ROOT, load_protocol, sha256
from src.research.review import _prepare_selected, held_out
from src.shared.core.io_utils import write_json


def main():
    output=ROOT/'data/reviews/profile_supplement_v1'
    if (output/'packet.json').exists():
        raise FileExistsError('Supplement already prepared; do not overwrite a live review')
    manifest=ROOT/'data/bronze/manifests/bronze_manifest_df26.csv'
    data=pd.read_csv(manifest)
    data['source_key']=data.df26_scenario+'/'+data.df26_clip_id
    excluded=set()
    for file in ['data/reviews/regions_v3_20261115/private/selection.csv',
                 'data/reports/method_freeze/timestamps_development_n96/video_audit.csv',
                 *[f'data/df26/regional_followup_v1/pair_{i}.csv' for i in range(1,4)]]:
        excluded.update(pd.read_csv(ROOT/file).source_key)
    excluded.update(json.loads((ROOT/'data/df26/regional_development_v1/selection_rounds3.json').read_text())['sources'])
    excluded.update(f['source_key'] for f in json.loads(
        (ROOT/'data/reports/method_freeze/subregion_check/inventory.json').read_text())['frames'])
    historical=pd.read_csv(ROOT/'data/reports/df26_freeze_audit/audit/sample_inventory.csv')
    excluded.update(data.loc[data.video_id.isin(historical.video_id),'source_key'])
    eligible=data[data.df26_scenario.eq('Studio_Interview') & ~data.source_key.isin(excluded)
                  & ~data.source_key.map(held_out) & data.df26_allowed_for_training.astype(str).str.lower().isin(['true','1'])
                  & (data.label.eq('Real') | (data.label.eq('Fake') & data.df26_generator_availability.eq('open_weight')))].copy()
    rank=lambda s:hashlib.sha256(('profile-supplement-v1:'+s).encode()).hexdigest()
    eligible['order']=eligible.video_id.map(rank)
    rows=[]
    for source in sorted(eligible.source_key.unique(),key=rank):
        label=('Real','Fake')[len(rows)%2]
        group=eligible[eligible.source_key.eq(source) & eligible.label.eq(label)]
        if not group.empty:
            rows.append(group.sort_values('order').iloc[0])
        if len(rows)==12:
            break
    if len(rows)!=12:
        raise ValueError('Insufficient independent sources')
    selected=pd.DataFrame(rows).sort_values('order').assign(role='validation',dense=False)
    write_json(dict(manifest_sha256=sha256(manifest),selection_code_sha256=sha256(__file__),
                    excluded_sources=sorted(excluded),selected_sources=selected.source_key.tolist()),
               output/'private/design.json')
    print(_prepare_selected(output,load_protocol(),selected))


if __name__=='__main__':
    main()
