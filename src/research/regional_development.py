"""Bounded paired DF26 pilot; production and reserved data remain untouched."""

import argparse
import hashlib

import pandas as pd

from src.data_engineering.method import prepare
from src.research.protocol import ROOT, load_protocol, protocol_hash, sha256
from src.research.review import held_out
from src.shared.core.io_utils import write_dataframe_atomic, write_json

OUTPUT = ROOT/'data/df26/regional_development_v1'


def select_pairs(manifest, excluded_sources, seed=26):
    data = manifest.copy()
    data['source_key'] = data.df26_scenario.astype(str)+'/'+data.df26_clip_id.astype(str)
    allowed = data.df26_allowed_for_training.astype(str).str.lower().isin(['true','1'])
    valid = ((data.label.eq('Real') & data.df26_generator_availability.isin(['real','unknown']))
             | (data.label.eq('Fake') & data.df26_generator_availability.eq('open_weight')))
    data = data[allowed & valid & ~data.source_key.isin(excluded_sources) & ~data.source_key.map(held_out)
                & data[['df26_scenario','df26_clip_id']].notna().all(axis=1)]
    if data.video_id.duplicated().any():
        raise ValueError('Duplicate candidate video ID')
    rank = lambda key: hashlib.sha256(f'regional-pilot:{seed}:{key}'.encode()).hexdigest()
    pairs = []
    used_families = set()
    for scenario, group in data.groupby('df26_scenario'):
        for source in sorted(group.source_key.unique(), key=rank):
            candidates = group[group.source_key.eq(source)]
            real, fake = (candidates[candidates.label.eq(label)] for label in ('Real','Fake'))
            if real.empty or fake.empty:
                continue
            fake = fake.assign(used=fake.df26_generator_family.isin(used_families),rank=fake.video_id.map(rank))
            chosen = fake.sort_values(['used','rank']).iloc[0]
            used_families.add(chosen.df26_generator_family)
            pairs.append(pd.concat([real.sort_values('video_id').iloc[:1],fake.loc[[chosen.name],data.columns]]))
            break
    if len(pairs)!=3:
        raise ValueError('Expected three scenarios with eligible, paired development origins')
    return pairs


def pilot_pairs(spec, rounds):
    if rounds not in (1,2,3):
        raise ValueError('Pilot supports at most three rounds')
    manifest = ROOT/'data/bronze/manifests/bronze_manifest_df26.csv'
    packet_selection = ROOT/'data/reviews/regions_v3_20261115/private/selection.csv'
    excluded = set(pd.read_csv(packet_selection,usecols=['source_key']).source_key)
    table = pd.read_csv(manifest)
    pairs = []
    for _ in range(rounds):
        new = select_pairs(table,excluded,spec['evaluation']['seed'])
        pairs.extend(new)
        excluded.update(pair.source_key.iloc[0] for pair in new)
    return pairs,manifest,packet_selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rounds',type=int,choices=[1,2,3],default=1)
    args = parser.parse_args()
    spec = load_protocol()
    pairs,manifest,packet_selection = pilot_pairs(spec,args.rounds)
    write_json(dict(protocol_sha256=protocol_hash(spec),manifest_sha256=sha256(manifest),
                    excluded_inventory_sha256=sha256(packet_selection),selection_code_sha256=sha256(__file__),
                    sources=[pair.source_key.iloc[0] for pair in pairs]),OUTPUT/(
                        'selection_provenance.json' if args.rounds==1 else f'selection_rounds{args.rounds}.json'))
    for index,pair in enumerate(pairs,1):
        print(f'Paired pilot: {index}/{len(pairs)}',flush=True)
        pair_manifest = OUTPUT/f'pair_{index}.csv'
        write_dataframe_atomic(pair,pair_manifest)
        prepare(pair_manifest,OUTPUT/f'pair_{index}',spec,pilot=True)
        print(f'Paired pilot: {index}/{len(pairs)} complete',flush=True)


if __name__=='__main__':
    main()
