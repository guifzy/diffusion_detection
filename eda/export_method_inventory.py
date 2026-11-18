"""Export a documentation inventory from a Gold schema, without recomputing data."""

import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from src.data_engineering.datasets.robust import file_hash
from src.shared.core.io_utils import write_dataframe_atomic, write_json


SOURCES = {
    'lbp': ('group_a.py', 'compute_lbp_metrics', '5.1'),
    'sobel': ('group_a.py', '_sobel_region', '5.2'),
    'lap': ('group_a.py', '_laplacian_region', '5.3'),
    'sift': ('group_b.py', '_region_keypoints', '5.4'),
    'patch': ('group_b.py', '_patch_region', '5.5'),
    'residual': ('group_c.py', '_residual_region', '5.6'),
    'fft': ('group_d.py', '_fft_patch + _fft_region + extract_fft_region_crops', '5.7'),
    'photo': ('group_e.py', '_photometry_region / _face_photometric_asymmetry', '5.8'),
    'shadow': ('group_e.py', '_shadow_region', '5.9'),
}


def export(gold, output):
    names = pq.read_schema(gold).names
    summary_path = gold.parent / 'summary.json'
    producer = json.loads(summary_path.read_text())
    min_support = producer['policy']['min_support']
    spatial = [c for c in names if c.endswith('_median') and c.startswith(tuple(f'{p}_' for p in SOURCES))]
    temporal = [c for c in names if c.startswith('temporal__') and c.endswith('_abs_median')]
    bases = {c.removesuffix('_median') for c in spatial}
    temporal_bases = {c.removeprefix('temporal__').rsplit('__', 1)[0] for c in temporal}
    if not temporal_bases.issubset(bases):
        raise ValueError('Temporal descriptor without spatial counterpart')
    rows = []
    for column in spatial + temporal:
        is_temporal = column.startswith('temporal__')
        if is_temporal:
            base, derivative = column.removeprefix('temporal__').rsplit('__', 1)
            order = int(derivative[1])
        else:
            base, order = column.removesuffix('_median'), 0
        family = base.partition('_')[0]
        slot = next(s for s in ('face', 'border', 'background') if f'_{s}_' in base)
        prefix, _, metric = base.partition(f'_{slot}_')
        filename, function, section = SOURCES[family]
        rows.append({'gold_column':column, 'raw_descriptor':base, 'family':family,
                     'configuration_prefix':prefix, 'operational_channel':slot, 'metric_suffix':metric,
                     'aggregation':'median_abs_derivative' if is_temporal else 'median_over_frames',
                     'derivative_order':order, 'time_unit_factor':'1' if not order else f's^-{order}',
                     'minimum_derivative_support':min_support if is_temporal else None,
                     'base_has_temporal_summary':base in temporal_bases,
                     'source_file':f'src/shared/features/{filename}', 'source_function':function,
                     'definition_section':f'registro_metodologico_atual.md secao {section}',
                     'aggregation_section':'6.2' if is_temporal else '6.1',
                     'interpretation_status':'implemented_candidate_not_frozen'})
    inventory = pd.DataFrame(rows)
    inventory['minimum_derivative_support'] = inventory.minimum_derivative_support.astype('Int64')
    if inventory.gold_column.duplicated().any():
        raise ValueError('Duplicate inventory column')
    write_dataframe_atomic(inventory, output)
    write_json({'gold_schema_source':str(gold), 'gold_sha256':file_hash(gold),
                'producer_summary':str(summary_path), 'producer_summary_sha256':file_hash(summary_path),
                'policy':producer['policy'],
                'exporter_sha256':file_hash(__file__), 'spatial_columns':len(spatial),
                'temporal_columns':len(temporal), 'temporal_bases':len(temporal_bases),
                'controls_excluded':len(names)-len(inventory),
                'warning':'Schema inventory, not proof of scientific validity or a frozen selection'},
               output.with_suffix('.proveniencia.json'))
    return len(inventory)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gold', type=Path, default=Path('data/df26/robust_v1/gold_video_region_dataset.parquet'))
    p.add_argument('--output', type=Path, default=Path('docs/inventario_sinais_atual.csv'))
    args = p.parse_args()
    print('Inventario exportado:', export(args.gold, args.output), 'atributos')


if __name__ == '__main__':
    main()
