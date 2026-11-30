"""Local release-candidate inventory. Never authorizes full-suite execution."""

import json
import subprocess

from src.research.protocol import ROOT, load_protocol, sha256
from src.shared.core.io_utils import write_json


def main():
    spec=load_protocol()
    reports=ROOT/'data/reports/method_freeze'
    evidence={}
    for origin in ('local','remote'):
        path=reports/f'candidate_restore_{origin}.json'
        value=json.loads(path.read_text())
        if (value['source']!=origin or not value['passed']
                or value['lock_sha256']!=sha256(ROOT/'pipelines/df26/dvc.lock')):
            raise ValueError(f'Invalid or stale {origin} restoration evidence')
        evidence[origin]=value
    for key in ('directory_md5','videos','regional_rows','scores','reference_scores'):
        if evidence['local'][key]!=evidence['remote'][key]:
            raise ValueError(f'Restoration runs differ: {key}')
    paths={path for directory in ['src','tests','eda'] for path in (ROOT/directory).rglob('*')
           if path.is_file() and path.suffix in {'.py','.js','.css','.html'}}
    paths.update(ROOT/name for name in ['requirements-method.lock','methodology/protocol.json',
        'docs/protocolo_temporal_e_revisao_parcial.md','docs/contrato_execucao_df26.md',
        'methodology/batch_development_v1.txt','pipelines/candidate/dvc.yaml',
        'pipelines/candidate/dvc.lock','pipelines/df26/dvc.yaml','pipelines/df26/dvc.lock',
        spec['representation']['inventory'],*spec['models'].values(),
        'data/df26/temporal_development_v1/summary.json',
        'data/reviews/regions_v3_20261115/partial_review_result.json',
        'data/reviews/profile_supplement_v1/partial_review_result.json'])
    paths.update(reports/f'candidate_restore_{origin}.json' for origin in evidence)
    for packet,filename in [('regions_v3_20261115','anotacoes_regioes.json'),
                            ('profile_supplement_v1','anotacoes_perfil_v1.json')]:
        annotation=ROOT/filename
        report=json.loads((ROOT/'data/reviews'/packet/'partial_review_result.json').read_text())
        if sha256(annotation)!=report['annotations_sha256']:
            raise ValueError(f'Review export changed: {filename}')
        paths.add(annotation)
        directory=ROOT/'data/reviews'/packet
        paths.update(directory/name for name in ['packet.json','private/predictions.json','private/protocol.json'])
        paths.update(directory/frame['image'] for frame in json.loads((directory/'packet.json').read_text())['frames'])
    inventory={str(p.relative_to(ROOT)):sha256(p) for p in sorted(paths)}
    write_json(dict(status='candidate_not_frozen',scope='local inventory; not a backup',
                    git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                    dirty=bool(subprocess.check_output(['git','status','--porcelain'],cwd=ROOT)),
                    files=inventory),reports/'candidate_snapshot.json')
    print(f'Catalogued {len(inventory)} files. No release or commit created.')


if __name__=='__main__':
    main()
