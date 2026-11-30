"""Record candidate provenance without mistaking a technical pilot for a freeze."""

import argparse
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

from src.research.protocol import ROOT, load_protocol, protocol_hash, sha256
from src.shared.core.io_utils import write_json


def test_result(path):
    if not path.exists():
        return dict(passed=False,reason='missing_test_report')
    root=ET.parse(path).getroot()
    suites=[root] if root.tag=='testsuite' else root.findall('testsuite')
    count=sum(int(s.get('tests',0)) for s in suites)
    failures=sum(int(s.get('failures',0))+int(s.get('errors',0)) for s in suites)
    return dict(passed=count>0 and failures==0,tests=count,failures=failures,sha256=sha256(path))


def record(output, packet):
    spec=load_protocol()
    paths=[]
    for directory in ['src','tests/research','methodology']:
        paths.extend(p for p in (ROOT/directory).rglob('*') if p.suffix in {'.py','.json','.html','.css','.js'})
    paths.extend(ROOT/p for p in [spec['reproducibility']['environment_lock'],spec['representation']['inventory'],
                                 *spec['models'].values()])
    checksums={str(p.relative_to(ROOT)):sha256(p) for p in sorted(paths)}
    source_sha=__import__('hashlib').sha256(json.dumps(checksums,sort_keys=True).encode()).hexdigest()
    packet=Path(packet)
    binding=json.loads((packet/'packet.json').read_text())
    if binding['protocol_sha256']!=protocol_hash(spec):
        raise ValueError('Review packet differs from the candidate protocol')
    review=packet/'review_result.json'
    review_info=json.loads(review.read_text()) if review.exists() else None
    timestamp_path=output/'timestamps_20261123/summary.json'
    timestamp_info=json.loads(timestamp_path.read_text()) if timestamp_path.exists() else None
    if timestamp_info and (timestamp_info['packet_id']!=binding['packet_id'] or
                           timestamp_info['protocol_sha256']!=protocol_hash(spec) or
                           timestamp_info.get('code_sha256')!=sha256(ROOT/'src/research/timestamp_audit.py')):
        timestamp_info={'status':'stale_evidence_reaudit_required'}
    # A saved report alone is insufficient: recompute from the actual human labels
    # when supplied later; this command never grants a scientific release.
    status=dict(protocol_sha256=protocol_hash(spec),source_and_models_sha256=source_sha,
                checksums=checksums,packet_id=binding['packet_id'],review_result=review_info,
                timestamp_pilot=timestamp_info,
                technical_tests=test_result(output/'tests_development.xml'),
                clean_environment_tests=test_result(output/'tests_clean_environment.xml'),
                git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                worktree_dirty=bool(subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip()),
                status='candidate_not_frozen',
                pending=['Independent human annotation and source-bound evaluation',
                         'Extend native timestamp validation beyond the review pilot before final temporal release',
                         'Commit reviewed protocol/code and verify backup of data/model artifacts',
                         'Approve final experiment suite; no final classifier benchmark has been run'],
                note='Passing pilot ROI thresholds does not establish detection generalization or publication readiness')
    write_json(status,output/'readiness.json')
    return {k:v for k,v in status.items() if k!='checksums'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'data/reports/method_freeze')
    parser.add_argument('--packet',type=Path,default=ROOT/'data/reviews/regions_v3_20261115')
    args=parser.parse_args()
    print(json.dumps(record(args.output,args.packet),indent=2))


if __name__=='__main__':main()
