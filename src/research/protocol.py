"""Load the candidate scientific specification and protect its invariants."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = ROOT/'methodology/protocol.json'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_protocol(path=DEFAULT_PROTOCOL):
    spec = json.loads(Path(path).read_text())
    sampling = spec['sampling']
    if sampling['max_frames'] != round(sampling['sample_fps']*sampling['sampling_window_s']):
        raise ValueError('Fixed duration/count/cadence disagree')
    if sampling['repeat_frames'] or sampling['max_frame_size'] != 640:
        raise ValueError('Unsupported image formation policy')
    if spec['evaluation']['bootstrap_seed'] != 26 or spec['estimator']['penalty'] != 1.:
        raise ValueError('Specification disagrees with the current reference evaluator')
    from src.data_engineering.preprocessing.region_policy import POLICY_VERSION
    if spec['regions']['policy_version'] != POLICY_VERSION:
        raise ValueError('Region policy differs from the specified version')
    return spec


def protocol_hash(spec):
    return hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def extraction_options(spec):
    return {**{k:spec['sampling'][k] for k in ('max_frames','sample_fps','sampling_window_s')},
            **{k:spec['regions'][k] for k in ('max_faces','face_detection_confidence','face_landmark_confidence')},
            **{k:str(ROOT/v) for k,v in spec['models'].items()}, 'allow_fallback':False}


def robust_options(spec):
    return {**{k:spec['sampling'][k] for k in ('max_frames','sample_fps','sampling_window_s')},
            **{k:spec['representation'][k] for k in ('min_support','gap_factor')},
            'min_coverage':spec['preprocessing']['min_coverage'],'clip':spec['preprocessing']['clip'],
            **{k:spec['evaluation'][k] for k in ('seed','inner_folds','bootstrap_repeats')}}
