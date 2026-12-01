"""Analise de um arquivo de video com cache por SHA-256; usado pelo servidor e pelo precompute."""

import hashlib
import json
import time
from pathlib import Path

from methodology.final_model import encoding_report, extract_table

DEMO_CACHE = Path(__file__).parent / 'demo_cache.json'


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load_demo_cache():
    return json.loads(DEMO_CACHE.read_text()) if DEMO_CACHE.exists() else {}


def analyze(path, model):
    """Extrai com o protocolo congelado e pontua. Pode levar cerca de 1 min."""
    start = time.time()
    scores = model.score(extract_table(path)).iloc[0].to_dict()
    return dict(ensemble_probability_fake=scores['ensemble'], label=scores['label'],
                members={m.name: scores[m.name] for m in model.members}, encoding=encoding_report(path),
                warnings=model.card['warnings'], elapsed_s=round(time.time() - start, 1))
