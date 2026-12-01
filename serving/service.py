"""Analise de um arquivo de video com cache por SHA-256; usado pelo servidor e pelo precompute."""

import hashlib
import json
import subprocess
import tempfile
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


TARGET_FPS, TARGET_SECONDS = 24, 5


def normalize_video(source, target):
    """Primeiros 5 s a 24 fps constantes, quase sem perda (CRF 14), sem audio. EXPERIMENTAL: o treino nao passou por isto."""
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(source), '-t', str(TARGET_SECONDS), '-vf', f'fps={TARGET_FPS}',
                    '-an', '-c:v', 'libx264', '-crf', '14', '-preset', 'fast', '-pix_fmt', 'yuv420p', str(target)], check=True)


def analyze(path, model, normalize=False):
    """Extrai com o protocolo congelado e pontua. Pode levar cerca de 1 min."""
    start = time.time()
    original = encoding_report(path)
    if normalize:
        with tempfile.TemporaryDirectory() as tmp:
            converted = Path(tmp) / 'normalized.mp4'
            normalize_video(path, converted)
            scores = model.score(extract_table(converted)).iloc[0].to_dict()
    else:
        scores = model.score(extract_table(path)).iloc[0].to_dict()
    return dict(ensemble_probability_fake=scores['ensemble'], label=scores['label'],
                members={m.name: scores[m.name] for m in model.members}, encoding=original,
                normalized=dict(applied=bool(normalize), fps=TARGET_FPS, seconds=TARGET_SECONDS) if normalize else None,
                warnings=model.card['warnings'], elapsed_s=round(time.time() - start, 1))
