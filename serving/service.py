"""Analise de um arquivo de video com cache por SHA-256; usado pelo servidor e pelo precompute."""

import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from methodology.final_model import encoding_report, extract_table
from src.research.protocol import ROOT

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


_CATALOG = None
TRAINED_FPS = (16, 24)


def _catalog():
    global _CATALOG
    if _CATALOG is None:
        c = pd.read_csv(ROOT / 'docs/inventario_sinais_atual.csv')
        _CATALOG = {g: (f, int(d)) for g, f, d in zip(c.gold_column, c.family, c.derivative_order)}
    return _CATALOG


def ridge_breakdown(model, table):
    """Decomposicao exata do Ridge: score = 0,5 + soma de coef x (valor - media balanceada do treino)."""
    member = next((m for m in model.members if m.name == 'ridge'), None)
    reference = getattr(model, 'ridge_reference', None)
    if member is None or reference is None:
        return None
    row = table.reindex(columns=model.columns)
    prep = member.scorer.prep
    x = prep.transform(row).iloc[0]
    contrib = pd.Series(member.scorer.coefficients[1:] * (x.to_numpy() - reference.reindex(prep.columns_).to_numpy()), index=prep.columns_)
    catalog = _catalog()
    frame = pd.DataFrame({'c': contrib})
    split = frame.index.to_series().str.split('__', n=1)
    frame['region'] = split.str[0]
    frame['family'] = [catalog[g][0] for g in split.str[1]]
    frame['kind'] = ['tempo' if catalog[g][1] > 0 else 'quadro' for g in split.str[1]]

    def pack(key):
        grouped = frame.groupby(key).c.sum()
        grouped = grouped.reindex(grouped.abs().sort_values(ascending=False).index)
        peak = float(grouped.abs().max()) or 1.0
        return [dict(key=k, points=round(float(v), 4), strength=round(float(v) / peak, 3)) for k, v in grouped.items()]

    coverage = {r: round(float(row[[c for c in row.columns if c.startswith(r + '__')]].iloc[0].notna().mean()), 3)
                for r in sorted({c.split('__', 1)[0] for c in row.columns})}
    return dict(by_family=pack('family'), by_region=pack('region'), by_kind=pack('kind'), coverage=coverage,
                ridge_raw=round(0.5 + float(frame.c.sum()), 4))


def reliability(encoding, members, coverage, normalized):
    """Motivos, em linguagem simples, para desconfiar do resultado. Nunca 'alta': o modelo e um prototipo."""
    reasons = []
    fps = encoding.get('fps')
    if not normalized and fps is not None and min(abs(fps - f) for f in TRAINED_FPS) > .6:
        reasons.append(dict(kind='fps', text=f'O vídeo tem {fps:g} quadros por segundo; os vídeos de IA usados no treino têm 16 ou 24. O sistema costuma errar fora dessa faixa.'))
    duration = encoding.get('duration_s')
    if duration is not None and not 3.5 <= duration <= 7:
        reasons.append(dict(kind='duration', text=f'O vídeo dura {duration:g} s; o treino usou clipes de cerca de 5 s (só os 4 primeiros segundos são analisados).'))
    probs = [v for v in members.values() if v is not None and np.isfinite(v)]
    if len(probs) > 1 and max(probs) - min(probs) > .5:
        reasons.append(dict(kind='disagree', text='Os três modelos discordam bastante entre si.'))
    if encoding.get('matches_open_generator_encoding'):
        reasons.append(dict(kind='format', text='O arquivo tem o mesmo formato dos vídeos de IA do treino. O sistema pode estar reagindo ao formato e não ao conteúdo.'))
    low = [r for r, v in coverage.items() if v < .7]
    if low:
        reasons.append(dict(kind='coverage', text='Algumas partes da imagem não foram encontradas em todos os quadros: ' + ', '.join(low) + '.'))
    hard = {r['kind'] for r in reasons} & {'fps', 'disagree', 'format'}
    return dict(level='baixa' if hard or len(reasons) > 1 else 'moderada', reasons=reasons)


def analyze(path, model, normalize=False):
    """Extrai com o protocolo congelado e pontua. Pode levar cerca de 1 min."""
    start = time.time()
    original = encoding_report(path)
    if normalize:
        with tempfile.TemporaryDirectory() as tmp:
            converted = Path(tmp) / 'normalized.mp4'
            normalize_video(path, converted)
            table = extract_table(converted)
    else:
        table = extract_table(path)
    scores = model.score(table).iloc[0].to_dict()
    members = {m.name: scores[m.name] for m in model.members}
    breakdown = ridge_breakdown(model, table)
    return dict(ensemble_probability_fake=scores['ensemble'], label=scores['label'], members=members, encoding=original,
                normalized=dict(applied=True, fps=TARGET_FPS, seconds=TARGET_SECONDS) if normalize else None,
                warnings=model.card['warnings'], elapsed_s=round(time.time() - start, 1),
                report=dict(breakdown=breakdown, reliability=reliability(original, members, (breakdown or {}).get('coverage', {}), normalize),
                            model_id=model.card['model_id'], analyzed_at=time.strftime('%Y-%m-%d %H:%M:%S')))
