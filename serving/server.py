"""Servidor HTTP minimo (so biblioteca padrao) para o ensemble final.

    .venv-sensitivity/bin/python -m serving.server --port 8000
    curl -s localhost:8000/health
    curl -s --data-binary @video.mp4 -H 'Content-Type: video/mp4' localhost:8000/predict

Demonstracao: o escore nao tem limiar operacional validado (ver model_card.json).
"""

import argparse
import json
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from methodology.final_model import encoding_report, extract_table, load_model

MAX_BYTES = 200 * 1024 * 1024
LOCK = threading.Lock()  # extraction is heavy and uses one decoder at a time
MODEL = None


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body):
        data = json.dumps(body, default=str).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == '/health':
            self._send(200, dict(status='ok', model_id=MODEL.card['model_id']))
        elif self.path == '/model':
            self._send(200, MODEL.card)
        else:
            self._send(404, dict(error='not found'))

    def do_POST(self):
        if self.path != '/predict':
            return self._send(404, dict(error='not found'))
        size = int(self.headers.get('Content-Length') or 0)
        if not 0 < size <= MAX_BYTES:
            return self._send(400, dict(error=f'send the video as the raw body (1..{MAX_BYTES} bytes)'))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'upload.mp4'
            path.write_bytes(self.rfile.read(size))
            try:
                with LOCK:
                    result = MODEL.score(extract_table(path)).iloc[0].to_dict()
                self._send(200, dict(ensemble_probability_fake=result['ensemble'], label=result['label'],
                                     members={m.name: result[m.name] for m in MODEL.members},
                                     encoding=encoding_report(path), warnings=MODEL.card['warnings']))
            except Exception as exc:  # inputs that fail the frozen temporal preflight are reported, not hidden
                self._send(422, dict(error=type(exc).__name__, detail=str(exc)[:500]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--model')
    args = parser.parse_args()
    MODEL = load_model(args.model)
    print(f'serving {MODEL.card["model_id"]} on :{args.port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
