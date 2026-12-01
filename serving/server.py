"""Servidor do ensemble final (so biblioteca padrao): pagina de upload + API.

    .venv-sensitivity/bin/python -m serving.server --port 8000      # abre http://localhost:8000

    GET  /            pagina de upload
    GET  /health      estado
    GET  /model       model card
    GET  /api/demo    galeria pre-computada (sem reprocessar)
    POST /predict     video no corpo (raw) -> JSON; resultado em cache por SHA-256
    POST /predict?normalize=1   (experimental) primeiros 5 s a 24 fps antes de analisar

Demonstracao: o escore nao tem limiar operacional validado (ver model_card.json).
"""

import argparse
import hashlib
import json
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import methodology.final_model  # noqa: F401  (modelo serializado referencia methodology.final_model)
from methodology.final_model import load_model
from serving.service import analyze, load_demo_cache

MAX_BYTES = 200 * 1024 * 1024
LOCK = threading.Lock()  # a extracao e pesada: um video por vez
STATIC = Path(__file__).parent / 'static'
MODEL, DEMO, RUNTIME = None, {}, {}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, kind='application/json'):
        data = body if isinstance(body, bytes) else json.dumps(body, default=str).encode()
        try:
            self.send_response(code)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass  # o navegador fechou a conexao (recarregou ou saiu da pagina); o resultado ja esta no cache

    def do_GET(self):
        if self.path in ('/', '/index.html'):
            self._send(200, (STATIC / 'index.html').read_bytes(), 'text/html; charset=utf-8')
        elif self.path == '/health':
            self._send(200, dict(status='ok', model_id=MODEL.card['model_id'], demo_items=len(DEMO)))
        elif self.path == '/model':
            self._send(200, MODEL.card)
        elif self.path == '/api/evidence':
            evidence = Path(__file__).with_name('evidence.json')
            self._send(200, json.loads(evidence.read_text()) if evidence.exists() else dict(rows=[]))
        elif self.path == '/api/demo':
            self._send(200, [dict(id=key[:12], **value) for key, value in DEMO.items()])
        else:
            self._send(404, dict(error='not found'))

    def do_POST(self):
        route, _, query = self.path.partition('?')
        if route != '/predict':
            return self._send(404, dict(error='not found'))
        normalize = 'normalize=1' in query
        size = int(self.headers.get('Content-Length') or 0)
        if not 0 < size <= MAX_BYTES:
            return self._send(400, dict(error=f'envie o video como corpo bruto (1..{MAX_BYTES} bytes)'))
        body = self.rfile.read(size)
        digest = hashlib.sha256(body).hexdigest()
        key = digest + ('+norm' if normalize else '')
        if (not normalize and digest in DEMO) or key in RUNTIME:
            return self._send(200, dict((DEMO.get(digest) if not normalize and digest in DEMO else RUNTIME[key]), cached=True))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'upload.mp4'
            path.write_bytes(body)
            try:
                with LOCK:
                    result = analyze(path, MODEL, normalize)
            except Exception as exc:  # entradas que falham o pre-teste temporal sao reportadas, nao escondidas
                return self._send(422, dict(error=type(exc).__name__, detail=str(exc)[:500]))
        RUNTIME[key] = result
        self._send(200, dict(result, cached=False))

    def log_message(self, fmt, *args):
        print('%s - %s' % (self.address_string(), fmt % args), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--model', help='caminho do model.joblib (padrao: artifacts/final_ensemble_v1)')
    args = parser.parse_args()
    MODEL, DEMO = load_model(args.model), load_demo_cache()
    print(f'servindo {MODEL.card["model_id"]} em http://{args.host}:{args.port} ({len(DEMO)} exemplos pre-computados)', flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
