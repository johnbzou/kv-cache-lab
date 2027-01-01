"""The page, on your own computer only.

    uv run python -m app.serve        then open http://localhost:8000
"""

from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, quote, urlparse

import torch

from app.measure import latest, measure
from app.page import render
from app.trace import run
from core.gpt2.load import load_model, load_tokenizer

PORT, PASSES, MOST = 8000, 5, 8
FEWEST_NEW, MOST_NEW = 10, 500
DEFAULT = "The cat sat on the"
model, tokenizer = load_model(), load_tokenizer()


@lru_cache(maxsize=16)
def record(prompt):
    return run(model, torch.tensor([tokenizer.encode(prompt).ids]), PASSES)


def page(prompt):
    note, used = "", prompt
    count = len(tokenizer.encode(prompt).ids)
    if count > MOST:
        note, used = f"{count} tokens, the page fits {MOST}", DEFAULT
    return render(record(used), model, tokenizer, prompt, used, note, latest())


class Handler(BaseHTTPRequestHandler):
    timeout = 1  # browsers open spare connections and stay silent: drop them, or the page hangs

    def do_GET(self):
        url = urlparse(self.path)
        if url.path != "/":
            return self.send_error(404)
        prompt = parse_qs(url.query).get("prompt", [""])[0] or DEFAULT
        body = page(prompt).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        # only this page may start a measurement, not another website
        if self.path != "/measure" or self.headers.get("Origin") not in (f"http://localhost:{PORT}", f"http://127.0.0.1:{PORT}"):
            return self.send_error(403)
        form = parse_qs(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 10_000)).decode())
        prompt = form.get("prompt", [DEFAULT])[0]
        try:
            n_new = int(form["tokens"][0])
        except (KeyError, ValueError):
            return self.send_error(400, "tokens must be a whole number")
        if not FEWEST_NEW <= n_new <= MOST_NEW or len(tokenizer.encode(prompt).ids) > MOST:
            return self.send_error(400, f"use {FEWEST_NEW} to {MOST_NEW} tokens and a prompt of at most {MOST}")
        measure(model, tokenizer, prompt, n_new)
        self.send_response(303)
        self.send_header("Location", f"/?prompt={quote(prompt)}")
        self.end_headers()

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"open http://localhost:{PORT}   (Ctrl+C to stop)", flush=True)
    try:
        HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
    except KeyboardInterrupt:
        pass
