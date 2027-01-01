"""The page, on your own computer only.

    uv run python -m app.serve        then open http://localhost:8000
"""

from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, quote, urlparse

import torch

from app.measure import latest, measure
from app.page import render
from app.prompts import SETS, prompts
from app.trace import run
from core.cache import KVCache
from core.generate import generate
from core.gpt2.load import load_model, load_tokenizer
from core.gpt2.model import GPTConfig

PORT, PASSES, MOST = 8000, 5, 120
FEWEST_NEW, MOST_NEW = 10, 500
DEFAULT = "The cat sat on the"
model, tokenizer = load_model(), load_tokenizer()


@lru_cache(maxsize=8)
def record(prompt):
    """the same prompt twice: without a cache, then with one"""
    ids_BL = torch.tensor([tokenizer.encode(prompt).ids])
    return [run(model, ids_BL, PASSES, cache) for cache in (None, KVCache(GPTConfig()))]


@lru_cache(maxsize=8)
def cache_sizes(texts):
    """Real bytes in the cache of every request after the last pass. They run one after another, and every cache is kept."""
    caches = [KVCache(GPTConfig()) for _ in texts]
    for text, cache in zip(texts, caches):
        generate(model, torch.tensor([tokenizer.encode(text).ids]), PASSES, cache)
    return [(c.keys[0].shape[2], sum(t.nbytes for t in c.keys + c.values)) for c in caches]


def chosen(pick):
    """"mixed.2" -> the set "mixed" and its second request. None if there is no such thing."""
    key, _, r = (pick or "").partition(".")
    if key not in SETS:
        return None
    return key, min(int(r), len(SETS[key][2])) if r.isdecimal() and int(r) else 1


def page(prompt, with_cache=False, pick=None):
    note, used, group = "", prompt, None
    if chosen(pick):
        key, r = chosen(pick)
        texts = prompts(tokenizer, key)
        prompt = used = texts[r - 1]
        group = {"key": key, "r": r, "tokens": SETS[key][2], "saved": [latest(t) for t in texts], "caches": cache_sizes(tuple(texts)) if len(texts) > 1 else []}
    count = len(tokenizer.encode(prompt).ids)
    if count > MOST:
        note, used = f"{count} tokens, the page fits {MOST}", DEFAULT
    return render(record(used), model, tokenizer, prompt, used, note, latest(used), with_cache, group)


class Handler(BaseHTTPRequestHandler):
    timeout = 1  # browsers open spare connections and stay silent: drop them, or the page hangs

    def do_GET(self):
        url = urlparse(self.path)
        if url.path != "/":
            return self.send_error(404)
        asked = parse_qs(url.query)
        prompt = asked.get("prompt", [""])[0] or DEFAULT
        body = page(prompt, asked.get("cache") == ["1"], asked.get("pick", [None])[0]).encode()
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
        prompt, pick = form.get("prompt", [DEFAULT])[0], form.get("pick", [""])[0]
        texts = prompts(tokenizer, chosen(pick)[0]) if chosen(pick) else [prompt]
        try:
            n_new = int(form["tokens"][0])
        except (KeyError, ValueError):
            return self.send_error(400, "tokens must be a whole number")
        if not FEWEST_NEW <= n_new <= MOST_NEW or len(tokenizer.encode(prompt).ids) > MOST:
            return self.send_error(400, f"use {FEWEST_NEW} to {MOST_NEW} tokens and a prompt of at most {MOST}")
        measure(model, tokenizer, texts, n_new)
        back = f"pick={quote(pick)}" if chosen(pick) else f"prompt={quote(prompt)}"
        self.send_response(303)
        self.send_header("Location", f"/?{back}&cache={int(form.get('cache') == ['1'])}")
        self.end_headers()

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"open http://localhost:{PORT}   (Ctrl+C to stop)", flush=True)
    try:
        HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
    except KeyboardInterrupt:
        pass
