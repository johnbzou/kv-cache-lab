"""Times every pass of the real generate() and saves the raw numbers."""

import json
import platform
import random
import subprocess
from datetime import datetime
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from core.cache import KVCache
from core.generate import generate
from core.gpt2.model import GPTConfig

RESULTS = Path("results")
REPEATS = 3


def shell(*command):
    return subprocess.run(command, capture_output=True, text=True).stdout.strip()


def setup(model):
    """What the numbers depend on, saved with every result."""
    return {
        "device": str(next(model.parameters()).device),
        "machine": shell("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor(),
        "gpu": None,
        "model": "openai-community/gpt2",
        "engine": {"code": "core/, without and with cache", "commit": shell("git", "rev-parse", "--short", "HEAD"),
                   "uncommitted_core": bool(shell("git", "status", "--short", "core")), "torch": torch.__version__},
    }


def save(name, data):
    now = datetime.now()
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}-{now:%Y-%m-%d-%H%M%S-%f}.json"
    path.write_text(json.dumps({"date": now.isoformat(timespec="milliseconds"), **data}, indent=1))
    return path


def measure(model, tokenizer, prompts, n_new):
    """Every prompt both ways, in a new random order each repeat, so none of them always runs first or after the same one."""
    ids = [torch.tensor([tokenizer.encode(p).ids]) for p in prompts]
    jobs = [(p, way) for p in range(len(prompts)) for way in ("without", "with")]
    runs = {job: [] for job in jobs}

    def once(p, way, n):
        times = []

        def timed(*args):
            start = perf_counter()
            out = model(*args)
            times.append(1000 * (perf_counter() - start))
            return out

        generate(timed, ids[p], n, KVCache(GPTConfig()) if way == "with" else None)
        return times

    for job in jobs:  # warm up, not saved
        once(*job, 10)
    order = []
    for _ in range(REPEATS):
        for job in random.sample(jobs, len(jobs)):
            runs[job].append(once(*job, n_new))
            order.append(f"prompt {job[0] + 1} {job[1]}")
    for p, prompt in enumerate(prompts):
        save("speed", {**setup(model),
            "settings": {"prompt": prompt, "prompt_tokens": ids[p].shape[1], "new_tokens": n_new, "repeats": REPEATS, "order": order,
                         "dtype": str(next(model.parameters()).dtype), "threads": torch.get_num_threads(), "decoding": "greedy"},
            "ms_per_pass": {way: runs[p, way] for way in ("without", "with")}})


def latest(prompt):
    """The newest results for this prompt, with a summary for each way that was measured."""
    saved = [json.loads(f.read_text()) for f in RESULTS.glob("*speed-*.json")]
    saved = max((d for d in saved if d["settings"]["prompt"] == prompt), key=lambda d: d["date"], default=None)
    if not saved:
        return None
    runs = saved["ms_per_pass"]
    saved["ways"] = {}
    for way, passes in (runs if isinstance(runs, dict) else {"without": runs}).items():  # older files: no cache only
        ms = [median(p) for p in zip(*passes)]
        # ttft: time to first token, the pass that reads the whole prompt. itl: inter-token latency, the average of the rest
        saved["ways"][way] = {"ms": ms, "ttft": ms[0], "itl": sum(ms[1:]) / len(ms[1:])}
    return saved
