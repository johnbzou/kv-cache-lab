"""Times every pass of the real generate() and saves the raw numbers."""

import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from core.generate import generate

RESULTS = Path("results")
REPEATS = 3


def shell(*command):
    return subprocess.run(command, capture_output=True, text=True).stdout.strip()


def measure(model, tokenizer, prompt, n_new):
    ids_BL = torch.tensor([tokenizer.encode(prompt).ids])
    runs = []

    def timed(ids):
        start = perf_counter()
        out = model(ids)
        runs[-1].append(1000 * (perf_counter() - start))
        return out

    runs.append([])
    generate(timed, ids_BL, 10)  # warm up, not saved
    runs.clear()
    for _ in range(REPEATS):
        runs.append([])
        generate(timed, ids_BL, n_new)

    now = datetime.now()
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"no-cache-speed-{now:%Y-%m-%d-%H%M%S}.json").write_text(json.dumps({
        "date": now.isoformat(timespec="seconds"),
        "device": str(next(model.parameters()).device),
        "machine": shell("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor(),
        "gpu": None,
        "model": "openai-community/gpt2",
        "engine": {"code": "core/, no cache", "commit": shell("git", "rev-parse", "--short", "HEAD"),
                   "uncommitted_core": bool(shell("git", "status", "--short", "core")), "torch": torch.__version__},
        "settings": {"prompt": prompt, "prompt_tokens": ids_BL.shape[1], "new_tokens": n_new, "repeats": REPEATS,
                     "dtype": str(next(model.parameters()).dtype), "threads": torch.get_num_threads(), "decoding": "greedy"},
        "ms_per_pass": runs,
    }, indent=1))


def latest():
    files = sorted(RESULTS.glob("no-cache-speed-*.json"))
    if not files:
        return None
    saved = json.loads(files[-1].read_text())
    saved["median"] = [median(ms) for ms in zip(*saved["ms_per_pass"])]
    # 5 passes at each end, so one slow pass cannot decide the number
    saved["first"], saved["last"] = median(saved["median"][:5]), median(saved["median"][-5:])
    return saved
