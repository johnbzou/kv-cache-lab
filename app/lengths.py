"""How long one pass takes for different numbers of tokens, with no cache. Shows which prompt lengths are fair to compare.

    uv run python -m app.lengths        about 20 seconds
"""

import random
from statistics import median
from time import perf_counter

import torch

from app.measure import save, setup
from core.gpt2.load import load_model

LENGTHS = [1, 2, 5, 8, 10, 11, 16, 20, 24, 32, 33, 48, 64, 65, 96, 97, 100]
REPEATS, THREADS = 15, [torch.get_num_threads(), 1]


@torch.no_grad()
def sweep(model):
    ids = {L: torch.randint(0, 50257, (1, L)) for L in LENGTHS}
    ms = {L: [] for L in LENGTHS}
    for repeat in range(REPEATS + 2):  # the first two warm up, not saved
        for L in random.sample(LENGTHS, len(LENGTHS)):  # a new order each time, so warming up cannot favor a length
            start = perf_counter()
            model(ids[L])
            if repeat > 1:
                ms[L].append(1000 * (perf_counter() - start))
    return ms


if __name__ == "__main__":
    model, runs = load_model(), {}
    for threads in THREADS:
        torch.set_num_threads(threads)
        runs[threads] = sweep(model)
    print("saved", save("pass-by-length", {**setup(model), "blas": "accelerate" if "BLAS_INFO=accelerate" in torch.__config__.show() else "other",
                                           "settings": {"repeats": REPEATS, "order": "shuffled every repeat", "prediction": None}, "ms_by_threads": runs}))
    print("tokens" + "".join(f"{t:>6} thr" for t in THREADS))
    for L in LENGTHS:
        print(f"{L:6d}" + "".join(f"{median(runs[t][L]):10.1f}" for t in THREADS))
