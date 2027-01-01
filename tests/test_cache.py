"""Checks that the KV cache changes the speed, never the answer. Uses random weights, no download."""

import pytest
import torch

from core.cache import KVCache
from core.generate import generate
from core.gpt2.model import GPT, GPTConfig

CONFIG = GPTConfig(context_size=32, vocab_size=100, n_layer=3, n_head=4, n_embd=32)


@pytest.fixture
def gpt():
    torch.manual_seed(0)
    return GPT(CONFIG).eval()


@pytest.mark.parametrize("prompt_length", [1, 5, 12])
def test_cached_text_matches_uncached(gpt, prompt_length):
    ids = torch.randint(0, 100, (1, prompt_length))
    assert torch.equal(generate(gpt, ids, 20), generate(gpt, ids, 20, KVCache(CONFIG)))


@pytest.mark.parametrize("pieces", [[5, 1, 1, 1], [3, 2, 3], [1, 7], [8]])
@torch.no_grad()
def test_scores_match_however_the_text_is_cut(gpt, pieces):
    ids = torch.randint(0, 100, (1, 8))
    cache = KVCache(CONFIG)
    scores = torch.cat([gpt(part, cache) for part in ids.split(pieces, dim=1)], dim=1)
    torch.testing.assert_close(scores, gpt(ids), atol=1e-5, rtol=1e-4)
    assert all(k.shape == (1, 4, 8, 8) for k in cache.keys + cache.values)


def test_only_new_tokens_go_in(gpt):
    fed = []
    gpt.register_forward_pre_hook(lambda _, args: fed.append(args[0].shape[1]))
    generate(gpt, torch.randint(0, 100, (1, 5)), 4, KVCache(CONFIG))
    assert fed == [5, 1, 1, 1]
