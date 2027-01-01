"""Checks core.gpt2.model.GPT. Uses random weights, no download."""

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from core.gpt2.model import GPT, GPTConfig

CONFIG = GPTConfig(context_size=32, vocab_size=100, n_layer=3, n_head=4, n_embd=32)


@pytest.fixture
def gpt():
    torch.manual_seed(0)
    return GPT(CONFIG).eval()


def test_one_score_per_vocab_entry(gpt):
    assert gpt(torch.randint(0, 100, (2, 10))).shape == (2, 10, 100)


def test_future_tokens_do_not_change_the_past(gpt):
    ids = torch.randint(0, 100, (1, 10))
    changed = ids.clone()
    changed[:, 6:] = (ids[:, 6:] + 1) % 100
    before, after = gpt(ids), gpt(changed)
    torch.testing.assert_close(before[:, :6], after[:, :6])
    assert not torch.allclose(before[:, 6:], after[:, 6:])


def test_matches_hugging_face(gpt):
    """Same weights in both. HF stores linear weights transposed (Conv1D)."""
    torch.manual_seed(1)
    ref = GPT2LMHeadModel(
        GPT2Config(
            n_positions=32, vocab_size=100, n_layer=3, n_head=4, n_embd=32,
            attn_pdrop=0.0, resid_pdrop=0.0, embd_pdrop=0.0,
            bos_token_id=None, eos_token_id=None,
        )
    ).eval()
    with torch.no_grad():
        gpt.tok_emb.weight.copy_(ref.transformer.wte.weight)
        gpt.pos_emb.weight.copy_(ref.transformer.wpe.weight)
        gpt.proj_head.weight.copy_(ref.lm_head.weight)
        gpt.ln_final.load_state_dict(ref.transformer.ln_f.state_dict())
        for mine, theirs in zip(gpt.blocks, ref.transformer.h, strict=True):
            mine.ln1.load_state_dict(theirs.ln_1.state_dict())
            mine.ln2.load_state_dict(theirs.ln_2.state_dict())
            for a, b in (
                (mine.attn.attn, theirs.attn.c_attn),
                (mine.attn.proj, theirs.attn.c_proj),
                (mine.mlp.fc, theirs.mlp.c_fc),
                (mine.mlp.proj, theirs.mlp.c_proj),
            ):
                a.weight.copy_(b.weight.T)
                a.bias.copy_(b.bias)
        ids = torch.randint(0, 100, (2, 10))
        torch.testing.assert_close(gpt(ids), ref(ids).logits, atol=1e-5, rtol=1e-4)
