"""GPT-2, written by hand. Works without a cache, or with the one in core/cache.py.

Shape suffixes:
    B: batch size
    L: tokens being processed on this pass
    M: tokens they can look at: saved ones + L (equals L without a cache)
    D: model dimension, n_embd
    V: vocabulary size
    F: MLP hidden size, 4 * D
    H: number of attention heads, n_head
    A: dimension per head, D // H
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


# defaults are GPT-2 small
@dataclass
class GPTConfig:
    context_size: int = 1024  # most tokens the model can handle at once
    vocab_size: int = 50257   # V
    n_layer: int = 12         # number of blocks
    n_head: int = 12          # H
    n_embd: int = 768         # D


# tokens share information: each one looks at itself and earlier tokens
class CausalSelfAttention(nn.Module):

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.per_head = config.n_embd // config.n_head

        # make q, k and v in one layer: B x L x D -> B x L x 3D
        self.attn = nn.Linear(in_features=config.n_embd, out_features=3 * config.n_embd)
        # mix the joined heads: B x L x (H*A) -> B x L x D
        self.proj = nn.Linear(in_features=self.n_head * self.per_head, out_features=config.n_embd)

    def forward(self, x: torch.Tensor, cache=None, layer=None) -> torch.Tensor:
        B, L, D = x.shape
        # q: what a token looks for, k: what it is matched on, v: what it passes on
        # B x L x 3D -> three of B x L x D
        q_BLD, k_BLD, v_BLD = self.attn(x).split(D, dim=2)

        # cut D into heads: B x L x D -> B x L x H x A
        q_BLHA = q_BLD.view(B, L, self.n_head, self.per_head)
        k_BLHA = k_BLD.view(B, L, self.n_head, self.per_head)
        v_BLHA = v_BLD.view(B, L, self.n_head, self.per_head)

        # heads first, so each head works alone: B x L x H x A -> B x H x L x A
        q_BHLA = q_BLHA.transpose(1, 2)
        k_BHMA = k_BLHA.transpose(1, 2)
        v_BHMA = v_BLHA.transpose(1, 2)
        
        if cache: 
            # get the prior k and v, with the current k and v we are processing added at the end
            k_BHMA, v_BHMA = cache.update(layer, k_BHMA, v_BHMA)
        
        # causal mask, L x M: 1 = can look, 0 = blocked
        # rows: tokens being processed, columns: tokens being looked at
        _, _, M, _ = k_BHMA.shape
        # M is all, L is new and the mask should start at old (M - L)
        mask_LM = torch.tril(torch.ones(L, M, device=x.device), diagonal=M-L)

        # match every q with every k, scaled so softmax stays spread out
        # B x H x L x A @ B x H x A x M -> B x H x L x M
        attn_scores_BHLM = (q_BHLA @ k_BHMA.transpose(-1, -2)) / self.per_head ** 0.5

        # block later tokens: -inf becomes weight 0 after softmax
        masked_scores_BHLM = attn_scores_BHLM.masked_fill(mask_LM == 0, float("-inf"))

        # scores -> weights: each row (one asking token) adds up to 1
        attn_softmax_BHLM = F.softmax(masked_scores_BHLM, dim=-1)

        # weighted average of the values
        # B x H x L x M @ B x H x M x A -> B x H x L x A
        out_BHLA = attn_softmax_BHLM @ v_BHMA

        # join heads: B x H x L x A -> B x L x H x A -> B x L x D
        out_BLHA = out_BHLA.transpose(1, 2)
        out_BLD = out_BLHA.reshape(B, L, D)
        # mix what the heads found: shape stays B x L x D
        output_BLD = self.proj(out_BLD)

        return output_BLD


# processes each token on its own, no sharing between tokens
class MLP(nn.Module):

    def __init__(self, config: GPTConfig):
        super().__init__()
        # widen: B x L x D -> B x L x F
        self.fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        # project back: B x L x F -> B x L x D
        self.proj = nn.Linear(config.n_embd * 4, config.n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # widen: B x L x D -> B x L x F
        x_BLF = self.fc(x)
        # non-linear, without it the two layers act as one: shape stays B x L x F
        gelu_BLF = F.gelu(x_BLF, approximate="tanh")
        # project back: B x L x F -> B x L x D
        output_BLD = self.proj(gelu_BLF)
        return output_BLD


# one attention step and one MLP step, each added back to x
class Block(nn.Module):

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x, cache=None, layer=None):
        # norm a copy, run attention, add the result to x: shape stays B x L x D
        norm_BLD = self.ln1(x)
        attn_out_BLD = self.attn(norm_BLD, cache, layer)
        x = x + attn_out_BLD

        # same again with the MLP, starting from the updated x
        norm_BLD = self.ln2(x)
        mlp_out_BLD = self.mlp(norm_BLD)

        output_BLD = x + mlp_out_BLD
        return output_BLD


# token ids in, a score for every possible next token out
class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        V, D = config.vocab_size, config.n_embd
        # token id -> vector: B x L -> B x L x D
        self.tok_emb = nn.Embedding(V, D)

        # position (0, 1, 2...) -> vector: L -> L x D
        self.pos_emb = nn.Embedding(config.context_size, D)

        # n_layer blocks, one after another: shape stays B x L x D
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])

        # final layer norm: shape stays B x L x D
        self.ln_final = nn.LayerNorm(D)

        # vector -> a score for every vocab entry: B x L x D -> B x L x V
        # bias=False: no added constant, same as GPT-2
        self.proj_head = nn.Linear(D, V, bias=False)

        self.config = config # for KVCache

    def forward(self, x, cache=None):
        B, L = x.shape
        # x is token ids, look up a vector for each: B x L -> B x L x D
        tok_BLD = self.tok_emb(x)
        # positions 0 to L-1: L -> L x D
        # with cache: the position embedding starts from whats in the cache now
        start = cache.keys[0].shape[2] if cache else 0
        pos_LD = self.pos_emb(torch.arange(start, start + L, device=x.device))

        # what the token is + where it is (positions broadcast over B)
        x_BLD = tok_BLD + pos_LD

        # run the blocks in order: shape stays B x L x D
        for layer, block in enumerate(self.blocks):
            x_BLD = block(x_BLD, cache, layer)

        # final norm, then score the vocab: B x L x D -> B x L x V
        x_BLD = self.ln_final(x_BLD)
        logits_BLV = self.proj_head(x_BLD)
        return logits_BLV
