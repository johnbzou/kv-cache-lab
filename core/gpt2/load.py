import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from tokenizers import Tokenizer

from core.gpt2.model import GPT, GPTConfig

REPO = "openai-community/gpt2"


def load_model(device="cpu"):
    config = GPTConfig()
    path = hf_hub_download(REPO, "model.safetensors")
    saved = load_file(path)  # loads file to dictionary

    # outside the blocks: our name -> GPT-2's tensor
    ours = {
        "tok_emb.weight": saved["wte.weight"],
        "pos_emb.weight": saved["wpe.weight"],
        "ln_final.weight": saved["ln_f.weight"],
        "ln_final.bias": saved["ln_f.bias"],
        "proj_head.weight": saved["wte.weight"],
    }

    # inside each block: our name, GPT-2's name
    norms = [("ln1", "ln_1"), ("ln2", "ln_2")]
    linears = [
        ("attn.attn", "attn.c_attn"),
        ("attn.proj", "attn.c_proj"),
        ("mlp.fc", "mlp.c_fc"),
        ("mlp.proj", "mlp.c_proj"),
    ]
    for i in range(config.n_layer):
        for mine, theirs in norms + linears:
            ours[f"blocks.{i}.{mine}.weight"] = saved[f"h.{i}.{theirs}.weight"]
            ours[f"blocks.{i}.{mine}.bias"] = saved[f"h.{i}.{theirs}.bias"]
        # GPT-2 saves linear weights as (in, out), nn.Linear wants (out, in)
        for mine, _ in linears:
            ours[f"blocks.{i}.{mine}.weight"] = ours[f"blocks.{i}.{mine}.weight"].T

    # fails if any name is missing, extra or the wrong shape
    model = GPT(config)
    model.load_state_dict(ours)
    model.proj_head.weight = model.tok_emb.weight
    return model.eval().to(device)


def load_tokenizer():
    return Tokenizer.from_file(hf_hub_download(REPO, "tokenizer.json"))

