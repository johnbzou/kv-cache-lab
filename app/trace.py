"""Runs the real generate() and records what each line of our code produced."""

import ast
import sys
from pathlib import Path

import torch

import core.generate
import core.gpt2.model

FILES = [core.generate.__file__, core.gpt2.model.__file__]

READ = {"ids_BL", "new_BL", "best_token", "next_token_BV", "k_BHMA", "v_BHMA", "attn_softmax_BHLM"}


def keep(name, value):
    """The numbers if the page reads them, otherwise only the shape (a "meta" tensor holds no data)."""
    return value.detach().clone() if name in READ else value.detach().to("meta")


def assigned_names(path):
    """line number -> the variable names that line assigns"""
    names = {}
    for node in ast.walk(ast.parse(Path(path).read_text())):
        if isinstance(node, ast.Assign):
            names[node.lineno] = [n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)]
    return names


def run(model, ids_BL, n_new, cache=None):
    """Returns one event per tensor that a line of our code produced."""
    names = {f: assigned_names(f) for f in FILES}
    source = {f: Path(f).read_text().splitlines() for f in FILES}
    events = []

    def on_call(frame, event, arg):
        path = frame.f_code.co_filename
        if path not in names:
            return None
        last = [None]

        def on_line(frame, event, arg):
            # when the next line starts, the last one has finished: read what it made
            for name in names[path].get(last[0], []):
                value = frame.f_locals.get(name)
                if torch.is_tensor(value):
                    events.append({
                        "func": frame.f_code.co_qualname, "file": Path(path).name, "line": last[0],
                        "code": source[path][last[0] - 1].strip().split("  #")[0].rstrip(" #"),
                        "name": name, "value": keep(name, value),
                    })
            last[0] = frame.f_lineno
            return on_line

        return on_line

    # self.attn(x) is split on the line that makes it, so it never gets a name: catch it at the layer
    def on_qkv(layer, args, out):
        events.append({"func": "CausalSelfAttention.forward", "code": "self.attn(x)", "name": "self.attn(x)", "value": keep("self.attn(x)", out)})

    hooks = [block.attn.attn.register_forward_hook(on_qkv) for block in model.blocks]
    sys.settrace(on_call)
    try:
        core.generate.generate(model, ids_BL, n_new, cache)
    finally:
        sys.settrace(None)
        for hook in hooks:
            hook.remove()
    return events
