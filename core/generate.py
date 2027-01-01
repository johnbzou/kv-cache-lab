import torch
from core.cache import KVCache

@torch.no_grad()
def generate(model, ids_BL, n_new, cache=None):
    new_BL = ids_BL

    # ids_BL is the whole text, prompt + output, so it grows by 1 each pass
    # new_BL is what the model has not seen yet: the prompt first, then only the newest token
    # without a cache the model remembers nothing, so it has to read the whole text again
    for n in range(n_new):
        logits_BLV = model(new_BL, cache)
        next_token_BV = logits_BLV[:, -1, :] #
        best_token = next_token_BV.argmax(dim=-1, keepdim=True)
        # prompt + output
        ids_BL = torch.cat([ids_BL, best_token], dim=1)

        if cache: 
            new_BL = best_token
        else:
            new_BL = ids_BL

    return ids_BL
